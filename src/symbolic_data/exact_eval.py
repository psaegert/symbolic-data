"""The real value of a law at float64 inputs, rounded once: a correctly rounded y.

In 64-bit arithmetic every operation of a law rounds, so the y of an exact problem carries the pattern of its
evaluation in its low bits. A measured value of a real quantity does not. :func:`correctly_rounded` returns, for each
row, the double nearest to the real value of the law at that row's inputs, as if the law were evaluated exactly and
written down once.

Two passes:

1. **Interval pass** in extended precision (``np.longdouble``; 64 mantissa bits on x86-64). Every node of the law
   becomes an interval ``[lo, hi]`` that contains its real value. A basic operation (+, -, *, /) rounds once and is
   widened by one step outward. A library function (exp, sin, pow, ...) is widened by ``KERNEL_ULPS`` units in the
   last place of its result, a margin above the published error bounds of the C library's long double functions.
   Monotone pieces, extrema, poles and domains are handled per operator; anything not provably inside one monotone
   piece leaves the row unsettled. A row is settled when ``lo`` and ``hi`` round to the same double: then so does
   the real value between them.
2. **Reference** for unsettled rows: the law in ``mpmath`` at rising precision (96 to 1536 bits) until two
   consecutive precisions round to the same double (Ziv's strategy, without a proven error bound: a cancellation
   deeper than both precisions would fool it). Operators without a long double function (erf, erfc, harmonic, the
   Bessel functions) always go here.

A row whose reference does not settle, times out, finds no real value (while the float64 value was finite), or
passes through a value of magnitude ``2**MAG_LIMIT`` or more keeps its float64 value, and is counted. mpmath's
exponents are unbounded, so a nested exponential reaches magnitudes like ``2**(10**8)``; the next transcendental
function of such a value needs its constants (ln 2, pi) to that many bits, in single integer operations that no time
limit can interrupt. The bound keeps every operation's cost small. Literals: integers and fractions (``3/2``) are exact; ``pi`` and ``e`` (also
``np.pi``, ``np.e``) are the true constants; a decimal is the double it parses to, the value the generator drew and
evaluated; a fraction with a decimal in it (``1/6.8239``) is the quotient of its two numbers, each read this way.
"""
from __future__ import annotations

import math
import signal
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np

LD = np.longdouble
_INF = LD("inf")
#: Units in the last place (of the long double result) allowed for a library function. The C library documents at
#: most a few for the functions used here; the margin covers inputs its tests do not.
KERNEL_ULPS = 8
#: Precisions of the reference, in bits.
PRECISIONS = (96, 192, 384, 768, 1536)
#: The reference gives up on a row when an intermediate value reaches 2**MAG_LIMIT in magnitude (binary exponent):
#: 2**65536, four times the binary exponent range of a long double (2**16384) and 64 times that of a double.
MAG_LIMIT = 2 ** 16
#: |cos| or |sin| at an end of a trigonometric argument interval must exceed this for the piece to count as
#: monotone (keeps endpoints clear of extrema and poles).
_TRIG_MARGIN = LD("1e-6")

UNARY = frozenset({"abs", "inv", "neg", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
                   "acosh", "atanh", "exp", "log", "floor", "ceil", "erf", "erfc", "harmonic"})
BINARY = frozenset({"+", "-", "*", "/", "pow", "rootn", "max", "min", "mod", "atan2", "besselj", "bessely",
                    "besseli", "besselk"})
#: Operators the interval pass leaves to the reference.
REFERENCE_ONLY = frozenset({"erf", "erfc", "harmonic", "besselj", "bessely", "besseli", "besselk"})
#: pi and e as the sum of two doubles (the double nearest, plus the double nearest to the rest): exact to about
#: 2^-106 relative, far below a long double's spacing, so the long double nearest is within one step.
_PI_PAIR = (3.141592653589793, 1.2246467991473532e-16)
_E_PAIR = (2.718281828459045, 1.4456468917292502e-16)


class Unsupported(ValueError):
    """The law contains a token this module cannot evaluate."""


# --------------------------------------------------------------------------------------------- the law as a tree

@dataclass(frozen=True)
class _Node:
    kind: str                       # "var", "lit" or an operator token
    children: tuple["_Node", ...] = ()
    column: int = -1                # "var": the input column
    literal: Any = None             # "lit": Fraction | "pi" | "e" | float (a decimal's double)


def _literal(token: str) -> Any:
    if token in ("pi", "np.pi"):
        return "pi"
    if token in ("e", "np.e"):
        return "e"
    try:
        q = Fraction(token)
    except (ValueError, ZeroDivisionError):
        raise Unsupported(f"token {token!r}") from None
    if "/" in token or q.denominator == 1:
        return q
    return float(token)


def _leaf(token: str) -> _Node:
    """The node of a literal. ``1/6.8239`` is a division: the quotient is not a double, so it is not rounded to one."""
    numerator, slash, denominator = token.partition("/")
    if slash:
        try:
            return _Node("lit", literal=_literal(token))
        except Unsupported:
            parts = (_literal(numerator), _literal(denominator))
            if parts[1] == 0:
                raise
            return _Node("/", tuple(_Node("lit", literal=part) for part in parts))
    return _Node("lit", literal=_literal(token))


def parse(tokens: Sequence[str], variables: Sequence[str]) -> _Node:
    """A prefix token list over ``variables`` (the input columns, in order) as a tree. Raises :class:`Unsupported`."""
    col = {str(v): i for i, v in enumerate(variables)}
    pos = 0

    def node() -> _Node:
        nonlocal pos
        if pos >= len(tokens):
            raise Unsupported("truncated prefix")
        t = str(tokens[pos])
        pos += 1
        if t in BINARY:
            a = node()
            return _Node(t, (a, node()))
        if t in UNARY:
            return _Node(t, (node(),))
        if t in col:
            return _Node("var", column=col[t])
        return _leaf(t)

    root = node()
    if pos != len(tokens):
        raise Unsupported("trailing tokens")
    return root


def substitute(skeleton: Sequence[str], constants: Sequence[float], placeholder: str = "<constant>") -> list[str]:
    """The skeleton with its placeholders replaced by the realized constants, in order (each as its exact double)."""
    out, it = [], iter(constants)
    for t in skeleton:
        out.append(repr(float(next(it))) if t == placeholder else str(t))
    return out


# --------------------------------------------------------------------------------------------- the interval pass

def _dn(a: np.ndarray) -> np.ndarray:
    return np.nextafter(a, -_INF)


def _up(a: np.ndarray) -> np.ndarray:
    return np.nextafter(a, _INF)


def _widen(lo: np.ndarray, hi: np.ndarray, ulps: int = KERNEL_ULPS) -> tuple[np.ndarray, np.ndarray]:
    """``ulps`` units in the last place of the exact value on each side (twice the computed value's spacing covers a
    binade boundary between the two), plus the rounding of the widening itself."""
    return _dn(lo - (2 * ulps) * np.spacing(np.abs(lo))), _up(hi + (2 * ulps) * np.spacing(np.abs(hi)))


def _widen_rel(lo: np.ndarray, hi: np.ndarray, rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _dn(lo - np.abs(lo) * rel), _up(hi + np.abs(hi) * rel)


def _safe(a: np.ndarray, bad: np.ndarray, fill: float) -> np.ndarray:
    return np.where(bad, LD(fill), a)


@dataclass
class _Iv:
    lo: np.ndarray
    hi: np.ndarray
    bad: np.ndarray                 # rows the pass cannot bound

    def check(self) -> "_Iv":
        self.bad = self.bad | ~np.isfinite(self.lo) | ~np.isfinite(self.hi) | (self.lo > self.hi)
        return self


def _exact_int(iv: _Iv) -> tuple[bool, int]:
    """Whether the interval is one integer for every row that is not bad, and which (literal exponents only)."""
    ok = ~iv.bad
    if not ok.any():
        return False, 0
    lo, hi = iv.lo[ok], iv.hi[ok]
    v = lo[0]
    if not (np.all(lo == v) and np.all(hi == v) and v == np.floor(v) and abs(v) < LD(2) ** 62):
        return False, 0
    return True, int(v)


def _monotone(f: Callable, iv: _Iv, increasing: bool, ulps: int = KERNEL_ULPS) -> _Iv:
    with np.errstate(all="ignore"):
        a, b = f(_safe(iv.lo, iv.bad, 0.5)), f(_safe(iv.hi, iv.bad, 0.5))
    lo, hi = (a, b) if increasing else (b, a)
    lo, hi = _widen(lo, hi, ulps)
    return _Iv(lo, hi, iv.bad.copy()).check()


def _mul(a: _Iv, b: _Iv) -> _Iv:
    with np.errstate(all="ignore"):
        c = np.stack([a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi])
    lo, hi = _dn(c.min(axis=0)), _up(c.max(axis=0))
    return _Iv(lo, hi, a.bad | b.bad | np.isnan(c).any(axis=0)).check()


def _recip(b: _Iv) -> _Iv:
    bad = b.bad | ((b.lo <= 0) & (b.hi >= 0))
    with np.errstate(all="ignore"):
        lo, hi = LD(1) / _safe(b.hi, bad, 1.0), LD(1) / _safe(b.lo, bad, 1.0)
    return _Iv(_dn(lo), _up(hi), bad).check()


def _div(a: _Iv, b: _Iv) -> _Iv:
    bad = b.bad | ((b.lo <= 0) & (b.hi >= 0))
    with np.errstate(all="ignore"):
        bl, bh = _safe(b.lo, bad, 1.0), _safe(b.hi, bad, 1.0)
        c = np.stack([a.lo / bl, a.lo / bh, a.hi / bl, a.hi / bh])
    return _Iv(_dn(c.min(axis=0)), _up(c.max(axis=0)), a.bad | bad | np.isnan(c).any(axis=0)).check()


def _trig(name: str, iv: _Iv) -> _Iv:
    """sin, cos, tan on an interval inside one monotone piece (decided by the derivative's sign at both ends)."""
    lo, hi = _safe(iv.lo, iv.bad, 0.5), _safe(iv.hi, iv.bad, 0.5)
    with np.errstate(all="ignore"):
        if name == "sin":
            d_lo, d_hi = np.cos(lo), np.cos(hi)
        elif name == "cos":
            d_lo, d_hi = -np.sin(lo), -np.sin(hi)
        else:
            d_lo, d_hi = np.cos(lo), np.cos(hi)       # tan: poles where cos = 0
        one_piece = ((hi - lo) < LD(0.5)) & (np.sign(d_lo) == np.sign(d_hi)) & \
            (np.abs(d_lo) > _TRIG_MARGIN) & (np.abs(d_hi) > _TRIG_MARGIN)
        f = {"sin": np.sin, "cos": np.cos, "tan": np.tan}[name]
        a, b = f(lo), f(hi)
    increasing = (d_lo > 0) if name != "tan" else np.ones_like(one_piece)
    out_lo, out_hi = np.where(increasing, a, b), np.where(increasing, b, a)
    out_lo, out_hi = _widen(out_lo, out_hi)
    return _Iv(out_lo, out_hi, iv.bad | ~one_piece).check()


def _root(a: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """The m-th root of ``a >= 0`` with an enclosing interval."""
    with np.errstate(all="ignore"):
        if m == 2:
            r = np.sqrt(a)
            return _dn(r), _up(r)
        if m == 3:
            r = np.cbrt(a)
            return _widen(r, r)
        r = np.power(a, LD(1) / LD(m))
        # 1/m is rounded: a^(1/m + d) = a^(1/m) * a^d, |d| <= spacing(1/m) / 2, so the relative error grows with ln a
        rel = (np.abs(np.log(np.where(a > 0, a, LD(1)))) * np.spacing(LD(1) / LD(m))
               + (2 * KERNEL_ULPS + 1) * np.spacing(LD(1)))
        return _widen_rel(r, r, rel)


def _rootn(x: _Iv, n: _Iv) -> _Iv:
    is_int, k = _exact_int(n)
    if not is_int or k == 0:
        return _Iv(x.lo, x.hi, np.ones_like(x.bad))
    if k == 1:
        return x
    m = abs(k)
    bad = x.bad.copy()
    if m % 2 == 0:
        bad |= x.lo < 0
    lo_s, hi_s = _safe(x.lo, bad, 1.0), _safe(x.hi, bad, 1.0)
    # odd roots: -root(-x) below zero, increasing throughout
    a_lo, a_hi = _root(np.abs(lo_s), m)
    b_lo, b_hi = _root(np.abs(hi_s), m)
    lo = np.where(lo_s < 0, -a_hi, a_lo)
    hi = np.where(hi_s < 0, -b_lo, b_hi)
    out = _Iv(lo, hi, bad).check()
    return _recip(out) if k < 0 else out


def _pow(b: _Iv, e: _Iv) -> _Iv:
    is_int, n = _exact_int(e)
    if is_int:
        if n == 0:
            one = np.ones_like(b.lo)
            return _Iv(one, one.copy(), b.bad.copy())
        bad = b.bad.copy()
        if n < 0:
            bad |= (b.lo <= 0) & (b.hi >= 0)
        lo_s, hi_s = _safe(b.lo, bad, 1.0), _safe(b.hi, bad, 1.0)
        with np.errstate(all="ignore"):
            f_lo, f_hi = np.power(lo_s, LD(n)), np.power(hi_s, LD(n))
        f_lo, f_hi = _widen(np.minimum(f_lo, f_hi), np.maximum(f_lo, f_hi))
        if n > 0 and n % 2 == 0:      # even: the minimum is 0 where the interval crosses zero
            f_lo = np.where((lo_s < 0) & (hi_s > 0), LD(0), f_lo)
        # every other case is monotone on the interval (odd n everywhere; negative n on one side of the pole)
        return _Iv(f_lo, f_hi, bad).check()
    # a real exponent: only a positive base (a negative one has no real power, a zero base goes to the reference)
    bad = b.bad | e.bad | (b.lo <= 0) | ((e.lo <= 0) & (e.hi >= 0))
    bl, bh = _safe(b.lo, bad, 1.0), _safe(b.hi, bad, 1.0)
    el, eh = _safe(e.lo, bad, 1.0), _safe(e.hi, bad, 1.0)
    with np.errstate(all="ignore"):
        c = np.stack([np.power(bl, el), np.power(bl, eh), np.power(bh, el), np.power(bh, eh)])
    lo, hi = _widen(c.min(axis=0), c.max(axis=0))
    return _Iv(lo, hi, bad | np.isnan(c).any(axis=0)).check()


def _interval(node: _Node, X: np.ndarray, n: int) -> _Iv:
    k = node.kind
    if k == "var":
        v = X[:, node.column].astype(LD)
        return _Iv(v, v.copy(), np.zeros(n, dtype=bool)).check()
    if k == "lit":
        lit = node.literal
        if isinstance(lit, float):
            lo = hi = LD(lit)
        elif lit in ("pi", "e"):
            head, tail = _PI_PAIR if lit == "pi" else _E_PAIR
            v = LD(head) + LD(tail)
            lo, hi = _dn(v), _up(v)
        elif abs(lit.numerator) >= 2 ** 63 or lit.denominator >= 2 ** 63:
            z = np.zeros(n, dtype=LD)       # not exact in a long double: the reference evaluates it
            return _Iv(z, z.copy(), np.ones(n, dtype=bool))
        else:
            num, den = LD(int(lit.numerator)), LD(int(lit.denominator))
            v = num / den
            exact = lit.denominator & (lit.denominator - 1) == 0
            lo, hi = (v, v) if exact else (_dn(v), _up(v))
        return _Iv(np.full(n, lo, dtype=LD), np.full(n, hi, dtype=LD), np.zeros(n, dtype=bool)).check()
    if k in REFERENCE_ONLY:
        z = np.zeros(n, dtype=LD)
        return _Iv(z, z.copy(), np.ones(n, dtype=bool))
    args = [_interval(c, X, n) for c in node.children]
    a = args[0]
    if k == "+":
        b = args[1]
        with np.errstate(all="ignore"):
            return _Iv(_dn(a.lo + b.lo), _up(a.hi + b.hi), a.bad | b.bad).check()
    if k == "-":
        b = args[1]
        with np.errstate(all="ignore"):
            return _Iv(_dn(a.lo - b.hi), _up(a.hi - b.lo), a.bad | b.bad).check()
    if k == "*":
        return _mul(a, args[1])
    if k == "/":
        return _div(a, args[1])
    if k == "inv":
        return _recip(a)
    if k == "neg":
        return _Iv(-a.hi, -a.lo, a.bad.copy())
    if k == "abs":
        lo = np.where(a.lo >= 0, a.lo, np.where(a.hi <= 0, -a.hi, LD(0)))
        hi = np.maximum(np.abs(a.lo), np.abs(a.hi))
        return _Iv(lo, hi, a.bad.copy())
    if k == "pow":
        return _pow(a, args[1])
    if k == "rootn":
        return _rootn(a, args[1])
    if k == "max":
        b = args[1]
        return _Iv(np.maximum(a.lo, b.lo), np.maximum(a.hi, b.hi), a.bad | b.bad)
    if k == "min":
        b = args[1]
        return _Iv(np.minimum(a.lo, b.lo), np.minimum(a.hi, b.hi), a.bad | b.bad)
    if k in ("floor", "ceil"):
        f = np.floor if k == "floor" else np.ceil
        return _Iv(f(a.lo), f(a.hi), a.bad.copy()).check()
    if k in ("sin", "cos", "tan"):
        return _trig(k, a)
    if k in ("exp", "sinh", "tanh", "asinh", "atan"):
        return _monotone({"exp": np.exp, "sinh": np.sinh, "tanh": np.tanh, "asinh": np.arcsinh,
                          "atan": np.arctan}[k], a, True)
    if k == "log":
        return _monotone(np.log, _Iv(a.lo, a.hi, a.bad | (a.lo <= 0)), True)
    if k == "acosh":
        return _monotone(np.arccosh, _Iv(a.lo, a.hi, a.bad | (a.lo < 1)), True)
    if k == "atanh":
        return _monotone(np.arctanh, _Iv(a.lo, a.hi, a.bad | (a.lo <= -1) | (a.hi >= 1)), True)
    if k == "asin":
        return _monotone(np.arcsin, _Iv(a.lo, a.hi, a.bad | (a.lo < -1) | (a.hi > 1)), True)
    if k == "acos":
        return _monotone(np.arccos, _Iv(a.lo, a.hi, a.bad | (a.lo < -1) | (a.hi > 1)), False)
    if k == "cosh":
        with np.errstate(all="ignore"):
            c_lo, c_hi = np.cosh(_safe(a.lo, a.bad, 0.0)), np.cosh(_safe(a.hi, a.bad, 0.0))
        lo, hi = _widen(np.minimum(c_lo, c_hi), np.maximum(c_lo, c_hi))
        lo = np.where((a.lo < 0) & (a.hi > 0), LD(1), lo)          # cosh(0) = 1, the minimum, exactly
        return _Iv(lo, hi, a.bad.copy()).check()
    if k == "atan2":
        y, x = a, args[1]
        bad = y.bad | x.bad | ((y.lo <= 0) & (y.hi >= 0)) | ((x.lo <= 0) & (x.hi >= 0))
        yl, yh, xl, xh = (_safe(v, bad, 1.0) for v in (y.lo, y.hi, x.lo, x.hi))
        with np.errstate(all="ignore"):
            c = np.stack([np.arctan2(yl, xl), np.arctan2(yl, xh), np.arctan2(yh, xl), np.arctan2(yh, xh)])
        lo, hi = _widen(c.min(axis=0), c.max(axis=0))
        return _Iv(lo, hi, bad).check()
    if k == "mod":
        b = args[1]
        q = _div(a, b)
        with np.errstate(all="ignore"):
            k_lo, k_hi = np.floor(_safe(q.lo, q.bad, 0.0)), np.floor(_safe(q.hi, q.bad, 0.0))
        bad = q.bad | (k_lo != k_hi) | (np.abs(k_lo) >= LD(2) ** 62)
        kk = _Iv(k_lo, k_lo.copy(), bad)
        kb = _mul(kk, b)
        with np.errstate(all="ignore"):
            return _Iv(_dn(a.lo - kb.hi), _up(a.hi - kb.lo), bad | kb.bad | a.bad).check()
    raise Unsupported(f"operator {k!r}")


# --------------------------------------------------------------------------------------------- the reference

class _Undefined(Exception):
    pass


class _Magnitude(Exception):
    """An intermediate value of the reference reached ``2**MAG_LIMIT`` in magnitude."""


def _mp_ops() -> dict[str, Callable]:
    import mpmath as mp

    def real(z):
        if isinstance(z, mp.mpc) or mp.isnan(z):
            raise _Undefined
        return z

    def is_int(v):
        return mp.isfinite(v) and v == mp.floor(v)

    def div(a, b):
        if b == 0:
            if a == 0:
                raise _Undefined
            return mp.inf if a > 0 else -mp.inf
        return a / b

    def pow_(b, e):
        if e == 0:
            return mp.mpf(1)
        if b == 0:
            return mp.mpf(0) if e > 0 else mp.inf
        if b < 0 and not is_int(e):
            raise _Undefined
        return real(mp.power(b, e))

    def rootn(x, n):
        if not is_int(n) or n == 0:
            raise _Undefined
        k = int(n)
        if k == 1:
            return x
        m = abs(k)
        if x < 0:
            if m % 2 == 0:
                raise _Undefined
            r = -mp.root(-x, m)
        else:
            r = mp.root(x, m)
        return div(mp.mpf(1), r) if k < 0 else r

    def mod(a, b):
        if b == 0 or not mp.isfinite(a):
            raise _Undefined
        if not mp.isfinite(b):
            return a if (a >= 0) == (b > 0) else b
        return a - b * mp.floor(a / b)

    def harmonic(x):
        if x < 0 and is_int(x):
            raise _Undefined
        return real(mp.harmonic(x))

    def bessel(fn, positive_only):
        def f(nu, x):
            if positive_only and x <= 0:
                if x == 0:
                    return -mp.inf if fn is mp.bessely else mp.inf
                raise _Undefined
            return real(fn(nu, x))
        return f

    def domain(fn, ok):
        def f(a):
            if not ok(a):
                raise _Undefined
            return real(fn(a))
        return f

    def atanh(a):
        if abs(a) < 1:
            return real(mp.atanh(a))
        if a == 1:
            return mp.inf
        if a == -1:
            return -mp.inf
        raise _Undefined

    def log(a):
        if a > 0:
            return mp.log(a)
        if a == 0:
            return -mp.inf
        raise _Undefined

    return {
        "abs": abs, "neg": lambda a: -a, "inv": lambda a: div(mp.mpf(1), a),
        "sin": mp.sin, "cos": mp.cos, "tan": mp.tan, "atan": mp.atan, "sinh": mp.sinh, "cosh": mp.cosh,
        "tanh": mp.tanh, "asinh": mp.asinh, "exp": mp.exp, "erf": mp.erf, "erfc": mp.erfc,
        "floor": mp.floor, "ceil": mp.ceil, "harmonic": harmonic,
        "asin": domain(mp.asin, lambda a: abs(a) <= 1), "acos": domain(mp.acos, lambda a: abs(a) <= 1),
        "acosh": domain(mp.acosh, lambda a: a >= 1), "atanh": atanh, "log": log,
        "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": div,
        "pow": pow_, "rootn": rootn, "mod": mod,
        "max": lambda a, b: a if a >= b else b, "min": lambda a, b: a if a <= b else b,
        "atan2": lambda y, x: mp.atan2(y, x),
        "besselj": bessel(mp.besselj, False), "bessely": bessel(mp.bessely, True),
        "besseli": bessel(mp.besseli, False), "besselk": bessel(mp.besselk, True),
    }


_OPS: dict[str, Callable] | None = None


def _mp_value(node: _Node, row: Sequence[float]):
    import mpmath as mp
    k = node.kind
    if k == "var":
        return mp.mpf(row[node.column])
    if k == "lit":
        lit = node.literal
        if isinstance(lit, float):
            return mp.mpf(lit)
        if lit == "pi":
            return +mp.pi
        if lit == "e":
            return +mp.e
        return mp.mpf(lit.numerator) / lit.denominator
    assert _OPS is not None
    value = _OPS[k](*(_mp_value(c, row) for c in node.children))
    if mp.mag(value) >= MAG_LIMIT:
        raise _Magnitude
    return value


def _to_f64(v) -> float:
    """The double nearest to the mpmath value (ties to even), subnormals included."""
    import mpmath as mp
    if mp.isnan(v):
        return math.nan
    if mp.isinf(v):
        return math.inf if v > 0 else -math.inf
    if v == 0:
        return 0.0
    if abs(v) < mp.ldexp(1, -1022):
        # a value that rounds to zero keeps its sign
        return math.copysign(math.ldexp(int(mp.nint(mp.ldexp(v, 1074))), -1074), 1.0 if v > 0 else -1.0)
    try:
        return float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf


def reference(node: _Node, row: Sequence[float]) -> float | None:
    """The reference value of one row, or None when no two consecutive precisions agree. NaN: no real value."""
    import mpmath as mp
    global _OPS
    if _OPS is None:
        _OPS = _mp_ops()
    prev = None
    for p in PRECISIONS:
        with mp.workprec(p):
            try:
                cur = _to_f64(_mp_value(node, row))
            except (_Undefined, ValueError, ZeroDivisionError):
                cur = math.nan
        if prev is not None and math.copysign(1, cur) == math.copysign(1, prev) and \
                (cur == prev or (math.isnan(cur) and math.isnan(prev))):
            return cur
        prev = cur
    return None


# --------------------------------------------------------------------------------------------- the entry point

@dataclass
class ExactStats:
    """Where each row's value came from."""

    rows: int = 0
    interval: int = 0               # settled by the interval pass
    reference: int = 0              # settled by the reference
    kept_float: int = 0             # kept their float64 value: no agreement, a time-out, no real value, a magnitude
    changed: int = 0                # rows whose value differs from the float64 one
    seconds: float = 0.0
    reasons: dict[str, int] = field(default_factory=dict)
    row_limit_active: bool = False  # whether the per-row time limit was in force (see correctly_rounded)

    def as_dict(self) -> dict[str, Any]:
        return {"rows": self.rows, "interval": self.interval, "reference": self.reference,
                "kept_float": self.kept_float, "changed": self.changed, "seconds": round(self.seconds, 6),
                "reasons": dict(self.reasons), "row_limit_active": self.row_limit_active}


class _Timeout(Exception):
    pass


_TIMER_API = ("setitimer", "getitimer", "ITIMER_REAL", "SIGALRM")


def _row_limit_available() -> bool:
    """Whether a per-row limit can be set here: an interval timer exists on this platform (not on Windows), this is
    the main thread (the only one that receives SIGALRM), and no other interval timer runs (it would be reset)."""
    return (all(hasattr(signal, name) for name in _TIMER_API)
            and threading.current_thread() is threading.main_thread()
            and signal.getitimer(signal.ITIMER_REAL)[0] == 0.0)


def correctly_rounded(node: _Node, X: np.ndarray, y_float: np.ndarray,
                      row_seconds: float | None = None) -> tuple[np.ndarray, ExactStats]:
    """The correctly rounded value of the law ``node`` at every row of ``X`` (n, d). ``y_float``: the float64 values
    (kept where no correct value is found). ``row_seconds``: time limit per reference row (SIGALRM; only where
    ``signal.setitimer`` exists, in the main thread, and when no other interval timer runs; otherwise rows are not
    limited). ``ExactStats.row_limit_active`` records whether the limit was in force."""
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y_float = np.asarray(y_float, dtype=np.float64).reshape(-1)
    n = X.shape[0]
    timed = row_seconds is not None and _row_limit_available()
    stats = ExactStats(rows=n, row_limit_active=timed)
    out = y_float.copy()
    iv = _interval(node, X, n)
    lo64, hi64 = iv.lo.astype(np.float64), iv.hi.astype(np.float64)
    # the same double, bit for bit: [-0, +0] does not settle (the sign of a zero is not decided)
    settled = ~iv.bad & (lo64.view(np.uint64) == hi64.view(np.uint64)) & np.isfinite(lo64)
    out[settled] = lo64[settled]
    stats.interval = int(settled.sum())
    todo = np.flatnonzero(~settled)
    running = False                                            # is a row being evaluated?

    def on_alarm(signum, frame):
        if running:                                            # an alarm after the row's end stops nothing
            raise _Timeout

    if todo.size:
        old = signal.signal(signal.SIGALRM, on_alarm) if timed else None
        try:
            for i in todo.tolist():
                reason, running = None, True
                try:
                    if timed:
                        signal.setitimer(signal.ITIMER_REAL, float(row_seconds))
                    v = reference(node, X[i].tolist())
                except (_Timeout, _Magnitude, OverflowError, MemoryError, RecursionError) as exc:
                    v, reason = None, exc.__class__.__name__    # no call here: a handler can run after one
                finally:
                    running = False
                    if timed:
                        signal.setitimer(signal.ITIMER_REAL, 0.0)
                if v is None:
                    reason = reason.lstrip("_").lower() if reason else "no_agreement"
                elif not math.isfinite(v) and math.isfinite(y_float[i]):
                    reason = "no_real_value" if math.isnan(v) else "overflow"
                if reason is not None:
                    stats.kept_float += 1
                    stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
                    continue
                out[i] = v
                stats.reference += 1
        finally:
            if timed:
                signal.signal(signal.SIGALRM, old)
    stats.changed = int(np.sum(out.view(np.uint64) != y_float.view(np.uint64)))
    stats.seconds = time.perf_counter() - t0
    return out, stats


# --------------------------------------------------------------------------------------------- the sampling option

@dataclass(frozen=True)
class ExactYSpec:
    """``sampling.exact_y``: a correctly rounded clean y (see the module docstring).

    ``noise_below``: noisy problems whose y noise levels are all below this (relative to the scale) also get the
    correct value as the base the noise is drawn around. ``row_seconds``: time limit per reference row (None: none).
    """

    noise_below: float = 1e-12
    row_seconds: float | None = 5.0

    @classmethod
    def parse(cls, raw: Any) -> "ExactYSpec":
        if raw is True:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"sampling.exact_y must be true or a mapping, got {raw!r}")
        unknown = set(raw) - {"noise_below", "row_seconds"}
        if unknown:
            raise ValueError(f"sampling.exact_y: unknown keys {sorted(unknown)}")
        below = float(raw.get("noise_below", cls.noise_below))
        seconds = raw.get("row_seconds", cls.row_seconds)
        if not below >= 0.0:
            raise ValueError("sampling.exact_y.noise_below must be >= 0")
        if seconds is not None and not float(seconds) > 0.0:
            raise ValueError("sampling.exact_y.row_seconds must be > 0 or null")
        return cls(noise_below=below, row_seconds=None if seconds is None else float(seconds))

    def evaluator(self, skeleton: Sequence[str], constants: Sequence[float], variables: Sequence[str]
                  ) -> tuple[Callable[[np.ndarray | None, np.ndarray], np.ndarray], dict[str, Any]]:
        """``(exact(x, y), record)`` for one realized law. ``record`` collects, over the calls, where each row's
        value came from (:class:`ExactStats`); a law with a token this module cannot read keeps every float64 value
        and says so."""
        record: dict[str, Any] = {"calls": 0}
        try:
            tokens = list(skeleton)
            if "<constant>" in tokens:
                tokens = substitute(tokens, constants)
            node: _Node | None = parse(tokens, variables)
        except Unsupported as exc:
            node, record["unsupported"] = None, str(exc)

        def exact(x: np.ndarray | None, y: np.ndarray) -> np.ndarray:
            record["calls"] += 1
            y = np.asarray(y, dtype=np.float64)
            if node is None or x is None:
                record["kept_float"] = record.get("kept_float", 0) + int(y.size)
                return y
            out, stats = correctly_rounded(node, x, y.reshape(-1), self.row_seconds)
            for key, value in stats.as_dict().items():
                if key == "reasons":
                    reasons = record.setdefault("reasons", {})
                    for r, k in value.items():
                        reasons[r] = reasons.get(r, 0) + k
                elif key == "row_limit_active":     # in force for every call of the problem
                    record[key] = record.get(key, True) and value
                else:
                    record[key] = record.get(key, 0) + value
            return out.reshape(y.shape)

        return exact, record
