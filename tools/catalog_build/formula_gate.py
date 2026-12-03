"""The formula builders' numeric gate: a catalog entry's ``prepared`` formula must compute its ``raw`` formula.

A builder writes each formula the authors wrote (sympy spelling: named constants, two-argument logs, Symbol('I'), pi,
...) as the infix SimpliPy reads, by renames alone (as_written.py). A rewrite that loses a pair of parentheses poses
another law without any error (the 2026-11-27 audit found ERBench's log(u, 10) / log(w, 10) written as
0.434*log(u)/0.434*log(w), a product), and so does an infix reader that reads a spelling otherwise than the authors
meant it. So the raw formula is evaluated as sympy reads it, the prepared formula as SimpliPy reads it (the engine's
infix reader and realization, the path every catalog truth takes), both on the same points; an entry whose prepared
formula differs from its raw formula is refused, unless the difference is expected and listed with its reason in
tags/raw_vs_prepared_allowed.json (catalog, problem ids, reason).

The points: each input drawn from its declared range where the entry states one, else from a few fixed boxes; only
points where both formulas are finite and real are compared. An entry with no such point is reported as unchecked,
never passed silently. The two agree at a point when their relative difference is at most RTOL plus ten times the
formula's own float noise there (its largest relative change when every input moves by 1e-12, -1e-12 or 1e-10, at
least ten thousand times the few ulps two evaluation orders differ by): near a pole, under a cancellation or in the
cosine of a huge argument the same formula evaluated in another order differs by more than RTOL, while a misread
formula differs on almost every point by far more than its noise. Up to 1% of the points may differ beyond it (an
intermediate dominated by a constant, such as exp(106 - 0.0092 x), hides its noise from every input probe): a
misreading moves far more.
"""
from __future__ import annotations

import json
import keyword
import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.special
import sympy
from sympy.parsing.sympy_parser import parse_expr

RTOL = 1e-8          # relative agreement asked of the two formulas (both evaluated in float64)
PROBES = (1e-12, -1e-12, 1e-10)   # relative input changes whose effect bounds an ill-conditioned formula's float noise
NOISE_MARGIN = 10.0
MAX_APART = 0.01     # the share of points allowed apart beyond the noise (a value whose noise no probe reaches)
N_POINTS = 256
BOXES = ((0.5, 2.0), (0.1, 10.0), (-2.0, 2.0), (1.0, 100.0))      # tried in turn where no range is declared
ALLOWED_FILE = Path(__file__).resolve().parent / "tags" / "raw_vs_prepared_allowed.json"


@lru_cache(maxsize=1)
def allowed() -> dict[tuple[str, str], str]:
    """(catalog, problem id) -> the reason its prepared formula may differ from its raw formula."""
    if not ALLOWED_FILE.exists():
        return {}
    out = {}
    for row in json.loads(ALLOWED_FILE.read_text()):
        for eq_id in row["ids"]:
            out[(row["catalog"], str(eq_id))] = row["reason"]
    return out


# the heads SimpliPy reads that sympy spells otherwise (as_written.ALIASES), as sympy functions
_SYMPY_ALIASES = {"Abs": sympy.Abs, "abs": sympy.Abs, "log": sympy.log, "ln": sympy.log, "floor": sympy.floor,
                  "arcsin": sympy.asin, "arccos": sympy.acos, "arctan": sympy.atan, "arcsinh": sympy.asinh,
                  "arccosh": sympy.acosh, "arctanh": sympy.atanh, "arctan2": sympy.atan2, "ceiling": sympy.ceiling,
                  "ceil": sympy.ceiling, "div": lambda a, b: a / b, "power": lambda a, b: a ** b,
                  "inverse": lambda a: 1 / a, "inv": lambda a: 1 / a, "Max": sympy.Max, "max": sympy.Max,
                  "Min": sympy.Min, "min": sympy.Min, "Mod": sympy.Mod, "mod": sympy.Mod, "jv": sympy.besselj,
                  "yv": sympy.bessely, "iv": sympy.besseli, "kv": sympy.besselk, "rootn": lambda a, n: a ** (1 / n)}
_NUMPY = {"floor": np.floor, "harmonic": lambda n: scipy.special.digamma(np.asarray(n, float) + 1) + np.euler_gamma}


def _function(text: str, names: list[str], constants: dict[str, float] | None = None) -> Callable:
    """``text`` as sympy reads it (the authors' formula), a numpy function of ``names``."""
    for n in [n for n in names if keyword.iskeyword(n)]:          # an input named lambda: sympy reads a keyword
        text = re.sub(rf"(?<![\w.]){n}(?![\w(])", f"{n}_", text)
        names = [f"{m}_" if m == n else m for m in names]
    local = {n: sympy.Symbol(n) for n in names}
    local.update({k: v for k, v in _SYMPY_ALIASES.items() if k not in local})
    # unevaluated: sympy would distribute a number over a sum and reorder terms, another float evaluation order
    e = parse_expr(text.replace("^", "**"), local_dict=local, evaluate=False)
    if constants:
        e = e.xreplace({sympy.Symbol(k): sympy.Float(repr(v)) for k, v in constants.items()})
    free = {s.name for s in e.free_symbols} - set(names)
    if free:
        raise ValueError(f"free symbols {sorted(free)}")
    if e.has(sympy.Sum):
        e = e.doit()
    # sympy's two-argument log, unevaluated, is its definition (numpy's log takes one argument)
    e = e.replace(lambda n: isinstance(n, sympy.log) and len(n.args) == 2, lambda n: sympy.log(n.args[0]) / sympy.log(n.args[1]))
    return sympy.lambdify([local[n] for n in names], e, modules=[_NUMPY, "numpy", "scipy"])


@lru_cache(maxsize=1)
def _engine():
    from symbolic_data._evaluation import load_engine
    return load_engine(None)


def simplipy_function(text: str, keys: list[str], engine=None) -> Callable:
    """``text`` as SimpliPy reads it: the engine's infix reader, its square roots spelled for the engine, realized and
    compiled exactly as symbolic_data.compile_expression evaluates a catalog truth (no simplification: the value is
    the written formula's)."""
    from simplipy.utils import codify
    from symbolic_data._evaluation import _normalize_prepared, _realization
    from symbolic_data.token_ops import spell_square_roots, written_arity
    engine = engine or _engine()
    arity = written_arity(engine)
    prefix = spell_square_roots(engine.read_infix(_normalize_prepared(text), mask_numbers=False), arity)
    unknown = {t for t in prefix if t not in keys and t not in arity and not _is_leaf_value(t)}
    if unknown:
        raise ValueError(f"SimpliPy reads {sorted(unknown)} as names that are not inputs")
    code = codify(engine.prefix_to_infix(_realization(engine, prefix), realization=True), keys)
    return engine.code_to_lambda(code)


def _is_leaf_value(token: str) -> bool:
    if token in ("np.pi", "np.e", "<constant>"):
        return True
    try:
        float(token)
        return True
    except ValueError:
        return False


def _values(f: Callable, columns: list[np.ndarray]) -> np.ndarray:
    n = len(columns[0])
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        y = np.asarray(f(*columns), dtype=complex)
    y = np.broadcast_to(y.reshape(-1) if y.size == n else y, (n,))
    return np.where(y.imag == 0, y.real, np.nan)


def compare(raw: str, raw_names: list[str], prepared: str, boxes: list[tuple[float, float] | None],
            constants: dict[str, float] | None = None, seed: int = 0, engine=None) -> dict[str, Any]:
    """Evaluate ``raw`` as sympy reads it (over ``raw_names``, ``constants`` substituted) and ``prepared`` as SimpliPy
    reads it (over v1..vN, the same inputs in the same order; ``engine`` defaults to symbolic-data's) on shared
    points; each input is drawn from its ``boxes`` entry, or the fixed BOXES where None.
    Returns {"checked": points compared, "max_rel": the largest relative difference, "ok": agreement}."""
    keys = [f"v{i + 1}" for i in range(len(raw_names))]
    # an input that repeats an earlier name is not in the formula (the formula reads the first one): a placeholder
    unique = [n if n not in raw_names[:i] else f"_repeated_{i}" for i, n in enumerate(raw_names)]
    f_raw = _function(raw, unique, constants)
    f_prep = simplipy_function(prepared, keys, engine)
    rng = np.random.default_rng(seed)
    best: dict[str, Any] = {"checked": 0, "max_rel": float("nan"), "ok": None}
    declared = all(b is not None for b in boxes)
    for fallback, n in ([(None, N_POINTS), (None, 16 * N_POINTS)] if declared else [(f, N_POINTS) for f in BOXES]):
        cols = [rng.uniform(*(box if box is not None else fallback), n) for box in boxes]
        y_raw, y_prep = _values(f_raw, cols), _values(f_prep, cols)
        both = np.isfinite(y_raw) & np.isfinite(y_prep)
        if both.sum() >= 8:
            scale = np.maximum(np.abs(y_raw[both]), np.abs(y_prep[both]))
            scale = np.where(scale > 0, scale, 1.0)
            rel = np.abs(y_raw[both] - y_prep[both]) / scale
            # the formula's own float noise: its largest change when every input moves by one of PROBES (relative), far
            # above the few ulps two evaluation orders differ by; a difference within NOISE_MARGIN times it is the
            # formula's conditioning (cos of exp(106) is any value in [-1, 1]), not a misreading
            noise = np.zeros(int(both.sum()))
            for probe in PROBES:
                y_probe = _values(f_raw, [c * (1 + probe) for c in cols])[both]
                noise = np.maximum(noise, np.where(np.isfinite(y_probe), np.abs(y_probe - y_raw[both]) / scale, np.inf))
            one_sided = int((np.isfinite(y_raw) != np.isfinite(y_prep)).sum())
            apart = int((rel > RTOL + NOISE_MARGIN * noise).sum())
            return {"checked": int(both.sum()), "max_rel": float(rel.max()), "one_sided": one_sided,
                    "ill_conditioned": int((noise > RTOL).sum()), "apart": apart,
                    "ok": bool(apart <= MAX_APART * both.sum())}
    return best


class GateError(ValueError):
    """A prepared formula that does not compute its raw formula, with no listed reason: the build stops."""


def gate(catalog: str, eq_id: str, raw: str, raw_names: list[str], prepared: str,
         boxes: list[tuple[float, float] | None], constants: dict[str, float] | None = None, engine=None) -> dict[str, Any]:
    """``compare`` with the allow-list applied: raises GateError for a difference no listed reason covers; returns the
    comparison (with ``allowed`` set to the reason where one applies)."""
    result = compare(raw, raw_names, prepared, boxes, constants, engine=engine)
    reason = allowed().get((catalog, str(eq_id)))
    if reason:
        result["allowed"] = reason
    elif result["ok"] is False:
        raise GateError(f"{catalog}:{eq_id}: prepared formula differs from the raw formula (max relative difference "
                        f"{result['max_rel']:.3g} on {result['checked']} points): {prepared[:120]!r} vs {raw[:120]!r}")
    return result


def box_of(spec: dict[str, Any]) -> tuple[float, float] | None:
    """The range an input's catalog spec declares: a fastsrb ``sample_range``, or a choice/uniform/normal ``dist``."""
    if spec.get("sample_range"):
        lo, hi = (float(v) for v in spec["sample_range"][:2])
        return (lo, hi) if spec.get("sample_type", ["uni"])[1:2] != ["pos_neg"] else (-hi, hi)
    dist = spec.get("dist") or {}
    kw = dist.get("kwargs") or {}
    if dist.get("name") == "choice" and kw.get("values"):
        return (float(min(kw["values"])), float(max(kw["values"])))
    if dist.get("name") == "uniform":
        return (float(kw.get("low", 0.0)), float(kw.get("high", 1.0)))
    if dist.get("name") == "normal":
        loc, scale = float(kw.get("loc", 0.0)), float(kw.get("scale", 1.0))
        return (loc - 2 * scale, loc + 2 * scale)
    return None


def names_in(text: str, names: list[str]) -> list[str]:
    """The names of ``names`` that ``text`` uses (whole words)."""
    return [n for n in names if re.search(rf"(?<![\w.]){re.escape(n)}(?!\w)", text)]
