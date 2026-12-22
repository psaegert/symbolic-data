"""Order-2 rate laws of the derivation prior (``symbolic_data.derivation.derive``): y'' = Uc (y - r) + Vc y' + S, from
its start at t = 0. The times a law is solved for, the case its terms fix, and laws whose terms cancel."""
from fractions import Fraction as Fr

import mpmath
import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X


def _q(i):
    return ("q", i)


def _T(sign, *factors, coef=None):
    """A term: sign * coef * the product of the factors (quantity, exponent)."""
    return ("T", sign, coef, [(_q(i), Fr(a)) for i, a in factors])


def _law(terms, role="dependent", form="cos", r=None, regime="complex", param=None):
    """An order-2 law of y = q1 and t = q0 (or y = q0 and t = q1 in the dependent role). terms: (dependence, term)."""
    y, t = (0, 1) if role == "dependent" else (1, 0)
    d = {"y": _q(y), "t": _q(t), "r": r, "terms": [(dep, Fr(1 if dep != "src" else 0), Fr(0), T) for dep, T in terms],
         "param": param, "regime": regime, "form": form, "A": _q(3), "B": _q(4), "phi": _q(5)}
    return ("R2", _q(0), role, d)


def _value(n, env):
    """An expression node at a point (mpmath), None where it is not real."""
    k = n[0]
    if k == "n":
        return mpmath.mpf(n[1].numerator) / n[1].denominator if isinstance(n[1], Fr) else mpmath.mpf(n[1])
    if k == "pi":
        return +mpmath.pi
    if k == "s":
        return env[n[1]]
    parts = [_value(c, env) for c in (n[1] if k in ("+", "*") else n[1:3] if k == "^" else n[2:3])]
    if any(p is None for p in parts):
        return None
    if k == "+":
        return mpmath.fsum(parts)
    if k == "*":
        return mpmath.fprod(parts)
    try:
        if k == "^" and n[2] == ("n", Fr(1, 3)):               # written rootn: real for a negative base
            v = mpmath.sign(parts[0]) * mpmath.cbrt(abs(parts[0]))
        else:
            v = parts[0] ** parts[1] if k == "^" else abs(parts[0]) if n[1] == "abs" else getattr(mpmath, n[1])(parts[0])
    except (ZeroDivisionError, OverflowError, ValueError):
        return None
    return v if isinstance(v, mpmath.mpf) and mpmath.isfinite(v) else None


def _points(e, rng, n, extra=()):
    """n points (positive quantities over four decades) at which e is real, with e's value."""
    out, qs = [], sorted(X.symbols(e) | set(extra))
    for _ in range(40 * n):
        env = {q: mpmath.mpf(float(10 ** rng.uniform(-2, 2))) for q in qs}
        v = _value(e.n, env)
        if v is not None:
            out.append((env, v))
        if len(out) == n:
            break
    return out


# ---------------------------------------------------------------- a law solved for its time
RESTORING, REPELLING = ("u", _T(-1, (2, 1))), ("u", _T(1, (2, 1)))


@pytest.mark.parametrize("force, form, r, source, kept", [
    (RESTORING, "cos", None, None, True),                      # acos(y / A) / w: the first passage from the top
    (RESTORING, "cos", _T(1, (6, 1)), None, True),             # ... below the equilibrium too
    (RESTORING, "sin", None, None, True),                      # asin(y / A) / w, with y and A positive
    (RESTORING, "sin", None, _T(-1, (6, 1)), True),            # y - (-S / w^2): a sum of positive parts
    (RESTORING, "sin", None, _T(1, (6, 1)), False),            # y - S / w^2 can be negative
    (RESTORING, "sin", _T(1, (6, 1)), None, False),            # y - r can be negative
    (RESTORING, "phase", None, None, False),                   # (acos(y / A) - phi) / w: phi can pass acos
    (REPELLING, "cos", None, None, True),                      # acosh(y / A) / k
    (REPELLING, "cos", _T(1, (6, 1)), None, True),
    (REPELLING, "sin", None, None, True)])                     # asinh(y / A) / k, with y and A positive
def test_a_time_is_kept_only_where_it_is_the_first_from_the_start_on(force, form, r, source, kept):
    """An order-2 law solved for t gives the principal time. An oscillation is kept where that time never lies before
    the start; there it is also the first time the solution takes the value."""
    terms = [force] + ([("src", source)] if source else [])
    tr = _law(terms, role="independent", form=form, r=r)
    if not kept:
        with pytest.raises(D.Unsolvable, match="before the law's start"):
            D.ex_r2(tr)
        return
    e = D.ex_r2(tr)
    d = tr[3]
    y = D.ex_r2(("R2", d["y"], "dependent", d))                # the law's own solution y(t), t = q0
    points = _points(e, np.random.default_rng(3), 30, extra=X.symbols(y) - {0})
    assert len(points) >= 20
    for env, t in points:
        assert t >= 0
        at = [_value(y.n, {**env, 0: t * k / 200}) - env[1] for k in range(1, 201)]
        assert abs(at[-1]) < 1e-9 * (abs(env[1]) + 1)
        assert all(a * at[0] > 0 for a in at[:-1])             # not taken earlier: the first time from the start on


def _state(first, second, sign):
    """y = first + sign * second, a law for the state q1."""
    return ("BAL", _q(1), "subject", [_T(-1, (1, 1)), _T(1, (first, 1)), _T(sign, (second, 1))])


def test_a_time_is_decided_once_the_laws_of_its_quantities_are_in():
    """y = A sin(w t) solved for t is kept for a positive y. Where y has a law of its own, that law's sign decides: a
    difference can be negative, so its time can lie before the start; a sum cannot."""
    tr = _law([RESTORING], role="independent", form="sin")
    e = D.execute(("SUB", tr, [(1, _state(7, 8, 1))]))
    assert all(t >= 0 for _, t in _points(e, np.random.default_rng(4), 20))
    with pytest.raises(D.Unsolvable, match="before the law's start"):
        D.execute(("SUB", tr, [(1, _state(7, 8, -1))]))


@pytest.mark.parametrize("terms, form, r", [
    ([REPELLING], "sin", _T(1, (6, 1))),                       # r + A sinh(k t): asinh((y - r) / A) / k
    ([("v", _T(-1, (2, 1)))], "cos", None)])                   # A + B exp(-k t): log(B / (y - A)) / k
def test_a_time_before_the_start_is_kept_where_the_law_takes_each_value_once(terms, form, r):
    """These laws give a time before the start for some values. The solution never takes such a value from the start on,
    so the formula misses no time: it is kept, also where the state has a law whose sign is open."""
    tr = _law(terms, role="independent", form=form, r=r)
    e, d = D.ex_r2(tr), tr[3]
    y = D.ex_r2(("R2", d["y"], "dependent", d))                # the law's own solution y(t), t = q0
    before = [(env, t) for env, t in _points(e, np.random.default_rng(3), 60, extra=X.symbols(y) - {0}) if t < 0]
    assert len(before) >= 10
    for env, t in before:
        off = lambda s: _value(y.n, {**env, 0: s}) - env[1]    # noqa: E731
        assert abs(off(t)) < 1e-9 * (abs(env[1]) + 1)
        later = [off(-t * 2.0 ** k) for k in range(-20, 9)]    # from the start to 256 times as far on the other side
        assert all(v * off(mpmath.mpf(0)) > 0 for v in later)
    D.execute(("SUB", tr, [(1, _state(7, 8, -1))]))            # y = q7 - q8


def _time_laws(tr, e):
    """The oscillations solved for their time, each with its formula in the draw's leaves."""
    memo = {}
    D.execute(tr, memo_out=memo)
    for n in D._law_nodes(tr):
        if n[0] == "R2" and n[2] == "independent" and D.plan2(n[3])["case"] == "osc":
            q = n[1][1]
            yield D._resolve(memo[q], memo) if q in memo else e


def test_no_drawn_time_of_an_oscillation_lies_before_its_start():
    """Draws whose root is an order-2 law solved for its time."""
    laws = 0
    for i in range(60):
        try:
            tr, e, _, _ = D.sample(np.random.default_rng([31, i]), order={**D.W["order"], "root": {2: 1.0}},
                                   role_rate={"independent": 1.0})
        except D.REFUSED:
            continue
        for time in _time_laws(tr, e):
            laws += 1
            assert all(t >= 0 for _, t in _points(time, np.random.default_rng([32, i]), 12))
    assert laws >= 15
