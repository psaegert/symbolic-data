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


@pytest.mark.parametrize("force, form", [(RESTORING, "cos"), (RESTORING, "sin"), (REPELLING, "cos"), (REPELLING, "sin")])
def test_the_case_of_a_law_solved_for_its_time_is_asked_once(force, form):
    """The sign a law reads its case from is a decision, which the flip test numbers and reverses by its number. Asking
    whether the time can lie before the start must not ask for the case again: it would count one decision twice."""
    D.ASSUME.update(on=True, calls=[], marks=[])
    try:
        D.execute(_law([force], role="independent", form=form))
        assert [law for law, _, _, _ in D.ASSUME["calls"]] == [0]
    finally:
        D.ASSUME.update(on=False, calls=[], marks=None, asked=set(), roots=[])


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


# ---------------------------------------------------------------- the case of a law, from its collected terms
def _c(kind, v):
    return ("c", kind, v)


def _drawn(monkeypatch, terms, regime, form="cos", role="dependent", **law):
    """The order-2 law that the generator draws with these terms and this regime (_rate2, the terms given)."""
    g = D.Gen(np.random.default_rng(0), p_ref=0.0, regime={regime: 1.0}, sup_form={form: 1.0})
    out = g.newq(D.Z)
    qs = [g.newq(D.Z) for _ in range(2, 9)]                    # q1.. : the quantities the terms name
    assert qs[0] == 1
    given = [(dep, Fr(1 if dep != "src" else 0), Fr(0), T) for dep, T in terms]
    monkeypatch.setattr(g, "pois", lambda lam: len(given) - 1)
    monkeypatch.setattr(g, "force_term", lambda *a: given.pop(0))
    return g._rate2(D.Z, out, role, None)


Q2 = {"damping": ("v", _T(-1, (1, -1))), "fit": ("v", _T(-1, (1, -1), coef=_c("fit", 1.7))),
      "strong": ("v", _T(-1, (1, -1), coef=_c("exact", Fr(3)))), "pi": ("v", _T(-1, (1, -1), coef=_c("pi", (Fr(1), Fr(1))))),
      "twice": ("v", _T(-1, (1, -1), coef=_c("exact", Fr(2)))), "spring": ("u", _T(-1, (1, -2))),
      "spring2": ("u", _T(-1, (1, -2), coef=_c("exact", Fr(2)))), "push": ("u", _T(1, (1, -2), coef=_c("exact", Fr(3)))),
      "other": ("u", _T(-1, (2, 1))), "source": ("src", _T(1, (3, 1)))}


@pytest.mark.parametrize("terms, case", [
    (("damping", "spring"), "damped"),                         # 1/(4 q^2) - 1/q^2 = -3/(4 q^2)
    (("damping", "spring", "other"), "damped"),                # -3/(4 q^2) - q2
    (("fit", "spring"), "damped"),                             # (1.7^2/4 - 1)/q^2 = -0.2775/q^2
    (("strong", "spring"), "real"),                            # 9/(4 q^2) - 1/q^2 = 5/(4 q^2)
    (("pi", "spring2"), "real"),                               # (pi^2/4 - 2)/q^2, pi^2/4 = 2.467
    (("pi", "spring2", "spring"), "damped"),                   # (pi^2/4 - 3)/q^2
    (("damping", "damping", "damping", "spring"), "real"),     # the damping terms summed first: 9/(4 q^2) - 1/q^2
    (("damping", "spring", "push"), "real"),                   # the restoring terms collect to +2/q^2
    (("twice", "spring"), "double"),                           # 4/(4 q^2) - 1/q^2 = 0
    (("spring", "push"), "hyp"),                               # no damping: +2/q^2, a growth
    (("spring2", "spring", "push", "spring"), "osc"),          # -1/q^2, an oscillation
])
@pytest.mark.parametrize("regime", ["complex", "real", "double"])
def test_a_case_its_collected_terms_fix_is_not_drawn(monkeypatch, terms, case, regime):
    """Where the discriminant c1^2/4 - c0 has one sign for all positive quantities once it is multiplied out and
    collected, that sign is the law's case, whatever regime was drawn: at the draw, and again wherever it is executed."""
    tr = _drawn(monkeypatch, [Q2[k] for k in terms], regime)
    assert D.plan2(tr[3])["case"] == case
    e = D.execute(tr)
    points = _points(e, np.random.default_rng(1), 20)          # the formula is real for positive quantities
    assert len(points) == 20
    if case != "double":                                       # (a double root is written critical: critical())
        assert [T for _, _, _, T in tr[3]["terms"]] == [Q2[k][1] for k in terms]


@pytest.mark.parametrize("terms", [("damping", "other"), ("damping", "spring2", "push", "other")])
def test_a_case_its_collected_terms_leave_open_is_drawn(monkeypatch, terms):
    """1/(4 q^2) - q2 has either sign, so the drawn regime decides (and records its condition as a premise)."""
    cases = {r: D.plan2(_drawn(monkeypatch, [Q2[k] for k in terms], r)[3])["case"] for r in ("complex", "real", "double")}
    assert cases == {"complex": "damped", "real": "real", "double": "double"}


def test_a_term_of_open_sign_leaves_the_case_open():
    """A restoring term with a factor log(q2) has either sign; its square is not negative."""
    log = (("f", "log", 1, _T(1, (2, 1))), Fr(1))
    T = ("T", -1, None, [log])
    assert D.discriminant_sign({"u": [T]}) is None
    assert D.discriminant_sign({"u": [("T", 1, None, [(log[0], Fr(2))])], "v": [T]}) == 1
    assert D.discriminant_sign({"u": [T, ("T", 1, None, [log])]}) == 0      # the terms cancel, whatever their sign


@pytest.mark.parametrize("kw,i", [({"bind_units": True, "n_names": 24}, 1472), ({"regime": {"double": 1.0}}, 193),
                                  ({"regime": {"double": 1.0}}, 256)])
def test_a_draw_whose_collected_terms_contradict_its_regime_takes_their_case(monkeypatch, kw, i):
    """Draw [77, i] drew two real roots (1472) or a double root for a law whose discriminant is negative for all positive
    quantities: 193 has y'' = -q y - sqrt(q) y', with q/4 - q = -3 q / 4, and 256 has y'' = -y - y'. The first was
    refused, since its condition held nowhere, and the other two had their restoring term replaced by a quarter of it.
    Each is now the damped law its terms make. The control keeps the drawn regime, and shows both faults."""
    def laws():
        tr = D.sample(np.random.default_rng([77, i]), **kw)[0]
        return [n for n in D._law_nodes(tr) if n[0] == "R2" and "v" in D.plan2(n[3])["G"] and "u" in D.plan2(n[3])["G"]]
    found = laws()
    assert found and all(D.plan2(n[3])["case"] == "damped" and n[3]["regime"] == "complex" for n in found)
    monkeypatch.setattr(D, "CASE_OF", {})
    if "regime" in kw:
        assert any(D.plan2(n[3])["case"] == "double" for n in laws())
    else:
        with pytest.raises(D.EmptyPremise):
            laws()


# ---------------------------------------------------------------- terms that cancel
@pytest.mark.parametrize("dep", ["u", "v", "src"])
def test_a_force_law_whose_terms_of_one_kind_cancel_is_refused(dep):
    """y'' = -q2 y - q6 y' + q7 with one more pair of terms: q8 y - q8 y (or y', or a source) leaves no such term, which
    the solver must not take for a restoring force, a damping or a source. Refused, as an order-1 law is; a pair that
    does not cancel solves."""
    rest = [t for t in [("u", _T(-1, (2, 1))), ("v", _T(-1, (6, 1))), ("src", _T(1, (7, 1)))] if t[0] != dep]
    D.ex(_law(rest + [(dep, _T(1, (8, 1))), (dep, _T(-1, (9, 1)))]))
    with pytest.raises(D.Unsolvable, match="terms of equal exponents cancel"):
        D.ex(_law(rest + [(dep, _T(1, (8, 1))), (dep, _T(-1, (8, 1)))]))


def _same(a, b):
    """q_a = q_b, a law for q_a that makes the two quantities one."""
    return ("BAL", _q(a), "subject", [_T(-1, (a, 1)), _T(1, (b, 1))])


@pytest.mark.parametrize("dep,refused", [("u", True), ("v", True), ("src", False)])
def test_a_force_law_whose_terms_cancel_once_the_laws_are_in_is_refused(dep, refused):
    """The pair q8 - q9 with q8 = q9 from another law: a restoring force or a damping that is 0 is refused (ZeroRate). A
    source that is 0 leaves the oscillation about r, and is kept, as a group of an order-1 law that vanishes beside
    others is."""
    rest = [t for t in [("u", _T(-1, (2, 1))), ("v", _T(-1, (6, 1))), ("src", _T(1, (7, 1)))] if t[0] != dep]
    tr = ("SUB", _law(rest + [(dep, _T(1, (8, 1))), (dep, _T(-1, (9, 1)))]), [(8, _same(8, 9))])
    if refused:
        with pytest.raises(D.ZeroRate):
            D.execute(tr)
    else:
        e = D.execute(tr)
        assert not {8, 9} & X.symbols(e)


def test_a_force_that_is_zero_altogether_is_refused():
    """y'' = q8 - q9 with q8 = q9: no force at all, refused as an order-1 law whose rate is 0."""
    with pytest.raises(D.ZeroRate):
        D.execute(("SUB", _law([("src", _T(1, (8, 1))), ("src", _T(-1, (9, 1)))]), [(8, _same(8, 9))]))
