"""Where a written formula is real: odd roots written as principal powers, a phase start that meets a partial-fraction
integral, the replay checker's floors for "no real formula" (a literal's rounding, the working precision's rounding),
a quadratic rate whose signs decide its roots, and a drawn regime's case recorded as a premise, each with controls that
must still fail."""
from fractions import Fraction as Fr

import mpmath
import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import replay as R


# ---------------------------------------------------------------- odd roots written as principal powers
@pytest.mark.parametrize("e,principal", [
    (5, True), (-5, True), (7, True), (Fr(3, 5), True), (Fr(5, 3), True), (Fr(-3, 5), True),
    (3, False), (-3, False), (1, False), (Fr(1, 3), False), (Fr(1, 5), False), (2, False), (Fr(1, 2), False),
    (Fr(2, 3), False), (Fr(2, 5), False)])
def test_principal_odd_root_marks_the_odd_inverses_the_vocabulary_writes_as_principal_powers(e, principal):
    """b^e = R with e of odd numerator and odd denominator has a real b for R < 0. Its inverse R^(1/e) is written as
    rootn(R, 3) for e = +-3 (real for R < 0) and as an integer power for |numerator| = 1; every other one is a
    principal power, not real for R < 0."""
    assert X.principal_odd_root(X.number(e)) is principal


@pytest.fixture
def roots(monkeypatch):
    out = []
    monkeypatch.setattr(X, "ROOTS", out)
    return out


def test_a_principal_odd_root_records_its_radicand(roots):
    """b^5 = q2 solved for b = q1 - 5 at a start where b > 0 (q1 = 7): q2^(1/5), with q2 recorded, since the written
    root is real only for q2 > 0."""
    r = X._root(X.Q(1) - X.number(5), X.number(5), X.Q(2), 1, X.number(7))
    assert X.prefix(r, None) == X.prefix(X.power(X.Q(2), X.number(Fr(1, 5))), None)
    assert [X.prefix(z, None) for z in roots] == [X.prefix(X.Q(2), None)]


def test_a_start_where_the_base_of_a_principal_odd_root_is_negative_is_refused_by_name(roots):
    """At q1 = 2 the base q1 - 5 is -3: b^5 = q2 has its real root there, but the written q2^(1/5) is not real. The
    isolation is refused (NotIsolable), so the draw is redrawn instead of carrying a formula wrong at its start."""
    with pytest.raises(X.NotIsolable, match="odd root"):
        X._root(X.Q(1) - X.number(5), X.number(5), X.Q(2), 1, X.number(2))


def test_a_cube_root_is_written_real_and_records_nothing(roots):
    """b^3 = q2 is solved by rootn(q2, 3), real for q2 < 0: no record and no refusal at a negative start."""
    X._root(X.Q(1) - X.number(5), X.number(3), X.Q(2), 1, X.number(2))
    assert roots == []


def test_a_drawn_principal_odd_root_is_real_where_its_law_is(monkeypatch):
    """A seeded draw whose law solves b^5 = R with b < 0 at its start: before the radicand was recorded and such a
    start refused, its written R^(1/5) was not real at every point of that law (the checker failed it as "no real
    formula" at 16 points: the control). Now the draw passes. Rates under a square root and powers -2 of the state,
    which lead to such a root, are drawn more often than by default."""
    def check():
        tr = D.sample(np.random.default_rng([31, 332]), bind_units=True, angle=1.0, approx=1.0, order={**D.W["order"], "root": {1: 1.0}},
                      subject_exp={1: 0.5, Fr(1, 2): 0.5}, factor_exp={1: 0.6, -2: 0.4})[0]
        r = R.check(tr, None, rng=np.random.default_rng([32, 332]))
        return r["verdict"], sum(L["checks"].get("no real formula", [0, 0])[1] for L in r["laws"])
    assert check() == ("pass", 0)
    monkeypatch.setattr(X, "principal_odd_root", lambda e: False)
    assert check() == ("fail", 16)


# ---------------------------------------------------------------- a phase start meeting a partial-fraction integral
def test_a_phase_start_meeting_a_partial_fraction_integral_is_refused_and_the_premise_kept(monkeypatch):
    """A seeded draw whose premise flip test puts a phase start into a law whose integral is a partial fraction.
    Before, that raised a TypeError out of the generator. Now the flipped isolation is refused by name, which the
    flip test reads as "the premise changes the law", so the premise is kept and the draw completes."""
    refused = []
    solve = D._solve

    def spy(*a, **k):
        try:
            return solve(*a, **k)
        except X.NotIsolable as ex:
            refused.append(str(ex))
            raise
    monkeypatch.setattr(D, "_solve", spy)
    tr, e, toks, names = D.sample(np.random.default_rng([41, 7438]), bind_units=True, angle=1.0, n_names=24)
    assert any("partial-fraction" in m for m in refused)
    assert D.premises(tr).get(0)


# ---------------------------------------------------------------- the checker: "no real formula" and its floors
_BALANCE = ("BAL", ("q", 0), "subject", [
    ("T", -1, None, [(("q", 0), Fr(2))]), ("T", 1, None, [(("q", 1), Fr(2))]),
    ("T", 1, ("c", "exact", Fr(5, 2)), [(("q", 2), Fr(1))])])
_Q1 = ("s", 1)
_MINUS_Q1 = ("*", (("n", Fr(-1)), _Q1))
_EXP_LOG = ("+", (("f", "exp", ("f", "log", _Q1)), _MINUS_Q1))        # 0 in exact arithmetic, rounded either way
_CUBED = ("+", (("^", ("^", _Q1, ("n", Fr(1, 3))), ("n", Fr(3))), _MINUS_Q1))
_TINY = ("*", (("n", -1e-50), _Q1))
_ONE_BY_LITERALS = ("*", (("n", 0.1), ("n", 10.0)))                   # 1 + 5.6e-17 after the literals' rounding


def _sqrt(n):
    return ("^", n, ("n", Fr(1, 2)))


def _planted(term, seed):
    """The balance -q0^2 + q1^2 + 5/2 q2 = 0, solved for q0, with 0 * term added to the solution (raw nodes, no
    folding): the formula's value is unchanged where term is real, and it is not real where term is not."""
    ctx = R.Context(_BALANCE)
    ctx.sol[0] = X.E(("+", (ctx.sol[0].n, ("*", (("n", Fr(0)), term)))))
    ctx.e = ctx.sol[0]
    return R.check(_BALANCE, rng=np.random.default_rng(seed), ctx=ctx, extra_points=50)["laws"][0]


@pytest.mark.parametrize("name,term,seed", [
    ("a radicand 1e-6 q1 below 0", _sqrt(("*", (("n", -1e-6), _Q1))), 3),
    ("a radicand 1e-50 q1 below 0", _sqrt(_TINY), 3),
    ("an exact-zero radicand less 1e-50 q1", _sqrt(("+", _EXP_LOG[1] + (_TINY,))), 3),
    ("another exact-zero radicand less 1e-50 q1", _sqrt(("+", _CUBED[1] + (_TINY,))), 3),
    ("atanh 1e-6 past its band", ("f", "atanh", ("+", (_ONE_BY_LITERALS, ("n", 1e-6)))), 3)])
def test_a_formula_not_real_beyond_both_roundings_still_fails(no_float_cap, name, term, seed):
    """Controls: a formula not real by more than a literal's rounding (1e-15 relative) and by more than the working
    precision's (shrinking with the digits) fails as "no real formula", with no point left undecided by either
    floor."""
    law = _planted(term, seed)
    assert law["verdict"] == "fail" and law["checks"]["no real formula"][1] > 0, name
    assert not any(k.startswith("no real formula") for k in law["undecided"]), name


def test_a_formula_past_its_band_by_a_literal_s_rounding_alone_is_undecided(no_float_cap):
    """atanh(0.1 * 10.0): the two literals round to a product 5.6e-17 above 1, so the formula is not real at any
    point, though in exact arithmetic it is atanh(1)'s edge. Moving one literal by its rounding (1e-15 relative) makes
    it real: every point is undecided as "no real formula: float", none fails."""
    law = _planted(("f", "atanh", _ONE_BY_LITERALS), 3)
    assert law["verdict"] == "undecided" and "no real formula" not in law["checks"]
    assert law["undecided"] == {"no real formula: float": law["points"]}


@pytest.mark.parametrize("radicand", [_EXP_LOG, _CUBED])
def test_a_radicand_zero_but_for_the_working_precision_is_undecided(no_float_cap, radicand):
    """exp(log q1) - q1 and (q1^(1/3))^3 - q1 are 0 in exact arithmetic and carry no float literal. At one of this
    seed's points they round below 0 at every rung of the precision ladder (-3e-643 at 640 digits), and at 2p + 64
    bits the residue shrinks by far more than 2^(p/2): the point is undecided as "no real formula: precision edge",
    counted apart from the literal floor's "float", and the law does not fail."""
    law = _planted(_sqrt(radicand), 3)
    assert law["verdict"] == "undecided" and "no real formula" not in law["checks"]
    assert law["undecided"] == {"no real formula: precision edge": 1}


@pytest.fixture
def no_float_cap(monkeypatch):
    monkeypatch.setitem(R.FLOAT_EVALS, "n", 0)
    monkeypatch.setitem(R.FLOAT_EVALS, "cap", None)


def test_a_residue_shrinks_with_the_digits_and_a_true_negative_does_not():
    """The precision test itself: at 40 digits, exp(log q1) - q1 at q1 = 1/70 is -3e-41 or so; at 2p + 64 bits it is
    smaller by far more than 2^(p/2). -1e-50 q1 keeps its value."""
    env = {1: mpmath.mpf(1) / 70}
    with mpmath.workdps(40):
        b = R.value(_EXP_LOG, env)
        assert b < 0 and R._residue(_EXP_LOG, env, b)
        t = R.value(_TINY, env)
        assert t < 0 and not R._residue(_TINY, env, t)


# ---------------------------------------------------------------- a quadratic rate whose signs decide its roots
def _T(sign, *qs):
    return ("T", sign, None, [(("q", q), Fr(1)) for q in qs])


@pytest.mark.parametrize("regime", ["complex", "double", "real"])
@pytest.mark.parametrize("m", [Fr(-1), Fr(-1, 2)])
@pytest.mark.parametrize("c0,c2", [(1, -1), (-1, 1)])
def test_a_quadratic_whose_end_coefficients_differ_in_sign_has_two_real_roots_whatever_the_regime_draw(regime, m, c0, c2):
    """c0 + c1 v + c2 v^2 with c0 c2 < 0 has q = (4 c0 c2 - c1^2) / (4 c2^2) < 0 for every value of the quantities:
    two real roots, decided by the signs. The drawn regime is read only where the signs leave q's sign open."""
    pl = D._integral({0: [_T(c0, 5)], 1: [_T(-1, 2)], 2: [_T(c2)]}, m, regime, False)
    assert pl["sq"] == -1 and not pl["open"]
    assert pl["name"] in (("atanh", "ratio") if m == -1 else ("acosh",) if c2 > 0 else ("asin",))
    open_pl = D._integral({0: [_T(1, 5)], 1: [_T(-1, 2)], 2: [_T(1)]}, m, regime, False) if c2 > 0 or m == -1 else None
    if open_pl is not None:                                            # c0 c2 > 0: q's sign open, the regime decides
        assert open_pl["open"] and open_pl["sq"] == {"complex": 1, "real": -1, "double": 0}[regime]


def test_a_drawn_complex_regime_on_a_quadratic_with_real_roots_gives_a_real_formula_that_holds():
    """y' = -q2 y + q5 - y^2 with the regime drawn complex: the formula is the two-root (tanh) solution, real at the
    checker's points, and the law passes (taking the drawn regime made it atan of q^(-1/2) with q < 0, real nowhere)."""
    d = {"y": ("q", 3), "t": ("q", 4), "p": Fr(1), "r": None, "param": None, "regime": "complex", "tanh": True,
         "terms": [(Fr(1), Fr(0), _T(-1, 2)), (Fr(0), Fr(0), _T(1, 5)), (Fr(2), Fr(0), _T(-1))]}
    pt = D.plans(d)[0]
    assert pt["sq"] == -1
    d["phase"] = pt["name"] in D.PHASE
    d["y0"], d["t0"] = (None if d["phase"] else ("q", 6)), ("q", 7)
    tr = ("R1", ("q", 3), "dependent", d)
    out = R.check(tr, D.execute(tr), rng=np.random.default_rng(0))
    assert out["verdict"] == "pass", out


# ---------------------------------------------------------------- a drawn regime's case recorded as a premise
def _premise_signs(tr, law, envs):
    """The signs of law's recorded premises at each env ({quantity: value})."""
    zs = D.premises(tr).get(law, [])
    return [[mpmath.sign(R.value(z.n, {q: mpmath.mpf(v) for q, v in env.items()})) for z in zs] for env in envs]


def _r2(regime, terms, form="cos"):
    q = lambda k: ("q", k)  # noqa: E731
    d = {"y": q(0), "t": q(1), "r": None, "param": None, "regime": regime, "A": q(6), "B": q(7), "phi": None,
         "form": form, "terms": terms}
    return ("R2", q(0), "dependent", d)


_MIXED = [("u", Fr(1), Fr(0), _T(-1, 2)), ("u", Fr(1), Fr(0), _T(1, 3))]          # Uc = -q2 + q3: sign open
_DRAG = [("u", Fr(1), Fr(0), _T(-1, 2)), ("v", Fr(1), Fr(0), _T(-1, 3))]          # Uc = -q2, Vc = -q3


@pytest.mark.parametrize("regime,terms,case,holds,fails", [
    ("complex", _MIXED, "osc", {2: 3, 3: 1}, {2: 1, 3: 3}),                        # -Uc = q2 - q3 > 0
    ("real", _MIXED, "hyp", {2: 1, 3: 3}, {2: 3, 3: 1}),                           # Uc = q3 - q2 > 0
    ("complex", _DRAG, "damped", {2: 3, 3: 1}, {2: 1, 3: 3}),                      # q2 - q3^2/4 > 0
    ("real", _DRAG, "real", {2: 1, 3: 3}, {2: 3, 3: 1})])                          # q3^2/4 - q2 > 0
def test_an_order_2_case_the_regime_drew_records_its_condition_as_a_premise(regime, terms, case, holds, fails):
    """Where the terms' signs leave the order-2 case open, the regime draws it, and the formula is that case's: real
    only where its condition holds (the radicand of its frequency or growth rate). The condition is recorded as the
    law's premise: positive where the case holds, negative where the law's solution is of another case."""
    tr = _r2(regime, terms)
    assert D.plan2(tr[3])["case"] == case and D.plan2(tr[3])["open"]
    signs = _premise_signs(tr, 0, [holds, fails])
    assert signs == [[1], [-1]], signs


@pytest.mark.parametrize("regime", ["complex", "real"])
def test_an_order_2_case_the_signs_decide_records_no_regime_premise(regime):
    """y'' = -q2 y (restoring, no drag) is an oscillation whatever the regime draw: no premise."""
    tr = _r2(regime, [("u", Fr(1), Fr(0), _T(-1, 2))])
    assert D.plan2(tr[3])["case"] == "osc" and not D.plan2(tr[3])["open"]
    assert D.premises(tr).get(0, []) == []


def test_a_drawn_double_root_records_nothing():
    """A double root drawn where the signs leave the case open holds by construction (critical() sets the restoring
    coefficient to c1^2/4), not by chance: no condition is recorded."""
    tr = _r2("double", [("u", Fr(1), Fr(0), _T(-1, 2)), ("v", Fr(1), Fr(0), _T(-1, 3))])
    tr = (tr[0], tr[1], tr[2], {**tr[3], "terms": D.critical(tr[3]["terms"], None)})
    assert D.plan2(tr[3])["case"] == "double"
    assert D.premises(tr).get(0, []) == []


@pytest.mark.parametrize("regime,holds,fails", [
    ("complex", {2: 3, 5: 1, 6: 1}, {2: 1, 5: 3, 6: 1}),                           # q = (4 q2 q6 - q5^2)/(4 q6^2) > 0
    ("real", {2: 1, 5: 3, 6: 1}, {2: 3, 5: 1, 6: 1})])                              # -q > 0
def test_an_order_1_quadratic_regime_the_draw_decided_records_its_condition_as_a_premise(regime, holds, fails):
    """y' = q2 - q5 y + q6 y^2 has c0 c2 > 0, so the sign of q is open and the regime draws the case: atan of
    q^(-1/2) (complex) or the two-root form (real), each real only where its sign of q holds. That sign is recorded."""
    d = {"y": ("q", 3), "t": ("q", 4), "p": Fr(1), "r": None, "param": None, "regime": regime, "tanh": True,
         "terms": [(Fr(0), Fr(0), _T(1, 2)), (Fr(1), Fr(0), _T(-1, 5)), (Fr(2), Fr(0), _T(1, 6))]}
    py = D.plans(d)[0]
    assert py["open"]
    d["phase"] = py["name"] in D.PHASE
    d["y0"], d["t0"] = (None if d["phase"] else ("q", 8)), ("q", 9)
    tr = ("R1", ("q", 3), "dependent", d)
    signs = _premise_signs(tr, 3, [holds, fails])
    assert signs == [[1], [-1]], signs


def test_a_point_outside_the_drawn_case_is_counted_outside_its_premise():
    """The oscillation y'' = (-q2 + q3) y at the checker's points: where q3 > q2 the law's solution grows (another
    case), the formula's frequency is not real, and the point is counted outside the premise, not as a point where
    the law has no real solution."""
    tr = _r2("complex", _MIXED)
    out = R.check(tr, D.execute(tr), rng=np.random.default_rng(3))
    (law,) = out["laws"]
    assert law["outside"] > 0 and "no real solution" not in law["premise"], law
