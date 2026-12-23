"""Constructions of the derivation generator that make a drawn law hold as written: an integral on the start's own
side and branch, no rate that is identically zero, no start on an obstacle of the rate, balances that have a solution,
double roots that are exact as written. Each is pinned on a draw it repairs, with the old construction as the control
the test must fail on."""
from fractions import Fraction as Fr

import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N
from symbolic_data.derivation import replay as R

DRAW, CHECK = 41, 6                                            # the rng streams of the draws below: [DRAW, i], [CHECK, i]


def _check(tr, e, i):
    return R.check(tr, e, rng=np.random.default_rng([CHECK, i]))


def _laws(tr, e, pred):
    ctx = R.Context(tr, e)
    return ctx, [q for q, n in ctx.rel.items() if pred(n)]


@pytest.mark.parametrize("fixed", [True, False])
def test_a_termwise_integral_of_one_over_v_is_log_abs_v(monkeypatch, fixed):
    """The termwise row integrates v^-1 to log|v|, which holds on either side of 0: a start below 0 integrates on its
    own side. log v is not real there (the control)."""
    if not fixed:
        monkeypatch.setattr(D, "_log_abs", lambda v: X.F("log", v))
    tr, e = N.sample(np.random.default_rng([DRAW, 1280]))[:2]
    r = _check(tr, e, 1280)
    assert r["verdict"] == ("pass" if fixed else "fail")


@pytest.mark.parametrize("sampler,i", [(lambda rng: D.sample(rng, bind_units=True), 1108),
                                       (lambda rng: N.sample(rng, bind_units=True), 440)])
def test_a_rate_law_whose_rate_is_identically_zero_is_refused(monkeypatch, sampler, i):
    """A rate law whose rate is 0 under the draw's own solutions (its terms cancel once the intermediates are
    substituted) states nothing: refused. The control keeps it: its formula carries a time factor, (q1 - q5)(q3 - q4)
    on the first draw, that is 0 only once the intermediates are substituted, and the checker passes it, since the
    law's own solution through its start stays at the start."""
    with pytest.raises(D.ZeroRate):
        sampler(np.random.default_rng([DRAW, i]))
    monkeypatch.setattr(D, "_zero_rate", lambda node, memo: False)
    tr, e = sampler(np.random.default_rng([DRAW, i]))[:2]
    r = _check(tr, e, i)
    assert r["verdict"] == "pass"


def test_a_rate_law_that_ties_at_points_but_not_identically_is_kept():
    """A tie between drawn leaves at some points is not a zero rate: the draw is kept."""
    tr, e = D.sample(np.random.default_rng([9, 17]))[:2]
    assert e is not None


@pytest.mark.parametrize("fixed", [True, False])
def test_a_start_is_not_drawn_at_zero_where_the_rate_has_an_obstacle_there(monkeypatch, fixed):
    """y0 = 0 is a start only where the rate side has no obstacle at 0 (a fractional power, or a lowest power other
    than 0): a start on a pole or a root has more than one solution through it, or none. The control allows it, and
    the law's value check is left undecided at the end of its path."""
    if not fixed:
        zero_ok = D.zero_ok
        monkeypatch.setattr(D, "zero_ok", lambda pl, plain: zero_ok({**pl, "zero_obstacle": False}, plain))
    rng = np.random.default_rng([DRAW, 1649])
    rng.random()                                               # the prior's share draw comes first in this stream
    tr, e = N.sample(rng, {"share": 1.0})[:2]
    ctx, qs = _laws(tr, e, lambda n: n[0] == "R1" and n[2] == "dependent")
    r = _check(tr, e, 1649)
    assert r["verdict"] == ("pass" if fixed else "undecided")


@pytest.mark.parametrize("fixed", [True, False])
def test_a_balance_whose_power_needs_a_non_negative_side_has_terms_of_both_signs(monkeypatch, fixed):
    """A balance q^p = sum of terms with p of even numerator or denominator has a real solution only where the sum is
    non-negative; one whose terms are all positive as written on the other side has none on positive leaves. Its
    terms are written with both signs (two_signs). The control keeps one sign: no real point."""
    if not fixed:
        monkeypatch.setattr(D, "two_signs", lambda terms: terms)
    tr, e = N.sample(np.random.default_rng([DRAW, 370]))[:2]
    r = _check(tr, e, 370)
    assert r["verdict"] == ("pass" if fixed else "no real point")


def test_two_signs_leaves_an_odd_power_and_mixed_signs_alone():
    q1, q2, q3 = ("q", 1), ("q", 2), ("q", 3)
    odd = [("T", -1, None, [(q1, Fr(3))]), ("T", -1, None, [(q2, Fr(1))])]
    mixed = [("T", -1, None, [(q1, Fr(2))]), ("T", 1, None, [(q2, Fr(1))]), ("T", -1, None, [(q3, Fr(1))])]
    assert D.two_signs(odd) == odd
    assert D.two_signs(mixed) == mixed
    even = [("T", -1, None, [(q1, Fr(2))]), ("T", -1, None, [(q2, Fr(1))]), ("T", -1, None, [(q3, Fr(1))])]
    flipped = D.two_signs(even)
    assert [T[1] for T in flipped] == [-1, 1, -1] and [T[2:] for T in flipped] == [T[2:] for T in even]


def test_a_restoring_coefficient_is_the_exact_decimal_product_of_the_written_factors():
    """0.25 * 1.6 * 1.6 is 0.6400000000000001 in floats; the law is written with 0.64, so that it is critical as
    written. A product with more digits than a float keeps cannot be written so: refused."""
    fit = ("c", "fit", 1.6)
    assert D.coef_mul(fit, fit, Fr(1, 4)) == ("c", "fit", 0.6400000000000001)
    assert D._written_product(fit, fit, Fr(1, 4)) == ("c", "fit", 0.64)
    assert D._written_product(("c", "exact", Fr(3)), None, Fr(1, 4)) == ("c", "exact", Fr(3, 4))
    with pytest.raises(D.Unsolvable):
        D._written_product(("c", "fit", 1.2345678901234567), ("c", "fit", 1.2345678901234567), Fr(1, 4))
    with pytest.raises(D.Unsolvable):
        D._written_product(("c", "fit", 1.5), ("c", "pi", (Fr(1), Fr(1))), Fr(1, 2))


def _doubles(seed, i):
    tr, e = D.sample(np.random.default_rng([seed, i]), regime={"double": 1.0})[:2]
    ctx, qs = _laws(tr, e, lambda n: n[0] == "R2" and D.plan2(n[3])["case"] == "double")
    return tr, e, [ctx.rel[q][3] for q in qs], qs


@pytest.mark.parametrize("seed,i", [(41, 269), (43, 9027)])
def test_a_double_root_that_cannot_be_written_critical_is_redrawn(monkeypatch, seed, i):
    """A law drawn as a double root whose restoring coefficient has no exact float is refused and redrawn, so no
    double root of the draw is off critical as written. The control folds the fitted factors as a float product
    and keeps a law that is barely over- or under-damped as written."""
    refused, written = [], D._written_product

    def counted(*a):
        try:
            return written(*a)
        except D.Unsolvable:
            refused.append(a)
            raise
    monkeypatch.setattr(D, "_written_product", counted)
    ds = _doubles(seed, i)[2]
    assert refused and all(R.critical_as_written(d) for d in ds)
    monkeypatch.setattr(D, "_written_product", D.coef_mul)
    ds = _doubles(seed, i)[2]
    assert ds and not any(R.critical_as_written(d) for d in ds)


def test_a_double_root_is_written_with_the_exact_decimal_product(monkeypatch):
    """A double root whose restoring coefficient is a product of fitted factors with an exact decimal (0.25 * 1.6 *
    1.6 = 0.64) is written with it, so the law is critical as written, and passes. The control writes the float product
    (0.6400000000000001): the same law, barely off critical as written. Built by hand: none of 6,000 recorded
    draws holds such a product."""
    damping = ("v", Fr(1), Fr(0), ("T", -1, ("c", "fit", 1.6), [(("q", 2), Fr(1)), (("q", 3), Fr(1))]))

    def law():
        return ("R2", ("q", 0), "dependent", {"y": ("q", 0), "t": ("q", 1), "r": None, "terms": D.critical([damping], None),
                                              "param": None, "regime": "double", "form": "sin", "A": ("q", 8), "B": ("q", 9),
                                              "phi": None})
    tr = law()
    assert tr[3]["terms"][0][3][2] == ("c", "fit", 0.64) and R.critical_as_written(tr[3])
    assert _check(tr, D.execute(tr), 0)["verdict"] == "pass"
    monkeypatch.setattr(D, "_written_product", D.coef_mul)
    assert law()[3]["terms"][0][3][2] == ("c", "fit", 0.6400000000000001) and not R.critical_as_written(law()[3])


@pytest.mark.parametrize("i,fixed", [(1045, True), (217, True), (9027, False)])
def test_a_drawn_double_root_with_fitted_factors_passes_on_its_double_root(monkeypatch, i, fixed):
    """A double root with fitted factors, written critical in its decimals, passes (1045 and 217 are drawn critical
    by either construction: they check the pass, not the fix). The redraw's control fails: a double root whose
    restoring coefficient has no exact float, kept as a float product, fails against its law as written (9027 of
    the second stream, the control of the redraw test above)."""
    seed = 41 if fixed else 43
    if not fixed:
        monkeypatch.setattr(D, "_written_product", D.coef_mul)
    tr, e, ds, qs = _doubles(seed, i)
    assert any(T[2] is not None and T[2][1] == "fit" for d in ds for _, _, _, T in d["terms"])
    r = _check(tr, e, i)
    assert {L["verdict"] for L in r["laws"] if L["q"] in qs} == ({"pass"} if fixed else {"fail"})


@pytest.mark.parametrize("sampler,i,name", [(lambda rng: N.sample(rng, bind_units=True), 1683, "atan"),
                                            (lambda rng: N.sample(rng, bind_units=True), 2473, "atan"),
                                            (lambda rng: D.sample(rng, bind_units=True), 2272, "asin")])
@pytest.mark.parametrize("fixed", [True, False])
def test_a_time_formula_on_a_branched_function_starts_from_an_initial_value(monkeypatch, sampler, i, name, fixed):
    """Solved for its time, a law whose outer function inverts tan, sin or cosh takes an initial value:
    t = t0 + (outer(u) - outer(u0)) / k is on the start's own branch. With a phase, t = (outer(u) - phase) / k is on
    the principal branch, and a phase off it puts the start on another one: the control misses the value check."""
    if not fixed:
        monkeypatch.setattr(D, "BRANCHED", set())
    tr, e = sampler(np.random.default_rng([DRAW, i]))[:2]
    ctx, qs = _laws(tr, e, lambda n: n[0] == "R1" and n[2] == "independent" and D.plans(n[3])[0]["name"] == name)
    assert qs and all(D.phase_start(ctx.rel[q][3]) != fixed for q in qs)
    laws = [L for L in _check(tr, e, i)["laws"] if L["q"] in qs]
    misses = sum(L["checks"].get(R.VALUE, [0, 0])[1] for L in laws)
    assert (misses == 0) == fixed
    if fixed:
        assert all(L["verdict"] in ("pass", "undecided") for L in laws)


def test_a_law_built_without_its_start_convention_takes_a_phase_by_its_outer_function():
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "param": None, "regime": "complex", "tanh": False,
         "terms": [(Fr(0), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))])), (Fr(2), Fr(0), ("T", -1, None, []))],
         "y0": ("q", 3), "t0": None}
    assert D.plans(d)[0]["name"] == "atan" and D.phase_start(d)
    assert not D.phase_start({**d, "phase": False})


@pytest.mark.parametrize("scheme,i", [((41, 6), 757), ((9, 10), 430), ((41, 6), 1076)])
@pytest.mark.parametrize("fixed", [True, False])
def test_a_rate_in_the_restoring_force_is_solved_for_in_the_cos_form_only(monkeypatch, scheme, i, fixed):
    """Solved for a parameter in its restoring force, an oscillation is kept in the cos form, where acos of the
    point's relative displacement is the first passage from the turning-point start and never negative. In the sin
    form the square of asin loses the sign of a negative displacement (a derived y below 0), and in the phase form the
    branch depends on the phase: refused and redrawn. The control keeps them, and the value check misses. The square
    inverts a square root of asin of the relative displacement over the time, an inverse that takes one branch of sin,
    so the derivation records no root premise there (expr._root): the control's check runs at every point, the
    points of negative displacement included, and fails."""
    if not fixed:
        monkeypatch.setattr(D, "RATE_NOT_INVERTED", ())
    sampler = (lambda rng: D.sample(rng, bind_units=True)) if i == 1076 else D.sample
    tr, e = sampler(np.random.default_rng([scheme[0], i]))[:2]
    ctx, qs = _laws(tr, e, lambda n: n[0] == "R2" and n[2] == "parameter")
    forms = {ctx.rel[q][3]["form"] for q in qs if any(ctx.rel[q][1][1] in D.quantities(T)
                                                      for dep, _, _, T in ctx.rel[q][3]["terms"] if dep == "u")}
    assert forms.isdisjoint(D.RATE_NOT_INVERTED or ("sin", "phase")) == fixed
    r = R.check(tr, e, rng=np.random.default_rng([scheme[1], i]))
    assert (r["verdict"] == "fail") != fixed


@pytest.mark.parametrize("i,q", [(93, 0), (367, 5), (70, 9)])
def test_a_planted_error_inside_the_root_premise_fails(i, q):
    """The root premise z > 0 puts a law's points on the branch it excludes outside the law, so an error there is not
    seen; an error on the branch it keeps still is. Laws with a z > 0 premise that excludes some of the checker's
    points: an order-1 law solved for its dependent quantity (i = 93, 367) and a balance solved for its subject (70).
    Each passes with points outside, where its formula misses at none (outside_misses); its formula scaled by 101/100
    fails at every point inside, with the same points outside."""
    tr, e = D.sample(np.random.default_rng([DRAW, i]))[:2]
    law = next(L for L in R.check(tr, e, rng=np.random.default_rng([CHECK, i]))["laws"] if L["q"] == q)
    assert law["verdict"] == "pass" and law["outside"] > 0 and law["outside_misses"] == 0
    ctx = R.Context(tr, e)
    assert ctx.premises.get(q)
    ctx.sol[q] = X.number(Fr(101, 100)) * ctx.sol[q]
    if q == ctx.root:
        ctx.e = ctx.sol[q]
    planted = next(L for L in R.check(tr, e, rng=np.random.default_rng([CHECK, i]), ctx=ctx)["laws"] if L["q"] == q)
    assert planted["verdict"] == "fail" and planted["fails"] > 0 and planted["holds"] == 0
    assert planted["outside"] == law["outside"]


def test_a_root_reached_through_a_branching_inverse_records_no_premise(monkeypatch):
    """The restoring-force law in the sin form (757; the generator refuses that form, kept here), solved for its
    parameter, inverts sin by asin and then a square root: k = z^2 with z = asin(y / A) / (t ...). z <= 0 marks
    exactly the points where asin took the wrong branch (a negative displacement), so a premise z > 0 would put the
    law's wrong points outside it. No premise is recorded for a root reached through a function that is not one-to-one
    (expr._root), the law is checked at every point, and it fails: a negative control. Under the planted old rule
    (BRANCHING empty: the premise recorded) its wrong points are outside, where the checker still runs its checks
    with the premise set aside and counts the misses (outside_misses): the law does not pass but takes the verdict of
    its own (misses outside a premise)."""
    monkeypatch.setattr(D, "RATE_NOT_INVERTED", ())

    def law():
        tr, e = D.sample(np.random.default_rng([DRAW, 757]))[:2]
        return next(L for L in R.check(tr, e, rng=np.random.default_rng([CHECK, 757]))["laws"] if L["q"] == 1)
    L = law()
    assert L["verdict"] == "fail" and L["fails"] > 0 and L["outside"] == 0
    monkeypatch.setattr(X, "BRANCHING", set())
    L = law()
    assert L["verdict"] == R.OUTSIDE_MISS and L["fails"] == 0 and L["outside"] > 0 and L["outside_misses"] > 0


def _sq(x):
    return X.power(x, Fr(1, 2))


@pytest.mark.parametrize("L,recorded", [
    (lambda k, t: _sq(k) * t, True),                           # k^(1/2) t = y: k = (y / t)^2, z = y / t
    (lambda k, t: X.F("exp", _sq(k) * t), True),               # exp is one-to-one
    (lambda k, t: X.F("sin", _sq(k) * t), False),              # asin: one branch of sin
    (lambda k, t: X.F("cos", _sq(k) * t), False),
    (lambda k, t: X.F("tan", _sq(k) * t), False),
    (lambda k, t: X.F("cosh", _sq(k) * t), False),             # cosh is even
    (lambda k, t: X.F("abs", _sq(k) - t), False),
    (lambda k, t: X.power(_sq(k) - t, 2), False),              # an even power's root: one of +- R^(1/2)
    (lambda k, t: X.power(_sq(k) - t, 3), True),
    (lambda k, t: _sq(X.F("sin", k) * t), True),               # the branching inverse lies below the root, not above
])
def test_a_root_premise_is_recorded_only_with_no_branching_inverse_on_its_way(L, recorded):
    """expr._root records z (b^(1/2) = z, so b = z^2) only where the isolation reached z through one-to-one inverses:
    after asin, acos, atan, acosh, an abs or an even power's root, z <= 0 can be where that inverse took the wrong
    branch."""
    k, t, y = X.Q(0), X.Q(1), X.Q(2)
    outer, X.ROOTS = X.ROOTS, []
    try:
        X.isolate(L(k, t), y, 0)
        roots = X.ROOTS
    finally:
        X.ROOTS = outer
    assert bool(roots) == recorded


def test_a_root_of_a_float_exponent_raises():
    """The root's parity decides the branch and the premise (expr._root); a float exponent (0.5) does not carry it
    exactly, so it raises rather than being skipped."""
    with pytest.raises(TypeError):
        X.isolate(X.power(X.Q(0), X.number(0.5)), X.Q(1), 0)


def test_a_rate_law_in_the_sin_form_is_refused_and_the_cos_form_kept():
    q = lambda k: ("q", k)  # noqa: E731
    d = {"y": q(0), "t": q(1), "r": None, "param": q(2), "regime": "complex", "A": q(3), "B": None, "phi": None,
         "terms": [("u", Fr(1), Fr(0), ("T", -1, None, [(q(2), Fr(1))]))]}
    with pytest.raises(D.Unsolvable):
        D.ex_r2(("R2", q(2), "parameter", {**d, "form": "sin"}))
    assert "acos" in str(D.ex_r2(("R2", q(2), "parameter", {**d, "form": "cos"})))
    assert D.ex_r2(("R2", q(0), "dependent", {**d, "form": "sin"})) is not None


def _taken_positive_then_signed(monkeypatch, sampler, i):
    """Quantities a law took as positive (expr.positive answered True) that the draw marks possibly negative."""
    asked, positive = [], X.positive

    def spy(n):
        r = positive(n)
        if n[0] == "s" and r:
            asked.append(n[1])
        return r
    tr = sampler(np.random.default_rng([DRAW, i]))[0]
    monkeypatch.setattr(X, "positive", spy)
    signed = set()
    D.execute(tr, signed)
    monkeypatch.setattr(X, "positive", positive)
    return set(asked) & signed


@pytest.mark.parametrize("fixed", [True, False])
def test_a_law_is_built_after_the_intermediates_it_holds_are_marked(monkeypatch, fixed):
    """execute runs every intermediate a law holds before the law (exec_order), so a law never takes as positive a
    quantity whose own law turns out not to be known positive. The control, the creation order reversed, does on
    this draw."""
    if not fixed:
        monkeypatch.setattr(D, "exec_order", lambda subs, order: list(reversed(order)))
    assert (_taken_positive_then_signed(monkeypatch, D.sample, 1) == set()) == fixed


def test_exec_order_puts_every_held_intermediate_first():
    for i in range(60):
        try:
            tr = N.sample(np.random.default_rng([DRAW, i]), bind_units=True)[0]
        except Exception:  # noqa: BLE001 - a refused draw has no order to check
            continue
        ctx = R.Context(tr)
        run = D.exec_order({q: ctx.rel[q] for q in ctx.order}, ctx.order)
        assert sorted(run) == sorted(ctx.order)
        seen = set()
        for q in run:
            assert (D._held(ctx.rel[q], set()) & set(ctx.order)) - {q} <= seen
            seen.add(q)


# ---------------------------------------------------------------- sign premises
def _bound(i):
    return D.sample(np.random.default_rng([DRAW, i]), bind_units=True)[0]


def _flip_errors(monkeypatch):
    """The exceptions execute raises while premises() runs (the flip test's included), by type, in order."""
    seen, execute = [], D.execute

    def spy(*a, **k):
        try:
            return execute(*a, **k)
        except Exception as ex:
            seen.append(type(ex))
            raise
    monkeypatch.setattr(D, "execute", spy)
    return seen


@pytest.mark.parametrize("fixed", [True, False])
def test_a_sign_read_from_written_signs_is_a_premise_only_where_reversing_it_changes_the_law(monkeypatch, fixed):
    """A coefficient's sign read from its terms' written signs, while a term holds a possibly negative quantity in an
    odd power, is recorded as a premise of the law only where the flip test shows that the other sign gives another
    formula. On this draw q2's reversed decision gives another formula (executed to the end: no refusal, no error), so
    its premise is recorded; q3's does not change the formula, so it is not. The control, without the flip test,
    records q3 as well."""
    seen = _flip_errors(monkeypatch)
    if not fixed:
        monkeypatch.setattr(D, "_changes", lambda tr, base, flip=None, own=None: True)
    P = D.premises(_bound(845))
    assert 2 in P and set(seen) <= {D._Unchanged}
    assert (3 in P) != fixed


def test_the_flip_test_raises_an_error_it_does_not_name(monkeypatch):
    """The flip test reads only a refusal the generator names (REFUSED) as "no law under the other assumption". Any
    other exception is a generator error and is raised: read as an answer, it would make a premise of a crash. A
    division by an exact zero while solving is such a refusal, as the solver's own rows (Gen.rate1, Gen.rate2) and the
    checker's solver read it."""
    tr = _bound(845)
    base = D.execute(tr)

    def crash(*a, **k):
        raise TypeError("planted")
    monkeypatch.setattr(D, "execute", crash)
    with pytest.raises(TypeError):
        D._changes(tr, base, flip=0)

    def refused(*a, **k):
        raise D.Unsolvable("planted")
    monkeypatch.setattr(D, "execute", refused)
    assert D._changes(tr, base, flip=0) is True

    def divided_by_zero(*a, **k):
        raise ZeroDivisionError("planted")
    monkeypatch.setattr(D, "execute", divided_by_zero)
    assert D._changes(tr, base, flip=0) is True


def test_a_phase_form_law_reversed_into_an_oscillation_is_refused_by_name(monkeypatch):
    """The root law of this draw is an order-2 law in the phase form, drawn hyperbolic (two exponentials, no phase).
    The flip test reverses its restoring coefficient's sign, which makes it an oscillation A cos(w t + phi) with no phase
    drawn: ex_r2 refuses that by name (NoPhase), so the premise rests on a named cause, not on a crash of the missing
    phase."""
    seen = _flip_errors(monkeypatch)
    P = D.premises(_bound(849))
    assert 0 in P
    assert D.NoPhase in seen and all(issubclass(t, D.REFUSED + (D._Unchanged,)) for t in seen)


@pytest.mark.parametrize("fixed", [True, False])
def test_a_sign_read_where_every_signed_quantity_has_an_even_power_is_not_a_premise(monkeypatch, fixed):
    """Where no term holds a factor that may be negative (a possibly negative quantity, a function of open sign) in
    an odd or non-integer power, the written signs are the coefficient's actual sign, so the decision needs no premise even though reversing it would change the law (q2 on
    this draw). The control, which takes every term as possibly of the other sign, records it."""
    if not fixed:
        monkeypatch.setattr(D, "_odd_in", lambda Ts, signed: True)
    assert (2 in D.premises(_bound(2490))) != fixed


@pytest.mark.parametrize("fixed", [True, False])
def test_a_sign_read_over_a_function_of_open_sign_is_a_premise(monkeypatch, fixed):
    """A coefficient 1.888 cos(sqrt(pi) q2 / q3) of positive quantities has the sign of the cosine, not its written
    sign: the decision is tested, and reversing it changes the law, so its premise is recorded (the root law here).
    The control, which counts only possibly negative quantities as factors of open sign, records none."""
    if not fixed:
        monkeypatch.setattr(D, "_sign_open", lambda base: False)
    P = D.premises(D.sample(np.random.default_rng([DRAW, 57]))[0])
    assert (["*", "1.888", "cos", "/", "*", "pow", "np.pi", "0.5", "q2", "q3"] in [X.prefix(p, None) for p in P.get(0, [])]) == fixed


def test_a_premise_is_a_sign_condition_on_the_laws_own_quantities():
    """The premise is the coefficient times the sign that was read, > 0: here 0.9289678535214 / q5 > 0 for the root law,
    where q5 is an intermediate that may be negative."""
    tr = D.sample(np.random.default_rng([DRAW, 744]))[0]
    (p,) = D.premises(tr)[0]
    assert X.prefix(p, None) == ["/", "0.9289678535214", "q5"]


@pytest.mark.parametrize("fixed", [True, False])
def test_a_draw_whose_premise_is_real_but_never_positive_is_refused(monkeypatch, fixed):
    """The root law's premise here is (-4 q15 - q17) / q15 > 0, real and negative at every positive point: the law as
    written makes no claim anywhere it is evaluated, and the draw is refused (EmptyPremise). The control keeps it; the
    checker then finds every point of that law outside its premise (unevaluated)."""
    if not fixed:
        monkeypatch.setattr(D, "premise_region", lambda P, memo, tr=None: None)
    rng = np.random.default_rng([DRAW, 182])
    if fixed:
        with pytest.raises(D.EmptyPremise):
            N.sample(rng, bind_units=True)
        return
    tr, e = N.sample(rng, bind_units=True)[:2]
    law = next(L for L in _check(tr, e, 182)["laws"] if L["q"] == 0)
    assert law["verdict"] == "unevaluated" and law["points"] == 0 and law["outside"] > 0


@pytest.mark.parametrize("fixed", [True, False])
def test_a_premise_that_is_real_nowhere_does_not_refuse_the_draw(monkeypatch, fixed):
    """A premise made of a law that is not real at any positive point (the formula holds sqrt(-q17)) is not real there
    either: the region test leaves it undecided and keeps the draw, which the checker reports as before. The control,
    which counts a premise that is not real as not holding, refuses it."""
    if not fixed:
        value = D._premise_value
        monkeypatch.setattr(D, "_premise_value", lambda p, env, R: (lambda v: -1 if v is None else v)(value(p, env, R)))
    rng = np.random.default_rng([DRAW, 21])
    if fixed:
        assert N.sample(rng)[1] is not None
    else:
        with pytest.raises(D.EmptyPremise):
            N.sample(rng)


_NEVER = X.sqrt(X.mul(X.number(-1), X.Q(1)))                 # sqrt(-q1): real at no positive point
_SPLIT = [X.sqrt(X.add(X.Q(1), X.mul(X.number(-1), X.Q(2)))),  # sqrt(q1 - q2) and sqrt(q2 - q1): each real somewhere,
          X.sqrt(X.add(X.Q(2), X.mul(X.number(-1), X.Q(1))))]  # never both


@pytest.mark.parametrize("premises,refused", [
    ([_NEVER, X.mul(X.number(-1), X.Q(2))], True),             # real nowhere + real and never positive: refused
    ([_NEVER], False),                                         # real nowhere alone: not decided
    ([_NEVER, X.Q(2)], False),                                 # real nowhere + holds everywhere: kept
    (_SPLIT, False),                                           # never real together: not decided
])
def test_a_premise_real_nowhere_is_left_out_of_its_law_alone(premises, refused):
    """A premise that is real at none of the region test's points is not decided, and it is left out of its law's
    conjunction on its own: the law's other premises are still tested. Where they are real and hold at none of the
    points, the draw is refused, even next to a premise that is real nowhere. Premises that are each real somewhere but
    never together leave the law not decided."""
    if refused:
        with pytest.raises(D.EmptyPremise):
            D.premise_region({0: premises}, {})
    else:
        D.premise_region({0: premises}, {})


def _timed_law():
    """An order-1 law in q0(q1) from q0(q5) = q3, solved for q4: its time q1 is read against the start q5."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "terms": [], "param": ("q", 4), "regime": "real",
         "tanh": False, "y0": ("q", 3), "t0": ("q", 5)}
    return ("R1", ("q", 4), "parameter", d)


def test_the_region_test_draws_its_points_as_the_checker_does(monkeypatch):
    """premise_region decides a refusal on the points the replay checker would draw (replay.draw_point): a law's time
    after its start, values at the checker's working precision (replay.DPS). A premise that holds only before the start
    (q5 - q1 > 0) holds at none of them, so the draw is refused. Both the checker and the region test draw through
    draw_point."""
    tr = _timed_law()
    with pytest.raises(D.EmptyPremise):
        D.premise_region({4: [X.Q(5) - X.Q(1)]}, {4: X.Q(0)}, tr)
    dps, value = [], R.value

    def at(*a, **k):
        dps.append(R.mpmath.mp.dps)
        return value(*a, **k)
    monkeypatch.setattr(R, "value", at)
    D.premise_region({4: [X.Q(1) - X.Q(5)]}, {4: X.Q(0)}, tr)
    assert dps and set(dps) == {R.DPS}
    calls, draw = [], R.draw_point

    def spy(*a, **k):
        calls.append(a[2])
        return draw(*a, **k)
    monkeypatch.setattr(R, "draw_point", spy)
    D.premise_region({4: [X.Q(1) - X.Q(5)]}, {4: X.Q(0)}, tr)
    assert calls and calls[0] == [(1, 5)]
    n = len(calls)
    tr, e = D.sample(np.random.default_rng([DRAW, 845]), bind_units=True)[:2]
    R.check(tr, e, rng=np.random.default_rng([CHECK, 845]))
    assert len(calls) > n


def test_a_root_premise_real_nowhere_does_not_hide_a_sign_premise_that_holds_nowhere():
    """Draw 755: a law reads its coefficient's sign over a balance's subject, and that premise is real at some points
    but holds at none, so the draw is refused. The same law inverts an even power of a quantity that is negative at
    every positive point, so its z > 0 premise is real nowhere; it is left out alone and does not hide the first."""
    with pytest.raises(D.EmptyPremise):
        D.sample(np.random.default_rng([DRAW, 755]))


def _root_solved_for_its_rate():
    """q1'' = -(q0 q4 / q3) q1 from q1 = q5 at rest, solved for q0, where q4 = q5 / q6 and q6 = -q7 exp(q8) / q5: q4 is
    negative at every positive point, so q0 is too."""
    def T(sign, *factors):
        return ("T", sign, None, [(base, Fr(e)) for base, e in factors])
    q = {i: ("q", i) for i in range(9)}
    root = ("R2", q[0], "parameter", {"y": q[1], "t": q[2], "r": None, "param": q[0], "regime": "complex", "form": "cos",
                                      "A": q[5], "B": None, "phi": None,
                                      "terms": [("u", Fr(1), Fr(0), T(-1, (q[0], 1), (q[3], -1), (q[4], 1)))]})
    q4 = ("BAL", q[4], "subject", [T(-1, (q[4], 1)), T(1, (q[5], 1), (q[6], -1))])
    q6 = ("BAL", q[6], "subject", [T(-1, (q[6], 1)), T(-1, (("f", "exp", 1, T(1, (q[8], 1))), 1), (q[5], -1), (q[7], 1))])
    return ("SUB", root, [(4, ("SUB", q4, [(6, q6)]))])


@pytest.mark.parametrize("fixed", [True, False])
def test_the_region_test_reads_the_root_laws_own_quantity_from_the_formula(monkeypatch, fixed):
    """A premise of the root law can hold the root's own quantity (here q0 q4 / q3 > 0, with q0 the parameter the
    formula is solved for): the region test takes its value from the draw's formula, as the checker does, and keeps the
    draw. The control, which leaves q0 a free positive leaf, finds the premise negative everywhere and refuses it. Built
    by hand: none of 6,000 recorded draws holds such a premise."""
    tr = _root_solved_for_its_rate()
    (p,) = D.premises(tr)[0]
    assert X.prefix(p, None) == ["/", "*", "q0", "q4", "q3"]
    if fixed:
        assert D.premised(tr) is not None
        return
    region = D.premise_region
    monkeypatch.setattr(D, "premise_region",
                        lambda P, memo, tr=None: region(P, {q: v for q, v in memo.items() if q != 0}, tr))
    with pytest.raises(D.EmptyPremise):
        D.premised(tr)


@pytest.mark.parametrize("sampler,i", [(lambda rng: D.sample(rng), 575), (lambda rng: D.sample(rng, bind_units=True), 849),
                                       (lambda rng: N.sample(rng, bind_units=True), 671), (lambda rng: D.sample(rng), 3)])
def test_the_premise_test_leaves_the_formula_and_the_state_unchanged(sampler, i):
    """premised() gives execute()'s formula, and leaves no decision reversed or recorded behind it."""
    tr, e = sampler(np.random.default_rng([DRAW, i]))[:2]
    assert X.prefix(D.execute(tr), None) == X.prefix(e, None)
    assert not D.ASSUME["on"] and D.ASSUME["flip"] is None and D.ASSUME["own"] is None and X.ASKED is None
    assert D.ASSUME["base"] is None and not D.ASSUME["hit"] and D.ASSUME["marks"] is None and D.ASSUME["start"] is None


@pytest.mark.parametrize("bind_units,i,at,stops", [(False, 810, [0, 0], 1), (False, 1617, [5], 0), (True, 921, [1, 1], 1),
                                                   (True, 161, [1, 6, 1], 1), (True, 175, [4], 1),
                                                   (False, 641, [26, 29, 34], 3), (False, 1782, [5, 13, 17, 13], 3)])
def test_the_flip_test_resumes_at_its_law_and_stops_where_it_is_unchanged(monkeypatch, bind_units, i, at, stops):
    """The flip test resumes the draw's execution at the law holding the reversed decision, and stops there where that
    law comes out as the draw built it. On each decision of these draws its answer is the one the whole execution
    gives: decisions that leave their law unchanged, and decisions that change it, with the formula changed or (1617's
    q3, the second decision of 161) not. On 175 and 641 the resumed law reads a possibly negative quantity of an earlier
    law: resumed without them (the control below), the test gives another answer."""
    tr = D.sample(np.random.default_rng([DRAW, i]), bind_units=bind_units)[0]
    D.ASSUME.update(on=True, calls=[], flip=None, own=None, law=None, asked=set(), roots=[], marks=[])
    signed, memo = set(), {}
    try:
        base = D.execute(tr, signed, memo)
    finally:
        marks = D.ASSUME["marks"]
        D.ASSUME.update(on=False, marks=None)
    calls, asked = D.ASSUME["calls"], D.ASSUME["asked"]
    tests = [{"flip": j} for j, (law, Ts, _, _) in enumerate(calls) if law is not None and D._odd_in(Ts, signed)]
    tests += [{"own": q} for q in sorted(asked & signed)]
    seen, execute = [], D.execute

    def spy(*a, **k):
        try:
            return execute(*a, **k)
        except D._Unchanged:
            seen.append(1)
            raise
    monkeypatch.setattr(D, "execute", spy)
    assert [D._resume(marks, **t)[0] for t in tests] == at          # the position of the law, in execution order
    for t in tests:
        whole = D._changes(tr, base, **t)
        D.ASSUME.update(base=memo, start=D._resume(marks, **t))
        try:
            assert D._changes(tr, base, **t) == whole
        finally:
            D.ASSUME.update(base=None, start=None)
    assert len(seen) == stops


@pytest.mark.parametrize("bind_units,i", [(True, 175), (False, 641)])
def test_a_flip_test_resumed_without_the_possibly_negative_quantities_gives_another_answer(monkeypatch, bind_units, i):
    """The control of the test above: a law resumed as if every earlier quantity were positive no longer comes out as
    the draw built it, on these two draws."""
    resume = D._resume

    def forgetful(*a, **k):
        at = resume(*a, **k)
        return None if at is None else (at[0], at[1], type(at[2])(), at[3])
    monkeypatch.setattr(D, "_resume", forgetful)
    at, stops = {175: ([4], 1), 641: ([26, 29, 34], 3)}[i]
    with pytest.raises(AssertionError):
        test_the_flip_test_resumes_at_its_law_and_stops_where_it_is_unchanged(monkeypatch, bind_units, i, at, stops)


# ---------------------------------------------------------------- an even-numerator inversion's z > 0
def _bernoulli(terms, y0, r=None):
    """An order-1 law in q0(q1) from q0(0) = y0, solved for q0: its rate c1 u + ck u^k is the Bernoulli row."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": r, "terms": terms, "param": None, "regime": "real",
         "tanh": False, "y0": y0, "t0": None}
    return ("R1", ("q", 0), "dependent", d)


def _term(sign, i):
    return ("T", sign, None, [(("q", i), Fr(1))])


def _no_root_premises(monkeypatch):
    monkeypatch.setattr(D, "_root_premises", lambda q, roots: None)


@pytest.mark.parametrize("premise", [True, False])
def test_a_bernoulli_law_from_its_branch_point_is_outside_its_premise(monkeypatch, premise):
    """dy/dt = q2 u - q3 u^(1/2), u = y - q4, from y0 = q4 (u0 = 0, the branch point of the inverse u = z^2): z = u^(1/2)
    solves dz/dt = (q2 z - q3) / 2, so z = (q3 / q2)(1 - exp(q2 t / 2)) < 0 for every t > 0, where u = z^2 is no
    solution (from u0 = 0 the law's only solution is u = 0). The derivation took z > 0 when it inverted; that premise
    holds at no point, so no point of the law is inside it, and the generator refuses the draw (EmptyPremise). The
    checker still counts the formula's misses at the points outside it, so the law is never a pass: it takes misses
    outside a premise. Without the premise the squared formula is checked there and fails."""
    tr = _bernoulli([(Fr(1), Fr(0), _term(1, 2)), (Fr(1, 2), Fr(0), _term(-1, 3))], y0=("q", 4), r=_term(1, 4))
    if not premise:
        _no_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    if premise:
        assert law["verdict"] == R.OUTSIDE_MISS and law["holds"] == 0 and law["outside_misses"] > 0
        with pytest.raises(D.EmptyPremise):
            D.premised(tr)
    else:
        assert law["verdict"] == "fail" and law["fails"] > 0
        D.premised(tr)


def test_a_bernoulli_law_from_its_branch_point_with_a_source_is_kept_and_not_decided():
    """dy/dt = q2 u + q3 u^(1/2) from u0 = 0: with a source at u = 0, z = (q3 / q2)(exp(q2 t / 2) - 1) > 0 for t > 0,
    so the premise holds and the draw is kept. The formula follows one of the law's solutions from u0 = 0 (u = 0 is
    another), and the checker leaves the law not decided (start on a branch point)."""
    tr = _bernoulli([(Fr(1), Fr(0), _term(1, 2)), (Fr(1, 2), Fr(0), _term(1, 3))], y0=("q", 4), r=_term(1, 4))
    D.premised(tr)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "undecided" and law["fails"] == 0


@pytest.mark.parametrize("premise", [True, False])
def test_a_bernoulli_law_past_its_blow_up_is_outside_its_premise(monkeypatch, premise):
    """dy/dt = q2 y + q5 y^(3/2) from y0 = q3: z = y^(-1/2) solves dz/dt = -(q2 z + q5) / 2 and reaches 0 at a finite
    time, where y blows up. Past it z < 0, and y = z^(-2) is no solution: its rate is q2 y - q5 y^(3/2). With the
    premise z > 0 those points are outside it, and the law holds at every point before the blow-up; without it they
    are checked and fail. Outside, the rate law misses, but the value check finds the solution through the start
    blown up before the point: the law claims nothing there, and the law passes with no miss outside counted."""
    tr = _bernoulli([(Fr(1), Fr(0), _term(1, 2)), (Fr(3, 2), Fr(0), _term(1, 5))], y0=("q", 3))
    if not premise:
        _no_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    if premise:
        assert law["verdict"] == "pass" and law["outside"] > 0 and law["fails"] == 0 and law["outside_misses"] == 0
    else:
        assert law["verdict"] == "fail" and law["fails"] > 0 and law["outside"] == 0


@pytest.mark.parametrize("premise", [True, False])
def test_a_bernoulli_decay_past_its_extinction_is_outside_its_premise(monkeypatch, premise):
    """dy/dt = -q2 y - q5 y^(1/2) from y0 = q3 reaches 0 at a finite time; past it z = y^(1/2) < 0 and y = z^2 rises
    again, where the solution rests at 0. Without the premise z > 0 those points are counted apart as extinction; with
    it they are outside it, where the formula's misses of the rate law count (a solution through the start exists
    there, the rest state), named for why: the law holds on the points before and misses outside a premise."""
    tr = _bernoulli([(Fr(1), Fr(0), _term(-1, 2)), (Fr(1, 2), Fr(0), _term(-1, 5))], y0=("q", 3))
    if not premise:
        _no_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    if premise:
        assert law["verdict"] == R.OUTSIDE_MISS and law["outside"] > 0 and law["extinct"] == 0 and law["fails"] == 0
        assert law["holds"] > 0 and set(law["outside_checks"]) == {R.RESTS}
    else:
        assert law["verdict"] == "extinction" and law["extinct"] > 0 and law["outside"] == 0


def test_the_bernoulli_premise_is_taken_only_where_the_inverse_has_an_even_numerator():
    """1 - k of even denominator (k = 1/2, 3/2) makes v = z^(1/(1 - k)) an even power, real for z < 0: a premise.
    The logistic (k = 2, v = 1/z) and k = 1/3 (v = z^(3/2), not real for z < 0) take none."""
    def P(k):
        return D.premises(_bernoulli([(Fr(1), Fr(0), _term(1, 2)), (Fr(k), Fr(0), _term(-1, 5))], y0=("q", 3)))
    assert P(Fr(1, 2)) and P(Fr(3, 2))
    assert P(2) == {} and P(Fr(1, 3)) == {}


def _rate(p, sign, param=None):
    """dy/dt = sign q2 y^p from y(q1 = 0) = q3, solved for y, or for param where given: the single-term row. It
    integrates z = y^(1 - p) and inverts y = z^(1/(1 - p))."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "terms": [(Fr(p), Fr(0), _term(sign, 2))],
         "param": param, "regime": "real", "tanh": False, "y0": ("q", 3), "t0": None}
    return ("R1", param or ("q", 0), "parameter" if param else "dependent", d)


def _subject(p):
    """The balance q0^p = q1 - q2, solved for its subject q0 = (q1 - q2)^(1/p)."""
    return ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(p))]), _term(1, 1), _term(-1, 2)])


@pytest.mark.parametrize("premise", [True, False])
@pytest.mark.parametrize("p, sign, control", [(Fr(1, 2), -1, "extinction"), (Fr(3, 2), 1, "fail")])
def test_a_single_term_rate_past_the_zero_of_its_integral_is_outside_its_premise(
        monkeypatch, premise, p, sign, control):
    """dy/dt = -q2 y^(1/2) from y0 = q3 reaches 0 at a finite time; past it z = y^(1/2) < 0 and y = z^2 rises again.
    dy/dt = q2 y^(3/2) blows up at a finite time; past it z = y^(-1/2) < 0 and y = z^(-2) is no solution: its rate is
    -q2 y^(3/2). The derivation took z > 0 when it inverted; with that premise, those points are outside it. Past the
    blow-up the rate law misses, but no solution through the start continues there (the value check reads past
    blow-up): no miss outside is counted, and the law passes on the points before. Past the extinction a solution
    continues, the rest state at 0, which the formula leaves: its misses of the rate law count, named for why, and the
    law misses outside a premise. Without the premise, those points are checked: counted apart as extinction, or
    failing."""
    tr = _rate(p, sign)
    if not premise:
        _no_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    if premise and control == "fail":
        assert law["verdict"] == "pass" and law["outside"] > 0 and law["extinct"] == 0 and law["fails"] == 0
        assert law["outside_misses"] == 0
    elif premise:
        assert law["verdict"] == R.OUTSIDE_MISS and law["outside"] > 0 and law["extinct"] == 0 and law["fails"] == 0
        assert law["holds"] > 0 and set(law["outside_checks"]) == {R.RESTS}
    else:
        assert law["verdict"] == control and law["outside"] == 0


def test_a_miss_outside_a_premise_before_the_blow_up_counts():
    """dy/dt = q2 y^(3/2) from y(0) = q3 blows up where z = q3^(-1/2) - q2 t / 2 reaches 0. A premise moved earlier,
    z - q3^(-1/2) / 2 > 0, also puts points before the blow-up outside, where the solution through the start exists.
    The true law passes: past the blow-up its rate-law misses count apart (the value check reads past blow-up), before
    it nothing misses. A formula wrong by 1 % only outside the moved premise and before the blow-up (a planted
    error) misses there, at points whose value check does not read past blow-up, and those misses count: the law does
    not pass. Only the integrator's finding that the solution has ended sets a rate-law miss apart, not the premise."""
    tr = _rate(Fr(3, 2), 1)
    half = X.power(X.Q(3), Fr(-1, 2)) * X.number(Fr(1, 2))
    z = X.number(2) * half - X.Q(2) * X.Q(1) * X.number(Fr(1, 2))
    moved = z - half

    def law(planted):
        ctx = R.Context(tr)
        ctx.premises = {**ctx.premises, 0: (moved,)}
        if planted:                                            # 1 + [moved <= 0][z > 0] / 100
            a, b = X.F("abs", moved), X.F("abs", z)
            band = (a - moved) / (X.number(2) * a) * (b + z) / (X.number(2) * b)
            ctx.sol[0] = (X.ONE + X.number(Fr(1, 100)) * band) * ctx.sol[0]
            ctx.e = ctx.sol[0]
        return R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    true = law(False)
    assert true["verdict"] == "pass" and true["fails"] == 0 and true["outside"] > 0 and true["outside_misses"] == 0
    wrong = law(True)
    assert wrong["verdict"] == R.OUTSIDE_MISS and wrong["fails"] == 0 and wrong["outside_misses"] > 0


@pytest.mark.parametrize("premise", [True, False])
@pytest.mark.parametrize("p", [Fr(1, 2), Fr(3, 2)])
def test_a_balance_subject_is_taken_where_its_power_is_real(monkeypatch, premise, p):
    """q0^p = q1 - q2 with p = 1/2 or 3/2 is solved as q0 = (q1 - q2)^(1/p), whose exponent (2, 2/3) has an even
    numerator: the formula is real where q1 < q2 too, where q0^p = q1 - q2 < 0 has no real q0 (q0^p is never
    negative). The derivation took q1 - q2 > 0 when it inverted; with that premise, those points are outside it. Without
    it, they are counted as holding."""
    tr = _subject(p)
    if not premise:
        _no_root_premises(monkeypatch)
    prem = D.premises(tr)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["fails"] == 0
    if premise:
        assert [str(z) for z in prem[0]] == [str(X.Q(1) - X.Q(2))] and law["outside"] > 0
    else:
        assert prem == {} and law["outside"] == 0


def test_a_parameter_solved_from_a_rate_law_records_the_base_its_solution_inverted():
    """q2 solved from the k = 1/2 decay: the solution y = z^2 (z = q3^(1/2) - q1 q2 / 2) is isolated for q2, and its
    inversion takes z > 0 there as in the solve for y. Here the formula 2 (q3^(1/2) - q0^(1/2)) / q1 makes z = q0^(1/2),
    so the premise excludes no point; the inversion is recorded wherever a law makes it, not only where it solves for
    the dependent quantity."""
    dep, par = D.premises(_rate(Fr(1, 2), -1)), D.premises(_rate(Fr(1, 2), -1, param=("q", 2)))
    assert dep and par and [str(z) for z in par[2]] == [str(z) for z in dep[0]]


@pytest.mark.parametrize("law, recorded", [
    (_rate(Fr(1, 2), -1), True), (_rate(Fr(3, 2), 1), True),           # y = z^2, z^-2: (i)
    (_rate(Fr(2, 3), -1), False), (_rate(Fr(-2), -1), False),         # y = z^3, z^(1/3): (ii)
    (_rate(Fr(1, 3), -1), False), (_rate(Fr(-1), -1), False),         # y = z^(3/2), z^(1/2): (iii)
    (_rate(Fr(3), -1), False),                                          # y = z^(-1/2): (iii)
    (_subject(Fr(1, 2)), True), (_subject(Fr(3, 2)), True),           # q0 = R^2, R^(2/3): (i)
    (_subject(Fr(1, 3)), False), (_subject(Fr(3)), False),            # R^3, R^(1/3): (ii)
    (_subject(Fr(2, 3)), False), (_subject(Fr(2)), False),            # R^(3/2), R^(1/2): (iii)
])
def test_a_premise_is_recorded_only_where_the_inverse_has_an_even_numerator(law, recorded):
    """The derivation inverts b^e = z as b = z^(1/e), and 1/e decides whether z's sign is lost:
    (i) 1/e with an even numerator (2, -2, 2/3) is real for z < 0 too, where b^e = z has no real b. The formula goes
        on as if the law held there, so z > 0 is a premise.
    (ii) 1/e with an odd numerator and an odd denominator (3, 1/3) is an odd power or root, real on both sides with the
        sign kept: nothing to record.
    (iii) 1/e with an odd numerator and an even denominator (3/2, 1/2, -1/2) is not real for z < 0. The formula has
        no value there: a limit of its domain, not a lost sign, so nothing is recorded. The rate row p = 1/3
        (y = z^(3/2)) is such a case, not a missed one.
    The single-term rate row inverts z = y^(1 - p) as y = z^(1/(1 - p)); a balance subject q0^p = R as q0 = R^(1/p)."""
    assert bool(D.premises(law)) == recorded
