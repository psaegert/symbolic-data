"""Replay checker for the derivation prior: verdicts on draws, on hand-written laws, and negative controls (a law, a
network or a formula changed after its solution was drawn must be caught)."""
import json
from fractions import Fraction as Fr
from pathlib import Path

import mpmath
import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N
from symbolic_data.derivation import replay as R

ARMS = {"derive": lambda rng: D.sample(rng), "bound": lambda rng: D.sample(rng, bind_units=True),
        "networks": lambda rng: N.sample(rng)}


def _draws(arm, n, seed=5):
    out, i = [], 0
    while len(out) < n:
        i += 1
        try:
            out.append((i, ARMS[arm](np.random.default_rng([seed, i]))))
        except Exception:  # noqa: BLE001  a refused draw: the next seed
            continue
    return out


def _check(tr, e, i, ctx=None):
    return R.check(tr, e, rng=np.random.default_rng([6, i]), ctx=ctx)


@pytest.fixture(scope="module")
def checked():
    return {arm: [(i, d, _check(d[0], d[1], i)) for i, d in _draws(arm, 40)] for arm in ARMS}


def test_draws_replay_and_most_pass(checked):
    for arm, rows in checked.items():
        verdicts = [r["verdict"] for _, _, r in rows]
        assert set(verdicts) <= set(R.VERDICTS), arm
        assert verdicts.count("pass") >= 0.8 * len(rows), (arm, verdicts)


def test_every_law_gets_its_points(checked):
    """A law real anywhere is evaluated at min_points points (16) or more, a few rare-region laws aside."""
    laws = [L for rows in checked.values() for _, _, r in rows for L in r["laws"] if L["points"]]
    assert sum(L["points"] >= 16 for L in laws) >= 0.95 * len(laws)


def test_every_law_kind_is_checked(checked):
    passed = {(L["kind"]) for rows in checked.values() for _, _, r in rows for L in r["laws"]
              if L["verdict"] == "pass" and L["holds"] > 0}
    assert {"BAL", "R1", "R2", "DIFF", "NET"} <= passed
    assert any(r["composition"]["verdict"] == "pass" for rows in checked.values() for _, _, r in rows)


def _passing(checked, kind, arms=("derive", "bound", "networks"), check=None):
    """(seed, draw, law) for the first passing laws of a kind (with a given check, if any)."""
    for arm in arms:
        for i, d, r in checked[arm]:
            if r["verdict"] != "pass":
                continue
            for L in r["laws"]:
                if L["kind"] == kind and L["verdict"] == "pass" and (check is None or check in L["checks"]):
                    yield i, d, L


def _scaled(T, k=Fr(3, 2)):
    """Term T with its coefficient multiplied by k."""
    c = T[2]
    if c is None:
        c2 = ("c", "exact", k)
    elif c[1] == "fit":
        c2 = ("c", "fit", c[2] * float(k))
    elif c[1] == "exact":
        c2 = ("c", "exact", Fr(c[2]) * k)
    else:
        c2 = ("c", "named", (Fr(c[2][0]) * k, c[2][1]))
    return (T[0], T[1], c2, T[3])


def _corrupt_and_check(i, d, q, change):
    ctx = R.Context(d[0], d[1])
    change(ctx, q)
    r = _check(d[0], d[1], i, ctx=ctx)
    return next(L for L in r["laws"] if L["q"] == q), r


@pytest.mark.parametrize("kind", ["BAL", "R1", "R2"])
def test_a_changed_law_is_caught(checked, kind):
    """A term's coefficient times 3/2 after the solution was drawn: the law no longer holds."""
    def change(ctx, q):
        n = ctx.rel[q]
        if kind == "BAL":
            terms = list(n[3])
            j = max(range(len(terms)), key=lambda k: len(terms[k][3]))       # a term with factors (not a bare 1)
            terms[j] = _scaled(terms[j])
            ctx.rel[q] = (n[0], n[1], n[2], terms)
        else:
            d = dict(n[3])
            t0 = d["terms"][0]
            d["terms"] = [t0[:-1] + (_scaled(t0[-1]),)] + list(d["terms"][1:])
            ctx.rel[q] = (n[0], n[1], n[2], d)
    tried = 0
    for i, d, L in _passing(checked, kind):
        law, _ = _corrupt_and_check(i, d, L["q"], change)
        assert law["verdict"] == "fail", (kind, i, L["q"], law)
        tried += 1
        if tried == 5:
            break
    assert tried >= 3, kind


@pytest.mark.parametrize("role", ["dependent", "parameter"])
def test_a_changed_initial_value_is_caught(checked, role):
    """y0 replaced by another quantity: the rate law still holds, the initial value does not, so the law fails (a law
    solved for a parameter too: its start is checked through the law's solution for y)."""
    def change(ctx, q):
        n = ctx.rel[q]
        d = dict(n[3])
        d["y0"] = ("q", d["t"][1])
        ctx.rel[q] = (n[0], n[1], n[2], d)
    tried = 0
    for i, d, L in _passing(checked, "R1", check="initial value"):
        if L["role"] != role or R.Context(d[0], d[1]).rel[L["q"]][3]["y0"] is None:
            continue
        law, _ = _corrupt_and_check(i, d, L["q"], change)
        assert law["checks"]["rate law"][1] == 0 and law["verdict"] == "fail", (i, law)
        tried += 1
        if tried == 3:
            break
    assert tried >= 2


def test_a_parameter_solved_from_another_start_is_caught(checked):
    """A law solved for a parameter, its formula rebuilt from another start: every level curve still solves the rate
    law, but the parameter's value no longer puts the point on the solution through the start."""
    def change(ctx, q):
        n = ctx.rel[q]
        d = dict(n[3])
        d["y0"] = ("q", d["t"][1])
        ctx.sol[q] = D.ex((n[0], n[1], n[2], d))
    tried = 0
    for i, d, L in _passing(checked, "R1", check="inverse"):
        if R.Context(d[0], d[1]).rel[L["q"]][3]["y0"] is None:
            continue
        try:
            law, _ = _corrupt_and_check(i, d, L["q"], change)
        except (D.Unsolvable, X.NotIsolable, ZeroDivisionError):
            continue
        assert law["checks"]["inverse"][1] > 0 and law["verdict"] == "fail", (i, law)
        tried += 1
        if tried == 3:
            break
    assert tried >= 2


def test_a_changed_rate_is_caught(checked):
    """The differentiated law times 3/2: the rate no longer equals its partial derivative."""
    def change(ctx, q):
        ctx.xsol[q] = X.number(Fr(3, 2)) * ctx.xsol[q]
    tried = 0
    for i, d, L in _passing(checked, "DIFF"):
        law, _ = _corrupt_and_check(i, d, L["q"], change)
        assert law["verdict"] == "fail", (i, law)
        tried += 1
        if tried == 3:
            break
    assert tried >= 1


def test_a_changed_network_is_caught(checked):
    """One component's exponent changed after the readout was solved: the readout misses the network's states."""
    def change(ctx, q):
        n = ctx.rel[q]
        d = dict(n[3])
        d["exponents"] = [Fr(d["exponents"][0]) + 1] + list(d["exponents"][1:])
        ctx.rel[q] = (n[0], n[1], n[2], d)
    tried = 0
    for i, d, L in _passing(checked, "NET", arms=("networks",)):
        law, _ = _corrupt_and_check(i, d, L["q"], change)
        assert law["verdict"] == "fail", (i, law)
        tried += 1
        if tried == 5:
            break
    assert tried >= 3


def test_a_changed_formula_is_caught(checked):
    """The formula times 3/2: every law still holds, the composition does not."""
    tried = 0
    for arm in ("derive", "networks"):
        for i, d, r in checked[arm]:
            if r["verdict"] != "pass":
                continue
            ctx = R.Context(d[0], d[1])
            ctx.e = X.number(Fr(3, 2)) * ctx.e
            r2 = _check(d[0], d[1], i, ctx=ctx)
            assert r2["composition"]["verdict"] == "fail" and r2["verdict"] == "fail", (arm, i)
            tried += 1
            if tried % 3 == 0:
                break
    assert tried == 6


def _law(terms):
    return ("BAL", ("q", 0), "subject", terms)


def test_hand_written_balance_passes():
    """q0^2 = q1^2 + 5/2 q2, solved for q0."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(2))]), ("T", 1, None, [(("q", 1), Fr(2))]),
               ("T", 1, ("c", "exact", Fr(5, 2)), [(("q", 2), Fr(1))])])
    r = R.check(tr)
    assert r["verdict"] == "pass" and r["laws"][0]["holds"] >= 3


def test_a_balance_with_terms_of_one_sign_has_no_real_point():
    """-q0^2 - q1^2 = 0 has no real solution: its solution is never real at positive values."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(2))]), ("T", -1, None, [(("q", 1), Fr(2))])])
    r = R.check(tr, extra_points=20)
    assert r["verdict"] == "no real point" and r["laws"][0]["verdict"] == "no real point"


def test_a_failing_check_is_evaluated_again_at_more_digits():
    """A residual that cancels only beyond the working precision holds after the precision is raised."""
    def compute():
        big = mpmath.mpf(10) ** 60
        return [("cancellation", (big + 1) - big - 1, mpmath.mpf(1))]
    with mpmath.workdps(R.DPS):
        assert not R._holds(*compute()[0][1:])
    res = R._settle(compute)
    assert R._holds(*res[0][1:])


def _rate1(terms, y0=("q", 3), r=None, role="dependent"):
    """An order-1 law in q0(q1) (q0 solved for in the dependent role) with start q0(0) = y0."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": r, "terms": terms, "param": None, "regime": "real",
         "tanh": False, "y0": y0, "t0": None}
    return ("R1", ("q", 0), role, d)


def test_a_decay_continued_past_zero_is_extinction_not_failure():
    """dy/dt = -k sqrt(y) from y0 reaches zero at t = 2 sqrt(y0) / k; its solution (sqrt(y0) - k t / 2)^2 rises again
    after that. The misses lie past that time, so the law is extinction, and holds before it."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "extinction" and law["extinct"] > 0 and law["holds"] > 0 and law["fails"] == 0


def test_a_start_of_unknown_sign_is_checked_on_both_sides():
    """dy/dt = -k / (y - r): the sign of y0 - r picks the solution's branch, and was unknown when it was solved, so
    both sides of r get points."""
    tr = _rate1([(Fr(-1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))], r=("T", 1, None, [(("q", 4), Fr(1))]))
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert min(law["sides"].values()) >= 4 and law["points"] >= 16


def test_a_side_no_positive_input_reaches_is_reported():
    """dy/dt = -k / (y - r) with r = -q4: y0 - r = q3 + q4 is a sum, which the solver does not take to be positive,
    so both sides are swept for; positive inputs never reach the side below r, and the law reports that side as never
    reached (no point, no try) while it holds on the other."""
    tr = _rate1([(Fr(-1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))], r=("T", -1, None, [(("q", 4), Fr(1))]))
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["points"] >= 16
    assert law["sides"][-1] == 0 and law["sides_tried"][-1] == 0 and law["sides"][1] >= 16


def _param_law(terms, p):
    """An order-1 law in q0(q1) from q0(0) = q3, solved for the parameter q4."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": p, "r": None, "terms": terms, "param": ("q", 4), "regime": "real",
         "tanh": False, "y0": ("q", 3), "t0": None}
    return ("R1", ("q", 4), "parameter", d)


def _from_another_start(tr):
    """The law's context with the parameter's formula solved from the start q0(0) = q1 instead."""
    ctx = R.Context(tr)
    d = dict(tr[3])
    d["y0"] = ("q", d["t"][1])
    ctx.sol[tr[1][1]] = D.ex((tr[0], tr[1], tr[2], d))
    return ctx


def test_an_ill_conditioned_inverse_is_judged_by_its_backward_error(monkeypatch):
    """dt/dy = c q4 - K with c a float: the parameter's formula holds q4 to the rounding of the float 1/c, and the
    solution y = q3 + t / (c q4 - K) amplifies that rounding by K / (c q4 - K). Judged by the parameter's backward
    error the law passes; judged by the solution alone it misses at a point; and a parameter solved from another start
    misses under either judgement."""
    tr = _param_law([(Fr(0), Fr(0), ("T", 1, ("c", "fit", 2.26593040682922), [(("q", 4), Fr(1))])),
                     (Fr(0), Fr(0), ("T", -1, None, [(("q", 5), Fr(2)), (("q", 6), Fr(1)), (("q", 7), Fr(1))]))],
                    Fr(-1))
    law = R.check(tr, rng=np.random.default_rng(5))["laws"][0]
    assert law["verdict"] == "pass" and law["checks"]["inverse"] == [16, 0]
    other = R.check(tr, rng=np.random.default_rng(5), ctx=_from_another_start(tr))["laws"][0]
    assert other["verdict"] == "fail" and other["checks"]["inverse"][1] > 0
    monkeypatch.setattr(R, "_backward", lambda *a, **kw: None)
    law = R.check(tr, rng=np.random.default_rng(5))["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["inverse"][1] > 0


def test_an_even_rate_inverse_holds_on_the_reflected_solution(monkeypatch):
    """(dy/dt)^2 = q4 q5 + q6 has two solutions through the start, q3 + t sqrt(q4 q5 + q6) and its reflection in time,
    q3 - t sqrt(...); the parameter's formula (in (y - q3)^2) serves both. Points on the reflected one hold there
    (counted apart); without the reflection they miss; a parameter solved from another start misses on both."""
    tr = _param_law([(Fr(0), Fr(0), ("T", 1, None, [(("q", 4), Fr(1)), (("q", 5), Fr(1))])),
                     (Fr(0), Fr(0), ("T", 1, None, [(("q", 6), Fr(1))]))], Fr(2))
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["checks"]["inverse (other branch)"][0] > 0
    other = R.check(tr, rng=np.random.default_rng(1), ctx=_from_another_start(tr))["laws"][0]
    assert other["verdict"] == "fail" and other["checks"]["inverse"][1] > 0

    def unreflected(*a, **kw):
        raise R.Skip
    monkeypatch.setattr(R, "_reflected", unreflected)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["inverse"][1] > 0


@pytest.mark.parametrize("k,t,extinct", [(10 ** 9, 10 ** 9, True), (1, 5, True), (1, Fr(1, 1000), False)])
def test_extinction_is_found_however_close_to_the_start(k, t, extinct):
    """dy/dt = -k q2 sqrt(y) from y0 = 1 reaches zero at t = 2 / (k q2): at 10^-18 of the interval [0, t] for k = t =
    10^9, inside it for k = 1, t = 5; past t = 1/1000 for k = 1, where a miss is not extinction."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, ("c", "exact", Fr(k)), [(("q", 2), Fr(1))]))])
    with mpmath.workdps(R.DPS):
        env = {0: R.mp(0), 1: R.mp(t), 2: R.mp(1), 3: R.mp(1)}
        assert R._extinct(D.ex(tr), tr[3], env, R.mp(0), R.mp(0)) == extinct


def test_the_extinction_scan_does_not_grow_with_the_digits(monkeypatch):
    """The scan evaluates the solution as often at 2,000 digits as at 40, and its values (here near 10^6) leave the
    magnitude that sizes the precision rung untouched."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, ("c", "exact", Fr(1)), [(("q", 2), Fr(1))]))])
    calls, value = [0], R.value

    def counted(*a):
        calls[0] += 1
        return value(*a)
    monkeypatch.setattr(R, "value", counted)
    seen = []
    for dps in (R.DPS, 2000):
        calls[0] = 0
        with mpmath.workdps(dps):
            env = {0: R.mp(0), 1: R.mp(Fr(1, 1000)), 2: R.mp(1), 3: R.mp(10 ** 6)}
            R.TRACK["on"], R.TRACK["mag"] = True, 0
            try:
                assert not R._extinct(D.ex(tr), tr[3], env, R.mp(0), R.mp(0))
            finally:
                R.TRACK["on"] = False
        assert R.TRACK["mag"] == 0
        seen.append(calls[0])
    assert seen[0] == seen[1] > 0


@pytest.mark.parametrize("c,holds", [(-1, True), (-2, False)])
def test_a_check_is_settled_at_the_digits_its_own_values_need(c, holds):
    """1 + e^20000 - e^20000 + c: terms of 8,686 digits cancel, so the residual is right only at that many digits.
    The check is evaluated there (c = -1: zero, holds); a wrong residual (c = -2: -1) still misses, and with no float
    literal it gets no float floor."""
    big = ("f", "exp", ("n", Fr(20000)))
    node = ("+", (("n", Fr(1)), big, ("*", (("n", Fr(-1)), big)), ("n", Fr(c))))
    compute = lambda: [("residual", R.value(node, {}), mpmath.mpf(1))]  # noqa: E731
    with mpmath.workdps(R.DPS):
        assert not R._ok(compute()[0])
        assert R._ok(R._settle(compute)[0]) == holds


def test_a_new_node_kind_registers_a_rule(monkeypatch):
    """New relations (an approximation step, say) plug in through RULES."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))])])
    seen = []

    def rule(ctx, q, node, env):
        seen.append(q)
        return R.rule_balance(ctx, q, node, env)
    monkeypatch.setitem(R.RULES, "BAL", rule)
    assert R.check(tr)["verdict"] == "pass" and seen


def _fixed_residual(rel, moved):
    """A check whose residual does not shrink with precision, and moves by `moved` when the float literals move."""
    def compute():
        return [("float", mpmath.mpf(rel) + (moved if R.JITTER["eps"] else 0), mpmath.mpf(1))]
    return compute


def test_a_residual_within_its_float_error_holds_and_is_counted():
    res = R._settle(_fixed_residual(1e-10, 2e-9))
    assert R._ok(res[0])
    rec = R._rec(0, "BAL", "subject")
    R._record(rec, res)
    assert rec["holds"] == 1 and rec["float"] == 1


def test_a_residual_beyond_its_float_error_fails():
    res = R._settle(_fixed_residual(1e-3, 1e-15))
    assert not R._ok(res[0])


@pytest.mark.parametrize("offset,holds", [(Fr(1, 10 ** 11), True), (Fr(1, 10 ** 9), False)])
def test_the_float_floor_moves_literals_in_several_patterns(monkeypatch, offset, holds):
    """(x - y) M + offset with x, y adjacent floats that the first pattern moves together, so their moves cancel there
    (a floor near 1e-27); in a pattern that moves them apart the residual moves by about 4e-11. An offset of 1e-11 holds
    within that floor, though not with the first pattern alone; one of 1e-9 misses under every pattern."""
    import math
    for x in (k / 10 for k in range(1, 100)):
        y = math.nextafter(x, 1.0e9)
        signs = []
        for pattern in range(R.FLOAT_PATTERNS):
            R.JITTER["pattern"] = pattern
            signs.append(R._jitter_sign(x) == R._jitter_sign(y))
        R.JITTER["pattern"] = 0
        if signs[0] and not all(signs):
            break
    M = R.mp(2 * 10 ** 4) / R.mp(x)                            # moved apart: 1e-15 (x + y) M, about 4e-11

    def compute():
        return [("float", (R.value(("n", x), {}) - R.value(("n", y), {})) * M + R.mp(offset), R.mp(1))]
    assert R._ok(R._settle(compute)[0]) == holds
    monkeypatch.setattr(R, "FLOAT_PATTERNS", 1)
    assert not R._ok(R._settle(compute)[0])


def test_values_beyond_the_magnitude_bound_are_skipped_apart():
    """q0 = exp(10^14 q1) is far beyond any float at every leaf (q1 >= 1/30 * 10^-4): skipped as too large, never read
    as no real point."""
    big = ("f", "exp", 1e14, ("T", 1, None, [(("q", 1), Fr(1))]))
    tr = _law([("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(big, Fr(1))])])
    r = R.check(tr)
    law = r["laws"][0]
    assert law["verdict"] == "unevaluated" and law["large"] > 0 and law["own"] == 0
    assert r["verdict"] == "unevaluated"


@pytest.mark.parametrize("start", ["negative number", "negative quantity", "sign unknown", "positive quantity"])
def test_an_even_power_keeps_the_sign_of_its_start(start):
    """U^2 = U0^2 - t solved for U takes the root with U0's sign: U(0) = U0, and U keeps that sign while real."""
    c = {"negative number": X.number(-3), "negative quantity": -X.Q(2), "sign unknown": X.Q(2) - X.Q(3),
         "positive quantity": X.Q(2)}[start]
    G = {"A": X.ONE, "name": "pow", "e": Fr(2), "inner": lambda v: v}
    sol = D._solve(G, X.Q(0), -X.Q(1), 0, c=c, at=c)
    with mpmath.workdps(R.DPS):
        _assert_root_branch(c, sol)


def _assert_root_branch(c, sol):
    for q2, q3 in ((5, 2), (2, 5)):
        env = {1: mpmath.mpf(0), 2: mpmath.mpf(q2), 3: mpmath.mpf(q3)}
        u0 = R.value(c.n, env)
        assert abs(R.value(sol.n, env) - u0) < 1e-30
        env[1] = u0 ** 2 / 2
        u = R.value(sol.n, env)
        assert mpmath.sign(u) == mpmath.sign(u0) and abs(u * u - u0 * u0 / 2) < 1e-30


@pytest.mark.parametrize("at, want", [(None, (1, 1)), (X.ZERO, (1, -1)), (X.Q(1) * 2, (1, 1)), (X.Q(3), None)])
def test_abs_is_inverted_on_the_branch_through_the_start(at, want):
    """|q0 - q1| = q2 for q0: q1 + q2 without a start (as before); with a start, the branch of q0 - q1's sign there."""
    sol = X.isolate(X.F("abs", X.Q(0) - X.Q(1)), X.Q(2), 0, at=at)
    env = {1: mpmath.mpf(5), 2: mpmath.mpf(2), 3: mpmath.mpf(7)}
    got = R.value(sol.n, env)
    if want is not None:
        assert got == want[0] * env[1] + want[1] * env[2]
    else:                                                     # sign unknown: q3 - q1 = 2 > 0 here, so q1 + q2
        assert got == env[1] + env[2]
        env[3] = mpmath.mpf(3)                                # q3 - q1 = -2 < 0: q1 - q2
        assert R.value(sol.n, env) == env[1] - env[2]


def test_a_start_that_is_zero_as_written_takes_the_plain_root():
    """b0 = q2 - q2 at the start: the sign-carrying form would be 0 * infinity, so the root is the non-negative one."""
    root = X.sqrt(X.Q(3))
    assert X._branch(X.Q(1) - X.Q(2), root, 1, X.Q(2), lambda b0: pytest.fail("carried a zero start")) == root


def test_a_non_integer_even_power_keeps_the_non_negative_root():
    """(q1 - q2)^(2/3) = q3 is real only for q1 >= q2: solved for q1 from a start of unknown sign, the non-negative
    root q2 + q3^(3/2); from a start known below q2 (outside the law's real domain), refused."""
    L = X.power(X.Q(1) - X.Q(2), Fr(2, 3))
    assert set(X.isolate(L, X.Q(3), 1, at=X.Q(4)).n[1]) == set((X.Q(2) + X.power(X.Q(3), Fr(3, 2))).n[1])
    with pytest.raises(X.NotIsolable):
        X.isolate(L, X.Q(3), 1, at=X.ZERO)


START_BRANCH = Path(__file__).parent / "data" / "derivation_start_branch.jsonl"


def _decode(x):
    """The fixture's trajectory encoding: F a fraction, t a tuple, d a dict (as pairs), E an expression."""
    if isinstance(x, list):
        return [_decode(v) for v in x]
    if isinstance(x, dict):
        ((k, v),) = x.items()
        return {"F": lambda: Fr(*v), "t": lambda: tuple(_decode(u) for u in v),
                "d": lambda: {_decode(a): _decode(b) for a, b in v}, "E": lambda: X.E(_decode(v))}[k]()
    return x


def test_formulas_through_the_start_pass_where_principal_roots_fail(monkeypatch):
    """Draws whose formula changes when even roots are inverted through the start: 76 of 1,700 seeds in each of four
    configurations, and 77 of a second seed series (3,000 draws, 1,000 with bound units, 800 networks) whose formula or
    random stream changes. Solved on the principal branch, every formula that differs in value from the one through
    the start fails the checker, already at the points drawn before any extra point; solved through the start, no law
    of any of them fails. One draw holds a rate law whose terms of equal exponents cancel (dt/dy = -q2 y + q2 y), which
    the solver now refuses."""
    rows = [json.loads(line) for line in START_BRANCH.read_text().splitlines()]
    solve = D._solve
    counts = {"differs": 0, "refused": 0}
    for k, row in enumerate(rows):
        tr = _decode(row["tr"])
        if row["values"] == "refused":
            with pytest.raises(D.Unsolvable, match="equal exponents cancel"):
                R.check(tr, rng=np.random.default_rng([11, k]))
            counts["refused"] += 1
            continue
        new = R.check(tr, rng=np.random.default_rng([11, k]))
        assert new["verdict"] != "fail", (k, [L for L in new["laws"] if L["verdict"] == "fail"])
        if row["values"] == "differs":
            with monkeypatch.context() as m:
                m.setattr(D, "_solve", lambda *a, **kw: solve(*a, **{**kw, "at": None}))
                old = R.check(tr, rng=np.random.default_rng([11, k]), extra_points=0)
            counts["differs"] += 1
            assert old["verdict"] == "fail", (k, old["verdict"])
    assert len(rows) == 153 and counts["differs"] == 97 and counts["refused"] == 1


def test_like_terms_cancel_and_combine_whatever_they_hold():
    """Terms equal but for their numeric coefficient combine, functions included (q t - q t = 0, cosh(q1 q2) q3 -
    cosh(q1 q2) q3 = 0, 2 r + r = 3 r); terms that differ stay as written, in order."""
    q1, q2, q3 = X.Q(1), X.Q(2), X.Q(3)
    r = X.mul(X.F("cosh", X.mul(q1, q2)), q3)
    assert X.add(r, X.mul(X.number(-1), r)) == X.ZERO
    assert X.add(X.mul(q1, q2), X.mul(X.number(-1), q1, q2)) == X.ZERO
    assert X.add(X.mul(X.number(2), r), r) == X.mul(X.number(3), r)
    assert X.add(q1, r, X.mul(X.number(-1), r)) == q1
    assert X.add(q1, q2).n == ("+", (q1.n, q2.n)) and X.add(q2, q1).n == ("+", (q2.n, q1.n))
    assert X.add(r, X.mul(X.number(-1), X.F("cosh", X.mul(q1, q3)), q3)) != X.ZERO


@pytest.mark.parametrize("second,cancels", [(("q", 2), True), (("q", 6), False)])
def test_a_rate_law_whose_terms_of_equal_exponents_cancel_is_refused(second, cancels):
    """dy/dt = q2 y t - q2 y t + q5 t: the group of exponents (1, 1) has no coefficient, which the solver must not take
    for an affine law in y. Refused (Unsolvable); the same law with q2 y t - q6 y t solves."""
    tr = _rate1([(Fr(1), Fr(1), ("T", 1, None, [(("q", 2), Fr(1))])), (Fr(1), Fr(1), ("T", -1, None, [(second, Fr(1))])),
                 (Fr(0), Fr(1), ("T", 1, None, [(("q", 5), Fr(1))]))])
    if cancels:
        with pytest.raises(D.Unsolvable):
            D.ex(tr)
    else:
        D.ex(tr)
