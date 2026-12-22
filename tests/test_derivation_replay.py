"""Replay checker for the derivation prior: verdicts on draws, on hand-written laws, and negative controls (a law, a
network or a formula changed after its solution was drawn must be caught)."""
import json
import math
import types
from fractions import Fraction as Fr
from pathlib import Path

import mpmath
import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N
from symbolic_data.derivation import paths as P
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


def _double_roots(x, out):
    """The laws of a trajectory whose discriminant the regime decided as a double root: order 2 in the double case,
    order 1 with a quadratic row of sq = 0."""
    if isinstance(x, tuple) and x and x[0] in ("R1", "R2") and isinstance(x[3], dict) and "regime" in x[3]:
        if x[0] == "R2" and D.plan2(x[3])["case"] == "double":
            out.append(("R2", x[1][1]))
        if x[0] == "R1" and any(p.get("row") == "quad" and p["sq"] == 0 for p in D.plans(x[3])):
            out.append(("R1", x[1][1]))
    for y in (x if isinstance(x, (tuple, list)) else x.values() if isinstance(x, dict) else ()):
        _double_roots(y, out)
    return out


def test_a_double_root_holds_by_construction():
    """With every open discriminant taken as a double root (regime weights {double: 1}): an order-2 law in the double
    case has its restoring terms built as -(damping)^2 / 4, so that (A + B t) e^(-c1 t / 2) solves it, and replays;
    an order-1 law whose quadratic integrand would need c0 = c1^2 / (4 c2) by chance is redrawn instead. Draws with a
    double root are searched over 3,000 seeds (which seeds draw one depends on the rest of the generator; a law whose
    collected terms fix another case draws none): none fails, and at least three pass (the others stop short of a
    decision, at the step budget or at another of their laws)."""
    found = []
    for i in range(1, 3001):
        try:
            tr, e, raw, names = D.sample(np.random.default_rng([77, i]), regime={"double": 1.0})
        except Exception:  # noqa: BLE001  a refused draw
            continue
        laws = _double_roots(tr, [])
        assert not any(k == "R1" for k, _ in laws)
        if laws:
            found.append((i, R.check(tr, e, rng=np.random.default_rng([78, i]))["verdict"]))
    assert sum(v == "pass" for _, v in found) >= 3 and all(v != "fail" for _, v in found), found


def test_the_critical_restoring_force_is_a_quarter_of_the_damping_squared():
    """critical(): for damping terms -1.6 q1 q2 + 3 q4 (a fitted and an exact coefficient), the restoring terms are
    -(1/4)(-1.6 q1 q2 + 3 q4)^2 expanded, equal bases merged; a parameter in the restoring force is not taken."""
    v = [("v", Fr(1), Fr(0), ("T", -1, ("c", "fit", 1.6), [(("q", 1), Fr(1)), (("q", 2), Fr(1))])),
         ("v", Fr(1), Fr(0), ("T", 1, ("c", "exact", Fr(3)), [(("q", 4), Fr(1))]))]
    terms = D.critical([("u", Fr(1), Fr(0), ("T", -1, None, [(("q", 5), Fr(1))]))] + v, None)
    u = [T for dep, a, b, T in terms if dep == "u"]
    assert len(u) == 3 and all(len({b for b, _ in T[3]}) == len(T[3]) for T in u)
    env = {1: R.mp(Fr(3, 7)), 2: R.mp(5), 4: R.mp(Fr(2, 11)), 5: R.mp(9)}
    with mpmath.workdps(R.DPS):
        damping = mpmath.fsum(R.term_value(T, env) for _, _, _, T in v)
        assert abs(mpmath.fsum(R.term_value(T, env) for T in u) + damping ** 2 / 4) < 1e-14 * damping ** 2
    with pytest.raises(D.Unsolvable):
        D.critical([("u", Fr(1), Fr(0), ("T", -1, None, [(("q", 5), Fr(1))]))] + v, ("q", 5))


def test_the_critical_restoring_force_takes_a_damping_term_with_a_function_factor():
    """A damping term -6.556 log(q10 q11) q3: its square has the function factor twice (log(q10 q11)^2), merged like a
    quantity's factor; the order-2 law it makes holds."""
    log = ("f", "log", 1, ("T", 1, None, [(("q", 10), Fr(1)), (("q", 11), Fr(1))]))
    v = [("v", Fr(1), Fr(0), ("T", -1, ("c", "fit", 6.556), [(log, Fr(1)), (("q", 3), Fr(1))]))]
    terms = D.critical([("u", Fr(1), Fr(0), ("T", -1, None, [(("q", 5), Fr(1))]))] + v, None)
    (u,) = [T for dep, a, b, T in terms if dep == "u"]
    assert u[3] == [(log, Fr(2)), (("q", 3), Fr(2))]
    env = {10: R.mp(Fr(7, 3)), 11: R.mp(5), 3: R.mp(Fr(2, 9))}
    with mpmath.workdps(R.DPS):
        damping = R.term_value(v[0][3], env)
        assert abs(R.term_value(u, env) + damping ** 2 / 4) < 1e-14 * damping ** 2


def _rate1(terms, y0=("q", 3), r=None, role="dependent", p=Fr(1)):
    """An order-1 law in q0(q1) with start q0(0) = y0, (dy/dt)^p = RHS, solved for q0 (dependent) or for its time q1
    (independent)."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": p, "r": r, "terms": terms, "param": None, "regime": "real",
         "tanh": False, "y0": y0, "t0": None}
    return ("R1", ("q", 1) if role == "independent" else ("q", 0), role, d)


def _without_root_premises(monkeypatch):
    """No z > 0 premise where a law inverts an even-numerator power (derive._root_premises): the checker then reads
    the points past the inverted base's zero (past an extinction, on a reflected solution), which that premise puts
    outside the law's premises. A formula checked without its derivation's premises meets them there."""
    monkeypatch.setattr(D, "_root_premises", lambda q, roots: None)


def test_a_decay_continued_past_zero_is_extinction_not_failure(monkeypatch):
    """dy/dt = -k sqrt(y) from y0 reaches zero at t = 2 sqrt(y0) / k; the formula (sqrt(y0) - k t / 2)^2 rises again
    after that, where the solution rests at zero. The derivation took sqrt(y0) - k t / 2 > 0 where it inverted the
    square root, so the points past that time are outside its premises; the formula misses the rate law there, where
    a solution through the start exists (the rest state), so those misses count, named for why, and the law misses
    outside a premise. Without that premise the misses lie past that time inside the law's premises, so the law is
    extinction, and holds before it."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == R.OUTSIDE_MISS and law["outside"] > 0 and law["extinct"] == 0 and law["fails"] == 0
    assert law["holds"] > 0 and law["outside_misses"] > 0 and set(law["outside_checks"]) == {R.RESTS}
    _without_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "extinction" and law["extinct"] > 0 and law["holds"] > 0 and law["fails"] == 0


@pytest.mark.parametrize("seed", [1, 3, 4])
def test_a_start_of_unknown_sign_is_checked_on_both_sides(seed):
    """dy/dt = -k / (y - r): the sign of y0 - r picks the solution's branch, and was unknown when it was solved, so
    both sides of r get points. With r = 10^6 q4 the side y0 > r is rare among the sweeps' points (at most 2 of 16
    here), and only the sweep for that side gives it its side_points points."""
    tr = _rate1([(Fr(-1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))],
                r=("T", 1, ("c", "exact", Fr(10 ** 6)), [(("q", 4), Fr(1))]))
    law = R.check(tr, rng=np.random.default_rng(seed))["laws"][0]
    assert law["verdict"] == "pass" and min(law["sides"].values()) >= 4 and law["points"] >= 16
    bare = R.check(tr, rng=np.random.default_rng(seed), side_points=0)["laws"][0]
    assert bare["sides"][1] < 4


def test_a_side_no_positive_input_reaches_is_reported():
    """dy/dt = -k / (y - r) with r = -q4: y0 - r = q3 + q4 is a sum, which the solver does not take to be positive,
    so both sides are swept for; positive inputs never reach the side below r, and the law reports that side as never
    reached (no point, no try) while it holds on the other."""
    tr = _rate1([(Fr(-1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))], r=("T", -1, None, [(("q", 4), Fr(1))]))
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["points"] >= 16
    assert law["sides"][-1] == 0 and law["sides_tried"][-1] == 0 and law["sides"][1] >= 16


def _param_law(terms, p, param=4):
    """An order-1 law in q0(q1) from q0(0) = q3 (a phase q3 where its outer function takes one), solved for the
    parameter q4 (or param)."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": p, "r": None, "terms": terms, "param": ("q", param), "regime": "real",
         "tanh": False, "y0": ("q", 3), "t0": None}
    return ("R1", ("q", param), "parameter", d)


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
    error the law passes, and a parameter solved from another start misses. Judged by the solution alone the law
    fails: the residual (463 of a scale of 537 at one point) depends on the literal as near a pole (the moves are
    linear only below FLOAT_EPS / 2^8 and change sign above), its slope scaled back to FLOAT_EPS (1,246) is capped
    by the largest move measured (38; 71 at FLOAT_EPS / 16), and no move explains the residual. A float error that is
    unbounded in a literal and has no backward route fails: a false fail is listed for reading, where a floor that
    spans the scale would leave a wrong formula with a bounded steep term undecided."""
    tr = _param_law([(Fr(0), Fr(0), ("T", 1, ("c", "fit", 2.26593040682922), [(("q", 4), Fr(1))])),
                     (Fr(0), Fr(0), ("T", -1, None, [(("q", 5), Fr(2)), (("q", 6), Fr(1)), (("q", 7), Fr(1))]))],
                    Fr(-1))
    law = R.check(tr, rng=np.random.default_rng(5))["laws"][0]
    assert law["verdict"] == "pass" and law["checks"]["inverse"] == [16, 0]
    other = R.check(tr, rng=np.random.default_rng(5), ctx=_from_another_start(tr))["laws"][0]
    assert other["verdict"] == "fail" and other["checks"]["inverse"][1] > 0
    monkeypatch.setattr(R, "_backward", lambda *a, **kw: None)
    law = R.check(tr, rng=np.random.default_rng(5))["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["inverse"][1] > 0 and not law["undecided"]


def _exp_param_law():
    """dq1/dq2 = (c q0 q3 - 2 pi q4 q3 / q5) q1 from q1(0) = q6, solved for q0, with c a float: q0's formula carries
    the folded float 1/c, and the solution for y is q6 exp(q2 k), k the difference of the two rate terms."""
    pi_term = ("T", -1, ("c", "pi", (Fr(2), Fr(1))), [(("q", 4), Fr(1)), (("q", 3), Fr(1)), (("q", 5), Fr(-1))])
    terms = [(Fr(1), Fr(0), ("T", 1, ("c", "fit", 6.674732587761794), [(("q", 0), Fr(1)), (("q", 3), Fr(1))])),
             (Fr(1), Fr(0), pi_term)]
    d = {"y": ("q", 1), "t": ("q", 2), "p": Fr(1), "r": None, "terms": terms, "param": ("q", 0), "regime": "real",
         "tanh": False, "phase": False, "y0": ("q", 6), "t0": None}
    return ("R1", ("q", 0), "parameter", d)


def _inverse_at(tr, leaves, rel=0):
    """The inverse check at the leaves, with the parameter at its formula's value (moved by rel, relative)."""
    ctx = R.Context(tr)
    with mpmath.workdps(R.DPS):
        env = {q: mpmath.mpf(v) for q, v in leaves.items()}
        env[0] = R.value(ctx.sol[0].n, env) * (1 + mpmath.mpf(rel))
        return R._inverse(ctx, 0, tr[3], env, env[1], env[2])


def test_an_exponential_inverse_off_by_a_factor_is_judged_by_its_backward_error_in_log():
    """At q4 q3 / q5 = 3e11 and q2 = 43,333 the rate's two terms cancel 1.8e12 to -3.6e-4, so the folded literal's
    rounding (c * float(1/c) = 1 - 1.1e-16) puts the solution for y off by a factor of about 157 (y = 0.0315 against
    0.0002). One Newton step in y lands nowhere near; steps in log|y|, where the solution is
    linear in q0, land at once, on a q0 within 4e-17 (relative) of the formula's. A parameter off by 1e-9 or 1e-11
    is still a miss: its backward error is far above TOL (negative control, at a point where exp stays in range)."""
    tr = _exp_param_law()
    c = _inverse_at(tr, {1: "0.0002", 2: "43333.3333333333", 3: "100361.84461", 4: "36000", 5: "0.0125",
                         6: "1238.09523809524"})
    assert c[0] == "inverse" and R._ok(c) and abs(c[1]) < 1e-15 * c[2], c
    moderate = {1: "1.238e-3", 2: "1e10", 3: "1", 4: "1", 5: "1", 6: "1.238"}
    assert R._ok(_inverse_at(tr, moderate))
    for rel in ("1e-9", "1e-11"):
        assert not R._ok(_inverse_at(tr, moderate, rel)), rel


def _cancelling(e, rel=None):
    """dy/dt = q4 from q0(0) = q3, solved for q0 = q3 + q4 t, with the formula written (K + q0) - K, K = q5^q6 (times
    rel where given): an intermediate value beyond 2^MAG_MAX, whose sum cancels to the moderate value."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "param": None, "regime": "real", "tanh": False,
         "terms": [(Fr(0), Fr(0), ("T", 1, None, [(("q", 4), Fr(1))]))], "y0": ("q", 3), "t0": None}
    ctx = R.Context(("R1", ("q", 0), "dependent", d))
    sol = ctx.sol[0].n if rel is None else ("*", (("n", rel), ctx.sol[0].n))
    K = ("^", ("s", 5), ("s", 6))
    ctx.sol[0] = types.SimpleNamespace(n=("+", (("+", (K, sol)), ("*", (("n", Fr(-1)), K)))))
    leaves = {1: Fr(7, 3), 3: Fr(5, 2), 4: Fr(11, 7), 5: Fr(3), 6: Fr(e)}
    return R._settle(lambda: R._point(ctx, leaves, only={0})[0])


def test_a_formula_beyond_the_bound_is_evaluated_at_the_digits_its_sums_need():
    """K = 3^100000 = 2^158,496 lies beyond 2^MAG_MAX, so the formula is evaluated at the wider bound (_wider); its sum
    K + q0 needs 47,773 digits to keep q0, and at the ladder's 40 to 640 the formula comes out 0 and misses. The wider
    evaluation's sums size a rung of _settle's ladder: there the formula holds. Wrong by 1e-9 it still fails ("formula
    too large"), and where the sums need more than MAX_DPS digits (3^120000) the miss is not decided (LARGE_MISS)."""
    res = _cancelling(100000)
    assert isinstance(res, list) and all(R._ok(c) for c in res) and {c[0] for c in res} >= {"rate law"}, res
    res = _cancelling(100000, Fr(10 ** 9 + 1, 10 ** 9))
    assert isinstance(res, list) and any(c[0] == R.TOO_LARGE and not R._ok(c) for c in res), res
    assert _cancelling(120000) == R.LARGE_MISS


def test_a_formula_beyond_even_the_wider_bound_fails_whatever_its_sums_needed():
    """(K + q0) - K + (q5^q7)^2, K = 3^120000: at the wider bound the sum K + q0 is evaluated (it needs more than
    MAX_DPS digits), then (3^800000)^2 = 2^2,536,000 leaves even the wider bound. The evaluation does not complete, so
    its sums size nothing: the point fails as "formula too large", as a formula beyond the wider bound always has, and
    is not left undecided as a cancelling sum would be (LARGE_MISS). Fails on the checker before this change."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "param": None, "regime": "real", "tanh": False,
         "terms": [(Fr(0), Fr(0), ("T", 1, None, [(("q", 4), Fr(1))]))], "y0": ("q", 3), "t0": None}
    ctx = R.Context(("R1", ("q", 0), "dependent", d))
    K = ("^", ("s", 5), ("s", 6))
    over = ("^", ("^", ("s", 5), ("s", 7)), ("n", Fr(2)))
    cancel = ("+", (("+", (K, ctx.sol[0].n)), ("*", (("n", Fr(-1)), K))))
    ctx.sol[0] = types.SimpleNamespace(n=("+", (cancel, over)))
    leaves = {1: Fr(7, 3), 3: Fr(5, 2), 4: Fr(11, 7), 5: Fr(3), 6: Fr(120000), 7: Fr(800000)}
    res = R._settle(lambda: R._point(ctx, leaves, only={0})[0])
    assert isinstance(res, list) and any(c[0] == R.TOO_LARGE and not R._ok(c) for c in res), res


def _riccati(rel=None):
    """dq1/dq7 = q9 - (q5^q2 / q3) (q1 - r) - (q1 - r)^2 / q10 from q1(0) = q11, r = q6^(1/2) / q8, solved for q1 (its
    formula times rel where given)."""
    d = {"y": ("q", 1), "t": ("q", 7), "p": Fr(1), "r": ("T", 1, None, [(("q", 8), Fr(-1)), (("q", 6), Fr(1, 2))]),
         "terms": [(Fr(0), Fr(0), ("T", 1, None, [(("q", 9), Fr(1))])),
                   (Fr(1), Fr(0), ("T", -1, None, [(("q", 3), Fr(-1)), (("q", 5), ("q", 2))])),
                   (Fr(2), Fr(0), ("T", -1, None, [(("q", 10), Fr(-1))]))],
         "param": None, "regime": "real", "tanh": False, "phase": False, "y0": ("q", 11), "t0": None}
    ctx = R.Context(("R1", ("q", 1), "dependent", d))
    if rel is not None:
        ctx.sol[1] = types.SimpleNamespace(n=("*", (("n", rel), ctx.sol[1].n)))
    return ctx


def test_a_formula_below_even_the_wider_bound_is_not_decided():
    """At q5^q2 = 798.675^8000 = 2^77,132 the linear coefficient is beyond 2^MAG_MAX, and the formula is evaluated at
    the wider bound; there it meets exp(-2 sqrt(D) t) with sqrt(D) about 2^77,135, a value below even that bound at
    every rung of the ladder (its exponent has 77,000 bits). Evaluated without an exponent bound, at 47,000 digits, the
    formula holds there (rate-law residual 1e-563 relative); within the checker's bounds no rung evaluates it, and the
    point is not decided (SMALL), as below the bound itself, where it was "formula too large". The same law with its
    formula wrong by 1e-9 still fails at a point where nothing leaves the bound, and holds there unchanged."""
    big = {2: Fr(8000), 3: Fr(1, 100), 5: Fr(798675, 1000), 6: Fr(290, 19), 7: Fr(1, 10), 8: Fr(8, 55), 9: Fr(7, 120),
           10: Fr(1, 19000), 11: Fr(150000, 23)}
    ctx = _riccati()
    assert R._settle(lambda: R._point(ctx, big, only={1})[1]) == R.SMALL
    moderate = {**big, 2: Fr(1), 3: Fr(1), 5: Fr(2), 10: Fr(1)}
    res = R._settle(lambda: R._point(ctx, moderate, only={1})[1])
    assert isinstance(res, list) and all(R._ok(c) for c in res), res
    bad = _riccati(Fr(10 ** 9 + 1, 10 ** 9))
    res = R._settle(lambda: R._point(bad, moderate, only={1})[1])
    assert isinstance(res, list) and any(c[0] == "rate law" and not R._ok(c) for c in res), res


def _tanh_law(phase=True, rel=None):
    """dq0/dq1 = q4 - q0^2 / q2^2 from q3 (a phase: q0 = A tanh(A q1 / q2^2 + q3), A = q2 sqrt(q4); else q0(0) =
    q3), solved for q1 (its formula times rel where given)."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "param": None, "regime": "real", "tanh": True,
         "phase": phase, "y0": ("q", 3), "t0": None,
         "terms": [(Fr(2), Fr(0), ("T", -1, None, [(("q", 2), Fr(-2))])),
                   (Fr(0), Fr(0), ("T", 1, None, [(("q", 4), Fr(1))]))]}
    ctx = R.Context(("R1", ("q", 1), "independent", d))
    if rel is not None:
        ctx.sol[1] = types.SimpleNamespace(n=("*", (("n", rel), ctx.sol[1].n)))
    return ctx


def test_a_start_on_an_equilibrium_within_the_path_digits_is_not_decided(monkeypatch):
    """A phase start -23,333 puts the start A tanh(-23,333) within 2 e^-46,667 (10^-20,267) of the equilibrium -A,
    with A = 2.1e495: the path integrals, at every rung up to 1,050 digits, read the rate there as 0 and put the
    point's y (4.9e489) past a blow-up, reached at another time than the formula's 1.3e-485 (a miss). Measured at the
    point (at 50,000 digits the rate's terms cancel to 10^-20,267), the start lies on the equilibrium below the path's
    digits, and the formula leaves it: the value check is not decided there, and the reason names the distance. At a
    phase of -2, which the path resolves, the right formula holds and one wrong by 1e-9 still fails its value check
    (at the far start it fails by its rate law, which the start does not touch)."""
    monkeypatch.setitem(R.EQUI, "law", 1)                             # the law being settled, as _check sets it
    big = {0: Fr(494) * Fr(10) ** 487, 2: Fr(1100), 3: Fr(-70000, 3), 4: Fr(373) * Fr(10) ** 982}
    res = R._settle(lambda: R._point(_tanh_law(), big, only={1})[1])
    value = [c for c in res if c[0] == R.VALUE]
    assert len(value) == 1 and len(value[0]) == 2 and value[0][1].startswith(R.EQUILIBRIUM), res
    assert "10^-20267" in value[0][1] and all(R._ok(c) for c in res), res
    bad = _tanh_law(rel=Fr(10 ** 9 + 1, 10 ** 9))
    moderate = {0: Fr(3, 2), 2: Fr(2), 3: Fr(-2), 4: Fr(1)}
    assert all(R._ok(c) for c in R._settle(lambda: R._point(_tanh_law(), moderate, only={1})[1]))
    res = R._settle(lambda: R._point(bad, moderate, only={1})[1])
    assert any(c[0] == R.VALUE and len(c) > 2 and not R._ok(c) for c in res), res


def test_a_start_exactly_on_an_equilibrium_or_a_formula_that_stays_keeps_its_miss(monkeypatch):
    """The measure leaves a miss as it is where the start is the law's equilibrium at every digits up to MAX_DPS
    (q0(0) = q3 = 2 = q2 sqrt(q4)), or where the formula's value at the point is its start's (a constant formula);
    and where the path's digits resolve the start (a phase of -2)."""
    monkeypatch.setitem(R.EQUI, "law", 1)
    ctx = _tanh_law(phase=False)
    node = ctx.rel[1]
    py = D.plans(node[3])[0]
    on = {2: mpmath.mpf(2), 3: mpmath.mpf(2), 4: mpmath.mpf(1)}
    assert R._equilibrium_start((ctx, 1, node, {**on, 0: mpmath.mpf(1)}, py, mpmath.mpf(1)), R.PATH_DPS) is None
    near = {2: mpmath.mpf(1100), 3: mpmath.mpf(-70000) / 3, 4: mpmath.mpf(373) * mpmath.mpf(10) ** 982}
    phased = _tanh_law()
    with mpmath.workdps(R.PATH_DPS):
        u0 = R._start1(phased, 1, phased.rel[1], near, mpmath.mpf(0), py)[0]
    probe = (phased, 1, phased.rel[1], near, py, u0)                      # the formula's value is the start's
    assert R._equilibrium_start(probe, R.PATH_DPS) is None
    probe = (phased, 1, phased.rel[1], near, py, mpmath.mpf(494) * mpmath.mpf(10) ** 487)
    assert R._equilibrium_start(probe, R.PATH_DPS).startswith(R.EQUILIBRIUM)
    moderate = {2: mpmath.mpf(2), 3: mpmath.mpf(-2), 4: mpmath.mpf(1)}
    assert R._equilibrium_start((phased, 1, phased.rel[1], moderate, py, mpmath.mpf(1.5)), R.PATH_DPS) is None


def test_a_probe_left_by_another_law_keeps_the_miss(monkeypatch):
    """The equilibrium measure reads the probe the last order-1 value check left (EQUI["last"]); it applies only
    where that probe is of the law being settled (EQUI["law"]). A probe of law 1 at a start on its equilibrium labels
    law 1's value miss not decided; the same probe while another law is settled leaves the miss as it is."""
    phased = _tanh_law()
    node = phased.rel[1]
    py = D.plans(node[3])[0]
    near = {2: mpmath.mpf(1100), 3: mpmath.mpf(-70000) / 3, 4: mpmath.mpf(373) * mpmath.mpf(10) ** 982}
    probe = (phased, 1, node, near, py, mpmath.mpf(494) * mpmath.mpf(10) ** 487)
    miss = [("rate law", mpmath.mpf(0), mpmath.mpf(1)), (R.VALUE, mpmath.mpf(1), mpmath.mpf(1))]
    for law, labelled in ((1, True), (0, False), (None, False)):
        monkeypatch.setitem(R.EQUI, "last", probe)
        monkeypatch.setitem(R.EQUI, "law", law)
        res = R._deep_path(lambda: miss, list(miss), [R.PATH_DPS])
        value = res[1]
        if labelled:
            assert len(value) == 2 and value[1].startswith(R.EQUILIBRIUM), res
        else:
            assert res == miss, res


def test_an_even_rate_inverse_holds_on_the_reflected_solution(monkeypatch):
    """(dy/dt)^2 = q4 q5 + q6 has two solutions through the start, q3 + t sqrt(q4 q5 + q6) and its reflection in time,
    q3 - t sqrt(...); the parameter's formula (in (y - q3)^2) serves both. The derivation took the first, inverting the
    square root with (y - q3) / t as its base, but records no premise on that base (derive._both_branches): its points
    of negative base are on the reflection, where the law and the formula both hold. They are checked, and hold there
    (counted as "inverse (other branch)"); without the reflection they miss; a parameter solved from another start
    misses on both."""
    tr = _param_law([(Fr(0), Fr(0), ("T", 1, None, [(("q", 4), Fr(1)), (("q", 5), Fr(1))])),
                     (Fr(0), Fr(0), ("T", 1, None, [(("q", 6), Fr(1))]))], Fr(2))
    assert not R.Context(tr).premises
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["outside"] == 0 and law["checks"]["inverse (other branch)"][0] > 0
    other = R.check(tr, rng=np.random.default_rng(1), ctx=_from_another_start(tr))["laws"][0]
    assert other["verdict"] == "fail" and other["checks"]["inverse"][1] > 0

    monkeypatch.setattr(R, "_reflection", lambda *a, **kw: None)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["inverse"][1] > 0


def test_the_time_reflection_is_about_the_law_s_start():
    """The law of the test above from a start at t0 = q7, not 0: the base it inverts, (y - q3) / (t - q7), changes
    sign under the reflection about the start, t -> 2 q7 - t (derive._odd_in_time), so it records no premise, and the
    points of negative base are read on the reflected solution and hold there. About 0, t -> -t, the base does not
    change sign and the premise would be kept."""
    tr = _param_law([(Fr(0), Fr(0), ("T", 1, None, [(("q", 4), Fr(1)), (("q", 5), Fr(1))])),
                     (Fr(0), Fr(0), ("T", 1, None, [(("q", 6), Fr(1))]))], Fr(2))
    tr = (tr[0], tr[1], tr[2], {**tr[3], "t0": ("q", 7)})
    assert not R.Context(tr).premises
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["outside"] == 0 and law["checks"]["inverse (other branch)"][0] > 0


def test_a_non_autonomous_even_rate_law_keeps_its_root_premise():
    """(dy/dt)^2 = q4 q5 t has two solutions through the start too, q3 +- (2/3) sqrt(q4 q5) t^(3/2), and the
    parameter's formula serves both, but the other one is not the reflection in time (the right-hand side holds t),
    which is all the checker reads of it. Its points would be held against the solver's solution and miss, so the
    derivation keeps its premise on the base it inverted (derive._both_branches) and they stay outside: lost coverage,
    counted as the law's outside points."""
    tr = _param_law([(Fr(0), Fr(1), ("T", 1, None, [(("q", 4), Fr(1)), (("q", 5), Fr(1))]))], Fr(2))
    assert R.Context(tr).premises.get(4)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] != "fail" and law["outside"] > 0 and "inverse (other branch)" not in law["checks"]


def test_a_root_the_time_reflection_does_not_flip_keeps_its_premise():
    """(dy/dt)^2 = q6 - q4 q0^2 with the phase q3, solved for q6: q6 = q4 (q0 / sin(q3 + sqrt(q4) q1))^2 inverts the
    amplitude z = q0 / sin(q3 + sqrt(q4) q1). The law is autonomous with an even rate power, but z does not change sign
    under the time reflection (derive._odd_in_time): z <= 0 is not the other solution but where no real q6 fits (the
    amplitude is never negative, sin is). The law keeps that premise, and its points there are outside, not failed;
    without it the formula misses there on both branches."""
    def T(sign, *qs):
        return ("T", sign, None, [(("q", q), Fr(1)) for q in qs])
    tr = _param_law([(Fr(2), Fr(0), T(-1, 4)), (Fr(0), Fr(0), T(1, 6))], Fr(2), param=6)
    (z,) = R.Context(tr).premises[6]
    assert X.symbols(z) == {0, 1, 3, 4}
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["fails"] == 0 and law["outside"] > 0


def _branch_point_law():
    """(dy/dt)^2 = q2 - q4 q0 from q0(0) = q3, solved for q0: the solver writes q2/q4 - q0 = z^2 with
    z = sqrt(q2/q4 - q3) - sqrt(q4) q1 / 2, and past z = 0 the squared law's solution through the start is not unique
    (a branch point). Returns the law and z."""
    def T(sign, *qs):
        return ("T", sign, None, [(("q", q), Fr(1)) for q in qs])
    tr = _rate1([(Fr(0), Fr(0), T(1, 2)), (Fr(1), Fr(0), T(-1, 4))], p=Fr(2))
    z = X.sqrt(X.Q(2) * X.power(X.Q(4), -1) - X.Q(3)) - X.sqrt(X.Q(4)) * X.Q(1) * X.number(Fr(1, 2))
    return tr, z


def _wrong_past(tr, z):
    """The law's check with its solution times 1 + [z <= 0] / 100: a formula wrong only past the branch point."""
    ctx = R.Context(tr)
    a = X.F("abs", z)
    ctx.sol[0] = (X.ONE + X.number(Fr(1, 100)) * (a - z) / (X.number(2) * a)) * ctx.sol[0]
    ctx.e = ctx.sol[0]
    return R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]


def test_a_dependent_law_past_its_branch_point_records_no_premise():
    """A formula wrong only past the branch point of _branch_point_law is a negative control. The law records no root
    premise there (derive._past_branch_point), so the checker reads those points and the rate law misses: fail. The
    true law decides nothing past the branch point (the integrated value is not unique there) and is undecided."""
    tr, z = _branch_point_law()
    assert not R.Context(tr).premises.get(0)
    true = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert true["verdict"] == "undecided" and true["fails"] == 0 and true["outside"] == 0
    assert true["undecided"].get("integrated value: branch point", 0) > 0
    law = _wrong_past(tr, z)
    assert law["verdict"] == "fail" and law["checks"]["rate law"][1] > 0 and law["outside"] == 0


def test_a_non_autonomous_dependent_law_past_its_branch_point_records_no_premise(monkeypatch):
    """(dy/dt)^2 = q1 (q2 - q4 q0) from q0(0) = q3, solved for q0: _branch_point_law with t on the right-hand side, still
    an order-1 law solved for its dependent quantity with an even rate power, whose solution through the start is not
    unique past the zero of the base it inverts (a branch point). It records no root premise either
    (derive._past_branch_point): the true law is undecided there, and a formula wrong only past the branch point fails,
    read at points inside. (With a reference the formula meets at the branch point, (dy/dt)^2 = -q4 q1 (q0 - q5), the
    planted 1 % carries the formula across q5, and its misses there read as past an extinction, counted apart.)"""
    def T(sign, *qs):
        return ("T", sign, None, [(("q", q), Fr(1)) for q in qs])
    tr = _rate1([(Fr(0), Fr(1), T(1, 2)), (Fr(1), Fr(1), T(-1, 4))], p=Fr(2))
    assert not R.Context(tr).premises.get(0)
    true = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert true["verdict"] == "undecided" and true["fails"] == 0 and true["outside"] == 0
    assert true["undecided"].get("integrated value: branch point", 0) > 0
    with monkeypatch.context() as m:                           # the base, as the solver writes it
        m.setattr(D, "_past_branch_point", lambda n: False, raising=False)
        (z,) = R.Context(tr).premises[0]
    law = _wrong_past(tr, z)
    assert law["verdict"] == "fail" and law["checks"]["rate law"][1] > 0 and law["outside"] == 0


def test_a_law_that_misses_outside_its_premises_does_not_pass(monkeypatch):
    """The same negative control with the root premise restored: the wrong points are outside, where the checker runs
    the law's checks with the premise set aside and counts the misses (outside_misses). A law with any does not pass:
    it takes a verdict of its own (misses outside a premise), counted apart to be read; the misses are the rate law's,
    named as such. Past the branch point solutions through the start exist (not unique, each bound by the rate law):
    the value check there is not decided ("branch point"), and the rate law's misses count. A check not decided at a
    point outside is no hold: the true law, none missed, is undecided by its outside points, as without the premise;
    the wrong law keeps the class of its misses, with those points counted beside it (outside_undecided)."""
    tr, z = _branch_point_law()
    monkeypatch.setattr(D, "_past_branch_point", lambda n: False, raising=False)
    assert len(R.Context(tr).premises[0]) == 1                  # z, as the solver writes it
    true = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert true["verdict"] == "undecided" and true["outside"] > 0 and true["outside_misses"] == 0
    assert true["outside_undecided"] == true["outside"]
    assert set(true["undecided"]) == {"outside: integrated value: branch point"}
    law = _wrong_past(tr, z)
    assert law["verdict"] == R.OUTSIDE_MISS and law["fails"] == 0 and law["outside_misses"] > 0
    assert set(law["outside_checks"]) == {R.RATE_LAW} and law["outside_undecided"] > 0


def test_only_the_integrators_end_of_the_solution_sets_a_rate_law_miss_apart():
    """At a point outside a premise, a rate-law miss counts apart only where the point's value check reads past a
    blow-up or past the domain's end (no solution through the start continues there): never past a branch point, at
    a point no solution reaches for another reason, at a value check that is not decided or that misses, or for the
    premise alone. Every other check counts as it is."""
    one = mpmath.mpf(1)
    rate, start = (R.RATE_LAW, one, one), ("initial value", one, one)
    for value, apart in [(R.VALUE + " past blow-up", True), (R.VALUE + " past domain end", True),
                         (R.VALUE + " past branch", False), (R.VALUE + " past extinction", False),
                         (R.VALUE + " past " + R.NEVER_REACHED, False), (R.VALUE + " past " + R.NO_COEFFICIENT, False),
                         (R.VALUE, False)]:
        for law in (rate, (R.RATE_EXTINCT, one, one)):
            res = [law, start, (value, one, one)]
            assert R._claimed(res) == ([start, (value, one, one)] if apart else res), value
    res = [rate, start, (R.VALUE, "branch point")]
    assert R._claimed(res) == res
    assert R._claimed([rate, start]) == [rate, start]
    assert R._claimed(R.OUTSIDE) == R.OUTSIDE


def test_a_rate_law_miss_outside_a_premise_where_no_time_reaches_the_point_counts():
    """dy/dt = -q2 (y - q5)^3 from q3, solved for t, never reaches a y on the other side of q5: there the value check
    reads past never reached, a reason no solution reaches the point other than its end. With a premise
    (y - q5) / (q3 - q5) > 0 that puts those points outside, the true law passes with no miss outside counted (its
    rate law holds there). A time formula wrong by 1 % only outside (a planted error) misses there on the rate law
    alone (the start lies inside, the value check is set apart), and that miss counts: the law does not pass. A
    rate-law miss is set apart only where the value check reads past a blow-up or the domain's end, not past any
    other reason (past extinction and past branch cannot host this control: a rate-law miss past an extinction is set
    apart by its own rule, and an even law reaching a branch reads branch point, not past)."""
    tr = _rate1([(Fr(3), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))], r=("T", 1, None, [(("q", 5), Fr(1))]),
                role="independent")
    z = (X.Q(0) - X.Q(5)) * X.power(X.Q(3) - X.Q(5), -1)

    def law(planted):
        ctx = R.Context(tr)
        ctx.premises = {**ctx.premises, 1: (z,)}
        if planted:                                            # 1 + [z <= 0] / 100
            a = X.F("abs", z)
            ctx.sol[1] = (X.ONE + X.number(Fr(1, 100)) * (a - z) / (X.number(2) * a)) * ctx.sol[1]
            ctx.e = ctx.sol[1]
        return R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    true = law(False)
    assert true["verdict"] == "pass" and true["fails"] == 0 and true["outside"] > 0 and true["outside_misses"] == 0
    wrong = law(True)
    assert wrong["verdict"] == R.OUTSIDE_MISS and wrong["fails"] == 0 and wrong["outside_misses"] > 0
    assert set(wrong["outside_checks"]) == {R.RATE_LAW}          # an ordinary rate-law miss, not past an extinction


def test_a_point_past_the_reflected_solutions_zero_is_not_on_it(monkeypatch):
    """(dy/dt)^2 = q4 q0 from q0(0) = q3, solved for q4: the formula 4 (sqrt(q0) + sqrt(q3))^2 / q1^2 puts every point
    on (sqrt(q3) - sqrt(q4) t / 2)^2 past its zero, where it rises again: a solution of the squared law only through
    q0 = 0, on neither branch through the start. The reflected solution meets those points, and its own residual,
    the root form dy/dt = +sqrt(q4 y) of the solver's solution at the reflected time, misses there; the law's own
    formula holds on both branches. Without that residual the law still does not pass: the value check finds the
    solution through the start at the formula's coefficient reaching the root 0 before t, past which the squared
    law's solution is not unique, so it decides nothing there (undecided). The law's own formula passes with none of
    its points outside: it serves both branches, so the derivation records no premise on the base it inverted
    (derive._both_branches), and the checks read the reflected points."""
    tr = _param_law([(Fr(1), Fr(0), ("T", 1, None, [(("q", 4), Fr(1))]))], Fr(2))
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["outside"] == 0 and law["checks"]["inverse (other branch)"][0] > 0
    ctx = R.Context(tr)
    ctx.sol[4] = X.number(4) * X.power(X.sqrt(X.Q(0)) + X.sqrt(X.Q(3)), 2) * X.power(X.Q(1), -2)
    ctx.e = ctx.sol[4]
    law = R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["inverse (other branch): own residual"][1] == law["points"]
    monkeypatch.setattr(R, "_own_residual", lambda *a, **kw: (R.mpmath.mpf(0), R.mpmath.mpf(1)))
    law = R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    assert law["verdict"] == "undecided" and law["fails"] == 0
    assert law["undecided"] == {"integrated value: branch point": law["points"]}


def test_a_coefficient_no_value_of_which_reaches_the_point_is_counted_apart(monkeypatch):
    """dy/dt = q4 / (y - q5) from q0(0) = q3, solved for q4: (y - q5)^2 = (q3 - q5)^2 + 2 q4 t, so the formula is real
    at every point, also where y - q5 and q3 - q5 differ in sign. No value of q4 puts such a point on the solution
    through the start, which cannot pass y = q5 (the rate is infinite there): those points are counted apart (no
    coefficient value), not failed, and the law passes; a formula solved from another start fails. Without the
    existence test those points fail. The derivation took (y - q5) / (q3 - q5) > 0 where it inverted the square, so
    with its premises those points are outside them; the checks after the first read them without that premise."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": ("T", 1, None, [(("q", 5), Fr(1))]), "param": ("q", 4),
         "terms": [(Fr(-1), Fr(0), ("T", 1, None, [(("q", 4), Fr(1))]))], "regime": "real", "tanh": False,
         "y0": ("q", 3), "t0": None}
    tr = ("R1", ("q", 4), "parameter", d)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["outside"] > 0 and R.NO_COEFFICIENT not in law["past"]
    _without_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["past"].get(R.NO_COEFFICIENT, 0) > 0
    assert law["checks"]["integrated value"][0] > 0
    other = R.check(tr, rng=np.random.default_rng(1), ctx=_from_another_start(tr))["laws"][0]
    assert other["verdict"] == "fail" and other["checks"]["integrated value"][1] > 0
    monkeypatch.setattr(R, "_coefficient1", lambda *a, **kw: True)
    assert R.check(tr, rng=np.random.default_rng(1))["verdict"] == "fail"


def test_an_order1_coefficient_off_only_by_its_float_literal_is_judged_by_its_backward_error():
    """dy/dt = 1.1 q4 / q2 + q2 / q5 from q0(0) = q3, solved for q4 = ((y - q3) / t - q2 / q5) q2 / 1.1, with 1 / 1.1
    folded to the float 0.9090909090909091. At q2 = 5e22, q5 = 1.7e-5 the rate cancels 3e27 to -6e5, so the float's
    rounding (1e-17) is 3e10 in the rate, and the solution through the start with the formula's q4 misses the point by
    everything, under every move of the literals too. The formula's q4 is within 1e-17 of the q4 that reaches the
    point: by that backward error the check holds, as the inverse check does; a q4 off by 1e-9 still fails."""
    d = {"y": ("q", 0), "t": ("q", 1), "p": Fr(1), "r": None, "param": ("q", 4), "regime": "real", "tanh": False,
         "terms": [(Fr(0), Fr(0), ("T", 1, ("c", "fit", 1.1), [(("q", 4), Fr(1)), (("q", 2), Fr(-1))])),
                   (Fr(0), Fr(0), ("T", 1, None, [(("q", 2), Fr(1)), (("q", 5), Fr(-1))]))],
         "y0": ("q", 3), "t0": None}
    ctx = R.Context(("R1", ("q", 4), "parameter", d))
    leaves = {0: Fr(160000, 9), 1: Fr(16, 15), 2: Fr(5135948793441370) * 10 ** 7, 3: Fr(701780), 5: Fr(4, 230000)}
    res = R._settle(lambda: R._point(ctx, leaves, only={4})[4])
    assert any(c[0] == R.VALUE and not R._ok(c) for c in res)
    out = R._coefficient(ctx, 4, leaves, res)
    assert all(R._ok(c) for c in out) and any(c[0] == R.VALUE for c in out)
    sol = ctx.sol[4]
    ctx.sol[4] = type(sol)(("*", (("n", 1 + 1e-9), sol.n))) if hasattr(sol, "_replace") else sol
    if ctx.sol[4] is sol:
        from types import SimpleNamespace
        ctx.sol[4] = SimpleNamespace(n=("*", (("n", Fr(10 ** 9 + 1, 10 ** 9)), sol.n)))
    res = R._settle(lambda: R._point(ctx, leaves, only={4})[4])
    assert not all(R._ok(c) for c in R._coefficient(ctx, 4, leaves, res))


@pytest.mark.parametrize("case", ["sign lost", "unreachable"])
def test_an_order2_coefficient_is_failed_only_where_some_value_reaches_the_point(monkeypatch, case):
    """y'' = -q2 (y - q5) from y(0) = q5 + q3, y'(0) = 0, solved for q2 in the oscillating case: u = y - q5 is
    q3 cos(sqrt(q2) t), so u / q3 lies in [-1, 1] for every value of q2 > 0. The formula (pi - acos(u / q3))^2 / t^2
    (a sign lost in the inversion) follows the force law but puts the point on -u: another value reaches it (a scan
    of q2 finds one), so the law fails. The formula acosh(u / q3)^2 / t^2 is real only where u / q3 >= 1, which no
    value reaches but at its edge: no value is found, so its value check is not decided there (never a pass; the
    force law fails it on its own)."""
    o = _oscillator([("T", -1, None, [(("q", 2), Fr(1))])], r=("T", 1, None, [(("q", 5), Fr(1))]))
    tr = ("R2", ("q", 2), "parameter", {**o[3], "param": ("q", 2)})
    assert R.check(tr, rng=np.random.default_rng(2))["verdict"] == "pass"
    v = (X.Q(0) - X.Q(5)) / X.Q(3)
    if case == "sign lost":
        f = X.power(X.F("acos", X.number(-1)) - X.F("acos", v), 2) * X.power(X.Q(1), -2)
    else:
        f = X.power(X.F("acosh", v), 2) * X.power(X.Q(1), -2)
    ctx = _replaced(tr, 2, lambda _: f)
    law = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    if case == "sign lost":
        assert law["verdict"] == "fail" and law["checks"]["force law"][1] == 0
        assert law["checks"]["integrated value"][1] > 0
        monkeypatch.setattr(R, "_coefficient2", lambda *a, **kw: None)
        assert R.check(tr, rng=np.random.default_rng(2), ctx=_replaced(tr, 2, lambda _: f))["verdict"] == "undecided"
    else:
        assert law["checks"].get("integrated value", [0, 0])[1] == 0
        assert law["undecided"].get("integrated value: coefficient not decided", 0) > 0


def _cancelling_reflection():
    """(dy/dt)^2 = c q20 + q25^2 from q23(0) = q26 with c = 24.186498701867333, solved for q20: the formula holds q20
    to the rounding of the float 1/c (0.041345380839385173), and at this point (on the reflected solution) the
    right-hand side cancels from 1.4e12 to 64, so the reflected solution meets the point only within its float floor."""
    d = {"y": ("q", 23), "t": ("q", 24), "p": Fr(2), "r": None, "param": ("q", 20), "regime": "complex", "tanh": True,
         "terms": [(Fr(0), Fr(0), ("T", 1, ("c", "fit", 24.186498701867333), [(("q", 20), Fr(1))])),
                   (Fr(0), Fr(0), ("T", 1, None, [(("q", 25), Fr(2))]))], "y0": ("q", 26), "t0": None}
    tr = ("R1", ("q", 20), "parameter", d)
    leaves = {23: Fr(17, 320000), 24: Fr(13, 15000), 25: Fr("-1189236.014229331698558495268465902862870504"),
              26: Fr(7, 1000)}
    return tr, R.Context(tr), leaves


def test_a_reflected_point_holds_within_its_own_float_floor(monkeypatch):
    """The point is on the reflected solution, where the derivation's base (q23 - q26) / q24 is negative; the formula
    serves both branches, so no premise puts it outside (derive._both_branches): it is checked, and holds within its
    own float floor."""
    tr, ctx, leaves = _cancelling_reflection()
    assert not ctx.premises
    assert "0.041345380839385173" in str(ctx.sol[20])
    res = R._settle(lambda: R._point(ctx, leaves, only={20})[20])
    assert all(R._ok(c) for c in res)
    refl = next(c for c in res if c[0] == "inverse (other branch)")
    assert not R._holds(refl[1], refl[2]) and refl[3] > 0
    monkeypatch.setattr(R, "_reflection_floor", lambda *a, **kw: (0, 0))
    res = R._settle(lambda: R._point(ctx, leaves, only={20})[20])
    assert not all(R._ok(c) for c in res)


@pytest.mark.parametrize("q2,t,extinct", [(10 ** 9, 10 ** 9, True), ("1e5400", 1, True), (1, 5, True),
                                          (1, Fr(1, 1000), False)])
def test_extinction_is_found_however_close_to_the_start(q2, t, extinct):
    """dy/dt = -q2 sqrt(y) from y0 = 1 reaches zero at t = 2 / q2: at 10^-18 of the interval [0, t] for q2 = t = 10^9,
    at 2 10^-5400 of [0, 1] for q2 = 10^5400 (a fixed depth of 10^-35 misses it, and so does a golden-section search
    from the even points), inside the interval for q2 = 1, t = 5; past t = 1/1000 for q2 = 1, where a miss is not
    extinction."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    with mpmath.workdps(R.DPS):
        env = {0: R.mp(0), 1: R.mp(t), 2: mpmath.mpf(q2), 3: R.mp(1)}
        assert R._extinct(D.ex(tr), tr[3], env, R.mp(0), R.mp(0)) == extinct


def test_a_rate_that_does_not_vanish_at_the_reference_passes_through_it():
    """dy/dt = -q2 from q0(0) = q3: y = q3 - q2 t crosses 0 and follows the law on the other side. A formula that
    reflects it there, |q3 - q2 q1|, misses past the crossing, and that is a fail, not extinction: the rate does not
    vanish at the reference state (a = 0), so no solution stops there."""
    tr = _rate1([(Fr(0), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    assert R.check(tr, rng=np.random.default_rng(1))["verdict"] == "pass"
    ctx = R.Context(tr)
    ctx.sol[0] = X.F("abs", ctx.sol[0])
    ctx.e = ctx.sol[0]
    law = R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail" and law["extinct"] == 0 and law["checks"]["rate law"][1] > 0


@pytest.mark.parametrize("a,p,reaches", [(0, 1, False), (Fr(1, 2), 1, True), (1, 1, False), (Fr(3, 2), 1, False),
                                         (1, 2, True), (Fr(-1, 2), -1, True), (Fr(1, 2), -1, False)])
def test_extinction_needs_a_rate_that_vanishes_at_the_reference_and_reaches_it(a, p, reaches):
    """(dy/dt)^p = -(y - r)^a: the rate (y - r)^(a/p) vanishes at r where a/p > 0, and reaches it in finite time where
    a/p < 1 (the integral of dy / (y - r)^(a/p) is finite there)."""
    d = {"p": Fr(p), "terms": [(Fr(a), Fr(0), ("T", -1, None, []))]}
    assert R._reaches(d) == reaches


@pytest.mark.parametrize("t", ["1e60", "1e100", "1e300", "1e-300", "1e-4413"])
def test_a_rate_is_differentiated_with_a_step_scaled_to_the_time(t):
    """dy/dt = q2 sqrt(y) from y0 = q3 grows as (sqrt(q3) + q2 t / 2)^2 for every t > 0. At t above about 2^(prec + 30)
    (10^49 at 40 digits) a fixed finite-difference step rounds away (t + h = t) and the derivative comes out 0; at a
    tiny t a step relative to t is too small for the solution, which varies on a scale near 1 there, and the
    difference cancels to 0. The step 2^-(prec + 10) max(|t|, 1) holds the law at both ends."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))])
    ctx = R.Context(tr)
    with mpmath.workdps(R.DPS):
        env = ctx.values({1: mpmath.mpf(t), 2: R.mp(Fr(1, 3)), 3: R.mp(2)})
        assert all(R._ok(c) for c in R.rule_rate1(ctx, 0, tr, env))


def test_the_extinction_scan_does_not_grow_with_the_digits(monkeypatch):
    """The scan evaluates the solution about as often at 2,000 digits as at 40 (its depth stops at 10^-(DPS - 2) of
    the end value whatever the digits; a decade more where the value at 40 digits rounds across that line; a stop at
    the rung's own precision would scan about 50 times as deep), and its values (here near 10^6) leave the magnitude
    that sizes the precision rung untouched."""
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
    assert 0 < seen[0] <= seen[1] <= 1.1 * seen[0]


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
    monkeypatch.setattr(R, "FLOAT_PATTERNS", 1)                # one pattern: the miss is measured literal by literal
    assert R._ok(R._settle(compute)[0]) == holds
    monkeypatch.setattr(R, "_strict_floor", lambda *a: mpmath.mpf(0))
    assert not R._ok(R._settle(compute)[0])


@pytest.fixture
def no_float_cap(monkeypatch):
    monkeypatch.setitem(R.FLOAT_EVALS, "n", 0)
    monkeypatch.setitem(R.FLOAT_EVALS, "cap", None)


@pytest.mark.parametrize("offset,holds", [(0, True), (1e-6, False)])
def test_a_miss_is_measured_literal_by_literal_before_it_fails(monkeypatch, no_float_cap, offset, holds):
    """K (1 + a b) with a = 1.8122826349084997 and b = -0.5517903116974295, its folded inverse: a b is -1 to a float's
    rounding (1 + a b = 4.3e-17), so K = 10^6 leaves a residual of 4.3e-11. Every pattern of directions moves a and b
    in opposite directions, which leaves their product, and the floor near 1e-24; moved one at a time each moves the
    residual by 1e-9. The rounding holds within that floor; a residual of 1e-6 fails."""
    a, b = 1.8122826349084997, -0.5517903116974295
    for pattern in range(R.FLOAT_PATTERNS):                    # the case: every pattern moves them apart
        monkeypatch.setitem(R.JITTER, "pattern", pattern)
        assert R._jitter_sign(a) == -R._jitter_sign(b)
    monkeypatch.setitem(R.JITTER, "pattern", 0)

    def compute():
        return [("cancel", R.mp(10 ** 6) * (1 + R.value(("n", a), {}) * R.value(("n", b), {})) + R.mp(offset), R.mp(1))]
    res = R._settle(compute)[0]
    assert R._ok(res) == holds and 1e-10 < res[3] < 1e-8
    monkeypatch.setattr(R, "_strict_floor", lambda *a: mpmath.mpf(0))
    assert not R._ok(R._settle(compute)[0])


@pytest.mark.parametrize("offset,holds", [(0, True), (0.5, False)])
def test_a_steep_term_too_small_to_saturate_the_check_is_floored_by_its_measured_moves(
        monkeypatch, no_float_cap, offset, holds):
    """10^-6 (sin(A c) - sin(A / 10)) with c the float 0.1 and A = 7.002 10^20: the float's rounding (5.6e-18) turns the
    sine's argument by thousands of radians, so the residual is anything up to 2 10^-6, and a move of FLOAT_EPS turns
    it by about 7 10^4 radians more: the moves of the patterns are not linear but stay near 10^-6, below SATURATED of
    the scale, which would measure them deeper. The literal's floor is its slope scaled back to FLOAT_EPS (near 0.04)
    capped by the largest move measured for it, which stays within the term's range 2 10^-6: the residual of the
    rounding (about 10^-6) holds within it, and a residual of 0.5 fails."""
    A = R.mp(7002 * 10 ** 17)

    def compute():
        return [("steep", R.mp(1e-6) * (mpmath.sin(A * R.value(("n", 0.1), {})) - mpmath.sin(A / 10)) + R.mp(offset),
                 R.mp(1))]
    res = R._settle(compute)[0]
    assert R._ok(res) == holds and 0 < res[3] <= 2e-6
    monkeypatch.setattr(R, "_strict_floor", lambda *a: mpmath.mpf(0))
    assert not R._ok(R._settle(compute)[0])


def _steep_noop_balance(K, delta):
    """A balance -q0 + q1 + q2 = 0 whose formula is off by delta (q1 + q2), plus K (q1 + q2) (sin(L) - sin(Fr(L))): a
    term that is exactly 0 at the unrounded literal L = 7.000000000000007e19 (cos L near 1), which no rounding of L
    moves by more than 2 K (q1 + q2), while its slope is K (q1 + q2) L."""
    bal = ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))]),
                                        ("T", 1, None, [(("q", 2), Fr(1))])])
    L = 7.000000000000007e19
    s12 = ("+", (("s", 1), ("s", 2)))
    noop = ("+", (("f", "sin", ("n", L)), ("*", (("n", Fr(-1)), ("f", "sin", ("n", Fr(L)))))))
    ctx = R.Context(bal)
    f = ctx.sol[0].n
    ctx.sol[0] = X.E(("+", (f, ("*", (("n", Fr(delta)), s12)), ("*", (("n", Fr(K)), s12, noop)))))
    ctx.e = ctx.sol[0]
    return bal, ctx


@pytest.mark.parametrize("K,delta,verdict", [(Fr(1, 10 ** 6), 0, "pass"), (Fr(1, 10 ** 6), Fr(1, 100), "fail"),
                                             (Fr(1, 10 ** 5), Fr(1, 10), "fail"), (Fr(1, 10 ** 5), Fr(1, 2), "fail")])
def test_a_steep_term_does_not_floor_a_wrong_formula_above_its_range(no_float_cap, K, delta, verdict):
    """A wrong balance formula (off by 0.5 % to 20 %) beside a no-op steep term of weight 10^-6 or 10^-5 fails: the
    term's literal moves the residual by at most 2 K (q1 + q2), far below the miss, though its slope scaled back to
    FLOAT_EPS (0.2 to 3.6 of the scale) would floor the miss away. Without the miss it passes."""
    bal, ctx = _steep_noop_balance(K, delta)
    assert R.check(bal, rng=np.random.default_rng(2), ctx=ctx)["verdict"] == verdict


def _steep_noop_balance_at(L, K, delta):
    """_steep_noop_balance with the steep term's literal L."""
    bal = ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))]),
                                        ("T", 1, None, [(("q", 2), Fr(1))])])
    s12 = ("+", (("s", 1), ("s", 2)))
    noop = ("+", (("f", "sin", ("n", L)), ("*", (("n", Fr(-1)), ("f", "sin", ("n", Fr(L)))))))
    ctx = R.Context(bal)
    f = ctx.sol[0].n
    ctx.sol[0] = X.E(("+", (f, ("*", (("n", Fr(delta)), s12)), ("*", (("n", Fr(K)), s12, noop)))))
    ctx.e = ctx.sol[0]
    return bal, ctx


@pytest.mark.parametrize("delta,verdict", [(0, "pass"), (Fr(1, 10), "fail"), (Fr(1, 2), "fail")])
def test_a_steep_term_heavy_enough_to_saturate_does_not_floor_a_wrong_formula(no_float_cap, delta, verdict):
    """The steep no-op term of the test above at L = 1e18 and weight 6e-3: its moves at FLOAT_EPS reach a thousandth
    of the check's scale, so the floor is measured deeper, at FLOAT_EPS / 2^16, where the slope scaled back by 2^16
    gave a floor of 2.5 to 4.6 times the scale and a wrong formula (a residual of 5 % or 20 %) passed. The term moves
    by at most 2 K (q1 + q2) under any rounding (0.6 % of the scale), and the floor is capped by the moves measured:
    the wrong formula fails, the right one passes."""
    bal, ctx = _steep_noop_balance_at(1e18, Fr(6, 1000), delta)
    assert R.check(bal, rng=np.random.default_rng(2), ctx=ctx)["verdict"] == verdict


def test_a_floor_no_move_measured_names_why(monkeypatch, no_float_cap):
    """A miss whose every move leaves the check undecided for a reason other than the step budget (the path does not
    decide it under the moved literals: a branch point) has no measured floor: it is undecided, under that reason,
    and still read as a miss its floor leaves open (_coefficient)."""
    def compute():
        if R.JITTER["eps"]:
            return [(R.VALUE, "branch point")]
        return [(R.VALUE, R.mp(1e-3), R.mp(1))]
    res = R._settle(compute)
    assert res == [(R.VALUE, R.UNMEASURED + "branch point")] and R._float_open(res[0])
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, res)
    assert rec["undecided"] == {f"{R.VALUE}: {R.UNMEASURED}branch point": 1} and R._verdict(rec) == "undecided"


def test_a_miss_counted_apart_is_not_measured_literal_by_literal(monkeypatch, no_float_cap):
    """A miss past the blow-up or past extinction is counted apart, not failed; its floor is not re-measured."""
    calls = []
    monkeypatch.setattr(R, "_strict_floor", lambda *a: calls.append(a) or mpmath.mpf(0))
    for name in (R.VALUE + " past blow-up", "rate law past extinction"):
        R._settle(_fixed_residual_named(name, 1e-3, 1e-15))
    assert not calls
    R._settle(_fixed_residual_named("rate law", 1e-3, 1e-15))
    assert len(calls) == 1


@pytest.mark.parametrize("cap", [0, None])
def test_a_miss_counted_apart_stays_apart_when_its_floor_is_not_measured_or_spans_the_scale(monkeypatch, cap):
    """A miss past a blow-up is not a check of the law: past the draw's float cap (cap 0), or with a floor that spans the
    check's scale (a move of 10 on a scale of 1), it is still counted apart (past), not undecided; a check of the law
    is undecided (float) in both cases."""
    monkeypatch.setitem(R.FLOAT_EVALS, "n", 0)
    monkeypatch.setitem(R.FLOAT_EVALS, "cap", cap)
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, R._settle(_fixed_residual_named(R.VALUE + " past blow-up", 1e-3, 10)))
    assert rec["past"] == {"blow-up": 1} and not rec["undecided"]
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, R._settle(_fixed_residual_named(R.VALUE, 1e-3, 10)))
    assert rec["undecided"] == {R.VALUE + ": float": 1}


def _fixed_residual_named(name, rel, moved):
    def compute():
        return [(name, R.mp(rel) + (moved if R.JITTER["eps"] else 0), R.mp(1))]
    return compute


def test_a_law_s_misses_after_its_first_fail_are_not_measured_again(monkeypatch):
    """Once a law has failed (a miss beyond its literal-by-literal floor), its verdict is decided: its later misses
    count against the floor of the patterns, without measuring it literal by literal again."""
    tr = _rate1([(Fr(1), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    ctx = R.Context(tr)
    n = ctx.rel[0]
    ctx.rel[0] = (n[0], n[1], n[2], {**n[3], "y0": ("q", 2)})     # the start replaced: the initial value misses
    calls = []
    strict = R._strict_floor
    monkeypatch.setattr(R, "_strict_floor", lambda *a: calls.append(a) or strict(*a))
    law = R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail" and law["fails"] > 3 and 0 < len(calls) < law["fails"]


def test_float_floors_past_the_draw_s_cap_leave_the_miss_undecided(monkeypatch):
    """Every evaluation under moved literals counts against the draw's cap: past it a miss is not decided at its
    point (float), not held, and not failed; within it the same residual holds within its floor. The cap holds only
    within check()."""
    monkeypatch.setitem(R.FLOAT_EVALS, "n", 0)
    monkeypatch.setitem(R.FLOAT_EVALS, "cap", 0)
    assert R._settle(_fixed_residual(1e-10, 2e-9)) == [("float", "float")]
    monkeypatch.setitem(R.FLOAT_EVALS, "cap", None)
    assert R._ok(R._settle(_fixed_residual(1e-10, 2e-9))[0])
    R.check(_rate1([(Fr(1), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))]), rng=np.random.default_rng(1), float_cap=5)
    assert R.FLOAT_EVALS["cap"] is None


def _within_float_floor_balance():
    """The balance -q0 + q1 + q2 = 0 with the formula (q1 + q2) (1 + 10^8 (0.1 - 1/10)): the float 0.1 is 5.6e-18 above
    1/10, a relative residual of 5.6e-10 (above TOL), which a move of the literal by FLOAT_EPS moves by 10^-8: the
    formula holds only within its float floor."""
    bal = _law([("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))]),
                ("T", 1, None, [(("q", 2), Fr(1))])])
    s12 = ("+", (("s", 1), ("s", 2)))
    off = ("+", (("n", 0.1), ("n", Fr(-1, 10))))
    ctx = R.Context(bal)
    ctx.sol[0] = X.E(("*", (s12, ("+", (("n", Fr(1)), ("*", (("n", Fr(10 ** 8)), off)))))))
    ctx.e = ctx.sol[0]
    return bal, ctx


def test_check_caps_the_float_floors_of_its_draw():
    """check() sets the draw's float cap: with float_cap 0, a formula that holds only within its float floor is not
    decided at its points (float); with the default cap it passes, within its floor."""
    bal, ctx = _within_float_floor_balance()
    law = R.check(bal, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    assert law["verdict"] == "pass" and law["float"] > 0
    bal, ctx = _within_float_floor_balance()
    law = R.check(bal, rng=np.random.default_rng(2), ctx=ctx, float_cap=0)["laws"][0]
    assert law["verdict"] == "undecided" and law["undecided"].get("balance: float", 0) > 0 and not law["holds"]


def test_a_float_floor_comes_only_from_moves_of_the_same_checks():
    """When moving the literals changes which checks a point produces (a branch taken on the other side of a float),
    the moved residuals belong to other checks and give the floor nothing: the miss stays a miss."""
    def compute():
        if JITTER_ON():
            return [("other branch", R.mp(1e-3), R.mp(1))]
        return [("branch", R.mp(1e-9), R.mp(1))]
    JITTER_ON = lambda: R.JITTER["eps"] != 0  # noqa: E731
    assert not R._ok(R._settle(compute)[0])


def _steep(A):
    """A check sqrt(sin(A c)) - sqrt(sin(A c (1 + 10^-24))) with c the float literal 0.1, where A c is near 3.1e15 and
    sin(A c) near sin(pi/4): a relative miss near 1e-9, which no number of digits removes; moving c by FLOAT_EPS turns
    the sine by about pi (to its negative: the square root is then not real, UPSTREAM)."""
    def compute():
        c = R.value(("n", 0.1), {})
        s = mpmath.sin(A * c)
        if s <= 0:
            return R.UPSTREAM
        e = mpmath.sqrt(mpmath.sin(A * mpmath.mpf(0.1) * (1 + mpmath.mpf(10) ** -24)))
        return [("steep", mpmath.sqrt(s) - e, mpmath.sqrt(s) + e)]
    return compute


def _steep_A():
    """The A of _steep: an integer near pi 10^16 with A * 0.1 at pi/4 + 2 pi k (to 0.06)."""
    with mpmath.workdps(60):
        A = int(mpmath.pi * 10 ** 16)
        while abs(mpmath.fmod(A * mpmath.mpf(0.1), 2 * mpmath.pi) - mpmath.pi / 4) > 0.06:
            A += 1
    return mpmath.mpf(A)


def test_a_float_floor_is_measured_at_a_smaller_move_where_every_pattern_leaves_the_domain():
    """sin of an argument near 3e15 that carries a float literal: moving the literal by FLOAT_EPS turns the sine by
    about pi and takes the point out of its domain under every pattern. The floor is sought at smaller moves:
    FLOAT_EPS / 16 (a turn of about pi / 16, near the half ulp the literal's rounding has) evaluates and moves the
    residual by 0.137, 0.096 of the check's scale (1.43); scaled back to the literal's own rounding (16 / 9 of it),
    0.171 of the scale, that reaches SATURATED of the scale: no floor is measured, and the miss of 2e-9, far within
    the check's float error, is not decided ("floor unmeasured: scaled move saturates"), neither a fail nor held
    within an extrapolated floor."""
    compute = _steep(_steep_A())
    with mpmath.workdps(R.DPS):
        assert not R._ok(compute()[0])
        for pattern in range(R.FLOAT_PATTERNS):
            R.JITTER["eps"], R.JITTER["pattern"] = R.FLOAT_EPS, pattern
            try:
                assert compute() == R.UPSTREAM
            finally:
                R.JITTER["eps"], R.JITTER["pattern"] = 0, 0
    res = R._settle(compute)[0]
    assert res[1:] == (R.UNMEASURED + R.SCALED_SATURATES,) and R._float_open(res)


def _edge(ratio):
    """A check K (c - c0) + m with c the float literal 0.1 and c0 its value, real only within 3e-16 (relative) of c0:
    a move of FLOAT_EPS leaves the domain whichever way the literal moves, FLOAT_EPS / 16 does not. Linear in c; its
    move at FLOAT_EPS / 16 is 1/16, 3e-5 of the scale (2000), and stays below SATURATED of the scale (2) scaled back to
    the literal's rounding (16 / 9 times), and also scaled by 16 (1); the miss m is ratio times that move."""
    K, c0 = mpmath.mpf(10) ** 16, mpmath.mpf(0.1)
    move = K * c0 * R.FLOAT_EPS / 16

    def compute():
        c = R.value(("n", 0.1), {})
        if abs(c / c0 - 1) > 3e-16:
            return R.UPSTREAM
        return [("edge", K * (c - c0) + ratio * move, mpmath.mpf(2000))]
    return compute, move


@pytest.mark.parametrize("ratio,expect", [(0.7, "holds"), (1.4, "undecided"), (1.9, "fails")])
def test_a_floor_measured_at_a_smaller_move_is_read_against_the_literals_rounding(ratio, expect):
    """Where every pattern at FLOAT_EPS leaves the domain and FLOAT_EPS / 16 evaluates, its move (a sixteenth of
    FLOAT_EPS, about half the literal's own rounding; linear, far below SATURATED of the scale) is read against the
    rounding, about FLOAT_EPS / 9: a miss within the move as measured (0.7 moves) holds with that move as its floor; a
    miss beyond the move scaled back to the rounding (16 / 9 moves, not 16 as for FLOAT_EPS), 1.9 moves, more than the
    literal's rounding explains, fails; a miss between the two (1.4 moves) is not decided ("floor unmeasured: below
    the literal's rounding"): a correct formula whose literal is rounded by more than the move is not failed, and a
    scaled move, which a bounded steep term does not follow, passes no wrong one."""
    compute, move = _edge(ratio)
    with mpmath.workdps(R.DPS):
        assert not R._ok(compute()[0])
        for pattern in range(R.FLOAT_PATTERNS):
            R.JITTER["eps"], R.JITTER["pattern"] = R.FLOAT_EPS, pattern
            try:
                assert compute() == R.UPSTREAM
            finally:
                R.JITTER["eps"], R.JITTER["pattern"] = 0, 0
    res = R._settle(compute)[0]
    if expect == "undecided":
        assert res[1:] == (R.UNMEASURED + R.BELOW_ROUNDING,) and R._float_open(res)
        return
    assert len(res) > 2 and R._ok(res) == (expect == "holds")
    assert abs(res[3] - (move if expect == "holds" else move * 16 / R.ROUNDING)) < move / 100


@pytest.mark.parametrize("scale,ratio,expect", [(2000, 0, "move"), (2000, 0.7, "move"), (2000, 1.4, R.BELOW_ROUNDING),
                                                (2000, 1.9, "scaled"), (100, 0, "move"), (100, 5 * 16, R.SCALED_SATURATES)])
def test_a_reflected_branch_floor_measured_at_a_smaller_move_is_read_against_the_literals_rounding(scale, ratio, expect):
    """The reflected-branch checks of an even rate's inverse take their floors from the same moves, read as in _settle
    (_reflection_floor): where every pattern at FLOAT_EPS leaves the domain and FLOAT_EPS / 16 evaluates, a check that
    misses by ratio times its move holds within the move as measured, fails beyond the move scaled back to the
    literal's own rounding (16 / 9 of it; the floor returned), and is not decided between the two; where the scaled
    move reaches SATURATED of the check's scale (0.11 against 0.1 at scale 100), the floor of a check that misses is
    not measured. A check that holds without a floor (the other one here, residual 0) keeps its move as measured."""
    K, c0 = mpmath.mpf(10) ** 16, mpmath.mpf(0.1)
    move = K * c0 * R.FLOAT_EPS / 16
    ctx = types.SimpleNamespace(sol={4: types.SimpleNamespace(n=("n", 0.1))})
    sc = mpmath.mpf(scale)

    def checks(env):
        c = env[4]
        if abs(c / c0 - 1) > 3e-16:
            raise R.Skip
        return (K * (c - c0) + ratio * move, sc), (2 * K * (c - c0), sc)
    with mpmath.workdps(R.DPS):
        fm, fo = R._reflection_floor(ctx, 4, {}, checks, ratio * move, mpmath.mpf(0), sc, sc)
    assert abs(fo - 2 * move) < move / 100
    if isinstance(expect, str) and expect not in ("move", "scaled"):
        assert fm == expect
    else:
        assert abs(fm - (move if expect == "move" else move * 16 / R.ROUNDING)) < move / 100


_SUM12 = ("+", (("s", 1), ("s", 2)))
_BAL012 = ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(1))]),
                                        ("T", 1, None, [(("q", 1), Fr(1))]),
                                        ("T", 1, None, [(("q", 2), Fr(1))])])


def _balance_with(delta, K, steep, *extra):
    """q0 = q1 + q2 checked against (q1 + q2)(1 + delta) + K (q1 + q2) steep (+ extra terms), rng 2."""
    n = lambda v: ("n", v)                                     # noqa: E731
    ctx = R.Context(_BAL012)
    f = ctx.sol[0].n
    ctx.sol[0] = X.E(("+", (f, ("*", (n(delta), _SUM12)), ("*", (n(K), _SUM12, steep))) + extra))
    ctx.e = ctx.sol[0]
    return R.check(_BAL012, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]


@pytest.mark.parametrize("delta", [Fr(1, 10), Fr(1, 2)])
@pytest.mark.parametrize("case", ["gated sine", "root of a sine at its edge"])
def test_a_smaller_move_whose_scaled_floor_saturates_leaves_the_miss_undecided(case, delta):
    """A bounded steep term K (q1 + q2)(g(L) - g(fl(L))), L near 1e18, moves the check by at most 2K of its scale under
    any rounding of L, but where every pattern at FLOAT_EPS, / 16 and / 256 leaves the domain, its move at
    FLOAT_EPS / 4096 scaled back to the literal's rounding (4096 / 9 times) spans far more. Where that scaled move
    reaches SATURATED of the scale it is no floor: the miss of a wrong formula (delta) is undecided ("floor unmeasured:
    scaled move saturates"), never a pass. Gated sine: g = sin, and a zero-weight term 0 asin(10^19 (0.1 - c)), c the
    float 0.1's exact value, is real only for moves of the literal below about 1e-19; root of a sine: g = sqrt(sin), with sin L < 0 after a move of L by
    FLOAT_EPS / s for s < 4096 in both directions."""
    n = lambda v: ("n", v)                                     # noqa: E731
    if case == "gated sine":
        L, K = 1.0000000000000003e18, Fr(6, 1000)
        steep = ("+", (("f", "sin", n(L)), ("*", (n(Fr(-1)), ("f", "sin", n(Fr(L)))))))
        exact = ("*", (n(Fr(-1)), n(Fr(0.1))))                # the float 0.1's exact value, negated
        extra = (("*", (n(Fr(0)), ("f", "asin", ("*", (n(Fr(10 ** 19)), ("+", (n(0.1), exact))))))),)
    else:
        L, K = 8.57860629893636e17, Fr(1, 100)
        root = lambda a: ("^", ("f", "sin", n(a)), n(Fr(1, 2)))   # noqa: E731
        steep, extra = ("+", (root(L), ("*", (n(Fr(-1)), root(Fr(L)))))), ()
    law = _balance_with(delta, K, steep, *extra)
    assert law["verdict"] == "undecided" and law["holds"] == 0
    assert any(R.SCALED_SATURATES in str(k) for k in law["undecided"])


@pytest.mark.parametrize("M,L,K,delta", [
    (5 * 10 ** 16, 5.026548245743673e16, Fr(104259596612, 205618784005329), Fr(136030868, 94397865149)),
    (10 ** 18, 8.04247719318988e17, Fr(26069567747, 822662326070065), Fr(1154199777, 800950512049)),
    (10 ** 19, 1.2867963509103804e19, Fr(1308721695, 661051682100379), Fr(714665968, 495938407449))])
def test_a_miss_between_the_smaller_move_and_its_scaled_floor_is_undecided(M, L, K, delta):
    """A bounded steep term K (q1 + q2)(sin(L) - sin(fl(L))), which no rounding of L moves by more than 2K of the
    check's scale, with a zero-weight gate 0 asin(M (0.1 - c)) (c the float 0.1's exact value) that makes FLOAT_EPS / s
    the first size to evaluate (s = 16, 256, 4096): a wrong formula (delta) misses by 7.2e-4 of the scale, 1.4 to 364
    times what the term can move, above its smaller move as measured and below that move scaled back to the literal's
    rounding (9.0e-4, below SATURATED). It is neither held within the scaled move (a pass) nor failed: undecided
    ("floor unmeasured: below the literal's rounding"). The correct formula (delta = 0) passes."""
    n = lambda v: ("n", v)                                     # noqa: E731
    steep = ("+", (("f", "sin", n(L)), ("*", (n(Fr(-1)), ("f", "sin", n(Fr(L)))))))
    gate = ("*", (n(Fr(0)), ("f", "asin", ("*", (n(Fr(M)), ("+", (n(0.1), ("*", (n(Fr(-1)), n(Fr(0.1)))))))))))
    law = _balance_with(delta, K, steep, gate)
    assert law["verdict"] == "undecided" and law["holds"] == 0
    assert any(R.BELOW_ROUNDING in str(k) for k in law["undecided"])
    assert _balance_with(Fr(0), K, steep, gate)["verdict"] == "pass"


@pytest.mark.parametrize("k", [2, 4])
def test_a_miss_past_the_linear_regime_of_its_literals_is_not_decided(k):
    """cos(A c) - cos(A / 10) with c the float literal 0.1 and A = k 10^28 (a phase near 10^27, as a time formula with
    a phase from an exp has): the literal's rounding turns the phase by about 5 10^10 radians, a move of FLOAT_EPS by
    10^12, so the residual and its moves are anything up to 2. The largest move over the patterns fell short of the
    residual (k = 2: a fail) or exceeded it by chance (k = 4: a pass). Measured where the moves are linear (and with
    literals moved in mpmath: in floats a move below 1e-16 is lost), the floor is about 10^12, beyond the check's
    scale: the check decides nothing at the point, and the law is undecided."""
    A = mpmath.mpf(10) ** 28 * k

    def compute():
        c = R.value(("n", 0.1), {})
        y, y0 = mpmath.cos(A * c), mpmath.cos(A * R.mp(Fr(1, 10)))
        return [("phase", y - y0, abs(y) + abs(y0))]
    with mpmath.workdps(R.DPS):
        r = compute()[0]
        moves, s = R._float_moves(compute)
    shallow = s * max(abs(m[0][1] - r[1]) for m in moves)
    assert R._holds(r[1], r[2], shallow) == (k == 4)
    res = R._settle(compute)
    assert res == [("phase", "float")]
    rec = R._rec(0, "R2", "independent")
    R._record(rec, res)
    assert R._verdict(rec) == "undecided" and rec["undecided"] == {"phase: float": 1}


def test_a_check_whose_every_move_leaves_the_domain_keeps_its_miss():
    """Where the moved literals leave the domain at every move tried, there is still no floor: the miss stays."""
    def compute():
        return R.UPSTREAM if R.JITTER["eps"] else [("steep", R.mp(1e-9), R.mp(1))]
    assert not R._ok(R._settle(compute)[0])


def test_the_reflected_floor_is_measured_at_a_smaller_move_too():
    """The reflected branch's two floors (_reflection_floor) use the same smaller moves and the same bound: with the
    check of _steep for both residuals, a move of FLOAT_EPS raises Skip under every pattern, the moves come from
    FLOAT_EPS / 16, and scaled back to the literal's rounding they reach SATURATED of the scale: neither floor of the
    missing checks is measured."""
    from types import SimpleNamespace
    compute = _steep(_steep_A())

    def checks(env):
        r = compute()
        if not isinstance(r, list):
            raise R.Skip
        return (r[0][1], r[0][2]), (r[0][1], r[0][2])
    ctx = SimpleNamespace(sol={0: SimpleNamespace(n=("n", 1.0))})
    with mpmath.workdps(R.DPS):
        (m, ms), (o, os_) = checks({})
        fm, fo = R._reflection_floor(ctx, 0, {}, checks, m, o, ms, os_)
    assert fm == fo == R.SCALED_SATURATES


@pytest.mark.parametrize("bits,expect", [(200000, "undecided"), (5000, "holds")])
def test_a_check_failing_where_a_sum_exceeds_the_magnitude_bound_is_undecided(bits, expect):
    """dy/dt = q2 from y0 = q3: y = q3 + q2 t. At q3 = 2^200000 (beyond 2^131071, about 10^39456) and q2 = 10^-12 the
    rate cancels in the finite difference below 60,000 digits, more than any rung evaluates, and the finite
    difference completely: every rung and twice its digits read a rate of 0, the same miss. The values that cancel
    lie beyond the bound, so the miss is not decided (LARGE_MISS), and a law with such a point is undecided, not
    failed and not passed. At q3 = 2^5000 the rung sized to its values holds the law."""
    tr = _rate1([(Fr(0), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))])
    ctx = R.Context(tr)
    leaves = {1: Fr(1, 2), 2: Fr(1, 10 ** 12), 3: Fr(2) ** bits}
    res = R._settle(lambda: R._point(ctx, leaves, only={0})[0])
    if expect == "holds":
        assert isinstance(res, list) and all(R._ok(c) for c in res)
        return
    assert res == R.LARGE_MISS
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, [("rate law", mpmath.mpf(0), mpmath.mpf(1))])
    R._record(rec, res)
    assert R._verdict(rec) == "undecided" and rec["undecided"] == {"large": 1}


def test_values_beyond_the_magnitude_bound_are_skipped_apart():
    """q0 = exp(10^14 q1) is far beyond any float at every leaf (q1 >= 1/30 * 10^-4): skipped as too large, never read
    as no real point."""
    big = ("f", "exp", 1e14, ("T", 1, None, [(("q", 1), Fr(1))]))
    tr = _law([("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(big, Fr(1))])])
    r = R.check(tr)
    law = r["laws"][0]
    assert law["verdict"] == "unevaluated" and law["large"] > 0 and law["own"] == 0
    assert r["verdict"] == "unevaluated"


_REAL_BALANCE = [("T", -1, None, [(("q", 0), Fr(2))]), ("T", 1, None, [(("q", 1), Fr(2))]),
                 ("T", 1, ("c", "exact", Fr(5, 2)), [(("q", 2), Fr(1))])]


@pytest.mark.parametrize("wrong,check", [
    (lambda s: X.sqrt(X.number(-1) - s * s), "no real formula"),
    (lambda s: X.F("log", X.number(-1) * s), "no real formula"),
    (lambda s: X.F("exp", X.number(10 ** 6)) * s, "formula too large")])
def test_a_formula_not_real_where_its_balance_is_fails(wrong, check):
    """-q0^2 + q1^2 + 5/2 q2 = 0 has the real solutions q0 = +-sqrt(q1^2 + 5/2 q2) at every positive point. A formula
    that is never real there, or always too large to evaluate, fails at every point instead of reading as no real
    point or unevaluated."""
    tr = _law(_REAL_BALANCE)
    assert R.check(tr, rng=np.random.default_rng(3))["verdict"] == "pass"
    ctx = R.Context(tr)
    ctx.sol[0] = wrong(ctx.sol[0])
    ctx.e = ctx.sol[0]
    law = R.check(tr, rng=np.random.default_rng(3), ctx=ctx, extra_points=50)["laws"][0]
    assert law["verdict"] == "fail" and law["checks"][check][1] == law["points"] > 0


@pytest.mark.parametrize("terms,real", [
    ([("T", -1, None, [(("q", 0), Fr(2))]), ("T", -1, None, [(("q", 1), Fr(2))])], False),       # -q0^2 - q1^2
    ([("T", -1, None, [(("q", 0), Fr(1, 2))]), ("T", -1, None, [(("q", 1), Fr(1))])], False),    # sqrt(q0) = -q1
    ([("T", -1, None, [(("q", 0), Fr(3))]), ("T", -1, None, [(("q", 1), Fr(1))])], True),        # q0^3 = -q1
    ([("T", 1, None, [(("q", 0), Fr(2))]), ("T", -1, ("c", "exact", Fr(3)), [(("q", 0), Fr(1)), (("q", 1), Fr(1))]),
      ("T", 1, None, [(("q", 1), Fr(2))])], True),                                                 # q0^2 - 3 q1 q0 + q1^2
    ([("T", 1, None, [(("q", 0), Fr(2))]), ("T", 1, None, [(("q", 0), Fr(1)), (("q", 1), Fr(1))]),
      ("T", 1, None, [(("q", 1), Fr(2))])], False),                                                # q0^2 + q1 q0 + q1^2
    ([("T", 1, None, [(("q", 0), Fr(-1))]), ("T", 1, None, [(("q", 1), Fr(1))])], True),          # 1/q0 = -q1
    ([("T", 1, None, [(("q", 0), Fr(-2))]), ("T", 1, None, [(("q", 1), Fr(1))])], False)])        # 1/q0^2 = -q1
def test_a_balance_has_a_real_solution_where_its_polynomial_has_a_real_root_in_the_domain(terms, real):
    """The balance in q0 at q1 = 2: real roots of the polynomial in v = q0^(1/m), counted exactly; a non-integer power
    keeps q0 >= 0, a negative one keeps q0 != 0."""
    with mpmath.workdps(R.DPS):
        assert R._balance_real(_law(terms), 0, {1: R.mp(2)}, False) == real


def _oscillator(terms, regime="complex", r=None):
    """y'' = Uc (y - r) with Uc the given restoring terms, solved as r + q3 cos(sqrt(-Uc) q1) in the oscillating
    case."""
    d = {"y": ("q", 0), "t": ("q", 1), "r": r, "terms": [("u", Fr(1), Fr(0), T) for T in terms], "param": None,
         "regime": regime, "form": "cos", "A": ("q", 3), "B": None, "phi": None}
    return ("R2", ("q", 0), "dependent", d)


def test_an_oscillator_is_not_real_where_its_reference_state_is_not():
    """y'' = -q2 (y - r) with r = acos(q5) q6: where q5 > 1 the reference state is not real, so neither is the law,
    and the points are skipped, not failed, although the oscillating case holds there."""
    r = ("T", 1, None, [(("f", "acos", 1, ("T", 1, None, [(("q", 5), Fr(1))])), Fr(1)), (("q", 6), Fr(1))])
    tr = _oscillator([("T", -1, None, [(("q", 2), Fr(1))])], r=r)
    law = R.check(tr, rng=np.random.default_rng(4))["laws"][0]
    assert law["verdict"] == "pass" and law["own"] > 0 and law["points"] >= 16


def test_an_order_2_value_check_counts_its_matrix_products_against_the_budget(monkeypatch):
    """The order-2 value check propagates through the budgeted matrix exponential (paths.expm, whose products count
    against the law's step budget), not mpmath's: an oscillator checked through check() calls it."""
    calls = []
    expm = P.expm
    monkeypatch.setattr(P, "expm", lambda A: calls.append(1) or expm(A))
    law = R.check(_oscillator([("T", -1, None, [(("q", 2), Fr(1))])]), rng=np.random.default_rng(4))["laws"][0]
    assert law["verdict"] == "pass" and law["checks"][R.VALUE][0] > 0 and len(calls) >= law["checks"][R.VALUE][0]


def _damped(c1, c0):
    """y'' = -c0 y - c1 y' with fitted coefficients, in the double-root regime."""
    return {"y": ("q", 0), "t": ("q", 1), "r": None, "param": None, "regime": "double", "form": "cos",
            "terms": [("u", Fr(1), Fr(0), ("T", -1, ("c", "fit", c0), [])),
                      ("v", Fr(1), Fr(0), ("T", -1, ("c", "fit", c1), []))]}


@pytest.mark.parametrize("c1,c0,critical", [(6.556, 10.745284, True), (6.556, 10.745285, False),
                                            (1.6, 0.64, True), (1.6, 0.25 * 1.6 * 1.6, False)])
def test_a_double_root_is_decided_from_the_law_as_written(c1, c0, critical):
    """6.556^2 / 4 is 10.745284 exactly in decimal, as the law is written, though not in binary; 0.25 * 1.6 * 1.6 is
    the float 0.6400000000000001, which as written is not 1.6^2 / 4."""
    assert R.critical_as_written(_damped(c1, c0)) is critical


def _forced_double_1045(c0=None):
    """Draw [41, 1045] in the double-root regime: its order-2 law q8 is y'' = -10.745284 y - 6.556 y' (with leaves),
    critical as written; c0 replaces the restoring coefficient."""
    tr, e, raw, names = D.sample(np.random.default_rng([41, 1045]), regime={"double": 1.0})
    ctx = R.Context(tr, e)
    if c0 is not None:
        def swap(x):
            if x == ("c", "fit", 10.745284):
                return ("c", "fit", c0)
            if isinstance(x, dict):
                return {k: swap(v) for k, v in x.items()}
            return type(x)(swap(y) for y in x) if isinstance(x, (tuple, list)) else x
        ctx.rel[8] = swap(ctx.rel[8])
    return tr, e, ctx


@pytest.mark.parametrize("c0,verdict", [(None, "pass"), (10.745285, "fail")])
def test_a_law_critical_as_written_is_propagated_on_its_exact_double_root(c0, verdict):
    """In binary 10.745284 and 6.556 miss a double root by 3e-17 (relative), which about 27,700 e-folds of the
    propagation amplify to misses of 2e-8: the law as written is critical, and its double root is taken exactly, so
    the double-root formula passes. The same law one digit off critical is checked as written: it fails."""
    tr, e, ctx = _forced_double_1045(c0)
    few = {} if c0 is None else {"min_points": 2, "max_points": 2, "extra_points": 0}   # one fail decides
    law = next(L for L in R.check(tr, e, rng=np.random.default_rng([6, 1045]), ctx=ctx, **few)["laws"] if L["q"] == 8)
    assert law["verdict"] == verdict and ctx.critical[8] is (c0 is None)


def test_a_coefficient_scan_propagates_a_law_critical_as_written_on_its_double_root(monkeypatch):
    """Draw [41, 810] in the double-root regime has its order-2 law q5 solved for its parameter, critical as written.
    With the formula off by 0.1 %, the value check misses, and the scan for a coefficient value that would put the
    point on the solution (_coefficient2) propagates the law as the check does: on its exact double root."""
    tr, e, raw, names = D.sample(np.random.default_rng([41, 810]), regime={"double": 1.0})
    ctx = R.Context(tr, e)
    assert ctx.rel[5][2] == "parameter" and R.critical_as_written(ctx.rel[5][3])
    ctx.sol[5] = X.E(("*", (ctx.sol[5].n, ("n", 1.001))))
    seen, inside = [], []
    scan, prop = R._coefficient2, R._propagated2

    def scanning(*a):
        inside.append(1)
        try:
            return scan(*a)
        finally:
            inside.pop()

    def propagated(d, G, sol, env, tv, critical=False):
        if inside:
            seen.append(critical)
        return prop(d, G, sol, env, tv, critical)
    monkeypatch.setattr(R, "_coefficient2", scanning)
    monkeypatch.setattr(R, "_propagated2", propagated)
    law = next(L for L in R.check(tr, None, rng=np.random.default_rng([6, 810]), ctx=ctx, min_points=2, max_points=2,
                                  extra_points=0)["laws"] if L["q"] == 5)
    assert law["verdict"] == "fail" and seen and all(seen)


def test_an_oscillator_fails_where_its_case_is_real_and_skips_where_it_is_not():
    """y'' = (q5 - q2) y with the oscillating case declared (the regime decided the open sign): the solution
    q3 cos(sqrt(q2 - q5) t) is real where q2 > q5. The terms' signs leave the case open, so the derivation records the
    case's condition q2 - q5 > 0 as the law's premise (derive._regime_premise), and where q2 < q5 the points are
    outside it: skipped, not failed, and the formula misses nowhere there. A formula that is never real fails where
    the case is real."""
    tr = _oscillator([("T", 1, None, [(("q", 5), Fr(1))]), ("T", -1, None, [(("q", 2), Fr(1))])])
    law = R.check(tr, rng=np.random.default_rng(4))["laws"][0]
    assert law["verdict"] == "pass" and law["skipped"] == law["outside"] > 0 and law["outside_misses"] == 0
    ctx = R.Context(tr)
    ctx.sol[0] = X.sqrt(X.number(-1) - ctx.sol[0] * ctx.sol[0])
    ctx.e = ctx.sol[0]
    law = R.check(tr, rng=np.random.default_rng(4), ctx=ctx, extra_points=50)["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["no real formula"][1] > 0


def test_a_formula_whose_intermediate_values_overflow_is_evaluated_at_a_wider_bound():
    """q0 q2 = q1 with the formula q1 e^K / (q2 (sinh K + cosh K)), K = 10^5: the value is q1 / q2, but e^K is beyond
    the magnitude bound, so the formula is too large to evaluate there while the balance's solution is not. It is
    evaluated once more at a wider bound, where it holds: no fail."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(1)), (("q", 2), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))])])
    ctx = R.Context(tr)
    K = X.number(10 ** 5)
    ctx.sol[0] = X.Q(1) * X.F("exp", K) * X.power(X.Q(2) * (X.F("sinh", K) + X.F("cosh", K)), -1)
    ctx.e = ctx.sol[0]
    law = R.check(tr, rng=np.random.default_rng(3), ctx=ctx)["laws"][0]
    assert law["verdict"] == "pass" and law["points"] >= 16 and "formula too large" not in law["checks"]


def test_a_balance_whose_terms_share_one_power_of_its_quantity_has_only_zero_as_a_root():
    """-q0 q1 + q0 q2 = 0 in q0: every term holds q0^1, so the polynomial in q0 is q0 (q2 - q1), a constant after q0
    is taken out; its only real root is q0 = 0."""
    terms = [("T", -1, None, [(("q", 0), Fr(1)), (("q", 1), Fr(1))]), ("T", 1, None, [(("q", 0), Fr(1)), (("q", 2), Fr(1))])]
    with mpmath.workdps(R.DPS):
        assert R._balance_real(_law(terms), 0, {1: R.mp(2), 2: R.mp(3)}, False) is True


def test_a_balance_in_a_square_root_holds_where_its_solution_is_zero():
    """-sqrt(q0) - sqrt(q2) + q1 sqrt(q2) = 0 in q0: q0 = (q1 - 1)^2 q2, which is 0 at q1 = 1. The balance compares
    q0 = ((sqrt(q2) - q1 sqrt(q2)) / S)^2 with S the cofactor of sqrt(q0); reading S as the term's value divided by
    sqrt(q0) is 0/0 there, and the point failed as having no real formula."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(1, 2))]), ("T", -1, None, [(("q", 2), Fr(1, 2))]),
               ("T", 1, None, [(("q", 1), Fr(1)), (("q", 2), Fr(1, 2))])])
    ctx = R.Context(tr)
    with mpmath.workdps(R.DPS):
        env = ctx.values({1: R.mp(1), 2: R.mp(Fr(5, 24))})
        assert env[0] == 0
        res = R._evaluate(ctx, 0, tr, env)
    assert isinstance(res, list) and all(R._ok(c) for c in res)
    assert R.check(tr)["verdict"] == "pass"


def test_a_solution_too_small_to_evaluate_leaves_a_too_large_formula_undecided():
    """q1 = q0 q2^3 at q1 = 2^-100000, q2 = 2^33000: both coefficients are within the magnitudes the checker evaluates
    (2^+-131071), but the solution q0 = q1 / q2^3 = 2^-199000 is below them as far as 2^199000 would be above, so a
    formula too large to evaluate there is not a fail."""
    terms = [("T", -1, None, [(("q", 1), Fr(1))]), ("T", 1, None, [(("q", 0), Fr(1)), (("q", 2), Fr(3))])]
    with mpmath.workdps(R.DPS):
        env = {1: mpmath.mpf(2) ** -100000, 2: mpmath.mpf(2) ** 33000}
        assert R._balance_real(_law(terms), 0, env, False) is True
        assert R._balance_real(_law(terms), 0, env, True) is False
        assert R._balance_real(_law(terms), 0, {1: R.mp(2), 2: R.mp(3)}, True) is True


def test_a_cube_root_of_a_negative_number_is_read_as_the_written_form_reads_it(monkeypatch):
    """x^(1/3) is written rootn(x, 3), which is real for x < 0 (and x^(-1/3) as its inverse); x^(2/3) is written as a
    power, not real there. dt/dy = -q2 (y - q4)^2 from q3: y = q4 + rootn((q3 - q4)^3 - 3 t / q2, 3), whose argument
    is negative wherever the start lies below q4, where the solution is real. Read as a power, the formula is not real
    there while the law is: it fails as `no real formula`."""
    with mpmath.workdps(R.DPS):
        env = {0: mpmath.mpf(-8)}
        assert R.value(X.power(X.Q(0), Fr(1, 3)).n, env) == -2
        assert R.value(X.power(X.Q(0), Fr(-1, 3)).n, env) == mpmath.mpf(-1) / 2
        with pytest.raises(R.Skip):
            R.value(X.power(X.Q(0), Fr(2, 3)).n, env)
    tr = _rate1([(Fr(2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))], r=("T", 1, None, [(("q", 4), Fr(1))]))
    tr[3]["p"] = Fr(-1)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "pass" and law["checks"]["integrated value"][0] > 0
    monkeypatch.setattr(R, "CUBE_ROOT", Fr(7, 9))
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["no real formula"][1] > 0


def test_a_time_formula_where_the_rate_is_not_real_has_no_real_point():
    """(dy/dt)^2 = -3 q2 y from q3 > 0, solved for t: y'^2 < 0 for every y > 0, so the solution through the start has
    no real rate, and its t formula (with sqrt(-y)) is not real either: no real point, not a fail."""
    tr = _rate1([(Fr(1), Fr(0), ("T", -1, ("c", "exact", Fr(3)), [(("q", 2), Fr(1))]))], role="independent")
    tr[3]["p"] = Fr(2)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "no real point" and law["fails"] == 0
    assert law["premise"].get("no real solution: not real on the path", 0) > 0


def test_a_factor_of_exponent_zero_is_one_at_zero_too():
    """dy/dt = q2 (a term y^0 t^0) from q3, solved for t: t = (y - q3) / q2 is 0 where y = q3, and the rate law's
    t^0 there is 1, not 0^0 left undefined (which made the formula's point fail as not real)."""
    assert R._pow(mpmath.mpf(0), mpmath.mpf(0)) == 1
    tr = _rate1([(Fr(0), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))], role="independent")
    ctx = R.Context(tr)
    res = R._point(ctx, {0: Fr(3, 2), 2: Fr(2), 3: Fr(3, 2)}, only={1})[1]
    assert isinstance(res, list) and res and all(R._ok(c) for c in res)


def test_a_division_by_exactly_zero_is_a_pole_counted_apart():
    """dy/dt = (q2 - q4) y + q5 from q3: y = (q3 + q5 / (q2 - q4)) e^((q2 - q4) t) - q5 / (q2 - q4), whose 1 / (q2 - q4)
    is a removable singularity at q2 = q4 (the solution there is q3 + q5 t). That point of the inputs decides nothing
    about the formula: counted apart as a pole, not failed as a formula that is not real."""
    tr = _rate1([(Fr(1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))])), (Fr(1), Fr(0), ("T", -1, None, [(("q", 4), Fr(1))])),
                 (Fr(0), Fr(0), ("T", 1, None, [(("q", 5), Fr(1))]))])
    ctx = R.Context(tr)
    assert R._point(ctx, {1: Fr(1, 2), 2: Fr(2), 3: Fr(1), 4: Fr(2), 5: Fr(3)}, only={0})[0] == R.POLE
    res = R._point(ctx, {1: Fr(1, 2), 2: Fr(2), 3: Fr(1), 4: Fr(3), 5: Fr(3)}, only={0})[0]
    assert isinstance(res, list) and all(R._ok(c) for c in res)
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, R.POLE)
    assert rec["pole"] == 1 and rec["own"] == 0 and rec["fails"] == 0


def test_a_point_where_a_vanishing_side_does_not_decide_the_rate_is_a_tie_counted_apart():
    """Where a side of the separated rate vanishes identically but the other side is not real at the start or on the
    way (paths.VANISH), the law's constant-coefficient model does not decide the point: a tie, counted apart like a
    pole, unless a check misses there; then the VANISH check is undecided (never a tie) and the miss fails."""
    held = ("rate law", mpmath.mpf(0), mpmath.mpf(1))
    missed = ("rate law", mpmath.mpf(1), mpmath.mpf(1))
    assert R._tied([held, (R.VALUE, P.VANISH)]) == R.TIE
    assert R._tied([missed, (R.VALUE, P.VANISH)]) == [missed, (R.VALUE, P.VANISH)]
    assert R._tied([held, (R.VALUE, "quadrature")]) == [held, (R.VALUE, "quadrature")]
    assert R._tied(R.Why(R.OWN, "not decided: " + P.VANISH)) == R.TIE
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, R.TIE)
    R._record(rec, [missed, (R.VALUE, P.VANISH)])
    assert rec["tie"] == 1 and rec["skipped"] == 1 and rec["fails"] == 1
    assert rec["undecided"] == {f"{R.VALUE}: {P.VANISH}": 1}
    rec = R._rec(0, "R1", "dependent")
    R._record(rec, R.TIE)
    assert R._verdict(rec) == "unevaluated"


def test_a_law_whose_side_vanishes_stays_at_its_start():
    """y' = (f(u) g(t))^E with every coefficient of f 0 (leaves drawn equal cancel it): for E > 0 the rate is 0 along
    the whole path, so the solution through the start stays there, u = u0 at every time (still); for E < 0 (the law
    gives dt/dy, which is 0) its solution is t = t0 for every u (vertical). The vanished side's own powers must be real
    there, as anywhere else (0 u^(1/2) at a negative start: the start is not real), and the other side must be real at
    the start and on the way, else the vanishing decides nothing (VANISH)."""
    zero, one = mpmath.mpf(0), mpmath.mpf(1)
    law = P.Law1({Fr(1): zero, Fr(2): zero}, {Fr(0): one}, Fr(1))
    assert law.still and law.start(mpmath.mpf(2)) == "constant"
    assert law.check(mpmath.mpf(2), zero, mpmath.mpf(2), mpmath.mpf(5))[:2] == ("value", 0)
    assert law.check(mpmath.mpf(2), zero, mpmath.mpf(3), mpmath.mpf(5))[:2] == ("value", 1)
    assert law.premise_t(mpmath.mpf(2), zero, mpmath.mpf(5)) is True
    assert law.premise_u(mpmath.mpf(2), zero, mpmath.mpf(3)) == (False, "never reached")
    assert law.premise_u(mpmath.mpf(2), zero, mpmath.mpf(2)) is True
    assert law.within(mpmath.mpf(2), zero, mpmath.mpf(5), 100) is True
    up = P.Law1({Fr(1): zero}, {Fr(0): one}, Fr(-1))           # dt/dy = 0: t = t0 for every u
    assert up.vertical and not up.still
    assert up.check(mpmath.mpf(2), one, mpmath.mpf(5), one)[:2] == ("value", 0)
    assert up.check(mpmath.mpf(2), one, mpmath.mpf(5), mpmath.mpf(3))[:2] == ("value", 2)
    assert up.premise_u(mpmath.mpf(2), one, mpmath.mpf(5)) is True
    assert up.premise_t(mpmath.mpf(2), one, mpmath.mpf(3)) == (False, "not real on the path")
    with pytest.raises(P.Undecided, match=P.VANISH):           # the other side not real at the start
        P.Law1({Fr(1): zero}, {Fr(1, 2): one}, Fr(1)).check(one, -one, one, one)
    half = P.Law1({Fr(1, 2): zero}, {Fr(0): one}, Fr(1))        # 0 u^(1/2) at u0 < 0: the start is not real
    for call in (lambda: half.check(-one, zero, -one, one), lambda: half.premise_t(-one, zero, one),
                 lambda: half.start(-one)):
        with pytest.raises(P.Undecided, match="start not real"):
            call()
    flat = P.Law1({Fr(0): one}, {Fr(1, 2): zero}, Fr(1))        # 0 t^(1/2) on a path through t < 0
    with pytest.raises(P.Undecided, match="not real on the path"):
        flat.check(one, -one, one, one)
    assert flat.check(one, one, one, mpmath.mpf(2))[:2] == ("value", 0)


def _tie_law(role="dependent"):
    """dy/dt = q2 y - q3 y from q4: both terms' coefficients sum to 0 where q2 and q3 are drawn equal (a tie)."""
    return _rate1([(Fr(1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))])),
                   (Fr(1), Fr(0), ("T", -1, None, [(("q", 3), Fr(1))]))], y0=("q", 4), role=role)


def _tie_factor(K):
    """1 / (1 + K (q2 - q3)^2): 1 at a tie q2 = q3, below 1e-16 off it for K = 10^30 and leaves in {1, 2}."""
    n = lambda v: ("n", Fr(v))  # noqa: E731
    d23 = ("+", (("s", 2), ("*", (n(-1), ("s", 3)))))
    return ("^", ("+", (n(1), ("*", (n(K), ("^", d23, n(2)))))), n(-1))


@pytest.fixture
def leaves_one_or_two(monkeypatch):
    monkeypatch.setattr(R, "_leaf", lambda rng, wide=False: Fr(int(rng.integers(1, 3))))


@pytest.mark.parametrize("wrong", [False, True])
def test_at_a_tie_the_value_check_compares_the_formula_with_the_start(leaves_one_or_two, wrong):
    """dy/dt = q2 y - q3 y from q4, with leaves drawn from {1, 2} so that q2 = q3 at many points: there the rate is 0
    along the whole path and the law's solution is y = q4. A formula that jumps to 2 q4 exactly at a tie (and is the
    truth elsewhere: the truth times 1 + tie step, the step 0 at t = 0 and 1 to 1e-19 at any drawn t) holds the rate
    law and the initial value there; only the value check sees the jump, and it fails. The truth passes, its ties
    decided, none counted apart."""
    tr = _tie_law()
    ctx = R.Context(tr)
    if wrong:
        n = lambda v: ("n", Fr(v))  # noqa: E731
        step = ("+", (n(1), ("*", (n(-1), ("^", ("+", (n(1), ("*", (n(10 ** 30), ("^", ("s", 1), n(2)))))), n(-1))))))
        ctx.sol[0] = X.E(("*", (ctx.sol[0].n, ("+", (n(1), ("*", (_tie_factor(10 ** 30), step)))))))
        ctx.e = ctx.sol[0]
    law = R.check(tr, rng=np.random.default_rng(0), ctx=ctx)["laws"][0]
    assert law["tie"] == 0 and not law["undecided"]
    assert law["verdict"] == ("fail" if wrong else "pass")
    if wrong:
        assert law["checks"][R.VALUE][1] > 0 and not law["checks"]["rate law"][1]


@pytest.mark.parametrize("wrong", [False, True])
def test_where_dt_dy_vanishes_the_formula_for_t_is_compared_with_the_start_time(leaves_one_or_two, wrong):
    """(dy/dt)^-1 = q2 y - q3 y from q4, solved for t: t = (q2 - q3) (y^2 - q4^2) / 2. At a tie (q2 = q3) dt/dy is
    0 for every y, so the law's solution is t = 0 (its start time) for every y: the truth gives 0 and passes. A formula
    that adds 1 exactly at a tie (and is the truth elsewhere) holds the rate law and the initial value nowhere less
    than the truth does off the ties, and fails there by the value check."""
    tr = _tie_law("independent")
    tr = (tr[0], tr[1], tr[2], {**tr[3], "p": Fr(-1)})
    ctx = R.Context(tr)
    if wrong:
        ctx.sol[1] = X.E(("+", (ctx.sol[1].n, _tie_factor(10 ** 30))))
        ctx.e = ctx.sol[1]
    law = R.check(tr, rng=np.random.default_rng(0), ctx=ctx)["laws"][0]
    assert law["tie"] == 0 and not law["undecided"]
    assert law["verdict"] == ("fail" if wrong else "pass")


def test_where_dt_dy_vanishes_no_time_after_the_start_is_on_the_law(leaves_one_or_two):
    """The law above solved for y: at a tie no time after the start is on its solution, and the formula (which divides
    by q2 - q3) is not real there either: those points are not failed, and none is counted apart as a tie."""
    tr = _tie_law()
    tr = (tr[0], tr[1], tr[2], {**tr[3], "p": Fr(-1)})
    law = R.check(tr, rng=np.random.default_rng(0))["laws"][0]
    assert law["tie"] == 0 and law["fails"] == 0 and not law["undecided"]


def test_a_tie_between_drawn_leaves_is_decided():
    """A drawn law whose leaves q17 and q21 are both drawn 3/2 at one point: its order-1 rate law in the parameter role
    has a side that vanishes there, so its solution stays at its start; the point's y is the start, and the law
    passes with that point decided, none counted apart."""
    tr, e, raw, names = D.sample(np.random.default_rng([9, 17]))
    law = next(L for L in R.check(tr, e, rng=np.random.default_rng([10, 17]))["laws"] if L["q"] == 6)
    assert law["tie"] == 0 and law["verdict"] == "pass" and not law["undecided"]
    assert law["checks"][R.VALUE] == [law["points"], 0]


def test_a_point_on_the_pole_of_the_law_s_rate_is_a_pole_counted_apart():
    """dy/dt = -q2 / (y - q4) from q3, solved for t: t = ((q3 - q4)^2 - (y - q4)^2) / (2 q2), whose dt/dy is exactly
    0 at y = q4, where the law's rate is infinite. That single point of the inputs decides nothing about the formula
    (a pole, counted apart), and it is not a formula that is not real there; off it the law holds. A rate that the
    formula gives as 1/0 where the law's own rate is finite is not a pole."""
    tr = _rate1([(Fr(-1), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))], r=("T", 1, None, [(("q", 4), Fr(1))]),
                role="independent")
    ctx = R.Context(tr)
    assert R._point(ctx, {0: Fr(7), 2: Fr(2), 3: Fr(3), 4: Fr(7)}, only={1})[1] == R.POLE
    res = R._point(ctx, {0: Fr(6), 2: Fr(2), 3: Fr(3), 4: Fr(7)}, only={1})[1]
    assert isinstance(res, list) and res and all(R._ok(c) for c in res)
    env = {0: R.mp(6), 1: R.mp(1), 4: R.mp(7)}
    assert not isinstance(R._no_rate(tr, env, tr[3]), R.Pole)


@pytest.mark.parametrize("sign", [1, -1])
def test_an_even_law_is_decided_on_the_formula_s_own_branch(sign):
    """(dy/dt)^2 = q2 / y^2 from q3 at t = 0 has two solutions, y^2 = q3^2 +- 2 sqrt(q2) t. The formula with sign +
    ends where y reaches 0 (its rate blows up) at t = -q3^2 / (2 sqrt(q2)), the one with sign - at the mirrored time;
    the other solution is real past that time. Past its own end the formula is not real because its own solution has
    ended (a blow-up), not because it took the wrong branch: decided on the formula's branch (its rate's sign at the
    start), the point has no real solution, where either branch made it a fail."""
    from types import SimpleNamespace
    tr = _rate1([(Fr(-2), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))])
    tr[3]["p"] = Fr(2)
    ctx = R.Context(tr)
    root = ("^", ("s", 2), ("n", Fr(1, 2)))
    ctx.sol[0] = SimpleNamespace(n=("^", ("+", (("^", ("s", 3), ("n", Fr(2))),
                                                ("*", (("n", Fr(2 * sign)), root, ("s", 1))))), ("n", Fr(1, 2))))
    env = {1: R.mp(-sign * 10), 2: R.mp(4), 3: R.mp(2)}             # 4 - 40: past the formula's own end
    with mpmath.workdps(R.DPS):
        assert R._branch1(ctx, 0, ctx.rel[0], env, R.mp(0))[0] == sign
        assert R._rate1_real(ctx, 0, ctx.rel[0], env) == (False, "blow-up")
        env[1] = R.mp(-sign) / 4                                    # 4 - 2: within it, a real solution
        assert R._rate1_real(ctx, 0, ctx.rel[0], env) is True


@pytest.mark.parametrize("case", ["rate 0", "no rate"])
def test_an_even_law_whose_branch_is_not_read_is_not_decided(case):
    """(dy/dt)^2 = q2 t^2 from q3 at t = 0: both solutions, y = q3 +- sqrt(q2) t^2 / 2, leave the start at rate 0, so a
    formula's rate there does not say which it follows; nor does a formula with no real rate at the start. The
    premise is then not decided, with the reason, where accepting either solution would pass it by default."""
    from types import SimpleNamespace
    tr = _rate1([(Fr(0), Fr(2), ("T", 1, None, [(("q", 2), Fr(1))]))])
    tr[3]["p"] = Fr(2)
    ctx = R.Context(tr)
    half = ("*", (("n", Fr(1, 2)), ("^", ("s", 2), ("n", Fr(1, 2))), ("^", ("s", 1), ("n", Fr(2)))))
    unreal = ("^", ("+", (("s", 1), ("n", Fr(-1)))), ("n", Fr(1, 2)))   # sqrt(t - 1): not real near t = 0
    ctx.sol[0] = SimpleNamespace(n=("+", (("s", 3), half)) if case == "rate 0" else unreal)
    env = {1: R.mp(3), 2: R.mp(4), 3: R.mp(2)}
    why = R.BRANCH_ZERO if case == "rate 0" else R.BRANCH_UNREAD
    with mpmath.workdps(R.DPS):
        assert R._branch1(ctx, 0, ctx.rel[0], env, R.mp(0)) == (0, why)
        assert R._rate1_real(ctx, 0, ctx.rel[0], env) == (None, why)


def test_an_even_law_s_solution_may_turn_at_a_branch_point_and_reach_the_other_side():
    """(dy/dt)^2 = 1 - u^2 from u = 1/2 at t = 0: the solution going up, u = sin(t + pi/6), reaches the root u = 1 at
    t = pi/3 with rate 0, where it may stop or turn back down (sin does), so a u below the start is not decided on it.
    (dy/dt)^2 = 1 + u^2 has no root above the start: going up, it never comes back to a u below."""
    one, half = mpmath.mpf(1), mpmath.mpf(1) / 2
    with mpmath.workdps(50):
        turns = P.Law1({Fr(0): one, Fr(2): -one}, {Fr(0): one}, Fr(1, 2))
        with pytest.raises(P.Undecided, match="branch point"):
            turns.premise_u(half, 0, mpmath.mpf(0), 1)
        assert turns.premise_u(half, 0, mpmath.mpf(0), -1) is True
        assert P.Law1({Fr(0): one, Fr(2): one}, {Fr(0): one}, Fr(1, 2)).premise_u(half, 0, mpmath.mpf(0), 1) \
            == (False, "never reached")


def test_an_even_law_with_its_branch_not_read_is_decided_where_both_solutions_say_no():
    """(dy/dt)^2 = (1 + u^2)^2 from u = 0 at t = 0: its two solutions, u = +-tan(t), both blow up at t = pi/2. Without
    the formula's branch, t = 2 is decided (no real solution there on either), t = 1 is not (both are real there)."""
    one = mpmath.mpf(1)
    with mpmath.workdps(50):
        law = P.Law1({Fr(0): one, Fr(2): 2 * one, Fr(4): one}, {Fr(0): one}, Fr(1, 2))
        assert law.premise_t(mpmath.mpf(0), 0, mpmath.mpf(2)) == (False, "blow-up")
        with pytest.raises(P.Undecided, match="unread"):
            law.premise_t(mpmath.mpf(0), 0, one, 0, "unread")


def test_a_point_before_the_law_s_start_is_outside_its_premises():
    """dy/dt = q2 from q3 at t0 = q4: the law starts at q4 and claims nothing before it. y = q3 + q2 |t - q4| is its
    solution from the start on and not before; a point with t < q4 is not checked (counted apart, before the start).
    The checker draws a time read against a start from that start on (the start plus a positive leaf), so every
    point it draws counts: the law passes on its points without extra ones. Checked before the start, points fail."""
    from types import SimpleNamespace
    tr = _rate1([(Fr(0), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))])
    tr[3]["t0"] = ("q", 4)
    ctx = R.Context(tr)
    since = ("f", "abs", ("+", (("s", 1), ("*", (("n", Fr(-1)), ("s", 4))))))
    ctx.sol[0] = SimpleNamespace(n=("+", (("s", 3), ("*", (("s", 2), since)))))
    q = next(iter(ctx.rel))
    with mpmath.workdps(R.DPS):
        assert R._point(ctx, {1: Fr(1), 2: Fr(2), 3: Fr(3), 4: Fr(5)}, only={q})[q] == R.BEFORE
        assert R._point(ctx, {1: Fr(6), 2: Fr(2), 3: Fr(3), 4: Fr(5)}, only={q})[q] != R.BEFORE
    assert R._starts(ctx) == [(1, 4)]
    law = R.check(tr, rng=np.random.default_rng(3), ctx=ctx, extra_points=0)["laws"][0]
    assert law["verdict"] == "pass" and law["before"] == 0 and law["points"] >= 16


@pytest.mark.parametrize("case", ["odd", "odd, wrong", "even, its branch down", "even, its branch up"])
def test_solved_for_t_only_times_from_the_start_on_count(case):
    """Solved for t, a point's time on the law is a time from the start on. dy/dt = q2 from q3 at t = 0 reaches y < q3
    only before the start: t = (y - q3) / q2 gives that time, and such a point has no time on the law (never reached,
    counted apart), while t = (q3 - y) / q2 gives y > q3 a time before the start, which the law reaches after it: a
    miss. (dy/dt)^2 = q2 has two solutions, y = q3 +- sqrt(q2) t, and a formula follows one, the direction of its
    dt/dy at the start: t = (q3 - y) / sqrt(q2) the one down, on which y > q3 is never reached; the solver's, up, on
    which y < q3 is not. Both pass, with those points counted apart; times before the start checked as any other,
    the other solution continued backward meets them and nothing is counted apart."""
    from types import SimpleNamespace
    tr = _rate1([(Fr(0), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))], role="independent")
    if case.startswith("even"):
        tr[3]["p"] = Fr(2)
    ctx = R.Context(tr)
    if case in ("odd, wrong", "even, its branch down"):
        rate = ("s", 2) if case == "odd, wrong" else ("^", ("s", 2), ("n", Fr(1, 2)))
        ctx.sol[1] = SimpleNamespace(n=("*", (("+", (("s", 3), ("*", (("n", Fr(-1)), ("s", 0))))),
                                              ("^", rate, ("n", Fr(-1))))))
    law = R.check(tr, rng=np.random.default_rng(4), ctx=ctx)["laws"][0]
    if case == "odd, wrong":
        assert law["verdict"] == "fail" and law["checks"]["integrated value"][1] > 0
    else:
        assert law["verdict"] == "pass" and law["past"].get(R.NEVER_REACHED, 0) > 0


def test_a_solution_beyond_the_bound_leaves_a_too_large_order1_formula_undecided():
    """dy/dt = q2 y from q3 = 1: the solution exp(q2 t) at q2 t = 2 10^6 is about 2^2885390, beyond the magnitudes the
    checker evaluates, so a formula too large to evaluate there is not a fail; at q2 t = 1 it is within them, and a
    formula too large to evaluate there is wrong."""
    tr = _rate1([(Fr(1), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))])
    ctx = R.Context(tr)
    with mpmath.workdps(R.DPS):
        far = {1: mpmath.mpf(2 * 10 ** 6), 2: mpmath.mpf(1), 3: mpmath.mpf(1)}
        assert R._rate1_real(ctx, 0, ctx.rel[0], far) is True
        assert R._rate1_real(ctx, 0, ctx.rel[0], far, True) == (False, "beyond the magnitude bound")
        assert R._rate1_real(ctx, 0, ctx.rel[0], {**far, 1: mpmath.mpf(1)}, True) is True


def test_a_balance_that_is_real_nowhere_still_has_no_real_point():
    """-q0^2 - q1^2 = 0 has no real solution: the law reads as no real point, not as a fail."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(2))]), ("T", -1, None, [(("q", 1), Fr(2))])])
    r = R.check(tr, rng=np.random.default_rng(3), extra_points=50)
    assert r["laws"][0]["verdict"] == "no real point" and r["laws"][0]["fails"] == 0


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
    the start fails the checker, at the points drawn before any extra point, or, for two draws whose law reads its
    time from a balance (an intermediate, not drawn from the start on as a time leaf is, and before the start at most
    of those points, which are not checked), once the law has its extra points; solved through the start, no law of
    any of them fails. One draw holds a rate law whose terms of equal exponents cancel (dt/dy = -q2 y + q2 y), which
    the solver now refuses, and one (row 137, a formula that differs) solves a rate of its restoring force through an
    odd inverse or a phase, which the solver now refuses too (the generator redraws such a law). The solver also
    refuses row 45 (a formula real nowhere): it solves an oscillation y = A sin(w t) for t, and its y holds a
    difference, so that time can lie before the start."""
    rows = [json.loads(line) for line in START_BRANCH.read_text().splitlines()]
    solve = D._solve
    counts = {"differs": 0, "refused": 0, "extra": 0, "restoring force": 0, "before the law's start": 0}
    for k, row in enumerate(rows):
        tr = _decode(row["tr"])
        if row["values"] == "refused":
            with pytest.raises(D.Unsolvable, match="equal exponents cancel"):
                R.check(tr, rng=np.random.default_rng([11, k]))
            counts["refused"] += 1
            continue
        try:
            new = R.check(tr, rng=np.random.default_rng([11, k]))
        except D.Unsolvable as ex:
            reason = [c for c in ("restoring force", "before the law's start") if c in str(ex)]
            assert len(reason) == 1, (k, ex)
            counts[reason[0]] += 1
            continue
        assert new["verdict"] != "fail", (k, [L for L in new["laws"] if L["verdict"] == "fail"])
        if row["values"] == "differs":
            with monkeypatch.context() as m:
                m.setattr(D, "_solve", lambda *a, **kw: solve(*a, **{**kw, "at": None}))
                old = R.check(tr, rng=np.random.default_rng([11, k]), extra_points=0)
                if old["verdict"] != "fail":                   # short of points from the start on: with its extra points
                    old = R.check(tr, rng=np.random.default_rng([11, k]))
                    counts["extra"] += 1
            counts["differs"] += 1
            assert old["verdict"] == "fail", (k, old["verdict"])
    assert len(rows) == 153
    assert counts == {"differs": 96, "refused": 1, "extra": 2, "restoring force": 1, "before the law's start": 1}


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


def test_like_terms_whose_float_coefficients_overflow_stay_apart():
    """1e308 r + 1e308 r would combine to inf r: the terms stay as written; 2.0 r + 3.0 r still combine."""
    r = X.Q(1)
    big = X.add(X.number(1e308) * r, X.number(1e308) * r)
    assert big.n[0] == "+" and "inf" not in str(big)
    assert X.add(X.number(2.0) * r, X.number(3.0) * r) == X.number(5.0) * r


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


# ---------------------------------------------------------------- the solution through the start
CUT = Fr(314159, 100000)    # a switch point no rational leaf p/q 10^k (p, q <= 30) equals


def _switch(q):
    """s = (x + |x|) / (2 |x|) with x = q - CUT: 0 before CUT, 1 after it, as a raw node (no folding)."""
    x = X.Q(q) - X.number(CUT)
    return (x + X.F("abs", x)) / (X.number(2) * X.F("abs", x))


def _step(kind, w, s):
    """A step of size w where s is 1: plain, or w (E E)(F F) with E = exp(60000 s), F = exp(-60000 s), whose
    intermediates exceed 2^131071 where s is 1 (the product is w at any number of digits); or exp(10^10 (x + |x|)) - 1,
    whose value is beyond the bound there."""
    if kind == "plain":
        return ("*", (("n", w), s.n))
    if kind == "E E":
        E, F = X.F("exp", X.number(60000) * s), X.F("exp", X.number(-60000) * s)
        return ("*", (("n", w), s.n, ("*", (E.n, E.n)), ("*", (F.n, F.n))))
    x = X.Q(1) - X.number(CUT)
    return (X.F("exp", X.number(10 ** 10) * (x + X.F("abs", x))) - X.number(1)).n


def _replaced(tr, q, f):
    """The trajectory's context with law q's solution replaced by f(solution) (the formula changed after the draw)."""
    ctx = R.Context(tr)
    ctx.sol[q] = f(ctx.sol[q])
    if q == ctx.root:
        ctx.e = ctx.sol[q]
    return ctx


@pytest.mark.parametrize("kind,w", [("plain", Fr(1, 1000)), ("plain", Fr(1)), ("E E", Fr(1, 1000)), ("E E", Fr(1)),
                                    ("exp", None)])
def test_an_order1_formula_that_jumps_between_solutions_fails(kind, w):
    """dy/dt = -q2 from q0(0) = q3: q3 - q2 q1 plus a step after q1 = CUT. The step is constant where the formula is
    evaluated, so the rate law and the start hold at every point; the value check reads the formula's value against
    the solution through the start and fails after the step. Where the step's intermediates or value exceed the
    magnitude bound, the miss is still decided: they occur only inside a product, which no sum cancels (E E), or the
    formula is too large where the law's solution is a moderate number (exp)."""
    tr = _rate1([(Fr(0), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    assert R.check(tr, rng=np.random.default_rng(2))["verdict"] == "pass"
    ctx = _replaced(tr, 0, lambda f: X.E(("+", (f.n, _step(kind, w, _switch(1))))))
    law = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail"
    assert law["checks"]["rate law"][1] == 0 and law["checks"]["initial value"][1] == 0
    assert law["checks"]["integrated value" if kind != "exp" else "formula too large"][1] > 0


@pytest.mark.parametrize("kind", ["plain", "E E"])
def test_an_order2_formula_that_jumps_between_solutions_fails(kind):
    """y'' = -q2 (y - 0) solved as q3 cos(sqrt(q2) q1), times 1 + s after q1 = CUT: still a solution of the force
    law on each side, but not the one through the start (y(0), y'(0)) after the step."""
    tr = _oscillator([("T", -1, None, [(("q", 2), Fr(1))])])
    assert R.check(tr, rng=np.random.default_rng(2))["verdict"] == "pass"
    ctx = _replaced(tr, 0, lambda f: X.E(("+", (f.n, ("*", (f.n, _step(kind, Fr(1, 2), _switch(1))))))))
    law = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["force law"][1] == 0
    assert law["checks"]["integrated value"][1] > 0


def test_a_balance_with_an_overflowing_intermediate_fails():
    """-q0 + q1 + q2 = 0 with the formula q1 + q2 + w s (E E)(F F), s switching on at q1 = CUT: where s is 1 its
    intermediates exceed 2^131071 but only inside a product, whose rounding is relative to its own size (w at any
    number of digits): no sum cancels them, so the miss is decided, not skipped as too large."""
    tr = _law([("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))]),
               ("T", 1, None, [(("q", 2), Fr(1))])])
    for w in (Fr(1, 1000), Fr(1)):
        ctx = _replaced(tr, 0, lambda f: X.E(("+", (f.n, _step("E E", w, _switch(1))))))
        law = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
        assert law["verdict"] == "fail" and law["checks"]["balance"][1] > 0, law


def test_an_error_before_the_extinction_fails_as_an_ordinary_miss():
    """dy/dt = -q2 sqrt(y) from q3, with the derivation's premise sqrt(q3) - q2 q1 / 2 > 0: a formula wrong by 1 %
    only before the extinction, where the premise holds (a planted error), fails there as any wrong formula does,
    the rate law missing inside the premise: not counted apart as extinction, and not taken for a miss outside a
    premise."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    ctx = R.Context(tr)
    (z,) = ctx.premises[0]
    a = X.F("abs", z)
    ctx.sol[0] = (X.ONE + X.number(Fr(1, 100)) * (a + z) / (X.number(2) * a)) * ctx.sol[0]   # 1 + [z > 0] / 100
    ctx.e = ctx.sol[0]
    law = R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["rate law"][1] > 0 and law["extinct"] == 0
    assert law["checks"]["rate law"][1] == law["points"]


@pytest.mark.parametrize("cap", [300, 2_000, 20_000])
def test_an_outside_point_not_decided_keeps_the_law_from_passing(cap):
    """The decay dy/dt = -q2 sqrt(q0) past its extinction, with its root premise: every outside point misses the rate
    law (the formula rises again, the solution rests). The outside checks spend a step budget of their own; once it is
    spent, the outside points that follow are not decided (CAP), which is no hold. With every outside point cut the law
    is undecided ("outside: cap"), never pass; with some decided misses it keeps their class, misses outside a premise,
    the cut points counted beside it; with the budget enough, every outside point is a decided miss."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    law = R.check(tr, rng=np.random.default_rng(1), cap=cap)["laws"][0]
    out, missed, cut = law["outside"], law["outside_misses"], law["outside_undecided"]
    assert law["fails"] == 0 and out > 0 and missed + cut == out
    if cap == 300:
        assert law["verdict"] == "undecided" and missed == 0 and law["undecided"] == {"outside: cap": out}
    elif cap == 2_000:
        assert law["verdict"] == R.OUTSIDE_MISS and missed > 0 and cut > 0
        assert law["undecided"] == {"outside: cap": cut} and set(law["outside_checks"]) == {R.RESTS}
    else:
        assert law["verdict"] == R.OUTSIDE_MISS and cut == 0 and not law["undecided"]


def test_a_miss_beyond_the_magnitude_bound_at_an_outside_point_keeps_the_law_from_passing(monkeypatch):
    """The decay of the test above, with every outside point's checks settled to LARGE_MISS (a check that misses while
    values exceed 2^MAG_MAX, which no rung has the digits to decide; _settle): such a point is not decided, as at a
    point inside, so it is no hold and no counted miss. The law, whose points inside all hold, is undecided for
    "outside: large", never pass; without the substitution its outside points are decided misses."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    real, seen = R._misses_outside, []

    def outside_large(ctx, q, leaves):
        with monkeypatch.context() as m:
            m.setattr(R, "_settle", lambda compute, res=None, **kw: R.LARGE_MISS)
            seen.append(real(ctx, q, leaves))
        return seen[-1]

    monkeypatch.setattr(R, "_misses_outside", outside_large)
    law = R.check(tr, rng=np.random.default_rng(1), cap=20_000)["laws"][0]
    out = law["outside"]
    assert out > 0 and law["fails"] == 0 and law["outside_misses"] == 0
    assert law["verdict"] == "undecided" and law["undecided"] == {"outside: large": out}
    assert law["outside_undecided"] == out and len(seen) == out and all(r == ([], ["large"]) for r in seen)
    monkeypatch.setattr(R, "_misses_outside", real)
    law = R.check(tr, rng=np.random.default_rng(1), cap=20_000)["laws"][0]
    assert law["verdict"] == R.OUTSIDE_MISS and law["outside_misses"] == out and not law["undecided"]


def test_a_law_extinct_at_every_sweep_point_is_checked_before_its_extinction(monkeypatch):
    """dy/dt = -10^6 q2 sqrt(y) from q3 reaches 0 at t = 2 sqrt(q3) / (10^6 q2), before every time the sweeps draw, so
    its rate law misses at every point, past extinction. Points closer to the start, before that time, hold: the law
    is extinction. Without them it is undecided (no point before extinction), not extinction and not a pass. With the
    derivation's premise (it took the inverted base positive) the points past extinction are outside it, where the
    formula's misses of the rate law count (the solution rests at zero): the law misses outside a premise; the checks
    after the first read them without that premise."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, ("c", "exact", Fr(10 ** 6)), [(("q", 2), Fr(1))]))])
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == R.OUTSIDE_MISS and law["outside"] > 0 and law["extinct"] == 0 and law["fails"] == 0
    assert set(law["outside_checks"]) == {R.RESTS}
    _without_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "extinction" and law["checks"]["rate law"][0] > 0 and law["fails"] == 0
    monkeypatch.setattr(R, "EARLY_TRIES", 0)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "undecided" and law["undecided"].get("no point before extinction") == 1
    assert law["checks"].get("rate law", [0])[0] == 0 and law["extinct"] > 0


def test_a_decay_past_its_extinction_is_extinction_for_the_value_check_too(monkeypatch):
    """dy/dt = -q2 sqrt(y) from q3: the solution reaches 0 at 2 sqrt(q3) / q2; the formula (sqrt(q3) - q2 q1 / 2)^2
    rises again after that, and its points there are past extinction for the value check (not fails). With the
    derivation's premise sqrt(q3) - q2 q1 / 2 > 0 they are outside it; there the value check past extinction stays
    apart and only the rate law's misses count (the solution rests at zero, the formula does not)."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == R.OUTSIDE_MISS and law["outside"] > 0 and law["extinct"] == 0 and law["fails"] == 0
    assert set(law["outside_checks"]) == {R.RESTS}
    _without_root_premises(monkeypatch)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "extinction" and law["fails"] == 0
    assert law["checks"]["integrated value"][0] > 0 and law["extinct"] > law["checks"].get("rate law", [0, 0])[1]


def test_a_start_on_a_root_the_solution_may_leave_is_undecided():
    """dy/dt = q2 sqrt(y) from y(0) = 0: y = 0 and y = (q2 t / 2)^2 both solve it (the root is not Lipschitz), so the
    value check decides nothing at any point and the law neither passes nor fails."""
    tr = _rate1([(Fr(1, 2), Fr(0), ("T", 1, None, [(("q", 2), Fr(1))]))], y0=None)
    law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
    assert law["verdict"] == "undecided" and law["fails"] == 0
    assert law["undecided"] == {"integrated value: start on a branch point": law["points"]}


def test_a_start_on_a_root_the_solution_never_leaves_is_the_constant_solution():
    """dy/dt = q2 y from y(0) = 0: the root is Lipschitz, so y = 0 is the only solution; its formula 0 holds, and the
    formula q2 q1 (zero at the start, wrong after it) fails."""
    with mpmath.workdps(50):
        law = P.Law1({Fr(1): mpmath.mpf(3)}, {Fr(0): mpmath.mpf(1)}, 1)
        assert law.start(mpmath.mpf(0)) == "constant"
        assert law.check(mpmath.mpf(0), 0, mpmath.mpf(0), mpmath.mpf(2))[1] == 0
        assert law.check(mpmath.mpf(0), 0, mpmath.mpf(6), mpmath.mpf(2))[1] == 6


def test_a_formula_not_real_where_the_order1_solution_is_fails():
    """dy/dt = -q2 y from q3 has a real solution at every t. A formula that equals it but is not real after q1 = CUT
    (plus 0 sqrt(CUT - q1)) has too small a domain: where it is not real the law's solution is, and the point fails."""
    tr = _rate1([(Fr(1), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    assert R.check(tr, rng=np.random.default_rng(2))["verdict"] == "pass"
    cut = X.sqrt(X.number(CUT) - X.Q(1)).n
    ctx = _replaced(tr, 0, lambda f: X.E(("+", (f.n, ("*", (("n", Fr(0)), cut))))))
    law = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    assert law["verdict"] == "fail" and law["checks"]["no real formula"][1] > 0
    assert law["checks"]["integrated value"][1] == 0


def test_a_formula_not_real_past_the_blow_up_is_right():
    """dy/dt = y^2 from q3 blows up at 1/q3. The formula 1/(1/q3 - q1) plus 0 sqrt(1/q3 - q1) is the solution before
    that and not real after it, where the law has no solution either: those points are skipped (the premise finds the
    blow-up), and the law passes."""
    tr = _rate1([(Fr(2), Fr(0), ("T", 1, None, []))])
    cut = X.sqrt(X.Q(3) ** -1 - X.Q(1)).n
    ctx = _replaced(tr, 0, lambda f: X.E(("+", (f.n, ("*", (("n", Fr(0)), cut))))))
    law = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    assert law["verdict"] == "pass" and law["own"] > 0
    assert law["premise"].get("no real solution: blow-up", 0) == law["own"]


def test_a_formula_real_past_its_blow_up_is_counted_apart():
    """dy/dt = 1 + y^2 is solved as tan(q1 + atan-phase): tan is real again past its pole, where the law's solution
    has blown up. Those points are neither held nor failed: counted apart (past blow-up)."""
    tr = _rate1([(Fr(0), Fr(0), ("T", 1, None, [])), (Fr(2), Fr(0), ("T", 1, None, []))])
    law = R.check(tr, rng=np.random.default_rng(2))["laws"][0]
    assert law["past"].get("blow-up", 0) > 0 and law["verdict"] == "pass"


@pytest.mark.parametrize("cap", [None, 1603, 1700])
def test_a_miss_whose_float_floor_the_step_budget_cuts_short_is_not_a_fail(cap):
    """Draw [41, 57]'s order-2 law q0 holds at every point, at one only within its float floor. With a step budget
    that runs out while that floor is measured (at 1603 steps, and at 1700, where the value check runs out inside the
    moved evaluations), the miss is not decided (cap): the law is undecided, not failed. With no budget it passes."""
    tr, e, raw, names = D.sample(np.random.default_rng([41, 57]))
    law = next(L for L in R.check(tr, e, rng=np.random.default_rng([6, 57]), cap=cap)["laws"] if L["q"] == 0)
    assert law["fails"] == 0
    if cap is None:
        assert law["verdict"] == "pass" and law["float"] > 0
    else:
        assert law["verdict"] == "undecided" and law["undecided"].get(R.VALUE + ": cap", 0) > 0


def test_a_law_past_its_step_budget_is_undecided():
    """With a budget of 50 steps the logistic law's value check (a quadrature) runs out: the points that follow are
    not decided (cap), and the law does not pass; without a budget it passes."""
    tr = _rate1([(Fr(1), Fr(0), ("T", 1, None, [])), (Fr(2), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    assert R.check(tr, rng=np.random.default_rng(2), cap=None)["verdict"] == "pass"
    law = R.check(tr, rng=np.random.default_rng(2), cap=50)["laws"][0]
    assert law["verdict"] == "undecided" and law["fails"] == 0
    assert sum(n for k, n in law["undecided"].items() if k.endswith("cap")) > 0


def test_the_matrix_exponential_counts_its_products_against_the_budget(monkeypatch):
    """paths.expm is mpmath.expm to the bit, with each matrix product counted (product_steps at its precision). One
    whose squarings alone exceed the steps left is not attempted (cap) and spends nothing."""
    A = mpmath.matrix([[0, 1], [-2, -3]]) * 7
    monkeypatch.setitem(P.STEPS, "left", None)
    assert P.expm(A) == mpmath.expm(A)
    monkeypatch.setitem(P.STEPS, "left", 10 ** 6)
    P.expm(A)
    assert 0 < 10 ** 6 - P.STEPS["left"] < 10 ** 4
    monkeypatch.setitem(P.STEPS, "left", 100)
    with pytest.raises(P.Undecided, match="cap"):
        P.expm(A * mpmath.mpf(2) ** 4000)
    assert P.STEPS["left"] == 100


@pytest.mark.parametrize("case", ["never reached", "reached before the blow-up"])
def test_a_time_formula_fails_only_where_the_solution_reaches_the_point(case):
    """Solved for t, the point's y is given. dy/dt = -q2 (y - q5)^3 from q3: the formula
    t = ((y - q5)^-2 - (q3 - q5)^-2) / (2 q2) is real also where y - q5 and q3 - q5 differ in sign, which the solution
    (never crossing y = q5) never reaches: no time is right there, and those points are counted apart (never
    reached); the law passes. dy/dt = y^2 from q3 blows up at 1/q3 and reaches every y > q3 before that: the formula
    t = 1/q3 - 1/y shifted by 1/q3 where y > 2 q3 (a step that the rate law and the start do not see) puts those
    points past the blow-up, and they fail, since the solution reaches them at another time."""
    if case == "never reached":
        tr = _rate1([(Fr(3), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))], r=("T", 1, None, [(("q", 5), Fr(1))]),
                    role="independent")
        law = R.check(tr, rng=np.random.default_rng(1))["laws"][0]
        assert law["verdict"] == "pass" and law["past"].get(R.NEVER_REACHED, 0) > 0
        assert law["checks"]["integrated value"][0] > 0
    else:
        tr = _rate1([(Fr(2), Fr(0), ("T", 1, None, []))], role="independent")
        assert R.check(tr, rng=np.random.default_rng(1))["verdict"] == "pass"
        x = X.Q(0) - X.number(2) * X.Q(3)
        s = (x + X.F("abs", x)) / (X.number(2) * X.F("abs", x))
        ctx = _replaced(tr, 1, lambda f: X.E(("+", (f.n, (s * X.Q(3) ** -1).n))))
        law = R.check(tr, rng=np.random.default_rng(1), ctx=ctx)["laws"][0]
        assert law["verdict"] == "fail" and law["checks"]["integrated value"][1] > 0
        assert law["checks"]["rate law"][1] == 0 and law["checks"]["initial value"][1] == 0


def test_a_root_many_orders_below_its_bracket_is_found_in_few_steps():
    """f(u) = u - 2^-900 between 2^-1000 and 2^1000: the root is isolated exactly and refined by bisection on the
    exact sign; a bracket that spans many orders is split near its geometric mean, so the root is reached in a few
    hundred steps (halving it would take about 1,900), each on short integers."""
    one = mpmath.mpf(1)
    with mpmath.workdps(50):
        side = P.Side({Fr(0): -mpmath.ldexp(one, -900), Fr(1): one}, Fr(-1), False)
        P.STEPS["left"] = 10 ** 6
        try:
            (x, mu), = side.roots(mpmath.ldexp(one, -1000), mpmath.ldexp(one, 1000))
            used = 10 ** 6 - P.STEPS["left"]
        finally:
            P.STEPS["left"] = None
        assert mu == 1 and abs(x / mpmath.ldexp(one, -900) - 1) < mpmath.mpf(10) ** -45
        assert used < 400, used


def test_a_root_of_g_reverses_an_odd_law_and_may_switch_an_even_ones_branch():
    """dy/dt = u (1 - t) from u(0) = 1: g = 1 - t vanishes at t = 1, where the motion reverses, and ln u = t - t^2 / 2
    holds through it (u(2) = 1). (dy/dt)^2 = u^2 (1 - t)^2: dy/dt = +-u |1 - t| vanishes at t = 1, and past it the
    solution may keep its sign (u(2) = e) or switch (u(2) = 1), so no point past t = 1 is decided."""
    one, two, e = mpmath.mpf(1), mpmath.mpf(2), mpmath.e
    with mpmath.workdps(50):
        odd = P.Law1({Fr(1): one}, {Fr(0): one, Fr(1): -one}, Fr(1))
        assert abs(odd.check(one, 0, one, two, tol=1e-12)[1]) < 1e-40
        assert abs(odd.check(one, 0, e, two, tol=1e-12)[1]) > 0.1
        even = P.Law1({Fr(2): one}, {Fr(0): one, Fr(1): -two, Fr(2): one}, Fr(1, 2))
        assert abs(even.check(one, 0, mpmath.exp(mpmath.mpf(3) / 8), mpmath.mpf(1) / 2, tol=1e-12)[1]) < 1e-40
        for u in (e, one):
            with pytest.raises(P.Undecided, match="g root"):
                even.check(one, 0, u, two, tol=1e-12)


@pytest.mark.parametrize("r", [None, ("T", 1, None, [(("q", 4), Fr(1))])])
def test_a_value_below_the_magnitude_bound_is_evaluated_with_a_wider_bound(monkeypatch, r):
    """dy/dt = -q2 (y - r) from q3: the formula r + (q3 - r) exp(-q2 q1) has an intermediate below 2^-131071 where q2
    q1 exceeds about 90,852, while its value (about r) need not be. Such a point is evaluated once more with a bound 16
    times as wide, and holds there; it is neither skipped nor failed as a formula too large."""
    wider = []

    def counted(*a, **kw):
        wider.append(R._wider.__wrapped__(*a, **kw))
        return wider[-1]
    counted.__wrapped__ = R._wider
    monkeypatch.setattr(R, "_wider", counted)
    tr = _rate1([(Fr(1), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))], r=r)
    law = R.check(tr, rng=np.random.default_rng(1), extra_points=200)["laws"][0]
    assert law["verdict"] == "pass" and law["large"] == 0 and law["skipped"] == 0
    assert any(isinstance(res, list) and res for res in wider)


@pytest.mark.parametrize("law", ["balance", "order 1"])
@pytest.mark.parametrize("kind", ["times F", "plus F minus F"])
def test_a_formula_below_the_magnitude_bound_where_the_law_has_a_solution_is_undecided(law, kind):
    """F = exp(-10^10 (x + |x|)), x = q1 - CUT, is 1 before CUT and below 2^-131071 after it, even for a bound 16
    times as wide, where the law's solution (a balance's q1 + q2; dy/dt = -q2's from q3) is a moderate number. The
    formula times F is wrong there, the formula plus F minus F right, and neither can be told without F's digits: those
    points are not decided (small). The law does not pass, and does not fail by a formula too large."""
    x = X.Q(1) - X.number(CUT)
    F = X.F("exp", X.number(-10 ** 10) * (x + X.F("abs", x)))
    if law == "balance":
        tr = _law([("T", -1, None, [(("q", 0), Fr(1))]), ("T", 1, None, [(("q", 1), Fr(1))]),
                   ("T", 1, None, [(("q", 2), Fr(1))])])
    else:
        tr = _rate1([(Fr(0), Fr(0), ("T", -1, None, [(("q", 2), Fr(1))]))])
    if kind == "times F":
        ctx = _replaced(tr, 0, lambda f: X.E(("*", (f.n, F.n))))
    else:
        ctx = _replaced(tr, 0, lambda f: X.E(("+", (f.n, F.n, ("*", (("n", Fr(-1)), F.n))))))
    out = R.check(tr, rng=np.random.default_rng(2), ctx=ctx)["laws"][0]
    assert out["verdict"] == "undecided" and out["fails"] == 0 and out["holds"] > 0
    assert set(out["undecided"]) == {"small"} and out["undecided"]["small"] > 0


@pytest.mark.parametrize("fixed", [True, False])
def test_a_point_outside_a_laws_sign_premise_is_counted_apart_not_checked(monkeypatch, fixed):
    """A sign premise the derivation recorded for a law (derive.premises) bounds where the law makes its claim: a point
    where the premise is real and not positive is not checked for that law and is counted apart (`outside`), and a law
    with no point inside is unevaluated. A premise that is not real at a point leaves the point to the law's own
    evaluation. The control checks every point regardless of the premise."""
    if not fixed:
        monkeypatch.setattr(R, "_outside", lambda ctx, q, env: False)
    tr, e = D.sample(np.random.default_rng([41, 8]))[:2]      # one law, a balance

    def law0(premise):
        ctx = R.Context(tr, e)
        ctx.premises = {0: [premise]} if premise is not None else {}
        r = R.check(tr, e, rng=np.random.default_rng([6, 8]), ctx=ctx)
        return next(L for L in r["laws"] if L["q"] == 0)
    free = law0(None)
    assert free["verdict"] == "pass" and free["outside"] == 0
    half = law0(X.Q(R.Context(tr, e).leaves[0]) - X.number(1))      # a leaf above 1: about half the points
    never = law0(X.number(-1))
    unreal = law0(X.number(-1) ** Fr(1, 2))
    assert unreal["verdict"] == "pass" and unreal["outside"] == 0 and unreal["points"] == free["points"]
    if fixed:
        assert half["verdict"] == "pass" and half["outside"] > 0 and half["points"] >= 16
        assert never["verdict"] == "unevaluated" and never["points"] == 0 and never["outside"] > 0
    else:
        assert never["verdict"] == "pass" and never["outside"] == 0


# ---------------------------------------------------------------- a fail at an obstacle within the literals' reach
SATURATED_LITERAL = 72.44031822877149   # (c / 2)^2 for c = 17.022375654270057, folded to a float (2.2e-18 relative)


def _saturated_tanh(literal):
    """dy/dt = -(y^2 + c q2 y + q5) from the centre of the tanh band (a phase start), c = 17.022375654270057 fitted,
    solved for y: y = s tanh(s t) - c q2 / 2 with s = sqrt((c / 2)^2 q2^2 - q5), (c / 2)^2 folded to a float. At q2 =
    13500/11, q5 = 5000/27, t = 1000/3, s t is about 3.5e6: the solution sits on its upper equilibrium, -0.00886, to
    within exp(-7e6), and the formula's value there, s - c q2 / 2 with s near 10,439, cancels the literal's rounding
    up to 1.15e-14 (1.3e-12 relative): just past TOL, beyond the equilibrium the solution never crosses. literal
    replaces the folded float (one float lower: rounding the other way, inside the equilibrium; off by 1e-9: a wrong
    formula). The point's settled checks."""
    d = {"y": ("q", 3), "t": ("q", 4), "p": Fr(1), "r": None, "param": None, "regime": "real", "tanh": True,
         "phase": True, "y0": None, "t0": None,
         "terms": [(Fr(1), Fr(0), ("T", -1, ("c", "fit", 17.022375654270057), [(("q", 2), Fr(1))])),
                   (Fr(0), Fr(0), ("T", -1, None, [(("q", 5), Fr(1))])), (Fr(2), Fr(0), ("T", -1, None, []))]}
    ctx = R.Context(("R1", ("q", 3), "dependent", d))

    def swap(n):
        if isinstance(n, tuple):
            if len(n) == 2 and n[0] == "n" and isinstance(n[1], float) and n[1] == SATURATED_LITERAL:
                return ("n", literal)
            return tuple(swap(m) for m in n)
        return n
    assert SATURATED_LITERAL in {m[1] for m in X.walk(ctx.sol[3].n) if m[0] == "n"}
    ctx.sol[3] = ctx.e = X.E(swap(ctx.sol[3].n))
    leaves = {1: Fr(1, 5750), 2: Fr(13500, 11), 4: Fr(1000, 3), 5: Fr(5000, 27)}
    return R._settle(lambda: R._point(ctx, leaves, only={3})[3])


@pytest.mark.parametrize("literal,decided", [
    (SATURATED_LITERAL, False), (math.nextafter(SATURATED_LITERAL, 0), False),
    (SATURATED_LITERAL * (1 + 1e-9), True), (SATURATED_LITERAL * (1 - 1e-9), True)])
def test_a_miss_at_an_equilibrium_within_a_literal_s_reach_is_not_decided(no_float_cap, literal, decided):
    """The folded literal's rounding puts the formula's value beyond the equilibrium (as drawn) or, one float lower,
    inside it, by more than TOL; no float floor measures either (beyond: a state never reached; inside: the residual in
    time is flat in the state). One literal's move by FLOAT_EPS takes the value across the equilibrium, so the point is
    not decided (float). A literal off by 1e-9 puts the value 5e-6 off the equilibrium, which no move crosses: the
    point fails, on either side."""
    value = [c for c in _saturated_tanh(literal) if c[0].startswith(R.VALUE)]
    assert len(value) == 1
    if decided:
        assert len(value[0]) > 2 and not R._ok(value[0]), value
    else:
        assert value[0] == (R.VALUE, "float"), value


def _blowup_point():
    """dy/dt = -u - pi q13 q8 / q27 u^2 with u = y - q18, from y(q29) = q28, solved for its time q11. At these values
    (one point of a seeded draw, exact) the coefficient is about 3e49 and the solution leaves u0 = -2,889 for a blow-up
    within about 1e-53 of the start's time: the point's time (state -1.7e14) is the start's to 49 digits, and with its
    path integrals at PATH_DPS the check compared the blow-up time and the point's as equal, and read the point as
    past the blow-up."""
    data = json.loads((Path(__file__).parent / "data" / "replay_blowup_point.json").read_text())
    d = {"y": ("q", 26), "t": ("q", 11), "p": Fr(1), "r": ("T", 1, None, [(("q", 18), Fr(1))]), "param": None,
         "regime": "complex", "tanh": True, "phase": False, "y0": ("q", 28), "t0": ("q", 29),
         "terms": [(Fr(1), Fr(0), ("T", -1, None, [])),
                   (Fr(2), Fr(0), ("T", -1, ("c", "pi", (Fr(1), Fr(1))),
                                   [(("q", 13), Fr(1)), (("q", 8), Fr(1)), (("q", 27), Fr(-1))]))]}
    return ("R1", ("q", 11), "independent", d), {int(k): Fr(v) for k, v in data["leaves"].items()}


@pytest.mark.parametrize("offset", [None, Fr(2), 1 + Fr(1, 10 ** 6)])
def test_a_time_within_the_path_digits_of_a_blow_up_is_read_at_the_ladder_s_digits(no_float_cap, offset):
    """The formula's time holds once its path integrals have the ladder's digits (160 suffice). A formula whose time
    lies twice as far from the start (past the blow-up), or 1e-6 farther, still fails."""
    tr, leaves = _blowup_point()
    ctx = R.Context(tr)
    if offset is not None:
        ctx.sol[11] = ctx.e = X.Q(29) + X.number(offset) * (ctx.sol[11] - X.Q(29))
    res = R._settle(lambda: R._point(ctx, leaves, only={11})[11], precisions=(R.DPS, 160))
    value = [c for c in res if c[0].startswith(R.VALUE)]
    assert len(value) == 1 and len(value[0]) > 2, value
    assert R._ok(value[0]) == (offset is None), value


def test_a_deep_rung_that_spends_its_budget_leaves_the_law_s_budget(no_float_cap, monkeypatch):
    """The deep path rungs run on a step budget of their own (ctx.deep_budget): a rung that spends all of it leaves the
    miss as it was and the law's budget unchanged, so the point's float floor and the law's later points are still
    decided. Charged to the law's budget, a spent rung left the point and every later point of the law at CAP, and a
    law that fails undecided."""
    tr, leaves = _blowup_point()
    ctx = R.Context(tr)
    ctx.sol[11] = ctx.e = X.Q(29) + X.number(Fr(2)) * (ctx.sol[11] - X.Q(29))   # past the blow-up: misses at every rung
    ctx.budget, ctx.deep_budget = {11: 10 ** 9}, {11: 10 ** 9}
    within = R._evaluate_within

    def spending(ctx, q, n, env):
        if R.PATH["deep"] is not None:
            P.tick(10 ** 9 + 1)                                # the rung spends its whole budget
        return within(ctx, q, n, env)
    monkeypatch.setattr(R, "_evaluate_within", spending)
    res = R._settle(lambda: R._point(ctx, leaves, only={11})[11], precisions=(R.DPS, 160))
    value = [c for c in res if c[0].startswith(R.VALUE)]
    assert len(value) == 1 and len(value[0]) > 2 and not R._ok(value[0]), value
    assert ctx.deep_budget[11] < 0 <= ctx.budget[11]
    assert R._point(ctx, leaves, only={11})[11] != R.CAP                 # a later point is still checked


def test_deeper_path_digits_replace_a_miss_only_where_they_decide_it():
    """A deeper evaluation that misses again or runs out of the step budget leaves the miss as it was (so the budget
    cannot turn a fail into an open point); one that holds, or puts the point past the solution's end (counted apart),
    replaces it."""
    one = mpmath.mpf(1)
    miss = [("rate law", 0 * one, one), (R.VALUE, one, one)]
    for deep in ([("rate law", 0 * one, one), (R.VALUE, R.CAP)], [("rate law", 0 * one, one), (R.VALUE, one, one)],
                 [("rate law", 0 * one, one)]):
        assert R._deep_path(lambda: deep, miss, (R.DPS, 160)) == miss
    held = [("rate law", 0 * one, one), (R.VALUE, 0 * one, one)]
    past = [("rate law", 0 * one, one), (R.VALUE + " past blow-up", one, one)]
    for deep in (held, past):
        assert R._deep_path(lambda: deep, miss, (R.DPS, 160)) == deep
    assert R._deep_path(lambda: held, miss, (R.PATH_DPS,)) == miss       # no rung above PATH_DPS: nothing to add


def _old_beyond(b, e):
    return abs(e) * abs(mpmath.log(abs(b), 2)) > R.MAG_MAX


def test_the_power_bound_is_decided_as_the_logarithm_decides_it():
    """_pow's magnitude bound |e| * |log2 |b|| > MAG_MAX, read from b's binary exponent where that settles it: the
    same decision as the logarithm at the working precision, at exact powers of two and just either side of the bound,
    for large and small b and exponents of either sign."""
    cases = 0
    with mpmath.workdps(60):
        for e in (Fr(1, 2), Fr(1), Fr(2), Fr(3), Fr(1, 3), Fr(-1, 2), Fr(-2), Fr(15, 2)):
            ev = mpmath.mpf(e.numerator) / e.denominator
            edge = mpmath.mpf(R.MAG_MAX) / abs(ev)                    # |log2 |b|| at the bound
            for sign in (1, -1):                                       # b above 1 and below 1
                for shift in (-2, -1, 0, 1, 2):
                    for rel in (0, mpmath.mpf(2) ** -50, -mpmath.mpf(2) ** -50, mpmath.mpf(2) ** -150, mpmath.mpf(1) / 3):
                        b = mpmath.power(2, sign * (mpmath.floor(edge) + shift)) * (1 + rel)
                        for x in (b, -b):
                            assert R._beyond(x, ev) == _old_beyond(x, ev), (e, sign, shift, rel)
                            cases += 1
            for b in (mpmath.mpf(1), mpmath.mpf(2), mpmath.mpf(0.5), mpmath.mpf(3), mpmath.mpf(10) ** 30):
                assert R._beyond(b, ev) == _old_beyond(b, ev)
    assert cases == 8 * 2 * 5 * 5 * 2


def test_a_power_at_many_digits_needs_no_logarithm(monkeypatch):
    """At 16,000 digits a logarithm costs milliseconds, and a precision ladder evaluates every power of a formula: the
    bound is read from the exponent. A square root of 3^5000 (2^7925, far from the bound) takes none; a square of
    2^(MAG_MAX / 2 + 1/2), whose bound lies inside its binade, takes the logarithm, which decides it as before."""
    calls = []
    log = mpmath.log

    def counted(*a, **k):
        calls.append(a)
        return log(*a, **k)
    with mpmath.workdps(16000):
        b = mpmath.mpf(3) ** 5000
        monkeypatch.setattr(R.mpmath, "log", counted)
        assert abs(R._pow(b, mpmath.mpf(1) / 2) / mpmath.sqrt(b) - 1) < mpmath.mpf(10) ** -15990
        assert not calls
        near = mpmath.power(2, mpmath.mpf(R.MAG_MAX) / 2 + mpmath.mpf(1) / 2)
        with pytest.raises(R.TooLarge):
            R._pow(near, mpmath.mpf(2))
        assert len(calls) == 1
