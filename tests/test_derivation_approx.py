"""Approximation step of the derivation prior: the small-angle series, the criterion on the realized rows (the realizer
and the replay share one definition), and negative controls that must be refused: rows whose theta line passes a
pole, a wrong series coefficient, a parent that cannot be checked. A draw is refused when any realized row misses the
criterion."""
import os
from fractions import Fraction as Fr

import mpmath
import numpy as np
import pytest
import yaml
from simplipy.utils import codify

from symbolic_data.derivation import approx as A
from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import replay as R
from symbolic_data.derivation_prior import DerivationCatalog
from symbolic_data.generative import GeneratedEntry, GenerativeCatalog
from symbolic_data.source import ProblemSource

TH = ("q", 2)
MISSES = "approximation misses its parent on the realized rows"
UNCHECKABLE = "approximation: parent not checkable on the rows"


def _atom(fn, th):
    return (("f", fn, 1, ("T", 1, None, [(th, Fr(1))])), Fr(1))


def _small_angle(fn="sin", order=1, bound=0.1):
    """q0 = q1 f(q2), the step replacing f(q2) by its series."""
    parent = ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(1))]),
                                           ("T", 1, None, [(("q", 1), Fr(1)), _atom(fn, TH)])])
    return ("APPROX", ("q", 0), "subject", parent,
            {"angle": TH, "fn": fn, "term": 1, "bound": bound, "rtol": 0.01, "order": order})


def _pole():
    """q0 (q3 - q2 sin q4) = q1, so q0 = q1 / (q3 - q2 sin q4), the step taking sin q4 -> q4: both formulas have a pole
    where q3 / q2 is (about) q4."""
    th = ("q", 4)
    parent = ("BAL", ("q", 0), "subject", [
        ("T", -1, None, [(("q", 1), Fr(1))]), ("T", 1, None, [(("q", 0), Fr(1)), (("q", 3), Fr(1))]),
        ("T", -1, None, [(("q", 0), Fr(1)), (("q", 2), Fr(1)), _atom("sin", th)])])
    return ("APPROX", ("q", 0), "subject", parent,
            {"angle": th, "fn": "sin", "term": 2, "bound": 0.1, "rtol": 0.01, "order": 1})


def _formulas(tr):
    return D.execute(tr), D.execute(D.map_approx(tr, lambda n: n[3]))


def _rows(n, half, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([np.zeros(n), 10 ** rng.uniform(-2, 2, n), rng.uniform(-half, half, n)], 1)


def _float(e):
    return lambda rows: A.evaluate(e.n, {q: rows[:, q] for q in range(rows.shape[1])})


# ---------------------------------------------------------------- the series and the generator's check
@pytest.mark.parametrize("fn, order, series", [
    ("sin", 1, lambda t: t), ("sin", 2, lambda t: t - t ** 3 / 6),
    ("tan", 1, lambda t: t), ("tan", 2, lambda t: t + t ** 3 / 3),
    ("cos", 1, lambda t: 1 - t ** 2 / 2), ("cos", 2, lambda t: 1 - t ** 2 / 2 + t ** 4 / 24)])
def test_the_step_replaces_the_atom_by_its_series(fn, order, series):
    e, parent = _formulas(_small_angle(fn, order))
    q1, t = np.array([0.3, 2.0, 7.0]), np.array([-0.08, 0.01, 0.09])
    env = {1: q1, 2: t}
    assert np.allclose(A.evaluate(e.n, env), q1 * series(t), rtol=1e-13)
    assert np.allclose(A.evaluate(parent.n, env), q1 * getattr(np, fn)(t), rtol=1e-13)


@pytest.mark.parametrize("fn, order, bound, verdict", [
    ("sin", 1, 0.1, "holds"), ("sin", 1, 0.5, "misses"), ("sin", 2, 0.5, "holds"),
    ("tan", 1, 0.1, "holds"), ("tan", 1, 0.5, "misses"),
    ("cos", 1, 0.5, "holds"), ("cos", 1, 1.0, "misses"), ("cos", 2, 1.0, "holds")])
def test_the_check_holds_inside_its_regime_only(fn, order, bound, verdict):
    e, parent = _formulas(_small_angle(fn, order, bound))
    assert A.check(e, parent, TH[1], bound, 0.01, np.random.default_rng(0)) == verdict


# ---------------------------------------------------------------- the criterion on realized rows (the realizer)
def test_rows_inside_the_regime_hold_and_a_wider_box_misses_at_every_row():
    e, parent = _formulas(_small_angle())
    assert not A.line_misses(_float(e), _float(parent), _rows(60, 0.1), 2, 0.01).any()
    assert A.line_misses(_float(e), _float(parent), _rows(60, 0.5), 2, 0.01).all()


def test_a_wrong_series_coefficient_misses():
    e, parent = _formulas(_small_angle())
    wrong = lambda rows: 1.05 * _float(e)(rows)                      # noqa: E731
    assert A.line_misses(wrong, _float(parent), _rows(60, 0.1), 2, 0.01).all()


def test_a_row_where_the_parent_is_not_real_misses():
    e, parent = _formulas(_small_angle())
    x = _rows(10, 0.1)

    def broken(rows):
        out = _float(parent)(rows)
        return np.where(rows[:, 1] == x[3, 1], np.nan, out)       # the parent undefined on row 3's line

    assert A.line_misses(_float(e), broken, x, 2, 0.01).tolist() == [k == 3 for k in range(10)]


def test_rows_whose_line_passes_a_pole_miss_and_rows_clear_of_it_do_not():
    e, parent = _formulas(_pole())
    rng = np.random.default_rng(3)

    def rows(ratio):
        q2 = 10 ** rng.uniform(-1, 1, 40)
        return np.stack([np.zeros(40), np.ones(40), q2, ratio * q2, rng.uniform(-0.1, 0.1, 40)], 1)

    inside, outside = rows(0.0501), rows(0.5)                       # sin q4 = q3/q2 near 0.05, or out of reach
    assert A.line_misses(_float(e), _float(parent), inside, 4, 0.01, interval=(-0.1, 0.1)).all()
    assert not A.line_misses(_float(e), _float(parent), outside, 4, 0.01, interval=(-0.1, 0.1)).any()


# ---------------------------------------------------------------- the replay: one definition with the realizer
def _replay(tr, x, rng=7):
    e = D.execute(tr)
    rows = {q: x[:, q] for q in range(1, x.shape[1])}
    return R.check(tr, e, rng=np.random.default_rng(rng), rows=rows)


def test_the_replay_checks_the_step_at_each_realized_row():
    inside, wide = _replay(_small_angle(), _rows(30, 0.1)), _replay(_small_angle(), _rows(30, 0.5))
    assert inside["verdict"] == "pass"
    assert inside["approximation"]["verdict"] == "pass" and inside["approximation"]["holds"] == 30
    assert wide["verdict"] == "fail"
    assert wide["approximation"]["verdict"] == "fail" and wide["approximation"]["fails"] == 30
    assert all(L["verdict"] == "pass" for L in wide["laws"])          # the laws hold; only the step misses


def test_the_replay_and_the_realizer_agree_row_by_row():
    tr = _pole()
    e, parent = _formulas(tr)
    rng = np.random.default_rng(5)
    q2 = 10 ** rng.uniform(-1, 1, 80)
    x = np.stack([np.zeros(80), np.ones(80), q2, rng.uniform(-0.12, 0.12, 80) * q2, rng.uniform(-0.1, 0.1, 80)], 1)
    float_misses = A.line_misses(_float(e), _float(parent), x, 4, 0.01)
    ctx = R.Context(tr, e)
    ctx.interval = (Fr(float(x[:, 4].min())), Fr(float(x[:, 4].max())))
    exact_misses = []
    for row in x:
        with mpmath.workdps(R.DPS):
            res = R._approximation_at(ctx, {q: Fr(float(row[q])) for q in (1, 2, 3, 4)})
        exact_misses.append(isinstance(res, list) and not R._ok(res[0]))
    assert 0 < float_misses.sum() < 80                                 # some rows' lines pass a pole, some do not
    assert float_misses.tolist() == exact_misses


def test_the_replay_without_rows_checks_the_regime():
    tr = _small_angle()
    r = R.check(tr, D.execute(tr), rng=np.random.default_rng(2))
    assert r["verdict"] == "pass" and r["approximation"]["holds"] >= 16


def test_the_replay_catches_a_wrong_series_coefficient(monkeypatch):
    """The produced relation and the formula agree (the laws hold), but the series is 5 % off: the step must fail,
    with rows and without."""
    monkeypatch.setitem(A.SERIES, "sin", {1: [(Fr(21, 20), 1)], 2: A.SERIES["sin"][2]})
    tr = _small_angle()
    for r in (R.check(tr, D.execute(tr), rng=np.random.default_rng(2)), _replay(tr, _rows(30, 0.1))):
        assert r["verdict"] == "fail" and r["approximation"]["verdict"] == "fail"
        assert all(L["verdict"] == "pass" for L in r["laws"]) and r["composition"]["verdict"] == "pass"


# ---------------------------------------------------------------- the catalog: refused draws, counted, not retried
def _config(**derivation):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["variables"] = [f"x{i}" for i in range(1, 25)]
    cfg["sample_strategy"] = {**cfg["sample_strategy"], "max_length": 1024}
    cfg["derivation"] = derivation
    return cfg


@pytest.fixture(scope="module")
def stepped():
    """A catalog whose draws all carry an angle premise with the step, and its first draw with an approximation."""
    catalog = DerivationCatalog.from_config(_config(weights={"angle": 1.0, "approx": 1.0}))
    rng = np.random.default_rng(11)
    for _ in range(40):
        skeleton, code, constants = catalog.sample_skeleton(new=True, rng=rng)
        record = catalog.skeleton_approximation(skeleton)
        if record is not None and record[2] is not None:
            entry = GeneratedEntry(skeleton=skeleton, code=code, constants=list(constants),
                                   variables=list(catalog.variables), regimes=catalog.skeleton_regimes(skeleton),
                                   approximation=record)
            return catalog, entry
    raise AssertionError("no draw with an approximation step in 40")


def _realize_problem(catalog, entry, monkeypatch, batch_trials=False):
    """The problem the source makes of the entry, and the calls in order: "realize" per realization trial (a trial
    that finds no valid rows is retried, as for any entry), "check" per realized row set."""
    calls = []
    realize, check = catalog.realize, catalog.check_realized
    monkeypatch.setattr(catalog, "realize", lambda *a, **k: calls.append("realize") or realize(*a, **k))
    monkeypatch.setattr(catalog, "check_realized", lambda *a, **k: calls.append("check") or check(*a, **k))
    source = ProblemSource({"catalog": catalog, "sampling": {"n_support": 64, "n_validation": 0, "noise": 0.0,
                                                             "batch_trials": batch_trials}})
    return source._realize_problem(catalog, entry, 64, 0, source._get_engine(), np.random.default_rng(4)), calls


def test_a_draw_with_a_step_carries_its_parent_and_regime(stepped):
    catalog, entry = stepped
    column, rtol, parent = entry.approximation
    assert rtol == 0.01 and parent is not None
    assert entry.regimes == ((column, 0.1),)
    assert catalog.skeleton_approximation(("x1",)) is None             # a skeleton it did not draw


def test_rows_drawn_in_the_regime_are_accepted(stepped, monkeypatch):
    catalog, entry = stepped
    catalog.realization_refused.clear()
    problem, _ = _realize_problem(catalog, entry, monkeypatch)
    assert not problem.is_placeholder and not catalog.realization_refused
    assert np.abs(problem.x_support[:, entry.approximation[0]]).max() <= 0.1


@pytest.mark.parametrize("batch_trials", [False, True])
def test_a_wrong_parent_refuses_the_draw_once_without_retry(stepped, monkeypatch, batch_trials):
    catalog, entry = stepped
    column, rtol, _ = entry.approximation
    infix = catalog.simplipy_engine.prefix_to_infix(
        catalog.simplipy_engine.operators_to_realizations(list(entry.skeleton)), realization=True)
    wrong = GeneratedEntry(skeleton=entry.skeleton, code=entry.code, constants=entry.constants,
                           variables=entry.variables, regimes=entry.regimes,
                           approximation=(column, rtol, codify(f"1.05*({infix})", catalog.variables)))
    catalog.realization_refused.clear()
    problem, calls = _realize_problem(catalog, wrong, monkeypatch, batch_trials)
    assert problem.is_placeholder and problem.placeholder_reason == MISSES
    assert calls.count("check") == 1 and calls[-1] == "check"          # the first rows refuse it: no further trial
    assert catalog.realization_refused == {MISSES: 1}


def test_the_check_covers_every_row_of_the_problem(stepped, monkeypatch):
    """Validation rows come from the same realization as the support rows, so the check sees them all: a problem has
    no row drawn from the box after the check."""
    catalog, entry = stepped
    seen = []
    check = catalog.check_realized
    monkeypatch.setattr(catalog, "check_realized", lambda e, x, y: seen.append(x.copy()) or check(e, x, y))
    source = ProblemSource({"catalog": catalog, "sampling": {"n_support": 48, "n_validation": 16, "noise": 0.0}})
    problem = source._realize_problem(catalog, entry, 48, 16, source._get_engine(), np.random.default_rng(4))
    assert not problem.is_placeholder and len(seen) == 1
    rows = np.concatenate([problem.x_support, problem.x_validation])
    assert rows.shape == seen[0].shape
    assert {tuple(r) for r in rows.tolist()} == {tuple(r) for r in seen[0].astype(rows.dtype).tolist()}


def test_a_parent_that_cannot_be_checked_refuses_the_draw(stepped, monkeypatch):
    catalog, entry = stepped
    lost = GeneratedEntry(skeleton=entry.skeleton, code=entry.code, constants=entry.constants,
                          variables=entry.variables, regimes=entry.regimes,
                          approximation=entry.approximation[:2] + (None,))
    catalog.realization_refused.clear()
    problem, calls = _realize_problem(catalog, lost, monkeypatch)
    assert problem.is_placeholder and problem.placeholder_reason == UNCHECKABLE
    assert calls.count("check") == 1 and calls[-1] == "check"
    assert catalog.realization_refused == {UNCHECKABLE: 1}


FIT = {"angle": 1.0, "approx": 1.0, "coef": {"none": 0.0, "exact": 0.0, "pi": 0.0, "fit": 1.0}}


@pytest.fixture(scope="module")
def fitted_step():
    """A generator draw whose stepped term (the term holding the approximated atom) carries a fitted coefficient, with
    a checkable parent; and a catalog drawing with the same weights."""
    for seed in range(60):
        try:
            draw = D.sample(np.random.default_rng(seed), n_names=24, **FIT)
        except Exception:  # noqa: BLE001 -- a refused draw: try the next seed
            continue
        nodes = D.approx_nodes(draw[0])
        record = D.approximation(draw[0], draw[1], draw[3])
        if nodes and record is not None and record["parent"] is not None:
            coef = nodes[0][3][3][nodes[0][4]["term"]][2]
            if isinstance(coef, tuple) and coef[1] == "fit":
                return DerivationCatalog.from_config(_config(weights=FIT)), draw, coef[2]
    raise AssertionError("no draw in 60 with a fitted coefficient on the stepped term")


def _entry_of(catalog, draw, monkeypatch):
    """The catalog's entry for the given generator draw."""
    monkeypatch.setattr(D, "sample", lambda rng, *a, **k: draw)
    skeleton, code, constants = catalog.sample_skeleton(new=True, rng=np.random.default_rng(0))
    return GeneratedEntry(skeleton=skeleton, code=code, constants=list(constants), variables=list(catalog.variables),
                          regimes=catalog.skeleton_regimes(skeleton), approximation=catalog.skeleton_approximation(skeleton))


def test_a_stepped_term_with_a_fitted_coefficient_is_accepted_in_its_regime(fitted_step, monkeypatch):
    """The fitted coefficient stays a literal in the code (no constant slot), so the check evaluates the formula on
    the data columns alone, and rows in the regime are accepted."""
    catalog, draw, value = fitted_step
    entry = _entry_of(catalog, draw, monkeypatch)
    assert entry.approximation is not None and entry.approximation[2] is not None
    assert entry.constants == []
    catalog.realization_refused.clear()
    problem, calls = _realize_problem(catalog, entry, monkeypatch)
    assert "check" in calls
    assert not problem.is_placeholder and not catalog.realization_refused
    column, bound = entry.regimes[0]
    assert np.abs(problem.x_support[:, column]).max() <= bound


def test_the_check_raises_when_it_would_evaluate_another_function_than_the_rows(fitted_step, monkeypatch):
    """Negative controls of the self-check: a y the formula does not give, and a formula with a constant slot (called
    on the data columns alone it cannot be evaluated), raise; neither is counted as a cause."""
    catalog, draw, _ = fitted_step
    entry = _entry_of(catalog, draw, monkeypatch)
    rows = []
    check = catalog.check_realized
    monkeypatch.setattr(catalog, "check_realized", lambda e, x, y: rows.append((x, y)) or check(e, x, y))
    _realize_problem(catalog, entry, monkeypatch)
    monkeypatch.setattr(catalog, "check_realized", check)
    x, y = rows[0]
    catalog.realization_refused.clear()
    check(entry, x, y)                                                  # the rows' own y: no error, no cause
    with pytest.raises(RuntimeError, match="does not evaluate the function"):
        catalog.check_realized(entry, x, y * (1 + 1e-6))
    infix = catalog.simplipy_engine.prefix_to_infix(
        catalog.simplipy_engine.operators_to_realizations(list(entry.skeleton)), realization=True)
    slotted = GeneratedEntry(skeleton=entry.skeleton, code=codify(f"C_0*({infix})", catalog.variables + ["C_0"]),
                             constants=["C_0"], variables=entry.variables, regimes=entry.regimes,
                             approximation=entry.approximation)
    with pytest.raises(RuntimeError, match="does not evaluate the function"):
        catalog.check_realized(slotted, x, y)
    assert not catalog.realization_refused


def test_a_pool_with_approximations_is_not_saved(stepped, tmp_path):
    catalog, entry = stepped
    catalog.__dict__["stored_approximations"] = {tuple(entry.skeleton): entry.approximation}
    try:
        with pytest.raises(ValueError, match="approximations"):
            catalog.save(str(tmp_path))
    finally:
        del catalog.__dict__["stored_approximations"]


def test_a_catalog_without_a_check_refuses_approximations():
    """The base catalog checks nothing for an entry without an approximation and refuses to pass one unchecked."""
    plain = GeneratedEntry(skeleton=("x1",), code=None, constants=[], variables=["x1"])
    stepped = GeneratedEntry(skeleton=("x1",), code=None, constants=[], variables=["x1"], approximation=(0, 0.01, None))
    GenerativeCatalog.check_realized(None, plain, np.zeros((1, 1)), np.zeros(1))
    with pytest.raises(NotImplementedError):
        GenerativeCatalog.check_realized(None, stepped, np.zeros((1, 1)), np.zeros(1))


def test_draws_without_the_premise_carry_no_regime_or_approximation():
    catalog = DerivationCatalog.from_config(_config())
    rng = np.random.default_rng(3)
    for _ in range(10):
        skeleton, _, _ = catalog.sample_skeleton(new=True, rng=rng)
        assert catalog.skeleton_regimes(skeleton) == () and catalog.skeleton_approximation(skeleton) is None
    assert catalog._support_for(()) is catalog.support_sampler        # their data: the catalog's own sampler


# ---------------------------------------------------------------- the premise's placement, its angle's sign, regimes
def test_a_premise_goes_to_a_balance_term_other_than_the_subject_or_is_refused_by_name():
    """balance() builds the subject and at least one more term (two_signs keeps them), so the term is drawn from at
    least one; a one-term balance, which balance() never builds, is refused by name rather than by numpy."""
    g = D.Gen(np.random.default_rng(0), angle=1.0)
    g.angle_pending = True
    with pytest.raises(AssertionError, match="needs a balance term other than the subject"):
        g.project(("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(1))])]))


def test_every_drawn_premise_is_placed_once_or_counted_as_not_placed():
    """With angle 1 every draw draws the premise; a derivation without a balance (a rate law alone) cannot place it,
    and that is counted per draw, so the placed share can be read off the counters. A premise not placed makes no
    angle quantity, so no formula carries an angle without its premise."""
    rng = np.random.default_rng(2)
    seen = {"angle premise": 0, "angle premise drawn, not placed": 0}
    for _ in range(60):
        try:
            D.sample(rng, angle=1.0, approx=0.0)
        except Exception:
            continue
        stats = D.LAST["gen"].approx_stats
        assert stats["angle premise"] + stats["angle premise drawn, not placed"] == 1, stats
        angles = [q for q, role in D.LAST["gen"].role.items() if role == "angle"]
        assert len(angles) == stats["angle premise"], (angles, stats)
        for key in seen:
            seen[key] += stats[key]
    assert all(seen.values()), seen


def _half_power_step(fn="tan"):
    """q0^(1/2) = q1^(1/2) f(q2), the step taking f(q2) -> q2: q0 = q1 q2^2, which inverts the even power under the
    premise q1^(1/2) q2 > 0. The angle q2 lies in [-0.1, 0.1], so that premise is not always true."""
    parent = ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(1, 2))]),
                                           ("T", 1, None, [(("q", 1), Fr(1, 2)), _atom(fn, TH)])])
    return ("APPROX", ("q", 0), "subject", parent,
            {"angle": TH, "fn": fn, "term": 1, "bound": 0.1, "rtol": 0.01, "order": 1})


def test_a_step_s_angle_is_taken_of_either_sign():
    """The angle's regime holds both signs, so the step's laws are built with the angle possibly negative: the even
    power's inversion records its premise (taking the angle positive dropped it), and the region test draws the angle
    inside its regime, where the premise holds at some points."""
    tr = _half_power_step()
    signed = set()
    D.execute(tr, signed_out=signed)
    assert TH[1] in signed
    P = D.premises(tr)
    assert any(TH[1] in X.symbols(p) for p in P.get(0, [])), P
    D.premised(tr)                                                     # not refused: the premise holds somewhere
    parent = D.map_approx(tr, lambda n: n[3])
    assert TH[1] not in D.step_angles(parent)                          # a plain draw's angle: drawn as any input


def _root_of_square_step():
    """q0^2 = q1 q2 sin(q2), the step taking sin(q2) -> q2: q0^2 = q1 q2^2, so q0 = q1^(1/2) |q2|. The root of the
    square keeps the abs because the angle q2 lies in [-0.1, 0.1]."""
    parent = ("BAL", ("q", 0), "subject", [("T", -1, None, [(("q", 0), Fr(2))]),
                                           ("T", 1, None, [(("q", 1), Fr(1)), (TH, Fr(1)), _atom("sin", TH)])])
    return ("APPROX", ("q", 0), "subject", parent,
            {"angle": TH, "fn": "sin", "term": 1, "bound": 0.1, "rtol": 0.01, "order": 1})


def test_the_replay_starts_a_step_s_laws_in_execute_s_sign_context():
    """The checker replays the trajectory law by law from the sign context execute starts in (start_signs): a step's
    angle may be negative. So it rebuilds q1^(1/2) |q2|, the draw's formula, rather than q1^(1/2) q2 with the abs
    dropped, which made it refuse the draw as 'the replayed execution differs from the draw's formula'."""
    tr = _root_of_square_step()
    e = D.execute(tr)
    assert "abs q2" in str(e), e
    ctx = R.Context(tr, e)
    assert ctx.e == e
    assert not X.SIGNED                                                # the replay leaves no sign context behind


def test_regime_columns_need_every_column_s_endpoints_in_one_call():
    """Regime endpoints are drawn where the box's endpoints come for all columns at once; a sampler that draws one
    parameter set for every column cannot tell the regime column apart and is refused by name."""
    from symbolic_data.generative import _RegimeEndpoints
    endpoints = _RegimeEndpoints(lambda size=1, rng=None: np.ones(size), ((1, 0.1),), 3)
    rng = np.random.default_rng(0)
    out = endpoints(size=(5, 3), rng=rng)                              # a box batch: rows of three endpoints
    assert out.shape == (5, 3) and np.all(out[:, [0, 2]] == 1) and np.all(np.abs(out[:, 1]) <= 0.1)
    assert endpoints(size=3, rng=rng).shape == (3,)                    # per_column_params
    with pytest.raises(ValueError, match="one endpoint per column"):
        endpoints(size=1, rng=rng)


def test_the_step_is_evaluated_only_where_the_sweep_counts_it(monkeypatch):
    """A point's evaluation for one law (another law's extra points, or a law's rung in _settle) does not evaluate the
    step's criterion, which the sweep counts at its full points only; a full point and the step's own rung do, once,
    with the same result; and the check's verdicts and step record are as they were."""
    tr = _small_angle()
    e = D.execute(tr)
    ctx = R.Context(tr, e)
    calls = []
    original = R._approximation

    def counted(c, env):
        calls.append(1)
        return original(c, env)
    monkeypatch.setattr(R, "_approximation", counted)
    leaves = {1: Fr(3, 2), 2: Fr(1, 20)}
    with mpmath.workdps(R.DPS):
        full = R._point(ctx, leaves)
        assert len(calls) == 1 and R.STEP in full
        assert R.STEP not in R._point(ctx, leaves, only={0}) and len(calls) == 1
        assert R._point(ctx, leaves, only={R.STEP})[R.STEP] == full[R.STEP] and len(calls) == 2
    calls.clear()
    r = R.check(tr, e, rng=np.random.default_rng(2))
    assert r["verdict"] == "pass" and r["approximation"]["verdict"] == "pass"
    assert len(calls) == r["approximation"]["points"]                 # one evaluation per counted point
