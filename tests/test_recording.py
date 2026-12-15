"""Finite-resolution recording (symbolic_data.recording): parser-exact rounding, the per-problem plan, the settings
hook in the support sampler, the readings / y stage in the source, and the `recorded` constant prior."""
import decimal

import numpy as np
import pytest

from symbolic_data.distributions import get_distribution
from symbolic_data.recording import (FULL, READING, SETTING, RecordingPlan, RecordingSpec, Resolution, apply_settings,
                                     decimal_exponent, round_decimals, round_significant)

_CTX = decimal.Context(prec=2000, Emin=-9999, Emax=9999)


def _values(rng, n=3000):
    wide = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-320, 308, n)
    wide = np.where(np.isfinite(wide), wide, 1.0)
    ordinary = rng.standard_cauchy(n) * 10.0 ** rng.integers(-6, 7, n)
    near_pow10 = 10.0 ** rng.integers(-30, 30, n) * rng.choice([1.0, 0.99999999999, 1.0000000000001, 9.95], n)
    edge = [0.0, -0.0, 5e-324, -2.5e-310, 1e22, 1e23, 0.15, 2.5, 123456789.0]
    return np.concatenate([wide, ordinary, near_pow10, edge])


def _parser_exact(v_in: float, v_out: float, grid_e: int) -> bool:
    """v_out is the double of a decimal on the grid 10**grid_e, within one step of v_in (or v_in unchanged when the
    grid is finer than its spacing)."""
    if v_out == v_in:
        return True
    d = _CTX.quantize(decimal.Decimal(float(v_out)), decimal.Decimal(1).scaleb(grid_e))
    step = decimal.Decimal(1).scaleb(grid_e)
    return float(d) == v_out and abs(_CTX.subtract(d, decimal.Decimal(float(v_in)))) <= step


def test_decimal_exponent_is_exact():
    x = _values(np.random.default_rng(0))
    e = decimal_exponent(x)
    for xi, ei in zip(x, e):
        if xi != 0:
            assert decimal.Decimal(float(xi)).adjusted() == ei, xi
    assert decimal_exponent(np.array([0.0, np.inf, np.nan])).tolist() == [0, 0, 0]


@pytest.mark.parametrize("k", [1, 2, 8])
def test_round_significant_is_parser_exact(k):
    x = _values(np.random.default_rng(k))
    r = round_significant(x, k)
    e = decimal_exponent(x)
    for xi, ri, ei in zip(x, r, e):
        if np.isfinite(ri):
            assert _parser_exact(float(xi), float(ri), int(ei) - (k - 1)), (xi, ri)
    # Away from decimal ties it is the same value Python's own format-and-parse gives.
    ordinary = np.random.default_rng(9).standard_cauchy(2000)
    ref = np.array([float(f"{v:.{k - 1}e}") for v in ordinary])
    assert np.mean(round_significant(ordinary, k) == ref) > 0.999


@pytest.mark.parametrize("d", [-3, 0, 2, 6, 30])
def test_round_decimals_is_parser_exact(d):
    x = _values(np.random.default_rng(100 + d))
    r = round_decimals(x, d)
    for xi, ri in zip(x, r):
        if np.isfinite(ri):
            assert _parser_exact(float(xi), float(ri), -d), (xi, ri)


def test_rounding_edges():
    # non-finite values pass through, zeros keep their sign, a grid finer than the spacing changes nothing
    x = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 1e17 + 2.0])
    r = round_decimals(x, 6)
    assert np.isnan(r[0]) and r[1] == np.inf and r[2] == -np.inf
    assert r[3] == 0.0 and np.signbit(r[4]) and r[5] == x[5]
    assert round_significant(np.array([9.96]), 2)[0] == 10.0
    assert round_significant(np.array([0.000123456]), 3)[0] == float("0.000123")
    # the largest double rounded to one digit prints as 2e308: no double, read as infinity
    assert np.isinf(round_significant(np.array([1.7976931348623157e308]), 1)[0])
    with pytest.raises(ValueError):
        round_significant(np.array([1.0]), 0)


RECORDING = {"p_rounded": 0.5, "p_significant": 0.6, "digits": [2, 8], "relative_step": [1e-6, 1e-1],
             "p_setting": 0.5}


def test_spec_parse_and_draw_shares():
    spec = RecordingSpec.parse(RECORDING)
    assert spec == RecordingSpec(0.5, 0.6, (2, 8), (1e-6, 1e-1), 0.5)
    for bad in ({}, {k: v for k, v in RECORDING.items() if k != "p_setting"}, dict(RECORDING, p_round=0.5),
                dict(RECORDING, digits=[3, 2]), dict(RECORDING, digits=[2.5, 8]), dict(RECORDING, p_setting=1.5),
                dict(RECORDING, relative_step=[0.0, 0.1]), dict(RECORDING, digits=4)):
        with pytest.raises(ValueError):
            RecordingSpec.parse(bad)
    rng = np.random.default_rng(1)
    kinds, sig, digits, steps, y_rounded = [], 0, [], [], 0
    n = 3000
    for _ in range(n):
        plan = spec.draw(17, rng)
        for kind, res in plan.x:
            kinds.append(kind)
            if res is not None and res.kind == "significant":
                sig += 1
                digits.append(res.digits)
            elif res is not None:
                steps.append(res.relative_step)
        y_rounded += plan.y is not None
    kinds = np.array(kinds)
    assert abs(np.mean(kinds == FULL) - 0.5) < 0.01
    assert abs(np.mean(kinds == SETTING) - 0.25) < 0.01 and abs(np.mean(kinds == READING) - 0.25) < 0.01
    assert abs(sig / (sig + len(steps)) - 0.6) < 0.01
    assert set(digits) == set(range(2, 9))
    assert min(steps) >= 1e-6 and max(steps) <= 1e-1
    assert abs(np.mean(np.log10(steps)) - (-3.5)) < 0.05          # log-uniform on [1e-6, 1e-1]
    assert abs(y_rounded / n - 0.5) < 0.03


def test_apply_settings_one_grid_per_box():
    rng = np.random.default_rng(2)
    block = rng.uniform(-3.0, 7.0, (3, 32, 4))
    block[1, :, 1] = 5.0                                          # a column without spread in box 1
    block[2, :, 1] *= 1000.0                                       # a wider box
    settings = {0: Resolution("significant", digits=2), 1: Resolution("decimals", relative_step=0.01)}
    out, grids = apply_settings(block, settings, row_axis=1)
    assert grids[0] is None and grids[1].shape == (3, 1)
    assert np.array_equal(out[..., 2:], block[..., 2:])
    assert np.array_equal(out[1, :, 1], block[1, :, 1]) and np.isnan(grids[1][1, 0])
    assert grids[1][0, 0] == -1 and grids[1][2, 0] == 2           # 0.01 x ~10 -> 0.1; 0.01 x ~10000 -> 100
    assert np.allclose(out[0, :, 1] * 10, np.rint(out[0, :, 1] * 10))
    assert np.all([float(f"{v:.1e}") == v for v in out[..., 0].ravel()])


def _plan(x, y):
    return RecordingPlan(x=tuple(x), y=y)


def test_observe_readings_settings_and_y():
    rng = np.random.default_rng(3)
    xs, xv = rng.uniform(0, 10, (20, 3)), rng.uniform(0, 10, (5, 3))
    ys, yv = rng.normal(size=(20, 1)), rng.normal(size=(5, 1))
    dec = Resolution("decimals", relative_step=0.01)              # spread ~10 -> step 0.1
    plan = _plan([(READING, dec), (SETTING, Resolution("significant", digits=3)), (FULL, None)],
                 Resolution("significant", digits=2))
    # settings applied where x was drawn: the setting column is not rounded again
    xs_o, xv_o, ys_o, yv_o = plan.observe(xs, xv, None, None, ys, yv, settings_applied={1})
    assert np.allclose(np.concatenate([xs_o, xv_o])[:, 0] * 10, np.rint(np.concatenate([xs_o, xv_o])[:, 0] * 10))
    assert np.array_equal(xs_o[:, 1:], xs[:, 1:]) and np.array_equal(xs, xs)
    assert all(float(f"{v:.1e}") == v for v in np.concatenate([ys_o, yv_o]).ravel())
    assert ys_o.shape == ys.shape and yv_o.shape == yv.shape
    # a setting the law was not evaluated at is recorded at observation, like a reading
    xs_o2, _, _, _ = plan.observe(xs, xv, None, None, ys, yv, settings_applied=())
    assert all(float(f"{v:.2e}") == v for v in xs_o2[:, 1])
    # nothing to record in x: observed x stays None
    plan_y = _plan([(FULL, None)] * 3, Resolution("decimals", relative_step=0.001))
    out = plan_y.observe(xs, xv, None, None, ys, yv, settings_applied=())
    assert out[0] is None and out[1] is None
    # a rounded value beyond the float range rejects the draw
    big = np.full((20, 1), 1.7976931348623157e308)
    assert _plan([(FULL, None)] * 3, Resolution("significant", digits=1)).observe(
        xs, xv, None, None, big, big[:5], ()) is None


def test_recorded_constant_prior():
    dist = get_distribution({"name": "recorded", "kwargs": {"base": {"name": "cauchy", "kwargs": {}}}})
    draws = dist(size=20000, rng=np.random.default_rng(4))
    short = np.array([any(float(f"{v:.{k - 1}e}") == v for k in range(1, 9)) for v in draws])
    assert abs(np.mean(short) - 0.5) < 0.02                         # half recorded to <= 8 digits, half full
    one_digit = np.array([float(f"{v:.0e}") == v for v in draws])
    assert abs(np.mean(one_digit) - 0.5 / 8) < 0.01
    with pytest.raises(ValueError):
        get_distribution({"name": "recorded", "kwargs": {"base": {"name": "cauchy", "kwargs": {}}, "p_full": 2}})(
            size=1, rng=np.random.default_rng(0))


# --- wired into the pipeline -----------------------------------------------------------------------------------------

def _on_grid(col: np.ndarray, exponents) -> bool:
    """All values are multiples of 10**e for one of the given exponents (parser-exact, see _parser_exact)."""
    return any(np.array_equal(round_decimals(col, -e), col) for e in exponents)


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _test_catalog(engine, **overrides):
    from pathlib import Path

    import yaml

    from symbolic_data.generative import LampleChartonCatalog
    cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "test" / "catalog_train.yaml")
                         .read_text(encoding="utf-8"))
    catalog = LampleChartonCatalog(
        simplipy_engine=engine, sample_strategy={**cfg["sample_strategy"], "max_tries": 64, **overrides},
        literal_prior=cfg["literal_prior"], variables=cfg["variables"], support_sampler_config=cfg["support_sampler"],
        typed_slots=cfg["typed_slots"], operator_weights=cfg["operator_weights"], allow_nan=False, simplify=True,
        decontaminate=False)
    return catalog, cfg


@pytest.mark.parametrize("overrides", [{}, {"support_oversampling_max": 4}], ids=["box batch", "sequential"])
def test_settings_are_rounded_before_the_law_is_evaluated(engine, overrides):
    from simplipy.utils import codify
    catalog, cfg = _test_catalog(engine, **overrides)
    code = codify("x1 * x2 + np.sin(x3)", cfg["variables"])
    f = catalog.simplipy_engine.code_to_lambda(code)
    settings = {0: Resolution("significant", digits=2), 2: Resolution("decimals", relative_step=0.02)}
    for seed in range(5):
        x, y, _ = catalog.sample_data(code, n_constants=0, n_support=64, rng=np.random.default_rng(seed),
                                      x_settings=settings)
        assert all(float(f"{v:.1e}") == v for v in x[:, 0])
        spread = np.ptp(x[:, 2])
        e = int(np.rint(np.log10(0.02 * spread)))
        assert _on_grid(x[:, 2], [e - 1, e, e + 1])
        assert not _on_grid(x[:, 1], range(-6, 4))                  # an unlisted column is untouched
        with np.errstate(all="ignore"):
            assert np.array_equal(np.asarray(f(*x.T), dtype=np.float64).reshape(-1), y.reshape(-1))


def test_settings_the_law_does_not_read_are_rounded_only_in_the_accepted_box(engine):
    # deferring them changes nothing: same rows, same y, same constants as rounding every candidate box
    from simplipy.utils import codify
    catalog, cfg = _test_catalog(engine)
    code = codify("np.log(x1) * x3", cfg["variables"])          # a domain edge, so some boxes are rejected
    settings = {0: Resolution("significant", digits=2), 1: Resolution("decimals", relative_step=0.05),
                2: Resolution("decimals", relative_step=0.02), 3: Resolution("significant", digits=3)}
    for seed in range(8):
        full = catalog.sample_data(code, n_constants=0, n_support=48, rng=np.random.default_rng(seed),
                                   x_settings=settings)
        lazy = catalog.sample_data(code, n_constants=0, n_support=48, rng=np.random.default_rng(seed),
                                   x_settings=settings, law_columns=[0, 2])
        for a, b in zip(full, lazy):
            assert np.array_equal(a, b, equal_nan=True)
        assert all(float(f"{v:.1e}") == v for v in lazy[0][:, 0])
        assert all(float(f"{v:.2e}") == v for v in lazy[0][:, 3])     # a deferred column is rounded too


def _noise_spec(**over):
    """A production-like structure x shape noise prior (every key pinned), outliers off, with ``over`` replacing whole blocks."""
    raw = {
        "p_clean": 0.30, "level": [1.0e-4, 0.3],
        "structure": {"weights": {"homoscedastic": 0.40, "proportional": 0.30, "power": 0.10, "input": 0.10,
                                  "random": 0.10},
                      "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5], "random_log_sd": [0.25, 1.0],
                      "p_composed": 0.25},
        "shape": {"weights": {"gaussian": 0.50, "uniform": 0.05, "laplace": 0.10, "student_t": 0.10, "cauchy": 0.05,
                              "skew_normal": 0.10, "asymmetric_laplace": 0.05, "lognormal": 0.05},
                  "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0],
                  "asymmetric_laplace_kappa": [0.3333, 3.0]},
        "x": {"p_instance": 0.20, "columns": {"mean": 0.5, "concentration": 1.0}, "level": [1.0e-4, 0.1],
              "level_log_sd": 0.5, "p_shared_model": 0.5},
        "error_bars": {"styles": {"none": 0.62, "y_only": 0.13, "all": 0.20, "ragged": 0.05}, "p_ragged": 0.5},
        "outliers": {"p_instance": 0.0, "rate": {"name": "beta", "a": 1.0, "b": 9.0},
                     "magnitude": {"name": "lognormal", "median": 5.0, "sigma": 1.4}, "scale": "neighbour",
                     "sign": {"mixed": 0.5, "up": 0.25, "down": 0.25}, "min_count": 1},
    }
    raw.update(over)
    return raw


def _recording_source(**sampling):
    import os

    import yaml

    from symbolic_data import ProblemSource
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml"),
                              encoding="utf-8"))
    cfg["type"] = "lample_charton"
    return ProblemSource({"catalog": cfg, "sampling": {"n_support": 24, "n_validation": 8, **sampling}},
                         rng=np.random.default_rng(11))


def _check_recorded(problems):
    seen = {"setting_evaluated": 0, "reading": 0, "y": 0}
    for p in problems:
        rec = p.meta["recording"]
        x_obs_s = p.x_support if p.x_support_noisy is None else p.x_support_noisy
        x_obs = np.concatenate([x_obs_s, p.x_validation if p.x_validation_noisy is None else p.x_validation_noisy])
        x_true = np.concatenate([p.x_support, p.x_validation])
        x_errors = (p.noise.get("x") or {}) if isinstance(p.noise, dict) else {}
        for j, col in enumerate(rec["x"]):
            if col["kind"] == FULL:
                # a full-precision column shows its true value unless a (classical) error in x moved the reading
                assert np.array_equal(x_obs[:, j], x_true[:, j]) or str(j) in x_errors
                continue
            # the table always shows the recorded value; a setting's true value is the recorded one unless a
            # Berkson error moved it
            target = x_obs[:, j]
            if col["kind"] == SETTING and col["evaluated_at_rounded"]:
                seen["setting_evaluated"] += 1
                moved = x_errors.get(str(j), {}).get("berkson")
                if moved:
                    seen["berkson"] = seen.get("berkson", 0) + 1
                    assert not np.array_equal(x_true[:, j], target)
                else:
                    assert np.array_equal(x_true[:, j], target)
            if col["kind"] == READING:
                seen["reading"] += 1
            if col.get("digits"):
                k = col["digits"]
                assert all(float(f"{v:.{k - 1}e}") == v for v in target), (j, col)
            else:
                e = int(np.rint(np.log10(col["relative_step"] * np.ptp(target))))
                assert _on_grid(target, [e - 1, e, e + 1]), (j, col)
        y_obs = np.concatenate([p.y_support_noisy.ravel(), p.y_validation_noisy.ravel()])
        if rec["y"] is not None:
            seen["y"] += 1
            if rec["y"]["resolution"] == "significant":
                k = rec["y"]["digits"]
                assert all(float(f"{v:.{k - 1}e}") == v for v in y_obs)
            else:
                e = int(np.rint(np.log10(rec["y"]["relative_step"] * np.ptp(y_obs))))
                assert _on_grid(y_obs, [e])
    return seen


def test_source_records_x_and_y_per_plan():
    src = _recording_source(recording=RECORDING, noise=0.0)
    from itertools import islice
    problems = [p for p in islice(iter(src), 40) if not p.is_placeholder]
    assert len(problems) >= 20          # the test catalog yields placeholders now and then (~20 %)
    seen = _check_recorded(problems)
    assert seen["setting_evaluated"] > 0 and seen["reading"] > 0 and seen["y"] > 0


def test_source_records_after_the_noise_model():
    noise = _noise_spec(p_clean=0.3, x={"p_instance": 0.5, "columns": {"mean": 0.5, "concentration": 1.0},
                                        "level": [1e-3, 0.1], "level_log_sd": 0.5, "p_shared_model": 0.5})
    src = _recording_source(recording=dict(RECORDING, p_rounded=0.7), noise=noise)
    from itertools import islice
    problems = [p for p in islice(iter(src), 40) if not p.is_placeholder]
    assert len(problems) >= 20          # the test catalog yields placeholders now and then (~20 %)
    seen = _check_recorded(problems)
    assert seen["reading"] > 0 and seen["y"] > 0 and seen.get("berkson", 0) > 0


def test_berkson_settings_with_an_observed_columns_hook():
    """A consumer that shows only some columns (``observed_columns``, as a training stream does) takes the same path."""
    noise = _noise_spec(p_clean=0.0, x={"p_instance": 1.0, "columns": {"mean": 0.9, "concentration": 10.0},
                                        "level": [1e-3, 0.1], "level_log_sd": 0.5, "p_shared_model": 0.5})
    src = _recording_source(recording=dict(RECORDING, p_rounded=0.9, p_setting=1.0), noise=noise)
    src.observed_columns = lambda variables, used, rng: sorted(set(used) | {0})
    from itertools import islice
    problems = [p for p in islice(iter(src), 40) if not p.is_placeholder]
    assert len(problems) >= 20
    seen = _check_recorded(problems)
    assert seen.get("berkson", 0) > 0


def test_no_recording_spec_leaves_problems_untouched():
    from itertools import islice
    plain = [p for p in islice(iter(_recording_source(noise=0.0)), 10)]
    assert all("recording" not in p.meta for p in plain)


def test_berkson_errors_move_the_true_setting_and_its_y():
    from symbolic_data.noise import NoiseSpec, apply_noise_full
    spec = NoiseSpec.parse(_noise_spec(
        p_clean=0.0, level=[1e-2, 1e-2],
        structure={"weights": {"homoscedastic": 1.0}, "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5],
                   "random_log_sd": [0.25, 1.0], "p_composed": 0.0},
        shape={"weights": {"gaussian": 1.0}, "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0],
               "asymmetric_laplace_kappa": [0.3333, 3.0]},
        x={"p_instance": 1.0, "columns": {"mean": 0.999, "concentration": 1000.0}, "level": [0.05, 0.05],
           "level_log_sd": 0.0, "p_shared_model": 1.0},
        error_bars={"styles": {"all": 1.0}, "p_ragged": 0.5}))
    rng = np.random.default_rng(5)
    xs, xv = np.round(rng.uniform(1, 5, (40, 2)), 1), np.round(rng.uniform(1, 5, (10, 2)), 1)
    law = lambda x: x[:, 0] * 3.0 + x[:, 1] ** 2     # noqa: E731
    ys, yv = law(xs).reshape(-1, 1), law(xv).reshape(-1, 1)
    calls = []

    def evaluate(x_true, moved):
        calls.append(moved)
        return law(x_true)

    res = apply_noise_full(spec, ys, yv, rng, x_support=xs, x_validation=xv, x_berkson=[0], evaluate=evaluate)
    assert res is not None and calls == [[0]]
    assert res.draw["x"]["0"]["berkson"] and not res.draw["x"]["1"].get("berkson")
    # the setting: recorded round, true moved, y evaluated at the true value
    assert np.array_equal(res.x_support_noisy[:, 0], xs[:, 0])
    assert not np.array_equal(res.x_true_support[:, 0], xs[:, 0])
    assert np.array_equal(res.y_true_support.ravel(), law(res.x_true_support))
    # the reading: classical, the true value stays
    assert np.array_equal(res.x_true_support[:, 1], xs[:, 1]) and not np.array_equal(res.x_support_noisy[:, 1], xs[:, 1])
    # Berkson bars: the true value lies in [recorded - lower, recorded + upper] at the 16/84 % quantiles
    err = res.x_err_support[:, 0]
    inside = np.mean((res.x_true_support[:, 0] >= xs[:, 0] - err[:, 0]) & (res.x_true_support[:, 0] <= xs[:, 0] + err[:, 1]))
    assert 0.4 < inside < 0.95
    # a law that is not finite at the moved values rejects the draw
    rng = np.random.default_rng(5)
    assert apply_noise_full(spec, ys, yv, rng, x_support=xs, x_validation=xv, x_berkson=[0],
                            evaluate=lambda x, moved: None) is None


def test_bars_of_a_rounded_reading_are_quoted_from_the_recorded_value():
    from symbolic_data.noise import requote_bars
    draw = {"type": "proportional", "structure": "proportional", "shape": "gaussian", "shape_param": None,
            "level": 0.01, "composed": False}
    y_clean = np.linspace(10.0, 20.0, 50)
    y_reading = y_clean * (1 + 0.01 * np.random.default_rng(0).standard_normal(50))
    y_recorded = round_significant(y_reading, 3)
    old = np.stack([0.01 * np.abs(y_reading)] * 2, axis=-1)
    new, _ = requote_bars(draw, y_clean, y_recorded, old)
    ratio = new[:, 1] / np.abs(y_recorded)
    assert np.allclose(ratio, ratio[0])          # the width reads the recorded value only
    assert not np.allclose(new, old)
    # a structure that does not read the value keeps its bars
    flat = dict(draw, structure="homoscedastic", type="homoscedastic")
    same, _ = requote_bars(flat, y_clean, y_recorded, old)
    assert same is old


def _input_spec():
    from symbolic_data.noise import NoiseSpec
    return NoiseSpec.parse(_noise_spec(
        p_clean=0.0, level=[1e-2, 1e-2],
        structure={"weights": {"input": 1.0}, "power_exponent": [0.25, 0.75], "input_slope": [1.0, 1.0],
                   "random_log_sd": [0.25, 1.0], "p_composed": 0.0},
        shape={"weights": {"gaussian": 1.0}, "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0],
               "asymmetric_laplace_kappa": [0.3333, 3.0]},
        x={"p_instance": 1.0, "columns": {"mean": 0.999, "concentration": 1000.0}, "level": [0.3, 0.3],
           "level_log_sd": 0.0, "p_shared_model": 1.0},
        error_bars={"styles": {"all": 1.0}, "p_ragged": 0.5}))


def test_input_structure_bars_follow_the_column_as_shown():
    """y's noise follows the true inputs; its bar is quoted from the ranks of the input column the table shows, so
    the bar widths do not give away the true order where errors in x changed it."""
    from symbolic_data import noise_registry
    from symbolic_data.noise import apply_noise_full
    rng = np.random.default_rng(3)
    xs, xv = rng.uniform(1, 5, (60, 2)), rng.uniform(1, 5, (20, 2))
    ys, yv = (xs[:, 0] + xs[:, 1]).reshape(-1, 1), (xv[:, 0] + xv[:, 1]).reshape(-1, 1)
    res = apply_noise_full(_input_spec(), ys, yv, rng, x_support=xs, x_validation=xv)
    draw, c = res.draw, int(res.draw["input_column"])
    assert draw["structure"] == "input" and str(c) in draw["x"]
    y_clean = np.concatenate([ys, yv]).ravel()
    y_obs = np.concatenate([res.y_support_noisy, res.y_validation_noisy]).ravel()
    x_true, x_shown = np.concatenate([xs, xv]), np.concatenate([res.x_support_noisy, res.x_validation_noisy])
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable")  # noqa: E731
    assert (rank(x_true[:, c]) != rank(x_shown[:, c])).any()      # the errors in x reordered the column
    bars = np.concatenate([res.y_err_support, res.y_err_validation])
    shown = np.stack(noise_registry.requote(draw, y_clean, y_obs, x_shown), axis=-1)
    true = np.stack(noise_registry.requote(draw, y_clean, y_obs, x_true), axis=-1)
    np.testing.assert_allclose(bars, shown, rtol=1e-6)            # bars are stored in float32-safe storage dtype
    assert not np.allclose(bars, true, rtol=1e-6)


def test_input_structure_bars_follow_a_rounded_column():
    """Rounding a reading makes ties; the bars are quoted from the recorded column, ties in row order."""
    from symbolic_data import noise_registry
    from symbolic_data.noise import requote_bars
    draw = {"type": "input", "structure": "input", "shape": "gaussian", "shape_param": None, "level": 0.01,
            "composed": False, "input_column": 0, "input_slope": 1.0}
    rng = np.random.default_rng(4)
    x_true = rng.uniform(1, 2, (50, 1))
    x_recorded = round_significant(x_true, 2)                     # 1.0 .. 2.0 in steps of 0.1: many ties
    y_clean = 3.0 * x_true[:, 0]
    old = np.stack(noise_registry.requote(draw, y_clean, y_clean, x_true), axis=-1)
    new, _ = requote_bars(draw, y_clean, y_clean, old, x_true, x_recorded, None, (), y_rounded=False)
    np.testing.assert_array_equal(new, np.stack(noise_registry.requote(draw, y_clean, y_clean, x_recorded), axis=-1))
    assert not np.array_equal(new, old)
