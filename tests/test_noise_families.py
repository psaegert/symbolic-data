"""The structure x shape noise model, errors in x, exact error bars and the level priors."""
import copy
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from symbolic_data import load_catalog
from symbolic_data.noise import NoiseSpec, _draw_level, apply_noise, apply_noise_full, standardized_shape
from symbolic_data.source import ProblemSource

NGUYEN = str(Path(__file__).resolve().parent.parent / "assets" / "catalogs" / "nguyen.yaml")
SHAPES = ["gaussian", "uniform", "laplace", "student_t", "cauchy", "skew_normal", "asymmetric_laplace"]
PARAM = {"student_t": 2.5, "skew_normal": -6.0, "asymmetric_laplace": 2.5}

FULL = {
    "p_clean": 0.30,
    "level": [1.0e-4, 0.3],
    "structure": {"weights": {"homoscedastic": 0.40, "proportional": 0.30, "power": 0.10, "input": 0.10,
                              "random": 0.10},
                  "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5], "random_log_sd": [0.25, 1.0],
                  "p_composed": 0.25},
    "shape": {"weights": {"gaussian": 0.50, "uniform": 0.05, "laplace": 0.10, "student_t": 0.10, "cauchy": 0.05,
                          "skew_normal": 0.10, "asymmetric_laplace": 0.05, "lognormal": 0.05},
              "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0], "asymmetric_laplace_kappa": [0.3333, 3.0]},
    "x": {"p_instance": 0.20, "columns": {"mean": 0.5, "concentration": 1.0}, "level": [1.0e-4, 0.1],
          "level_log_sd": 0.5, "p_shared_model": 0.5},
    "error_bars": {"styles": {"none": 0.62, "y_only": 0.13, "all": 0.20, "ragged": 0.05}, "p_ragged": 0.5},
    "outliers": {"p_instance": 0.10, "rate": {"name": "beta", "a": 1.0, "b": 9.0},
                 "magnitude": {"name": "lognormal", "median": 5.0, "sigma": 1.4}, "scale": "neighbour",
                 "sign": {"mixed": 0.5, "up": 0.25, "down": 0.25}, "min_count": 1},
}
LEGACY = {"p_clean": 0.30, "types": {"additive": 0.5, "multiplicative": 0.5}, "level": [1.0e-4, 0.3],
          "outliers": FULL["outliers"]}


def _only(**over):
    """FULL with every instance noised, one structure and one shape, bars always, no outliers."""
    raw = copy.deepcopy(FULL)
    raw["p_clean"] = 0.0
    raw["outliers"]["p_instance"] = 0.0
    raw["error_bars"] = {"styles": {"all": 1.0}, "p_ragged": 0.5}
    for key, value in over.items():
        section, _, field = key.partition("__")
        raw[section][field] = value
    return NoiseSpec.parse(raw)


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def test_a_legacy_spec_is_byte_identical_through_the_new_entry_point():
    spec = NoiseSpec.parse(LEGACY)
    x = np.random.default_rng(0).uniform(-2, 2, (40, 3))
    ys, yv = np.sin(x[:30, :1]) * 3, np.sin(x[30:, :1]) * 3
    for seed in range(20):
        old = apply_noise(spec, ys, yv, np.random.default_rng(seed), x_support=x[:30], x_validation=x[30:])
        new = apply_noise_full(spec, ys, yv, np.random.default_rng(seed), x_support=x[:30], x_validation=x[30:])
        for a, b in zip(old[:4], (new.y_support_noisy, new.y_validation_noisy, new.outlier_mask_support,
                                  new.outlier_mask_validation)):
            np.testing.assert_array_equal(a, b)
        assert old[4] == new.draw and new.x_support_noisy is None and new.y_err_support is None


@pytest.mark.parametrize("name", SHAPES)
def test_every_shape_is_standardized_to_median_zero_and_robust_scale_one(name):
    dist, median, scale, q16, q84 = standardized_shape(name, PARAM.get(name))
    eps = (dist.rvs(size=400_000, random_state=np.random.default_rng(1)) - median) * scale
    assert abs(np.median(eps)) < 0.01
    assert abs(1.4826 * np.median(np.abs(eps - np.median(eps))) - 1.0) < 0.01
    assert q16 < 0.0 < q84
    if name in ("gaussian", "uniform", "laplace", "student_t", "cauchy"):
        assert abs(q16 + q84) < 1e-9       # symmetric families give symmetric bars
    if name == "gaussian":
        assert abs(q84 - 1.0) < 1e-3


@pytest.mark.parametrize("shape", SHAPES + ["lognormal"])
@pytest.mark.parametrize("structure", ["homoscedastic", "proportional", "random"])
def test_the_bars_hold_the_true_value_68_percent_of_the_time(shape, structure):
    spec = _only(structure__weights={structure: 1.0}, structure__p_composed=0.0, shape__weights={shape: 1.0})
    rng = np.random.default_rng(2)
    x = rng.uniform(0.5, 3.0, (2000, 2))
    y = (x[:, :1] ** 2 + 1.0)
    inside = []
    for _ in range(10):
        res = apply_noise_full(spec, y[:1500], y[1500:], rng, x_support=x[:1500], x_validation=x[1500:])
        obs, err = res.y_support_noisy[:, 0], res.y_err_support
        inside.append((y[:1500, 0] >= obs - err[:, 0]) & (y[:1500, 0] <= obs + err[:, 1]))
    rate = np.concatenate(inside).mean()
    assert abs(rate - 0.6827) < 0.01, rate     # 15,000 points: MC sd 0.004
    if shape in ("skew_normal", "asymmetric_laplace"):
        assert not np.allclose(err[:, 0], err[:, 1])


def test_composed_structures_add_a_floor_in_variance():
    spec = _only(structure__weights={"proportional": 1.0}, structure__p_composed=1.0, shape__weights={"gaussian": 1.0})
    y = np.linspace(-1.0, 1.0, 101).reshape(-1, 1)
    res = apply_noise_full(spec, y, y[:0], np.random.default_rng(3))
    d = res.draw
    assert d["composed"] and d["structure"] == "proportional"
    obs = res.y_support_noisy[:, 0]     # proportional bars are quoted from the reading, not the clean value
    sigma = np.sqrt((d["floor_level"] * d["scale"]) ** 2 + (d["level"] * np.abs(obs)) ** 2)
    np.testing.assert_allclose(res.y_err_support[:, 0], sigma, rtol=1e-5)   # Gaussian: the bar is sigma (1.4826 is rounded)
    assert res.y_err_support[50, 0] > 0.0                                   # the floor holds at y = 0


def test_errors_in_x_perturb_the_observed_inputs_only():
    spec = _only(x__p_instance=1.0, x__columns={"mean": 0.999999, "concentration": 1e7}, shape__weights={"gaussian": 1.0})
    rng = np.random.default_rng(4)
    xs, xv = rng.uniform(1, 2, (50, 3)), rng.uniform(1, 2, (10, 3))
    ys, yv = xs[:, :1] * 2, xv[:, :1] * 2
    res = apply_noise_full(spec, ys, yv, rng, x_support=xs, x_validation=xv)
    assert res.x_support_noisy.shape == xs.shape and not np.array_equal(res.x_support_noisy, xs)
    assert res.x_err_support.shape == (50, 3, 2) and np.isfinite(res.x_err_support).all()
    assert set(res.draw["x"]) == {"0", "1", "2"}
    assert all(info["structure"] != "input" for info in res.draw["x"].values())


def test_clean_instances_carry_no_bars_and_no_x_noise():
    raw = copy.deepcopy(FULL)
    raw["p_clean"] = 1.0
    raw["outliers"]["p_instance"] = 0.0
    spec = NoiseSpec.parse(raw)
    y = np.arange(10.0).reshape(-1, 1)
    res = apply_noise_full(spec, y, y[:0], np.random.default_rng(5), x_support=y, x_validation=y[:0])
    np.testing.assert_array_equal(res.y_support_noisy, y)
    assert res.y_err_support is None and res.x_support_noisy is None and res.draw["type"] == "clean"


@pytest.mark.parametrize("mutate, needle", [
    (lambda r: r.update(types={"additive": 1.0}), "unknown keys"),
    (lambda r: r.pop("shape"), "missing keys"),
    (lambda r: r["shape"]["weights"].update(gamma=1.0), "shape.weights"),
    (lambda r: r["structure"].pop("p_composed"), "structure needs exactly"),
    (lambda r: r["x"].update(level=[0.1, 0.01]), "x.level"),
    (lambda r: r["error_bars"].update(p_ragged=1.5), "error_bars.p_ragged"),
    (lambda r: r["error_bars"]["styles"].update(sometimes=1.0), "error_bars.styles"),
    (lambda r: r["x"]["columns"].update(mean=1.0), "x.columns"),
    (lambda r: r["x"].pop("p_shared_model"), "x needs exactly"),
])
def test_parse_refuses_malformed_specs(mutate, needle):
    raw = copy.deepcopy(FULL)
    mutate(raw)
    with pytest.raises(ValueError, match=needle):
        NoiseSpec.parse(raw)


def test_the_source_carries_x_noise_and_bars_and_they_survive_a_round_trip(engine, tmp_path):
    raw = copy.deepcopy(FULL)
    raw["p_clean"], raw["x"]["p_instance"] = 0.0, 1.0
    raw["error_bars"] = {"styles": {"all": 1.0}, "p_ragged": 0.5}
    src = ProblemSource({"catalog": NGUYEN, "sampling": {"n_support": 12, "n_validation": 4, "noise": raw}},
                        simplipy_engine=engine, rng=np.random.default_rng(6))
    problems = [p for _, p in zip(range(6), iter(src))]
    for p in problems:
        assert p.y_err_support.shape == (12, 2) and p.y_err_validation.shape == (4, 2)
        assert (p.y_err_support >= 0).all()
        if p.x_support_noisy is not None:
            assert p.x_support_noisy.shape == p.x_support.shape
    cat = src.to_catalog(name="nguyen-bars", n=3)
    reloaded = load_catalog(str(cat.save(tmp_path / "nguyen-bars.npz")))
    for original, restored in zip(cat.problems, reloaded.problems):
        np.testing.assert_array_equal(original.y_err_support, restored.y_err_support)
        for name in ("x_support_noisy", "x_err_support"):
            a, b = getattr(original, name), getattr(restored, name)
            assert (a is None) == (b is None)
            if a is not None:
                np.testing.assert_array_equal(a, b)
        assert restored.noise == original.noise


def test_pool_spellings_of_later_engines_respell_exactly_at_registration(engine):
    # The next-release pool builds write SymPy's Abs and later engines' logn/cot/acot (313 entries in 11 files
    # failed registration under acj-4-llm_0.15); each is an exact identity over this engine's operators.
    from symbolic_data.token_ops import desugar_sqrt
    arity = engine.operator_arity_compat
    rewrite = lambda infix: desugar_sqrt(engine.infix_to_prefix(infix), arity)  # noqa: E731
    assert rewrite("Abs(v1)") == ["abs", "v1"]
    assert rewrite("v1 + logn(10, v2/v3)") == ["+", "v1", "/", "log", "/", "v2", "v3", "log", "10"]
    assert rewrite("cot(v1)") == ["inv", "tan", "v1"]
    assert rewrite("acot(v1)") == ["atan", "inv", "v1"]
    assert rewrite("sqrt(Abs(v1))") == ["rootn", "abs", "v1", "2"]
    x = np.linspace(0.3, 2.0, 7)
    for infix, f in (("logn(10, v1)", np.log10(x)), ("cot(v1)", 1 / np.tan(x)), ("acot(v1)", np.arctan(1 / x))):
        tokens = rewrite(infix)
        code = engine.prefix_to_infix(engine.operators_to_realizations(tokens), realization=True)
        from simplipy.utils import codify
        fn = engine.code_to_lambda(codify(code_string=code, variables=["v1"]))
        np.testing.assert_allclose(fn(x), f, rtol=1e-12)


def test_realized_shares_are_the_stated_weights():
    # p_composed is the composed share of noised coordinates and the structure weights stay the realized shares
    # (a homoscedastic draw is never turned into a composed one); x noise falls on the observed inputs, at least one.
    spec = NoiseSpec.parse({**copy.deepcopy(FULL), "p_clean": 0.0, "outliers": {**FULL["outliers"], "p_instance": 0.0}})
    rng = np.random.default_rng(3)
    counts, x_cols, n = {}, [], 6000
    for _ in range(n):
        x = rng.uniform(-2, 2, (24, 4))
        res = apply_noise_full(spec, (np.sin(x[:, 0]) + 2).reshape(-1, 1), np.zeros((0, 1)), rng,
                               x_support=x, x_validation=np.zeros((0, 4)), x_observed=[0, 2])
        d = res.draw
        counts[d["structure"]] = counts.get(d["structure"], 0) + 1
        counts["composed"] = counts.get("composed", 0) + bool(d.get("composed"))
        if d.get("x"):
            x_cols.append(set(d["x"]))
    for name, w in FULL["structure"]["weights"].items():
        assert abs(counts.get(name, 0) / n - w) < 0.02, (name, counts.get(name, 0) / n, w)
    assert abs(counts["composed"] / n - FULL["structure"]["p_composed"]) < 0.02
    assert abs(len(x_cols) / n - FULL["x"]["p_instance"]) < 0.02
    assert all(cols and cols <= {"0", "2"} for cols in x_cols)


def test_a_composed_share_beyond_the_value_dependent_weight_is_refused():
    raw = copy.deepcopy(FULL)
    raw["structure"]["weights"] = {"homoscedastic": 0.9, "proportional": 0.1}
    with pytest.raises(ValueError, match="p_composed"):
        NoiseSpec.parse(raw)


def _spec(**over):
    raw = copy.deepcopy(FULL)
    raw["p_clean"], raw["outliers"]["p_instance"] = 0.0, 0.0
    for key, value in over.items():
        section, _, field = key.partition("__")
        if field:
            raw[section][field] = value
        else:
            raw[section] = value
    return NoiseSpec.parse(raw)


def test_x_errors_are_beta_binomial_with_shared_models_and_log_uniform_levels():
    # Beta(0.5, 0.5) per-instance rate over 3 observed columns, at least one: P(all 3) = E[r^3] = 0.3125
    # (independent coins at 0.5 would give 0.125). Shared models: one structure x shape on every column.
    spec = _spec(x__p_instance=1.0)
    rng = np.random.default_rng(11)
    n, all3, shared, same_when_shared, logs = 5000, 0, 0, 0, []
    for _ in range(n):
        x = rng.uniform(1, 2, (20, 3))
        d = apply_noise_full(spec, x[:, :1] * 3, np.zeros((0, 1)), rng, x_support=x,
                             x_validation=np.zeros((0, 3))).draw
        cols = d["x"]
        all3 += len(cols) == 3
        if d["x_shared"]:
            shared += 1
            models = {(c["structure"], c["shape"], c["shape_param"]) for c in cols.values()}
            same_when_shared += len(models) == 1
        logs += [np.log(c["level"]) for c in cols.values()]
    assert abs(all3 / n - 0.3125) < 0.02, all3 / n
    assert abs(shared / n - 0.5) < 0.02 and same_when_shared == shared
    u = (np.array(logs) - np.log(1e-4)) / (np.log(0.1) - np.log(1e-4))
    assert u.min() >= 0.0 and u.max() <= 1.0
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.var() - 1 / 12) < 0.005, "each column's level stays log-uniform"


def test_bars_follow_one_reporting_style_per_dataset():
    spec = _spec(x__p_instance=1.0)
    rng = np.random.default_rng(12)
    n, y_bars, x_without_y = 5000, 0, 0
    for _ in range(n):
        x = rng.uniform(1, 2, (16, 2))
        res = apply_noise_full(spec, x[:, :1] * 3, np.zeros((0, 1)), rng, x_support=x, x_validation=np.zeros((0, 2)))
        style, has_y = res.draw["bars"], res.y_err_support is not None
        barred = set() if res.x_err_support is None else {
            str(j) for j in range(2) if np.isfinite(res.x_err_support[:, j]).all()}
        y_bars += has_y
        if style == "none":
            assert not has_y and not barred
        elif style == "y_only":
            assert has_y and not barred
        elif style == "all":
            assert has_y and barred == set(res.draw["x"])
        x_without_y += bool(barred) and not has_y
        assert barred <= set(res.draw["x"]), "only noised coordinates carry bars"
    assert abs(y_bars / n - spec.error_bars.p_y) < 0.02
    assert x_without_y / n < 0.05 * 0.5 + 0.01, "x bars without y bars only in the ragged style"


def test_a_coordinate_without_a_scale_is_clean_and_every_structure_is_scale_free():
    spec = _spec()
    zero = np.zeros((12, 1))
    res = apply_noise_full(spec, zero, zero[:0], np.random.default_rng(13))
    assert res.draw["type"] == "clean" and res.y_err_support is None
    np.testing.assert_array_equal(res.y_support_noisy, zero)
    # MAD 0 (a clamped law: most values equal) falls back to the standard deviation, never to zero noise
    y = np.r_[np.zeros(9), 1.0, 2.0, 3.0].reshape(-1, 1)
    for structure in ("homoscedastic", "proportional", "power", "random"):
        s = _spec(structure__weights={structure: 1.0}, structure__p_composed=0.0, shape__weights={"gaussian": 1.0},
                  error_bars={"styles": {"all": 1.0}, "p_ragged": 0.5})
        a = apply_noise_full(s, y, y[:0], np.random.default_rng(14))
        b = apply_noise_full(s, y * 1024.0, y[:0], np.random.default_rng(14))
        assert a.draw["type"] == structure and a.draw["scale"] > 0.0
        assert np.any(a.y_err_support > 0.0)
        np.testing.assert_allclose(b.y_support_noisy, a.y_support_noisy * 1024.0, rtol=1e-12)
        np.testing.assert_allclose(b.y_err_support, a.y_err_support * 1024.0, rtol=1e-12)


def test_x_errors_and_the_input_structure_range_over_the_observed_columns():
    spec = _spec(x__p_instance=1.0, structure__weights={"input": 1.0}, structure__p_composed=0.0)
    rng = np.random.default_rng(15)
    for _ in range(200):
        x = rng.uniform(1, 2, (16, 5))
        d = apply_noise_full(spec, x[:, :1], np.zeros((0, 1)), rng, x_support=x, x_validation=np.zeros((0, 5)),
                             x_observed=[1, 3]).draw
        assert d["observed"] == [1, 3] and d["input_column"] in (1, 3) and set(d["x"]) <= {"1", "3"}


def test_the_source_asks_its_observer_which_columns_are_seen(engine):
    raw = copy.deepcopy(FULL)
    raw["p_clean"], raw["x"]["p_instance"] = 0.0, 1.0
    src = ProblemSource({"catalog": NGUYEN, "sampling": {"n_support": 12, "n_validation": 0, "noise": raw}},
                        simplipy_engine=engine, rng=np.random.default_rng(16))
    seen = []
    src.observed_columns = lambda variables, used, rng: seen.append((list(variables), list(used))) or list(used)
    for _, p in zip(range(5), iter(src)):
        variables, used = seen[-1]
        assert p.noise["observed"] == sorted(used)
        assert all(variables[int(j)] in set(p.skeleton) for j in p.noise.get("x", {}))


def test_the_at_least_one_input_is_one_that_can_carry_errors():
    spec = _spec(x__p_instance=1.0)
    rng = np.random.default_rng(17)
    for _ in range(300):
        x = np.c_[rng.uniform(1, 2, 16), np.zeros(16)]          # column 1 has no scale: it cannot be noised
        d = apply_noise_full(spec, x[:, :1] * 3, np.zeros((0, 1)), rng, x_support=x,
                             x_validation=np.zeros((0, 2))).draw
        assert d["x"] and "1" not in d["x"]


def test_bars_quoted_from_the_reading_do_not_give_the_clean_value_away():
    # a proportional bar computed from the clean value would let y_obs - sign * width / (level * (q84 - q16))
    # recover y_true; quoted from the reading, that estimate is no better than y_obs itself
    spec = _only(structure__weights={"proportional": 1.0}, structure__p_composed=0.0, shape__weights={"gaussian": 1.0},
                 error_bars__styles={"all": 1.0})
    rng = np.random.default_rng(5)
    y = rng.uniform(1.0, 3.0, (400, 1))
    res = apply_noise_full(spec, y, y[:0], rng)
    obs, err, level = res.y_support_noisy[:, 0], res.y_err_support, res.draw["level"]
    np.testing.assert_allclose(err[:, 0], level * np.abs(obs), rtol=1e-5)
    recovered = (err[:, 0] + err[:, 1]) / (2 * level)          # |v| that the bar width encodes
    assert np.median(np.abs(recovered - y[:, 0])) > 0.3 * np.median(np.abs(obs - y[:, 0]))


def test_the_worked_example_in_the_docs_is_this_spec_and_draws():
    import re

    import yaml
    page = (Path(__file__).resolve().parent.parent / "docs" / "noise.md").read_text(encoding="utf-8")
    blocks = [yaml.safe_load(b) for b in re.findall(r"```yaml\n(.*?)```", page, flags=re.S)]
    assert len(blocks) == 1 and blocks[0]["sampling"]["noise"] == FULL
    spec = NoiseSpec.parse(blocks[0]["sampling"]["noise"])
    rng = np.random.default_rng(3)
    x = rng.uniform(1.0, 2.0, (60, 3))
    for _ in range(50):
        res = apply_noise_full(spec, np.sin(x[:40, :1]) + 2.0, np.sin(x[40:, :1]) + 2.0, rng,
                               x_support=x[:40], x_validation=x[40:])
        assert res is not None and res.y_support_noisy.shape == (40, 1)


def _level_cdf(level, lo, hi, exponent):
    """Exact CDF of the density proportional to level ** exponent on [lo, hi]."""
    if exponent == -1.0:
        return np.log(level / lo) / np.log(hi / lo)
    b = exponent + 1.0
    return (level ** b - lo ** b) / (hi ** b - lo ** b)


def _level_raw(level=None, x_level=None, **over):
    raw = copy.deepcopy(FULL)
    raw["p_clean"], raw["outliers"]["p_instance"], raw["x"]["p_instance"] = 0.0, 0.0, 1.0
    if level is not None:
        raw["level"] = level
    if x_level is not None:
        raw["x"]["level"] = x_level
    raw.update(over)
    return raw


def _level_draws(spec, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = rng.uniform(1, 2, (20, 3))
        out.append(apply_noise_full(spec, x[:, :1] * 3, np.zeros((0, 1)), rng, x_support=x,
                                    x_validation=np.zeros((0, 3))).draw)
    return out


# --- level priors: parse ----------------------------------------------------------------------------------------------------------

def test_the_pair_and_both_mappings_parse_to_the_same_bounds():
    pair = NoiseSpec.parse(_level_raw(level=[1e-4, 0.3]))
    named = NoiseSpec.parse(_level_raw(level={"name": "loguniform", "lo": 1e-4, "hi": 0.3}))
    power = NoiseSpec.parse(_level_raw(level={"name": "power", "lo": 1e-4, "hi": 0.3, "exponent": -0.5}))
    assert pair.level == named.level == power.level == (1e-4, 0.3)
    assert pair.level_exponent == named.level_exponent == -1.0 and power.level_exponent == -0.5
    x = NoiseSpec.parse(_level_raw(x_level={"name": "power", "lo": 1e-16, "hi": 0.1, "exponent": -0.913})).x
    assert x.level == (1e-16, 0.1) and x.level_exponent == -0.913


@pytest.mark.parametrize("level, needle", [
    ({"lo": 1e-4, "hi": 0.3}, "needs a 'name'"),
    ({"name": "normal", "lo": 1e-4, "hi": 0.3}, "needs a 'name'"),
    ({"name": "power", "lo": 1e-4, "hi": 0.3}, "takes exactly"),
    ({"name": "loguniform", "lo": 1e-4, "hi": 0.3, "exponent": -1.0}, "takes exactly"),
    ({"name": "power", "lo": 0.0, "hi": 0.3, "exponent": -0.9}, "0 < lo <= hi"),
    ({"name": "power", "lo": 0.3, "hi": 1e-4, "exponent": -0.9}, "0 < lo <= hi"),
    ({"name": "power", "lo": 1e-4, "hi": 0.3, "exponent": float("nan")}, "exponent must be finite"),
])
def test_malformed_level_priors_are_refused(level, needle):
    with pytest.raises(ValueError, match=needle):
        NoiseSpec.parse(_level_raw(level=level))
    with pytest.raises(ValueError, match=needle):
        NoiseSpec.parse(_level_raw(x_level=level))


# --- legacy draws are unchanged ---------------------------------------------------------------------------------------

def test_log_uniform_spelled_any_way_draws_byte_identical_data():
    """The pair, the named log-uniform and a power density with exponent -1 consume the same random numbers."""
    spellings = [([1e-4, 0.3], [1e-4, 0.1]),
                 ({"name": "loguniform", "lo": 1e-4, "hi": 0.3}, {"name": "loguniform", "lo": 1e-4, "hi": 0.1}),
                 ({"name": "power", "lo": 1e-4, "hi": 0.3, "exponent": -1.0},
                  {"name": "power", "lo": 1e-4, "hi": 0.1, "exponent": -1.0})]
    specs = [NoiseSpec.parse(_level_raw(level=y, x_level=x)) for y, x in spellings]
    data = np.random.default_rng(0).uniform(1, 2, (30, 3))
    for seed in range(40):
        results = [apply_noise_full(spec, data[:, :1] * 3, np.zeros((0, 1)), np.random.default_rng(seed),
                                    x_support=data, x_validation=np.zeros((0, 3))) for spec in specs]
        for other in results[1:]:
            np.testing.assert_array_equal(results[0].y_support_noisy, other.y_support_noisy)
            np.testing.assert_array_equal(results[0].x_support_noisy, other.x_support_noisy)
            assert results[0].draw == other.draw


# --- the power density ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lo, hi, exponent", [(1e-16, 0.3, -0.913), (1e-16, 0.1, -0.913), (1e-4, 0.3, -1.5),
                                              (1e-4, 0.3, 0.0), (1e-3, 1.0, 1.0), (1e-300, 1e300, -0.999)])
def test_a_power_level_follows_its_density(lo, hi, exponent):
    rng = np.random.default_rng(3)
    draws = np.array([_draw_level(rng, (lo, hi), exponent) for _ in range(20000)])
    assert draws.min() >= lo and draws.max() <= hi
    assert stats.kstest(draws, lambda v: _level_cdf(v, lo, hi, exponent)).pvalue > 1e-3


def test_the_power_density_has_the_stated_quantiles():
    """Density proportional to level ** -0.913 on [1e-16, 0.3]: median 1.7e-4, and 47.5 % of draws below 1e-4."""
    lo, hi, exponent = 1e-16, 0.3, -0.913
    b = exponent + 1.0
    median = (lo ** b + 0.5 * (hi ** b - lo ** b)) ** (1.0 / b)
    assert abs(median / 1.73e-4 - 1.0) < 0.01
    assert abs(_level_cdf(1e-4, lo, hi, exponent) - 0.4746) < 5e-4
    rng = np.random.default_rng(5)
    draws = np.array([_draw_level(rng, (lo, hi), exponent) for _ in range(40000)])
    assert abs(np.mean(draws < 1e-4) - 0.4746) < 0.01
    assert abs(np.log10(np.median(draws)) - np.log10(median)) < 0.1


def test_a_degenerate_range_returns_its_one_level():
    rng = np.random.default_rng(0)
    assert _draw_level(rng, (0.01, 0.01), -0.913) == pytest.approx(0.01, rel=1e-12)
    assert _draw_level(rng, (0.01, 0.01), 0.5) == pytest.approx(0.01, rel=1e-12)


def test_y_levels_and_floors_follow_the_power_density():
    lo, hi, exponent = 1e-16, 0.3, -0.913
    raw = _level_raw(level={"name": "power", "lo": lo, "hi": hi, "exponent": exponent})
    raw["structure"] = dict(raw["structure"], weights={"proportional": 1.0}, p_composed=1.0)
    raw["x"]["p_instance"] = 0.0
    draws = _level_draws(NoiseSpec.parse(raw), 4000, seed=7)
    levels = np.array([d["level"] for d in draws])
    floors = np.array([d["floor_level"] for d in draws])
    assert stats.kstest(levels, lambda v: _level_cdf(v, lo, hi, exponent)).pvalue > 1e-3
    assert stats.kstest(floors, lambda v: _level_cdf(v, lo, hi, exponent)).pvalue > 1e-3


@pytest.mark.parametrize("exponent", [-0.913, -1.6, 0.5])
def test_each_input_columns_level_keeps_the_power_density(exponent):
    """The columns share an instance level and jitter around it; one Metropolis step per column keeps each
    column's level on the prior, and columns of one instance stay closer to each other than independent draws."""
    lo, hi = 1e-16, 0.1
    spec = NoiseSpec.parse(_level_raw(x_level={"name": "power", "lo": lo, "hi": hi, "exponent": exponent}))
    draws = _level_draws(spec, 5000, seed=11)
    levels = np.array([c["level"] for d in draws for c in d["x"].values()])
    assert levels.min() >= lo and levels.max() <= hi
    assert stats.kstest(levels, lambda v: _level_cdf(v, lo, hi, exponent)).pvalue > 1e-3
    spreads = [np.ptp(np.log([c["level"] for c in d["x"].values()])) for d in draws if len(d["x"]) >= 2]
    assert np.median(spreads) < 1.5, "columns of one instance stay near their shared level (jitter sd 0.5)"
