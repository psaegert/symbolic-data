"""Noise added with one rounding (``noise.addition: once_rounded``)."""
import copy
from fractions import Fraction

import numpy as np
import pytest

from symbolic_data.noise import NoiseSpec, apply_noise_full
from symbolic_data.noise_addition import add_once, cell_offset
from symbolic_data.noise_registry import sample

SPEC = {
    "p_clean": 0.0,
    "level": [1.0e-3, 0.3],
    "structure": {"weights": {"homoscedastic": 0.5, "proportional": 0.5}, "power_exponent": [0.25, 0.75],
                  "input_slope": [-1.5, 1.5], "random_log_sd": [0.25, 1.0], "p_composed": 0.0},
    "shape": {"weights": {"gaussian": 1.0}, "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0],
              "asymmetric_laplace_kappa": [0.3333, 3.0]},
    "outliers": {"p_instance": 0.0, "rate": [0.01, 0.2], "magnitude": [1.0, 10.0]},
}
MASK52 = np.uint64((1 << 52) - 1)


def _spec(**over):
    raw = copy.deepcopy(SPEC)
    raw.update(over)
    return NoiseSpec.parse(raw)


def _exact(a, b, c):
    r = Fraction(a) + Fraction(b) + Fraction(c)
    return r.numerator / r.denominator if r else 0.0


def _even_share(v):
    v = v[np.isfinite(v) & (v != 0)]
    return float(np.mean((v.view(np.uint64) & np.uint64(1)) == 0))


@pytest.mark.parametrize("case", ["plain", "cancellation", "near_ties", "huge", "subnormal", "small_integers"])
def test_add_once_is_the_correctly_rounded_real_sum(case):
    rng = np.random.default_rng(["plain", "cancellation", "near_ties", "huge", "subnormal",
                                 "small_integers"].index(case))
    n = 1500
    if case == "plain":
        v, s = rng.uniform(-10, 10, n), rng.normal(0, 3, n)
    elif case == "cancellation":
        v = rng.uniform(1, 2, n)
        s = -v + rng.normal(0, 1e-15, n)
    elif case == "near_ties":
        v, s = rng.uniform(1, 2, n), np.ldexp(rng.integers(-4, 5, n).astype(float), -53)
    elif case == "huge":
        v, s = rng.uniform(-1e300, 1e300, n), rng.normal(0, 1e299, n)
    elif case == "subnormal":
        v, s = np.ldexp(rng.uniform(1, 2, n), -1060), np.ldexp(rng.normal(0, 1, n), -1065)
    else:
        v, s = rng.integers(-5, 6, n).astype(float), rng.integers(-3, 4, n).astype(float) / 4
    out = add_once(v, s, np.random.default_rng(7))
    delta = cell_offset(s, np.random.default_rng(7))       # the same offsets: one uniform per element, in order
    assert all(_exact(a, b, c) == o for a, b, c, o in zip(v.tolist(), s.tolist(), delta.tolist(), out.tolist()))


def test_the_offset_stays_inside_the_noise_draws_rounding_cell():
    s = np.random.default_rng(0).normal(0, 1, 20000)
    delta = cell_offset(s, np.random.default_rng(1))
    assert np.all(s + delta == s), "s_d is the double nearest to every real noise it stands for"
    assert np.all(cell_offset(np.zeros(5), np.random.default_rng(2)) == 0.0)
    assert np.all(np.isfinite(cell_offset(np.array([np.finfo(float).max, -np.finfo(float).max]),
                                          np.random.default_rng(3))))


def test_non_finite_values_come_back_as_the_float_sum():
    v = np.array([np.inf, 1.0, np.nan, 1.7e308, 0.0])
    s = np.array([1.0, np.inf, 1.0, 1.7e308, 0.0])
    out = add_once(v, s, np.random.default_rng(0))
    np.testing.assert_array_equal(out, v + s)


def test_the_last_bit_of_a_noised_value_is_fair():
    # the float sum favours even last bits where it is exact or ties; the once-rounded sum does not
    rng = np.random.default_rng(5)
    v = rng.uniform(1.0, 10.0, 400_000)
    s = rng.normal(0.0, 1.0, v.shape) * v
    assert _even_share(v + s) > 0.53
    assert abs(_even_share(add_once(v, s, rng)) - 0.5) < 0.004


def test_the_spec_key_defaults_to_the_float_sum_and_is_validated():
    assert _spec().addition == "float"
    assert _spec(addition="once_rounded").addition == "once_rounded"
    with pytest.raises(ValueError, match="noise.addition"):
        _spec(addition="twice")
    legacy = {"p_clean": 0.5, "types": {"additive": 1.0}, "level": [0.01, 0.1],
              "outliers": {"p_instance": 0.0, "rate": [0.01, 0.1], "magnitude": [1.0, 5.0]}}
    with pytest.raises(ValueError, match="unknown keys"):
        NoiseSpec.parse({**legacy, "addition": "once_rounded"})


def test_an_explicit_float_addition_is_the_draw_without_the_key():
    x = np.random.default_rng(0).uniform(1, 2, (64, 2))
    y = x[:, 0] * 3 + x[:, 1]
    a = apply_noise_full(_spec(), y[:48], y[48:], np.random.default_rng(9), x_support=x[:48], x_validation=x[48:])
    b = apply_noise_full(_spec(addition="float"), y[:48], y[48:], np.random.default_rng(9), x_support=x[:48],
                         x_validation=x[48:])
    assert a.y_support_noisy.tobytes() == b.y_support_noisy.tobytes()
    assert a.y_validation_noisy.tobytes() == b.y_validation_noisy.tobytes()
    assert a.draw == b.draw


@pytest.mark.parametrize("shape", ["gaussian", "lognormal"])
def test_once_rounding_moves_an_observation_by_at_most_one_rounding(shape):
    # same noise draw, the second rounding replaced: the two observations differ by at most about one ulp
    model = {"structure": "proportional", "shape": shape, "shape_param": None, "level": 0.05, "composed": False}
    v = np.random.default_rng(1).uniform(-5, 5, 5000)
    a, lo_a, hi_a = sample(model, v, np.random.default_rng(3))
    b, lo_b, hi_b = sample(model, v, np.random.default_rng(3), once=True)
    ulp = np.spacing(np.abs(a))
    assert np.all(np.abs(a - b) <= 2 * ulp)
    assert np.mean(a != b) > 0.005, "the low bits do change"
    np.testing.assert_allclose(lo_b, lo_a, rtol=1e-12)
    np.testing.assert_allclose(hi_b, hi_a, rtol=1e-12)


def test_outliers_move_only_the_masked_points():
    spec = _spec(addition="once_rounded", p_clean=1.0,
                 outliers={"p_instance": 1.0, "rate": [0.3, 0.3], "magnitude": [5.0, 5.0]})
    y = np.random.default_rng(2).uniform(1, 2, 200)
    res = apply_noise_full(spec, y[:150], y[150:], np.random.default_rng(4))
    for obs, clean, mask in ((res.y_support_noisy, y[:150], res.outlier_mask_support),
                             (res.y_validation_noisy, y[150:], res.outlier_mask_validation)):
        assert mask.any() and not mask.all()
        np.testing.assert_array_equal(obs[~mask], clean[~mask])
        assert np.all(obs[mask] != clean[mask])


def test_every_noise_path_takes_the_flag(monkeypatch):
    # y's noise, errors in x, Berkson settings and outliers all add through add_once when the flag is on
    import symbolic_data.noise as noise_mod
    import symbolic_data.noise_registry as registry_mod
    calls = []

    def counting(v, s_d, rng):
        calls.append(np.shape(v))
        return add_once(v, s_d, rng)
    monkeypatch.setattr(registry_mod, "add_once", counting)
    monkeypatch.setattr(noise_mod, "add_once", counting)
    raw_x = {"p_instance": 1.0, "columns": {"mean": 0.5, "concentration": 1.0}, "level": [1.0e-3, 0.1],
             "level_log_sd": 0.0, "p_shared_model": 0.0}
    outliers = {"p_instance": 1.0, "rate": [0.2, 0.2], "magnitude": [5.0, 5.0]}
    x = np.random.default_rng(6).uniform(1.0, 10.0, (40, 2))
    y = x[:, 0] + x[:, 1]

    def evaluate(x_true, moved):
        return x_true[:, 0] + x_true[:, 1]
    for addition, berkson in (("float", ()), ("once_rounded", ()), ("once_rounded", (0, 1))):
        calls.clear()
        res = apply_noise_full(_spec(addition=addition, x=raw_x, outliers=outliers), y[:30], y[30:],
                               np.random.default_rng(8), x_support=x[:30], x_validation=x[30:], x_berkson=berkson,
                               evaluate=evaluate)
        if addition == "float":
            assert calls == []
            continue
        n_x = len(res.draw["x"])
        # y (all 40 points at once), one call per noised column, one outlier call per split
        assert calls[0] == (40,) and calls[1:1 + n_x] == [(40,)] * n_x and len(calls) == 1 + n_x + 2
        if berkson:
            assert res.x_true_support is not None
