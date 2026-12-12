"""The noise registry: one definition per family, and its likelihood agrees with its simulation."""
import numpy as np
import pytest

from symbolic_data.noise_registry import SHAPES, STRUCTURES, log_density, robust_scale, sample

PARAMS = {"power_exponent": 0.5, "input_column": 1, "input_slope": 1.2, "random_log_sd": 0.6}
SHAPE_PARAM = {"student_t": 2.5, "skew_normal": -6.0, "asymmetric_laplace": 2.5}


def _model(structure, shape, level=0.05, composed=False):
    m = {"structure": structure, "shape": shape, "shape_param": SHAPE_PARAM.get(shape), "level": level,
         "composed": composed, "floor_level": 0.02 if composed else None}
    m.update({p.key: PARAMS[p.key] for p in STRUCTURES[structure].params})
    return m


CASES = [(st, sh, False) for st in STRUCTURES for sh in SHAPES if not SHAPES[sh].multiplicative]
CASES += [("proportional", "lognormal", False), ("power", "student_t", True), ("random", "gaussian", True),
          ("input", "skew_normal", True)]


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 3.0, (n, 2))
    return x, x[:, 0] ** 2 + 1.0


@pytest.mark.parametrize("structure, shape, composed", CASES)
def test_the_likelihood_is_a_density(structure, shape, composed):
    # Each point's density depends on its own observation only, so one offset grid integrates every point at once:
    # v_obs = v + t (additive) or v * m (multiplicative), trapezoid on a geometric grid (fine at the peak, wide tails).
    x, v = _data(40)
    model = _model(structure, shape, level=0.1, composed=composed)
    if SHAPES[shape].multiplicative:
        grid = np.geomspace(1e-3, 1e3, 4001)
        dens = np.stack([np.exp(log_density(model, v * m, v, x)) * v for m in grid])
    else:
        steps = np.geomspace(1e-5, 1e4, 2000)
        grid = np.r_[-steps[::-1], 0.0, steps]
        dens = np.stack([np.exp(log_density(model, v + t, v, x)) for t in grid])
    mass = np.trapezoid(dens, grid, axis=0)
    assert np.all(np.abs(mass - 1.0) < 0.01), mass


@pytest.mark.parametrize("structure, shape, composed", CASES)
def test_the_likelihood_recovers_the_simulated_level(structure, shape, composed):
    x, v = _data(4000, seed=1)
    truth = _model(structure, shape, level=0.05, composed=composed)
    obs, lo, hi = sample(truth, v, np.random.default_rng(2), x)
    grid = np.geomspace(0.03, 0.08, 41)
    ll = [log_density({**truth, "level": g}, obs, v, x).sum() for g in grid]
    best = grid[int(np.argmax(ll))]
    assert abs(best / 0.05 - 1.0) < 0.08, best


def test_every_family_names_its_parameters_and_a_zero_coordinate_has_no_scale():
    assert {p.kind for s in STRUCTURES.values() for p in s.params} <= {"number", "column"}
    assert [s.name for s in STRUCTURES.values() if not s.on_inputs] == ["input"]
    assert robust_scale(np.zeros(5)) == 0.0
    assert robust_scale(np.r_[np.zeros(9), 1.0, 2.0]) > 0.0       # MAD 0: the standard deviation
    assert robust_scale(np.full(4, -3.0)) == 3.0                     # a constant: its magnitude
    with pytest.raises(ValueError, match="no scale"):
        sample(_model("homoscedastic", "gaussian"), np.zeros(5), np.random.default_rng(0))
    with pytest.raises(ValueError, match="lacks"):
        log_density({"structure": "power", "shape": "gaussian", "level": 0.1}, np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="multiplicative"):
        log_density(_model("homoscedastic", "lognormal"), np.ones(3), np.ones(3))


def test_huge_coordinates_neither_raise_nor_overflow():
    v = np.linspace(1.0, 2.0, 50) * 1e160
    assert np.isfinite(robust_scale(np.r_[np.zeros(30), v[:5]]))       # MAD 0, std fallback on huge values
    for structure in ("proportional", "power", "random", "homoscedastic"):
        model = _model(structure, "gaussian", level=0.1, composed=structure != "homoscedastic")
        obs, lo, hi = sample(model, v, np.random.default_rng(0))
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(lo)), structure
        assert np.all(np.isfinite(log_density(model, obs, v))), structure
