"""``uniform_real``: a real number uniform on [low, high), rounded once to the nearest float64.

The fast path (whole cells, one float addition) carries almost every value of a wide box; the
rare branches (partial end cells, the four cells around zero, rejected cell-index words, boxes
of a few floats) are forced here by small boxes and by shrinking the module's cell and index
constants.
"""
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import chi2

import symbolic_data.distributions as D
from symbolic_data.distributions import sampler_box_batch, uniform_dist, uniform_real_dist

U = 2.0 ** -53
T = 2.0 ** -1074


def _exact_probs(lo: float, hi: float) -> dict[float, Fraction]:
    """P(result == f) for X uniform on the real [lo, hi), rounded to nearest: the length of the
    reals that round to f, within [lo, hi), over hi - lo (ties have measure zero)."""
    lo, hi = min(lo, hi), max(lo, hi)
    floats = [lo]
    while floats[-1] < hi:
        floats.append(float(np.nextafter(floats[-1], np.inf)))
    width = Fraction(hi) - Fraction(lo)
    probs = {}
    for f in floats:
        F = Fraction(f)
        below = (F + Fraction(float(np.nextafter(f, -np.inf)))) / 2
        above = (F + Fraction(float(np.nextafter(f, np.inf)))) / 2
        a, b = max(Fraction(lo), below), min(Fraction(hi), above)
        if b > a:
            probs[f] = (b - a) / width
    return probs


def _chi2_p(x: np.ndarray, probs: dict[float, Fraction]) -> float:
    support = np.array(sorted(probs))
    assert np.isin(x, support).all()
    counts = np.array([np.sum(x == f) for f in support])
    expected = np.array([float(probs[f]) for f in support]) * x.size
    return float(chi2.sf(np.sum((counts - expected) ** 2 / expected), support.size - 1))


def _bins_p(x: np.ndarray, lo: float, hi: float, bins: int = 64) -> float:
    counts = np.histogram(x, bins=bins, range=(lo, hi))[0]
    expected = x.size / bins
    return float(chi2.sf(np.sum((counts - expected) ** 2 / expected), bins - 1))


def _last_bit_zero(x: np.ndarray) -> float:
    return float(np.mean((np.abs(x).view(np.uint64) & np.uint64(1)) == 0))


@pytest.mark.parametrize("lo,hi", [
    (1 - 3 * U, 1 + 4 * U),                   # a partial cell below a power of two
    (-1 - 4 * U, -1 + 3 * U),                 # its mirror
    (1 + 4 * U, 1 - 3 * U),                   # reversed bounds
    (-3 * T, 5 * T),                          # subnormal, across zero
    (0.0, 16 * T),                            # subnormal, from zero
    (2.0 ** -1022 - 3 * T, 2.0 ** -1022 + 6 * T),  # subnormal/normal edge
    (2.0 ** -968 * (1 - 3 * U), 2.0 ** -968 * (1 + 4 * U)),  # cells at the exact-products limit
])
def test_small_boxes_match_the_exact_distribution(lo: float, hi: float) -> None:
    x = uniform_real_dist(lo, hi, size=100_000, rng=np.random.default_rng(1))
    assert _chi2_p(x, _exact_probs(lo, hi)) > 1e-4


@pytest.mark.parametrize("lo,hi", [(0.0, 1.0), (-20.0, 30.0), (1e-3, 2e-3)])
def test_last_bit_is_fair_where_twice_rounded_uniform_is_not(lo: float, hi: float) -> None:
    rng = np.random.default_rng(2)
    assert abs(_last_bit_zero(uniform_real_dist(lo, hi, size=200_000, rng=rng)) - 0.5) < 0.006
    assert _last_bit_zero(uniform_dist(lo, hi, size=200_000, rng=rng)) > 0.6


def test_broadcast_boxes_stay_in_range_and_keep_shape() -> None:
    rng = np.random.default_rng(3)
    lo, hi = 10 * rng.standard_cauchy((4, 1, 17)), 10 * rng.standard_cauchy((4, 1, 17))
    x = uniform_real_dist(lo, hi, size=(4, 32, 17), rng=rng)
    assert x.shape == (4, 32, 17) and x.dtype == np.float64
    assert ((x >= np.minimum(lo, hi)) & (x <= np.maximum(lo, hi))).all()


def test_low_equal_high_and_bad_bounds() -> None:
    rng = np.random.default_rng(4)
    assert (uniform_real_dist(2.5, 2.5, size=10, rng=rng) == 2.5).all()
    mixed = uniform_real_dist(np.array([2.5, 0.0]), np.array([2.5, 1.0]), size=(100, 2), rng=rng)
    assert (mixed[:, 0] == 2.5).all() and ((mixed[:, 1] >= 0) & (mixed[:, 1] <= 1)).all()
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError):
            uniform_real_dist(0.0, bad, size=3, rng=rng)
    assert uniform_real_dist(0.0, 1.0, size=(0, 3), rng=rng).shape == (0, 3)


def test_clipping() -> None:
    x = uniform_real_dist(0.0, 10.0, min_value=2.0, max_value=3.0, size=1000, rng=np.random.default_rng(5))
    assert x.min() == 2.0 and x.max() == 3.0


def test_rejected_index_words_are_redrawn_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    # 21-bit index words against up to 2^20 cells: about a third of the words are rejected
    monkeypatch.setattr(D, "_K_BITS", 21)
    monkeypatch.setattr(D, "_K_MASK", (1 << 21) - 1)
    lo, hi = 0.5, 0.5 + 0.75 * 2.0 ** -1
    x = uniform_real_dist(lo, hi, size=400_000, rng=np.random.default_rng(6))
    assert _bins_p(x, lo, hi) > 1e-4
    assert abs(_last_bit_zero(x) - 0.5) < 0.005
    # cells of 2^-21, 3 * 2^18 of them: without the rejection, Lemire's index puts 3, 3 and 2 of
    # every 8 words on the cells with index 0, 1, 2 mod 3
    shares = np.bincount(np.floor(x * 2.0 ** 21).astype(np.int64) % 3, minlength=3) / x.size
    assert np.abs(shares - 1 / 3).max() < 0.005


def test_partial_cells_take_the_general_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # cells as large as the box: nearly every value lies in a partial end cell
    monkeypatch.setattr(D, "_SPAN_FIELD_SHIFT", -2)
    lo, hi = 0.3, 2.9
    x = uniform_real_dist(lo, hi, size=200_000, rng=np.random.default_rng(7))
    assert _bins_p(x, lo, hi) > 1e-4
    assert abs(_last_bit_zero(x) - 0.5) < 0.006
    assert _chi2_p(uniform_real_dist(1 - 3 * U, 1 + 4 * U, size=50_000, rng=np.random.default_rng(8)),
                   _exact_probs(1 - 3 * U, 1 + 4 * U)) > 1e-4


def test_cells_around_zero_take_the_general_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # eight cells across [-1, 1): the four around zero carry half the values
    monkeypatch.setattr(D, "_SPAN_FIELD_SHIFT", 2)
    x = uniform_real_dist(-1.0, 1.0, size=200_000, rng=np.random.default_rng(9))
    assert _bins_p(x, -1.0, 1.0) > 1e-4
    assert abs(_last_bit_zero(x) - 0.5) < 0.006
    tiny = np.mean(np.abs(x) < 2.0 ** -10)  # 2^-10 of the box, all of it in the general path
    assert abs(tiny - 2.0 ** -10) < 4 * np.sqrt(2.0 ** -10 / x.size)


def test_box_batch_draws_each_column_from_its_own_bounds() -> None:
    from functools import partial

    from symbolic_data.distributions import sampler_dist

    def column_bounds(size, rng, offset):  # column c of every box: [c, c + 1)
        return np.broadcast_to(np.arange(size[-1], dtype=np.float64) + offset, size)

    prior = partial(sampler_dist, base_dist_name="uniform_real",
                    param_samplers={"low": partial(column_bounds, offset=0.0),
                                    "high": partial(column_bounds, offset=1.0)})
    draw_all, draw_one = sampler_box_batch(prior, n_cols=5, n_boxes=3, rng=np.random.default_rng(10))
    probes, rest = draw_all(32), draw_one(1, 100)
    assert probes.shape == (3, 32, 5) and rest.shape == (100, 5)
    for block in (probes.reshape(-1, 5), rest):
        assert ((block >= np.arange(5)) & (block <= np.arange(5) + 1)).all()
