"""Distribution factories used to sample numerical constants and support points.

Every sampler takes an optional ``rng`` (a :class:`numpy.random.Generator`). Reproducibility is
NEVER obtained from a fixed seed (seeding is bad practice in this project); a caller threads a
single ``Generator`` through a sampling session, and exact reproduction comes from materializing
+ freezing the sampled data, not from re-seeding. When ``rng`` is omitted a process-wide
entropy ``Generator`` is used.

Naming convention: ``log_uniform`` is **natural-log** based (matches ``math``/``numpy``). The
FastSRB benchmark's ``log`` is **base-10**; that semantics is quarantined inside the ``fastsrb``
distribution (:func:`fastsrb_dist`) so it stays faithful to the published benchmark without
contaminating the native ``log_uniform``. See the package README conventions section.
"""
import math
import warnings
from decimal import Decimal
from functools import partial
from typing import Any, Callable

import numpy as np

from symbolic_data.recording import round_significant

from symbolic_data.registry import Registry

# Process-wide default Generator (entropy-seeded once). Used only when a caller does not thread
# its own Generator; it is NOT a reproducibility mechanism.
_DEFAULT_RNG = np.random.default_rng()


def _resolve_rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else _DEFAULT_RNG


def uniform_dist(
    low: float,
    high: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample uniformly from ``[low, high]`` with optional clipping.

    ``low``/``high`` may be arrays (one bound pair per column, broadcast against a 2-D
    ``size``): the per-column-params path of :func:`sampler_dist` relies on it.
    """
    low, high = np.minimum(low, high), np.maximum(low, high)
    samples = _resolve_rng(rng).uniform(low, high, size=size)
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


_TWO52 = 2.0 ** 52


def _uniform_below(rng: np.random.Generator, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A uniform integer in [0, count) per entry (1 <= count <= 2^52), by masking raw 64-bit words to the next power
    of two and redrawing the few above (each accepted with probability > 1/2); and an independent fair bit per
    entry, the first word's top bit, which the masked low bits never touch. Bit lengths below 2^53 are exact from
    frexp of the float64 value."""
    raw = rng.bit_generator.random_raw(count.size)
    coin = (raw >> np.uint64(63)).astype(np.int64)
    mask = ((np.int64(1) << np.frexp((count - 1).astype(np.float64))[1]) - 1).astype(np.uint64)
    value = (raw & mask).astype(np.int64)
    redo = np.flatnonzero(value >= count)
    while redo.size:
        value[redo] = (rng.bit_generator.random_raw(redo.size) & mask[redo]).astype(np.int64)
        redo = redo[value[redo] >= count[redo]]
    return value, coin


def _geometric_half(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` draws of g, the number of leading zero bits of an endless random bit string: P(g) = 2^-(g+1). Bits come
    52 at a time, so each word's bit length is exact from frexp."""
    g = 52 - np.frexp((rng.bit_generator.random_raw(n) >> np.uint64(12)).astype(np.float64))[1].astype(np.int64)
    more = np.flatnonzero(g == 52)  # a further word only after 52 zero bits (probability 2^-52)
    if more.size:
        g[more] += _geometric_half(rng, more.size)
    return g


def _uniform_real_nonnegative(p: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """X uniform on the real interval [p, q), 0 <= p < q < inf elementwise, rounded once to the nearest float64.

    Worked on the bit patterns, which order nonnegative floats and step by one from each float to the next. Let F be
    the pattern of the largest float at or below X. X lies in [float(F), float(F + 1)), an interval as long as the
    spacing of F's exponent field, so P(F) is proportional to that spacing, and the nearest float to X is F or F + 1
    by a fair coin. The spacing is constant inside a field (2^52 patterns) and doubles from one field to the next
    (fields 0 and 1 share the subnormal spacing). So: the field of F is chosen by length (the top field, partial; the
    bottom field, partial; the full fields between, whose index is the top one minus a geometric(1/2) draw truncated
    to the range, and g mod (c + 1) of an untruncated g is exactly that truncated law), then F is a uniform integer
    in the field's part of [p, q). Lengths are in units of the top field's spacing; exp2 of an integer is exact, and
    a length below 2^-1074 of the top field's rounds to zero."""
    n = p.size
    P = p.view(np.int64)
    Q = q.view(np.int64)
    f_bot = P >> 52
    f_top = (Q - 1) >> 52  # the field of the largest float below q
    start_top = f_top << 52
    end_bot = (f_bot + 1) << 52
    single = f_bot == f_top
    gap = f_top - f_bot - 1  # number of full fields between the two; -1 when single
    m_top = (Q - np.where(single, P, start_top)).astype(np.float64)
    shift = (np.maximum(f_top, 1) - np.maximum(f_bot, 1)).astype(np.float64)
    m_bot = (end_bot - P).astype(np.float64) * np.exp2(-shift) * ~single
    m_mid = _TWO52 * (1.0 - np.exp2(-np.maximum(gap, 0).astype(np.float64)))  # 0 when gap <= 0
    pick = rng.random(n) * (m_top + m_mid + m_bot)
    in_top = single | (pick < m_top)
    in_mid = ~in_top & (pick < m_top + m_mid)  # a product rounded up to the total falls to the bottom

    start = np.where(in_top & ~single, start_top, P)
    count = np.where(in_top, Q, end_bot) - start
    mid = np.flatnonzero(in_mid)
    if mid.size:
        field = f_top[mid] - 1 - _geometric_half(rng, mid.size) % gap[mid]
        start[mid] = field << 52
        count[mid] = 1 << 52
    offset, coin = _uniform_below(rng, count)
    return (start + offset + coin).view(np.float64)


def _uniform_real_any(lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """X uniform on the real interval [lo, hi), lo < hi finite (flat arrays), rounded once to the nearest float64:
    the general path, one value at a time through :func:`_uniform_real_nonnegative`. An interval across zero picks
    its side by length first (as a ratio, which cannot overflow), then draws that side's magnitude from zero."""
    neg = hi <= 0
    both = (lo < 0) & (hi > 0)
    with np.errstate(over="ignore"):  # a ratio past the float range means the side has probability below 1e-308
        left = both & (rng.random(lo.size) * (1.0 - hi / np.where(both, lo, -1.0)) < 1.0)
    negative = neg | left
    p = np.where(neg, -hi, lo) * ~both
    q = np.where(negative, -lo, hi)
    val = _uniform_real_nonnegative(np.abs(p), q, rng)  # abs: -0.0 has the sign bit set
    return np.where(negative, -val, val)


# Cell sizes, as exponent fields (2^(field - 1023)): at least 2^-1021 (field 2; from J = 1 on such cells hold only
# normal floats and their 2^-53 steps are floats, so every product below is exact), at least the larger bound's
# spacing (field - 52), and about 2^-20 of the box (field of (high - low) / 2, minus 18), so a box holds at most
# 2^20 whole cells and a cell index is an exact int64 product.
_CELL_MIN_FIELD = 2
_SPAN_FIELD_SHIFT = 18
_K_BITS = 43  # bits of the cell-index word: k n < 2^63 for n <= 2^20 cells
_K_MASK = (1 << _K_BITS) - 1
_TWO_M53 = 2.0 ** -53
_FOUR = np.uint64(4)


def uniform_real_dist(
    low: float,
    high: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """A real number uniform on ``[low, high)``, rounded once to the nearest float64.

    This is the value a reading of a continuous quantity gives. ``uniform`` computes ``low + (high - low) u`` with
    ``u`` on the fixed grid 2^-53 and rounds twice, which leaves trailing zero bits wherever the result's own spacing
    is finer than that grid (near zero, and below the box's top binade) and biases ties to even where sums cross a
    power of two. Here every bit of the result is what the once-rounded real gives: a last bit of 0 half the time.

    How. Cut the line into cells [S J, S (J + 1)), S a power of two, at least the spacing of the larger bound (so
    |J| < 2^53) and about 2^-20 of the box (so there are at most 2^20 whole cells in it). A real X uniform on the
    interval is: with probability (length of the two partial end cells) / (length), uniform on those; otherwise
    uniform on one of the whole cells, J a uniform integer, and uniform inside it. Inside whole cell J the floats are
    evenly spaced (no power of two lies strictly inside a cell), with spacing s = S 2^(b - 53), b the bit length of J
    (of -J - 1 for J < 0). For b >= 2 the midpoints between those floats, where rounding switches, are multiples of
    S 2^-52 from the cell's start. So X = S (J + V), V uniform on [0, 1), rounds the same as the centre of V's
    2^-52-cell, (2i + 1) 2^-53 with i uniform, which is never a midpoint: one float addition S J + S (2i + 1) 2^-53,
    of two exact products, rounds exactly that. J is Lemire's k n >> 43 for a 43-bit word k, exact in int64, with
    its rejection (probability below 2^-23). The four cells around zero (J = -2..1), the partial end cells and the
    rejected index words take the general path, :func:`_uniform_real_any` (bit patterns); for a box much wider than
    its float spacing that is a few values per million. The one approximation is the split between whole and
    partial cells, a float64 ratio of exact lengths (relative error about 1e-16).

    Rounding can give ``high`` itself (a real just below it rounds up), as ``uniform`` can. ``low``/``high`` may be
    arrays broadcast against ``size`` (the per-column-params path of :func:`sampler_dist`); ``low > high`` is read as
    ``[high, low)`` and ``low == high`` gives that value. Bounds must be finite.
    """
    generator = _resolve_rng(rng)
    shape = (size,) if np.isscalar(size) else tuple(size)
    a, b = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    if a.shape != b.shape:
        pshape = np.broadcast_shapes(a.shape, b.shape)
        a, b = np.broadcast_to(a, pshape), np.broadcast_to(b, pshape)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    big = np.maximum(-lo, hi)
    if not np.isfinite(big).all():
        raise ValueError("uniform_real needs finite bounds")
    n = math.prod(shape)
    if n == 0:
        return np.empty(shape)

    # per bound pair: the cell size, the whole cells [c_lo, c_hi) and the partial cells' share (all quotients by S
    # are exact: S is a power of two and every |bound| / S < 2^53)
    field = np.maximum((big.view(np.int64) >> 52) - 52, ((hi * 0.5 - lo * 0.5).view(np.int64) >> 52) - _SPAN_FIELD_SHIFT)
    S = (np.maximum(field, _CELL_MIN_FIELD) << 52).view(np.float64)
    lo_s, hi_s = lo / S, hi / S
    c_lo, c_hi = np.ceil(lo_s), np.floor(hi_s)
    n_cells = c_hi - c_lo
    fast = n_cells > 0  # some whole cell
    p_part = np.divide((c_lo - lo_s) + (hi_s - c_hi), hi_s - lo_s, out=np.ones_like(lo_s), where=fast)
    n_cells = np.maximum(n_cells, 1.0).astype(np.int64)
    c_lo = c_lo.astype(np.int64)

    # per value: the whole cell (Lemire), then X rounded by one addition
    raw = generator.bit_generator.random_raw(2 * n).reshape((2,) + shape)
    kn = (raw[0] >> np.uint64(64 - _K_BITS)).view(np.int64) * n_cells
    J = (kn >> _K_BITS) + c_lo
    out = J * S + ((raw[1] >> np.uint64(11)) | np.uint64(1)) * (S * _TWO_M53)
    rejected = (kn & _K_MASK) < (1 << _K_BITS) % n_cells
    partial = generator.random(shape) < p_part
    slow = partial | rejected | ((J + 2).view(np.uint64) < _FOUR)
    if slow.any():
        _uniform_real_rare(out, partial, rejected, J, lo, hi, S, fast, lo_s, hi_s, c_lo, n_cells, generator)
    if min_value is not None and max_value is not None:
        return np.clip(out, min_value, max_value)
    return out


def _uniform_real_rare(out, partial, rejected, J, lo, hi, S, fast, lo_s, hi_s, c_lo, n_cells, rng) -> None:
    """The rare values of :func:`uniform_real_dist`, in place: partial end cells, rejected cell-index words (a
    fresh exact index), and whole cells around zero."""
    pair_of = np.broadcast_to(np.arange(lo.size).reshape(lo.shape), out.shape).ravel()
    flat_out, flat_J = out.reshape(-1), J.reshape(-1).copy()
    lo_f, hi_f, S_f = lo.ravel(), hi.ravel(), S.ravel()
    flat_part = partial.reshape(-1)
    part_idx = np.flatnonzero(flat_part)
    flat_rej = rejected.reshape(-1) & ~flat_part

    # rejected index words: a fresh exact index and fraction; then every whole cell around zero goes to the
    # general path
    r = np.flatnonzero(flat_rej)
    if r.size:
        pr = pair_of[r]
        flat_J[r] = c_lo.ravel()[pr] + rng.integers(0, n_cells.ravel()[pr])
        k = (rng.bit_generator.random_raw(r.size) >> np.uint64(11)) | np.uint64(1)
        flat_out[r] = flat_J[r] * S_f[pr] + k * (S_f[pr] * _TWO_M53)
    center = np.flatnonzero(~flat_part & ((flat_J + 2).view(np.uint64) < _FOUR))
    if center.size:
        pc = pair_of[center]
        flat_out[center] = _uniform_real_any(flat_J[center] * S_f[pc], (flat_J[center] + 1) * S_f[pc], rng)

    # partial end cells: one of the two end pieces, by length (the whole interval when it holds no whole cell)
    if part_idx.size:
        p = pair_of[part_idx]
        lf, hf, Sf, whole = lo_f[p], hi_f[p], S_f[p], fast.ravel()[p]
        pl = np.where(whole, np.ceil(lo_s.ravel()[p]) - lo_s.ravel()[p], 1.0)
        ph = np.where(whole, hi_s.ravel()[p] - np.floor(hi_s.ravel()[p]), 0.0)
        first = rng.random(p.size) * (pl + ph) < pl
        a_s = np.where(~whole | first, lf, np.floor(hi_s.ravel()[p]) * Sf)
        b_s = np.where(~whole | ~first, hf, np.ceil(lo_s.ravel()[p]) * Sf)
        vals = a_s.copy()  # an empty piece is a single value (low == high)
        ok = b_s > a_s
        if ok.any():
            vals[ok] = _uniform_real_any(a_s[ok], b_s[ok], rng)
        flat_out[part_idx] = vals


def normal_dist(
    loc: float,
    scale: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a normal distribution with optional clipping.

    ``loc``/``scale`` may be arrays (one pair per column, broadcast against a 2-D
    ``size``): the per-column-params path of :func:`sampler_dist` relies on it.
    """
    scale = np.maximum(scale, 1e-9)
    samples = _resolve_rng(rng).normal(loc, scale, size=size)
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


def choice_dist(
    values: list[Any],
    weights: list[float] | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from an explicit weighted set of values.

    The categorical distribution the numeric-literal prior needs: an operator's exponent
    slot draws from a small INTEGER support (``pow``, ``rootn``) rather than a continuum,
    and a training vocabulary is an explicit set. Weights need not be normalized.

    Returns ``float64`` with the caller's ``size`` shape, like every other builtin -- the
    values are indexed into a float array rather than collected in a list comprehension, so
    a tuple ``size`` works and the input dtype does not leak (an integer or string
    ``values`` list used to come back as ``int64`` / ``<U1``).
    """
    if not values:
        raise ValueError("choice distribution needs a non-empty 'values' list")
    probabilities = None
    if weights is not None:
        if len(weights) != len(values):
            raise ValueError(
                f"choice distribution: {len(weights)} weights for {len(values)} values")
        probability_array = np.asarray(weights, dtype=np.float64)
        # NaN passes both tests below (comparisons and sum are False/NaN), so it has to be
        # rejected explicitly or it only fails later, inside numpy's own sampler.
        if not np.isfinite(probability_array).all():
            raise ValueError("choice distribution weights must all be finite")
        if (probability_array < 0).any() or probability_array.sum() <= 0:
            raise ValueError("choice distribution weights must be non-negative and sum to > 0")
        probabilities = probability_array / probability_array.sum()
    value_array = np.asarray(values, dtype=np.float64)
    indices = _resolve_rng(rng).choice(len(values), size=size, p=probabilities)
    return value_array[indices]


def grid_dist(
    low: float,
    high: float,
    step: float,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Uniform over the evenly spaced points ``low, low + step, ..., high`` (both ends included): a benchmark's
    test mesh (Keijzer 2003's ``[-3:0.01:3]``) without writing out its points."""
    if step <= 0 or high < low:
        raise ValueError(f"grid distribution needs step > 0 and high >= low, got {low}, {high}, {step}")
    n = int(round((high - low) / step)) + 1
    return np.round(low + step * _resolve_rng(rng).integers(0, n, size=size), 12)


def rounded_dist(
    base: Callable[..., np.ndarray] | dict[str, Any],
    precision: Callable[..., np.ndarray] | dict[str, Any] | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw from ``base`` and round each draw to a sampled number of decimals.

    Precision is a first-class part of a numeric-literal prior, not cosmetics: a
    description-length measure prices a literal by the bit length of its EXACT value, so
    an unrounded float64 draw denotes a rational with a ~17-digit numerator and costs an
    order of magnitude more than a structural node. Sampling the precision spreads
    literal cost across the corpus instead of pinning it at one magnitude.

    ``precision`` omitted means uniform over ``1..d`` where ``d`` is the draw's OWN full
    precision (the decimals in its shortest round-trip repr), so the full range from a
    coarse literal to the raw draw is covered without an arbitrary cap. Precision 0 is
    never used: it would collapse the float branch onto the integer support.
    """
    generator = _resolve_rng(rng)
    base_callable = get_distribution(base) if isinstance(base, dict) else base
    draws = np.asarray(base_callable(size=size, rng=generator), dtype=np.float64)
    shape = draws.shape
    flat = draws.ravel()

    precision_callable = None
    if precision is not None:
        precision_callable = get_distribution(precision) if isinstance(precision, dict) else precision

    out = np.empty(flat.size, dtype=np.float64)
    for index, value in enumerate(flat):
        value = float(value)
        # A non-finite draw has no decimal expansion: `Decimal(repr(inf)).as_tuple().exponent`
        # is the STRING 'F' (or 'n' for nan), so negating it raises. Pass it through.
        if not np.isfinite(value):
            out[index] = value
            continue
        if precision_callable is not None:
            decimals = max(
                int(round(float(np.atleast_1d(precision_callable(size=1, rng=generator))[0]))), 1)
        else:
            full = -Decimal(repr(value)).as_tuple().exponent  # type: ignore[operator]
            decimals = int(generator.integers(1, max(int(full), 1) + 1))
        # `+ 0.0` normalizes -0.0 to 0.0: a rounded small negative draw otherwise reaches
        # a consumer as negative zero, which prints as "-0.0" and denotes nothing useful.
        out[index] = round(value, decimals) + 0.0
    return out.reshape(shape)


def folded_normal_dist(
    loc: float,
    scale: float,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """|X| for X ~ N(loc, scale^2): a normal draw folded onto the non-negative half-line."""
    return np.abs(_resolve_rng(rng).normal(loc, max(scale, 1e-9), size=size))


def log_uniform_dist(
    low: float,
    high: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a (natural-log) log-uniform distribution with optional clipping."""
    low, high = min(low, high), max(low, high)
    samples = np.exp(_resolve_rng(rng).uniform(np.log(low), np.log(high), size=size))
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


def log_normal_dist(
    mean: float,
    sigma: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a log-normal distribution with optional clipping."""
    sigma = max(sigma, 1e-9)
    samples = _resolve_rng(rng).lognormal(mean, sigma, size=size)
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


def gamma_dist(
    shape: float,
    scale: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a gamma distribution with optional clipping."""
    samples = _resolve_rng(rng).gamma(shape, scale, size=size)
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


def cauchy_dist(
    loc: float = 0.0,
    scale: float = 1.0,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a Cauchy distribution with optional clipping."""
    scale = max(scale, 1e-9)
    samples = loc + scale * _resolve_rng(rng).standard_cauchy(size=size)
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


def binomial_dist(
    n: int,
    p: float,
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a binomial distribution with optional clipping."""
    samples = _resolve_rng(rng).binomial(int(n), float(p), size=size)
    if min_value is not None and max_value is not None:
        return np.clip(samples, min_value, max_value)
    return samples


def fastsrb_dist(
    low: float,
    high: float,
    base: str = "uni",
    sign: str = "pos",
    layout: str = "random",
    min_value: float | None = None,
    max_value: float | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """FastSRB-faithful variable sampling, exposed as one nestable distribution.

    Reproduces the published FastSRB recipe exactly:

    * ``base``: ``"uni"`` (uniform), ``"log"`` (**base-10** log-uniform -- this is the published
      FastSRB recipe's internal representation; note log-uniform is base-invariant, so it yields
      values identical to the native natural-log ``log_uniform`` for the same Generator), or
      ``"int"`` (uniform then rounded).
    * ``layout``: ``"random"`` (i.i.d. draws) or ``"grid"`` (``linspace`` then shuffle).
    * ``sign``: ``"pos"`` (as-is), ``"neg"`` (``-|x|``), or ``"pos_neg"`` (random sign),
      applied AFTER the base-10 exponentiation.

    ``low == high`` yields a constant fill. ``log`` requires strictly-positive bounds.
    """
    generator = _resolve_rng(rng)
    n = int(size) if np.isscalar(size) else int(np.prod(size))

    distribution = base
    integer = False
    if base == "int":
        distribution = "uni"
        integer = True
    if distribution not in {"uni", "log"}:
        raise ValueError("base must be 'uni', 'log', or 'int'")
    if sign not in {"pos", "neg", "pos_neg"}:
        raise ValueError("sign must be 'pos', 'neg', or 'pos_neg'")
    if layout not in {"random", "grid"}:
        raise ValueError("layout must be 'random' or 'grid'")
    if n < 1:
        raise ValueError("size must be at least 1")
    if layout == "grid" and n == 1:
        warnings.warn(
            "Sampling one point with layout='grid' is degenerate; consider layout='random'",
            RuntimeWarning,
            stacklevel=2,
        )

    low_f = float(low)
    high_f = float(high)
    if low_f > high_f:
        raise ValueError("low must not exceed high")

    if math.isclose(low_f, high_f):
        arr = np.full(n, high_f, dtype=float)
    else:
        if distribution == "log":
            if low_f <= 0 or high_f <= 0:
                raise ValueError("log sampling requires strictly positive bounds")
            low_val = math.log10(low_f)
            high_val = math.log10(high_f)
        else:
            low_val = low_f
            high_val = high_f
        if layout == "random":
            arr = generator.uniform(low_val, high_val, size=n)
        else:
            arr = np.linspace(low_val, high_val, n)
            generator.shuffle(arr)
        if distribution == "log":
            arr = 10.0 ** arr

    if sign == "neg":
        arr = -np.abs(arr)
    elif sign == "pos_neg":
        arr = arr * generator.choice([-1.0, 1.0], size=arr.shape)
    if integer:
        arr = np.rint(arr)

    arr = arr.astype(float, copy=False)
    if min_value is not None and max_value is not None:
        arr = np.clip(arr, min_value, max_value)
    return arr


def recorded_dist(
    base: Callable[..., np.ndarray] | dict[str, Any],
    p_full: float = 0.5,
    digits_low: int = 1,
    digits_high: int = 8,
    size: Any = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw from ``base`` and record each draw to finite precision, like a value written down.

    A share ``p_full`` keeps full precision; every other draw is rounded to ``k`` significant digits, ``k`` uniform on
    ``digits_low..digits_high``. A rounded value is exactly the double a parser reads from its printed digits
    (:mod:`symbolic_data.recording`). One digit gives round values like 2, 0.3 or 5e-4; eight digits a precisely
    known constant. A draw within one step of the largest double can round to infinity (a failed draw downstream).
    """
    if not 0.0 <= p_full <= 1.0 or not 1 <= digits_low <= digits_high:
        raise ValueError("recorded needs 0 <= p_full <= 1 and 1 <= digits_low <= digits_high")
    generator = _resolve_rng(rng)
    base_callable = get_distribution(base) if isinstance(base, dict) else base
    draws = np.asarray(base_callable(size=size, rng=generator), dtype=np.float64)
    rounded = generator.random(draws.shape) >= p_full
    digits = generator.integers(digits_low, digits_high + 1, size=draws.shape)
    return np.where(rounded, round_significant(draws, digits), draws)


BASE_DISTRIBUTIONS: dict[str, Callable[..., np.ndarray]] = {
    "uniform": uniform_dist,
    "uniform_real": uniform_real_dist,
    "normal": normal_dist,
    "folded_normal": folded_normal_dist,
    "choice": choice_dist,
    "grid": grid_dist,
    "rounded": rounded_dist,
    "recorded": recorded_dist,
    "log_uniform": log_uniform_dist,
    "log_normal": log_normal_dist,
    "gamma": gamma_dist,
    "cauchy": cauchy_dist,
    "binomial": binomial_dist,
    "fastsrb": fastsrb_dist,
}

# Extensible registry of distribution samplers, seeded from the builtins above. Custom
# distributions can be added in-process (``@DISTRIBUTIONS.register``) or across packages via
# ``symbolic_data.distributions`` entry points; either way a registered name drops into the same
# ``{"name": ..., "kwargs": ...}`` config slot as a builtin. ``BASE_DISTRIBUTIONS`` remains the
# source of truth for the builtins.
DISTRIBUTIONS = Registry("distribution", entry_point_group="symbolic_data.distributions")
for _name, _fn in BASE_DISTRIBUTIONS.items():
    DISTRIBUTIONS.register_builtin(_name, _fn)

# Bases whose parameters may be arrays (one value per column of a 2-D ``size``); the
# per-column-params path of ``sampler_dist`` is limited to these.
VECTOR_PARAM_BASES = frozenset({"uniform", "uniform_real", "normal"})

# Builtins whose entries are elementwise-iid for FIXED kwargs: one ``(n, k)`` draw is
# distributionally identical to ``k`` separate ``(n, 1)`` draws. ``fastsrb`` is excluded
# (its 'grid' layout correlates the entries of a single call).
ELEMENTWISE_IID_BASES: frozenset[Callable[..., np.ndarray]] = frozenset({
    uniform_dist, uniform_real_dist, normal_dist, choice_dist, rounded_dist, recorded_dist, log_uniform_dist,
    log_normal_dist, gamma_dist, cauchy_dist, binomial_dist,
})


def sampler_dist(
    base_dist_name: str,
    param_samplers: dict[str, Callable[..., np.ndarray]],
    base_kwargs: dict[str, Any] | None = None,
    size: Any = 1,
    rng: np.random.Generator | None = None,
    per_column_params: bool = False,
) -> np.ndarray:
    """Sample from ``base_dist_name`` after drawing its parameters from ``param_samplers``.

    ``per_column_params`` (requires a 2-D ``size=(n_rows, n_columns)`` and a base in
    ``VECTOR_PARAM_BASES``): draw one parameter set PER COLUMN, vectorized, so ``k``
    independent dimensions cost one base draw instead of ``k``. Distributionally identical
    to ``k`` separate ``size=(n_rows, 1)`` calls -- each column still gets its own
    independent parameter draw -- but the rng stream differs from the per-column loop.
    """
    if base_dist_name not in DISTRIBUTIONS:
        raise ValueError(f"Unknown base_dist_name: {base_dist_name}")

    generator = _resolve_rng(rng)
    final_kwargs = base_kwargs.copy() if base_kwargs else {}
    if per_column_params:
        if not (isinstance(size, tuple) and len(size) == 2):
            raise ValueError("per_column_params requires size=(n_rows, n_columns)")
        if base_dist_name not in VECTOR_PARAM_BASES:
            raise ValueError(
                f"per_column_params supports bases {sorted(VECTOR_PARAM_BASES)}; got {base_dist_name!r}")
        for param_name, sampler_func in param_samplers.items():
            final_kwargs[param_name] = np.asarray(
                sampler_func(size=size[1], rng=generator), dtype=np.float64)
    else:
        for param_name, sampler_func in param_samplers.items():
            final_kwargs[param_name] = sampler_func(size=1, rng=generator)[0]  # type: ignore[index]

    base_dist_func = DISTRIBUTIONS.get(base_dist_name)
    return base_dist_func(**final_kwargs, size=size, rng=generator)


def sampler_box_batch(
    prior: Callable[..., np.ndarray],
    n_cols: int,
    n_boxes: int,
    rng: np.random.Generator,
) -> "tuple[Callable[[int], np.ndarray], Callable[[int, int], np.ndarray]] | None":
    """``n_boxes`` BOXES from ``prior`` at once, drawable in row blocks.

    Returns ``(draw_all, draw_one)``: ``draw_all(m) -> (n_boxes, m, n_cols)`` draws an
    ``m``-row block for EVERY box, ``draw_one(j, m) -> (m, n_cols)`` draws a further
    block for box ``j`` alone. For a ``sampler``-form prior the per-column parameter
    sets of all boxes are drawn ONCE here, so every block belongs to its box -- rows
    are iid given the parameters, so any block schedule is distribution-identical to
    drawing each box in one piece. Elementwise-iid builtins need no shared state.
    Returns ``None`` when the prior's shape cannot be block-drawn safely (mixtures,
    unknown callables, non-vectorizable bases).
    """
    if isinstance(prior, partial):
        if prior.func is sampler_dist:
            kw = prior.keywords
            if kw.get("base_dist_name") not in VECTOR_PARAM_BASES:
                return None
            base_kwargs = dict(kw.get("base_kwargs") or {})
            params = {
                name: np.asarray(fn(size=(n_boxes, n_cols), rng=rng), dtype=np.float64)
                for name, fn in kw["param_samplers"].items()
            }
            base_fn = DISTRIBUTIONS.get(kw["base_dist_name"])

            def draw_all_sampler(m: int) -> np.ndarray:
                broadcast = {name: arr[:, None, :] for name, arr in params.items()}
                return base_fn(**base_kwargs, **broadcast, size=(n_boxes, m, n_cols), rng=rng)

            def draw_one_sampler(j: int, m: int) -> np.ndarray:
                box = {name: arr[j] for name, arr in params.items()}
                return base_fn(**base_kwargs, **box, size=(m, n_cols), rng=rng)

            return draw_all_sampler, draw_one_sampler
        if prior.func in ELEMENTWISE_IID_BASES:
            def draw_all_iid(m: int) -> np.ndarray:
                return prior(size=(n_boxes, m, n_cols), rng=rng)

            def draw_one_iid(j: int, m: int) -> np.ndarray:
                return prior(size=(m, n_cols), rng=rng)

            return draw_all_iid, draw_one_iid
    return None


def get_distribution(config: dict[str, Any]) -> Callable[..., np.ndarray]:
    """Create a distribution callable ``(size=1, rng=None) -> ndarray`` from ``config``.

    Supports builtins/registered names, the ``constant`` special form, and the ``sampler``
    nesting form (a distribution whose parameters are themselves sampled).
    """
    if "name" not in config:
        raise ValueError(f"distribution config must include a 'name' key; got keys {sorted(config)}")
    name = config["name"]
    kwargs = config.get("kwargs", {})

    if name == "constant":
        return lambda size=1, rng=None: np.full(size, kwargs["value"])

    if name in DISTRIBUTIONS:
        return partial(DISTRIBUTIONS.get(name), **kwargs)

    if name == "sampler":
        for required_key in ("base_dist_name", "param_samplers"):
            if required_key not in kwargs:
                raise ValueError(f"sampler distribution config must include a '{required_key}' key in kwargs; got kwargs keys {sorted(kwargs)}")
        resolved_samplers = {
            param_name: get_distribution(sampler_config)
            for param_name, sampler_config in kwargs["param_samplers"].items()
        }
        sampler_args = {
            "base_dist_name": kwargs["base_dist_name"],
            "param_samplers": resolved_samplers,
            "base_kwargs": kwargs.get("base_kwargs", {}),
        }
        return partial(sampler_dist, **sampler_args)

    raise ValueError(f"Unknown distribution name: {name}")
