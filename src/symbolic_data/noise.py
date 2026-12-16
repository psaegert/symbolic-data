"""The measurement-noise mixture: a post-accept capability of every source.

One noise definition shared by training and evaluation: the mixture lives here, next to
the sampling it augments, so a training pipeline and an evaluation harness can never
drift apart on what a noise level means. It is applied strictly AFTER support
acceptance -- the expression prior is shaped by rejection sampling over CLEAN values
only, and noise never feeds back into acceptance. The one deliberate exception: a
noised instance that goes non-finite at the storage width is rejected outright (measured on
the v24 training prior: 5e-5 of instance-draws, confined to targets already within
~1.3x of the boundary -- the prior perturbation is bounded by that rate).

Config form (``sampling.noise`` as a mapping; every key is REQUIRED -- priors are
pinned explicitly, never defaulted):

.. code-block:: yaml

    sampling:
      noise:
        p_clean: 0.30                  # exact point mass at zero noise
        types: {additive: 0.5, multiplicative: 0.5}
        level: [1.0e-4, 0.3]           # lambda ~ LogUniform(lo, hi)
        outliers:
          p_instance: 0.10                    # orthogonal channel: instances contaminated at all
          rate: {name: beta, a: 1.0, b: 9.0}  # contamination fraction within the instance
          magnitude: {name: lognormal, median: 5.0, sigma: 1.4}   # kappa, in `scale` units
          scale: neighbour                    # what kappa is measured against
          sign: {mixed: 0.5, up: 0.25, down: 0.25}                # per problem
          min_count: 1                        # a contaminated instance carries >= 1 outlier

``level`` accepts the ``[lo, hi]`` pair (log-uniform), ``{name: loguniform, lo, hi}`` (the same), or
``{name: power, lo, hi, exponent}``: a density proportional to ``lambda ** exponent`` on ``[lo, hi]``, so
``exponent: -1`` is log-uniform and an exponent above -1 puts more weight on the larger levels. The ``x`` block's
``level`` takes the same forms.

``rate`` and ``magnitude`` accept either a named family -- ``uniform``, ``loguniform``,
``beta`` (a, b), ``lognormal`` (median, sigma) -- or the legacy ``[lo, hi]`` pair, which
means Uniform for a rate and LogUniform for a magnitude. ``scale``, ``sign`` and
``min_count`` are optional and default to the behaviour before 0.16.0, which added them,
so a config written before then still produces byte-identical data.

The ``scale`` choice is the consequential one. ``mad`` measures kappa against
``1.4826 * MAD(y)`` -- the spread of the SIGNAL -- which makes an outlier's difficulty an
accident of how much ``f`` varies on the sampled support (measured: a 60x swing across
problems, and a median displacement of roughly 3,000 residual sigma, where the robust
statistics literature places outliers at 1-25). ``neighbour`` measures it against what the
nearest neighbour in x fails to predict: it recovers the observation-noise scale when noise
dominates, and stays finite and meaningful on clean data, where it reports how much y moves
between adjacent points. Priors chosen from Kennedy et al. (2017) and
Oztuerk & Karabatsos (2017) for the rate, Hogg, Bovy & Lang (2010) for a log-scaled
magnitude, and Hoeting, Raftery & Madigan (1996) for the at-least-one convention.

Per-instance semantics: ONE ``(type, lambda)`` draw applies to the support and
validation targets alike. Additive noise is ``N(0, (lambda*s)^2)`` with
``s = 1.4826 * MAD`` of the clean support+validation targets -- the robust scale keeps
contamination relative to the typical spread, not the extremes. Multiplicative noise is
``y * (1 + eps)``, ``eps ~ N(0, lambda^2)``. The outlier channel adds
``sign * kappa * s`` at Bernoulli(r) points on top of either (or of a clean draw), and
is skipped when ``s == 0`` -- a constant target has no spread to deviate from. All
arithmetic runs in float64 and stays there. The scalar ``noise:``
config form keeps its legacy semantics (additive, std-scaled) untouched in
:mod:`symbolic_data.source`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Collection, Mapping

import numpy as np

from symbolic_data import noise_registry
from symbolic_data.noise_addition import ADDITIONS, add_once
from symbolic_data.noise_registry import SHAPES, STRUCTURES, robust_scale, standardized_shape
from symbolic_data.numeric import STORAGE_DTYPE

__all__ = ["Distribution", "NoiseSpec", "NoiseResult", "apply_noise", "apply_noise_full", "standardized_shape"]

_TYPE_NAMES = ("additive", "multiplicative")


#: The distribution families a noise prior may name. Each is (n_params, sampler).
_FAMILIES = {
    "uniform": ("lo", "hi"),
    "loguniform": ("lo", "hi"),
    "beta": ("a", "b"),
    "lognormal": ("median", "sigma"),
}


@dataclass(frozen=True)
class Distribution:
    """A named scalar prior. One internal representation; two config spellings."""

    name: str
    params: tuple[float, float]

    def draw(self, rng: np.random.Generator, size: Any = None) -> Any:
        a, b = self.params
        if self.name == "uniform":
            return rng.uniform(a, b, size=size)
        if self.name == "loguniform":
            return np.exp(rng.uniform(np.log(a), np.log(b), size=size))
        if self.name == "beta":
            return rng.beta(a, b, size=size)
        if self.name == "lognormal":
            return np.exp(np.log(a) + b * rng.standard_normal(size=size))
        raise AssertionError(f"unreachable distribution {self.name!r}")  # pragma: no cover


def _distribution(raw: Any, key: str, *, legacy: str) -> Distribution:
    """Parse a prior given either as ``{name: ..., ...}`` or as a legacy ``[lo, hi]`` pair.

    The pair form is what every config written before 0.16.0 uses; it maps onto
    ``legacy`` (uniform for rates, log-uniform for magnitudes) so those configs keep
    producing byte-identical data. New configs should name the family explicitly.
    """
    if isinstance(raw, Mapping):
        if "name" not in raw:
            raise ValueError(f"noise.{key} mapping needs a 'name' (got {raw!r})")
        name = str(raw["name"])
        if name not in _FAMILIES:
            raise ValueError(f"noise.{key} unknown distribution {name!r}; "
                             f"expected one of {sorted(_FAMILIES)}")
        wanted = _FAMILIES[name]
        if set(raw) != {"name", *wanted}:
            raise ValueError(f"noise.{key} family {name!r} takes exactly {list(wanted)} "
                             f"(got {sorted(set(raw) - {'name'})})")
        values = tuple(float(raw[k]) for k in wanted)
        if not all(np.isfinite(v) for v in values):
            raise ValueError(f"noise.{key} parameters must be finite (got {raw!r})")
        if name in ("uniform", "loguniform"):
            lo, hi = values
            if lo > hi or (name == "loguniform" and lo <= 0.0):
                raise ValueError(f"noise.{key} needs {'0 < ' if name == 'loguniform' else ''}lo <= hi "
                                 f"(got {raw!r})")
        elif name == "beta":
            if values[0] <= 0.0 or values[1] <= 0.0:
                raise ValueError(f"noise.{key} beta needs a > 0 and b > 0 (got {raw!r})")
        elif name == "lognormal":
            if values[0] <= 0.0 or values[1] <= 0.0:
                raise ValueError(f"noise.{key} lognormal needs median > 0 and sigma > 0 (got {raw!r})")
        return Distribution(name=name, params=values)
    return Distribution(name=legacy, params=_bounds(raw, key, positive=True))


def _bounds(raw: Any, key: str, *, positive: bool) -> tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"noise.{key} must be a [lo, hi] pair (got {raw!r})")
    lo, hi = float(raw[0]), float(raw[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi or (positive and lo <= 0.0):
        raise ValueError(f"noise.{key} needs finite {'0 < ' if positive else ''}lo <= hi (got {raw!r})")
    return lo, hi


def _probability(raw: Any, key: str) -> float:
    p = float(raw)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"noise.{key} must be a probability in [0, 1] (got {raw!r})")
    return p


@dataclass(frozen=True)
class NoiseSpec:
    """The parsed mixture prior (see the module docstring for the config form)."""

    p_clean: float
    type_names: tuple[str, ...]
    type_weights: tuple[float, ...]
    level: tuple[float, float]
    outlier_p_instance: float
    outlier_rate: Distribution
    outlier_magnitude: Distribution
    #: 'mad' = kappa is in units of 1.4826*MAD(y), the spread of the SIGNAL (legacy).
    #: 'neighbour' = units of what the nearest neighbour in x fails to predict, which
    #: recovers the residual scale when noise dominates and stays finite when it does not.
    outlier_scale: str = "mad"
    #: (mixed, up, down) per PROBLEM. Legacy is fully mixed: an independent sign per point.
    outlier_sign: tuple[float, float, float] = (1.0, 0.0, 0.0)
    #: Floor on the realized outlier count once an instance is marked contaminated. 0 keeps
    #: the legacy Bernoulli draw (which frequently yields no outlier at all at small n);
    #: 1 conditions the count on being at least one.
    outlier_min_count: int = 0
    #: The structure x shape model (see apply_noise_full). None <=> the ``types`` form.
    structure: "StructureSpec | None" = None
    shape: "ShapeSpec | None" = None
    #: Errors in x (None <=> x is never noised) and exact error bars (None <=> none are reported).
    x: "XNoiseSpec | None" = None
    error_bars: "ErrorBarSpec | None" = None
    #: How a noise draw is added to its value (symbolic_data.noise_addition): 'float' adds the noise as a double
    #: (two roundings); 'once_rounded' adds a real noise with one rounding. Outliers follow it.
    addition: str = "float"
    #: The level's density on ``level`` is proportional to ``lambda ** level_exponent``; -1 is log-uniform.
    level_exponent: float = -1.0

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> "NoiseSpec":
        """Validate a ``sampling.noise`` mapping; every key required, unknown keys refused.

        Two forms. The ``types`` form: ``{p_clean, types, level, outliers}``. The structure x shape form:
        ``{p_clean, level, outliers, structure, shape}`` plus the optional ``x`` and ``error_bars`` blocks, every key
        inside them required. ``types`` and ``structure``/``shape`` exclude each other."""
        if "structure" in raw or "shape" in raw:
            required, optional = {"p_clean", "level", "outliers", "structure", "shape"}, {"x", "error_bars", "addition"}
        else:
            required, optional = {"p_clean", "types", "level", "outliers"}, set()
        if not required <= set(raw) or set(raw) - required - optional:
            missing, unknown = required - set(raw), set(raw) - required - optional
            raise ValueError(f"noise spec: missing keys {sorted(missing)}, unknown keys {sorted(unknown)} "
                             f"(all of {sorted(required)} are required; priors are pinned, never defaulted)")
        types = raw.get("types", {"additive": 1.0})
        if not isinstance(types, Mapping) or not types or not set(types) <= set(_TYPE_NAMES):
            raise ValueError(f"noise.types must be a non-empty mapping over {_TYPE_NAMES} (got {types!r})")
        weights = np.array([float(types[name]) for name in types], dtype=np.float64)
        if np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
            raise ValueError(f"noise.types weights must be positive (got {types!r})")
        outliers = raw["outliers"]
        required_outliers = {"p_instance", "rate", "magnitude"}
        optional_outliers = {"scale", "sign", "min_count"}
        if not isinstance(outliers, Mapping) or not required_outliers <= set(outliers):
            raise ValueError(f"noise.outliers must carry at least {sorted(required_outliers)} (got {outliers!r})")
        unknown = set(outliers) - required_outliers - optional_outliers
        if unknown:
            raise ValueError(f"noise.outliers unknown keys {sorted(unknown)}; "
                             f"optional keys are {sorted(optional_outliers)}")
        scale_mode = str(outliers.get("scale", "mad"))
        if scale_mode not in ("mad", "neighbour"):
            raise ValueError(f"noise.outliers.scale must be 'mad' or 'neighbour' (got {scale_mode!r})")
        sign_raw = outliers.get("sign", {"mixed": 1.0})
        if not isinstance(sign_raw, Mapping) or not set(sign_raw) <= {"mixed", "up", "down"} or not sign_raw:
            raise ValueError(f"noise.outliers.sign must be a mapping over "
                             f"{{'mixed','up','down'}} (got {sign_raw!r})")
        sign_w = np.array([float(sign_raw.get(k, 0.0)) for k in ("mixed", "up", "down")], dtype=np.float64)
        if np.any(sign_w < 0.0) or not np.all(np.isfinite(sign_w)) or sign_w.sum() <= 0.0:
            raise ValueError(f"noise.outliers.sign weights must be non-negative and not all zero "
                             f"(got {sign_raw!r})")
        min_count = int(outliers.get("min_count", 0))
        if min_count < 0:
            raise ValueError(f"noise.outliers.min_count must be >= 0 (got {min_count})")
        addition = raw.get("addition", "float")
        if addition not in ADDITIONS:
            raise ValueError(f"noise.addition must be one of {list(ADDITIONS)} (got {addition!r})")
        level, level_exponent = _level(raw["level"], "level")
        return cls(
            p_clean=_probability(raw["p_clean"], "p_clean"),
            type_names=tuple(types),
            type_weights=tuple(weights / weights.sum()),
            level=level,
            outlier_p_instance=_probability(outliers["p_instance"], "outliers.p_instance"),
            outlier_rate=_distribution(outliers["rate"], "outliers.rate", legacy="uniform"),
            outlier_magnitude=_distribution(outliers["magnitude"], "outliers.magnitude",
                                            legacy="loguniform"),
            outlier_scale=scale_mode,
            outlier_sign=tuple(sign_w / sign_w.sum()),
            outlier_min_count=min_count,
            structure=StructureSpec.parse(raw["structure"]) if "structure" in raw else None,
            shape=ShapeSpec.parse(raw["shape"]) if "shape" in raw else None,
            x=XNoiseSpec.parse(raw["x"]) if "x" in raw else None,
            error_bars=ErrorBarSpec.parse(raw["error_bars"]) if "error_bars" in raw else None,
            addition=str(addition),
            level_exponent=level_exponent,
        )


#: The families a level prior may name, with their keys.
_LEVEL_FAMILIES = {"loguniform": {"name", "lo", "hi"}, "power": {"name", "lo", "hi", "exponent"}}


def _level(raw: Any, key: str) -> tuple[tuple[float, float], float]:
    """Parse a level prior into ``(bounds, exponent)``: the ``[lo, hi]`` pair and ``{name: loguniform, lo, hi}``
    are log-uniform (exponent -1); ``{name: power, lo, hi, exponent}`` has density proportional to
    ``level ** exponent`` on ``[lo, hi]``."""
    if not isinstance(raw, Mapping):
        return _bounds(raw, key, positive=True), -1.0
    name = raw.get("name")
    if name not in _LEVEL_FAMILIES:
        raise ValueError(f"noise.{key} mapping needs a 'name' in {sorted(_LEVEL_FAMILIES)} (got {raw!r})")
    if set(raw) != _LEVEL_FAMILIES[name]:
        raise ValueError(f"noise.{key} family {name!r} takes exactly {sorted(_LEVEL_FAMILIES[name] - {'name'})} "
                         f"(got {sorted(set(raw) - {'name'})})")
    bounds = _bounds([raw["lo"], raw["hi"]], key, positive=True)
    exponent = float(raw.get("exponent", -1.0))
    if not np.isfinite(exponent):
        raise ValueError(f"noise.{key} exponent must be finite (got {raw['exponent']!r})")
    return bounds, exponent


def _draw_log_level(rng: np.random.Generator, bounds: tuple[float, float], exponent: float) -> float:
    """The log of a level drawn from the density proportional to ``level ** exponent`` on ``bounds``, by the
    inverse CDF (one uniform). The log level's density is proportional to ``exp(slope * log level)`` with
    ``slope = exponent + 1``; slope 0 is the log-uniform draw, unchanged."""
    log_lo, log_hi = np.log(bounds[0]), np.log(bounds[1])
    slope = exponent + 1.0
    if slope == 0.0:
        return float(rng.uniform(log_lo, log_hi))
    u, width = float(rng.uniform()), float(log_hi - log_lo)
    if slope > 0.0:     # measured from the top, so exp never overflows
        return float(log_hi + np.log1p((1.0 - u) * np.expm1(-slope * width)) / slope)
    return float(log_lo + np.log1p(u * np.expm1(slope * width)) / slope)


def _draw_level(rng: np.random.Generator, bounds: tuple[float, float], exponent: float) -> float:
    """A level from the density proportional to ``level ** exponent`` on ``bounds`` (-1: log-uniform)."""
    if exponent == -1.0:
        return float(_log_uniform(rng, bounds))
    return float(np.exp(_draw_log_level(rng, bounds, exponent)))


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float], size: Any = None) -> Any:
    return np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]), size=size))


def _neighbour_scale(x: np.ndarray, y: np.ndarray) -> float:
    """Spread of nearest-neighbour differences in y: what the neighbours fail to predict.

    Measured on CLEAN y, before anything is injected. Nearest neighbour is taken in the
    full x-space (a KD-tree; measured at 0.45% of the per-instance generation budget on the
    median problem), so no ordering or projection is needed and it behaves identically in
    any dimension. The /sqrt(2) undoes the inflation from differencing two independent draws,
    so when observation noise dominates this recovers its standard deviation -- the scale the
    robust-statistics literature measures thresholds in. When the data is clean it does NOT
    collapse to zero; it reports how much y moves between adjacent points, which is exactly
    what limits detectability there.

    Returns 0.0 when the support is too small to have neighbours; the caller falls back.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size < 4 or x.shape[0] != y.size:
        return 0.0
    finite = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x, y = x[finite], y[finite]
    if y.size < 4:
        return 0.0
    from scipy.spatial import cKDTree

    _, idx = cKDTree(x).query(x, k=2)
    d = y - y[idx[:, 1]]
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)


def _outlier_positions(
        n: int, rate: float, min_count: int, rng: np.random.Generator) -> np.ndarray:
    """Which points the outlier channel touches.

    The count is Binomial(n, rate), CONDITIONED on being at least ``min_count`` -- the
    conditioning is a redraw, not a clamp, so it renormalizes the distribution instead of
    piling every empty draw onto a spike at one. Positions are then uniform without
    replacement. Under the legacy ``min_count=0`` this is exactly the old per-point
    Bernoulli in distribution.
    """
    mask = np.zeros(n, dtype=bool)
    if n <= 0:
        return mask
    if min_count <= 0:
        # The original per-point Bernoulli, kept verbatim: same draws, same stream, so a
        # config written before the count was conditioned reproduces bit for bit.
        return rng.random(n) < rate
    k = int(rng.binomial(n, rate))
    if min_count > 0:
        floor = min(min_count, n)
        for _ in range(64):
            if k >= floor:
                break
            k = int(rng.binomial(n, rate))
        k = max(k, floor)
    if k <= 0:
        return mask
    mask[rng.choice(n, size=k, replace=False)] = True
    return mask


def apply_noise(
        spec: NoiseSpec,
        y_support: np.ndarray,
        y_validation: np.ndarray,
        rng: np.random.Generator,
        x_support: np.ndarray | None = None,
        x_validation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """One per-instance draw of the mixture, applied to both target arrays.

    Returns ``(y_support_noisy, y_validation_noisy, outlier_mask_support,
    outlier_mask_validation, draw)`` -- noisy targets at the storage width, bool masks marking
    exactly the points the outlier channel touched (the generative label, not a
    statistical judgment), and the realized-noise provenance ``draw`` stored on the
    Problem. Returns ``None`` when a noised array goes non-finite at the storage width:
    the caller rejects the trial.
    """
    ys64 = np.asarray(y_support, dtype=np.float64)
    yv64 = np.asarray(y_validation, dtype=np.float64)
    clean = np.concatenate([ys64.ravel(), yv64.ravel()])
    scale = 1.4826 * float(np.median(np.abs(clean - np.median(clean)))) if clean.size else 0.0

    if rng.random() < spec.p_clean:
        kind, level = "clean", 0.0
    else:
        kind = spec.type_names[int(rng.choice(len(spec.type_names), p=spec.type_weights))]
        level = _draw_level(rng, spec.level, spec.level_exponent)
    # The outlier ruler. 'mad' measures the shove against the spread of the SIGNAL, which
    # makes its difficulty an accident of how much f happens to vary (measured: a 60x swing,
    # and a median displacement of ~3000 residual sigma -- far outside anything the
    # literature calls an outlier). 'neighbour' measures it against what the neighbouring
    # points fail to predict, so kappa means the same thing on every problem.
    outlier_scale = scale
    if spec.outlier_scale == "neighbour":
        nn = _neighbour_scale(x_support, ys64) if x_support is not None else 0.0
        # Too few points to have neighbours: fall back rather than skip the channel.
        outlier_scale = nn if nn > 0.0 else scale

    rate = 0.0
    sign_mode = "mixed"
    if outlier_scale > 0.0 and rng.random() < spec.outlier_p_instance:
        rate = float(np.clip(spec.outlier_rate.draw(rng), 0.0, 1.0))
        # ONE sign decision per problem, drawn here so the support and validation arrays
        # agree: a physical fault has a direction, and every real mechanism the literature
        # measured is one-sided. 'mixed' keeps the independent per-point sign.
        if spec.outlier_sign != (1.0, 0.0, 0.0):
            # Skipped entirely under the legacy all-mixed prior so its RNG stream is untouched.
            sign_mode = ("mixed", "up", "down")[int(rng.choice(3, p=spec.outlier_sign))]

    arrays: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for y64 in (ys64, yv64):
        noisy = y64.copy()
        if kind == "additive":
            noisy = noisy + rng.normal(0.0, level * scale, size=noisy.shape)
        elif kind == "multiplicative":
            noisy = noisy * (1.0 + rng.normal(0.0, level, size=noisy.shape))
        mask = np.zeros(noisy.shape, dtype=bool)
        if rate > 0.0 and noisy.size:
            flat = _outlier_positions(noisy.size, rate, spec.outlier_min_count, rng)
            mask = flat.reshape(noisy.shape)
            kappa = np.asarray(spec.outlier_magnitude.draw(rng, size=noisy.shape), dtype=np.float64)
            if sign_mode == "up":
                sign = np.ones(noisy.shape)
            elif sign_mode == "down":
                sign = -np.ones(noisy.shape)
            else:
                sign = np.where(rng.random(noisy.shape) < 0.5, -1.0, 1.0)
            noisy = np.where(mask, noisy + sign * kappa * outlier_scale, noisy)
        # The guard STAYS, at the storage boundary rather than an f32 one: a multiplicative
        # draw and the outlier shove MULTIPLY, so they can still carry a finite clean target
        # past the f64 range, and that overflow warns in the arithmetic above -- which is the
        # condition being tested for, not a bug, hence the suppression. What is gone is
        # rejecting a draw for overflowing a format nothing downstream uses.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stored = noisy.astype(STORAGE_DTYPE)
            finite = bool(np.all(np.isfinite(stored))) if stored.size else True
        if not finite:
            return None
        arrays.append(stored)
        masks.append(mask)

    draw = {"type": kind, "level": level, "outlier_rate": rate, "scale": scale,
            "outlier_scale": outlier_scale, "outlier_sign": sign_mode}
    return arrays[0], arrays[1], masks[0], masks[1], draw


# ---------------------------------------------------------------------------------------------------------------------
# The structure x shape model. The families -- what each structure and shape means, its parameters, its
# exact bars and its likelihood -- live in symbolic_data.noise_registry; this section is the PRIOR over them and the
# per-instance draw.
#
# One instance draws, in order (every probability below is a spec key):
#   * clean with p_clean; else y is noised: a structure, a shape (and their parameters), a level, a composed floor;
#   * a bar-reporting STYLE for the whole dataset: none / y only / every noised coordinate / ragged (each noised
#     coordinate on its own coin). Reporting is a property of the dataset, so the coordinates' bars are not
#     independent: a dataset that reports x errors almost always reports y errors too;
#   * errors in x with p_instance: an instance RATE r ~ Beta (mean, concentration) and each observed column noised
#     with probability r (at least one) -- beta-binomial, so "every input carries errors" is common, not a product
#     of coin flips. With p_shared_model all noised columns share one structure x shape model (one instrument);
#     their levels always share an instance level (log-uniform) with a reflected log-normal jitter per column, which
#     keeps each column's level marginal log-uniform. Realized x errors stay independent across columns and of y;
#   * outliers on y (orthogonal, as in the ``types`` form).
# Columns: ``x_observed`` (default: all) are the inputs the observer sees. Errors in x and the ``input`` structure
# range over them only, and exchangeably, so noise never tells a column the law uses from one it ignores.
# ---------------------------------------------------------------------------------------------------------------------
_BAR_STYLES = ("none", "y_only", "all", "ragged")


def _weights(raw: Any, key: str, names: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[float, ...]]:
    if not isinstance(raw, Mapping) or not raw or not set(raw) <= set(names):
        raise ValueError(f"noise.{key} must be a non-empty mapping over {names} (got {raw!r})")
    w = np.array([float(raw[n]) for n in raw], dtype=np.float64)
    if np.any(w < 0.0) or not np.all(np.isfinite(w)) or w.sum() <= 0.0:
        raise ValueError(f"noise.{key} weights must be non-negative and not all zero (got {raw!r})")
    keep = w > 0.0
    return tuple(n for n, k in zip(raw, keep) if k), tuple(w[keep] / w[keep].sum())


def _exact_keys(raw: Any, key: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != keys:
        got = sorted(raw) if isinstance(raw, Mapping) else raw
        raise ValueError(f"noise.{key} needs exactly the keys {sorted(keys)} (got {got!r}); priors are pinned")
    return raw


@dataclass(frozen=True)
class StructureSpec:
    names: tuple[str, ...]
    weights: tuple[float, ...]
    power_exponent: tuple[float, float]     # p ~ Uniform
    input_slope: tuple[float, float]        # a ~ Uniform
    random_log_sd: tuple[float, float]      # r ~ Uniform
    p_composed: float

    @classmethod
    def parse(cls, raw: Any) -> "StructureSpec":
        raw = _exact_keys(raw, "structure", {"weights", "power_exponent", "input_slope", "random_log_sd", "p_composed"})
        names, weights = _weights(raw["weights"], "structure.weights", tuple(STRUCTURES))
        p_composed = _probability(raw["p_composed"], "structure.p_composed")
        spec = cls(names, weights, _bounds(raw["power_exponent"], "structure.power_exponent", positive=True),
                   _bounds(raw["input_slope"], "structure.input_slope", positive=False),
                   _bounds(raw["random_log_sd"], "structure.random_log_sd", positive=True), p_composed)
        for coordinate in ("y", "x"):
            mass = spec.value_dependent_mass(coordinate)
            if p_composed > 0.0 and p_composed > mass + 1e-12:
                raise ValueError(
                    f"noise.structure.p_composed {p_composed} exceeds the value-dependent structures' weight {mass:.4g}"
                    f" for {coordinate}: a composed coordinate needs one, and the stated structure weights stay the "
                    f"realized shares")
        return spec

    def _effective(self, coordinate: str) -> tuple[tuple[str, ...], np.ndarray]:
        keep = [coordinate == "y" or STRUCTURES[n].on_inputs for n in self.names]
        names = tuple(n for n, k in zip(self.names, keep) if k)
        w = np.asarray(self.weights, dtype=np.float64)[np.asarray(keep, dtype=bool)]
        if not names:
            return ("homoscedastic",), np.ones(1)
        return names, w / w.sum()

    def value_dependent_mass(self, coordinate: str = "y") -> float:
        """Probability that a draw for this coordinate is value-dependent (the structures a floor can compose with)."""
        names, w = self._effective(coordinate)
        return float(sum(wi for n, wi in zip(names, w) if STRUCTURES[n].value_dependent))

    def p_composed_given_value_dependent(self, coordinate: str = "y") -> float:
        """``p_composed`` is the composed share of ALL noised coordinates; a floor composes with value-dependent draws
        only, so they compose at this conditional rate and the stated structure weights remain the realized shares."""
        mass = self.value_dependent_mass(coordinate)
        return 0.0 if mass <= 0.0 else min(1.0, self.p_composed / mass)

    def draw(self, rng: np.random.Generator, coordinate: str = "y") -> tuple[str, dict[str, float]]:
        names, w = self._effective(coordinate)
        name = names[int(rng.choice(len(names), p=w))]
        params: dict[str, float] = {}
        if name == "power":
            params["power_exponent"] = float(rng.uniform(*self.power_exponent))
        elif name == "input":
            params["input_slope"] = float(rng.uniform(*self.input_slope))   # the column is chosen from the data
        elif name == "random":
            params["random_log_sd"] = float(rng.uniform(*self.random_log_sd))
        return name, params


@dataclass(frozen=True)
class ShapeSpec:
    names: tuple[str, ...]
    weights: tuple[float, ...]
    student_t_df: tuple[float, float]               # LogUniform
    skew_normal_alpha: tuple[float, float]          # |alpha| ~ Uniform, sign 50/50
    asymmetric_laplace_kappa: tuple[float, float]   # LogUniform

    @classmethod
    def parse(cls, raw: Any) -> "ShapeSpec":
        raw = _exact_keys(raw, "shape", {"weights", "student_t_df", "skew_normal_alpha", "asymmetric_laplace_kappa"})
        names, weights = _weights(raw["weights"], "shape.weights", tuple(SHAPES))
        return cls(names, weights, _bounds(raw["student_t_df"], "shape.student_t_df", positive=True),
                   _bounds(raw["skew_normal_alpha"], "shape.skew_normal_alpha", positive=True),
                   _bounds(raw["asymmetric_laplace_kappa"], "shape.asymmetric_laplace_kappa", positive=True))

    def draw(self, rng: np.random.Generator) -> tuple[str, float | None]:
        name = self.names[int(rng.choice(len(self.names), p=self.weights))]
        if name == "student_t":
            return name, float(_log_uniform(rng, self.student_t_df))
        if name == "skew_normal":
            return name, float(rng.uniform(*self.skew_normal_alpha) * (1.0 if rng.random() < 0.5 else -1.0))
        if name == "asymmetric_laplace":
            return name, float(_log_uniform(rng, self.asymmetric_laplace_kappa))
        return name, None


def _beta_from(raw: Any, key: str) -> tuple[float, float]:
    raw = _exact_keys(raw, key, {"mean", "concentration"})
    mean, conc = float(raw["mean"]), float(raw["concentration"])
    if not (0.0 < mean < 1.0 and np.isfinite(conc) and conc > 0.0):
        raise ValueError(f"noise.{key}: mean in (0, 1) and concentration > 0 (got {dict(raw)!r})")
    return mean * conc, (1.0 - mean) * conc


@dataclass(frozen=True)
class XNoiseSpec:
    p_instance: float                 # of the y-noised instances
    columns: tuple[float, float]      # Beta(a, b) of the instance's per-column rate
    level: tuple[float, float]        # the instance level's range
    level_log_sd: float               # per-column jitter around it (each column keeps the instance level's prior)
    p_shared_model: float             # all noised columns share one structure x shape model
    level_exponent: float = -1.0      # the level's density is proportional to level ** level_exponent (-1: log-uniform)

    @classmethod
    def parse(cls, raw: Any) -> "XNoiseSpec":
        raw = _exact_keys(raw, "x", {"p_instance", "columns", "level", "level_log_sd", "p_shared_model"})
        sd = float(raw["level_log_sd"])
        if not (np.isfinite(sd) and sd >= 0.0):
            raise ValueError(f"noise.x.level_log_sd must be >= 0 (got {raw['level_log_sd']!r})")
        level, exponent = _level(raw["level"], "x.level")
        return cls(_probability(raw["p_instance"], "x.p_instance"), _beta_from(raw["columns"], "x.columns"),
                   level, sd, _probability(raw["p_shared_model"], "x.p_shared_model"), exponent)


@dataclass(frozen=True)
class ErrorBarSpec:
    styles: tuple[str, ...]
    weights: tuple[float, ...]
    p_ragged: float                   # per noised coordinate, in the ragged style

    @classmethod
    def parse(cls, raw: Any) -> "ErrorBarSpec":
        raw = _exact_keys(raw, "error_bars", {"styles", "p_ragged"})
        styles, weights = _weights(raw["styles"], "error_bars.styles", _BAR_STYLES)
        return cls(styles, weights, _probability(raw["p_ragged"], "error_bars.p_ragged"))

    def draw(self, rng: np.random.Generator) -> str:
        return self.styles[int(rng.choice(len(self.styles), p=self.weights))]

    def reports(self, style: str, coordinate: str, rng: np.random.Generator) -> bool:
        if style == "ragged":
            return bool(rng.random() < self.p_ragged)
        return style == "all" or (style == "y_only" and coordinate == "y")

    @property
    def p_y(self) -> float:
        """The share of noised instances whose y carries bars."""
        w = dict(zip(self.styles, self.weights))
        return w.get("y_only", 0.0) + w.get("all", 0.0) + w.get("ragged", 0.0) * self.p_ragged


def _column_log_level(rng: np.random.Generator, center: float, x: "XNoiseSpec") -> float:
    """One column's log level around the instance's ``center``: a log-normal jitter (``x.level_log_sd``) reflected
    at the ends of the range, accepted as one Metropolis step for the level prior. The reflected jitter is symmetric,
    so the step leaves the prior unchanged: a center drawn from the prior gives every column a level drawn from the
    prior. Log-uniform accepts every step and draws nothing more; otherwise a rejected step keeps the center."""
    log_lo, log_hi = np.log(x.level[0]), np.log(x.level[1])
    proposal = _reflect(center + x.level_log_sd * float(rng.standard_normal()), log_lo, log_hi)
    slope = x.level_exponent + 1.0
    if slope != 0.0 and slope * (proposal - center) < 0.0 and rng.random() >= np.exp(slope * (proposal - center)):
        return center
    return proposal


def _reflect(t: float, lo: float, hi: float) -> float:
    """Fold ``t`` into [lo, hi] by reflection at the walls (a uniform stays uniform under reflected jitter)."""
    width = hi - lo
    if width <= 0.0:
        return lo
    u = (t - lo) % (2.0 * width)
    return lo + (u if u <= width else 2.0 * width - u)


def _draw_model(spec: NoiseSpec, rng: np.random.Generator, coordinate: str, level: float,
                floor_bounds: tuple[float, float], floor_exponent: float = -1.0) -> dict[str, Any]:
    """A coordinate's noise model (registry keys), without data-dependent parameters (the input column). A composed
    model's floor is drawn from the coordinate's level prior (``floor_bounds``, ``floor_exponent``)."""
    structure, params = spec.structure.draw(rng, coordinate)
    shape, param = spec.shape.draw(rng)
    model: dict[str, Any] = {"structure": structure, **params, "shape": shape, "shape_param": param,
                             "level": float(level), "composed": False}
    if STRUCTURES[structure].value_dependent and rng.random() < spec.structure.p_composed_given_value_dependent(
            coordinate):
        model.update(composed=True, floor_level=_draw_level(rng, floor_bounds, floor_exponent))
    if SHAPES[shape].multiplicative and not (structure == "proportional" and not model["composed"]):
        model["shape"] = "gaussian"      # multiplicative log-normal noise needs the plain proportional structure
    return model


def _noise_coordinate(v: np.ndarray, model: dict[str, Any], rng: np.random.Generator, x_all: np.ndarray | None,
                      observed: list[int], berkson: bool = False, once: bool = False
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Noise one coordinate (all its points, support and validation together) under ``model``; the ``input``
    structure picks its column among the observed inputs that vary. None <=> ``v`` has no scale (all zero): the
    coordinate stays clean, and says so."""
    if robust_scale(v) == 0.0:
        return None
    model = dict(model)
    if model["structure"] == "input":
        varying = [j for j in observed if x_all is not None and np.ptp(x_all[:, j]) > 0.0]
        if varying:
            model["input_column"] = int(varying[int(rng.integers(len(varying)))])
        else:    # no varying input: a constant scale, stated as such
            model["structure"] = "homoscedastic"
            model.pop("input_slope", None)
            if model.get("composed"):
                model.update(composed=False, floor_level=None)
    obs, lo, hi = noise_registry.sample(model, v, rng, x_all, berkson=berkson, once=once)
    return obs, lo, hi, model


@dataclass
class NoiseResult:
    """Everything one noise draw produces. ``x_*_noisy`` is None when no x column was noised; ``y_err_*`` is
    ``(n, 2)`` = (lower, upper) bar or None; ``x_err_*`` is ``(n, d, 2)`` with NaN in columns without bars, or None."""

    y_support_noisy: np.ndarray
    y_validation_noisy: np.ndarray
    outlier_mask_support: np.ndarray
    outlier_mask_validation: np.ndarray
    draw: dict[str, Any]
    x_support_noisy: np.ndarray | None = None
    x_validation_noisy: np.ndarray | None = None
    y_err_support: np.ndarray | None = None
    y_err_validation: np.ndarray | None = None
    x_err_support: np.ndarray | None = None
    x_err_validation: np.ndarray | None = None
    # Berkson errors (settings, symbolic_data.recording): the true x the law was evaluated at and that y, both None
    # <=> no setting carried an error (the clean values stand). ``y_true_*`` alone (``x_true_*`` None): the clean y
    # was replaced by the correctly rounded one (``exact`` in :func:`apply_noise_full`) at the unchanged x.
    x_true_support: np.ndarray | None = None
    x_true_validation: np.ndarray | None = None
    y_true_support: np.ndarray | None = None
    y_true_validation: np.ndarray | None = None


def _stored(a: np.ndarray) -> np.ndarray | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.asarray(a, dtype=np.float64).astype(STORAGE_DTYPE)
    return out if (not out.size or bool(np.all(np.isfinite(out)))) else None


def _apply_outliers(noisy: np.ndarray, rate: float, sign_mode: str, outlier_scale: float, spec: NoiseSpec,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(noisy.shape, dtype=bool)
    if rate > 0.0 and noisy.size:
        mask = _outlier_positions(noisy.size, rate, spec.outlier_min_count, rng).reshape(noisy.shape)
        kappa = np.asarray(spec.outlier_magnitude.draw(rng, size=noisy.shape), dtype=np.float64)
        if sign_mode == "up":
            sign = np.ones(noisy.shape)
        elif sign_mode == "down":
            sign = -np.ones(noisy.shape)
        else:
            sign = np.where(rng.random(noisy.shape) < 0.5, -1.0, 1.0)
        if spec.addition == "once_rounded":
            noisy = noisy.copy()
            noisy[mask] = add_once(noisy[mask], (sign * kappa * outlier_scale)[mask], rng)
        else:
            noisy = np.where(mask, noisy + sign * kappa * outlier_scale, noisy)
    return noisy, mask


def _errors_in_x(spec: NoiseSpec, rng: np.random.Generator, x_all: np.ndarray | None, observed: list[int],
                 style: str, berkson: Collection[int] = ()) -> tuple | None:
    """The ``x`` block of one noised instance: ``(x_obs, x_err, x_true, info, rate, shared)``, or None when the
    instance has no errors in x. A column in ``berkson`` is a setting: its recorded value stays as given and the
    error moves the true value (``x_true``, None when no setting was picked)."""
    if not (spec.x is not None and x_all is not None and observed and rng.random() < spec.x.p_instance):
        return None
    x_obs, x_info = x_all.copy(), {}
    x_true = None
    x_err = np.full(x_all.shape + (2,), np.nan)
    rate = float(rng.beta(*spec.x.columns))
    # over the observed columns that can carry errors (an all-zero column has no scale), at least one
    # chosen uniformly, so p_instance is the share of noised instances with errors in x
    scaled = [j for j in observed if robust_scale(x_all[:, j]) > 0.0]
    picked = [j for j in scaled if rng.random() < rate]
    if not picked and scaled:
        picked = [scaled[int(rng.integers(len(scaled)))]]
    center = _draw_log_level(rng, spec.x.level, spec.x.level_exponent)
    shared = (_draw_model(spec, rng, "x", 1.0, spec.x.level, spec.x.level_exponent)
              if rng.random() < spec.x.p_shared_model else None)
    for j in picked:
        level = float(np.exp(_column_log_level(rng, center, spec.x)))
        column_model = (dict(shared, level=level) if shared is not None
                        else _draw_model(spec, rng, "x", level, spec.x.level, spec.x.level_exponent))
        setting = j in berkson
        out = _noise_coordinate(x_all[:, j], column_model, rng, None, [], berkson=setting,
                                once=spec.addition == "once_rounded")
        if out is None:
            continue
        if setting:
            if x_true is None:
                x_true = x_all.copy()
            x_true[:, j], xlo, xhi, x_info[str(j)] = out
            x_info[str(j)] = dict(x_info[str(j)], berkson=True)
        else:
            x_obs[:, j], xlo, xhi, x_info[str(j)] = out
        if spec.error_bars.reports(style, "x", rng) if spec.error_bars is not None else False:
            x_err[:, j, 0], x_err[:, j, 1] = xlo, xhi
    if not x_info:
        x_obs = None
    if not np.isfinite(x_err).any():
        x_err = None
    return x_obs, x_err, x_true, x_info, rate, shared is not None


def requote_bars(draw: Mapping[str, Any], y_clean: np.ndarray, y_recorded: np.ndarray, y_err: np.ndarray | None,
                 x_clean: np.ndarray | None = None, x_recorded: np.ndarray | None = None,
                 x_err: np.ndarray | None = None, x_columns: Collection[int] = (), y_rounded: bool = True
                 ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Bars after a recording stage rounded observed values (:mod:`symbolic_data.recording`). A structure that reads
    the value (and the multiplicative shape) quotes its bar from the RECORDED value; quoted from the unrounded
    reading, the bar's width would give the reading away. ``y`` is re-quoted when it carries noise, the ``x_columns``
    (readings rounded after an error) when they carry bars; a Berkson error is already quoted from its recorded
    value. y's ``input`` structure re-ranks its input column as recorded (``x_recorded``), whether or not y was
    rounded (``y_rounded``). Support and validation rows together; returns new ``(y_err, x_err)`` (None stays
    None)."""
    if y_err is not None and draw.get("type", "clean") != "clean" and (y_rounded or draw.get("structure") == "input"):
        q = noise_registry.requote(draw, y_clean, y_recorded, x_recorded)
        if q is not None:
            y_err = np.stack(q, axis=-1)
    if x_err is not None and x_columns:
        x_err = np.array(x_err, copy=True)
        for j in x_columns:
            info = (draw.get("x") or {}).get(str(j))
            if info is None or info.get("berkson") or not np.isfinite(x_err[:, j]).any():
                continue
            q = noise_registry.requote(info, x_clean[:, j], x_recorded[:, j])
            if q is not None:
                x_err[:, j, 0], x_err[:, j, 1] = q
    return y_err, x_err


def apply_noise_full(
        spec: NoiseSpec,
        y_support: np.ndarray,
        y_validation: np.ndarray,
        rng: np.random.Generator,
        x_support: np.ndarray | None = None,
        x_validation: np.ndarray | None = None,
        x_observed: Any = None,
        x_berkson: Collection[int] = (),
        evaluate: Callable[[np.ndarray, list[int]], np.ndarray | None] | None = None,
        exact: Callable[[np.ndarray | None, np.ndarray], np.ndarray] | None = None,
        exact_below: float = 0.0,
) -> NoiseResult | None:
    """One per-instance noise draw. A legacy spec (``types``) delegates to :func:`apply_noise`, so its data and RNG
    stream are byte-identical; a structure x shape spec noises y (and, per ``x``, input columns) and reports exact
    bars per ``error_bars`` (see the section comment). None <=> a noised array went non-finite at the storage width:
    reject the trial. Without settings, ``f`` is never re-evaluated: the clean y belongs to the clean x; only
    observations change. ``x_observed``: the column indices the observer sees (None = all); the draw records them as
    ``observed``.

    ``x_berkson``: columns recorded as round settings (:mod:`symbolic_data.recording`). An error in x on such a
    column is a Berkson error: the recorded value stays the round one and the TRUE value moves, so the law is
    evaluated again, by ``evaluate(x_true, moved_columns)`` (support and validation rows together; returns y, or
    None when a value is not finite, which rejects the trial), BEFORE y's noise is drawn around it. In that case
    the x block is drawn before y's noise (the same distribution in a different rng order); with no settings the
    order and the stream are unchanged. The moved true values come back as ``x_true_*`` / ``y_true_*``. A legacy
    spec puts no error on x, so ``x_berkson`` has nothing to move there: settings keep their recorded values, the law
    is not evaluated again, and the draw equals the one without ``x_berkson``.

    ``exact(x, y)``: the correctly rounded y at the rows of ``x`` (support and validation together), given the
    float64 ``y`` there (:mod:`symbolic_data.exact_eval`). With it, a clean draw's y, and the y that noise is drawn
    around when every level of the drawn y model is below ``exact_below`` (relative to the scale), are the
    correctly rounded values; it consumes no random numbers. Above that level the float64 y stays: its evaluation
    error is far below the noise. The replaced clean y comes back as ``y_true_*``. Structure x shape specs only."""
    if spec.structure is None or spec.shape is None:
        if exact is not None:
            raise ValueError("a correctly rounded y needs a structure x shape noise spec")
        legacy = apply_noise(spec, y_support, y_validation, rng, x_support=x_support, x_validation=x_validation)
        return None if legacy is None else NoiseResult(*legacy)
    ys64 = np.asarray(y_support, dtype=np.float64)
    yv64 = np.asarray(y_validation, dtype=np.float64)
    n_s = ys64.shape[0]
    y_all = np.concatenate([ys64.reshape(-1), yv64.reshape(-1)])
    x_all = None
    if x_support is not None and x_validation is not None:
        x_all = np.concatenate([np.asarray(x_support, dtype=np.float64), np.asarray(x_validation, dtype=np.float64)])
    d = 0 if x_all is None or x_all.ndim != 2 else x_all.shape[1]
    observed = (list(range(d)) if x_observed is None
                else sorted({int(j) for j in x_observed if 0 <= int(j) < d}))
    scale = robust_scale(y_all)
    outlier_scale = scale
    if spec.outlier_scale == "neighbour":
        nn = _neighbour_scale(x_support, ys64) if x_support is not None else 0.0
        outlier_scale = nn if nn > 0.0 else scale

    draw: dict[str, Any] = {"type": "clean", "level": 0.0, "scale": scale, "outlier_scale": outlier_scale}
    if x_all is not None:
        draw["observed"] = observed
    y_obs, y_err, x_obs, x_err = y_all.copy(), None, None, None
    x_true = y_true = None
    x_y, y_y = x_all, y_all          # the inputs and the clean y that y's noise was drawn on
    y_exact = None                   # the correctly rounded y at x_all, once computed

    def small(model: Mapping[str, Any]) -> bool:
        return exact is not None and float(model["level"]) < exact_below and (
            model.get("floor_level") is None or float(model["floor_level"]) < exact_below)

    def exact_at(x: np.ndarray | None, y: np.ndarray) -> np.ndarray:
        assert exact is not None
        return np.asarray(exact(x, y), dtype=np.float64).reshape(y.shape)
    berkson = sorted({int(j) for j in x_berkson if 0 <= int(j) < d})
    if berkson and rng.random() >= spec.p_clean:
        model = _draw_model(spec, rng, "y", _draw_level(rng, spec.level, spec.level_exponent), spec.level,
                            spec.level_exponent)
        style = spec.error_bars.draw(rng) if spec.error_bars is not None else "none"
        xb = _errors_in_x(spec, rng, x_all, observed, style, berkson)
        y_base, x_base = y_all, x_all
        if xb is not None and xb[2] is not None:
            moved = sorted(int(k) for k, info in xb[3].items() if info.get("berkson"))
            y_new = None if evaluate is None else evaluate(xb[2], moved)
            if y_new is None:
                return None
            y_base = np.asarray(y_new, dtype=np.float64).reshape(-1)
            if y_base.shape != y_all.shape or not np.isfinite(y_base).all():
                return None
            x_base = xb[2]
        if small(model):
            y_base = exact_at(x_base, y_base)
            if x_base is x_all:
                y_exact = y_base
        x_y, y_y = x_base, y_base
        noised = _noise_coordinate(y_base, model, rng, x_base, observed, once=spec.addition == "once_rounded")
        if noised is not None:     # else: an all-zero y has no scale -- clean, its errors in x with it
            y_obs, lo, hi, model = noised
            draw.update(model, type=model["structure"])
            draw["bars"] = style
            if spec.error_bars is not None and spec.error_bars.reports(style, "y", rng):
                y_err = np.stack([lo, hi], axis=-1)
            if xb is not None:
                x_obs, x_err, x_true, x_info, x_rate, x_shared = xb
                draw.update(x=x_info, x_rate=x_rate, x_shared=x_shared)
                if x_true is not None:
                    y_true = y_base
                    scale = robust_scale(y_true)
                    outlier_scale = scale
                    if spec.outlier_scale == "neighbour":
                        nn = _neighbour_scale(x_true[:n_s], y_true[:n_s].reshape(ys64.shape))
                        outlier_scale = nn if nn > 0.0 else scale
                    draw.update(scale=scale, outlier_scale=outlier_scale)
    elif not berkson and rng.random() >= spec.p_clean:
        model = _draw_model(spec, rng, "y", _draw_level(rng, spec.level, spec.level_exponent), spec.level,
                            spec.level_exponent)
        if small(model):
            y_exact = y_y = exact_at(x_all, y_all)
        noised = _noise_coordinate(y_y, model, rng, x_all, observed, once=spec.addition == "once_rounded")
        if noised is not None:     # else: an all-zero y has no scale to be noised in -- clean, and labelled so
            y_obs, lo, hi, model = noised
            draw.update(model, type=model["structure"])
            style = spec.error_bars.draw(rng) if spec.error_bars is not None else "none"
            draw["bars"] = style
            if spec.error_bars is not None and spec.error_bars.reports(style, "y", rng):
                y_err = np.stack([lo, hi], axis=-1)
            xb = _errors_in_x(spec, rng, x_all, observed, style)
            if xb is not None:
                x_obs, x_err, _, x_info, x_rate, x_shared = xb
                draw.update(x=x_info, x_rate=x_rate, x_shared=x_shared)
    if exact is not None and draw["type"] == "clean":
        if y_exact is None:
            y_exact = exact_at(x_all, y_all)
        y_obs = y_exact.copy()
    if y_exact is not None and y_true is None:
        # the scales belong to the y that is stored; they consume no random numbers
        scale = robust_scale(y_exact)
        outlier_scale = scale
        if spec.outlier_scale == "neighbour":
            nn = _neighbour_scale(x_support, y_exact[:n_s].reshape(ys64.shape)) if x_support is not None else 0.0
            outlier_scale = nn if nn > 0.0 else scale
        draw.update(scale=scale, outlier_scale=outlier_scale)
    if y_err is not None and x_obs is not None and draw.get("structure") == "input":
        # y's noise follows the true inputs; its bar is quoted from the input column as the table shows it
        c = int(draw["input_column"])
        if not np.array_equal(x_obs[:, c], x_y[:, c]):
            y_err = np.stack(noise_registry.requote(draw, y_y, y_obs, x_obs), axis=-1)
    rate, sign_mode = 0.0, "mixed"
    if outlier_scale > 0.0 and rng.random() < spec.outlier_p_instance:
        rate = float(np.clip(spec.outlier_rate.draw(rng), 0.0, 1.0))
        if spec.outlier_sign != (1.0, 0.0, 0.0):
            sign_mode = ("mixed", "up", "down")[int(rng.choice(3, p=spec.outlier_sign))]
    draw.update(outlier_rate=rate, outlier_sign=sign_mode)
    ys_noisy, mask_s = _apply_outliers(y_obs[:n_s].reshape(ys64.shape), rate, sign_mode, outlier_scale, spec, rng)
    yv_noisy, mask_v = _apply_outliers(y_obs[n_s:].reshape(yv64.shape), rate, sign_mode, outlier_scale, spec, rng)
    out = [_stored(a) for a in (ys_noisy, yv_noisy)]
    if x_obs is not None:
        out += [_stored(x_obs[:n_s]), _stored(x_obs[n_s:])]
    true = []
    if x_true is not None and y_true is not None:
        true = [_stored(x_true[:n_s]), _stored(x_true[n_s:]), _stored(y_true[:n_s].reshape(ys64.shape)),
                _stored(y_true[n_s:].reshape(yv64.shape))]
    elif y_exact is not None:
        true = [_stored(y_exact[:n_s].reshape(ys64.shape)), _stored(y_exact[n_s:].reshape(yv64.shape))]
    if any(a is None for a in out + true):
        return None
    res = NoiseResult(out[0], out[1], mask_s, mask_v, draw)
    if len(true) == 4:
        res.x_true_support, res.x_true_validation, res.y_true_support, res.y_true_validation = true
    elif true:
        res.y_true_support, res.y_true_validation = true
    if x_obs is not None:
        res.x_support_noisy, res.x_validation_noisy = out[2], out[3]
    if y_err is not None:
        res.y_err_support = y_err[:n_s].astype(STORAGE_DTYPE)
        res.y_err_validation = y_err[n_s:].astype(STORAGE_DTYPE)
    if x_err is not None:
        res.x_err_support = x_err[:n_s].astype(STORAGE_DTYPE)
        res.x_err_validation = x_err[n_s:].astype(STORAGE_DTYPE)
    return res
