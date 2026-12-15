"""The noise families of the structure x shape noise model, in one registry.

Everything that names or interprets a noise family reads it from here: the simulator (:mod:`symbolic_data.noise`),
the check of a noise model a model hypothesizes (:func:`check_model`), and the
likelihood a fitter scores a candidate with (:func:`log_density`). A family added here exists everywhere at once;
nothing downstream keeps its own list.

A noised coordinate ``v`` (y, or one input column) is observed as ``v_obs = v + sigma_i * eps_i``:

* ``s = robust_scale(v)``, the coordinate's spread (1.4826 MAD; the standard deviation when more than half the
  values coincide; the mean magnitude when all do). Every level is relative to it, so an exact change of units
  leaves the model unchanged. ``s == 0`` (v identically zero) has no scale: the coordinate cannot be noised.
* ``sigma_i = level * s * profile_i``, the STRUCTURE (heteroscedasticity). ``homoscedastic``: 1. ``proportional``:
  ``|v_i| / s``, so ``sigma_i = level * |v_i|`` (the level is a relative error). ``power``: ``(|v_i| / s)^p``.
  ``input``: ``exp(a z_i) / median``, ``z`` the standardized rank of one input column. ``random``:
  ``exp(r u_i) / median``, ``u_i ~ N(0, 1)`` per point (latent).
* ``composed``: ``sigma_i^2 = (floor * s)^2 + (level * s * profile_i)^2``, a constant floor under a value-dependent
  term (read noise plus shot noise). Never with ``homoscedastic``, whose floor would only rename the level.
* ``eps_i ~ SHAPE``, standardized to median 0 and robust scale 1 (1.4826 MAD = 1), so the level means the same for
  every family (Cauchy has no variance; skewed families have mean != median).
* The ``lognormal`` shape is multiplicative, ``v_obs = v * exp(level * u)``, and exists only with the plain
  ``proportional`` structure.

The exact error bar of a coordinate is the 68.27 % central interval for its TRUE value given the observation:
``[v_obs - sigma_i q84, v_obs - sigma_i q16]`` with ``q16``/``q84`` the standardized shape's quantiles. A model's
parameters are listed per family (:class:`Param`): ``number`` parameters are stated as values, ``column`` ones by the
input's variable name.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from symbolic_data.noise_addition import add_once

__all__ = ["Param", "Structure", "Shape", "STRUCTURES", "SHAPES", "check_model", "robust_scale", "standardized_shape",
           "profile", "sample", "log_density"]

_P16, _P84 = 0.15865525393145707, 0.8413447460685429


@dataclass(frozen=True)
class Param:
    """One parameter of a family. ``key`` names it in a draw (and its prior in the spec); ``kind`` is ``number`` or
    ``column`` (an input column, stated by its variable name)."""

    key: str
    kind: str = "number"


@dataclass(frozen=True)
class Structure:
    name: str
    params: tuple[Param, ...] = ()
    #: may an input column take it? ``input`` keys a coordinate's noise on an input column, which y may and an
    #: input column may not (errors in x stay independent of each other).
    on_inputs: bool = True
    #: does sigma depend on the coordinate's values or points? Only these can be composed with a floor.
    value_dependent: bool = True
    #: does sigma read the coordinate's own values (proportional, power)? Then the reported bar is quoted from the
    #: reading, as an instrument quotes "5 % of the reading": a bar computed from the clean value would give the
    #: clean value away.
    reads_value: bool = False


@dataclass(frozen=True)
class Shape:
    name: str
    params: tuple[Param, ...] = ()
    #: multiplicative noise (``v * exp(level * u)``): only with the plain proportional structure
    multiplicative: bool = False


STRUCTURES: dict[str, Structure] = {s.name: s for s in (
    Structure("homoscedastic", value_dependent=False),
    Structure("proportional", reads_value=True),
    Structure("power", (Param("power_exponent"),), reads_value=True),
    Structure("input", (Param("input_column", "column"), Param("input_slope")), on_inputs=False),
    Structure("random", (Param("random_log_sd"),)),
)}

SHAPES: dict[str, Shape] = {s.name: s for s in (
    Shape("gaussian"),
    Shape("uniform"),
    Shape("laplace"),
    Shape("student_t", (Param("shape_param"),)),       # degrees of freedom
    Shape("cauchy"),
    Shape("skew_normal", (Param("shape_param"),)),     # alpha (signed)
    Shape("asymmetric_laplace", (Param("shape_param"),)),   # kappa
    Shape("lognormal", multiplicative=True),
)}


def robust_scale(v: np.ndarray) -> float:
    """The coordinate's spread: 1.4826 MAD; the standard deviation when MAD is 0 (more than half the values equal,
    as for clamped or step laws); the mean magnitude when all values are equal (a constant, or one point). 0 only
    for an all-zero coordinate. Every fallback is equivariant, so levels stay scale-free."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if not v.size:
        return 0.0
    s = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    if s > 0.0:
        return s
    m = float(np.max(np.abs(v)))
    if not (np.isfinite(m) and m > 0.0):
        return 0.0 if m == 0.0 else m
    u = v / m      # the fallbacks on the normalized values: no overflow in the squares and sums of huge coordinates
    s = float(np.std(u))
    return (s if s > 0.0 else float(np.mean(np.abs(u)))) * m


@lru_cache(maxsize=1024)
def standardized_shape(name: str, param: float | None = None) -> tuple[Any, float, float, float, float]:
    """``(dist, median, scale, q16, q84)`` of a shape: ``eps = (X - median) * scale`` has median 0 and robust
    scale 1 (1.4826 MAD = 1); ``q16``/``q84`` are eps's 15.87 / 84.13 % quantiles (the exact bars). Cached (bounded:
    a simulation draws continuous parameters anew per instance; a fit evaluates one model many times)."""
    if name not in SHAPES:
        raise ValueError(f"unknown noise shape {name!r}; known: {sorted(SHAPES)}")
    from scipy import stats
    from scipy.optimize import brentq

    dist = {"gaussian": lambda: stats.norm(), "lognormal": lambda: stats.norm(),
            "uniform": lambda: stats.uniform(loc=-1.0, scale=2.0), "laplace": lambda: stats.laplace(),
            "student_t": lambda: stats.t(param), "cauchy": lambda: stats.cauchy(),
            "skew_normal": lambda: stats.skewnorm(param),
            "asymmetric_laplace": lambda: stats.laplace_asymmetric(param)}[name]()
    median = float(dist.median())
    hi = 1.0
    while dist.cdf(median + hi) - dist.cdf(median - hi) < 0.5:
        hi *= 2.0
    mad = float(brentq(lambda d: dist.cdf(median + d) - dist.cdf(median - d) - 0.5, 0.0, hi, xtol=1e-13))
    scale = 1.0 / (1.4826 * mad)
    q16, q84 = ((dist.ppf([_P16, _P84]) - median) * scale).tolist()
    return dist, median, scale, float(q16), float(q84)


def check_model(model: Mapping[str, Any]) -> tuple[Structure, Shape]:
    """The model's families, after checking it is one the registry can simulate and score: known families, every
    parameter present, the multiplicative shape only on the plain proportional structure, a floor only under a
    value-dependent structure. Raises ValueError otherwise."""
    structure, shape = STRUCTURES.get(model.get("structure")), SHAPES.get(model.get("shape"))
    if structure is None or shape is None:
        raise ValueError(f"unknown noise model {model.get('structure')!r} x {model.get('shape')!r}; "
                         f"structures {sorted(STRUCTURES)}, shapes {sorted(SHAPES)}")
    missing = [p.key for p in (*structure.params, *shape.params) if model.get(p.key) is None]
    if missing:
        raise ValueError(f"noise model {structure.name} x {shape.name} lacks {missing}")
    if shape.multiplicative and (structure.name != "proportional" or model.get("composed")):
        raise ValueError("the lognormal shape is multiplicative: plain proportional structure only")
    if model.get("composed") and not structure.value_dependent:
        raise ValueError(f"a composed floor needs a value-dependent structure, not {structure.name}")
    return structure, shape


def _input_profile(x: np.ndarray, column: int, slope: float) -> np.ndarray:
    ranks = np.argsort(np.argsort(x[:, column], kind="stable"), kind="stable").astype(np.float64)
    sd = ranks.std()
    g = np.exp(slope * (ranks - ranks.mean()) / (sd if sd > 0 else 1.0))
    return g / np.median(g)


def profile(model: Mapping[str, Any], v: np.ndarray, s: float, x: np.ndarray | None = None) -> np.ndarray:
    """``sigma_i / (level * s)`` of a deterministic structure (all but ``random``, whose profile is latent)."""
    name = model["structure"]
    av = np.abs(np.asarray(v, dtype=np.float64))
    if name == "homoscedastic":
        return np.ones_like(av)
    if name == "proportional":
        return av / s
    if name == "power":
        return (av / s) ** float(model["power_exponent"])
    if name == "input":
        if x is None:
            raise ValueError("the input structure needs the inputs x")
        return _input_profile(np.asarray(x, dtype=np.float64), int(model["input_column"]), float(model["input_slope"]))
    raise ValueError(f"structure {name!r} has no deterministic profile")


def _sigma(model: Mapping[str, Any], prof: np.ndarray, s: float) -> np.ndarray:
    term = float(model["level"]) * s * prof
    if model.get("composed"):
        # hypot: no intermediate square, so huge but finite sigmas stay finite (a squared Python float raises)
        return np.hypot(float(model["floor_level"]) * s, term)
    return term


def sample(model: Mapping[str, Any], v: np.ndarray, rng: np.random.Generator,
           x: np.ndarray | None = None, berkson: bool = False,
           once: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One noise draw of the coordinate ``v`` under ``model``: ``(v_obs, lower bar, upper bar)``. ``x``: the
    inputs, (n, d) (the ``input`` structure). Raises ValueError when ``v`` has no scale. The noise is drawn with the
    true sigma; the bars are the noise's 16/84 % quantiles, exact, except that a structure that reads the value
    (``reads_value``) quotes them from the reading ``v_obs`` (coverage then near, not exactly, 68 %).

    ``berkson``: ``v`` is the RECORDED value (a setting) and the error moves the true one: returns
    ``(v_true, lower, upper)``, the same draw, with the bars of the true value around ``v`` (exact: sigma is a
    function of the recorded value, which is shown).

    ``once``: the noise is a real number added with one rounding (:func:`symbolic_data.noise_addition.add_once`;
    one extra uniform per value, drawn after the noise). A multiplicative draw ``v * exp(level * u)`` is then added
    as the noise ``v * expm1(level * u)``, the same value in exact arithmetic."""
    structure, shape = check_model(model)
    v = np.asarray(v, dtype=np.float64)
    s = robust_scale(v)
    if s == 0.0:
        raise ValueError("an all-zero coordinate has no scale to noise it in")
    level = float(model["level"])
    if shape.multiplicative:
        u = rng.standard_normal(v.shape)
        obs = add_once(v, v * np.expm1(level * u), rng) if once else v * np.exp(level * u)
        quoted = v if berkson else obs
        a, b = quoted * np.exp(-level), quoted * np.exp(level)
        return obs, quoted - np.minimum(a, b), np.maximum(a, b) - quoted
    if structure.name == "random":
        g = np.exp(float(model["random_log_sd"]) * rng.standard_normal(v.shape))
        prof = g / np.median(g)
    else:
        prof = profile(model, v, s, x)
    sigma = _sigma(model, prof, s)
    dist, median, scale, q16, q84 = standardized_shape(shape.name, model.get("shape_param"))
    eps = (np.asarray(dist.rvs(size=v.shape, random_state=rng), dtype=np.float64) - median) * scale
    obs = add_once(v, sigma * eps, rng) if once else v + sigma * eps
    if berkson:
        return obs, -sigma * q16, sigma * q84
    if structure.reads_value:
        sigma = _sigma(model, profile(model, obs, s, x), s)
    return obs, sigma * q84, -sigma * q16


def requote(model: Mapping[str, Any], v: np.ndarray, v_recorded: np.ndarray,
            x_shown: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Bars quoted from what a table SHOWS, ``(lower, upper)``, or None when the bars do not depend on it (they
    stand as drawn). A structure that reads the value, or a multiplicative shape, quotes from the recorded value
    ``v_recorded`` (a reading rounded after its noise, :mod:`symbolic_data.recording`); quoted from the unrounded
    reading, the bar widths would give it away. The ``input`` structure quotes from the ranks of its input column as
    shown, ``x_shown`` (n, d): quoted from the true inputs, the widths would give their order away wherever errors
    in x or rounding change it. ``v``: the coordinate's clean values (its scale)."""
    structure, shape = check_model(model)
    rec = np.asarray(v_recorded, dtype=np.float64)
    if structure.name == "input":
        if x_shown is None:
            return None
        s = robust_scale(np.asarray(v, dtype=np.float64))
        sigma = _sigma(model, profile(model, rec, s, x_shown), s)
        _, _, _, q16, q84 = standardized_shape(shape.name, model.get("shape_param"))
        return sigma * q84, -sigma * q16
    if shape.multiplicative:
        level = float(model["level"])
        a, b = rec * np.exp(-level), rec * np.exp(level)
        return rec - np.minimum(a, b), np.maximum(a, b) - rec
    if not structure.reads_value:
        return None
    s = robust_scale(np.asarray(v, dtype=np.float64))
    sigma = _sigma(model, profile(model, rec, s, None), s)
    _, _, _, q16, q84 = standardized_shape(shape.name, model.get("shape_param"))
    return sigma * q84, -sigma * q16


_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(48)
_GH_LOGW = np.log(_GH_WEIGHTS / np.sqrt(2.0 * np.pi))


def _shape_logpdf(shape: str, param: float | None, eps: np.ndarray) -> np.ndarray:
    dist, median, scale, _, _ = standardized_shape(shape, param)
    return dist.logpdf(eps / scale + median) - np.log(scale)


def _scaled_logpdf(shape: str, param: float | None, r: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """log density of ``r = sigma * eps``; a zero sigma is a point mass (0 where r == 0, -inf elsewhere)."""
    r, sigma = np.broadcast_arrays(np.asarray(r, dtype=np.float64), np.asarray(sigma, dtype=np.float64))
    out = np.where(r == 0.0, 0.0, -np.inf)
    pos = sigma > 0.0
    if np.any(pos):
        out[pos] = _shape_logpdf(shape, param, r[pos] / sigma[pos]) - np.log(sigma[pos])
    return out


def log_density(model: Mapping[str, Any], v_obs: np.ndarray, v: np.ndarray,
                x: np.ndarray | None = None) -> np.ndarray:
    """Per-point log density of the observations ``v_obs`` given the clean values ``v`` (a candidate's predictions)
    under ``model``; the scale is ``robust_scale(v)``, as in the simulation. ``random``'s latent per-point scale is
    integrated out by Gauss-Hermite quadrature (its profile taken as ``exp(r u)``, whose median is 1, for the
    sample median the simulation divides by). A point where sigma is 0 is a point mass at ``v``."""
    structure, shape = check_model(model)
    v_obs = np.asarray(v_obs, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    s = robust_scale(v)
    if s == 0.0:
        return np.where(v_obs == v, 0.0, -np.inf)
    level = float(model["level"])
    if shape.multiplicative:
        out = np.where(v_obs == v, 0.0, -np.inf)
        ok = (v != 0.0) & (np.sign(v_obs) == np.sign(v))
        if np.any(ok):
            t = np.log(v_obs[ok] / v[ok]) / level
            out = np.array(out, dtype=np.float64)
            out[ok] = -0.5 * t ** 2 - 0.5 * np.log(2.0 * np.pi) - np.log(level) - np.log(np.abs(v_obs[ok]))
        return out
    r = v_obs - v
    param = model.get("shape_param")
    if structure.name != "random":
        return _scaled_logpdf(shape.name, param, r, _sigma(model, profile(model, v, s, x), s))
    from scipy.special import logsumexp
    lead = (-1,) + (1,) * r.ndim
    g = np.exp(float(model["random_log_sd"]) * _GH_NODES).reshape(lead) * np.ones(r.shape)     # (k, *r.shape)
    sigma = _sigma(model, g, s)
    terms = _scaled_logpdf(shape.name, param, np.broadcast_to(r, sigma.shape), sigma)
    return logsumexp(terms + _GH_LOGW.reshape(lead), axis=0)
