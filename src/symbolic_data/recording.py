"""Finite-resolution recording of data columns: values written down to a few printed digits.

Real data is recorded with finite resolution: a meter shows a fixed number of significant digits, a ruler a fixed
number of decimals. This module rounds values that way, and every rounded value is exactly the 64-bit number a parser
reads from its printed digits, so the rounding adds no artifact of its own.

- ``round_significant(x, k)``: ``k`` significant digits (a relative resolution).
- ``round_decimals(x, d)``: the step ``10**-d`` (an absolute resolution; negative ``d`` rounds to tens, hundreds...).

Both pick the integer ``m`` and the exponent ``e`` of the printed value ``m * 10**e`` and form the double in ONE
correctly rounded operation, ``m * 10**e`` or ``m / 10**-e``, with ``|m| < 2**53`` and ``|e| <= 22``. Both operands
are then exact doubles (every power of ten up to ``10**22`` is), so the operation returns the double nearest to the
decimal: what a correctly rounding parser reads from the printed digits (Clinger's fast path). Values outside that
range go through ``decimal.Decimal``, exact for every double. ``m`` is the nearest integer to ``x / 10**e`` computed
in floating point; at an exact decimal tie it may pick the neighbour, which changes which decimal is printed, never
the parser-exactness.

A step finer than a value's own float spacing has nothing to round: such values come back unchanged, which is also
what printing them in full and parsing gives. A value within one step of the largest double can round to a printed
number beyond it, which reads as infinity: callers treat a non-finite result as a failed draw.
"""
from __future__ import annotations

import decimal
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

_EXACT_POW10 = 10.0 ** np.arange(23)        # 10**0 .. 10**22, each an exact double
_M_LIMIT = float(2 ** 53)
_E_LIMIT = 22
_CONTEXT = decimal.Context(prec=1500, rounding=decimal.ROUND_HALF_EVEN, Emin=-5000, Emax=5000)


def _to_grid_exact(value: float, e: int) -> float:
    """``value`` rounded to a multiple of ``10**e`` and read back as a double, exactly (``decimal``)."""
    q = _CONTEXT.quantize(decimal.Decimal(value), decimal.Decimal(1).scaleb(e))
    return float(q)


def _to_grid(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Round ``x`` to the decimal grid ``10**e`` (elementwise integer exponents), parser-exact."""
    x = np.asarray(x, dtype=np.float64)
    e = np.broadcast_to(np.asarray(e, dtype=np.int64), x.shape)
    ae = np.abs(e)
    p = _EXACT_POW10[np.minimum(ae, _E_LIMIT)]
    pos = e >= 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        m = np.rint(np.where(pos, x / p, x * p))
        out = np.where(pos, m * p, m / p)
    # Kept as drawn: non-finite values (m is not finite) and grids finer than the value's spacing (|m| >= 2**53).
    # Exponents beyond 10**22 take the exact path.
    keep = ~(np.abs(m) < _M_LIMIT)
    if keep.any():
        out = np.where(keep, x, out)
    if ae.max(initial=0) > _E_LIMIT:
        slow = (ae > _E_LIMIT) & np.isfinite(x) & (x != 0.0)
        flat_out, flat_x, flat_e = out.reshape(-1), x.reshape(-1), e.reshape(-1)
        for i in np.flatnonzero(slow.reshape(-1)):
            flat_out[i] = _to_grid_exact(float(flat_x[i]), int(flat_e[i]))
    return out


def _on_grid(values: np.ndarray, e: np.ndarray) -> np.ndarray:
    """``values`` rounded to the grids ``10**e`` (broadcast); a NaN exponent (no finite spread) keeps the value."""
    finite = np.isfinite(e)
    if finite.all():
        return _to_grid(values, e.astype(np.int64))
    ok = np.broadcast_to(finite, values.shape)
    if not ok.any():
        return values
    e_int = np.broadcast_to(np.where(finite, e, 0.0).astype(np.int64), values.shape)
    return np.where(ok, _to_grid(values, e_int), values)


def decimal_exponent(x: np.ndarray) -> np.ndarray:
    """``floor(log10(|x|))``, exact for finite nonzero doubles (0 for zero and non-finite values)."""
    a = np.abs(np.asarray(x, dtype=np.float64))
    good = np.isfinite(a) & (a > 0)
    lg = np.log10(np.where(good, a, 1.0))        # 0 where the value has no exponent
    e = np.floor(lg).astype(np.int64)
    # log10 is accurate to a few ulps of a number below 330, so only values within 1e-9 (in log10) of a power of
    # ten can land on the wrong side; those are settled exactly.
    near = np.abs(lg - np.rint(lg)) < 1e-9
    near &= good
    if near.any():
        flat_e, flat_a = e.reshape(-1), a.reshape(-1)
        for i in np.flatnonzero(near.reshape(-1)):
            flat_e[i] = decimal.Decimal(float(flat_a[i])).adjusted()
    return e


def round_significant(x: np.ndarray, k: np.ndarray | int) -> np.ndarray:
    """Round to ``k`` significant decimal digits (elementwise ``k >= 1``), parser-exact.

    A carry (9.96 at two digits) prints as 10 = 1.0e1, still ``k`` significant digits."""
    x = np.asarray(x, dtype=np.float64)
    k = np.broadcast_to(np.asarray(k, dtype=np.int64), x.shape)
    if (k < 1).any():
        raise ValueError("round_significant needs k >= 1")
    return _to_grid(x, decimal_exponent(x) - (k - 1))


def round_decimals(x: np.ndarray, d: np.ndarray | int) -> np.ndarray:
    """Round to the step ``10**-d`` (elementwise integer ``d``), parser-exact."""
    return _to_grid(np.asarray(x, dtype=np.float64), -np.asarray(d, dtype=np.int64))


# ---------------------------------------------------------------------------------------------------------------------
# The recording stage: one plan per problem, decided column by column.
#
# Each x column and the y column is decided on its own: kept at full precision, or rounded. A rounded column is
# recorded either to k significant digits (a meter) or to a fixed number of decimals whose step is a fraction of the
# column's spread (a ruler), snapped to a power of ten. A rounded x column is either a SETTING (the experimenter chose
# round values: the law is evaluated at the rounded x, so the rounding happens where x is drawn) or a READING (the law
# is evaluated at the true x and the recorded value is rounded, an error in x). y is rounded last, after the noise.
#
# A setting that also carries noise in x is recorded as drawn by the noise model (the round value plus the error);
# a reading is rounded after its noise. The spread of a setting is that of the candidate box's first block of rows
# (the grid is fixed before the law is evaluated); the spread of a reading or of y is that of the recorded column,
# support and validation rows together. A column without spread (constant, or non-finite) is kept as it is.
# ---------------------------------------------------------------------------------------------------------------------

FULL, SETTING, READING = "full", "setting", "reading"


def _snap_exponent(relative_step: float, spread: np.ndarray) -> np.ndarray:
    """Exponent of the power of ten nearest (in log) to ``relative_step * spread``; -1 sentinel handled by caller."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.rint(np.log10(relative_step * spread))


@dataclass(frozen=True)
class Resolution:
    """How one column is recorded: ``digits`` significant digits, or a step ``relative_step`` x the column's spread
    snapped to a power of ten (fixed decimals)."""

    kind: str                       # "significant" | "decimals"
    digits: int = 0
    relative_step: float = 0.0

    def grid(self, values: np.ndarray, axis: int | None = None) -> np.ndarray:
        """Decimals only: the grid exponent from the spread of ``values`` along ``axis`` (kept as a length-1 axis;
        None = one grid for all values). NaN where the values have no finite spread."""
        values = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(values)
        keep = axis is not None
        hi = np.max(np.where(finite, values, -np.inf), axis=axis, keepdims=keep)
        lo = np.min(np.where(finite, values, np.inf), axis=axis, keepdims=keep)
        with np.errstate(over="ignore", invalid="ignore"):
            step = self.relative_step * np.asarray(hi - lo, dtype=np.float64)
        ok = np.isfinite(step) & (step > 0)
        return np.where(ok, np.rint(np.log10(np.where(ok, step, 1.0))), np.nan)

    def apply(self, values: np.ndarray, axis: int | None = None, grid: np.ndarray | None = None) -> np.ndarray:
        """Round ``values``. Decimals use ``grid`` (from :meth:`grid`), or the spread of ``values`` along ``axis``."""
        values = np.asarray(values, dtype=np.float64)
        if self.kind == "significant":
            return round_significant(values, self.digits)
        e = self.grid(values, axis) if grid is None else np.asarray(grid, dtype=np.float64)
        return _on_grid(values, e)

    def record(self) -> dict[str, Any]:
        if self.kind == "significant":
            return {"resolution": "significant", "digits": self.digits}
        return {"resolution": "decimals", "relative_step": self.relative_step}


@dataclass(frozen=True)
class RecordingPlan:
    """One problem's recording: per x column ``(FULL|SETTING|READING, Resolution|None)``, and y's resolution."""

    x: tuple[tuple[str, Resolution | None], ...]
    y: Resolution | None

    def settings(self, used: Iterable[int]) -> dict[int, Resolution]:
        """The settings among the columns the law uses: these are rounded where x is drawn."""
        used = set(used)
        return {j: res for j, (kind, res) in enumerate(self.x) if kind == SETTING and j in used and res is not None}

    def record(self, settings_applied: Iterable[int] = ()) -> dict[str, Any]:
        applied = set(settings_applied)
        cols = []
        for j, (kind, res) in enumerate(self.x):
            entry: dict[str, Any] = {"kind": kind}
            if res is not None:
                entry.update(res.record())
            if kind == SETTING:
                entry["evaluated_at_rounded"] = j in applied
            cols.append(entry)
        return {"x": cols, "y": None if self.y is None else self.y.record()}

    def observe(self, x_support: np.ndarray, x_validation: np.ndarray, x_support_obs: np.ndarray | None,
                x_validation_obs: np.ndarray | None, y_support_obs: np.ndarray, y_validation_obs: np.ndarray,
                settings_applied: Iterable[int]) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray,
                                                          np.ndarray] | None:
        """Record the observed columns: readings (and settings the law was not evaluated at) are rounded, then y.

        Returns ``(x_support_obs, x_validation_obs, y_support_obs, y_validation_obs)``; an x pair stays None when no
        x column changed and none was given. None <=> a rounded value left the float range (reject the draw)."""
        applied = set(settings_applied)
        n_s = x_support.shape[0]
        x_cols = [j for j, (kind, res) in enumerate(self.x)
                  if res is not None and (kind == READING or (kind == SETTING and j not in applied))]
        xs_out, xv_out = x_support_obs, x_validation_obs
        if x_cols:
            xs_src = x_support if x_support_obs is None else x_support_obs
            xv_src = x_validation if x_validation_obs is None else x_validation_obs
            both = np.concatenate([np.asarray(xs_src, dtype=np.float64), np.asarray(xv_src, dtype=np.float64)])
            for j in x_cols:
                both[:, j] = self.x[j][1].apply(both[:, j])
            if not np.isfinite(both[:, x_cols]).all():
                return None
            xs_out = both[:n_s].astype(np.asarray(xs_src).dtype)
            xv_out = both[n_s:].astype(np.asarray(xv_src).dtype)
        ys_out, yv_out = y_support_obs, y_validation_obs
        if self.y is not None:
            ys = np.asarray(y_support_obs, dtype=np.float64)
            yv = np.asarray(y_validation_obs, dtype=np.float64)
            both_y = self.y.apply(np.concatenate([ys.reshape(-1), yv.reshape(-1)]))
            if not np.isfinite(both_y).all():
                return None
            ys_out = both_y[:ys.size].reshape(ys.shape).astype(np.asarray(y_support_obs).dtype)
            yv_out = both_y[ys.size:].reshape(yv.shape).astype(np.asarray(y_validation_obs).dtype)
        return xs_out, xv_out, ys_out, yv_out


_SPEC_KEYS = ("p_rounded", "p_significant", "digits", "relative_step", "p_setting")


def _range(spec: Any, name: str) -> tuple[float, float]:
    if not isinstance(spec, (list, tuple)) or len(spec) != 2:
        raise ValueError(f"recording.{name} needs [low, high]")
    lo, hi = float(spec[0]), float(spec[1])
    if not lo <= hi:
        raise ValueError(f"recording.{name} needs [low, high] with low <= high")
    return lo, hi


@dataclass(frozen=True)
class RecordingSpec:
    """The recording prior (dataset config ``sampling.recording``); every key is required, as in the noise spec.

    ``p_rounded`` of the columns (each x and y on its own) are rounded; of those, ``p_significant`` to k significant
    digits with k uniform on ``digits`` (inclusive), the rest to fixed decimals with a step of ``relative_step`` x the
    column's spread, log-uniform, snapped to a power of ten. ``p_setting`` of the rounded x columns are settings,
    the rest readings."""

    p_rounded: float
    p_significant: float
    digits: tuple[int, int]
    relative_step: tuple[float, float]
    p_setting: float

    @classmethod
    def parse(cls, spec: Mapping[str, Any]) -> "RecordingSpec":
        """Validate a ``sampling.recording`` mapping: every key required, unknown keys refused (the prior is pinned,
        never defaulted)."""
        if not isinstance(spec, Mapping) or set(spec) != set(_SPEC_KEYS):
            got = sorted(spec) if isinstance(spec, Mapping) else spec
            raise ValueError(f"recording needs exactly the keys {sorted(_SPEC_KEYS)} (got {got!r}); the prior is "
                             f"pinned, never defaulted")
        d_lo, d_hi = _range(spec["digits"], "digits")
        if d_lo != int(d_lo) or d_hi != int(d_hi):
            raise ValueError("recording.digits needs integers")
        r_lo, r_hi = _range(spec["relative_step"], "relative_step")
        out = cls(p_rounded=float(spec["p_rounded"]), p_significant=float(spec["p_significant"]),
                  digits=(int(d_lo), int(d_hi)), relative_step=(r_lo, r_hi), p_setting=float(spec["p_setting"]))
        for name in ("p_rounded", "p_significant", "p_setting"):
            if not 0.0 <= getattr(out, name) <= 1.0:
                raise ValueError(f"recording.{name} must be in [0, 1]")
        if out.digits[0] < 1 or not 0.0 < out.relative_step[0]:
            raise ValueError("recording needs digits >= 1 and relative_step > 0")
        return out

    def _resolution(self, rng: np.random.Generator) -> Resolution:
        if rng.random() < self.p_significant:
            return Resolution("significant", digits=int(rng.integers(self.digits[0], self.digits[1] + 1)))
        lo, hi = np.log(self.relative_step[0]), np.log(self.relative_step[1])
        return Resolution("decimals", relative_step=float(np.exp(rng.uniform(lo, hi))))

    def draw(self, n_columns: int, rng: np.random.Generator) -> RecordingPlan:
        x: list[tuple[str, Resolution | None]] = []
        for _ in range(n_columns):
            if rng.random() >= self.p_rounded:
                x.append((FULL, None))
                continue
            res = self._resolution(rng)
            x.append((SETTING if rng.random() < self.p_setting else READING, res))
        y = self._resolution(rng) if rng.random() < self.p_rounded else None
        return RecordingPlan(x=tuple(x), y=y)


def apply_settings(block: np.ndarray, settings: Mapping[int, Resolution],
                   row_axis: int) -> tuple[np.ndarray, dict[int, np.ndarray | None]]:
    """Round the setting columns of an x block (a copy). ``block`` is ``(..., rows, columns)`` with rows on
    ``row_axis``; every index before it is one candidate box, with its own decimals grid from its own rows.
    Returns the block and each setting's grid (None for significant digits), for the box's later rows."""
    if not settings:
        return block, {}
    out = np.array(block, dtype=np.float64, copy=True)
    axis = row_axis if out.ndim > 2 else None
    grids = {j: None if res.kind == "significant" else res.grid(out[..., j], axis) for j, res in settings.items()}
    round_settings(out, settings, grids)
    return out.astype(block.dtype, copy=False), grids


def round_settings(out: np.ndarray, settings: Mapping[int, Resolution], grids: Mapping[int, Any]) -> None:
    """Round the setting columns of ``out`` (..., columns) in place, all in one call: a significant-digit column on
    its value's own decimal exponent, a decimals column on its grid (``grids[j]``, broadcast against the column)."""
    cols = list(settings)
    if not cols:
        return
    values = out[..., cols]
    e = np.empty(values.shape, dtype=np.float64)
    sig = [i for i, j in enumerate(cols) if settings[j].kind == "significant"]
    dec = [i for i, j in enumerate(cols) if settings[j].kind != "significant"]
    if sig:
        digits = np.array([settings[cols[i]].digits for i in sig], dtype=np.int64)
        e[..., sig] = decimal_exponent(values[..., sig]) - (digits - 1)
    for i in dec:
        e[..., i] = grids[cols[i]]
    out[..., cols] = _on_grid(values, e)
