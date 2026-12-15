"""Helpers for sampling mixed continuous/quantized support points."""
from __future__ import annotations

import functools
from copy import deepcopy
from typing import Any, Callable, Collection, Dict, Sequence

import numpy as np

from symbolic_data.numeric import STORAGE_DTYPE

from symbolic_data.distributions import ELEMENTWISE_IID_BASES, VECTOR_PARAM_BASES, sampler_box_batch, sampler_dist
from symbolic_data.prior_factory import build_prior_callable
from symbolic_data.recording import Resolution, apply_settings, round_settings


def _independent_columns_fast_path(prior: Callable[..., np.ndarray]) -> str | None:
    """How to draw k independent columns in ONE call, if provably safe for ``prior``.

    ``"sampler"``: a ``sampler``-form prior over a vectorizable base -- one call with
    ``per_column_params=True`` draws each column's parameters independently.
    ``"iid"``: an elementwise-iid builtin -- one ``(n, k)`` call IS k independent columns.
    ``None``: anything else (mixtures, custom callables, hierarchical non-vector bases)
    keeps the per-column loop, because a single ``(n, k)`` call would let one internal
    parameter draw correlate the columns.
    """
    if isinstance(prior, functools.partial):
        if prior.func is sampler_dist:
            if prior.keywords.get("base_dist_name") in VECTOR_PARAM_BASES:
                return "sampler"
            return None
        if prior.func in ELEMENTWISE_IID_BASES:
            return "iid"
    return None


class SupportSamplingError(Exception):
    """Raised when support sampling fails to satisfy the configured constraints."""


def _to_scalar(value: Any) -> float:
    array = np.asarray(value).reshape(-1)
    if array.size == 0:
        raise ValueError("Expected scalar-compatible value, received empty array.")
    return float(array[0])


class ScaleTransform:
    """Apply a global log10 scale sampled from a prior."""

    def __init__(self, scale_prior: Callable[..., np.ndarray], *, probability: float = 1.0) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Transform probability must be within [0, 1].")

        self._scale_prior = scale_prior
        self.probability = float(probability)

    def apply(self, support: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        scale_factor = 10.0 ** _to_scalar(self._scale_prior(size=1, rng=rng))
        support *= scale_factor
        return support.astype(STORAGE_DTYPE, copy=False)


class QuantizeTransform:
    """Quantize up to D-1 dimensions using sampled bin counts and edges."""

    _ABS_SPAN_EPS = 1e-12
    _REL_SPAN_EPS = 1e-9

    def __init__(
        self,
        n_variables: int,
        d_quantized_sampler: Callable[..., np.ndarray],
        n_bins_sampler: Callable[..., np.ndarray],
        *,
        max_bins: int,
        strategy: str,
        allow_all_dimensions: bool = False,
        probability: float = 1.0,
    ) -> None:
        self.n_variables = n_variables
        self._d_quantized_sampler = d_quantized_sampler
        self._n_bins_sampler = n_bins_sampler
        self.max_bins = max(2, int(max_bins))
        self.strategy = strategy
        self._is_even_strategy = strategy == "even"
        self.allow_all_dimensions = allow_all_dimensions
        if not 0.0 <= probability <= 1.0:
            raise ValueError("Transform probability must be within [0, 1].")
        self.probability = float(probability)

    def apply(self, support: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_dims = support.shape[1]
        if n_dims == 0:
            return support

        max_quantizable = n_dims if self.allow_all_dimensions else max(0, n_dims - 1)
        if max_quantizable <= 0:
            return support

        raw_dims = self._d_quantized_sampler(size=1, rng=rng)
        d_quantized = int(round(_to_scalar(raw_dims)))
        d_quantized = max(0, min(max_quantizable, d_quantized))
        if d_quantized == 0:
            return support

        dims = rng.choice(n_dims, size=d_quantized, replace=False)
        if dims.size == 0:
            return support.astype(STORAGE_DTYPE, copy=False)

        columns = support[:, dims]
        mins = np.min(columns, axis=0)
        maxs = np.max(columns, axis=0)
        span = maxs - mins

        scale = np.maximum(np.abs(mins), np.abs(maxs))
        tolerance = np.maximum(self._ABS_SPAN_EPS, self._REL_SPAN_EPS * scale)

        finite = np.isfinite(mins) & np.isfinite(maxs)
        active_mask = finite & (span > tolerance)
        if not np.any(active_mask):
            return support.astype(STORAGE_DTYPE, copy=False)

        active_dims = dims[active_mask]
        active_columns = columns[:, active_mask]
        active_mins = mins[active_mask]
        active_maxs = maxs[active_mask]

        quantized = self._quantize_dimensions(active_columns, active_mins, active_maxs, rng)
        if quantized is not None:
            support[:, active_dims] = quantized

        return support.astype(STORAGE_DTYPE, copy=False)

    def _quantize_dimensions(
        self,
        values: np.ndarray,
        mins: np.ndarray,
        maxs: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray | None:
        if values.ndim != 2 or values.shape[1] == 0:
            return None

        n_dims = values.shape[1]
        raw_bins = self._n_bins_sampler(size=n_dims, rng=rng)
        n_bins = np.round(raw_bins).astype(int, copy=False)
        n_bins = np.clip(n_bins, 2, self.max_bins)

        if self._is_even_strategy:
            return self._quantize_even(values, mins, maxs, n_bins)

        result = np.asarray(values, dtype=np.float64, order="C", copy=True)
        updated = False

        for idx in range(n_dims):
            bins = int(n_bins[idx])
            if bins < 2:
                continue

            min_val = float(mins[idx])
            max_val = float(maxs[idx])
            if not np.isfinite(min_val) or not np.isfinite(max_val):
                continue

            edges = self._build_edges(min_val, max_val, bins, rng)
            centers = 0.5 * (edges[:-1] + edges[1:])
            indices = np.searchsorted(edges[1:-1], result[:, idx], side="left")
            if centers.shape[0] > 1:
                np.minimum(indices, centers.shape[0] - 1, out=indices)
            result[:, idx] = centers[indices]
            updated = True

        if not updated:
            return None

        return result.astype(values.dtype, copy=False)

    def _quantize_even(
        self,
        values: np.ndarray,
        mins: np.ndarray,
        maxs: np.ndarray,
        n_bins: np.ndarray,
    ) -> np.ndarray | None:
        if values.size == 0:
            return None

        spans = maxs - mins
        # Broadcast-ready views
        mins_view = mins.reshape(1, -1)
        spans_view = spans.reshape(1, -1)
        bins_view = n_bins.astype(np.float64, copy=False).reshape(1, -1)

        values64 = np.asarray(values, dtype=np.float64, order="C")
        normalized = (values64 - mins_view) / spans_view
        np.clip(normalized, 0.0, 1.0 - np.finfo(np.float64).eps, out=normalized)

        indices = np.floor(normalized * bins_view).astype(np.int64, copy=True)
        max_indices = (n_bins - 1).reshape(1, -1)
        np.minimum(indices, max_indices, out=indices)
        centers = mins_view + (indices + 0.5) * spans_view / bins_view

        return centers.astype(values.dtype, copy=False)

    def _build_edges(self, min_val: float, max_val: float, n_bins: int, rng: np.random.Generator) -> np.ndarray:
        # Unreachable via the normal dispatch: _quantize_dimensions routes the
        # 'even' strategy to _quantize_even before ever calling _build_edges
        # (see self._is_even_strategy). Kept as a defensive fallback only.
        if self.strategy == "even":
            return np.linspace(min_val, max_val, num=n_bins + 1, dtype=np.float64)

        if self.strategy == "uniform":
            internal_count = n_bins - 1
            if internal_count <= 0:
                return np.array([min_val, max_val], dtype=np.float64)

            for _ in range(8):
                internal = rng.uniform(min_val, max_val, size=internal_count)
                internal = np.unique(np.sort(internal))
                if internal.size >= internal_count:
                    internal = internal[:internal_count]
                    break
            else:
                return np.linspace(min_val, max_val, num=n_bins + 1, dtype=np.float64)

            if internal.size < internal_count:
                filler = np.linspace(min_val, max_val, num=n_bins + 1, dtype=np.float64)[1:-1]
                needed = internal_count - internal.size
                internal = np.sort(np.concatenate((internal, filler[:needed])))

            return np.concatenate(([min_val], internal, [max_val]))

        raise ValueError(f"Unsupported binning strategy '{self.strategy}'.")


class SupportSampler:
    """Sample support points while mixing continuous draws with optional transformations."""

    def __init__(
        self,
        n_variables: int,
        independent_dimensions: bool,
        config: Dict[str, Any] | None = None,
    ) -> None:
        self.n_variables = n_variables
        self.independent_dimensions = independent_dimensions
        self.config = deepcopy(config or {})

        self.require_unique = bool(self.config.get("require_unique", False))

        self.support_prior_spec = self.config.get("support_prior")
        if self.support_prior_spec is None:
            raise ValueError("Support sampler configuration must include 'support_prior'.")

        self.n_support_prior_spec = self.config.get("n_support_prior")
        if self.n_support_prior_spec is None:
            raise ValueError("Support sampler configuration must include 'n_support_prior'.")

        self._configured_max_n_support = self._extract_max_n_support(self.n_support_prior_spec)

        support_prior_callable = self.ensure_prior_callable(self.support_prior_spec)
        if support_prior_callable is None:
            raise ValueError("Failed to construct callable from 'support_prior' specification.")
        self.support_prior: Callable[..., np.ndarray] = support_prior_callable

        n_support_prior_callable = self.ensure_prior_callable(self.n_support_prior_spec)
        if n_support_prior_callable is None:
            raise ValueError("Failed to construct callable from 'n_support_prior' specification.")
        self.n_support_prior: Callable[..., np.ndarray] = n_support_prior_callable

        self.scale_transform: ScaleTransform | None = None
        self.quantize_transform: QuantizeTransform | None = None
        self._post_scale_transforms: list[Any] = []

        legacy_keys = {"support_scale_prior", "quantized"}
        unexpected = legacy_keys.intersection(self.config.keys())
        if unexpected:
            raise ValueError(
                "Support sampler configuration uses removed legacy fields: "
                + ", ".join(sorted(unexpected))
                + ". Convert configs to the transform-based schema."
            )

        transforms_cfg = self.config.get("transforms")
        if transforms_cfg is not None:
            self._initialize_transforms(transforms_cfg)

    @staticmethod
    def _extract_max_n_support(spec: Any) -> int | None:
        if spec is None:
            return None

        if isinstance(spec, dict):
            kwargs = spec.get("kwargs") or {}
            candidates: list[int] = []
            for key in ("max_value", "max", "high"):
                if key in kwargs:
                    try:
                        candidates.append(int(kwargs[key]))
                    except (TypeError, ValueError):
                        continue

            values = kwargs.get("values")
            if values is not None:
                try:
                    iter_values = list(values)
                except TypeError:
                    iter_values = []
                for value in iter_values:
                    try:
                        candidates.append(int(value))
                    except (TypeError, ValueError):
                        return None

            if candidates:
                return max(candidates)

        if isinstance(spec, list):
            maxima = [SupportSampler._extract_max_n_support(item) for item in spec]
            filtered = [value for value in maxima if value is not None]
            if filtered:
                return max(int(value) for value in filtered)

        return None

    @property
    def configured_max_n_support(self) -> int | None:
        """Return the maximum support size implied by the configuration, if available."""
        return self._configured_max_n_support

    @staticmethod
    def ensure_prior_callable(spec: Any | None) -> Callable[..., np.ndarray] | None:
        """Normalize prior specifications into callables."""
        if spec is None:
            return None
        if callable(spec):
            return spec
        if isinstance(spec, (dict, list)):
            return build_prior_callable(spec)
        raise TypeError(
            "Prior specification must be a callable or configuration dict/list; "
            f"got {type(spec).__name__}."
        )

    def sample_n_support(self, rng: np.random.Generator | None = None) -> int:
        """Sample the number of support points to generate."""
        rng = rng if rng is not None else np.random.default_rng()
        raw = self.n_support_prior(size=1, rng=rng)
        count = int(round(_to_scalar(raw)))
        return max(1, count)

    def sample_n_supports(self, n: int, rng: np.random.Generator | None = None) -> list[int]:
        """``n`` support sizes, iid, each distributed as :meth:`sample_n_support`'s: one draw of ``n`` values when the
        size prior is elementwise iid (one ``size=n`` call is then ``n`` independent draws), else one call each."""
        rng = rng if rng is not None else np.random.default_rng()
        if n <= 0:
            return []
        if _independent_columns_fast_path(self.n_support_prior) == "iid":
            raw = np.asarray(self.n_support_prior(size=n, rng=rng), dtype=np.float64).reshape(-1)
            if raw.size == n:
                return [max(1, int(round(float(v)))) for v in raw]
        return [self.sample_n_support(rng=rng) for _ in range(n)]

    def sample(
        self,
        n_support: int,
        support_prior: Callable[..., np.ndarray] | None = None,
        support_scale_prior: Callable[..., np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
        settings: "dict[int, Resolution] | None" = None,
    ) -> np.ndarray:
        """``settings``: x columns recorded as round settings (:mod:`symbolic_data.recording`), rounded last, after
        every transform, with one decimals grid from all drawn rows."""
        if n_support <= 0:
            raise SupportSamplingError("n_support must be positive.")
        rng = rng if rng is not None else np.random.default_rng()

        support_prior_fn = support_prior or self.support_prior
        if support_prior_fn is None:
            raise SupportSamplingError("Support prior must be defined before sampling.")

        support = self._draw_continuous_support(n_support, support_prior_fn, rng)

        transforms: list[Any] = []
        if support_scale_prior is not None:
            transforms.append(ScaleTransform(support_scale_prior))
        elif self.scale_transform is not None:
            transforms.append(self.scale_transform)

        transforms.extend(self._post_scale_transforms)

        for transform in transforms:
            probability = float(getattr(transform, "probability", 1.0))
            if probability <= 0.0:
                continue
            if probability < 1.0 and rng.random() >= probability:
                continue
            support = transform.apply(support, rng)

        if settings:
            support, _ = apply_settings(support, settings, row_axis=0)
        self._maybe_check_unique(support, n_support)
        return support.astype(STORAGE_DTYPE, copy=False)

    def sample_box_batch(
        self,
        n_boxes: int,
        n_probe: int,
        n_total: "int | Sequence[int]",
        rng: np.random.Generator | None = None,
        settings: "dict[int, Resolution] | None" = None,
        law_columns: "Collection[int] | None" = None,
    ) -> "tuple[np.ndarray, Callable[[int], np.ndarray], Callable[[int], np.ndarray]] | None":
        """``n_boxes`` boxes at once, each split into an ``n_probe``-row probe block
        (returned eagerly as ``(n_boxes, n_probe, k)``) and a ``draw_rest(j)`` callable
        producing the remaining rows of box ``j`` on demand. Rows are iid given each
        box's parameters, so any schedule of blocks is distribution-identical to
        drawing every box in one piece -- and boxes never drawn to completion (probe
        failed, or a box after the accepted one) simply consume nothing further.
        Returns ``None`` whenever block drawing is unsafe: transforms or uniqueness
        checking configured (they act on the whole matrix with their own per-call
        draws), a prior the block drawer cannot classify, or a ``sampler``-form prior
        under dependent dimensions (its single parameter set spans all columns, which
        the per-column drawer would redraw). ``settings``: x columns recorded as round
        settings (:mod:`symbolic_data.recording`); each box's decimals grid comes from
        its probe rows and holds for its remaining rows. ``law_columns``: the columns the
        law reads (None = all). A setting column outside them cannot decide acceptance,
        so it is rounded only in the box that is used: ``finish(j)`` rounds it in box
        ``j``'s probe rows (in place) and returns them, with the grid from the same
        unrounded rows, so the values are those of rounding every box. ``n_total``: the rows of every box, or one
        count per box (boxes of several trials, each trial with its own support size).

        Returns ``(probes, draw_rest, finish)``."""
        if self.require_unique or self.scale_transform is not None or self._post_scale_transforms:
            return None
        totals = np.broadcast_to(np.asarray(n_total, dtype=np.int64).reshape(-1), (n_boxes,)) if n_boxes > 0 else None
        if self.support_prior is None or n_boxes <= 0 or n_probe <= 0 or int(totals.min()) < n_probe:
            return None
        if (isinstance(self.support_prior, functools.partial)
                and self.support_prior.func is sampler_dist and not self.independent_dimensions):
            return None
        rng = rng if rng is not None else np.random.default_rng()
        batch = sampler_box_batch(self.support_prior, self.n_variables, n_boxes, rng)
        if batch is None:
            return None
        draw_all, draw_one = batch

        probes = np.asarray(draw_all(n_probe), dtype=np.float64)
        probes = probes.reshape(n_boxes, n_probe, self.n_variables).astype(STORAGE_DTYPE)
        settings = settings or {}
        now = {c: res for c, res in settings.items() if law_columns is None or c in law_columns}
        deferred = {c: res for c, res in settings.items() if c not in now}
        grids: dict = {}
        if now:
            probes, grids = apply_settings(probes, now, row_axis=1)
        deferred_grids: dict[int, dict] = {}
        finished: set[int] = set()

        def box_grids(j: int) -> dict:
            # a deferred column's grid comes from box j's probe rows before they are rounded
            if j not in deferred_grids:
                deferred_grids[j] = {c: None if res.kind == "significant" else res.grid(probes[j, :, c])
                                     for c, res in deferred.items()}
            return {**{c: None if g is None else g[j] for c, g in grids.items()}, **deferred_grids[j]}

        def finish(j: int) -> np.ndarray:
            if deferred and j not in finished:
                round_settings(probes[j], deferred, box_grids(j))
                finished.add(j)
            return probes[j]

        def draw_rest(j: int) -> np.ndarray:
            n_rest = int(totals[j]) - n_probe
            if n_rest <= 0:
                # Must match the probes' dtype: this sentinel flows into np.concatenate
                # alongside them, and a narrower one silently downcasts the whole box.
                return np.zeros((0, self.n_variables), dtype=STORAGE_DTYPE)
            arr = np.asarray(draw_one(j, n_rest), dtype=np.float64).reshape(n_rest, self.n_variables)
            if settings:
                round_settings(arr, settings, box_grids(j))
            return arr.astype(STORAGE_DTYPE)

        return probes, draw_rest, finish

    def _draw_continuous_support(
        self,
        n_support: int,
        support_prior: Callable[..., np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.independent_dimensions:
            fast_path = _independent_columns_fast_path(support_prior)
            if fast_path == "sampler":
                base = support_prior(size=(n_support, self.n_variables), rng=rng, per_column_params=True)
                support = np.asarray(base, dtype=np.float64).reshape(n_support, self.n_variables)
            elif fast_path == "iid":
                base = support_prior(size=(n_support, self.n_variables), rng=rng)
                support = np.asarray(base, dtype=np.float64).reshape(n_support, self.n_variables)
            else:
                columns = []
                for _ in range(self.n_variables):
                    samples = support_prior(size=(n_support, 1), rng=rng)
                    column = np.asarray(samples, dtype=np.float64).reshape(n_support)
                    columns.append(column)
                support = np.stack(columns, axis=1)
        else:
            base = support_prior(size=(n_support, self.n_variables), rng=rng)
            support = np.asarray(base, dtype=np.float64).reshape(n_support, self.n_variables)
        return support.astype(STORAGE_DTYPE)

    def _initialize_transforms(self, transforms_cfg: Any) -> None:
        if not isinstance(transforms_cfg, list):
            raise TypeError("'transforms' configuration must be a list of transform definitions.")

        for transform_cfg in transforms_cfg:
            if not isinstance(transform_cfg, dict):
                raise TypeError("Each transform configuration must be a mapping.")

            transform_type = str(transform_cfg.get("type", "")).strip().lower()
            probability_raw = transform_cfg.get("probability", 1.0)
            try:
                probability = float(probability_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("Transform probability must be a numeric value.") from exc

            if transform_type == "scale":
                prior_spec = transform_cfg.get("prior")
                if prior_spec is None:
                    raise ValueError("Scale transform requires a 'prior' specification.")

                prior_callable = self.ensure_prior_callable(prior_spec)
                if prior_callable is None:
                    raise ValueError("Failed to construct callable for scale transform prior.")

                if self.scale_transform is not None:
                    raise ValueError("Multiple scale transforms are not supported.")

                self.scale_transform = ScaleTransform(prior_callable, probability=probability)
            elif transform_type == "quantize":
                transform = self._build_quantize_transform(transform_cfg, probability=probability)
                if self.quantize_transform is not None:
                    raise ValueError("Multiple quantize transforms are not supported.")

                self.quantize_transform = transform
                self._post_scale_transforms.append(transform)
            else:
                raise ValueError(f"Unsupported transform type '{transform_type}'.")

    def _build_quantize_transform(self, quantize_cfg: Any, *, probability: float) -> QuantizeTransform:
        if not isinstance(quantize_cfg, dict):
            raise TypeError("Quantize transform configuration must be a mapping.")

        if "d_quantized" not in quantize_cfg or "n_bins" not in quantize_cfg:
            raise ValueError("Quantize transform requires 'd_quantized' and 'n_bins' specifications.")

        d_quantized_sampler = self.ensure_prior_callable(quantize_cfg["d_quantized"])
        if d_quantized_sampler is None:
            raise ValueError("Failed to build sampler for 'd_quantized'.")

        n_bins_sampler = self.ensure_prior_callable(quantize_cfg["n_bins"])
        if n_bins_sampler is None:
            raise ValueError("Failed to build sampler for 'n_bins'.")

        max_bins_cfg = quantize_cfg.get("max_bins")
        if max_bins_cfg is None:
            inferred_max = self._extract_max_n_support(quantize_cfg["n_bins"])
            max_bins = max(2, inferred_max) if inferred_max is not None else 64
        else:
            max_bins = int(max(2, max_bins_cfg))

        strategy = str(quantize_cfg.get("strategy", "even")).lower()
        if strategy not in {"even", "uniform"}:
            raise ValueError(f"Unsupported quantize strategy '{strategy}'.")

        allow_all_dims = bool(quantize_cfg.get("allow_all_dimensions", False))

        return QuantizeTransform(
            n_variables=self.n_variables,
            d_quantized_sampler=d_quantized_sampler,
            n_bins_sampler=n_bins_sampler,
            max_bins=max_bins,
            strategy=strategy,
            allow_all_dimensions=allow_all_dims,
            probability=probability,
        )

    def _maybe_check_unique(self, support: np.ndarray, expected: int) -> None:
        if not self.require_unique:
            return
        unique_rows = np.unique(support, axis=0)
        if unique_rows.shape[0] != expected:
            raise SupportSamplingError(
                "Duplicate support points detected after sampling; consider disabling 'require_unique'."
            )
