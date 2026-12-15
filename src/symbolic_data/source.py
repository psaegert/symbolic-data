"""The level-2 sampler: one concrete :class:`ProblemSource`.

A ``ProblemSource`` turns a level-1 :class:`~symbolic_data.catalog.ProblemCatalog` (or a generator,
or inline problems) into :class:`~symbolic_data.problem.Problem`s, applying the *usage policy* the
catalog deliberately omits: draw ``method``, ``n_support`` / ``n_validation``, ``noise``,
``problems_per_expression``, holdouts/filters, and (for sets lacking intrinsic ranges) a global
sampling fallback. For a frozen data catalog (:mod:`symbolic_data.pools`) ``n_support`` / ``n_validation`` cap
the rows each pass draws from the problem's pools. It is ONE concrete class -- no ABC, no subclasses; the mode is INFERRED from the
config (a ``catalog:`` ref -> SET or GENERATE (a generative ``catalog: {type: ...}`` mapping streams on-the-fly), inline ``problems:`` ->
FIXED).

Reproducibility never comes from a seed: ``rng`` is entropy by default; exact reproduction is
obtained from a fixed/materialized source.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from symbolic_data.numeric import STORAGE_DTYPE
import yaml

from symbolic_data._evaluation import compile_expression, load_engine
from symbolic_data.catalog import Catalog, ProblemCatalog
from symbolic_data.errors import CatalogEntryError, NoValidSampleFoundError
from symbolic_data.exact_eval import ExactYSpec
from symbolic_data.generative import GenerativeCatalog, build_catalog, is_open_generative_ref
from symbolic_data.inputs import has_test_spec
from symbolic_data.noise import NoiseSpec, apply_noise_full, requote_bars
from symbolic_data.pools import draw_from_pools, has_pools
from symbolic_data.problem import Problem
from symbolic_data.recording import RecordingSpec
from symbolic_data.token_ops import normalize_skeleton

# Sampling-policy defaults used when the config / catalog metadata does not specify a value.
_DEFAULT_MAX_TRIALS = 100          # per-slot generation retries before yielding a placeholder Problem
_TRIAL_GROWTH = 4                  # sampling.batch_trials: chunks of 1, 4, 16, 64, ... trials (capped by max_trials)
_DEFAULT_GENERATE_N_SUPPORT = 32   # generative catalogs: support size when `sampling.n_support` is unset
_DEFAULT_SET_N_POINTS = 100        # declarative catalogs: support size when catalog meta omits `n_points`


def _entry_variables(entry: Any) -> list[str]:
    """Best-effort variable-name list for a placeholder, across entry shapes (declarative dict /
    generative list)."""
    variables = getattr(entry, "variables", None)
    if isinstance(variables, dict):
        return list(variables.keys())
    if isinstance(variables, (list, tuple)):
        return list(variables)
    return []


def _entry_skeleton(entry: Any) -> tuple[str, ...] | None:
    """The skeleton a placeholder names: a generated entry's own, else ``None`` (a declarative entry is named by its
    ``eq_id``)."""
    skeleton = getattr(entry, "skeleton", None)
    return tuple(str(token) for token in skeleton) if isinstance(skeleton, (list, tuple)) else None


def _split_support_validation(x_all: np.ndarray, y_all: np.ndarray, n_support: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """First ``n_support`` points -> support, the rest -> validation."""
    n_support = max(1, min(n_support, x_all.shape[0]))
    xs = x_all[:n_support].astype(STORAGE_DTYPE, copy=True)
    ys = y_all[:n_support].astype(STORAGE_DTYPE, copy=True)
    xv = x_all[n_support:].astype(STORAGE_DTYPE, copy=True)
    yv = y_all[n_support:].astype(STORAGE_DTYPE, copy=True)
    return xs, xv, ys, yv


def _inject_noise(array: np.ndarray, noise_level: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise scaled by ``noise_level * std(array)`` (no-op on empty/constant)."""
    if array.size == 0 or noise_level <= 0.0:
        return array.copy()
    std = float(np.std(array))
    if not np.isfinite(std) or std <= 0:
        return array.copy()
    noise = rng.standard_normal(size=array.shape).astype(STORAGE_DTYPE)
    return (array + noise_level * std * noise).astype(STORAGE_DTYPE)


class ProblemSource:
    """Produce :class:`Problem`s from a catalog / generator / inline problems (mode inferred)."""

    def __init__(self, config: Mapping[str, Any] | str | Path, *, simplipy_engine: Any = None, rng: np.random.Generator | None = None) -> None:
        self.config = _load_config(config)
        self._rng = rng
        #: Which input columns an observer of the problem sees (structure x shape noise model only):
        #: ``(variables, used column indices, rng) -> column indices``, or None = every column. Errors in x and the
        #: ``input`` noise structure range over exactly these, so a consumer that shows only some columns (and zeroes
        #: the rest) gets noise that is exchangeable between the columns a law uses and the ones it ignores. The
        #: choice is recorded in ``Problem.noise['observed']``.
        self.observed_columns: Any = None
        # The config key matches the catalog schema (`simplipy_engine:`); the old undocumented
        # `engine:` spelling was never used by any shipped config and is dropped in 0.14.0.
        self._engine_spec = simplipy_engine if simplipy_engine is not None else self.config.get("simplipy_engine", "acj-4-llm_0.16")
        self._engine = simplipy_engine if not isinstance(simplipy_engine, (str, type(None))) else None
        self._catalog: Catalog | None = None

        # mode inference -- exactly one of catalog / problems. A `catalog:` that is a mapping (with a
        # `type:`) is a GENERATIVE catalog (on-the-fly); a string/path is a DECLARATIVE one.
        present = [k for k in ("catalog", "problems") if k in self.config]
        if len(present) != 1:
            raise ValueError("ProblemSource config must specify exactly one of: catalog | problems")
        if "problems" in self.config:
            self.mode = "fixed"
        else:
            # `catalog:` may be a mapping (`{type: ...}`) OR a pre-built Catalog instance OR a
            # string/path / name. A generative mapping or instance -> generate. A STRING ref is
            # resolved + peeked: an OPEN generative spec streams (generate); a FROZEN generative spec
            # (inline skeletons, e.g. a validation set) or a declarative one iterates a fixed set (set).
            catalog_spec = self.config["catalog"]
            if isinstance(catalog_spec, Mapping) or isinstance(catalog_spec, GenerativeCatalog):
                self.mode = "generate"
            elif isinstance(catalog_spec, (str, Path)):
                self.mode = "generate" if is_open_generative_ref(catalog_spec) else "set"
            else:
                self.mode = "set"

        s = dict(self.config.get("sampling", {}))
        self.method = s.get("method", "procedural" if self.mode == "generate" else "iterate")
        # `n_support: prior` (generative catalogs only): draw the per-sample support size from the
        # catalog's OWN support prior (the training-time pattern -- variable support sizes), rather
        # than a fixed count. It implies no validation split (all realized rows are support).
        self._n_support_from_prior = (s.get("n_support") == "prior")
        self.n_support = None if self._n_support_from_prior else s.get("n_support")
        self.n_validation = s.get("n_validation")
        if self._n_support_from_prior and self.n_validation not in (None, 0):
            raise ValueError("sampling.n_support: 'prior' requires n_validation: 0 (the support size is drawn per sample; there is no validation split)")
        # `noise:` is a scalar (legacy relative-Gaussian on y, unchanged semantics) OR a
        # mapping (the mixture prior -- see symbolic_data.noise). With a mixture, the
        # realized per-instance draw lands on Problem.noise; the scalar channel stays off.
        raw_noise = s.get("noise", 0.0)
        self.noise_spec = NoiseSpec.parse(raw_noise) if isinstance(raw_noise, Mapping) else None
        self.noise = 0.0 if self.noise_spec is not None else float(raw_noise)
        # `recording:` (mapping, optional): finite-resolution recording of the x and y columns (settings, readings,
        # rounded y; symbolic_data.recording). Absent = every value at full precision, and no draw is consumed.
        raw_recording = s.get("recording")
        self.recording_spec = RecordingSpec.parse(raw_recording) if raw_recording is not None else None
        # `exact_y:` (true or a mapping, optional): the clean y correctly rounded instead of evaluated in float64
        # (symbolic_data.exact_eval; generative catalogs with a structure x shape noise spec). Absent = float64 y.
        raw_exact = s.get("exact_y")
        self.exact_y = ExactYSpec.parse(raw_exact) if raw_exact not in (None, False) else None
        if self.exact_y is not None and (self.noise_spec is None or self.noise_spec.structure is None):
            raise ValueError("sampling.exact_y needs a structure x shape noise spec (sampling.noise)")
        self.problems_per_expression = int(s.get("problems_per_expression", 1))
        self.layout = s.get("layout", "random")          # X-point layout passed to the distribution
        self.max_trials = int(s.get("max_trials", _DEFAULT_MAX_TRIALS))
        # `batch_trials:` (bool, default false): a generative catalog draws a problem's trials in chunks of 1, 4, 16,
        # 64, ... (GenerativeCatalog.realize_trials) instead of one at a time. Same distribution, fewer calls; the
        # random numbers are drawn in another order, so a given seed yields other problems.
        self.batch_trials = bool(s.get("batch_trials", False))
        # number of expressions to draw from a generative catalog (usage policy); None = unbounded stream
        self._size = int(s["size"]) if s.get("size") is not None else None
        self.holdouts = list(self.config.get("holdouts", []))
        self._exclude_cache: dict[str, set] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | str | Path) -> "ProblemSource":
        """Build a source from a config mapping or a path to a yaml config (alias for the constructor
        with default engine and entropy ``rng``)."""
        return cls(config)

    # --- lazy resources ----------------------------------------------------------------------
    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng()       # entropy; never a fixed default seed
        return self._rng

    def _get_engine(self):
        if self._engine is None:
            self._engine = load_engine(self._engine_spec)
        return self._engine

    def prepare(self, *, simplipy_engine: Any = None) -> None:
        """Optional: inject a shared simplipy engine (so a model adapter and the source agree)."""
        if simplipy_engine is not None:
            self._engine = load_engine(simplipy_engine)

    def _get_catalog(self) -> Catalog:
        if self._catalog is None:
            self._catalog = build_catalog(self.config["catalog"])
        return self._catalog

    @property
    def catalog(self) -> Catalog:
        """The :class:`~symbolic_data.catalog.Catalog` this source samples from (built lazily).

        Lets a consumer that ALSO needs the catalog directly -- e.g. a trainer harvesting raw
        skeletons for prompt features -- share the source's single catalog instance (one engine)
        instead of building a second one.
        """
        return self._get_catalog()

    # --- iteration ---------------------------------------------------------------------------
    def __iter__(self) -> Iterator[Problem]:
        if self.mode == "fixed":
            yield from self._iter_fixed()
        else:
            yield from self._iter_catalog()

    def size_hint(self) -> int | None:
        """Best-effort number of Problems this source will yield, or ``None`` when unbounded.

        ``fixed`` -> inline problem count times ``problems_per_expression``; ``generate`` -> the
        configured ``size`` times ``problems_per_expression`` (``None`` for an unbounded stream);
        ``set`` -> the frozen catalog's problem count, or the entry count times
        ``problems_per_expression``.
        """
        if self.mode == "fixed":
            return len(self.config["problems"]) * self.problems_per_expression
        if self.mode == "generate":
            # an unbounded streaming generative source has no finite size
            return self._size * self.problems_per_expression if self._size is not None else None
        catalog = self._get_catalog()
        if getattr(catalog, "frozen", False):
            return len(catalog.problems or [])
        return len(catalog) * self.problems_per_expression

    @property
    def max_n_support(self) -> int | None:
        """Upper bound on a sampled support size (for buffer pre-allocation): a generative catalog's
        configured support maximum when available, else the fixed ``n_support`` (None if neither)."""
        catalog = self._get_catalog()
        support_sampler = getattr(catalog, "support_sampler", None)
        configured = getattr(support_sampler, "configured_max_n_support", None) if support_sampler is not None else None
        if configured is not None:
            return int(configured)
        return int(self.n_support) if self.n_support is not None else None

    # --- catalog modes (declarative SET + generative GENERATE) -------------------------------
    def _resolve_counts(self, catalog: Catalog) -> tuple[int | None, int]:
        # prior mode: the catalog draws the support size per sample; no fixed count, no validation split
        if self._n_support_from_prior:
            return None, 0
        meta = getattr(catalog, "meta", None) or {}
        defaults = meta.get("sampling_defaults", {})
        if self.n_support is not None:
            n_support = int(self.n_support)
        elif isinstance(catalog, GenerativeCatalog):
            n_support = _DEFAULT_GENERATE_N_SUPPORT
        else:
            n_support = int(defaults.get("n_points", _DEFAULT_SET_N_POINTS))
        n_validation = int(self.n_validation) if self.n_validation is not None else n_support
        return n_support, n_validation

    def _pool_caps(self) -> tuple[int | None, int | None]:
        """The most fitting / test rows a data problem's draw takes: ``n_support`` and ``n_validation``
        (which defaults to ``n_support``); unset means the whole pool."""
        if self._n_support_from_prior:
            raise ValueError("sampling.n_support: 'prior' cannot cap a data catalog's pools (it draws support sizes from a generative prior)")
        n_support = int(self.n_support) if self.n_support is not None else None
        n_validation = int(self.n_validation) if self.n_validation is not None else n_support
        return n_support, n_validation

    def _iter_catalog(self) -> Iterator[Problem]:
        catalog = self._get_catalog()
        if getattr(catalog, "frozen", False):
            # A frozen/materialized catalog already holds realized Problems -- iterate them
            # directly (no sampling), like a fixed source. A data problem (it declares a split
            # rule, symbolic_data.pools) holds pools of rows instead: each pass draws at most
            # n_support fitting and n_validation test rows from them afresh.
            for problem in (catalog.problems or []):
                if problem.is_placeholder:
                    yield problem
                    continue
                if has_pools(problem):
                    problem = draw_from_pools(problem, *self._pool_caps(), self._get_rng())
                if self._passes_filters(problem):
                    yield problem
            return
        if self._n_support_from_prior and not isinstance(catalog, GenerativeCatalog):
            raise ValueError("sampling.n_support: 'prior' requires a generative catalog (it draws the support size from the catalog's support prior)")
        rng = self._get_rng()
        # generative catalogs carry their own engine; declarative ones borrow the source's
        engine = None if isinstance(catalog, GenerativeCatalog) else self._get_engine()
        n_support, n_validation = self._resolve_counts(catalog)
        for entry in catalog.iter_entries(rng, method=self.method, size=self._size):
            for _ in range(self.problems_per_expression):
                problem = self._realize_problem(catalog, entry, n_support, n_validation, engine, rng)
                if problem.is_placeholder or self._passes_filters(problem):
                    yield problem

    def draw(self, index: int, rng: np.random.Generator) -> Problem:
        """Problem ``index`` of a finite catalog, drawn from ``rng`` alone under this source's usage policy.

        The unit a renderer seeds once per problem and run (:mod:`symbolic_data.draws`): a declarative catalog's entry
        ``index`` realized (with the source's ``max_trials`` and placeholder protocol), a data problem's pools drawn
        (:func:`~symbolic_data.pools.draw_from_pools`), a realized problem as stored. Holdouts and filters are not
        applied, and one problem per expression is required, so ``index`` names exactly one problem.
        """
        if self.mode != "set":
            raise ValueError(f"draw(index, rng) needs a finite catalog; this source is in {self.mode!r} mode")
        if self.problems_per_expression != 1:
            raise ValueError("draw(index, rng) needs problems_per_expression: 1 (an index names one problem)")
        catalog = self._get_catalog()
        if isinstance(catalog, GenerativeCatalog):
            raise ValueError("draw(index, rng) needs a declarative or a frozen catalog, not a generative one")
        if getattr(catalog, "frozen", False):
            problem = (catalog.problems or [])[index]
            if problem.is_placeholder or not has_pools(problem):
                return problem
            return draw_from_pools(problem, *self._pool_caps(), rng)
        entries = self.__dict__.setdefault("_entry_order", list(catalog.entries.values()))
        n_support, n_validation = self._resolve_counts(catalog)
        return self._realize_problem(catalog, entries[index], n_support, n_validation, self._get_engine(), rng)

    def _realize_problem(self, catalog: Catalog, entry, n_support: int | None, n_validation: int, engine, rng) -> Problem:
        """Realize one catalog entry into a Problem, applying usage policy (split + noise).

        ``catalog.realize`` owns the intrinsic (X, y) sampling; this method owns the usage policy and
        the placeholder protocol: a transient ``NoValidSampleFoundError`` is retried up to
        ``max_trials``, a permanent ``CatalogEntryError`` becomes a placeholder immediately. A placeholder
        records the reason, the entry's ``eq_id`` and, for a generated entry, its skeleton. When
        ``n_support`` is ``None`` (prior mode) the catalog draws the support size and ALL realized
        rows become support (no validation split). An entry with a ``test`` block
        (:func:`~symbolic_data.inputs.has_test_spec`) draws its validation rows separately, from that block.
        """
        n_points = None if n_support is None else n_support + n_validation
        eq_id = getattr(entry, "id", None)
        # One recording plan per problem. Settings are rounded where x is drawn (every setting column, used or not,
        # so a distractor is recorded like a used column), which only a generative catalog supports; elsewhere they
        # are rounded at observation, like readings. An error in x on a setting is a Berkson error (noise.py).
        plan, settings, used = None, {}, set()
        if self.recording_spec is not None and isinstance(catalog, GenerativeCatalog):
            plan = self.recording_spec.draw(len(entry.variables), rng)
            tokens = set(entry.skeleton)
            used = {j for j, name in enumerate(entry.variables) if name in tokens}
            settings = plan.settings(range(len(entry.variables)))
        realize_kwargs = {"x_settings": settings} if settings else {}
        test_apart = n_support is not None and n_validation > 0 and has_test_spec(getattr(entry, "meta", None) or {})
        try:
            for realized, test in self._realizations(catalog, entry, n_support, n_validation, n_points, engine, rng,
                                                     realize_kwargs, test_apart):
                if test_apart:
                    xs, ys = realized.x.astype(STORAGE_DTYPE, copy=True), realized.y.astype(STORAGE_DTYPE, copy=True)
                    xv, yv = test.x.astype(STORAGE_DTYPE, copy=True), test.y.astype(STORAGE_DTYPE, copy=True)
                else:
                    split_at = realized.x.shape[0] if n_support is None else n_support
                    xs, xv, ys, yv = _split_support_validation(realized.x, realized.y, split_at)
                if xs.size == 0:
                    continue
                if self.recording_spec is not None and plan is None:
                    plan = self.recording_spec.draw(xs.shape[1], rng)
                meta = realized.meta
                if plan is not None:
                    meta = {**realized.meta, "recording": plan.record(settings)}
                ground_truth = dict(
                    skeleton=realized.skeleton, expression=realized.expression,
                    constants=realized.constants, variables=realized.variables, complexity=realized.complexity,
                    eq_id=realized.eq_id, meta=meta, gt_kind="exact",
                )
                if self.noise_spec is not None:
                    observed = None
                    if self.observed_columns is not None and self.noise_spec.structure is not None:
                        tokens = set(realized.skeleton or ())
                        in_law = [k for k, name in enumerate(realized.variables) if name in tokens]
                        observed = self.observed_columns(list(realized.variables), in_law, rng)
                    evaluate = None
                    if settings:
                        y_clean = np.concatenate([ys.reshape(-1), yv.reshape(-1)]).astype(np.float64)

                        def _reevaluate(x_true, moved, _entry=entry, _constants=realized.constants, _y=y_clean,
                                        _used=frozenset(used)):
                            # a law is evaluated again only when a column it uses moved
                            return catalog.evaluate(_entry, x_true, _constants) if _used.intersection(moved) else _y
                        evaluate = _reevaluate
                    exact = exact_record = None
                    if self.exact_y is not None:
                        if not isinstance(catalog, GenerativeCatalog) or test_apart:
                            raise ValueError("sampling.exact_y needs a generative catalog without a separate test block")
                        exact, exact_record = self.exact_y.evaluator(realized.skeleton or (), realized.constants or (),
                                                                     realized.variables)
                    noised = apply_noise_full(self.noise_spec, ys, yv, rng, x_support=xs, x_validation=xv,
                                              x_observed=observed, x_berkson=list(settings), evaluate=evaluate,
                                              exact=exact,
                                              exact_below=0.0 if self.exact_y is None else self.exact_y.noise_below)
                    if noised is None:
                        # This noise draw pushed a target past the FLOAT64 boundary: reject the
                        # trial like an invalid support draw. Rare now that the bar is f64 --
                        # it was 5e-5 of instance-draws at the f32 bar -- but multiplicative
                        # noise and the outlier shove can still overflow, so the guard stays.
                        continue
                    if noised.x_true_support is not None:     # a Berkson error moved the true x and its y
                        xs, xv = noised.x_true_support, noised.x_true_validation
                    if noised.y_true_support is not None:     # ... or the clean y is the correctly rounded one
                        ys, yv = noised.y_true_support, noised.y_true_validation
                    if exact_record is not None:
                        ground_truth["meta"] = {**(ground_truth["meta"] or {}), "exact_y": exact_record}
                    xs_obs, xv_obs = noised.x_support_noisy, noised.x_validation_noisy
                    ys_obs, yv_obs = noised.y_support_noisy, noised.y_validation_noisy
                    y_err_s, y_err_v = noised.y_err_support, noised.y_err_validation
                    x_err_s, x_err_v = noised.x_err_support, noised.x_err_validation
                    if plan is not None:
                        recorded = plan.observe(xs, xv, xs_obs, xv_obs, ys_obs, yv_obs, settings)
                        if recorded is None:
                            continue        # a rounded value left the float range: reject like an overflow
                        xs_obs, xv_obs, ys_obs, yv_obs = recorded
                        n_s = xs.shape[0]
                        cat = lambda a, b: None if a is None else np.concatenate([a, b])  # noqa: E731
                        readings = [j for j, (kind, res) in enumerate(plan.x)
                                    if res is not None and (kind == "reading" or j not in settings)]
                        y_err, x_err = requote_bars(
                            noised.draw, cat(ys, yv).reshape(-1), cat(ys_obs, yv_obs).reshape(-1),
                            cat(y_err_s, y_err_v), cat(xs, xv), cat(xs_obs, xv_obs), cat(x_err_s, x_err_v),
                            readings, y_rounded=plan.y is not None)
                        if y_err is not None:
                            y_err_s, y_err_v = y_err[:n_s].astype(y_err_s.dtype), y_err[n_s:].astype(y_err_s.dtype)
                        if x_err is not None:
                            x_err_s, x_err_v = x_err[:n_s].astype(x_err_s.dtype), x_err[n_s:].astype(x_err_s.dtype)
                    return Problem(
                        x_support=xs, y_support=ys, y_support_noisy=ys_obs,
                        x_validation=xv, y_validation=yv, y_validation_noisy=yv_obs,
                        outlier_mask_support=noised.outlier_mask_support,
                        outlier_mask_validation=noised.outlier_mask_validation,
                        x_support_noisy=xs_obs, x_validation_noisy=xv_obs,
                        y_err_support=y_err_s, y_err_validation=y_err_v,
                        x_err_support=x_err_s, x_err_validation=x_err_v,
                        noise=noised.draw, **ground_truth,
                    )
                ys_obs, yv_obs = _inject_noise(ys, self.noise, rng), _inject_noise(yv, self.noise, rng)
                xs_obs = xv_obs = None
                if plan is not None:
                    recorded = plan.observe(xs, xv, None, None, ys_obs, yv_obs, settings)
                    if recorded is None:
                        continue
                    xs_obs, xv_obs, ys_obs, yv_obs = recorded
                return Problem(
                    x_support=xs, y_support=ys, y_support_noisy=ys_obs,
                    x_validation=xv, y_validation=yv, y_validation_noisy=yv_obs,
                    x_support_noisy=xs_obs, x_validation_noisy=xv_obs,
                    noise=self.noise, **ground_truth,
                )
        except CatalogEntryError as exc:
            return Problem.placeholder(variables=_entry_variables(entry), reason=str(exc),
                                       skeleton=_entry_skeleton(entry), eq_id=eq_id)
        return Problem.placeholder(variables=_entry_variables(entry), reason="max_trials_exhausted",
                                   skeleton=_entry_skeleton(entry), eq_id=eq_id)

    def _realizations(self, catalog: Catalog, entry, n_support: int | None, n_validation: int, n_points: int | None,
                      engine, rng, realize_kwargs: dict, test_apart: bool) -> Iterator[tuple[Any, Any]]:
        """The successful realizations of ``entry`` within ``max_trials`` trials, as ``(realized, test)`` (``test`` is
        None unless the entry's test rows are drawn apart). A trial that raises :class:`NoValidSampleFoundError` is
        used up silently. With ``batch_trials`` (generative catalogs, no separate test rows) the trials are drawn in
        chunks of 1, 4, 16, ... through :meth:`GenerativeCatalog.realize_trials`; a chunk whose realization the caller
        rejects is used up to its accepted trial, and the next chunk starts after it."""
        if self.batch_trials and not test_apart and isinstance(catalog, GenerativeCatalog):
            used, chunk = 0, 1
            while used < self.max_trials:
                trials = min(chunk, self.max_trials - used)
                chunk *= _TRIAL_GROWTH
                realized, n_used = catalog.realize_trials(entry, n_points, rng, trials=trials, engine=engine,
                                                          layout=self.layout, **realize_kwargs)
                used += n_used
                if realized is not None:
                    yield realized, None
            return
        for _ in range(self.max_trials):
            test = None
            try:
                if test_apart:
                    # one run's per-run values (an entry's ``per_run`` params) are shared by its fitting and test rows
                    shared = ({"per_run_values": catalog.draw_per_run(entry, rng)}
                              if (getattr(entry, "meta", None) or {}).get("per_run") else {})
                    realized = catalog.realize(entry, n_support, rng, engine=engine, layout=self.layout, **shared)
                    test = catalog.realize(entry, n_validation, rng, engine=engine, layout=self.layout, part="test", **shared)
                else:
                    realized = catalog.realize(entry, n_points, rng, engine=engine, layout=self.layout,
                                               **realize_kwargs)
            except NoValidSampleFoundError:
                continue
            yield realized, test

    # --- FIXED mode (inline pre-supplied problems) -------------------------------------------
    def _iter_fixed(self) -> Iterator[Problem]:
        for body in self.config["problems"]:
            problem = body if isinstance(body, Problem) else Problem.from_dict(body)
            if problem.is_placeholder or self._passes_filters(problem):
                yield problem

    # --- GENERATE mode (on-the-fly procedural skeletons) -------------------------------------
    # --- filters / holdouts ------------------------------------------------------------------
    def _passes_filters(self, problem: Problem) -> bool:
        for rule in self.holdouts:
            if "filter" in rule and not _passes_filter(problem, rule["filter"]):
                return False
            if "exclude" in rule and self._is_excluded(problem, rule["exclude"]):
                return False
        return True

    def _is_excluded(self, problem: Problem, ref: str) -> bool:
        """Decontamination: drop a problem whose SKELETON matches one in the excluded catalog.

        Matching is at the skeleton level via :func:`simplipy.normalize_skeleton`, which collapses
        constants to ``<constant>`` AND canonicalizes variable names (``v3 -> x3``). So decontamination
        is structural (a generated ``x1..`` skeleton is dropped if it matches a held-out FastSRB
        ``v1..`` expression's structure) and constant-agnostic -- the leak-safe behaviour a held-out
        evaluation set needs. The excluded ``ref`` resolves via :func:`build_catalog`, so it may be a
        declarative catalog (skeletons from its expressions) OR a generative one (its skeleton set);
        never a "catalog" file. Functional-equivalence decontamination is a later refinement.
        """
        # Key off the problem's SKELETON (the structural form), not its `expression`: the exclusion
        # keys are built from skeletons, and a realized `expression` may be the CONCRETE formula (its
        # parsed structure differs from the simplified skeleton). normalize_skeleton canonicalizes
        # variables so the comparison stays cross-namespace (v3 <-> x3).
        if problem.skeleton is None:
            return False
        if ref not in self._exclude_cache:
            self._exclude_cache[ref] = self._exclusion_keys(ref)
        return tuple(normalize_skeleton(list(problem.skeleton))) in self._exclude_cache[ref]

    def _exclusion_keys(self, ref: str) -> set:
        """Skeleton keys of the excluded catalog (normalized: constants collapsed, variables canonical)."""
        catalog = build_catalog(ref)
        keys: set[tuple[str, ...]] = set()
        if isinstance(catalog, GenerativeCatalog):
            for skeleton in catalog.skeletons:
                keys.add(tuple(normalize_skeleton(list(skeleton))))
            return keys
        # A FROZEN ProblemCatalog (a materialized .npz) holds realized Problems in `.problems`, not
        # declarative `.entries` -- `iter_expressions()` would yield nothing, so excluding one would be
        # a SILENT no-op. Key off each problem's normalized expression directly.
        if isinstance(catalog, ProblemCatalog) and getattr(catalog, "frozen", False):
            for problem in (catalog.problems or []):
                if problem.skeleton is not None:
                    keys.add(tuple(normalize_skeleton(list(problem.skeleton))))
            return keys
        engine = self._get_engine()
        for entry in catalog.iter_expressions():
            try:
                compiled = compile_expression(engine, entry.id, entry.prepared, entry.variables, name=catalog.name)
            except Exception:  # noqa: BLE001 - skip an entry that fails to compile
                continue
            keys.add(tuple(normalize_skeleton(list(compiled["prefix"]))))
        return keys

    # --- materialize / freeze ----------------------------------------------------------------
    def materialize(self, n: int | None = None) -> "ProblemSource":
        """Sample once and FREEZE -> a FIXED-mode source that re-iterates the identical Problems.

        This is the reproducibility mechanism (no seeds): the returned source holds the realized
        Problems, so iterating it any number of times yields byte-identical data, and it is
        identical across models/runs. ``n`` caps the number of problems (required for an unbounded
        generate source without a ``size``).
        """
        frozen: list[dict] = []
        for problem in self:
            frozen.append(problem.to_dict())
            if n is not None and len(frozen) >= n:
                break
        return ProblemSource({"problems": frozen})

    def to_catalog(self, name: str | None = None, n: int | None = None) -> ProblemCatalog:
        """Materialize once and return a FROZEN ProblemCatalog (persist via ``.save(path)``).

        The frozen catalog holds the realized Problems; loading it back (``load_catalog``) and
        iterating yields byte-identical data -- the shareable form of ``materialize()``.
        """
        problems: list[Problem] = []
        for problem in self:
            problems.append(problem)
            if n is not None and len(problems) >= n:
                break
        cat_name = name or (str(self.config["catalog"]) if self.mode == "set" else "materialized")
        return ProblemCatalog.from_problems(problems, name=cat_name)


def _passes_filter(problem: Problem, spec: Mapping[str, Any]) -> bool:
    if spec.get("finite") and not problem.is_finite():
        return False
    if "max_complexity" in spec and problem.complexity is not None and problem.complexity > spec["max_complexity"]:
        return False
    # Structural filters apply only to problems WITH a skeleton: for black-box problems
    # (gt_kind='none') n_variables_used is 0 by construction, and filtering on it would
    # silently drop or keep rows for the wrong reason.
    if "n_variables" in spec and problem.skeleton is not None and problem.n_variables_used != spec["n_variables"]:
        return False
    if "max_variables" in spec and problem.skeleton is not None and problem.n_variables_used > spec["max_variables"]:
        return False
    return True


def _load_config(config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config, (str, Path)):
        return yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("ProblemSource config must be a mapping or a path to a yaml file")
