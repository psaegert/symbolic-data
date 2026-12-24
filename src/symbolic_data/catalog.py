"""The level-1 data artifact: a :class:`ProblemCatalog`.

A catalog is a declarative, versioned, reusable collection of symbolic-regression problems --
expressions plus their *intrinsic* per-variable sampling -- with no usage policy (holdouts,
draw method, noise are the :class:`~symbolic_data.source.ProblemSource`'s job, level 2).

On-disk a catalog is a single yaml with two top-level blocks::

    metadata: {name, version, description, sources, sampling_defaults, conventions, ...}
    expressions:
      <eq_id>: {raw, prepared, n_variables, vars: {vN: {name, sample_range, sample_type, ...}}, ...}

A variable is drawn from its fastsrb shorthand (``sample_range``/``sample_type``), a ``dist`` config or
mixture, or derived from the entry's ``latent`` variables (``expr``); an entry may draw its rows jointly
(``inputs``) and restrict them (``row_constraints``). See :mod:`symbolic_data.inputs`.

Values the benchmark's authors draw anew in every run live in the entry's ``per_run`` block: its ``params`` are drawn
once per realization (shared by the fitting and the test rows), and its ``prepared``, ``vars`` and ``latent`` use them
in place of the entry's own. The entry's own ``prepared`` and ``vars`` then hold one reference draw, for readers that
need only the formula's structure (holdouts, decontamination); every run draws its own values, and its ground truth
is the formula with those values.

Catalogs are loaded through :func:`load_catalog`, which resolves a reference (a local path, a
``name[@version]`` against the official Hugging Face manifest, or ``repo_id:name[@version]`` against
a third-party one) via :mod:`symbolic_data.resolver`. Curated catalogs are HF artifacts, not bundled
in the wheel, so a bare name needs network on first use; pass a local path for offline operation.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from symbolic_data.numeric import STORAGE_DTYPE, STORAGE_DTYPE_MARKER
import yaml

from symbolic_data._evaluation import broadcast_target, compile_expression, evaluate
from symbolic_data.inputs import (constraint_mask, draw_per_run, draw_rows, override_vars, spec_for_test_rows,
                                  with_per_run)
from symbolic_data.errors import CatalogEntryError, NoValidSampleFoundError
from symbolic_data.problem import Problem
from symbolic_data.resolver import resolve

# Known curated catalog names (for discovery; all resolved from the HF assets repo, not bundled).
CATALOGS: tuple[str, ...] = ("fastsrb", "feynman", "nguyen")

# Keys consumed as structured fields on a CatalogEntry; everything else on an entry -> entry.meta.
_ENTRY_FIELDS = {"raw", "prepared", "n_variables", "vars"}

# The per-Problem array fields a FROZEN catalog stores in its .npz sidecar.
# Per-point rejection budget: total draws allowed = cap * n_points before an entry is declared
# transiently unsamplable (mean valid-domain fraction below ~1/cap). 200 admits f >= ~0.005.
_PER_POINT_REJECTION_CAP = 200


def _adaptive_batch(needed: int, collected: int, drawn: int, budget_left: int) -> int:
    """Oversample the top-up batch by the observed rejection rate.

    Instead of drawing only the missing points (and iterating ~1/f times), size the next batch
    as needed / f_hat with a 25% safety margin, where f_hat is the valid fraction observed so
    far (floored at 1/cap so a pathological first batch cannot divide the estimate to zero).
    Typically collects everything in one extra round."""
    f_hat = max(collected / max(drawn, 1), 1.0 / _PER_POINT_REJECTION_CAP)
    return max(1, min(int(needed / f_hat * 1.25) + 8, budget_left))


_PROBLEM_ARRAY_FIELDS = ("x_support", "y_support", "y_support_noisy", "x_validation", "y_validation", "y_validation_noisy")
# optional per-problem arrays: reference-law predictions (absent for synthetic problems)
# and noise-mixture outlier masks (absent without a mixture spec)
_PROBLEM_OPTIONAL_ARRAY_FIELDS = ("y_reference_support", "y_reference_validation",
                                  "outlier_mask_support", "outlier_mask_validation",
                                  "x_support_noisy", "x_validation_noisy", "y_err_support", "y_err_validation",
                                  "x_err_support", "x_err_validation")


@dataclass
class CatalogEntry:
    """One catalog problem template: an expression + its intrinsic per-variable sampling."""

    id: str
    raw: str | None = None
    prepared: str | None = None
    n_variables: int | None = None
    variables: dict[str, dict[str, Any]] = field(default_factory=dict)   # the `vars` block (vN -> spec)
    meta: dict[str, Any] = field(default_factory=dict)                   # sources, moniker, accept, constraints, ...

    @classmethod
    def from_mapping(cls, eq_id: str, mapping: dict[str, Any]) -> "CatalogEntry":
        """Build an entry from its yaml body: the structured fields (``raw``/``prepared``/
        ``n_variables``/``vars``) become attributes, every other key is collected into ``meta``."""
        meta = {k: v for k, v in mapping.items() if k not in _ENTRY_FIELDS}
        return cls(
            id=eq_id,
            raw=mapping.get("raw"),
            prepared=mapping.get("prepared"),
            n_variables=mapping.get("n_variables"),
            variables=dict(mapping.get("vars", {})),
            meta=meta,
        )

    def to_mapping(self) -> dict[str, Any]:
        """Serialize the entry back to its yaml body (inverse of :meth:`from_mapping`): the set
        structured fields plus every ``meta`` key, with the ``vars`` block last."""
        out: dict[str, Any] = {}
        if self.raw is not None:
            out["raw"] = self.raw
        if self.prepared is not None:
            out["prepared"] = self.prepared
        if self.n_variables is not None:
            out["n_variables"] = self.n_variables
        out.update(self.meta)
        if self.variables:
            out["vars"] = self.variables
        return out


@dataclass
class RealizedExpression:
    """One expression realized into raw (X, y) data plus its ground truth.

    The :class:`Catalog`'s *intrinsic* output (``n_points`` rows, before any usage policy): the
    :class:`~symbolic_data.source.ProblemSource` splits it into support/validation, injects noise,
    and wraps it into a :class:`~symbolic_data.problem.Problem`.
    """

    x: np.ndarray                         # (n_points, n_variables)
    y: np.ndarray                         # (n_points, 1)
    skeleton: tuple[str, ...] | None
    expression: list[str] | None          # constants substituted + normalized
    constants: list[float]
    variables: list[str]                  # column order of x
    complexity: int | None
    eq_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class Catalog(ABC):
    """The level-1 abstraction a :class:`~symbolic_data.source.ProblemSource` samples from.

    A catalog supplies *expressions* and knows how to realize each into raw (X, y) data via its
    *intrinsic* sampling (per-variable ranges for a declarative :class:`ProblemCatalog`; a learned
    generator for a :class:`~symbolic_data.generative.GenerativeCatalog`). It owns NO usage policy
    (draw counts, noise, holdouts) -- that is the ``ProblemSource``'s job.
    """

    name: str

    @abstractmethod
    def iter_entries(self, rng: np.random.Generator, *, method: str = "iterate", size: int | None = None) -> Iterator[Any]:
        """Yield the entries to realize (a finite catalog honors ``method``; a generative one
        produces fresh entries, ``size`` of them or unbounded when ``size`` is ``None``)."""

    @abstractmethod
    def realize(self, entry: Any, n_points: int, rng: np.random.Generator, *, engine: Any = None, layout: str = "random") -> RealizedExpression:
        """Sample ``n_points`` rows of (X, y) for one ``entry`` using the catalog's intrinsic
        sampling. Raise :class:`~symbolic_data.errors.NoValidSampleFoundError` on a transient
        failure (retryable) or :class:`~symbolic_data.errors.CatalogEntryError` on a permanent one.
        Subclasses ignore kwargs they do not need."""

    def is_finite(self) -> bool:
        """Whether the catalog has a bounded entry set (default ``True``; overridden to ``False`` by
        an on-the-fly :class:`~symbolic_data.generative.GenerativeCatalog`)."""
        return True


@dataclass
class ProblemCatalog(Catalog):
    """A declarative, versioned collection of problem templates (level 1)."""

    name: str
    version: int | None
    entries: dict[str, CatalogEntry]
    meta: dict[str, Any] = field(default_factory=dict)
    frozen: bool = False
    source: str | None = None
    problems: list[Problem] | None = None      # present iff frozen (materialized (X, y) data)

    def _refuse_length_test(self, length_test: Any) -> None:
        raise TypeError("a ProblemCatalog takes no length_test: it serves the problems it holds and draws none anew. "
                        "The generative catalogs take one (symbolic_data.generative.LampleChartonCatalog)")

    #: A generative catalog redraws the fresh skeletons its consumer's ``length_test`` refuses; here setting one raises.
    length_test = property(fset=_refuse_length_test)

    # --- construction -------------------------------------------------------------------------
    @classmethod
    def from_problems(cls, problems: list[Problem], *, name: str = "materialized", version: int | None = 1, meta: dict[str, Any] | None = None) -> "ProblemCatalog":
        """Build a FROZEN catalog from realized Problems (the output of ``ProblemSource.materialize``)."""
        merged = dict(meta or {})
        merged.update({"name": name, "version": version, "frozen": True})
        return cls(name=name, version=version, entries={}, meta=merged, frozen=True, problems=list(problems))

    @classmethod
    def from_yaml(
        cls,
        path_or_mapping: str | Path | dict[str, Any],
        *,
        name: str | None = None,
        version: int | None = None,
        source: str | None = None,
    ) -> "ProblemCatalog":
        """Build a declarative catalog from a yaml file or an already-parsed mapping.

        Accepts either the structured form (top-level ``metadata`` / ``expressions`` blocks) or the
        flat form (every top-level key is an expression id). An explicit ``name`` / ``version`` /
        ``source`` overrides the embedded metadata block. Raises ``ValueError`` if the yaml is not a
        mapping.
        """
        if isinstance(path_or_mapping, (str, Path)):
            mapping = yaml.safe_load(Path(path_or_mapping).read_text(encoding="utf-8"))
        else:
            mapping = path_or_mapping
        if not isinstance(mapping, dict):
            raise ValueError("catalog yaml must be a mapping")

        # Structured form: a top-level `metadata` and/or `expressions` block. `metadata` and
        # `expressions` are RESERVED top-level keys -- a flat catalog may not use them as eq_ids.
        # (Detecting on `expressions` alone would mis-eat a metadata-only catalog as a phantom
        # entry named "metadata".)
        if "expressions" in mapping or "metadata" in mapping:
            meta = dict(mapping.get("metadata", {}))
            raw_entries = mapping.get("expressions", {})
        else:
            # flat form: every top-level key is an expression (no metadata block)
            meta = {}
            raw_entries = mapping
        resolved_name = name or meta.get("name", "catalog")
        resolved_version = version if version is not None else meta.get("version")
        # Make the metadata block consistent with the resolved identity so the in-memory object
        # (cat.meta["version"] == cat.version) and any to_yaml round-trip preserve the loaded
        # name/version -- the arg/resolver wins over a possibly-stale embedded block.
        meta["name"] = resolved_name
        if resolved_version is not None:
            meta["version"] = resolved_version
        entries = {eq_id: CatalogEntry.from_mapping(eq_id, body) for eq_id, body in raw_entries.items()}
        return cls(
            name=resolved_name,
            version=resolved_version,
            entries=entries,
            meta=meta,
            source=source,
        )

    @classmethod
    def load(cls, ref: str = "fastsrb", *, install: bool = True, repo_id: str | None = None) -> "ProblemCatalog":
        """Resolve ``ref`` (a local path, a ``name[@version]``, or ``repo_id:name[@version]``) and load
        the catalog: a ``.npz`` artifact via :meth:`from_npz`, otherwise the yaml via :meth:`from_yaml`.

        The engine behind :func:`load_catalog`; see it for the reference syntax and curated names.
        """
        artifact = resolve(ref, install=install, repo_id=repo_id)
        if str(artifact.path).endswith(".npz"):
            return cls.from_npz(artifact.path)
        return cls.from_yaml(artifact.path, version=artifact.version, source=artifact.source)

    @classmethod
    def from_npz(cls, path: str | Path, *, indices: Sequence[int] | None = None) -> "ProblemCatalog":
        """Load a FROZEN catalog (a self-contained ``.npz`` written by :meth:`save`).

        ``indices`` loads only those problems of the file, in that order: ``problems[k]`` is the file's problem
        ``indices[k]``. Only their arrays are read, so a process can hold its share of a large file. ``None`` loads
        every problem. An index outside the file raises ``IndexError``."""
        with np.load(path, allow_pickle=False) as data:
            blob = json.loads(str(data["_meta"].item()))
            cat = blob["catalog"]
            # A catalog that records no width was written at float32. Recorded, not refused:
            # a consumer that cares reads `.storage_dtype`.
            storage_dtype = cat.get("storage_dtype", "float32")
            scalars = blob["problems"]
            order = range(len(scalars)) if indices is None else [int(i) for i in indices]
            problems: list[Problem] = []
            for i in order:
                if not 0 <= i < len(scalars):
                    raise IndexError(f"problem index {i} is outside the file's {len(scalars)} problems")
                kwargs = dict(scalars[i])
                kwargs["skeleton"] = tuple(kwargs["skeleton"]) if kwargs.get("skeleton") is not None else None
                for fld in _PROBLEM_ARRAY_FIELDS:
                    kwargs[fld] = data[f"p{i}__{fld}"]
                for fld in _PROBLEM_OPTIONAL_ARRAY_FIELDS:
                    key = f"p{i}__{fld}"
                    if key in data:
                        kwargs[fld] = data[key]
                problems.append(Problem.from_dict(kwargs))
        catalog = cls(name=cat["name"], version=cat.get("version"), entries={}, meta=cat.get("meta", {}), frozen=True, problems=problems, source="local")
        catalog.storage_dtype = storage_dtype
        return catalog

    # --- persistence --------------------------------------------------------------------------
    def to_mapping(self) -> dict[str, Any]:
        """Serialize the declarative catalog to the structured yaml form (a ``metadata`` block plus an
        ``expressions`` block); ``self.name`` / ``self.version`` are authoritative over the embedded
        metadata."""
        meta = dict(self.meta)
        # Assignment (not setdefault): self.name/self.version are authoritative over a possibly
        # stale embedded block, so a loaded-then-saved catalog preserves its resolved identity
        # rather than silently reverting/downgrading the version.
        meta["name"] = self.name
        if self.version is not None:
            meta["version"] = self.version
        return {"metadata": meta, "expressions": {e.id: e.to_mapping() for e in self.entries.values()}}

    def to_yaml(self, path: str | Path) -> None:
        """Write the declarative catalog (:meth:`to_mapping`) to ``path`` as yaml."""
        Path(path).write_text(yaml.safe_dump(self.to_mapping(), sort_keys=False, allow_unicode=True), encoding="utf-8")

    def save(self, path: str | Path) -> Path:
        """Persist the catalog. FROZEN catalogs -> a self-contained ``.npz``; declarative -> ``.yaml``."""
        path = Path(path)
        if self.frozen:
            if path.suffix != ".npz":
                path = path.with_suffix(".npz")
            arrays: dict[str, np.ndarray] = {}
            scalars: list[dict[str, Any]] = []
            for i, p in enumerate(self.problems or []):
                for fld in _PROBLEM_ARRAY_FIELDS:
                    arrays[f"p{i}__{fld}"] = np.asarray(getattr(p, fld))
                for fld in _PROBLEM_OPTIONAL_ARRAY_FIELDS:      # reference predictions / outlier masks
                    value = getattr(p, fld)
                    if value is not None:
                        arrays[f"p{i}__{fld}"] = np.asarray(value)
                scalars.append({
                    "skeleton": [str(t) for t in p.skeleton] if p.skeleton is not None else None,
                    "expression": [str(t) for t in p.expression] if p.expression is not None else None,
                    "constants": [float(c) for c in p.constants],
                    "variables": [str(v) for v in p.variables],
                    "complexity": p.complexity,
                    "noise": p.noise,
                    "eq_id": p.eq_id,
                    "meta": p.meta,
                    "is_placeholder": p.is_placeholder,
                    "placeholder_reason": p.placeholder_reason,
                    "gt_kind": p.gt_kind,
                })
            # Record the width the arrays were written at, so a corpus mixing widths is
            # detectable from the files themselves rather than by inspection.
            blob = json.dumps({"catalog": {"name": self.name, "version": self.version,
                                           "meta": self.meta, "storage_dtype": STORAGE_DTYPE_MARKER},
                               "problems": scalars})
            np.savez(path, _meta=np.array(blob), **arrays)
        else:
            if path.suffix not in (".yaml", ".yml"):
                path = path.with_suffix(".yaml")
            self.to_yaml(path)
        return path

    # --- access -------------------------------------------------------------------------------
    def iter_expressions(self) -> Iterator[CatalogEntry]:
        """Iterate the declarative expression entries. Raises ``TypeError`` on a frozen catalog (which
        holds realized Problems in ``.problems``, not expression templates)."""
        if self.frozen:
            raise TypeError(
                "a frozen ProblemCatalog holds realized Problems, not declarative expression entries; "
                "iterate its `.problems` (or a ProblemSource over it) instead of `iter_expressions()`."
            )
        return iter(self.entries.values())

    def __iter__(self) -> Iterator[CatalogEntry]:
        return self.iter_expressions()

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, eq_id: str) -> bool:
        return eq_id in self.entries

    def __getitem__(self, eq_id: str) -> CatalogEntry:
        return self.entries[eq_id]

    def is_finite(self) -> bool:
        """Always ``True``: a declarative catalog has a fixed, bounded set of entries."""
        return True

    # --- Catalog interface (sampled by ProblemSource) -----------------------------------------
    def iter_entries(self, rng: np.random.Generator, *, method: str = "iterate", size: int | None = None) -> Iterator[CatalogEntry]:
        """Yield catalog entries in the order dictated by the draw ``method`` (``size`` ignored:
        a declarative catalog has a fixed entry set)."""
        eq_ids = list(self.entries.keys())
        if method == "iterate":
            order = eq_ids
        elif method == "random_without_replacement":
            order = [eq_ids[i] for i in rng.permutation(len(eq_ids))]
        elif method == "random_with_replacement":
            order = [eq_ids[i] for i in rng.integers(0, len(eq_ids), size=len(eq_ids))]
        else:
            raise ValueError(f"Unknown set draw method {method!r}; expected iterate | random_without_replacement | random_with_replacement")
        for eq_id in order:
            yield self.entries[eq_id]

    def draw_per_run(self, entry: CatalogEntry, rng: np.random.Generator) -> dict[str, float]:
        """One run's values of the entry's ``per_run`` params (empty when it has none)."""
        try:
            return draw_per_run(entry.meta.get("per_run"), rng)
        except (KeyError, ValueError, TypeError) as exc:
            raise CatalogEntryError(f"malformed per_run block for {entry.id!r}: {exc}") from exc

    def realize(self, entry: CatalogEntry, n_points: int, rng: np.random.Generator, *, engine: Any = None, layout: str = "random",
                part: str = "fit", per_run_values: dict[str, float] | None = None) -> RealizedExpression:
        """Realize one entry: sample each variable from its intrinsic ``fastsrb`` range and evaluate.

        ``part="test"`` draws from the entry's ``test`` block over its own spec (:func:`~symbolic_data.inputs.spec_for_test_rows`).
        An entry with a ``per_run`` block draws its values here, unless ``per_run_values`` passes the ones its other
        part used (the fitting and the test rows of one run share them)."""
        if engine is None:
            raise ValueError("declarative ProblemCatalog.realize requires a simplipy engine (pass engine=...)")
        if part not in ("fit", "test"):
            raise ValueError(f"part must be 'fit' or 'test', got {part!r}")
        per_run = entry.meta.get("per_run") or None
        values = (per_run_values if per_run_values is not None else self.draw_per_run(entry, rng)) if per_run else {}
        compiled = self._compiled(entry, engine) if not per_run else self._compiled_run(entry, engine, per_run, values)
        variable_order = compiled["variable_order"]
        own_vars, own_meta = entry.variables, entry.meta
        if per_run:
            own_vars = override_vars(entry.variables, per_run.get("vars"))
            own_meta = {**entry.meta, "latent": {**(entry.meta.get("latent") or {}), **(per_run.get("latent") or {})}}
        try:
            variables, meta = (own_vars, own_meta) if part == "fit" else spec_for_test_rows(own_vars, own_meta)
        except ValueError as exc:
            raise CatalogEntryError(f"malformed test block for {entry.id!r}: {exc}") from exc
        # First-draw oversampling: when the entry discloses its valid-domain fraction (the yaml entry's
        # ``meta: {finite_fraction: ...}``, written by tools/audit_finite_fraction.py; it arrives as
        # entry.meta["meta"], since every key outside the structured fields lands in entry.meta), size
        # the first batch to land the full n_points in one round instead of topping up iteratively.
        # The fraction is the fitting distribution's, so the test rows are not oversampled.
        disclosed = entry.meta.get("meta") if isinstance(getattr(entry, "meta", None), dict) else None
        f_meta = disclosed.get("finite_fraction") if part == "fit" and isinstance(disclosed, dict) else None
        n_first = n_points
        if isinstance(f_meta, (int, float)) and 0.0 < f_meta < 1.0:
            n_first = min(int(n_points / max(f_meta, 1.0 / _PER_POINT_REJECTION_CAP) * 1.25) + 8,
                          _PER_POINT_REJECTION_CAP * n_points)

        def draw(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """``size`` rows, their targets, and which of them are valid."""
            try:
                x = draw_rows(variables, meta, variable_order, size, rng, layout, **({"params": values} if values else {}))
            except (KeyError, ValueError, TypeError, NameError, SyntaxError) as exc:
                # A missing/malformed per-variable spec is a permanent entry defect (not a transient draw
                # failure): raise CatalogEntryError so the source yields a placeholder instead of crashing
                # the whole iteration -- mirroring _compiled()'s compile_failed handling.
                raise CatalogEntryError(f"malformed variable spec for {entry.id!r}: {exc}") from exc
            try:
                y = broadcast_target(evaluate(compiled, {var: x[:, i] for i, var in enumerate(variable_order)}), size, entry.id).reshape(-1, 1)
            except Exception as exc:
                raise NoValidSampleFoundError(f"evaluation failed for {entry.id!r}: {exc}") from exc
            # Validity is judged in the STORAGE dtype, so a point that would ship as inf in the
            # frozen Problem arrays is rejected here; every batch below is judged the same way.
            valid = (np.isfinite(x.astype(STORAGE_DTYPE)).all(axis=1) & np.isfinite(y.astype(STORAGE_DTYPE)).all(axis=1)
                     & constraint_mask(meta, x, variable_order))
            return x, y, valid

        x_all, y_all, finite_mask = draw(n_first)
        # Per-point rejection: keep finite rows and top up until n_points are collected.
        # Distributionally IDENTICAL to the previous whole-draw all-finite rejection -- points
        # are i.i.d. and validity is a per-point property, so conditioning the joint on
        # "all points valid" factorizes into per-point conditioning; the accepted sample is
        # the declared distribution CONDITIONED on the expression's valid domain either way.
        # This only removes the exponential cost (f^-n vs 1/f draws) that made partial-domain
        # entries (e.g. sqrt(x1+x2) over a box straddling the domain) exhaust max_trials.
        # An attempts cap keeps truly degenerate entries (f ~ 0) on the honest placeholder path.
        # A joint sampler's rows are not i.i.d.: one call is one point set (E2E's clusters, ERBench's
        # mixtures), so a point set short of valid rows is drawn again as a whole, larger, and its
        # first n_points valid rows are kept (the samplers permute their rows).
        max_draws = _PER_POINT_REJECTION_CAP * n_points
        if finite_mask.all() and n_first > n_points:
            x_all, y_all = x_all[:n_points], y_all[:n_points]
        elif not finite_mask.all() and meta.get("inputs") is not None:
            drawn = n_first
            while (valid := int(finite_mask.sum())) < n_points:
                size = min(2 * x_all.shape[0] if valid == 0 else int(n_points * x_all.shape[0] / valid * 1.25) + 8,
                           max_draws - drawn)
                if size < n_points:
                    raise NoValidSampleFoundError(
                        f"non-finite support/target for {entry.id!r}: no point set of {n_points} valid points "
                        f"within {drawn} draws (valid-domain fraction too low)")
                x_all, y_all, finite_mask = draw(size)
                drawn += size
            x_all, y_all = x_all[finite_mask][:n_points], y_all[finite_mask][:n_points]
        elif not finite_mask.all():
            keep_x, keep_y = [x_all[finite_mask]], [y_all[finite_mask]]
            collected = int(finite_mask.sum())
            drawn = n_first
            while collected < n_points and drawn < max_draws:
                batch = _adaptive_batch(n_points - collected, collected, drawn, max_draws - drawn)
                xb, yb, mask = draw(batch)
                keep_x.append(xb[mask])
                keep_y.append(yb[mask])
                collected += int(mask.sum())
                drawn += batch
            if collected < n_points:
                raise NoValidSampleFoundError(
                    f"non-finite support/target for {entry.id!r}: only {collected}/{n_points} valid "
                    f"points within {drawn} draws (valid-domain fraction too low)")
            x_all = np.concatenate(keep_x)[:n_points]
            y_all = np.concatenate(keep_y)[:n_points]
        return RealizedExpression(
            # `skeleton` is the masked structural/recovery form; `expression` + `constants` are the
            # CONCRETE ground truth (the actual formula with its literal values), matching the
            # generative catalog's RealizedExpression instead of leaving expression as the skeleton
            # and constants empty.
            x=x_all, y=y_all,
            skeleton=tuple(compiled["prefix"]), expression=list(compiled["expression"]),
            constants=list(compiled["constants"]), variables=list(variable_order),
            complexity=len(compiled["expression"]),
            eq_id=entry.id,
            meta={"prepared_normalized": compiled["normalized_infix"], **{k: v for k, v in entry.meta.items() if k != "sources"},
                  **({"per_run_values": dict(values)} if per_run else {})},
        )

    def _compiled_run(self, entry: CatalogEntry, engine: Any, per_run: dict[str, Any], values: dict[str, float]) -> dict[str, Any]:
        """The entry's formula with one run's values written in (compiled per run, not cached)."""
        template = per_run.get("prepared") or entry.prepared
        try:
            return compile_expression(engine, entry.id, with_per_run(template, values), entry.variables, name=self.name)
        except Exception as exc:  # malformed entry -> permanent failure (placeholder, no retry)
            raise CatalogEntryError(f"compile_failed: {exc}") from exc

    def _compiled(self, entry: CatalogEntry, engine: Any) -> dict[str, Any]:
        cache = self.__dict__.setdefault("_compiled_cache", {})
        if entry.id not in cache:
            try:
                cache[entry.id] = compile_expression(engine, entry.id, entry.prepared, entry.variables, name=self.name)
            except Exception as exc:  # malformed entry -> permanent failure (placeholder, no retry)
                raise CatalogEntryError(f"compile_failed: {exc}") from exc
        return cache[entry.id]


def catalog_metadata(ref: str | Path, *, install: bool = True, repo_id: str | None = None) -> dict[str, Any]:
    """A catalog's metadata without its problems: a yaml's ``metadata`` block, read up to its ``expressions`` block,
    or a frozen npz's catalog record (``name``, ``version`` and its ``meta``), read from the ``_meta`` member alone.

    For readers that need only catalog-level fields (``benchmark``, ``tags``, ``license``, ...): it parses no entries
    and loads no arrays (milliseconds, where loading a large catalog takes seconds). ``ref`` resolves as in
    :func:`load_catalog`."""
    path = Path(ref) if Path(str(ref)).exists() else Path(resolve(str(ref), install=install, repo_id=repo_id).path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            cat = json.loads(str(data["_meta"].item()))["catalog"]
        return {**(cat.get("meta") or {}), "name": cat["name"], "version": cat.get("version")}
    head: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("expressions:"):
                break
            head.append(line)
    doc = yaml.safe_load("".join(head)) or {}
    return dict(doc.get("metadata") or {})


def load_catalog(ref: str = "fastsrb", *, install: bool = True, repo_id: str | None = None) -> ProblemCatalog:
    """Load a :class:`ProblemCatalog` by reference.

    ``ref`` is a local path, a ``name[@version]`` (resolved from the official Hugging Face manifest;
    network on first use, then cached), or ``repo_id:name[@version]`` for a third-party catalog.
    Curated names: ``fastsrb`` (120), ``feynman`` (100), ``nguyen`` (12).
    """
    return ProblemCatalog.load(ref, install=install, repo_id=repo_id)
