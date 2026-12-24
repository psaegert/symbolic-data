"""Generative (on-the-fly) catalogs: the public counterpart to a declarative ``ProblemCatalog``.

A :class:`GenerativeCatalog` produces *fresh* expressions on demand rather than holding a fixed
set; a :class:`~symbolic_data.source.ProblemSource` samples from it exactly as it samples from a
declarative catalog. :class:`LampleChartonCatalog` is the concrete generator: it grows random
unary-binary operator trees (the Lample-Charton recipe) and realizes their support data.

The skeleton/support/holdout machinery is private (``_generate``); this module is the public face.
"""
import os
import random
import re
import warnings
import pickle
import zlib
import copy
import functools
import itertools
import math
from abc import ABC, abstractmethod
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from types import CodeType
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from tqdm import tqdm
from sklearn.model_selection import train_test_split
import numpy as np
import yaml

from symbolic_data.numeric import STORAGE_DTYPE

from simplipy import DEFAULT_EFFORT as simplipy_DEFAULT_EFFORT, SimpliPyEngine, masking

from symbolic_data.token_ops import normalize_expression, normalize_skeleton
from simplipy.utils import explicit_constant_placeholders, is_numeric_string, substitute_constants

from symbolic_data.config_io import load_config, save_config
from symbolic_data.paths import substitute_root_path
from symbolic_data.sympy_timeout import _sympy_simplify_with_timeout
from simplipy.utils import codify
from symbolic_data.prior_factory import build_iid_prior_callable
from symbolic_data._generate.holdout import HoldoutManager
from symbolic_data._generate.holdout_values import FREE_CONSTANTS, REDUCED, UNREADABLE, HeldOutValues, Unreadable, engine_operators, fill_constants, points_digest
from symbolic_data._generate.labelling import LabellingTooLarge, canonical_spelling, is_variable
from symbolic_data._generate.skeleton_sampling import SkeletonSampler
from symbolic_data._generate.support_sampling import SupportSampler, SupportSamplingError
from symbolic_data.distributions import sampler_dist
from symbolic_data.token_ops import desugar_sqrt, flatten_nested_list
from symbolic_data.errors import NoValidSampleFoundError
from symbolic_data.catalog import Catalog, ProblemCatalog, RealizedExpression

# The rewrite strength the holdout family quotient runs at. `permissive` is the most capable
# canonicalizer available. The effort is SimpliPy's default (0.15 and 0.16), `None`: the search runs until a round
# finds nothing, so the canon is a fixpoint (a second call returns it unchanged, up to the residuals SimpliPy
# documents: docs/formal.md, L6) and equals what the generate path's target canonicalization produces, which
# lets the fold skip its first pass (_skeleton_is_holdout_canonical). Keeping None explicit (rather than reading
# SimpliPy's default) means a future change of that default turns the skip off instead of skipping wrongly.
# Measured on 2,000 draws of a training prior (permissive): 0 draws change on a second call
# at None (2 at effort 4), at the same cost as effort 4 within noise. Under 0.14 the default and this pin were effort 4; measured then on
# 300 training-prior draws, permissive/effort=4 cost 0.94 ms per prototype (faster than effort 0, 1.24 ms) and
# the full simplify-then-mask fold 1.85 ms, ~2% of the 96 ms/instance generation budget. Re-measured on 0.16
# (acj-4-llm_0.16, 2,000 lample-charton-v24 draws with permissive target canonicalization): 0 draws
# change on a second call at None.
HOLDOUT_SIMPLIFY_MODE = "permissive"
HOLDOUT_EFFORT: int | None = None

# The registration-side SIGN CLOSURE. A held-out law leaves its fittable constants free, so every sign
# of one is inside its family -- but the canonical form writes a constant's sign into STRUCTURE (-c*x/(...) becomes
# c*x/(-...)), so a sign variant can land on another prototype AND another image (the image layer evaluates with
# fixed constant fills). Measured over the 29 production holdout pools: 2.3% of laws (simplipy 0.14.7) and 4.3% (0.15) had
# a sign variant that was not held out. Each law therefore also registers the prototypes of its sign variants
# (holdout_sign_variants): every pattern while 2**k - 1 <= HOLDOUT_SIGN_PATTERNS for k fittable constants, else
# each single flip plus seeded random patterns up to that many. The probe side is unchanged: one lookup per draw.
HOLDOUT_SIGN_PATTERNS = 63

# The holdout FAMILY KEY (catalog key `holdout_family`). "legacy" is the key every catalog used through
# 0.19: all literals masked, then every operator that has a <constant> operand folded into its other operand. Since
# pow/rootn carry their exponent as a literal (typed slots), that fold also strips exponents and root indices, and it
# folds c/X into X: x^2, x^3, sqrt(x), c/(x+a), a*x+b and exp(c*x) all reduce to the core x, so every 2-3 term
# univariate polynomial, every partial-fraction sum and every linear model shares a key with some benchmark law
# (measured on the 29 production holdout pools: 100% of 3-term univariate polynomials and 79% of weighted sums of >= 2 variables in
# a production training prior were held out, against 6.4% of all draws). "precise" keys a draw by the family its pipeline actually
# fits: FITTABLE literals are free (masked by role, as simplipy's mask_fittable masks training targets and the refit
# frees them), TYPED literals (pow exponents, rootn indices) are structure, and the fold removes a constant only where
# it is an affine reparametrization of its operand (X+c, c-X, c*X, X/c -> X), maps c/X to inv(X) and c^X to exp(X),
# and leaves pow(X, 2) alone.
#
# "nameless" is "precise" without the variable names. The canonical form orders operands, and picks between factorings, by
# variable name. "nameless" keeps everything "precise" registers and compares, and adds two things that do not depend on
# the names: the prototype written by its structure alone (_generate/labelling.py), registered for every order of the
# law's variables (HOLDOUT_NAMINGS), and images at points closed under exchanging variables (HoldoutManager.orbit_images).
# Whatever "precise" holds out, "nameless" therefore holds out too.
#
# "values" is "nameless" plus a comparison of what the draw computes, with its own numbers (_generate/holdout_values.py): a
# draw that equals a held-out law up to a*f + b and the order of its variables is held out however it is written.
HOLDOUT_FAMILIES = ("legacy", "precise", "nameless", "values")
# Orders of a law's variables whose spellings the nameless key registers: every order while there are at most this many
# (five variables), else a sample of this size, seeded by the law itself.
HOLDOUT_NAMINGS = 120
# The key a catalog gets when it names none ("precise" since 0.19.0, previously "legacy"). Leak audit of precise against
# legacy on the 29 production holdout pools: canonical laws missed 3 -> 0, redrawn family members 53 -> 0, affine wraps
# 1,660 -> 7, while the share of ordinary draws held out falls 6.42% -> 2.80% (+4.7 ms per draw). "legacy" stays
# selectable by name: a model trained before this change is reproduced by setting `holdout_family: legacy` in its
# catalog config. A catalog PICKLED before the key existed carries no key in its state and unpickles as legacy
# (__setstate__), because that is the key it was built with.
DEFAULT_HOLDOUT_FAMILY = "precise"
# Canonicalize-relabel-mask-fold passes over the folded prototype under the precise key (see holdout_family_prototype).
# Measured on the 29 production holdout pools: 1 pass and 3 passes leave the same leak audit (affine-wrap misses 501 vs 494 of 6,660)
# and the same draw rejection (3.04% vs 3.05%); each pass costs one engine call per draw.
HOLDOUT_PROTOTYPE_PASSES = 1

# Sentinel for "no failed draw produced row-validity evidence" in sample_data (all
# failures were sampling errors / complex results, which carry no row counts).
_NO_ROW_EVIDENCE = float("inf")

# Rows evaluated by the all-or-nothing fast-reject probe before committing to the full
# box. Any invalid probe row already decides the draw, so this is a pure evaluation-order
# optimization: acceptance, the rng stream and every accepted sample are bit-identical.
_VALIDITY_PROBE_ROWS = 32

#: Why a fresh skeleton is redrawn for its length (LampleChartonCatalog.too_long): its stored, simplified form has more
#: than ``sample_strategy.max_length`` tokens, or the consumer's ``length_test`` returned False.
LONG_STORED = "longer than max_length simplified"
LONG_FOR_TEST = "refused by the length test"


def _call_expression(expression_callable, *args):
    """Evaluate a lambdified expression; a ufunc refusal (lambdify's bigint folds:
    np.exp/sinh/cosh(arbitrary-precision int) raise TypeError, the int-to-f64
    boundary raises OverflowError) returns NaN instead of killing the producer --
    the same contract as compilation.safe_f, applied at the DIRECT call sites
    (three observed worker crashes came through these, not through safe_f)."""
    try:
        return expression_callable(*args)
    except (TypeError, OverflowError):
        return np.nan


def _gt_metadata(skeleton: Sequence[str], literals: Any) -> tuple[list[str] | None, int | None]:
    """Normalized ground-truth expression + its token-length complexity.

    Two skeleton eras coexist: a frozen placeholder-form spec carries ``<constant>``
    slots whose sampled values arrive in ``literals`` (their count matches by
    construction -- the constant count was derived from exactly those tokens), while a
    modern generative skeleton is already a CONCRETE expression and samples zero
    literals, so substitution has nothing to do and the tokens are the ground truth.
    """
    values = np.asarray(literals, dtype=np.float64).ravel() if literals is not None else np.empty(0)
    if values.size:
        skeleton_list = normalize_skeleton(skeleton)
        if skeleton_list is None:
            return None, None
        expression_tokens = substitute_constants(list(skeleton_list), values=values, inplace=False)
    else:
        expression_tokens = [str(token) for token in skeleton]
    expression = normalize_expression(expression_tokens)
    complexity = len(expression_tokens) if expression_tokens else None
    return expression, complexity


@dataclass
class GeneratedEntry:
    """One freshly generated skeleton (the unit a GenerativeCatalog yields to ProblemSource)."""

    skeleton: tuple[str, ...]
    code: CodeType
    constants: list[str]              # constant-placeholder token names
    variables: list[str]             # the catalog's variable column order
    regimes: tuple[tuple[int, float], ...] = ()   # (column, bound): the column's data drawn inside [-bound, bound]
    approximation: Any = None         # an approximation the formula stands for, checked on its rows (check_realized)


class _RegimeEndpoints:
    """Box endpoints with the regime columns drawn apart: a regime column's endpoint comes from the Cauchy(0, bound)
    truncated to [-bound, bound], by its inverse CDF, bound * tan(pi/4 * (2u - 1)) for u uniform on [0, 1) (no value
    piles up at the bound, as clipping would make it). Every other column's endpoint is the base sampler's.

    It needs the endpoints of every column in one call, to know which is the regime column: a box batch
    (``sampler_box_batch``, size ``(n_boxes, n_columns)``) and a sampler with ``per_column_params`` (size
    ``n_columns``) give them. A sampler that draws one parameter set for all columns (size 1) cannot tell the regime
    column apart and is refused (ValueError)."""

    def __init__(self, base: Callable[..., np.ndarray], regimes: tuple[tuple[int, float], ...], n_columns: int):
        self.base, self.regimes, self.n_columns = base, regimes, n_columns

    def __call__(self, size: Any = 1, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng()
        out = np.array(self.base(size=size, rng=rng), dtype=np.float64)
        if out.shape[-1:] != (self.n_columns,):
            raise ValueError(f"regime columns need one endpoint per column (a box batch or per_column_params); "
                             f"the support prior drew shape {out.shape}")
        for column, bound in self.regimes:
            out[..., column] = bound * np.tan(np.pi / 4 * (2 * rng.random(out.shape[:-1]) - 1))
        return out


class GenerativeCatalog(Catalog, ABC):
    """Abstract base for on-the-fly catalogs (generate expressions instead of holding a fixed set).

    Concretes implement :meth:`sample_skeleton` (the generation algorithm) and the
    :class:`~symbolic_data.catalog.Catalog` interface (``iter_entries`` / ``realize``). Unlike a
    declarative catalog, a generative one is *infinite*: ``iter_entries(size=None)`` streams forever.
    """

    @abstractmethod
    def sample_skeleton(self, new: bool = False, decontaminate: bool = True, rng: np.random.Generator | None = None) -> tuple[tuple[str, ...], CodeType, list[str]]:
        """Sample one raw skeleton (operator template), its compiled code, and its constant tokens."""

    def is_finite(self) -> bool:
        """Always ``False``: a generative catalog produces fresh expressions on the fly and has no
        bounded entry set."""
        return False

    def skeleton_regimes(self, skeleton: Sequence[str]) -> tuple[tuple[int, float], ...]:
        """The regimes of the skeleton :meth:`sample_skeleton` returned last: ``(column, bound)`` pairs whose data must
        be drawn inside ``[-bound, bound]`` (a formula that approximates its law there). None by default."""
        return ()

    def skeleton_approximation(self, skeleton: Sequence[str]) -> Any:
        """The approximation the skeleton :meth:`sample_skeleton` returned last stands for (checked on its realized
        rows by :meth:`check_realized`). None by default."""
        return None

    def check_realized(self, entry: GeneratedEntry, x: np.ndarray, y: np.ndarray) -> None:
        """Refuse realized rows that the entry's formula does not stand for, by raising
        :class:`~symbolic_data.errors.CatalogEntryError` (the whole entry is refused, not retried). Nothing to check
        for an entry without an approximation."""
        if getattr(entry, "approximation", None) is not None:
            raise NotImplementedError(f"{type(self).__name__} cannot check an approximation")

    def evaluate(self, entry: GeneratedEntry, x: np.ndarray, constants: Sequence[float]) -> np.ndarray | None:
        """The entry's law at the rows of ``x`` with its realized ``constants``: ``(n,)`` float64, or None when a
        value is not finite. Recording settings with errors in x need it (a Berkson error moves the true value, so
        the law is evaluated again). :class:`LampleChartonCatalog` implements it; other catalogs raise."""
        raise NotImplementedError(f"{type(self).__name__} does not implement evaluate()")

    def realize_trials(self, entry: GeneratedEntry, n_points: int | None, rng: np.random.Generator, *, trials: int,
                       engine: Any = None, layout: str = "random",
                       **kwargs: Any) -> tuple["RealizedExpression | None", int]:
        """Up to ``trials`` attempts at :meth:`realize`, stopping at the first that succeeds.

        Returns ``(realized, trials_used)``: the first successful realization and the number of attempts it took, or
        ``(None, trials)`` when every attempt raised :class:`NoValidSampleFoundError`. This base version realizes one
        attempt at a time, exactly like ``trials`` calls of :meth:`realize`; a catalog that can draw several attempts
        at once overrides it (``sampling.batch_trials`` in :class:`~symbolic_data.source.ProblemSource`)."""
        for t in range(trials):
            try:
                return self.realize(entry, n_points, rng, engine=engine, layout=layout, **kwargs), t + 1
            except NoValidSampleFoundError:
                continue
        return None, trials


def _constantify_skeleton(skeleton: list[str]) -> list[str]:
    """Replace mult<N>/div<N> tokens with multiplication by a (free) constant.

    Both ``mult<N>`` (N*x) and ``div<N>`` (x/N = (1/N)*x) collapse to the SAME skeleton -- "scale x by a
    free constant" -- so both emit ``['*', N]``. The literal N is irrelevant here: this runs only inside
    :meth:`_sympy_simplify_skeleton`, which immediately turns it into a ``<constant>`` placeholder and
    substitutes a RANDOM value before SymPy structural simplification. (So ``div<N> -> '* N'`` is NOT a
    value inversion bug -- the value is discarded; do not "fix" it to ``'/'`` / ``1/N``.)
    """
    result: list[str] = []
    for token in skeleton:
        m = re.match(r'^(mult|div)(\d+)$', token)
        if m:
            result.extend(['*', m.group(2)])
        else:
            result.append(token)
    return result


def _relabel_variables_first_occurrence(tokens: list[str]) -> list[str]:
    """Relabel x<i> variables to x1, x2, ... in order of first appearance. Together with
    engine canonicalization this makes the holdout family key invariant under variable
    RENUMBERING: x2/x1 and x1/x2 spell the same family member."""
    mapping: dict[str, str] = {}
    out: list[str] = []
    for token in tokens:
        if token.startswith("x") and token[1:].isdigit():
            if token not in mapping:
                mapping[token] = f"x{len(mapping) + 1}"
            out.append(mapping[token])
        else:
            out.append(token)
    return out


def _count_variables(tokens: list[str]) -> int:
    """How many distinct x<i> variables a (normalized) token list uses."""
    return len({token for token in tokens if token.startswith("x") and token[1:].isdigit()})


def _entry_inputs(catalog: Any, entry: Any, engine: Any) -> dict[str, np.ndarray]:
    """Inputs of a declarative catalog's law, drawn from its own ranges: one column per variable."""
    realized = catalog.realize(entry, 400, np.random.default_rng(0), engine=engine)
    return {normalize_expression([name])[0]: realized.x[:, column] for column, name in enumerate(realized.variables)}


def _problem_inputs(problem: Any) -> dict[str, np.ndarray]:
    """The inputs a frozen problem was realized at: one column per variable."""
    return {normalize_expression([name])[0]: problem.x_support[:, column] for column, name in enumerate(problem.variables)}


def _is_zero(value: Any) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _ground_sign_sites(tokens: list[str], arity: Mapping[str, int], literals: set[int], fittable: set[int]) -> list[int]:
    """Start indices (prefix order) of the maximal variable-free subtrees that hold a fittable literal: the degrees
    of freedom whose sign a sign variant flips. A variable is any leaf that is not a literal (``literals``: every
    literal site, fittable or not), whatever its name -- a name pattern would read ``alpha`` as ground and flip a whole
    sum, which leaves the family."""
    end = [0] * len(tokens)
    has_variable = [False] * len(tokens)
    has_fittable = [False] * len(tokens)

    def measure(index: int) -> int:
        token = tokens[index]
        variable = arity.get(token, 0) == 0 and index not in literals
        holds = index in fittable
        child = index + 1
        for _ in range(arity.get(token, 0)):
            start, child = child, measure(child)
            variable = variable or has_variable[start]
            holds = holds or has_fittable[start]
        end[index], has_variable[index], has_fittable[index] = child, variable, holds
        return child

    sites: list[int] = []

    def collect(index: int) -> None:
        if not has_variable[index]:
            if has_fittable[index]:
                sites.append(index)
            return
        child = index + 1
        for _ in range(arity.get(tokens[index], 0)):
            collect(child)
            child = end[child]

    if measure(0) != len(tokens):
        raise ValueError("not a single prefix expression")
    collect(0)
    return sites


class LampleChartonCatalog(GenerativeCatalog):
    '''
    A generative catalog that grows random unary-binary operator trees (Lample-Charton recipe).

    Samples expression 'skeletons' (prefix expressions with placeholders for constants) on the fly,
    optionally caching a finite set of them, and realizes each into support data. It is the
    on-the-fly counterpart to a declarative :class:`~symbolic_data.catalog.ProblemCatalog`.

    Parameters
    ----------
    simplipy_engine : SimpliPyEngine
        The expression space to operate in.
    sample_strategy : dict[str, Any]
        The strategy to use for sampling skeletons.
    literal_prior : dict[str, Any] | list[dict[str, Any]]
        The prior distribution for the literals.
    support_prior : dict[str, Any] | list[dict[str, Any]] | Callable or None, optional
        Legacy override for the support prior. When provided, it will overwrite the
        corresponding entry in ``support_sampler_config``.
    support_scale_prior : dict[str, Any] | list[dict[str, Any]] | Callable or None, optional
        Legacy override for the support-scale prior. Merged into ``support_sampler_config``
        when supplied.
    n_support_prior : dict[str, Any] | list[dict[str, Any]] | Callable or None, optional
        Legacy override for the support-count prior. Merged into ``support_sampler_config``
        when supplied.
    support_sampler_config : dict[str, Any] or None, optional
        Unified configuration describing how support points are generated (priors,
        uniqueness constraints, quantized behaviour, etc.).
    holdout_pools : Sequence[LampleChartonCatalog | str] or None, optional
        LampleChartonCatalogs or paths to pools to exclude when sampling. A list: the catalog config's
        string form (a holdout file) is read by :meth:`from_config` (see :func:`read_holdout_file`).
    allow_nan : bool, optional
        Whether to allow NaNs in the support points.
    simplify : bool or str, optional
        Whether and how to simplify sampled skeletons.
        ``True`` uses SimpliPy, ``'sympy'`` uses SymPy (with timeout), ``False`` disables simplification.
    typed_slots : dict, optional
        Per-operator constrained argument slots (``pow`` exponent, ``rootn`` index): the
        named argument is filled by a literal drawn from the slot's ``prior`` rather than
        by a general subtree. See :class:`SkeletonSampler`.
    operator_families : list of dict, optional
        Per-expression operator families, one independent coin each
        (``{name, p, operators}``; ``p = 1`` is the always-present base). Mutually
        exclusive with ``operator_profiles``. See :class:`SkeletonSampler`.
    family_affinity : dict, optional
        The family-coherence label prior on the depth prior's draw: ``{concentration: alpha,
        families: {name: [operator, ...]}}``. Each expression's function nodes draw their family
        from a Dirichlet-multinomial urn of concentration ``alpha`` around the families' weight
        shares, so one expression tends to stay in one family. Requires ``nesting_decay``. See
        :class:`SkeletonSampler`.

    Notes
    -----
    There is no masking step. This catalog yields EXPRESSIONS with concrete numeric
    literals, never ``<constant>`` placeholders. Abstracting a literal into a fittable
    parameter depends on which numbers a downstream model can emit, so it is the
    consumer's decision and is deliberately not offered here.
    '''

    def __init__(
            self,
            simplipy_engine: SimpliPyEngine,
            sample_strategy: dict[str, Any],
            literal_prior: dict[str, Any] | list[dict[str, Any]] | Callable,
            variables: list[str],
            support_prior: dict[str, Any] | list[dict[str, Any]] | Callable | None = None,
            support_scale_prior: dict[str, Any] | list[dict[str, Any]] | Callable | None = None,
            n_support_prior: dict[str, Any] | list[dict[str, Any]] | Callable | None = None,
            support_sampler_config: dict[str, Any] | None = None,
            operator_weights: dict[str, float] | None = None,
            operator_profiles: list[dict[str, Any]] | None = None,
            n_unique_variables_prior: dict[str, Any] | list[dict[str, Any]] | None = None,
            operator_families: list[dict[str, Any]] | None = None,
            unary_mass: float = 1.0,
            nesting_decay: float | None = None,
            nesting_transparent: list[str] | None = None,
            alternation_decay: float | None = None,
            family_affinity: dict[str, Any] | None = None,
            typed_slots: dict[str, Any] | None = None,
            holdout_pools: Sequence["LampleChartonCatalog | str"] | None = None,
            allow_nan: bool = False,
            simplify: bool | str = True,
            simplify_mode: str = 'strict',
            name: str = "lample_charton",
            decontaminate: bool = True,
            holdout_cache: str | None = None,
            holdout_family: str = DEFAULT_HOLDOUT_FAMILY) -> None:
        if isinstance(holdout_pools, str):
            # iterating a string would register one "pool" per character
            raise TypeError("holdout_pools takes a list of pools; a holdout file is read by "
                            "LampleChartonCatalog.from_config or read_holdout_file")
        self.name = name
        self.decontaminate = decontaminate
        if holdout_family not in HOLDOUT_FAMILIES:
            raise ValueError(f"holdout_family must be one of {HOLDOUT_FAMILIES}, got {holdout_family!r}")
        # Set before any pool registers: the key decides what registration stores.
        self.holdout_family = holdout_family
        self.simplipy_engine = simplipy_engine
        self.sample_strategy = sample_strategy
        self.variables = variables
        self.n_variables = len(self.variables)
        self._variable_set = set(self.variables)
        self.operator_weights = operator_weights or {op: 1.0 for op in self.simplipy_engine.operator_arity.keys()}
        self.operator_profiles = operator_profiles
        self.n_unique_variables_prior = n_unique_variables_prior
        self.operator_families = operator_families
        self.unary_mass = float(unary_mass)
        self.nesting_decay = nesting_decay
        self.nesting_transparent = nesting_transparent
        self.alternation_decay = alternation_decay
        self.family_affinity = family_affinity
        # Constrained argument slots (``pow`` exponent, ``rootn`` index). The retired
        # hyper-operator vocabulary carried this constraint in the vocabulary itself;
        # on the 23-operator vocabulary it has to live here or the tree sampler fills
        # the slot with an arbitrary subtree (``rootn(x, tanh(y))``).
        self.typed_slots = typed_slots or {}

        self.allow_nan = allow_nan
        self.clear_holdouts()
        self.holdout_cache_status = "off"
        cache_path = self._holdout_cache_path(holdout_pools, holdout_cache)
        if cache_path is None or not self._load_holdout_cache(cache_path, holdout_pools):
            for holdout_pool in holdout_pools or []:
                self.register_holdout_pool(holdout_pool)
            if cache_path is not None:
                self._save_holdout_cache(cache_path)

        #: An optional second length test for fresh skeletons, set by the consumer (see too_long).
        self.length_test: Callable[[tuple[str, ...]], bool] | None = None
        #: The fresh skeletons redrawn for their length, by cause (LONG_STORED, LONG_FOR_TEST).
        self.length_redrawn: Counter[str] = Counter()

        self.skeletons: set[tuple[str]] = set()
        self.skeleton_codes: dict[tuple[str], tuple[CodeType, list[str]]] = {}
        self._skeletons_tuple: tuple[Any, ...] | None = None   # cached indexable view for resampling (see sample_skeleton)

        self.skeleton_sampler = SkeletonSampler(
            simplipy_engine=self.simplipy_engine,
            sample_strategy=self.sample_strategy,
            variables=self.variables,
            operator_weights=self.operator_weights,
            operator_profiles=self.operator_profiles,
            n_unique_variables_prior=self.n_unique_variables_prior,
            operator_families=self.operator_families,
            unary_mass=self.unary_mass,
            nesting_decay=self.nesting_decay,
            nesting_transparent=self.nesting_transparent,
            alternation_decay=self.alternation_decay,
            family_affinity=self.family_affinity,
            literal_prior=literal_prior,
            typed_slots=self.typed_slots,
        )

        if isinstance(literal_prior, (dict, list)):
            self.literal_prior_config = literal_prior
            # Every literal of an expression is its own draw, matching the skeleton
            # sampler's per-leaf contract: a mixture resolves per VALUE, so a two-constant
            # expression can take one constant from each component.
            self.literal_prior: Callable = build_iid_prior_callable(literal_prior)
        elif callable(literal_prior):
            self.literal_prior = literal_prior
        else:
            raise ValueError("literal_prior must be either a dict, list of dicts, or a callable")

        support_config = deepcopy(support_sampler_config) if support_sampler_config is not None else {}

        if support_prior is not None:
            support_config["support_prior"] = support_prior
        if support_scale_prior is not None:
            support_config["support_scale_prior"] = support_scale_prior
        if n_support_prior is not None:
            support_config["n_support_prior"] = n_support_prior

        self.support_sampler_config = support_config

        self.simplify = simplify
        # The mode the TARGET canonicalization runs in. Data is generated FROM the
        # simplified skeleton (target == data by construction), so every licensed
        # rewrite -- including the permissive corpus tier -- is sound here; the mode
        # is a corpus-design choice, never a soundness one. Explicit because the
        # 0.14 migration silently inherited Mode.f64 (now Mode.strict) at this site when `mode`
        # became a per-call argument (the intent was the corpus tier).
        self.simplify_mode = simplify_mode

        independent_dims = self.sample_strategy.get('independent_dimensions', False)
        self.support_sampler = SupportSampler(
            n_variables=self.n_variables,
            independent_dimensions=independent_dims,
            config=self.support_sampler_config,
        )

        self.operator_probs: np.ndarray | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any] | str) -> "LampleChartonCatalog":
        '''
        Create a LampleChartonCatalog from a configuration dictionary or file.

        Parameters
        ----------
        config : dict or str
            The configuration dictionary or path to the configuration file. A string ``holdout_pools``
            names a holdout file, resolved against the config file's directory (the working directory for
            a dictionary); see :func:`read_holdout_file`.

        Returns
        -------
        LampleChartonCatalog
            The LampleChartonCatalog object.
        '''
        if isinstance(config, str):
            # absolute, so the paths the config names are resolved against its directory, wherever it was named from
            config = os.path.abspath(substitute_root_path(config))
        config_ = load_config(config)

        # Fail closed on the retired key: silently ignoring `mask:` would generate an
        # UNMASKED corpus for a config that declares masking. Generative catalogs yield
        # concrete expressions since 0.14.0; mask downstream via `simplipy.masking`
        # (e.g. `masking.mask(tokens, engine, masking.mask_values_keep_structure)`).
        if "mask" in config_:
            raise ValueError(
                "the 'mask' catalog key was removed in symbolic-data 0.14.0: generative "
                "catalogs yield concrete expressions and never mask. Apply masking "
                "downstream with simplipy.masking instead.")

        # If the config is a string, convert relative paths within the config to absolute paths
        if isinstance(config, str) and isinstance(config_["simplipy_engine"], str):
            if config_["simplipy_engine"].startswith('.'):
                config_["simplipy_engine"] = os.path.join(os.path.dirname(config), config_["simplipy_engine"])

        holdout_pools = config_.get("holdout_pools", [])
        holdout_cache = config_.get("holdout_cache")
        if isinstance(holdout_pools, str):
            holdout_pools, holdout_cache = read_holdout_file(
                holdout_pools, base_dir=os.path.dirname(config) if isinstance(config, str) else None,
                holdout_cache=holdout_cache)

        support_sampler_cfg = deepcopy(config_.get("support_sampler")) if config_.get("support_sampler") else {}
        for key in ("support_prior", "support_scale_prior", "n_support_prior"):
            if key in config_ and key not in support_sampler_cfg:
                support_sampler_cfg[key] = config_[key]

        # `simplipy_engine_modes` (optional; needs simplipy >= 0.14.2): the lazy-loading
        # profile handed to `SimpliPyEngine.load(modes=...)`. The corpus worker profile is
        # ['strict', 'permissive'] -- strict is the engine's always-eager construction substrate and
        # permissive carries both the target canon and the holdout family key -- and a SPAWNED
        # worker inherits the lean profile through pickle. Any deferred mode still loads
        # additively on first use, so the key can never change an output, only memory and
        # startup time. Absent = the full artifact, exactly as before.
        engine_modes = config_.get("simplipy_engine_modes")

        catalog = cls(
            simplipy_engine=SimpliPyEngine.load(
                config_["simplipy_engine"], install=True,
                **({} if engine_modes is None else {"modes": tuple(engine_modes)})),
            sample_strategy=config_["sample_strategy"],
            literal_prior=config_["literal_prior"],
            variables=config_["variables"],
            support_sampler_config=support_sampler_cfg,
            operator_weights=config_.get("operator_weights"),
            operator_profiles=config_.get("operator_profiles"),
            n_unique_variables_prior=config_.get("n_unique_variables_prior"),
            operator_families=config_.get("operator_families"),
            unary_mass=config_.get("unary_mass", 1.0),
            nesting_decay=config_.get("nesting_decay"),
            nesting_transparent=config_.get("nesting_transparent"),
            alternation_decay=config_.get("alternation_decay"),
            family_affinity=config_.get("family_affinity"),
            typed_slots=config_.get("typed_slots"),
            holdout_pools=holdout_pools,
            holdout_cache=holdout_cache,
            allow_nan=config_.get("allow_nan", False),
            simplify=config_.get("simplify", True),
            simplify_mode=config_.get("simplify_mode", "strict"),
            name=config_.get("name", "lample_charton"),
            decontaminate=config_.get("decontaminate", True),
            holdout_family=config_.get("holdout_family", DEFAULT_HOLDOUT_FAMILY),
        )
        # Optional inline FROZEN skeletons (a fixed catalog distributed as one self-contained spec --
        # e.g. a held-out validation set): the recipe still drives X/y sampling, but the skeleton set
        # is fixed (sample_skeleton(new=False) draws from these), not generated on the fly.
        frozen = config_.get("skeletons")
        if frozen:
            catalog.skeletons = {tuple(s) for s in frozen}
            catalog.skeleton_codes = catalog.compile_codes()
        return catalog

    @classmethod
    def from_dict(
            cls,
            skeletons: set[tuple[str]],
            simplipy_engine: SimpliPyEngine,
            sample_strategy: dict[str, Any],
            literal_prior: dict[str, Any] | list[dict[str, Any]] | Callable,
            variables: list[str],
            support_sampler_config: dict[str, Any] | None = None,
            support_prior: dict[str, Any] | list[dict[str, Any]] | Callable | None = None,
            support_scale_prior: dict[str, Any] | list[dict[str, Any]] | Callable | None = None,
            n_support_prior: dict[str, Any] | list[dict[str, Any]] | Callable | None = None,
            operator_weights: dict[str, float] | None = None,
            operator_profiles: list[dict[str, Any]] | None = None,
            n_unique_variables_prior: dict[str, Any] | list[dict[str, Any]] | None = None,
            operator_families: list[dict[str, Any]] | None = None,
            unary_mass: float = 1.0,
            nesting_decay: float | None = None,
            nesting_transparent: list[str] | None = None,
            alternation_decay: float | None = None,
            family_affinity: dict[str, Any] | None = None,
            typed_slots: dict[str, Any] | None = None,
            skeleton_codes: dict[tuple[str], tuple[CodeType, list[str]]] | None = None,
            holdout_pools: Sequence["LampleChartonCatalog | str"] | None = None,
            allow_nan: bool = False,
            simplify: bool = True,
            holdout_family: str = DEFAULT_HOLDOUT_FAMILY,
            ) -> "LampleChartonCatalog":
        '''
        Create a LampleChartonCatalog from a set of skeletons.

        Parameters
        ----------
        skeletons : set[tuple[str]]
            The set of skeletons to include in the pool.
        simplipy_engine : SimpliPyEngine
            The expression space to operate in.
        sample_strategy : dict[str, Any]
            The strategy to use for sampling skeletons.
        literal_prior : dict[str, Any] | list[dict[str, Any]]
            The prior distribution for the literals.
        variables : list[str]
            The variables to use in the expressions.
        support_sampler_config : dict[str, Any] or None, optional
            Unified support sampling configuration. If provided alongside the legacy
            priors below, the legacy values overwrite matching keys within this config.
        support_prior : dict[str, Any] | list[dict[str, Any]] | Callable or None, optional
            Optional override for the support prior.
        support_scale_prior : dict[str, Any] | list[dict[str, Any]] | Callable or None, optional
            Optional override for the support-scale prior.
        n_support_prior : dict[str, Any] | list[dict[str, Any]] | Callable or None, optional
            Optional override for the support-count prior.
        operator_weights : dict[str, float] or None, optional
            A dictionary mapping operators to their weights.
        skeleton_codes : dict[tuple[str], tuple[CodeType, list[str]]] or None, optional
            A dictionary mapping skeletons to their compiled codes.
        holdout_pools : Sequence[LampleChartonCatalog | str] or None, optional
            LampleChartonCatalogs or paths to pools to exclude when sampling.
        allow_nan : bool, optional
            Whether to allow NaNs in the support points.
        simplify : bool, optional
            Whether to simplify sampled skeletons.
        holdout_family : {"legacy", "precise", "nameless", "values"}, optional
            The holdout family key (see ``HOLDOUT_FAMILIES``); default ``DEFAULT_HOLDOUT_FAMILY`` ("precise").
            Pass "legacy" to reproduce a catalog built before 0.19.0.

        Returns
        -------
        LampleChartonCatalog
            The LampleChartonCatalog object.
        '''
        catalog = cls(
            simplipy_engine=simplipy_engine,
            sample_strategy=sample_strategy,
            literal_prior=literal_prior,
            variables=variables,
            support_prior=support_prior,
            support_scale_prior=support_scale_prior,
            n_support_prior=n_support_prior,
            support_sampler_config=support_sampler_config,
            operator_weights=operator_weights,
            operator_profiles=operator_profiles,
            n_unique_variables_prior=n_unique_variables_prior,
            operator_families=operator_families,
            unary_mass=unary_mass,
            nesting_decay=nesting_decay,
            nesting_transparent=nesting_transparent,
            alternation_decay=alternation_decay,
            family_affinity=family_affinity,
            typed_slots=typed_slots,
            holdout_pools=holdout_pools,
            allow_nan=allow_nan,
            simplify=simplify,
            holdout_family=holdout_family,
        )

        catalog.skeletons = skeletons

        if skeleton_codes is not None:
            catalog.skeleton_codes = skeleton_codes
        else:
            catalog.skeleton_codes = catalog.compile_codes()

        return catalog

    def __getstate__(self) -> dict[str, Any]:
        """Compiled skeleton code does not pickle, and does not need to.

        ``skeleton_codes`` is a cache derived from ``skeletons``; a catalog that has to
        cross a process boundary (a spawned data worker) rebuilds it on arrival rather
        than shipping code objects Python refuses to serialize.
        """
        state = dict(self.__dict__)
        state["skeleton_codes"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Pickled before the key existed -> built with the legacy key, whatever today's default is.
        state.setdefault("holdout_family", "legacy")
        state.setdefault("holdout_values", None)
        # Pickled before the length test existed -> none is set, and no redraw for length was counted.
        state.setdefault("length_test", None)
        state.setdefault("length_redrawn", Counter())
        self.__dict__.update(state)
        self.skeleton_codes = self.compile_codes() if getattr(self, "skeletons", None) else {}

    def compile_codes(self, verbose: bool = False) -> dict[tuple[str], tuple[CodeType, list[str]]]:
        '''
        Compile the skeletons in the pool into executable code.

        Parameters
        ----------
        verbose : bool, optional
            Whether to display a progress bar.

        Returns
        -------
        dict[tuple[str], tuple[CodeType, list[str]]]
            A dictionary mapping skeletons to their compiled codes.
        '''
        codes = {}
        for skeleton in tqdm(self.skeletons, desc="Compiling Skeletons", disable=not verbose, smoothing=0.0):
            # Codify the Expression
            executable_prefix_expression = self.simplipy_engine.operators_to_realizations(skeleton)
            prefix_expression_with_constants, constants = explicit_constant_placeholders(executable_prefix_expression, inplace=True)
            code_string = self.simplipy_engine.prefix_to_infix(prefix_expression_with_constants, realization=True)
            code = codify(code_string, self.variables + constants)

            codes[skeleton] = (code, constants)

        return codes

    def __contains__(self, skeleton: tuple[str] | list[str]) -> bool:
        '''
        Check if a skeleton is in the pool.

        Parameters
        ----------
        skeleton : tuple[str] or list[str]
            The skeleton to check.

        Returns
        -------
        bool
            Whether the skeleton is in the pool.
        '''
        return tuple(skeleton) in self.skeletons

    @property
    def _skeleton_is_holdout_canonical(self) -> bool:
        """True iff the generate path's target canonicalization IS the holdout fold's
        opening call: same mode, and the site's defaulted effort equals HOLDOUT_EFFORT.
        Exactly then may the fold skip its (idempotent, hence no-op) first pass."""
        return (self.simplify is True
                and str(self.simplify_mode) == HOLDOUT_SIMPLIFY_MODE
                and simplipy_DEFAULT_EFFORT == HOLDOUT_EFFORT)

    def is_held_out(self, skeleton: tuple[str] | list[str], constants: list[str], code: CodeType | None = None,
                    n_variables: int | None = None, assume_canonical: bool = False) -> bool:
        '''
        Check if a skeleton is held out from the pool.

        Parameters
        ----------
        skeleton : tuple[str] or list[str]
            The skeleton to check.
        constants : list[str]
            The constants used in the skeleton.
        code : CodeType or None, optional
            The compiled code for the skeleton. If not provided, it will be compiled.
        n_variables : int or None, optional
            Number of grid variables the skeleton is defined over; defaults to this pool's
            ``n_variables``. Pass the source pool's value for foreign/benchmark skeletons
            (mirrors ``register_holdout_pool``); otherwise wider skeletons NameError into the
            blanket except and are falsely reported held out.
        assume_canonical : bool, optional
            Caller's statement that ``skeleton`` is the result of the holdout canon's own call
            (``HOLDOUT_SIMPLIFY_MODE`` at ``HOLDOUT_EFFORT``), letting the family fold skip
            its opening canonicalization. The fold canonicalizes the masked form again until
            it settles, at most three times, so a long expression that a second call would
            still change settles there. Only the generate path may set this (it just ran
            that exact call); registration and foreign probes must leave it False.

        Returns
        -------
        bool
            Whether the skeleton is held out.
        '''
        if constants is None:
            raise ValueError("Need constants for test of functional equivalence")
        return (self._held_out_by_form(skeleton, constants, code, n_variables, assume_canonical)
                or (self.holdout_values is not None and self._held_out_by_value(skeleton)))

    @property
    def _nameless(self) -> bool:
        return self.holdout_family in ("nameless", "values")

    def _held_out_by_value(self, skeleton: tuple[str] | list[str]) -> bool:
        """The comparison the key ``values`` adds: whether the skeleton, with its own numbers, equals a held-out law. If some
        of its variables have no effect, it is also compared by form without them, for the laws whose constants are
        free. A free constant of the skeleton itself gets a number."""
        values = self.holdout_values
        tokens = fill_constants(normalize_expression(skeleton) or [])
        try:
            comparison = values.find(tokens)
        except Unreadable:
            values.refused[UNREADABLE] += 1
            return True    # cannot be evaluated -> fail closed
        finding = comparison.found
        if finding is None and comparison.idle and any(map(self._has_free_form, values.without(tokens, comparison.idle, comparison.range))):
            finding = REDUCED
        if finding is not None:
            values.refused[finding] += 1
        return finding is not None

    def _has_free_form(self, tokens: list[str]) -> bool:
        """Whether the tokens have the form of a law whose constants are free."""
        prototype = self.holdout_family_prototype(tokens)
        try:
            return prototype is None or self.holdout_values.has_form(self._nameless_spelling(prototype))
        except LabellingTooLarge:
            return True    # as in _held_out_by_form: what cannot be compared is held out

    @property
    def holdouts_by_form_only(self) -> tuple[tuple[str, str], ...]:
        """The held-out laws that the key ``values`` cannot compare by value, as ``(pool: law, reason)`` with the pool as it stands
        in ``holdout_pools``: they are held out by their form only, as under ``nameless``. Also there when the pools came
        from the holdout cache. An entry is made when its pool is registered: it may still name a law that a later pool made
        comparable."""
        laws = self.holdout_values.by_form_only if self.holdout_values is not None else ()
        return tuple((f"{self._pool_label(self.holdout_pools[pool])}: {law}", reason) for pool, law, reason in laws)

    @staticmethod
    def _pool_label(pool: Any) -> str:
        return pool if isinstance(pool, str) else str(getattr(pool, "name", type(pool).__name__))

    def _held_out_by_form(self, skeleton: tuple[str] | list[str], constants: list[str], code: CodeType | None,
                          n_variables: int | None, assume_canonical: bool) -> bool:
        """Whether the skeleton's family prototype, its spelling or its image is registered (every key's comparison)."""
        variable_count = n_variables if n_variables is not None else self.n_variables
        no_constant_expression = self.holdout_family_prototype(skeleton, assume_canonical=assume_canonical)
        if no_constant_expression is None:
            return True    # cannot canonicalize -> fail closed (by design)
        if self._nameless:
            try:
                if self.holdout_manager.has_spelling(self._nameless_spelling(no_constant_expression)):
                    return True
            except LabellingTooLarge:
                return True    # too many look-alike variables to write it without its names -> fail closed

        if code is None:
            try:
                executable_prefix_expression = self.simplipy_engine.operators_to_realizations(no_constant_expression)
                prefix_expression_with_constants, constants = explicit_constant_placeholders(executable_prefix_expression, inplace=True)
                code_string = self.simplipy_engine.prefix_to_infix(prefix_expression_with_constants, realization=True)
            except Exception:
                return True    # a probe the engine cannot realize -> fail closed
            # Bind exactly the queried width: foreign skeletons may use more (or fewer)
            # variables than this pool declares.
            if variable_count <= len(self.variables):
                variable_names = list(self.variables[:variable_count])
            else:
                variable_names = list(self.variables) + [
                    f'x{i}' for i in range(len(self.variables) + 1, variable_count + 1)
                ]
            code = codify(code_string, variable_names + constants)

        compiled_fn = self.simplipy_engine.code_to_lambda(code)

        try:
            return self.holdout_manager.is_held_out(
                no_constant_expression,
                compiled_fn,
                num_constants=len(constants),
                n_variables=variable_count,
            )
        except (OverflowError, NameError):
            warnings.warn(
                f"Overflow/Name error during holdout evaluation; assuming held out "
                f"(skeleton={skeleton}, constants={constants})",
                RuntimeWarning,
                stacklevel=3,
            )
            return True

    @property
    def holdout_skeletons(self) -> set[tuple[str, ...]]:
        """The set of registered held-out skeleton hashes (structural exclusion keys)."""
        return self.holdout_manager.skeleton_hashes

    @property
    def holdout_y(self) -> set[tuple[float, ...] | tuple[tuple[float, ...], ...]]:
        """The set of held-out expression images (functional values on the holdout grid), used to
        also exclude structurally-distinct but functionally-equivalent expressions."""
        return self.holdout_manager.expression_images

    @property
    def holdout_X(self) -> np.ndarray:
        """The fixed support grid on which held-out expressions are evaluated to form their images."""
        return self.holdout_manager.holdout_X

    @property
    def holdout_C(self) -> np.ndarray:
        """The fixed constant values substituted when evaluating held-out expressions to images."""
        return self.holdout_manager.holdout_C

    def holdout_family_prototype(self, tokens: list[str] | tuple[str, ...],
                                 assume_canonical: bool = False, strict: bool = False) -> list[str] | None:
        """THE holdout family key -- registration and probing both call exactly this
        function, so a fold-order asymmetry between the two sides cannot
        exist by construction. The quotient is deliberately aggressive, by design
        (families, not spellings; over-rejection over contamination):

          engine canonicalization FIRST, on the raw literals
              (simplipy AC-canon, Mode.permissive at HOLDOUT_EFFORT)
          literals -> <constant>  (normalize_skeleton: the affine/scale family)
          variable relabeling to first-occurrence order, re-canonicalized to a
              fixpoint (renumbered twins; each pass re-masks)
          constants folded out    (get_structural_prototype)

        SIMPLIFY BEFORE MASKING. Masking first replaces every literal with a
        symbolic ``<constant>``, which stops the AC core doing exact rational arithmetic --
        so the mask-first order could not collect like terms or distribute. Measured on the
        pairs below, simplify-first strictly dominates it:

            x + x  ==  2x            x * x  ==  x^2
            (x*y)/(x*y)  ==  1       2(x+1)  ==  2x+2   <- ONLY simplify-first gets this

        It is also more PRECISE, not merely more aggressive: ``pow x 1`` collapses to ``x``
        while ``pow x 3`` survives, so x^1 and x^3 separate instead of both merging into
        ``pow x <constant>`` -- that merge was pure over-rejection.

        The loop re-masks on every pass: literals the SIMPLIFIER introduces (the ``2`` in
        x+x -> 2x, the ``1`` from a cancellation) must be masked too, or the same family
        lands in two prototypes.

        NOT closed by this, and not closable here: ``(x+1)^2`` vs ``x^2+2x+1``. The two are
        different FAMILIES under independent constant binding, and no rewrite can equate a
        family with its subfamily. Expansion cannot be mined (the mu(T) < mu(S) bound: 0 of
        acj-4's 5,338 rules grow) and the factoring direction is inexpressible (it needs the
        constraint b = a^2/4 between two constant leaves, which the matcher binds
        independently -- 0 rules carry >1 LHS ``<constant>``). Measured residual leak from
        this class: <= 0.33% of accepted draws, and that single hit is unverified.

        Returns None only for token lists normalize_skeleton cannot read; the probe
        side treats that as held out (fail-closed)."""
        # POWER SPELLING. infix_to_prefix spells a power as ``**`` (``^`` in
        # some curated sources); the engine's simplify rejects that token as malformed. Before
        # this rewrite the registration side swallowed the error below and registered the
        # prototype of the RAW spelling, while the sampler delivers the AC-canonical one --
        # 584 of the 1,602 power-bearing holdout laws were not held out in canonical form
        # (fastsrb 14/120, feynman 10/100, feynman-bonus 14/20). The compat arity table made these
        # laws register (the fold walk no longer treats ``**`` as a leaf); this makes them
        # register CANONICALIZED.
        tokens = ["pow" if token in ("**", "^") else token for token in tokens]

        def _canonicalize(current: list[str]) -> list[str]:
            try:
                return list(self.simplipy_engine.simplify(
                    current, mode=HOLDOUT_SIMPLIFY_MODE, effort=HOLDOUT_EFFORT))
            except Exception:
                if strict:
                    # registration path: an uncanonicalized prototype is a law that silently
                    # TRAINS; the caller turns the resulting None into a config error.
                    raise
                return current

        # assume_canonical: `tokens` is the result of exactly the call below (HOLDOUT_SIMPLIFY_MODE
        # at HOLDOUT_EFFORT) -- on the generate path the target canonicalization at the sampling
        # site IS that call, run moments earlier. Skipping the re-run removes ~21% of generation
        # wall time. A second call can still change a long expression (its search has an allowance);
        # the loop below canonicalizes the masked form until it settles, at most three times.
        # The masking step and the fold are the only places the two keys differ (HOLDOUT_FAMILIES): legacy masks
        # every literal and folds every constant-bearing operator; precise masks by role and folds by operator.
        precise = self.holdout_family != "legacy"
        mask = self._mask_fittable_literals if precise else normalize_skeleton
        fold = self._precise_structural_prototype if precise else self.get_structural_prototype
        try:
            if assume_canonical:
                canonical = mask(list(tokens))
            else:
                canonical = mask(_canonicalize(list(tokens)))
        except Exception:
            return None    # unreadable token stream -> probe side fails closed
        if canonical is None:
            return None
        canonical = list(canonical)
        for _ in range(3):
            try:
                relabeled = list(mask(
                    _relabel_variables_first_occurrence(_canonicalize(canonical))))
            except Exception:
                break
            if relabeled == canonical:
                break
            canonical = relabeled
        try:
            prototype = fold(canonical)
        except Exception:
            return None    # cannot fold -> probe side fails closed
        if precise:
            # PROTOTYPE PASS. The canonical term order (and with it the first-occurrence variable labels) depends on the
            # coefficient VALUES, so a rescaled law (a*f + b, the output-affine family) could reach a differently
            # labeled prototype: measured on the 29 production holdout pools, 25% (legacy) / 15% (precise, without this pass) of the
            # laws' affine wraps escaped. The folded prototype carries no fittable value, so canonicalizing and
            # relabeling IT orders terms by structure alone. Same call on both sides (strict only decides whether the
            # first canonicalization may fail), so registration and probing cannot drift apart. A pass that loses a
            # variable is discarded: folding shifts can make a quotient's two sides equal ((x+1)/(x+2) -> x/x), and
            # simplifying that to a constant would hold out every constant law (the sign closure drops such variants
            # for the same reason).
            for _ in range(HOLDOUT_PROTOTYPE_PASSES):
                try:
                    again = fold(mask(_relabel_variables_first_occurrence(list(self.simplipy_engine.simplify(
                        prototype, mode=HOLDOUT_SIMPLIFY_MODE, effort=HOLDOUT_EFFORT)))))
                except Exception:
                    break
                if again == prototype or _count_variables(again) < _count_variables(prototype):
                    break
                prototype = again
        return prototype

    def _mask_fittable_literals(self, tokens: list[str]) -> list[str]:
        """The precise key's masking: a literal becomes ``<constant>`` exactly when simplipy's ``mask_fittable`` masks
        it -- the policy that prepares training targets and decides what the refit frees. Typed literals (a pow
        exponent, a rootn index, either half of a rational exponent) stay, so x^2 and x^3 remain different families.
        Variables are normalized as in the legacy key. Positional (no collect pass): the canonicalization around this
        call already collects."""
        engine = self.simplipy_engine
        out = [str(token) for token in tokens]
        for index, value, role in masking.literal_sites(out, engine):
            if masking.mask_fittable(value, role) is not None:
                out[index] = "<constant>"
        return ["<constant>" if token == "<c>" else token for token in normalize_expression(out) or []]

    def _precise_structural_prototype(self, expression: list[str] | tuple[str, ...]) -> list[str]:
        """The precise key's fold: remove a ``<constant>`` only where it reparametrizes its operand affinely.

        Bottom-up over the prefix tree, each subtree is variable-bearing, CONSTANT (variable-free and holding a
        ``<constant>``) or STRUCTURAL (variable-free, only typed literals, e.g. the exponent ``/ 5 2``):

          * a constant subtree collapses to one ``<constant>``; a structural one is kept verbatim;
          * ``X + c``, ``c + X``, ``X - c``, ``c - X``, ``c * X``, ``X * c``, ``X / c``  ->  ``X``  (shift, sign, scale:
            the constant's identity value is inside the family, as in the legacy fold);
          * ``c / X``  ->  ``inv X``  (a reciprocal is not a rescaling of X; the legacy fold made c/(x+a) the core x);
          * ``pow c X``  ->  ``exp X``  (c^X = exp(X log c): a rescaling inside exp, not X);
          * ``rootn c X``  ->  ``exp inv X``  (c^(1/X));
          * ``pow X <constant>`` / ``rootn X <constant>`` (an exponent the masking abstracted, which the role-aware
            masking never does) fall back to ``X``, the legacy, conservative direction;
          * a structural operand is structure: ``pow X 2`` stays ``pow X 2``;
          * additive term signs are spelling: ``A - B`` -> ``A + B`` and ``neg X`` -> ``X`` (variable-bearing operands).
            The canonical form writes a coefficient's sign into structure (``- A * 3 B``), and a coefficient is free,
            so a draw c1*x^6 + c2*x^5 - c3*x^4 + ... is in the family of x^6 + x^5 + x^4 + ...; the sign closure
            covers laws with explicit constants, this covers the implicit unit coefficients. It merges coefficient-
            free sign variants (x1 - x2 with x1 + x2): over-rejection, the safe direction.
        """
        engine = self.simplipy_engine
        arity_of = engine.operator_arity_compat
        aliases = engine.operator_aliases
        tokens = [str(token) for token in expression]
        position = 0

        def walk() -> tuple[list[str], str]:
            nonlocal position
            token = tokens[position]
            position += 1
            operator = aliases.get(token, token)
            if operator not in arity_of:
                if token == "<constant>":
                    return [token], "constant"
                if is_numeric_string(token):
                    return [token], "structural"
                return [token], "variable"
            children = [walk() for _ in range(arity_of[operator])]
            kinds = [kind for _, kind in children]
            if "variable" not in kinds:
                if "constant" in kinds:
                    return ["<constant>"], "constant"
                return [operator] + [t for child, _ in children for t in child], "structural"
            if "constant" not in kinds:
                if operator == "neg" and kinds == ["variable"]:
                    return children[0][0], "variable"
                if operator == "-" and kinds == ["variable", "variable"]:
                    operator = "+"
                return [operator] + [t for child, _ in children for t in child], "variable"
            if len(children) != 2:
                raise NotImplementedError(f"folding a constant out of a {len(children)}-ary operator")
            constant_first = kinds[0] == "constant"
            operand = children[1][0] if constant_first else children[0][0]
            if constant_first and operator == "/":
                return ["inv"] + operand, "variable"
            if constant_first and operator == "pow":
                return ["exp"] + operand, "variable"
            if constant_first and operator == "rootn":
                return ["exp", "inv"] + operand, "variable"
            return operand, "variable"

        prototype, _ = walk()
        if position != len(tokens):
            raise ValueError("not a single prefix expression")
        return prototype

    def holdout_sign_variants(self, tokens: list[str] | tuple[str, ...]) -> list[list[str]] | None:
        """A law's sign variants (see HOLDOUT_SIGN_PATTERNS): its holdout-canonical form with the signs of its fittable
        degrees of freedom flipped, each by wrapping it in ``neg`` (exact in float64 and in the reals).

        A degree of freedom is what masking abstracts into ONE ``<constant>``: the maximal variable-free subtree around
        a fittable literal (``masking.mask_fittable``). A lone literal is its own subtree, but a ground constant is not:
        the canonical form keeps ``exp(-2)`` and ``cos(2)`` whole, and flipping the literal inside them leaves the
        constant's sign (``cos``, ``cosh``) or keeps it positive (``exp``). A structural literal (an exponent, a root
        index, a Bessel J/I order) keeps its sign, since flipping it leaves the family; a zero has no sign to flip.
        Empty when the law has no fittable degree of freedom; None when the law cannot be canonicalized here."""
        engine = self.simplipy_engine
        tokens = ["pow" if token in ("**", "^") else token for token in tokens]
        try:
            canonical = list(engine.simplify(tokens, mode=HOLDOUT_SIMPLIFY_MODE, effort=HOLDOUT_EFFORT))
            literal_sites = list(masking.literal_sites(canonical, engine))
            fittable = {index for index, value, role in literal_sites
                        if masking.mask_fittable(value, role) is not None and not _is_zero(value)}
            literals = {index for index, _, _ in literal_sites}
            sites = _ground_sign_sites(canonical, engine.operator_arity_compat, literals, fittable)
        except Exception:
            return None
        k = len(sites)
        if k == 0:
            return []
        if 2 ** k - 1 <= HOLDOUT_SIGN_PATTERNS:
            patterns: list[int] = list(range(1, 2 ** k))
        else:
            # every single flip, then seeded random patterns; the seed is the law itself, so registration is the
            # same in every process
            patterns = [1 << bit for bit in range(min(k, HOLDOUT_SIGN_PATTERNS))]
            seen = set(patterns)
            rng = random.Random(zlib.crc32(" ".join(canonical).encode()))
            while len(patterns) < HOLDOUT_SIGN_PATTERNS:
                pattern = rng.getrandbits(k)
                if pattern and pattern not in seen:
                    seen.add(pattern)
                    patterns.append(pattern)
        bit_at = {site: bit for bit, site in enumerate(sites)}
        variants = []
        for pattern in patterns:
            variant: list[str] = []
            for index, token in enumerate(canonical):
                bit = bit_at.get(index)
                if bit is not None and pattern >> bit & 1:
                    variant.append("neg")
                variant.append(token)
            variants.append(variant)
        return variants

    def _holdout_law_prototypes(self, tokens: list[str], register: Callable[[list[str]], None] | None = None,
                                ) -> tuple[list[tuple[list[str], bool]], bool]:
        """What one held-out law registers: its own prototype (none when it cannot be canonicalized, which the caller
        reports) and the distinct prototypes of its sign variants, each flagged ``True`` as a variant; and whether
        the variants could be derived (the caller reports a law registered without them). Under the nameless key the
        spellings of the law and of these variants are registered here too (:meth:`_register_spellings`), with
        ``register`` if given.

        A variant that loses a variable is dropped. Flipping the sign of one occurrence of a value the law writes
        twice can cancel terms exactly ((a - x)/(x - a) is constant), which no member of the family with independent
        constants does; registered, such a collapse held out every constant law (measured: most of the closure's
        extra rejections were constant draws)."""
        prototype = self.holdout_family_prototype(tokens, strict=True)
        if prototype is None:
            return [], True
        prototypes = [(prototype, False)]
        self._register_spellings(tokens, prototype, register)
        seen = {tuple(prototype)}
        n_variables = _count_variables(prototype)
        variants = self.holdout_sign_variants(tokens)
        if variants is not None and self.holdout_family != "legacy":
            variants = variants + self._holdout_generic_members(tokens)
        for variant in variants or []:
            variant_prototype = self.holdout_family_prototype(variant, strict=True)
            if (variant_prototype is not None and tuple(variant_prototype) not in seen
                    and _count_variables(variant_prototype) == n_variables):
                seen.add(tuple(variant_prototype))
                prototypes.append((variant_prototype, True))
                self._register_spellings(variant, variant_prototype, register)
        return prototypes, variants is not None

    def _nameless_spelling(self, prototype: list[str]) -> list[str]:
        """A prototype written by its structure alone: the same tokens however its variables were named."""
        return canonical_spelling(prototype, self.simplipy_engine.operator_arity_compat)

    def _register_spellings(self, tokens: list[str], prototype: list[str],
                            register: Callable[[list[str]], None] | None = None) -> None:
        """The nameless key's NAMING closure: the spellings of the prototypes ``tokens`` gets when its variables are
        named in every order (``HOLDOUT_NAMINGS``).

        The spelling itself does not depend on the names, but the prototype it is read from can: where a sum factors in
        two ways (x1*x2 + x1*x3^2 + x2*x3), the canonical form picks one by variable name, and renaming its result does
        not take the choice back. A draw may arrive in any of these forms, already canonical, so the law registers them
        all; the probe side stays one lookup. A law that cannot be spelled raises, which stops the registration."""
        if not self._nameless:
            return
        register = register or self.holdout_manager.register_spelling
        register(self._nameless_spelling(prototype))
        tokens = normalize_expression(tokens) or []
        names = sorted({token for token in tokens if is_variable(token)})
        fresh = [f"x{index + 1}" for index in range(len(names))]
        orders: Iterable[tuple[str, ...]]
        if math.factorial(len(names)) <= HOLDOUT_NAMINGS:
            orders = itertools.permutations(fresh)
        else:
            rng = random.Random(zlib.crc32(" ".join(tokens).encode()))
            orders = (tuple(rng.sample(fresh, len(fresh))) for _ in range(HOLDOUT_NAMINGS))
        seen = {tuple(prototype)}
        n_variables = _count_variables(prototype)
        for order in orders:
            named = dict(zip(names, order))
            other = self.holdout_family_prototype([named.get(token, token) for token in tokens], strict=True)
            if other is not None and tuple(other) not in seen and _count_variables(other) == n_variables:
                seen.add(tuple(other))
                register(self._nameless_spelling(other))

    def _register_values(self, name: str, renderings: list[list[str]],
                         inputs: Callable[[], Mapping[str, np.ndarray]] | None = None) -> None:
        """The key ``values``: registers a law of the last pool, its renderings as written and with their own numbers. A law of
        which none can be compared by value goes on the list ``holdouts_by_form_only``."""
        if self.holdout_values is None:
            return
        reasons = [self.holdout_values.add(normalize_expression(tokens) or [], inputs) for tokens in renderings]
        for tokens, reason in zip(renderings, reasons):
            if reason == FREE_CONSTANTS and self.holdout_values.is_new(tokens):
                self._holdout_law_prototypes(list(tokens), self.holdout_values.register_form)
        if reasons and all(reasons):
            self.holdout_values.by_form_only.append((len(self.holdout_pools) - 1, name, str(reasons[0])))

    def _warn_by_form_only(self, where: str, known: int = 0) -> None:
        laws = self.holdouts_by_form_only[known:]
        if laws:
            reasons = Counter(reason for _, reason in laws)
            warnings.warn(
                f"{where}: {len(laws)} law(s) cannot be compared by value and are held out by their form only ("
                f"{'; '.join(f'{count}: {reason}' for reason, count in reasons.most_common())}); "
                f"holdouts_by_form_only lists them: {[law for law, _ in laws[:10]]}", RuntimeWarning, stacklevel=3)

    def _holdout_generic_members(self, tokens: list[str] | tuple[str, ...]) -> list[list[str]]:
        """The precise key's GENERIC-MEMBER closure: two members of a law's family with generic coefficients, whose
        prototypes the law also registers -- the law wrapped affinely (1.7 * law + 0.6) and the law with every
        fittable literal redrawn (seeded by the law itself, so registration is identical in every process).

        The canonical form decides by VALUE whether a coefficient factors out: x*E + E with unit coefficients stays
        expanded, c*(x + 1)*E is written factored, and folding the factored form's ``+ 1`` drops a term. A sampled draw
        has generic coefficients, so it lands on the generic spelling, which the law's own (unit-coefficient)
        spelling can miss. Measured on the 29 production holdout pools before this closure: 506 of 6,660 laws' affine wraps escaped,
        77 of them only under the precise key (the legacy key's coarse fold had hidden them)."""
        engine = self.simplipy_engine
        tokens = ["pow" if token in ("**", "^") else token for token in tokens]
        try:
            canonical = list(engine.simplify(tokens, mode=HOLDOUT_SIMPLIFY_MODE, effort=HOLDOUT_EFFORT))
            sites = list(masking.literal_sites(canonical, engine))
        except Exception:
            return []
        members = [["+", "*", "1.7", *canonical, "0.6"]]
        rng = random.Random(zlib.crc32(" ".join(canonical).encode()))
        redrawn = list(canonical)
        changed = False
        for index, value, role in sites:
            if masking.mask_fittable(value, role) is not None:
                redrawn[index] = repr(round(rng.choice((-1, 1)) * rng.uniform(0.3, 3.0), 3))
                changed = True
        if changed:
            members.append(redrawn)
        return members

    def get_structural_prototype(self, expression: list[str] | tuple[str, ...], verbose: bool = False, debug: bool = False) -> list[str]:
        '''
        Reduce a prefix expression to its constant-free structural skeleton.

        Walks the expression right-to-left and folds ``<constant>`` operands out of each operator: an
        operator with all-constant operands collapses to a single ``<constant>``; an operator with a
        constant and exactly one non-constant operand collapses to that operand; a constant alongside
        more than one non-constant operand raises ``NotImplementedError``. The result is the
        structural prototype used for holdout / functional-equivalence matching.

        Parameters
        ----------
        expression : list[str] or tuple[str, ...]
            The prefix expression (skeleton) to reduce.
        verbose : bool, optional
            Whether to print a note each time a constant is removed.
        debug : bool, optional
            Whether to print the stack and token at each step.

        Returns
        -------
        list[str]
            The constant-free structural prototype (prefix expression).
        '''
        stack: list = []
        i = len(expression) - 1

        if debug:
            print(f'Input expression: {expression}')

        while i >= 0:
            token = expression[i]

            if debug:
                print(f'Stack: {stack}')
                print(f'Processing token {token}')

            if token in self.simplipy_engine.operator_arity_compat or token in self.simplipy_engine.operator_aliases:
                operator = self.simplipy_engine.operator_aliases.get(token, token)
                arity = self.simplipy_engine.operator_arity_compat[operator]
                operands = list(reversed(stack[-arity:]))

                if any(operand[0] == '<constant>' for operand in operands):
                    if verbose:
                        print('Removing constant')

                    non_num_operands = [operand for operand in operands if operand[0] != '<constant>']

                    if len(non_num_operands) == 0:
                        new_term = '<constant>'
                    elif len(non_num_operands) == 1:
                        new_term = non_num_operands[0]
                    else:
                        raise NotImplementedError('Removing a constant from n-operand operator is not implemented')

                    _ = [stack.pop() for _ in range(arity)]
                    stack.append([new_term])
                    i -= 1
                    continue

                _ = [stack.pop() for _ in range(arity)]
                stack.append([operator, operands])

            else:
                stack.append([token])

            i -= 1

        return flatten_nested_list(stack, reverse=True)

    def register_holdout_pool(self, holdout_pool: "LampleChartonCatalog | str") -> None:
        '''
        Register a holdout pool to exclude from sampling: Cache the skeletons and their images to compare against when sampling.

        Parameters
        ----------
        holdout_pool : LampleChartonCatalog or str
            The holdout pool object or path to register.
        '''
        if isinstance(holdout_pool, str):
            if holdout_pool in self.holdout_pools:
                return
            resolved = substitute_root_path(holdout_pool)
            # a saved-catalog DIRECTORY (legacy) -> load it; otherwise a ref/name/inline -> build_catalog
            # (resolves a name[@version] via HF, a config path, or an inline spec).
            holdout_pool_obj = LampleChartonCatalog.load(resolved) if os.path.isdir(resolved) else build_catalog(resolved)
            self.holdout_pools.append(holdout_pool)
        else:
            if any(existing is holdout_pool for existing in self.holdout_pools if not isinstance(existing, str)):
                return

            holdout_pool_obj = holdout_pool
            self.holdout_pools.append(holdout_pool_obj)

        # A generative (skeleton-bearing) holdout exposes its own skeletons + engine/variables; a
        # declarative ProblemCatalog (e.g. the canonical `fastsrb`) does not, so derive its structural
        # prototypes from its expressions in THIS catalog's space (self.simplipy_engine / self.variables).
        # laws registered without their sign variants (the variants could not be derived): the law itself is held
        # out, so this fails safe, but it is a coverage loss and is reported below
        without_variants: list[str] = []
        known_by_form_only = len(self.holdouts_by_form_only)
        if isinstance(holdout_pool_obj, GenerativeCatalog) and self.holdout_family != "legacy":
            # The precise key registers what it probes with: this catalog's family prototype of each skeleton.
            items = []
            unregistered = []
            for sk in holdout_pool_obj.skeletons:
                prototype = self.holdout_family_prototype(list(sk), strict=True)
                if prototype is None:
                    unregistered.append(" ".join(map(str, sk))[:60])
                    continue
                self._register_spellings(list(sk), prototype)
                self._register_values(" ".join(map(str, sk)), [list(sk)])
                items.append((prototype, self.simplipy_engine, self.variables, self.n_variables, False))
            if unregistered:
                raise ValueError(
                    f"holdout pool {getattr(holdout_pool_obj, 'name', holdout_pool_obj)!r}: {len(unregistered)} "
                    f"skeletons failed to register and would silently train: {unregistered[:10]}")
        elif isinstance(holdout_pool_obj, GenerativeCatalog):
            items = [
                (holdout_pool_obj.get_structural_prototype(sk), holdout_pool_obj.simplipy_engine,
                 holdout_pool_obj.variables, holdout_pool_obj.n_variables, False)
                for sk in holdout_pool_obj.skeletons
            ]
        elif getattr(holdout_pool_obj, "frozen", False):
            # A FROZEN ProblemCatalog holds realized Problems (entries is empty) -- derive the
            # prototypes from each problem's stored skeleton, falling back to normalizing its
            # expression tokens. gt_kind="none" (black-box) problems carry neither and have
            # nothing to hold out, by definition. A problem MAY additionally declare
            # meta["alternate_renderings"] (v-infix strings): algebraically-equivalent forms of
            # its law (e.g. the textbook Planck rendering of a log-stabilized stored form) that
            # must join the holdout too -- the stored rendering alone would let the canonical
            # form of the same law evade the structure layer.
            items = []
            for problem in (holdout_pool_obj.problems or []):
                candidates: list[list[str]] = []
                tokens = problem.skeleton or problem.expression
                if tokens:
                    candidates.append([str(token) for token in tokens])
                for alternate in (problem.meta or {}).get("alternate_renderings", []):
                    try:
                        candidates.append(self.simplipy_engine.infix_to_prefix(alternate))
                    except Exception:  # noqa: BLE001 - a bad alternate must be loud, not fatal
                        warnings.warn(
                            f"holdout pool {holdout_pool_obj.name!r}: alternate rendering of "
                            f"{problem.eq_id!r} failed to parse and is NOT held out: {alternate!r}",
                            RuntimeWarning, stacklevel=2)
                if not candidates and getattr(problem, "gt_kind", None) != "none":
                    warnings.warn(
                        f"holdout pool {holdout_pool_obj.name!r}: problem {problem.eq_id!r} has "
                        f"gt_kind={problem.gt_kind!r} but no usable tokens; it contributes NOTHING "
                        f"to the holdout", RuntimeWarning, stacklevel=2)
                    continue
                registered = []
                for candidate in candidates:
                    # Canonical benchmark spellings (sqrt) are sugar over this catalog's
                    # vocabulary; rewrite BEFORE deriving the prototype, or the alien token
                    # ends up inside it and no generated skeleton can ever match. A token
                    # list the walk cannot consume is non-canonicalizable, same as below.
                    try:
                        # operator_arity_compat: `**` (infix_to_prefix's power spelling)
                        # lives only in the compat table; the plain table made the walk
                        # treat it as a leaf and EVERY power-bearing law silently vanished
                        # from both holdout layers (64 of fastsrb's 120).
                        candidate = desugar_sqrt(candidate, self.simplipy_engine.operator_arity_compat)
                    except ValueError:
                        continue
                    prototypes, variants_derived = self._holdout_law_prototypes(candidate)
                    if not prototypes:
                        continue
                    if not variants_derived:
                        without_variants.append(str(problem.eq_id))
                    registered.append(candidate)
                    items.extend((prototype, self.simplipy_engine, self.variables, self.n_variables, sign_variant)
                                 for prototype, sign_variant in prototypes)
                numbers = getattr(problem, "expression", None)     # the law with the constants it is tested with
                if numbers and problem.skeleton:
                    registered = registered + [desugar_sqrt([str(token) for token in numbers], self.simplipy_engine.operator_arity_compat)]
                self._register_values(str(problem.eq_id), registered, functools.partial(_problem_inputs, problem))
                if candidates and not registered and getattr(problem, "gt_kind", None) != "none":
                    warnings.warn(
                        f"holdout pool {holdout_pool_obj.name!r}: no rendering of {problem.eq_id!r} "
                        f"could be canonicalized; it contributes NOTHING to the holdout",
                        RuntimeWarning, stacklevel=2)
        else:
            items = []
            dropped: list[str] = []
            n_entries = 0
            for entry in holdout_pool_obj.iter_entries(np.random.default_rng()):
                expression = getattr(entry, "prepared", None) or getattr(entry, "raw", None)
                if expression is None:
                    continue
                n_entries += 1
                entry_id = str(getattr(entry, "eq_id", None) or expression)[:60]
                try:
                    prefix = self.simplipy_engine.infix_to_prefix(expression)
                    prefix = desugar_sqrt(prefix, self.simplipy_engine.operator_arity_compat)
                except (ValueError, KeyError) as exc:
                    dropped.append(f"{entry_id} ({type(exc).__name__}: {exc})")
                    continue
                prototypes, variants_derived = self._holdout_law_prototypes(prefix)
                if not prototypes:
                    dropped.append(f"{entry_id} (not canonicalizable)")
                    continue
                if not variants_derived:
                    without_variants.append(entry_id)
                self._register_values(str(getattr(entry, "id", None) or entry_id), [prefix],
                                      functools.partial(_entry_inputs, holdout_pool_obj, entry, self.simplipy_engine))
                items.extend((prototype, self.simplipy_engine, self.variables, self.n_variables, sign_variant)
                             for prototype, sign_variant in prototypes)
            if dropped:
                # A law that fails to register is a law that silently TRAINS. 64 of
                # fastsrb's 120 were once in that state behind a bare `continue`; a
                # partial holdout pool is a config error, never a warning.
                raise ValueError(
                    f"holdout pool {holdout_pool_obj.name!r}: {len(dropped)} of {n_entries} "
                    f"laws failed to register and would silently train: {dropped}")

        if without_variants:
            warnings.warn(
                f"holdout pool {getattr(holdout_pool_obj, 'name', holdout_pool_obj)!r}: {len(without_variants)} law(s) are "
                f"held out without their sign variants (the variants could not be derived): {without_variants[:10]}",
                RuntimeWarning, stacklevel=2)

        self._warn_by_form_only(f"holdout pool {self._pool_label(self.holdout_pools[-1])!r}", known_by_form_only)

        for no_constant_expression, engine, variables, n_variables, sign_variant in items:
            if sign_variant and self.holdout_manager.has_skeleton(no_constant_expression):
                continue    # another law (or rendering) already registered this variant, both layers
            executable_prefix_expression = engine.operators_to_realizations(no_constant_expression)
            prefix_expression_with_constants, constants = explicit_constant_placeholders(executable_prefix_expression, inplace=True)
            code_string = engine.prefix_to_infix(prefix_expression_with_constants, realization=True)
            # Bind exactly the prototype's own width (mirror of the is_held_out binding): a
            # holdout prototype may use MORE variables than this catalog declares; binding only
            # self.variables made codify NameError inside register_skeleton, silently dropping
            # the functional-image layer for wider laws.
            used_indices = [int(token[1:]) for token in no_constant_expression
                            if isinstance(token, str) and token.startswith("x") and token[1:].isdigit()]
            width = max([n_variables] + used_indices) if used_indices else n_variables
            if width <= len(variables):
                bound_variables = list(variables[:width])
            else:
                bound_variables = list(variables) + [f"x{i}" for i in range(len(variables) + 1, width + 1)]
            code = codify(code_string, bound_variables + constants)
            compiled_fn = engine.code_to_lambda(code)

            # NO blanket RuntimeWarning filter here. register_skeleton already wraps the noisy
            # part -- the numeric evaluation -- in its own catch_warnings, and it raises its
            # coverage-degradation diagnostics AS RuntimeWarning immediately after. A filter at
            # this call site therefore mutes exactly the warnings the callee exists to raise:
            # erbench-syneq raised 10 "unevaluable sentinel on every probe grid" warnings and
            # this caller saw 0 (measured), a silent loss indistinguishable from full
            # coverage.
            self.holdout_manager.register_skeleton(
                no_constant_expression,
                compiled_fn,
                num_constants=len(constants),
                n_variables=width,
                report=not sign_variant,
            )

        self._purge_contaminated_skeletons()

    # --- holdout cache ---------------------------------------------------------------------------------------------
    # Registering a pool canonicalizes every law and evaluates it on the probe grids; on hundreds of pools that is hours,
    # paid again by every spawned stream worker. Its whole result is the holdout manager's two key sets (and, under the key
    # "values", the laws as values with the list of those that have none), so they are
    # cached in a directory, one file per key. The key covers everything the sets depend on: every source file of
    # this package except the noise model (the registration code and its grids), simplipy's version, the engine's
    # operators, rules and modes, the holdout settings, and each pool by position: a local file or directory by its
    # content (not its path, so a verified mirror shares the cache), a remote reference by its string, accepted only
    # when pinned (name@version). Anything else (an in-memory pool, an unpinned name) disables the cache. A different
    # key is a different file, so a stale cache is never read; a hit restores the sets and the pool list and registers
    # nothing.
    _HOLDOUT_CACHE_FORMAT = b"symbolic-data holdout cache 1"

    def _holdout_cache_path(self, holdout_pools, cache_dir) -> "str | None":
        if not cache_dir or not holdout_pools or not all(isinstance(p, str) for p in holdout_pools):
            return None
        import hashlib
        import importlib.metadata
        from pathlib import Path
        digest = hashlib.sha256(self._HOLDOUT_CACHE_FORMAT)

        def part(label: str, data: bytes) -> None:
            digest.update(label.encode() + b"\0" + hashlib.sha256(data).digest())

        package = Path(__file__).resolve().parent
        for source in sorted(package.rglob("*.py")):
            if source.name.startswith("noise"):
                continue    # the noise model plays no part in registration; tuning it must not cost a rebuild
            part(f"source:{source.relative_to(package).as_posix()}", source.read_bytes())
        part("simplipy", importlib.metadata.version("simplipy").encode())
        engine = self.simplipy_engine
        part("engine", repr((getattr(engine, "_operators_config", None), getattr(engine, "simplification_rules", None),
                             getattr(engine, "_modes", None))).encode())
        if self.holdout_family == "values":
            part("points", points_digest())
        manager = self.holdout_manager
        part("settings", repr((self.holdout_family, self.n_variables, list(self.variables), manager.allow_nan,
                               manager.keep_literals, manager.finite_standardization)).encode())
        for index, pool in enumerate(holdout_pools):
            resolved = substitute_root_path(pool)
            if os.path.isfile(resolved):
                with open(resolved, "rb") as handle:
                    part(f"pool:{index}", hashlib.file_digest(handle, "sha256").digest())
            elif os.path.isdir(resolved):
                for member in sorted(Path(resolved).rglob("*")):
                    if member.is_file():
                        part(f"pool:{index}:{member.relative_to(resolved).as_posix()}", member.read_bytes())
            elif "@" in pool:
                part(f"pool:{index}", pool.encode())
            else:
                return None
        return os.path.join(substitute_root_path(cache_dir), f"holdout-{digest.hexdigest()[:40]}.pkl")

    def _load_holdout_cache(self, path: str, holdout_pools) -> bool:
        if not os.path.isfile(path):
            self.holdout_cache_status = "miss"
            return False
        with open(path, "rb") as handle:
            state = pickle.load(handle)
        if state.get("format") != self._HOLDOUT_CACHE_FORMAT.decode() or state.get("n_pools") != len(holdout_pools):
            self.holdout_cache_status = "miss"
            return False
        self.holdout_manager.skeleton_hashes = set(state["skeleton_hashes"])
        self.holdout_manager.expression_images = set(state["expression_images"])
        self.holdout_pools = list(holdout_pools)
        if self.holdout_values is not None:
            self.holdout_values = state["values"]
            self._warn_by_form_only(f"holdout cache of {len(holdout_pools)} pool(s)")
        self.holdout_cache_status = "hit"
        return True

    def _save_holdout_cache(self, path: str) -> None:
        state = {"format": self._HOLDOUT_CACHE_FORMAT.decode(), "n_pools": len(self.holdout_pools),
                 "skeleton_hashes": self.holdout_manager.skeleton_hashes,
                 "expression_images": self.holdout_manager.expression_images}
        if self.holdout_values is not None:
            state["values"] = self.holdout_values
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temporary = f"{path}.{os.getpid()}.tmp"
            with open(temporary, "wb") as handle:
                pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)     # atomic: concurrent builders each write a whole file, the last one wins
            self.holdout_cache_status = "written"
        except OSError as exc:
            warnings.warn(f"holdout cache not written ({type(exc).__name__}: {exc}); the next build registers again",
                          RuntimeWarning, stacklevel=2)

    def _purge_contaminated_skeletons(self) -> None:
        """Drop pre-seeded skeletons that the CURRENTLY registered pools hold out.

        The reuse branch of ``sample_skeleton`` never re-checks its fixed set, so a
        skeleton loaded from ``skeletons.pkl`` (or frozen inline) before a pool grew --
        or contaminated at build time -- streamed into training unchecked.
        Purging at registration and load time keeps the reuse branch's no-check
        fast path honest instead of taxing every draw."""
        skeletons = getattr(self, "skeletons", None)
        if not self.holdout_pools or not skeletons:
            return    # nothing pre-seeded yet (construction-time registration lands here)
        contaminated = []
        for skeleton in list(skeletons):
            code_entry = self.skeleton_codes.get(skeleton) if self.skeleton_codes else None
            code, constants = code_entry if code_entry else (None, [])
            try:
                if self.is_held_out(list(skeleton), list(constants), code):
                    contaminated.append(skeleton)
            except Exception:
                contaminated.append(skeleton)     # cannot judge -> fail closed
        for skeleton in contaminated:
            if hasattr(skeletons, "discard"):
                skeletons.discard(skeleton)
            else:
                skeletons.remove(skeleton)
            if self.skeleton_codes:
                self.skeleton_codes.pop(skeleton, None)
        self._skeletons_tuple = None
        if contaminated:
            warnings.warn(
                f"purged {len(contaminated)} pre-seeded skeleton(s) held out by the "
                f"registered pools; they would have streamed into training unchecked",
                RuntimeWarning, stacklevel=2)

    def clear_holdouts(self) -> None:
        """Remove all registered holdout pools and associated constraints."""
        self.holdout_pools: list["LampleChartonCatalog | str"] = []
        self.holdout_manager = HoldoutManager(n_variables=self.n_variables, allow_nan=self.allow_nan,
                                              keep_literals=self.holdout_family != "legacy",
                                              finite_standardization=self.holdout_family != "legacy",
                                              orbit_images=self._nameless)
        self.holdout_values = HeldOutValues(engine_operators(self.simplipy_engine)) if self.holdout_family == "values" else None

    def save(self, directory: str, config: dict[str, Any] | str | None = None, reference: str = 'relative', recursive: bool = True) -> None:
        '''
        Save the catalog to a directory.

        Parameters
        ----------
        directory : str
            The directory to save the catalog to.
        config : dict or str or None, optional
            The configuration dictionary or path to the configuration file. If None, the model will be saved without a config file.
        reference : str, optional
            The reference path to use for saving the model.
        recursive : bool, optional
            Whether to save the model recursively (i.e. save the config and holdout pools).
        '''
        if getattr(self, "stored_regimes", None) or getattr(self, "stored_approximations", None):
            raise ValueError("this pool holds skeletons with regimes or approximations, which skeletons.pkl does not "
                             "store; realize them before saving instead")
        directory = substitute_root_path(directory)

        os.makedirs(directory, exist_ok=True)

        with open(os.path.join(directory, 'skeletons.pkl'), 'wb') as pool_file:
            pickle.dump(self.skeletons, pool_file)

        # Copy the config to the directory for best portability
        if config is None:
            warnings.warn("No config specified, saving the model without a config file. Loading the model will require manual configuration.")
        else:
            save_config(load_config(config, resolve_paths=True), directory=directory, filename='catalog.yaml', reference=reference, recursive=recursive, resolve_paths=True)

    @classmethod
    def load(cls, directory: str, verbose: bool = True) -> "LampleChartonCatalog":
        '''
        Load a catalog from a directory.

        Parameters
        ----------
        directory : str
            The directory to load the catalog from.
        verbose : bool, optional
            Whether to display a progress bar.

        Returns
        -------
        LampleChartonCatalog
            The loaded catalog (consistent with :meth:`ProblemCatalog.load`, which also returns the
            catalog object; read the config separately via ``load_config`` if needed).
        '''
        config_path = os.path.join(directory, 'catalog.yaml')
        resolved_directory = substitute_root_path(directory)

        pool = cls.from_config(config_path)

        with open(os.path.join(resolved_directory, 'skeletons.pkl'), 'rb') as pool_file:
            pool.skeletons = pickle.load(pool_file)

            pool.skeleton_codes = pool.compile_codes(verbose=verbose)

        pool._purge_contaminated_skeletons()
        return pool

    def _sympy_simplify_skeleton(self, skeleton: list[str], rng: np.random.Generator) -> list[str]:
        """Simplify a skeleton using SymPy with a subprocess timeout."""
        # Replace mult/div tokens with arithmetic equivalents
        expression = _constantify_skeleton(list(skeleton))

        # Extract constant placeholders
        expression, constants = explicit_constant_placeholders(expression)

        # Convert prefix to infix for SymPy
        infix = self.simplipy_engine.prefix_to_infix(expression, power='**')

        # Replace constant placeholders with random numerical values
        for c in constants:
            infix = infix.replace(c, str(rng.uniform(-10, 10)))

        # Run SymPy simplification with timeout
        result = _sympy_simplify_with_timeout(infix, timeout_seconds=1.0)
        if result is None:
            raise NoValidSampleFoundError("SymPy simplification timed out or failed")

        simplified_infix, _ = result

        # Translate SymPy function names back
        simplified_infix = simplified_infix.replace('Abs', 'abs')

        # Parse back to prefix notation; SymPy's printer spells square roots as `sqrt(...)`,
        # which is not in the engine's vocabulary -- rewrite to `rootn(u, 2)`.
        prefix = self.simplipy_engine.read_infix(simplified_infix)
        prefix = desugar_sqrt(prefix, self.simplipy_engine.operator_arity_compat)

        # Literals stay CONCRETE, matching the SimpliPy branch: the catalog yields
        # expressions, never `<constant>` templates (abstraction is a downstream,
        # vocabulary-dependent decision). SymPy may have combined or created literals;
        # those are part of the expression it returned.

        if any(forbidden_token in prefix for forbidden_token in ['float("inf")', 'float("-inf")', 'float("nan")', 'zoo', 'nan', 'oo']):
            raise NoValidSampleFoundError(f"SymPy result contains forbidden tokens: {prefix}")

        return prefix

    def too_long(self, skeleton: Sequence[str]) -> str | None:
        """Why a fresh, simplified skeleton is too long to keep (then counted in ``length_redrawn``), or None.

        Two tests, in this order. :data:`LONG_STORED`: it has more than ``sample_strategy.max_length`` tokens. A
        consumer that writes skeletons in a format of its own knows better which of them it can use: it sets
        ``length_test``, a function of the skeleton's tokens (a tuple) that returns True for a skeleton to keep, and
        ``max_length`` becomes the limit on what the function is asked about. :data:`LONG_FOR_TEST`: the function
        returned False. An answer that is not a bool raises ``TypeError``. Without a function (the default) the first
        test is the only one. Neither draws a random number, and the function must not either. It sees fresh skeletons
        only, never the stored ones (``skeletons``)."""
        if len(skeleton) > self.sample_strategy['max_length']:
            cause = LONG_STORED
        elif self.length_test is None:
            return None
        else:
            keep = self.length_test(tuple(skeleton))
            if not isinstance(keep, (bool, np.bool_)):
                raise TypeError("length_test must return True for a skeleton to keep and False for one to redraw, "
                                f"got {keep!r}")
            if keep:
                return None
            cause = LONG_FOR_TEST
        self.length_redrawn[cause] += 1
        return cause

    def sample_skeleton(self, new: bool = False, decontaminate: bool = True, rng: np.random.Generator | None = None) -> tuple[tuple[str], CodeType, list[str]]:
        '''
        Sample a skeleton from the pool.

        Parameters
        ----------
        new : bool, optional
            Whether to sample a new skeleton or reuse an existing one.

        Returns
        -------
        tuple[str], CodeType, list[str]
            The skeleton, its compiled code, and the constants used in the skeleton.
        '''
        rng = rng if rng is not None else np.random.default_rng()
        if len(self.skeletons) == 0 or new:
            redrawn: Counter[str] = Counter()      # this call's redraws by cause
            for _ in range(self.sample_strategy['max_tries']):
                match self.sample_strategy['n_operator_distribution']:
                    case "equiprobable_lengths":
                        n_operators = rng.integers(self.sample_strategy['min_operators'], self.sample_strategy['max_operators'] + 1)
                    case "length_proportional":
                        if self.operator_probs is None:
                            self.operator_probs = np.arange(self.sample_strategy['min_operators'], self.sample_strategy['max_operators'] + 1)**self.sample_strategy['power']
                            self.operator_probs = self.operator_probs / self.operator_probs.sum()
                        n_operators = rng.choice(
                            range(self.sample_strategy['min_operators'], self.sample_strategy['max_operators'] + 1),
                            p=self.operator_probs)
                    case "length_exponential":
                        if self.operator_probs is None:
                            self.operator_probs = np.exp(np.arange(self.sample_strategy['min_operators'], self.sample_strategy['max_operators'] + 1)**self.sample_strategy['power'] / self.sample_strategy['lambda'])
                            self.operator_probs = self.operator_probs / self.operator_probs.sum()
                        n_operators = rng.choice(
                            range(self.sample_strategy['min_operators'], self.sample_strategy['max_operators'] + 1),
                            p=self.operator_probs)
                    case _:
                        raise ValueError(f"Invalid n_operator_distribution: {self.sample_strategy['n_operator_distribution']}")

                skeleton = self.skeleton_sampler.sample(n_operators, rng)
                had_variable = any(token in self._variable_set for token in skeleton)
                if self.simplify is True:
                    try:
                        # simplipy >= 0.14 simplify is dialect-preserving: the sampled
                        # skeleton is an explicit binary-prefix list, so the answer is
                        # one too -- which every downstream consumer here (validation,
                        # codify, prefix_to_infix) requires. The form= escape it
                        # replaces is removed.
                        skeleton = self.simplipy_engine.simplify(
                            skeleton, mode=self.simplify_mode)
                    except TypeError:
                        # A call-signature error is a BUG, not a rejectable sample: wrapped as
                        # NoValidSampleFoundError it sends the retry loop into an infinite
                        # full-CPU spin (it did, twice -- the 0.13.0 `max_pattern_length` floor
                        # and the simplipy 0.12 `inplace` removal).
                        raise
                    except Exception as e:
                        raise NoValidSampleFoundError(f"Failed to simplify skeleton: {skeleton}") from e

                    if any(forbidden_token in skeleton for forbidden_token in ['float("inf")', 'float("-inf")', 'float("nan")']):
                        raise NoValidSampleFoundError(f"Skeleton contains forbidden tokens: {skeleton}")
                    # A cancellation artefact (`x - x`, `x / x`): simplification removed every
                    # variable the draw placed. Measured on a training prior: 5% of simplified
                    # skeletons, delivered as constant functions (mostly `0`) on 2.7% of
                    # training instances. A skeleton drawn WITHOUT variables (the constant
                    # slot alone) is a deliberate constant law and passes.
                    if had_variable and not any(token in self._variable_set for token in skeleton):
                        redrawn["every variable cancelled"] += 1
                        continue
                elif self.simplify == 'sympy':
                    try:
                        skeleton = self._sympy_simplify_skeleton(skeleton, rng)
                    except (NoValidSampleFoundError, TypeError):
                        # TypeError: a call-signature error is a bug, not a rejectable sample
                        # (see the SimpliPy branch above).
                        raise
                    except Exception as e:
                        raise NoValidSampleFoundError(f"SymPy failed on skeleton: {skeleton}") from e

                # No masking step. The generator yields EXPRESSIONS with concrete numeric
                # literals; abstracting a literal into a fittable `<constant>` is a
                # downstream, vocabulary-dependent decision (which numbers a given model
                # can emit), so it belongs to the consumer, not to the data layer.
                cause = "a stored skeleton" if tuple(skeleton) in self.skeletons else self.too_long(skeleton)
                if cause is None:
                    executable_prefix_expression = self.simplipy_engine.operators_to_realizations(skeleton)
                    prefix_expression_with_constants, constants = explicit_constant_placeholders(executable_prefix_expression, inplace=True)
                    try:
                        code_string = self.simplipy_engine.prefix_to_infix(prefix_expression_with_constants, realization=True)
                    except ValueError:
                        raise NoValidSampleFoundError(f"Malformed prefix expression after simplification: {skeleton}")
                    code = codify(code_string, self.variables + constants)

                    if not decontaminate or not self.is_held_out(
                            skeleton, constants,
                            assume_canonical=self._skeleton_is_holdout_canonical):
                        return tuple(skeleton), code, constants   # type: ignore
                    cause = "held out"
                redrawn[cause] += 1
        else:
            # Resample the existing (fixed / append-only) skeleton set. Cache the indexable tuple and
            # rebuild only when the set size changes, instead of materializing it on every draw (the
            # streaming resample path calls this once per sample). `self.skeletons` is never shrunk
            # in place during a source's lifetime (create() only adds), so a length check is sufficient.
            cached = self._skeletons_tuple
            if cached is None or len(cached) != len(self.skeletons):
                cached = tuple(self.skeletons)
                self._skeletons_tuple = cached
            skeleton = cached[int(rng.integers(len(cached)))]  # type: ignore
            code, constants = self.skeleton_codes[skeleton]  # type: ignore

            return skeleton, code, constants  # type: ignore

        raise NoValidSampleFoundError(f"No skeleton accepted in {self.sample_strategy['max_tries']} tries; redrawn by cause: "
                                      f"{dict(redrawn)}")

    def _first_valid_box(
            self,
            probes: np.ndarray,
            draw_rest: Callable[[int], np.ndarray],
            expression_callable: Callable[..., Any],
            n_constants: int,
            rng: np.random.Generator,
            finish: Callable[[int], np.ndarray] | None = None,
            boxes_per_trial: int | None = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, float, int | None]:
        """Scan the batched boxes in order and realize the FIRST fully valid one.

        Each box gets its own literal draw (like each sequential try would); all probe
        blocks are evaluated in one expression pass, with each box's constants repeated
        across its rows. Returns ``((x_support, y_rows, literals), evidence)`` for the
        accepted box, or ``(None, evidence)`` when every box fails -- ``evidence`` is
        the smallest invalid-row count observed (``_NO_ROW_EVIDENCE`` when no row
        evidence was produced), followed by the accepted box's index (None when none is).
        ``finish(j)``: box ``j``'s probe rows as used (the sampler's deferred rounding of
        setting columns the law does not read). ``boxes_per_trial``: the boxes belong to
        consecutive trials of this many boxes each (None: one trial); a constant
        expression is decided per trial by the trial's first box, as one trial alone is.
        """
        box = finish if finish is not None else (lambda j: probes[j])
        n_boxes, n_probe, _ = probes.shape
        evidence = _NO_ROW_EVIDENCE
        # One draw for every box's constants at once. The prior is i.i.d. per literal, so
        # this is the same distribution as a draw per box, at one call instead of n_boxes.
        if n_constants:
            drawn = np.asarray(self.literal_prior(size=n_boxes * n_constants, rng=rng),
                               dtype=np.float64).reshape(n_boxes, n_constants)
            lit_sets = [row.astype(STORAGE_DTYPE) for row in drawn]
        else:
            lit_sets = [np.empty(0, dtype=STORAGE_DTYPE) for _ in range(n_boxes)]

        x_flat = probes.reshape(n_boxes * n_probe, -1)
        if n_constants:
            lit64 = np.stack(lit_sets)
            lit_args: tuple = tuple(np.repeat(lit64[:, c], n_probe) for c in range(n_constants))
        else:
            lit_args = ()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            y_flat = _call_expression(expression_callable, *x_flat.T, *lit_args)

        if np.iscomplexobj(y_flat) or not (
                np.issubdtype(np.asarray(y_flat).dtype, np.floating)
                or np.issubdtype(np.asarray(y_flat).dtype, np.integer)):
            return None, evidence, None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            y_probe = np.asarray(y_flat, dtype=STORAGE_DTYPE)

        if y_probe.ndim == 0 or y_probe.size == 1:
            # Constant expression: one value decides every row of every box; a trial's
            # first box is its first try, exactly as the sequential loop would accept or
            # exhaust that trial.
            value = float(np.ravel(y_probe)[0])
            if not np.isfinite(value):
                return None, evidence, None
            step = n_boxes if boxes_per_trial is None else int(boxes_per_trial)
            for j in range(0, n_boxes, step):
                if not bool(np.isfinite(probes[j]).all()):
                    continue
                x_rest = draw_rest(j)
                if x_rest.shape[0] and not bool(np.isfinite(x_rest).all()):
                    continue
                x_support = np.concatenate([box(j), x_rest], axis=0)
                return ((x_support, np.full((x_support.shape[0], 1), value, dtype=STORAGE_DTYPE), lit_sets[j]),
                        evidence, j)
            return None, evidence, None

        y_rows_all = y_probe.reshape(n_boxes, n_probe, -1)
        rows_ok = np.isfinite(probes).all(axis=2) & np.isfinite(y_rows_all).all(axis=2)
        for j in range(n_boxes):
            if not bool(rows_ok[j].all()):
                # Lower-bound evidence: only this box's probe was evaluated.
                evidence = min(evidence, int(n_probe - int(np.count_nonzero(rows_ok[j]))))
                continue
            x_rest = draw_rest(j)
            if x_rest.shape[0] == 0:
                return (box(j), y_rows_all[j], lit_sets[j]), evidence, j
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                y_rest = _call_expression(expression_callable, *x_rest.T, *lit_sets[j])
            if np.iscomplexobj(y_rest) or not (
                    np.issubdtype(np.asarray(y_rest).dtype, np.floating)
                    or np.issubdtype(np.asarray(y_rest).dtype, np.integer)):
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                y_rest_stored = np.asarray(y_rest, dtype=STORAGE_DTYPE)
            if not isinstance(y_rest, np.ndarray) or len(np.atleast_1d(y_rest)) != x_rest.shape[0]:
                y_rest_stored = np.full((x_rest.shape[0],), float(np.ravel(y_rest_stored)[0]), dtype=STORAGE_DTYPE)
            rest_ok = np.isfinite(x_rest).all(axis=1) & np.isfinite(y_rest_stored.reshape(x_rest.shape[0], -1)).all(axis=1)
            if not bool(rest_ok.all()):
                evidence = min(evidence, int((~rest_ok).sum()))
                continue
            x_support = np.concatenate([box(j), x_rest], axis=0)
            y_rows = np.concatenate([y_rows_all[j], y_rest_stored.reshape(x_rest.shape[0], -1)], axis=0)
            return (x_support, y_rows, lit_sets[j]), evidence, j
        return None, evidence, None

    def sample_data(
            self, code: CodeType, n_constants: int = 0, n_support: int | None = None,
            support_prior: Callable | None = None, support_scale_prior: Callable | None = None,
            rng: np.random.Generator | None = None,
            x_settings: dict | None = None,
            law_columns: list[int] | None = None,
            regimes: tuple[tuple[int, float], ...] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        Sample support points and literals for an expression.

        Parameters
        ----------
        code : CodeType
            The compiled code for the expression.
        n_constants : int, optional
            The number of constants to sample.
        n_support : int or None, optional
            The number of support points to sample. If None, the number of support points will be sampled from the prior distribution.
        support_prior : Callable or None, optional
            The prior distribution for the support points. If None, the default support prior will be used.
        support_scale_prior : Callable or None, optional
            The prior distribution for the support scale. If None, the default support scale prior will be used.
        x_settings : dict or None, optional
            Columns recorded as round settings (:mod:`symbolic_data.recording`), rounded where x is drawn.
        law_columns : list of int or None, optional
            The columns the law reads (None = all). Settings outside them are rounded only in the accepted box.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            The support points, their images, and the literals.
        '''
        rng = rng if rng is not None else np.random.default_rng()
        expression_callable = self.simplipy_engine.code_to_lambda(code)
        sampler = self._support_for(regimes)
        if n_support is None:
            n_support = self.support_sampler.sample_n_support(rng=rng)

        # Domain-aware oversampling (v24, opt-in): a domain-restricted expression (log,
        # rootn, atanh, ...) rejects a WHOLE draw when any single row lands outside its
        # domain, so P(success/try) decays exponentially in n_support and ~45% of
        # domain-heavy instances fail even 512 tries (night-2 finding). With
        # `sample_strategy['support_oversampling_max'] = k_max > 1`, a failed try doubles
        # the per-try draw (one sampler call, so ONE scale-transform application -- the
        # per-instance support scale stays unified) and the first n_support in-domain
        # rows are kept: per-row conditioning on validity instead of all-rows-at-once.
        # The default (1) consumes the rng identically to the pre-v24 loop and is pinned
        # byte-identical by test. Only the allow_nan=False regime selects rows: when NaNs
        # are data (allow_nan=True), dropping rows would reshape the distribution.
        max_oversampling = int(self.sample_strategy.get('support_oversampling_max', 1))
        oversampling = 1
        min_invalid_rows = _NO_ROW_EVIDENCE

        # Try-batching (all-or-nothing regime, no per-call prior overrides): draw ALL
        # max_tries boxes' parameters and probe blocks at once, evaluate every probe in
        # ONE expression pass, and finish the first box IN ORDER whose probe and
        # remaining rows both validate. Tries are iid and the first-valid selection is
        # preserved, so this is distribution-identical to the sequential loop below;
        # only the rng call schedule differs. Falls through to the loop whenever the
        # sampler's shape cannot be block-drawn safely.
        if (not self.allow_nan and max_oversampling == 1
                and support_prior is None and support_scale_prior is None):
            n_probe = min(_VALIDITY_PROBE_ROWS, n_support)
            batch = sampler.sample_box_batch(
                int(self.sample_strategy['max_tries']), n_probe, n_support, rng, settings=x_settings,
                law_columns=law_columns)
            if batch is not None:
                probes, draw_rest, finish = batch
                accepted, evidence, _ = self._first_valid_box(
                    probes, draw_rest, expression_callable, n_constants, rng, finish=finish)
                if accepted is None:
                    error = NoValidSampleFoundError(
                        f"Failed to generate a valid expression after {self.sample_strategy['max_tries']} retries")
                    error.min_invalid_rows = None if evidence == _NO_ROW_EVIDENCE else int(evidence)
                    raise error
                x_support, y_rows, literals = accepted
                return x_support, y_rows.reshape(-1, 1), literals

        for _ in range(self.sample_strategy['max_tries']):
            literals = self.literal_prior(size=n_constants, rng=rng).astype(STORAGE_DTYPE)

            override_support_prior = SupportSampler.ensure_prior_callable(support_prior) if support_prior is not None else None
            override_support_scale = SupportSampler.ensure_prior_callable(support_scale_prior) if support_scale_prior is not None else None

            try:
                x_support = sampler.sample(
                    n_support=oversampling * n_support,
                    support_prior=override_support_prior,
                    support_scale_prior=override_support_scale,
                    rng=rng,
                    settings=x_settings,
                )
            except SupportSamplingError:
                continue

            # All-or-nothing fast reject (pure evaluation-order optimization): in the
            # whole-draw regime a single invalid row already decides the draw, so a small
            # row prefix is evaluated first and the full-box evaluation is skipped when
            # the prefix fails. Scalar/complex/odd-shaped results fall through to the
            # full path, which re-evaluates the prefix (deterministically identical), so
            # acceptance and every accepted sample stay bit-identical.
            if not self.allow_nan and max_oversampling == 1 and x_support.shape[0] > _VALIDITY_PROBE_ROWS:
                probe = x_support[:_VALIDITY_PROBE_ROWS]
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    y_probe = _call_expression(expression_callable, *probe.T, *literals)
                if (isinstance(y_probe, np.ndarray) and len(y_probe) == _VALIDITY_PROBE_ROWS
                        and not np.iscomplexobj(y_probe) and np.issubdtype(y_probe.dtype, np.number)):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=RuntimeWarning)
                        y_probe_stored = np.asarray(y_probe, dtype=STORAGE_DTYPE)
                    rows_ok = np.isfinite(probe).all(axis=1) & np.isfinite(y_probe_stored.reshape(_VALIDITY_PROBE_ROWS, -1)).all(axis=1)
                    if not bool(rows_ok.all()):
                        # Evidence is a lower bound here (only the probe was evaluated).
                        min_invalid_rows = min(min_invalid_rows, int((~rows_ok).sum()))
                        continue

            # f64 end to end: simplipy's evaluation contract is f64, the support points and
            # literals are f64, and the result is stored at that width. A value is rejected
            # only for being non-finite at the storage width -- never for exceeding the range
            # of a narrower format.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                y_evaluated = _call_expression(expression_callable, *x_support.T, *literals)

            if not isinstance(y_evaluated, np.ndarray):
                y_evaluated = np.full((x_support.shape[0], 1), y_evaluated, dtype=np.float64)

            if len(y_evaluated) == 1:
                # Repeat y to match the shape of x
                y_evaluated = np.repeat(y_evaluated, x_support.shape[0])

            # Complex (or any non-numeric) results are not supported
            if np.iscomplexobj(y_evaluated) or not (
                    np.issubdtype(y_evaluated.dtype, np.floating) or np.issubdtype(y_evaluated.dtype, np.integer)):
                continue

            y_support = np.asarray(y_evaluated, dtype=STORAGE_DTYPE)

            if not self.allow_nan:
                y_rows = y_support.reshape(x_support.shape[0], -1)
                valid = np.isfinite(x_support).all(axis=1) & np.isfinite(y_rows).all(axis=1)
                if int(valid.sum()) >= n_support:
                    keep = np.flatnonzero(valid)[:n_support]
                    x_support = x_support[keep]
                    y_support = y_rows[keep]
                    break
                # Evidence for the caller's retry policy: how far the BEST draw so far was
                # from a fully valid box (0 == a draw was one row short of acceptance).
                min_invalid_rows = min(min_invalid_rows, int((~valid).sum()))
                oversampling = min(oversampling * 2, max_oversampling)
                continue
            elif np.isnan(y_support).all():
                # Even if NaNs are allowed, if all support points are NaN, skip the expression
                continue

            # All checks passed, break the loop
            break
        else:
            error = NoValidSampleFoundError(f"Failed to generate a valid expression after {self.sample_strategy['max_tries']} retries")
            # The retry policy upstream (ProblemSource._realize_problem) reads this to
            # abort skeletons whose draws never come close to a fully valid box; None
            # when no draw produced row evidence (sampling/complex failures only).
            error.min_invalid_rows = None if min_invalid_rows == _NO_ROW_EVIDENCE else min_invalid_rows
            raise error

        return x_support, y_support.reshape(-1, 1), literals

    def sample(self, n_support: int | None = None, rng: np.random.Generator | None = None) -> dict:
        '''
        Sample a skeleton, support points, and literals.

        Parameters
        ----------
        n_support : int or None, optional
            The number of support points to sample. If None, the number of support points will be sampled from the prior distribution.

        Returns
        -------
        dict
            A dictionary containing the skeleton hash, code, constants, support points, and literals.
        '''
        rng = rng if rng is not None else np.random.default_rng()
        skeleton_hash, skeleton_code, skeleton_constants = self.sample_skeleton(rng=rng)
        x_support, y_support, literals = self.sample_data(skeleton_code, len(skeleton_constants), n_support, rng=rng,
                                                          regimes=self.skeleton_regimes(skeleton_hash))
        approximation = self.skeleton_approximation(skeleton_hash)
        if approximation is not None:
            self.check_realized(GeneratedEntry(skeleton=tuple(skeleton_hash), code=skeleton_code,
                                               constants=list(skeleton_constants), variables=list(self.variables),
                                               approximation=approximation), x_support, y_support)

        return {
            'skeleton_hash': skeleton_hash,
            'skeleton_code': skeleton_code,
            'skeleton_constants': skeleton_constants,
            'x_support': x_support,
            'y_support': y_support,
            'literals': literals
        }

    def create(self, size: int, verbose: bool = False, rng: np.random.Generator | None = None) -> None:
        '''
        Create a pool of skeletons of a given size.

        Parameters
        ----------
        size : int
            The number of skeletons to create.
        verbose : bool, optional
            Whether to display a progress bar.
        '''
        rng = rng if rng is not None else np.random.default_rng()
        n_skipped = 0
        n_created = len(self.skeletons)

        pbar = tqdm(total=size, desc="Generating skeletons", disable=not verbose, smoothing=0.0)

        while n_created < size:
            try:
                skeleton, code, constants = self.sample_skeleton(new=True, rng=rng)
            except NoValidSampleFoundError:
                n_skipped += 1
                pbar.set_postfix_str(f"Skipped: {n_skipped:,}")
                continue

            if not self.simplipy_engine.is_valid(skeleton):
                raise ValueError(f"Invalid skeleton: {skeleton}")

            if not isinstance(skeleton, tuple):
                skeleton = tuple(skeleton)
            regimes = self.skeleton_regimes(skeleton)
            approximation = self.skeleton_approximation(skeleton)
            self.skeletons.add(skeleton)
            self.skeleton_codes[skeleton] = (code, constants)
            if regimes:
                self.__dict__.setdefault("stored_regimes", {})[skeleton] = regimes
            if approximation is not None:
                self.__dict__.setdefault("stored_approximations", {})[skeleton] = approximation
            n_created += 1

            pbar.update(1)
            pbar.set_postfix_str(f"Skipped: {n_skipped:,}")

            if n_created >= size:
                break

    # --- Catalog interface (sampled by ProblemSource) -----------------------------------------
    def iter_entries(self, rng: np.random.Generator, *, method: str = "iterate", size: int | None = None) -> Iterator[GeneratedEntry]:
        """Yield generated skeletons.

        ``method="iterate"`` (the DEFAULT, matching :meth:`Catalog.iter_entries`; BOUNDED):
        ``size`` is ``None`` -> iterate the existing fixed skeleton set ONCE (each skeleton once, e.g. a
        frozen validation pool), so ``list(...)`` terminates at ``len(skeletons)``; ``size=N`` ->
        generate a finite pool of ``N`` distinct skeletons and iterate it. On an OPEN catalog with
        NEITHER a fixed skeleton set NOR a ``size``, "iterate" is undefined (there is nothing bounded to
        yield) -> a clear ``ValueError`` instead of a silent unbounded stream a caller might ``list()``.

        ``method="procedural"`` (UNBOUNDED training stream; must be requested explicitly):
        ``size`` is ``None`` -> a fresh skeleton each draw (an EMPTY catalog) or the existing set sampled
        WITH REPLACEMENT (a pre-loaded one); ``size=N`` -> a finite pool. This is what
        :class:`ProblemSource` passes in generate mode; a direct ``list()`` of it never terminates.
        """
        if method == "procedural" and size is None:
            # Explicit unbounded stream (generate-mode streaming). Never the default, so a naive
            # `list(catalog.iter_entries(rng))` no longer hangs -- it takes the bounded path below.
            while True:
                try:
                    skeleton, code, constants = self.sample_skeleton(new=False, decontaminate=self.decontaminate, rng=rng)
                except NoValidSampleFoundError:
                    continue
                yield GeneratedEntry(skeleton=tuple(skeleton), code=code, constants=list(constants),
                                     variables=list(self.variables), regimes=self.skeleton_regimes(skeleton),
                                     approximation=self.skeleton_approximation(skeleton))
            return
        # Bounded paths: an explicit `size` generates a finite pool; otherwise iterate the fixed set.
        if size is not None:
            self.create(int(size), rng=rng)
        elif not self.skeletons:
            raise ValueError(
                "iter_entries(method='iterate') on an open generative catalog with no fixed skeleton "
                "set is unbounded and cannot be materialized: pass size=N to generate a finite pool, "
                "or method='procedural' for an explicit unbounded training stream."
            )
        if not self.skeleton_codes:
            self.skeleton_codes = self.compile_codes()
        for skeleton in sorted(self.skeletons):
            code, constants = self.skeleton_codes[skeleton]
            yield GeneratedEntry(skeleton=tuple(skeleton), code=code, constants=list(constants), variables=list(self.variables),
                                 regimes=getattr(self, "stored_regimes", {}).get(tuple(skeleton), ()),
                                 approximation=getattr(self, "stored_approximations", {}).get(tuple(skeleton)))

    def realize(self, entry: GeneratedEntry, n_points: int, rng: np.random.Generator, *, engine: Any = None, layout: str = "random",
                x_settings: dict | None = None) -> RealizedExpression:
        """Realize one generated skeleton into support data (its intrinsic support + literal sampling).

        ``engine``/``layout`` are ignored: a generative catalog carries its own engine and support
        sampler. ``x_settings``: columns recorded as round settings, rounded where x is drawn so the
        law is evaluated at the rounded values (:mod:`symbolic_data.recording`). Raises
        :class:`NoValidSampleFoundError` (retryable) when no valid support is found.
        """
        law_columns = self._law_columns(entry, x_settings)
        x_all, y_all, literals = self.sample_data(entry.code, len(entry.constants), n_support=n_points, rng=rng,
                                                  x_settings=x_settings, law_columns=law_columns,
                                                  regimes=getattr(entry, "regimes", ()))
        if x_all.size == 0 or y_all.size == 0:
            raise NoValidSampleFoundError("empty support sample")
        if getattr(entry, "approximation", None) is not None:
            self.check_realized(entry, x_all, y_all)
        return self._realized(entry, x_all, y_all, literals)

    def _support_for(self, regimes: tuple[tuple[int, float], ...]) -> SupportSampler:
        """The support sampler for an entry with these regimes: the catalog's own when there are none (every draw as
        before), else a copy whose regime columns take their box endpoints from :class:`_RegimeEndpoints`. A regime
        needs a box prior: a ``sampler`` over ``uniform``/``uniform_real`` with ``low``/``high`` endpoints, independent
        dimensions and no transforms (a transform would move the values out of the regime); anything else raises."""
        if not regimes:
            return self.support_sampler
        base = self.support_sampler
        prior = base.support_prior
        keywords = prior.keywords if isinstance(prior, functools.partial) and prior.func is sampler_dist else {}
        if (keywords.get("base_dist_name") not in ("uniform", "uniform_real")
                or set(keywords.get("param_samplers") or ()) != {"low", "high"} or not base.independent_dimensions
                or base.scale_transform is not None or base._post_scale_transforms):
            raise ValueError("an entry with regimes needs a box support prior: a 'sampler' over uniform or uniform_real "
                             "with low/high endpoints, independent dimensions and no transforms")
        params = {name: _RegimeEndpoints(fn, tuple(regimes), base.n_variables)
                  for name, fn in keywords["param_samplers"].items()}
        sampler = copy.copy(base)
        sampler.support_prior = functools.partial(sampler_dist, **{**keywords, "param_samplers": params})
        return sampler

    @staticmethod
    def _law_columns(entry: GeneratedEntry, x_settings: dict | None) -> list[int] | None:
        """The columns the law reads, when there are settings (settings it does not read are rounded only in the
        accepted box); None otherwise."""
        if not x_settings:
            return None
        in_law = set(entry.skeleton)
        return [k for k, name in enumerate(entry.variables) if name in in_law]

    @staticmethod
    def _realized(entry: GeneratedEntry, x_all: np.ndarray, y_all: np.ndarray,
                  literals: np.ndarray) -> RealizedExpression:
        expression, complexity = _gt_metadata(entry.skeleton, literals)
        return RealizedExpression(
            x=x_all, y=y_all,
            skeleton=tuple(entry.skeleton), expression=expression,
            constants=list(np.asarray(literals, dtype=np.float64).ravel().tolist()),
            variables=list(entry.variables), complexity=complexity, eq_id=None,
        )

    def realize_trials(self, entry: GeneratedEntry, n_points: int | None, rng: np.random.Generator, *, trials: int,
                       engine: Any = None, layout: str = "random",
                       x_settings: dict | None = None) -> tuple[RealizedExpression | None, int]:
        """Up to ``trials`` attempts at :meth:`realize`, drawn together: in distribution the same as calling
        :meth:`realize` once per attempt and stopping at the first that succeeds, in fewer calls.

        Each attempt (trial) draws a support size and ``max_tries`` boxes, as one :meth:`realize` call does. Here the
        support sizes of all ``trials`` are drawn first. Then, for each run of consecutive trials with the same probe
        size (``min(32, n)``; a recorded setting's grid comes from the probe rows), every box of the run is drawn in
        one :meth:`SupportSampler.sample_box_batch` call, every box's literals in one draw and every probe block in
        one expression pass, and the first valid box in trial-then-box order is accepted, as the sequential loop
        would. Draws are iid across trials and boxes, so only the order of the random numbers changes (and with it
        the problems a given seed yields); draws after the accepted box are discarded unused.

        Returns ``(realized, trials_used)``: ``trials_used`` counts the trials up to and including the accepted box's,
        or is ``trials`` when no box is valid (``realized`` is then None). Falls back to one :meth:`realize` per trial
        when the batched path does not apply (``allow_nan``, support oversampling, or a sampler that cannot
        block-draw). ``engine``/``layout`` are ignored, as in :meth:`realize`.
        """
        if trials <= 0:
            return None, 0
        if self.allow_nan or int(self.sample_strategy.get('support_oversampling_max', 1)) != 1:
            return super().realize_trials(entry, n_points, rng, trials=trials, x_settings=x_settings)
        law_columns = self._law_columns(entry, x_settings)
        if n_points is None:
            sizes = self.support_sampler.sample_n_supports(trials, rng)
        else:
            sizes = [int(n_points)] * trials
        boxes = int(self.sample_strategy['max_tries'])
        expression_callable = self.simplipy_engine.code_to_lambda(entry.code)
        n_constants = len(entry.constants)
        start = 0
        while start < trials:
            n_probe = min(_VALIDITY_PROBE_ROWS, sizes[start])
            end = start + 1
            while end < trials and min(_VALIDITY_PROBE_ROWS, sizes[end]) == n_probe:
                end += 1
            totals = np.repeat(np.asarray(sizes[start:end], dtype=np.int64), boxes)
            batch = self._support_for(getattr(entry, "regimes", ())).sample_box_batch(
                boxes * (end - start), n_probe, totals, rng, settings=x_settings, law_columns=law_columns)
            if batch is None:
                # The sampler cannot block-draw (its configuration decides, before any draw): the remaining trials
                # one at a time, each with its support size already drawn.
                for t in range(start, trials):
                    try:
                        return self.realize(entry, sizes[t], rng, x_settings=x_settings), t + 1
                    except NoValidSampleFoundError:
                        continue
                return None, trials
            probes, draw_rest, finish = batch
            accepted, _, j = self._first_valid_box(
                probes, draw_rest, expression_callable, n_constants, rng, finish=finish, boxes_per_trial=boxes)
            if accepted is not None:
                used = start + j // boxes + 1
                x_all, y_rows, literals = accepted
                y_all = y_rows.reshape(-1, 1)
                if x_all.size == 0 or y_all.size == 0:
                    return None, used
                if getattr(entry, "approximation", None) is not None:
                    self.check_realized(entry, x_all, y_all)
                return self._realized(entry, x_all, y_all, literals), used
            start = end
        return None, trials

    def evaluate(self, entry: GeneratedEntry, x: np.ndarray, constants: Sequence[float]) -> np.ndarray | None:
        """The entry's law at the rows of ``x`` with its realized ``constants``: ``(n,)`` float64, or None when a
        value is not finite (used to evaluate a law again at x moved by a Berkson error)."""
        x = np.asarray(x, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            y = _call_expression(self.simplipy_engine.code_to_lambda(entry.code), *x.T, *constants)
        if np.iscomplexobj(y) or not np.issubdtype(np.asarray(y).dtype, np.number):
            return None
        y = np.broadcast_to(np.asarray(y, dtype=np.float64).reshape(-1), (x.shape[0],)).copy()
        return y if bool(np.isfinite(y).all()) else None

    def split(self, train_size: float, random_state: int | None = None) -> tuple["LampleChartonCatalog", "LampleChartonCatalog"]:
        """
        Split the catalog into two disjoint pools randomly.

        Parameters
        ----------
        train_size : float
            The size of the first pool as a fraction of the original pool size.
        random_state : int or None, optional
            The random state to use for splitting.

        Returns
        -------
        tuple[LampleChartonCatalog, LampleChartonCatalog]
            The two disjoint catalogs. Fresh skeletons drawn from either meet the length tests of this catalog
            (``sample_strategy.max_length`` and ``length_test``); each counts its own redraws.
        """
        train_keys, test_keys = train_test_split(list(self.skeletons), train_size=train_size, random_state=random_state)
        train_set, test_set = set(train_keys), set(test_keys)   # O(1) membership below (was O(n) -> O(n^2) split)

        train_pool = LampleChartonCatalog.from_dict(
            train_set,
            simplipy_engine=self.simplipy_engine,
            sample_strategy=self.sample_strategy,
            literal_prior=self.literal_prior,
            skeleton_codes={k: v for k, v in self.skeleton_codes.items() if k in train_set},
            variables=self.variables,
            support_sampler_config=deepcopy(self.support_sampler_config),
            operator_weights=self.operator_weights,
            operator_profiles=self.operator_profiles,
            n_unique_variables_prior=self.n_unique_variables_prior,
            operator_families=self.operator_families,
            unary_mass=self.unary_mass,
            nesting_decay=self.nesting_decay,
            nesting_transparent=self.nesting_transparent,
            alternation_decay=self.alternation_decay,
            family_affinity=self.family_affinity,
            holdout_pools=self.holdout_pools,
            holdout_family=self.holdout_family,
            allow_nan=self.allow_nan)
        test_pool = LampleChartonCatalog.from_dict(
            test_set,
            simplipy_engine=self.simplipy_engine,
            sample_strategy=self.sample_strategy,
            literal_prior=self.literal_prior,
            skeleton_codes={k: v for k, v in self.skeleton_codes.items() if k in test_set},
            variables=self.variables,
            support_sampler_config=deepcopy(self.support_sampler_config),
            operator_weights=self.operator_weights,
            operator_profiles=self.operator_profiles,
            n_unique_variables_prior=self.n_unique_variables_prior,
            operator_families=self.operator_families,
            unary_mass=self.unary_mass,
            nesting_decay=self.nesting_decay,
            nesting_transparent=self.nesting_transparent,
            alternation_decay=self.alternation_decay,
            family_affinity=self.family_affinity,
            holdout_pools=self.holdout_pools,
            holdout_family=self.holdout_family,
            allow_nan=self.allow_nan)
        train_pool.length_test = test_pool.length_test = self.length_test

        return train_pool, test_pool

    def __len__(self) -> int:
        '''
        Get the number of skeletons in the pool.

        Returns
        -------
        int
            The number of skeletons in the pool.
        '''
        return len(self.skeletons)


# Registry of generative catalog types (a mapping catalog spec selects one via its ``type`` key).
_GENERATIVE_CATALOGS: dict[str, type[GenerativeCatalog]] = {
    "lample_charton": LampleChartonCatalog,
}


def register_generative_catalog(name: str, cls: type[GenerativeCatalog]) -> None:
    """Register a custom :class:`GenerativeCatalog` under ``type: <name>`` so it can be built by config."""
    _GENERATIVE_CATALOGS[name] = cls


def is_open_generative_ref(spec: "str | Mapping[str, Any] | Catalog") -> bool:
    """True iff ``spec`` (a STRING ref / mapping) builds an OPEN generative catalog -- one that
    generates on the fly with NO fixed skeleton set.

    A generative spec carrying inline ``skeletons:`` is FROZEN (a fixed set), so it is NOT open: a
    consumer iterates it as a bounded set (each skeleton once), not as an unbounded stream. Declarative
    refs and ``.npz`` frozen catalogs are never open. Used by :class:`~symbolic_data.source.ProblemSource`
    to infer ``generate`` (unbounded) vs ``set`` (bounded) mode for a string catalog ref.
    """
    if isinstance(spec, Mapping):
        return spec.get("type") in _GENERATIVE_CATALOGS and not spec.get("skeletons")
    if isinstance(spec, Catalog):
        return False
    import yaml
    from symbolic_data.resolver import resolve
    try:
        artifact = resolve(spec)
        if artifact.path.endswith(".npz"):
            return False
        with open(artifact.path, encoding="utf-8") as handle:
            head = yaml.safe_load(handle)
    except Exception:  # noqa: BLE001 - unresolvable / non-yaml -> treat as not-open
        return False
    return isinstance(head, Mapping) and head.get("type") in _GENERATIVE_CATALOGS and not head.get("skeletons")


HOLDOUT_FILE_KEYS = ("holdout_pools", "holdout_cache")


def read_holdout_file(path: str, base_dir: str | None = None,
                      holdout_cache: str | None = None) -> tuple[list[Any], str | None]:
    '''
    Read a holdout file: a catalog's holdout pools, and optionally their cache directory, kept in a file of their
    own, so that a shared catalog config can name them without listing them (catalog key ``holdout_pools`` as a
    string).

    The file is a YAML mapping with the key ``holdout_pools`` (a list, as the catalog key takes it) and, optionally,
    ``holdout_cache`` (a directory, as the catalog key takes it). A relative ``path`` is resolved against
    ``base_dir``; :meth:`LampleChartonCatalog.from_config` passes the config file's directory. Inside the file, a
    pool written as a relative path (``./`` or ``../``) and a relative ``holdout_cache`` are resolved against the
    file's own directory.

    Parameters
    ----------
    path : str
        The holdout file (``.yaml`` or ``.yml``).
    base_dir : str or None, optional
        The directory a relative ``path`` is resolved against; the working directory when None.
    holdout_cache : str or None, optional
        The catalog config's own ``holdout_cache``. If the file names a cache too, both must name the same
        directory.

    Returns
    -------
    tuple[list, str or None]
        The pools and the cache directory.

    Raises
    ------
    FileNotFoundError
        If the file does not exist: a catalog that names a holdout does not build without it.
    ValueError
        If ``path`` is not a YAML file name; the file is not a mapping with a list under ``holdout_pools``, or
        has another key; or its cache differs from the config's.
    '''
    resolved = substitute_root_path(path)
    if not os.path.isabs(resolved):
        resolved = os.path.join(base_dir if base_dir is not None else os.getcwd(), resolved)
    resolved = os.path.normpath(resolved)
    if not resolved.endswith((".yaml", ".yml")):
        raise ValueError(f"a string holdout_pools names a holdout file (.yaml or .yml), not {path!r}; "
                         "write pools as a list")
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"holdout file {resolved} not found (holdout_pools: {path!r}); "
                                "the catalog does not build without its holdout")
    with open(resolved, encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, Mapping) or not isinstance(content.get("holdout_pools"), list):
        raise ValueError(f"holdout file {resolved} must be a mapping with a list under 'holdout_pools'")
    unknown = sorted(set(content) - set(HOLDOUT_FILE_KEYS))
    if unknown:
        raise ValueError(f"holdout file {resolved} has unknown keys {unknown}; it takes {list(HOLDOUT_FILE_KEYS)}")
    here = os.path.dirname(resolved)
    pools = [os.path.normpath(os.path.join(here, pool)) if isinstance(pool, str) and pool.startswith(("./", "../"))
             else pool for pool in content["holdout_pools"]]
    file_cache = content.get("holdout_cache")
    if file_cache is not None:
        file_cache = os.path.normpath(os.path.join(here, substitute_root_path(str(file_cache))))
        if holdout_cache is not None and os.path.abspath(substitute_root_path(holdout_cache)) != file_cache:
            raise ValueError(f"holdout file {resolved} names the cache {file_cache}, and the catalog config "
                             f"names {holdout_cache!r}; name it in one place")
        holdout_cache = file_cache
    return pools, holdout_cache


def build_catalog(spec: "str | Mapping[str, Any] | Catalog") -> Catalog:
    """Build the :class:`~symbolic_data.catalog.Catalog` a ``ProblemSource`` samples from.

    - a :class:`Catalog` instance -> returned as-is;
    - a mapping with a ``type`` key -> the registered :class:`GenerativeCatalog` built from it;
    - a string / path / ``name[@version]`` -> RESOLVED (local path or HF manifest), then dispatched on
      content: a generative spec (a ``type:`` yaml, optionally with inline frozen ``skeletons:``) builds
      the registered :class:`GenerativeCatalog`; anything else is a declarative
      :class:`~symbolic_data.catalog.ProblemCatalog`.
    """
    if isinstance(spec, Catalog):
        return spec
    if isinstance(spec, Mapping):
        cfg = dict(spec)
        ctype = cfg.pop("type", None)
        if ctype is None:
            raise ValueError("a mapping catalog spec must declare a 'type' (e.g. {'type': 'lample_charton', ...})")
        if ctype not in _GENERATIVE_CATALOGS:
            raise ValueError(f"unknown generative catalog type {ctype!r}; known: {sorted(_GENERATIVE_CATALOGS)}")
        return _GENERATIVE_CATALOGS[ctype].from_config(cfg)

    # string / path / name[@version]: resolve once, then peek the content to choose the catalog type.
    import yaml
    from symbolic_data.resolver import resolve
    artifact = resolve(spec)
    if not artifact.path.endswith(".npz"):
        try:
            with open(artifact.path, encoding="utf-8") as handle:
                head = yaml.safe_load(handle)
        except Exception:  # noqa: BLE001 - a non-yaml artifact is simply not a generative spec
            head = None
        if isinstance(head, Mapping) and head.get("type") in _GENERATIVE_CATALOGS:
            return _GENERATIVE_CATALOGS[head["type"]].from_config(artifact.path)
    return ProblemCatalog.load(spec)
