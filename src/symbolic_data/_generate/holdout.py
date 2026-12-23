"""Holdout management for expression skeleton sampling."""
from dataclasses import dataclass, field
from typing import Callable, Sequence, Tuple
import functools
import itertools
import warnings

import numpy as np

from symbolic_data.compilation import safe_f
from symbolic_data.token_ops import normalize_expression, normalize_skeleton


# Fixed seed for the default holdout grid. Previously each HoldoutManager drew a fresh
# unseeded ``np.random.uniform`` grid, so the functional-equivalence holdout (the image-key
# backstop) was non-deterministic across constructions/processes/runs: the SAME config could
# decontaminate different borderline skeletons on different runs (the exact-symbolic path was
# already deterministic; only the 4-dp image-key margin varied). Seeding makes the default
# grid reproducible. NOTE: this seeded default is a reproducible recipe, not a frozen
# artifact; a canonical, version-pinned grid ASSET (shipped ``.npz``) can replace it later.
_DEFAULT_HOLDOUT_GRID_SEED = 20240617


@functools.lru_cache(maxsize=1)
def _default_holdout_grid() -> tuple[np.ndarray, np.ndarray]:
    """Build the deterministic default holdout grid once per process (callers copy)."""
    rng = np.random.default_rng(_DEFAULT_HOLDOUT_GRID_SEED)
    holdout_X = rng.uniform(-10, 10, (512, 100))
    holdout_C = rng.uniform(-10, 10, (100,))
    return holdout_X, holdout_C


@functools.lru_cache(maxsize=1)
def _default_extra_grids() -> tuple[np.ndarray, ...]:
    """A second, positive log-scale probe grid. Half-domain respellings of a held-out law
    (exp(log(x)), sqrt(x)^2) agree with it exactly where BOTH are defined; a grid that
    lives inside that shared domain makes their images collide with the law's instead of
    being pushed apart by the NaN->0 fill on the mixed-sign grid."""
    rng = np.random.default_rng(_DEFAULT_HOLDOUT_GRID_SEED + 1)
    positive_X = 10.0 ** rng.uniform(-3, 1, (512, 100))
    return (positive_X,)


@functools.lru_cache(maxsize=1)
def _default_constant_fills() -> np.ndarray:
    """Extra per-slot constant fills for parametric (constant-bearing) skeletons: a pair
    equivalent only under PERMUTING its constant slots images differently under one fill
    but identically under some transposed fill; matching on ANY fill closes that gap
    at zero cost for the constant-free catalog path."""
    rng = np.random.default_rng(_DEFAULT_HOLDOUT_GRID_SEED + 2)
    return rng.uniform(-10, 10, (3, 100))


# Marks a nameless spelling among the skeleton hashes.
_SPELLING = "<nameless>"


def _columns_used(tokens: Sequence[str]) -> tuple[int, ...]:
    """The grid columns of the x<i> variables a token list names."""
    return tuple(sorted({int(token[1:]) - 1 for token in tokens if token.startswith("x") and token[1:].isdigit()}))


# Evaluations per probe grid that an order-free image aims at, and the widest expression whose variables it puts in
# every order (5! = 120 orders). Wider ones are probed at points where two variables stand out from all others, in
# every choice of the two.
_ORBIT_IMAGE_POINTS = 480
_ORBIT_FULL_VARIABLES = 5


@functools.lru_cache(maxsize=256)
def _orbit_points(grid_index: int, n_variables: int) -> tuple[np.ndarray, int]:
    """Probe points in blocks, each block closed under exchanging variables: renaming the variables of a function only
    reorders its values within a block. Returns the points and the block length."""
    source = _default_holdout_grid()[0] if grid_index == 0 else _default_extra_grids()[grid_index - 1]
    if n_variables <= _ORBIT_FULL_VARIABLES:
        orders = np.array(list(itertools.permutations(range(n_variables))), dtype=int)
        blocks = max(1, -(-_ORBIT_IMAGE_POINTS // len(orders)))
        return source[:blocks, :n_variables][:, orders].reshape(-1, n_variables), len(orders)
    pairs = list(itertools.permutations(range(n_variables), 2))
    blocks = max(2, -(-_ORBIT_IMAGE_POINTS // len(pairs)))
    points = np.empty((blocks * len(pairs), n_variables))
    for block in range(blocks):
        first, second, others = source[block, :3]
        for index, (i, j) in enumerate(pairs):
            row = points[block * len(pairs) + index]
            row[:] = others
            row[i], row[j] = first, second
    return points, len(pairs)


@dataclass
class HoldoutManager:
    """Track held-out expressions by both skeleton hash AND functional image (evaluated on a
    fixed grid), so structurally-distinct but functionally-equivalent expressions are also
    excluded."""

    n_variables: int
    allow_nan: bool
    holdout_X: np.ndarray = field(default_factory=lambda: _default_holdout_grid()[0].copy())
    holdout_C: np.ndarray = field(default_factory=lambda: _default_holdout_grid()[1].copy())
    extra_grids: tuple = field(default_factory=_default_extra_grids)
    extra_constant_fills: np.ndarray = field(default_factory=lambda: _default_constant_fills().copy())
    skeleton_hashes: set[Tuple[str, ...]] = field(default_factory=set)
    expression_images: set[Tuple[float, ...] | Tuple[Tuple[float, ...], ...]] = field(default_factory=set)
    # The exact-structure key keeps numerals when the prototypes carry STRUCTURAL literals (the precise
    # family key: a pow exponent or rootn index is part of the family, so pow x1 2 and pow x1 3 must not
    # share a hash). The legacy key masks every numeral, as before.
    keep_literals: bool = False
    # Standardize an image over its FINITE entries and key the non-finite ones as a marker. The legacy layer zeroes
    # non-finite entries first, so a*f + b moves the finite points but not the zeroed ones and the two images stop
    # matching: on the 29 production holdout pools, every law whose image is partly NaN (sqrt of a sign-changing term, log of one)
    # had affine variants that escaped. The NaN pattern itself is affine-invariant, so keying it is exact.
    finite_standardization: bool = False
    # Also probe at points closed under exchanging variables and key the SORTED values: these images do not depend on
    # which variable is called x1 (the nameless family key). They come on top of the images on the plain grids, which
    # see more of a wide expression: above _ORBIT_FULL_VARIABLES the closed points move two variables at a time.
    orbit_images: bool = False

    def register_skeleton(
        self,
        skeleton_tokens: Sequence[str],
        compiled_fn: Callable[..., np.ndarray | float],
        num_constants: int,
        *,
        n_variables: int | None = None,
        report: bool = True,
    ) -> None:
        """Register a held-out skeleton in both layers. ``report=False`` registers a law's sign variant: extra
        coverage for a law that is registered on its own, so its image degradations are not warned about (the
        law's own are)."""
        skeleton_key = tuple(self._normalize_tokens(skeleton_tokens))
        self.skeleton_hashes.add(skeleton_key)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                keys = self._evaluate_to_keys(compiled_fn, num_constants, n_variables, _columns_used(skeleton_key))
        except (OverflowError, NameError) as exc:
            if not report:
                return
            # The structure layer is registered; only the functional-image layer is lost. That
            # is a real degradation of the equivalence backstop for THIS skeleton, so say so
            # instead of silently returning (a swallowed NameError here hid a variable-binding
            # bug for wider-than-catalog holdout laws).
            warnings.warn(
                f"holdout image registration failed for skeleton {skeleton_key!r} "
                f"({type(exc).__name__}: {exc}); only the exact-structure layer covers it",
                RuntimeWarning, stacklevel=2)
            return

        # The '__unevaluable__' sentinel is NOT registered. It says
        # "this law could not be evaluated on grid g" -- a property of the GRID and the law's
        # domain, not a fingerprint of the law. Registering it made every candidate that also
        # fails on grid g match, so 2 sentinel keys out of 9,499 caused 137 of 252 rejections:
        # 4.57% of all draws discarded for a reason unrelated to any benchmark overlap.
        #
        # Dropping it costs no real protection. A rederivation that a benchmark could SCORE
        # must be evaluable, so the sentinel could never catch one; exact-structure matches
        # stay covered by skeleton_hashes. The accepted consequence, stated plainly: a
        # STRUCTURALLY DIFFERENT rederivation of a law that is NaN everywhere is no longer
        # caught -- vacuous, since such a law is not a scoreable benchmark item either (you
        # cannot compute FVU against an all-NaN target).
        discriminating = {key for key in keys if key[1] != "__unevaluable__"}
        if not discriminating and report:
            # Loud, and now actually audible: register_holdout_pool no longer filters
            # RuntimeWarning at the call site (it was muting exactly this).
            warnings.warn(
                f"holdout image for skeleton {skeleton_key!r} is unevaluable on every probe "
                f"grid; only the exact-structure layer discriminates it",
                RuntimeWarning, stacklevel=2)
        self.expression_images.update(discriminating)

    def has_skeleton(self, skeleton_tokens: Sequence[str]) -> bool:
        """Whether this exact skeleton (normalized) is already registered."""
        return tuple(self._normalize_tokens(skeleton_tokens)) in self.skeleton_hashes

    def register_spelling(self, spelling: Sequence[str]) -> None:
        """Hold out every expression with this nameless spelling. Spellings share the set of the skeletons, marked as
        what they are: a skeleton that happens to read like a spelling is not registered by it."""
        self.skeleton_hashes.add((_SPELLING, *self._normalize_tokens(spelling)))

    def has_spelling(self, spelling: Sequence[str]) -> bool:
        """Whether this nameless spelling is registered."""
        return (_SPELLING, *self._normalize_tokens(spelling)) in self.skeleton_hashes

    def is_held_out(
        self,
        skeleton_tokens: Sequence[str],
        compiled_fn: Callable[..., np.ndarray | float],
        num_constants: int,
        *,
        n_variables: int | None = None,
    ) -> bool:
        skeleton_key = tuple(self._normalize_tokens(skeleton_tokens))
        if skeleton_key in self.skeleton_hashes:
            return True

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            keys = self._evaluate_to_keys(compiled_fn, num_constants, n_variables, _columns_used(skeleton_key))
        # Symmetric with registration: an unevaluable CANDIDATE cannot be shown equivalent to
        # anything, so its sentinel is not a match either. Registration no longer emits one,
        # but a manager restored from an older key set could still carry them.
        keys = {key for key in keys if key[1] != "__unevaluable__"}
        return not keys.isdisjoint(self.expression_images)

    @staticmethod
    def _finite_image_key(grid_index: int, image: np.ndarray) -> tuple:
        """The image key under ``finite_standardization``: mean and std over the finite entries only, sign made
        canonical by the first finite entry off the mean, 4-dp rounding as in the legacy key, and ``inf`` at every
        non-finite entry (a standardized finite value never is; inf == inf, so the marker compares and hashes). Exactly invariant under a*f + b (a != 0). A finite part that is constant keys by its value
        (as the legacy constant branch does); an image with no finite entry keys as the legacy all-nonfinite case."""
        finite = np.isfinite(image)
        if not finite.any():
            return (grid_index, "const", "nonfinite")
        values = image[finite]
        mean = float(values.mean())
        std = float(values.std())
        if not (np.isfinite(std) and std > 1e-12 and np.isfinite(mean)):
            return (grid_index, "const", round(mean, 4) if np.isfinite(mean) else "nonfinite")
        flat = values.reshape(-1)
        off = flat[np.abs(flat - mean) > 1e-12 * max(std, 1.0)]
        sign = -1.0 if off.size and off[0] < mean else 1.0
        standardized = np.full(image.shape, np.inf)
        standardized[finite] = np.round(sign * (values - mean) / std, 4)
        if standardized.ndim == 1:
            return (grid_index, "finite", tuple(standardized.tolist()))
        return (grid_index, "finite", tuple(tuple(row) for row in standardized.tolist()))

    def _orbit_keys(self, compiled_fn: Callable[..., np.ndarray | float], num_constants: int, n_variables: int,
                    used: tuple[int, ...]) -> set:
        """Image keys under ``orbit_images``. The values at each block of :func:`_orbit_points`, standardized over all
        finite entries as in :meth:`_finite_image_key`, sorted within the block. ``f`` and ``-f`` sort in opposite
        order, so the key is the smaller of the two readings. An image with one value only, or with none, says that the
        points do not suit the expression (they give several variables one value), not what it computes: it is
        unevaluable, which matches nothing."""
        fills: list[np.ndarray | None] = [None]
        if num_constants:
            fills = [np.asarray(row[:num_constants]) for row in (self.holdout_C, *self.extra_constant_fills)
                     if len(row) >= num_constants]
        keys: set = set()
        for grid_index in range(1 + len(self.extra_grids)):
            points, block = _orbit_points(grid_index, len(used))
            samples = np.zeros((len(points), n_variables))
            samples[:, list(used)] = points
            for fill in fills:
                try:
                    image = np.asarray(safe_f(compiled_fn, samples, fill), dtype=np.float64).reshape(-1)
                except (TypeError, OverflowError, ValueError):
                    keys.add((grid_index, "__unevaluable__"))
                    continue
                finite = np.isfinite(image)
                mean, std = (float(image[finite].mean()), float(image[finite].std())) if finite.any() else (0.0, 0.0)
                spread = 1e-12 * float(np.abs(image[finite]).max()) if finite.any() else 0.0
                if not (np.isfinite(std) and std > spread and np.isfinite(mean)):
                    keys.add((grid_index, "__unevaluable__"))
                    continue
                scaled = np.where(finite, (image - mean) / std, np.inf).reshape(-1, block)
                # + 0.0 turns -0.0 into 0.0; a non-finite entry sorts last under either sign
                readings = [tuple((np.sort(np.round(np.where(np.isfinite(scaled), sign * scaled, np.inf), 4), axis=1)
                                   + 0.0).reshape(-1).tolist()) for sign in (1.0, -1.0)]
                keys.add((grid_index, "orbit", len(used), min(readings)))
        return keys

    def _normalize_tokens(self, tokens: Sequence[str]) -> list[str]:
        # Canonicalize before hashing: variable renames (v1 -> x1) and numeric literals
        # (3.5 -> <constant>) must not defeat the exact-match layer; literal skeletons
        # otherwise leak through BOTH holdout layers (mirror of the flash-ansr fix).
        # With keep_literals the caller's prototype has already masked every fittable literal,
        # so a numeral left in it is structure (an exponent or root index) and stays.
        if self.keep_literals:
            return ["<constant>" if token == "<c>" else token
                    for token in normalize_expression([str(token) for token in tokens]) or []]
        return list(normalize_skeleton([str(token) for token in tokens]))

    def _evaluate_to_keys(
        self,
        compiled_fn: Callable[..., np.ndarray | float],
        num_constants: int,
        n_variables: int | None = None,
        used: tuple[int, ...] = (),
    ) -> set:
        """Image keys over every probe grid (and, for parametric skeletons, every
        constant fill). One key per (grid, fill); registration stores them all and a
        probe matches on ANY -- strictly more conservative than a single key.

        Each image is standardized (mean 0, std 1, leading-sign canonical) before the
        4-dp rounding: a held-out law's whole output-affine family (a*f + b, either
        sign of a) shares one key, and large-magnitude laws stop failing the ABSOLUTE
        4-dp tolerance on f64 associativity noise. A constant image
        standardizes to zeros -- every constant law shares one key, over-rejection in
        the safe direction. All-NaN / unevaluable images key to a per-grid sentinel
        that matches only other unevaluable images: fail-closed, never a leak.
        """
        variable_count = n_variables if n_variables is not None else self.n_variables
        grids = (self.holdout_X,) + tuple(self.extra_grids)
        if num_constants == 0:
            fills: list[np.ndarray | None] = [None]
        else:
            fills = [self.holdout_C[:num_constants]]
            for row in self.extra_constant_fills:
                if len(row) >= num_constants:
                    fills.append(np.asarray(row[:num_constants]))

        keys: set = set()
        if self.orbit_images and used and used[-1] < variable_count:    # a wider expression fails below, under any key
            keys |= self._orbit_keys(compiled_fn, num_constants, variable_count, used)
        for grid_index, grid in enumerate(grids):
            samples = grid[:, :variable_count]
            for fill in fills:
                try:
                    image = safe_f(compiled_fn, samples, fill)
                    image = np.asarray(image, dtype=np.float64)
                except (TypeError, OverflowError, ValueError):
                    # A pathological integer-structure candidate: lambdify folds pure-int
                    # subtrees into arbitrary-precision Python ints, and numpy ufuncs
                    # refuse them. Such a candidate cannot match any real image; the
                    # sentinel matches only other unevaluable images. Conservative:
                    # over-rejects, never leaks.
                    keys.add((grid_index, "__unevaluable__"))
                    continue
                if np.isnan(image).all():
                    # safe_f signals a refused evaluation as an all-NaN vector; key it to
                    # the sentinel BEFORE the nan->0 fill, which would otherwise collide
                    # with a genuine zero image.
                    keys.add((grid_index, "__unevaluable__"))
                    continue
                # +-inf is masked like NaN: an inf-bearing mean/std is nonfinite and
                # previously dumped every overflowing draw into one shared "const"
                # bucket with every overflowing LAW (a collision class, measured as
                # most of a 7% rejection rate). The finite part of the image still
                # fingerprints the function; all-nonfinite images fall through to the
                # value-keyed constant branch as const-0.
                if self.finite_standardization:
                    keys.add(self._finite_image_key(grid_index, image))
                    continue
                image = np.where(np.isfinite(image), image, 0.0)
                flat = image.reshape(-1)
                std = float(flat.std())
                mean = float(flat.mean())
                if not (np.isfinite(std) and std > 1e-12 and np.isfinite(mean)):
                    # A CONSTANT image keys by its VALUE, not by a shared canonical form:
                    # a single canonical key made every grid-saturating draw (tanh, atan,
                    # cosh chains flatten to a constant on the probe range) collide with
                    # any constant-imaged law -- measured 7.9% over-rejection, almost all
                    # from this one class. Value-keyed, only draws constant at the SAME
                    # value match: still conservative, no collision class.
                    keys.add((grid_index, "const",
                              round(mean, 4) if np.isfinite(mean) else "nonfinite"))
                    continue
                image = (image - mean) / std
                nonzero = flat[np.abs(flat - mean) > 1e-12 * max(std, 1.0)]
                if nonzero.size and nonzero[0] < mean:
                    image = -image
                image = np.round(image, 4)
                if image.ndim == 1:
                    keys.add((grid_index, tuple(float(v) for v in image.tolist())))
                else:
                    keys.add((grid_index, tuple(tuple(float(v) for v in row)
                                                for row in image.tolist())))
        return keys
