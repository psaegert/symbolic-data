"""Comparison of a draw with the held-out laws by value (the holdout key ``values``).

The other keys compare canonical forms, in which constants are free. This one compares what a formula computes, with
its own numbers: a draw is held out when ``draw = a * law + b`` for one a, one b and one order of the variables, at nine tenths
or more of the inputs at which both have values. Three steps:

1. **Prepare.** Constants added to or multiplied with the whole formula are dropped (they are the a and b), and each
   variable is moved alone: those without an effect are left out, so ``x2*tanh(x2) - (x3 + x4)/(x3/x4 + 1)`` has the
   variables x2 and x4.
2. **Look up.** The formula is evaluated at groups of three neighbouring points. The two differences of its values in a
   group have a direction that a and b do not change, whatever the sign of a. Each group speaks for itself, so a missing
   value costs one group and not the comparison: a law is found when the draw has its direction in a third or more of the
   groups in which it should have it if it were the law. In a group two variables stand out and the others share a value,
   up to ``BESIDE``. A law is stored with every pair of its variables standing out, in either order, so it does not matter in
   which order a draw mentions its variables.
3. **Prove.** For each law found, one order of the variables, one a and one b must reproduce the draw at generic points
   to ``EQUAL``, at nine tenths of them or more (``MOST``). These points can show a part of the law only. So each variable is moved
   alone too, and where the law changes, the draw has to change with it (:func:`_changes_alike`).

The inputs are positive and of order one (``RANGES[0]``). The other ranges serve formulas that have few values there: a
formula waits for further ranges until it has ``ENOUGH`` groups with values, and two formulas are compared in every range for
which one of them waits.

A law is compared at these inputs if it does there what it does at the inputs of its own problem: the variables that matter
in the one place matter in the other, it has values in ``ENOUGH`` groups, and no constant added to it takes their digits.
``x1**3/cosh(9e3*x2/x3)`` is 0 at most of them. Such a law is compared where it is at home, at the inputs of its problem and at
points over 24 decades, with every draw and in every order of the variables. Over the decades two formulas may both show one term
only, so equality there needs the evidence of the problem's inputs or, if these cannot tell, of the usual ones. If a law has no
inputs of its own, or is not found at them as it stands, the usual ones serve all the same, however few values it has there. A law
that no comparison finds as it stands is held out by its form only.

A value counts only if rounding leaves it at least seven digits. The rounding error is measured, not bounded: the
formula is evaluated again with every intermediate result changed by up to one part in 2**44 (:func:`_measured`). A
division by zero gives no value.

No result depends on the names of the variables: they are taken in the order in which the formula mentions them first.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import itertools
import math
import random
import zlib
from collections import Counter
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Sequence

import numpy as np

from symbolic_data._generate.labelling import is_variable

# Where formulas are compared, in this order: uniform between two bounds, or whole numbers from 1 to WHOLE. (-1)**x and
# its like have values at whole numbers only; 8.9e-12*x**2 + log(z) - log(z) keeps enough digits at large inputs only.
RANGES: tuple[tuple[float, float] | None, ...] = (
    (0.3, 2.0), (0.1, 0.95), (1.5, 6.0), (0.02, 0.35), (4.0, 40.0), (-3.0, 3.0), (-20.0, 20.0), (200.0, 5000.0), None)
WHOLE = 60
# Equal: the difference, divided by the law's size at the point (its distance from its median plus the typical distance
# from it). The rounding errors measured at the point, ROUNDING times, come on top.
EQUAL = 1e-9
ROUNDING = 10
# The share of the points at which a draw must equal a law to be a copy of it, and the number of points with a value of
# both that this takes. A draw that differs from a law at fewer inputs, max(x, -5) or tanh(x + 40) * law, gives the law's
# data. With fewer points in common than MOST_POINTS all must agree, and with fewer than FEWEST_POINTS nothing is shown.
MOST = 0.9
MOST_POINTS = 100
FEWEST_POINTS = 10
# A draw that differs from a law at a share 1 - MOST of the points changes with a variable that the law does not have at up to
# twice as many. A variable with an effect at no more than this share of the points is therefore tried both ways, as one
# that matters and as one that does not. A law is stored without its variables up to twice this share, whichever share the
# draw shows.
RARE = 2 * (1 - MOST)
# So is one whose effect is nowhere larger than EQUAL but somewhere larger than this: it is seen at some points and not at others.
SLIGHT = EQUAL / 10
# The lookup: groups of points per range, how many of them with values a formula needs not to wait for further ranges, and
# the tolerance of a direction. It only has to be wide: what the lookup finds is proven or dropped.
GROUPS = 24
ENOUGH = 12
NEAR = 1e-5
# The least number of groups in which a law must be found.
FEWEST_GROUPS = 2
# How far apart the variables of a group are that share a value, as a part of the range. At exactly equal inputs (x**2 - y**2)/(x - y)
# has no value, and a law with three terms like 1/(x - y) has none in any group; 1e-8 apart half of the digits are left, and NEAR
# takes less.
BESIDE = 1e-8
# A value with a larger rounding error, relative to its size, is no value.
LOST = 1e-7
SHAKE = 2.0 ** -44
# What part of SHAKE each operation gets in turn. The changes of two operations must not cancel: where all are up they add in
# a sum, and where they are up or down at random, of different sizes, two of a difference rarely cancel twice. The first row
# leaves every result as it is.
_SHAKES = np.zeros((4, 997))
_SHAKES[1:] = np.random.default_rng(8001).uniform(0.5, 1.0, (3, 997))
_SHAKES[2:] *= np.random.default_rng(8000).choice((-1.0, 1.0), (2, 997))
# Values beyond this count as overflow.
LARGEST = 1e100
# The search for the order of the variables: the tolerance of a direction, on top of ROUNDING times the rounding errors, and the
# number of tries; a complete order counts as ORDER_STEPS.
SETTLED = 1e-7
STEPS = 4000
ORDER_STEPS = 20
# At inputs of their own, laws are compared in every order of the variables, so they have at most this many.
OWN_VARIABLES = 6
# The groups in which a law is looked up there: the first; and all of them for an order in which the draw has fewer than ENOUGH directions
# in these, if they agree with the law's.
FIRST_THERE = 6
GROUPS_THERE = 30
# The orders, times the laws, that are tried at once, at two groups.
BLOCK = 10_000
# The most operations for one draw, all laws and ranges together (:class:`_Tries`): how often it is evaluated to find the order of its
# variables, times its operators. It is counted before each step of a search and does not depend on the machine. A draw needs more only if it
# has more than six variables, and most of them have an effect at hardly any inputs or can hardly be told apart. The proof of one order
# counts as PROOF_TRIES evaluations, as it takes as long.
OPERATIONS = 100_000_000
PROOF_TRIES = 100

#: The layout of the stored laws. Laws stored with another number are refused: raise it with every change of what
#: :class:`HeldOutValues` saves.
LAYOUT = 3

# What a comparison finds.
EVERYWHERE = "equal at every point"
MOSTLY = "equal at nine tenths of the points or more"
UNDECIDED = "order of the variables not settled"
TOO_LONG = "the search for the order of its variables would take too many steps"
PROVEN = (EVERYWHERE, MOSTLY)
UNREADABLE = "not readable"
REDUCED = "equal in form without the variables that have no effect"

# Why a law is held out by its form only; UNDECIDED or TOO_LONG if this is so for the law as it stands.
FREE_CONSTANTS = "its constants are free"
CONSTANT = "it is constant"
NO_VALUES = "no inputs found at which it has values"
TOO_LARGE = f"its values are larger than {LARGEST:.0e}"
ROUNDED_AWAY = "its values are lost to rounding"
TOO_FEW = "it has values at too few of the inputs tried"
TOO_WIDE = f"more than {OWN_VARIABLES} variables and no values at the usual inputs"

_EXACT = frozenset({"neg", "abs", "min", "max"})     # operators that do not round
_DIVIDE = frozenset({"/", "inv", "pow", "rootn"})    # operators that give infinity for a division by zero, of a sign that means nothing
_FREE = "<constant>"


class Unreadable(ValueError):
    """A formula this module cannot evaluate."""


class Operator(NamedTuple):
    name: str
    arity: int
    function: Callable[..., Any]


def engine_operators(engine: Any) -> dict[str, Operator]:
    """The engine's operators as the functions that also compute the data."""
    table = {}
    for name, path in engine.operator_realizations.items():
        module, _, attribute = str(path).rpartition(".")
        if module:
            table[name] = Operator(name, int(engine.operator_arity_compat[name]), getattr(importlib.import_module(module), attribute))
    if "pow" in table:
        table.update({"**": table["pow"], "^": table["pow"]})
    table.update({alias: table[name] for alias, name in engine.operator_aliases.items() if name in table})
    return table


def _number(token: str) -> float:
    if token in ("np.pi", "pi"):
        return math.pi
    if token in ("np.e", "e"):
        return math.e
    numerator, slash, denominator = token.partition("/")
    try:
        return float(np.float64(numerator) / np.float64(denominator)) if slash else float(token)
    except ValueError:
        raise Unreadable(token) from None


class Formula:
    """A prefix formula as a list of steps, each distinct sub-expression once, without the constants added to or
    multiplied with the whole, unless ``whole``. ``names`` are the variables left, in the order in which the formula mentions them first."""

    def __init__(self, tokens: Sequence[str], operators: Mapping[str, Operator], whole: bool = False) -> None:
        steps: list[tuple] = []         # ("x", name), ("=", number) or (operator, argument, ...)
        known: dict[tuple, int] = {}
        stack: list[int] = []
        with np.errstate(all="ignore"):
            for token in reversed(tokens):
                operator = operators.get(token)
                if operator is None:
                    step: tuple = ("x", token) if is_variable(token) else ("=", _number(token))
                else:
                    if len(stack) < operator.arity:
                        raise Unreadable(" ".join(tokens))
                    arguments = [stack.pop() for _ in range(operator.arity)]
                    step = (operator, *arguments)
                    if all(steps[index][0] == "=" for index in arguments):
                        step = ("=", self._constant(operator, [steps[index][1] for index in arguments]))
                key = (step[0], step[1].hex()) if step[0] == "=" else step       # tells 0.0 from -0.0
                if key not in known:
                    known[key] = len(steps)
                    steps.append(step)
                stack.append(known[key])
        if len(stack) != 1:
            raise Unreadable(" ".join(tokens))
        root = stack[0] if whole else self._without_outer_constants(steps, stack[0])
        used = {root}
        for index in range(root, -1, -1):
            if index in used and isinstance(steps[index][0], Operator):
                used.update(steps[index][1:])
        place = {index: position for position, index in enumerate(sorted(used))}
        left = {steps[index][1] for index in used if steps[index][0] == "x"}
        self.names = tuple(name for name in dict.fromkeys(tokens) if name in left)
        self.steps = [(steps[index][0], *(place[argument] for argument in steps[index][1:])) if isinstance(steps[index][0], Operator)
                      else ("x", self.names.index(steps[index][1])) if steps[index][0] == "x" else steps[index] for index in sorted(used)]
        self._last_use = {argument: position for position, step in enumerate(self.steps) if isinstance(step[0], Operator)
                          for argument in step[1:]}
        self._generic: dict[tuple[int, int], tuple[np.ndarray, _Values]] = {}

    def at_generic_points(self, r: int, count: int) -> tuple[np.ndarray, _Values]:
        """The first ``count`` points of the proof in range ``r`` and the values there, kept for the comparison with the next law."""
        if (r, count) not in self._generic:
            columns = _inputs(_generic_units(len(self.names)), r)[:, :count]
            self._generic[r, count] = columns, _values(self, columns)
        return self._generic[r, count]

    @staticmethod
    def _constant(operator: Operator, arguments: list[float]) -> float:
        try:
            return float(operator.function(*map(np.float64, arguments)))
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            return math.nan

    @staticmethod
    def _without_outer_constants(steps: list[tuple], root: int) -> int:
        while isinstance(steps[root][0], Operator):
            name, (left, *right) = steps[root][0].name, steps[root][1:]
            if name == "neg":
                root = left
                continue
            if name not in ("+", "-", "*", "/"):
                break
            constant, rest = (right[0], left) if steps[right[0]][0] == "=" else (left, right[0])
            if steps[constant][0] != "=" or (name == "/" and rest == right[0] and constant == left):
                break
            value = steps[constant][1]
            if not math.isfinite(value) or (value == 0 and name in "*/"):
                break
            root = rest
        return root

    def evaluate(self, columns: np.ndarray, shakes: np.ndarray | None = None) -> np.ndarray:
        """The values at the inputs ``columns``, (variables of ``names``, points), in the first row; in the others every result
        that depends on a variable and is rounded is changed by its part of ``SHAKE`` (``shakes``, all of ``_SHAKES`` by default).
        Whole numbers up to 2**53 computed at whole inputs from whole numbers are exact and stay. A division by zero gives no value."""
        shakes = _SHAKES if shakes is None else shakes
        whole = (columns == np.round(columns)).all(axis=0)
        tail = int(whole.argmax()) if whole.any() else None        # the first whole inputs; other ranges come before them
        results: list[Any] = [None] * len(self.steps)
        for position, step in enumerate(self.steps):
            if step[0] == "x":
                results[position] = columns[step[1]]
                continue
            if step[0] == "=":
                results[position] = np.float64(step[1])
                continue
            arguments = [results[index] for index in step[1:]]
            value = self._result(step[0], arguments)
            if step[0].name not in _EXACT:
                shaken = value * (1.0 + shakes[:, position % shakes.shape[1], None] * SHAKE)
                if tail is not None:
                    parts = [part[..., tail:] if part.ndim else part for part in (value, *arguments)]
                    exact = functools.reduce(np.logical_and, [(part == np.round(part)) & (np.abs(part) <= 2.0 ** 53) for part in parts], whole[tail:])
                    np.copyto(shaken[..., tail:], parts[0], where=exact)
                value = shaken
            results[position] = value
            for index in step[1:]:
                if self._last_use[index] == position:
                    results[index] = None
        return results[-1]

    @staticmethod
    def _result(operator: Operator, arguments: Sequence[Any]) -> np.ndarray:
        value = np.asarray(operator.function(*arguments))
        if value.dtype.kind == "c":
            value = np.where(value.imag == 0, value.real, np.nan)
        if operator.name in _DIVIDE and (infinite := np.isinf(value)).any():
            value = np.where(infinite & functools.reduce(np.logical_or, [argument == 0 for argument in arguments]), np.nan, value)
        return value

    def evaluate_choices(self, tables: np.ndarray, choices: np.ndarray, shakes: np.ndarray | None = None) -> np.ndarray:
        """(rows, ...): the values, where in each row variable u is ``tables[u, choices[u, row]]``, for ``tables`` (variables, choices, ...).
        A part of the formula with few variables is computed once for each combination of their choices, and not once for each row,
        as long as there are no more combinations than rows. With ``shakes`` every rounded result is changed by its part of ``SHAKE``."""
        rows, every = choices.shape[1], -1
        chosen = {every: np.arange(rows), **dict(enumerate(choices))}      # by set of variables, the combination in each row; ``every``: the row
        results: list[Any] = [None] * len(self.steps)                      # the values by combination, and the set of variables
        for position, step in enumerate(self.steps):
            if not isinstance(step[0], Operator):
                results[position] = (tables[step[1]], step[1]) if step[0] == "x" else (np.float64(step[1]), None)
                continue
            arguments = [results[index] for index in step[1:]]
            counts = {part: len(values) for values, part in arguments if part is not None}
            among = next(iter(counts))
            if len(counts) > 1:
                taken, among = [chosen[part] for part in counts], every
                if math.prod(counts.values()) <= rows:
                    among = len(choices) + position
                    chosen[among] = np.ravel_multi_index(tuple(taken), tuple(counts.values()))
                    taken = list(np.indices(tuple(counts.values())).reshape(len(counts), -1))
                places = dict(zip(counts, taken))
                arguments = [(values if part is None else values[places[part]], among) for values, part in arguments]
            value = self._result(step[0], [values for values, _ in arguments])
            if shakes is not None and step[0].name not in _EXACT:
                value = value * (1.0 + shakes[position % len(shakes)] * SHAKE)
            results[position] = value, among
            for index in step[1:]:
                if self._last_use[index] == position:
                    results[index] = None
        values, among = results[-1]
        return values[chosen[among]]


# ---------------------------------------------------------------------------------------------------------- values

class _Values(NamedTuple):
    y: np.ndarray           # the values, NaN where there is none
    error: np.ndarray       # their rounding errors
    middle: float           # the median
    size: float             # the typical distance from it; 0 when the values do not differ
    lost: bool              # most values were lost to rounding


def _spread(values: np.ndarray) -> tuple[float, float]:
    """The median and the typical distance from it: the median distance, or where more than half of the values are the
    median, the upper quartile or the largest."""
    ordered = np.sort(values, axis=None)
    last = len(ordered) - 1
    middle = float(ordered[last // 2] / 2 + ordered[(last + 1) // 2] / 2)
    distance = np.sort(np.abs(ordered - middle))
    for share in (0.5, 0.75, 1.0):
        size = float(distance[math.ceil(share * last)])
        if size > 1e-13 * abs(middle):
            return middle, size
    return middle, 0.0


def _measured(formula: Formula, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The formula at ``columns``, NaN where it has no value, and the rounding errors: what changing every intermediate result
    by its part of ``SHAKE`` does (the root mean square over the rows of ``_SHAKES``), brought down to the last digit of a double."""
    points = columns.reshape(len(columns), -1)
    with np.errstate(all="ignore"):
        values = np.asarray(formula.evaluate(points), dtype=float)
        plain, *shaken = np.broadcast_to(values, (len(_SHAKES), points.shape[1])).reshape(len(_SHAKES), *columns.shape[1:])
        # NaN where one has no value, but at whole numbers: what has values there alone, as (-1)**x, has none beside them.
        whole = (columns == np.round(columns)).all(axis=0)
        error = functools.reduce(np.hypot, [np.where(whole & np.isnan(other), 0.0, plain - other) for other in shaken])
        return np.where(np.abs(plain) < LARGEST, plain, np.nan), error * (2.0 ** -52 / SHAKE / math.sqrt(len(shaken)))


def _values(formula: Formula, columns: np.ndarray, alike: bool = True) -> _Values:
    """The formula at ``columns``. A value whose rounding error is more than ``LOST`` of its size (its distance from the median
    plus the typical distance) is none. Where the points are ``alike``, as those of one range are, and no more than a fifth are left
    (``RARE``), none is: these are at the edge, and show a part of what the formula does. Over many decades each point counts
    for itself. Values that are all the same because rounding made them so are none."""
    y, error = _measured(formula, columns)
    finite = np.isfinite(y)
    middle, size = _spread(y[finite]) if finite.any() else (0.0, 0.0)
    if not size:                                        # all the same: a constant, unless rounding made them the same
        rounded = finite & (error != 0)
        return _Values(np.where(rounded, np.nan, y), np.zeros(y.shape), middle, 0.0, bool(rounded.any()))
    with np.errstate(all="ignore"):
        kept = finite & (error <= LOST * (np.abs(y - middle) + size))       # false where the error is NaN
    lost = int(kept.sum()) < RARE * int(finite.sum())
    if lost and alike:
        kept = np.zeros(y.shape, dtype=bool)
    middle, size = _spread(y[kept]) if kept.any() else (0.0, 0.0)
    return _Values(np.where(kept, y, np.nan), np.where(kept, error, 0.0), middle, size, lost)


def _agreement(draw: _Values, law: _Values) -> tuple[str | None, int, float]:
    """Whether ``draw = a * law + b`` at the points where both have values, how many these are, and a: ``EVERYWHERE``,
    ``MOSTLY``, or None (it does not, or there are fewer than ``FEWEST_POINTS``). a is a median of slopes (:func:`_slope`) and b
    the median of what is left, so that they are the law's own even where some points differ. b is taken from the half of the
    points with the smaller tolerances: large values give a, small ones b. Where both are constant there is nothing to compare."""
    both = np.isfinite(draw.y) & np.isfinite(law.y)
    if both.sum() < FEWEST_POINTS:
        return None, int(both.sum()), 0.0
    sizes, errors = [], []
    spreads = [_spread(values.y[both]) for values in (draw, law)]
    if not all(size for _, size in spreads):
        return None, int(both.sum()) if any(size for _, size in spreads) else 0, 0.0
    for values, (middle, size) in zip((draw, law), spreads):
        sizes.append(np.abs(values.y[both] - middle) + size)
        errors.append(values.error[both])
    lost = errors[0] / sizes[0] + errors[1] / sizes[1]      # at the scale of these points
    kept = lost <= LOST
    count = int(kept.sum())
    if count < FEWEST_POINTS:
        return None, count, 0.0
    g, f, g_error, f_error, size = (array[kept] for array in (draw.y[both], law.y[both], *errors, sizes[1]))
    a = _slope(g, f, g_error, f_error)
    if a is None:
        return None, count, 0.0
    with np.errstate(all="ignore"):
        tolerance = abs(a) * (EQUAL * size + ROUNDING * f_error) + ROUNDING * g_error
        left = g - a * f
        b = np.median(left[tolerance <= np.median(tolerance)])
        equal = int((np.abs(left - b) <= tolerance).sum())
    if equal == count:
        return EVERYWHERE, count, a
    return (MOSTLY if count >= MOST_POINTS and equal >= MOST * count else None), count, a


def _slope(g: np.ndarray, f: np.ndarray, g_error: np.ndarray, f_error: np.ndarray) -> float | None:
    """The a of ``g = a * f + b``: the median slope between a point of the lower and one of the upper half of the law's values, no point
    in two pairs. Only pairs count whose rounding errors leave the slope exact to ``EQUAL``, or the ``FEWEST_POINTS`` most exact ones:
    where most values are nearly the same, as on the flat part of a step, few pairs show a slope."""
    order = np.argsort(f, kind="stable")
    half = len(f) // 2
    low, high = order[:half], order[len(f) - half:]
    with np.errstate(all="ignore"):
        rise, run = g[high] - g[low], f[high] - f[low]
        doubt = (g_error[high] + g_error[low]) / np.abs(rise) + (f_error[high] + f_error[low]) / np.abs(run)
        slopes = rise / run
    shown = np.isfinite(doubt) & np.isfinite(slopes)
    if not shown.any():
        return None
    slopes, doubt = slopes[shown], doubt[shown]
    a = float(np.median(slopes[doubt <= max(EQUAL, float(np.sort(doubt)[:FEWEST_POINTS][-1]))]))
    return a if a and math.isfinite(a) else None


# ---------------------------------------------------------------------------------------------------------- points
# Fixed points per number of variables n, as numbers between 0 and 1 (first axis: the variable), scaled into each range.

def _inputs(unit: np.ndarray, r: int) -> np.ndarray:
    bounds = RANGES[r]
    return 1.0 + np.floor(WHOLE * unit) if bounds is None else bounds[0] + (bounds[1] - bounds[0]) * unit


@functools.lru_cache(maxsize=None)
def _generic_units(n: int, seed: int = 4000) -> np.ndarray:
    """(n, 1000): points of the proof; the first 200 suffice unless few of them have values."""
    return np.random.default_rng(seed + n).random((n, 1000))


@functools.lru_cache(maxsize=None)
def _moves(n: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """For ``count`` points, by variable: another place in the range, and a step to a neighbouring one."""
    rng = np.random.default_rng(2000 + n)
    return rng.random((n, count)), rng.uniform(0.02, 0.06, (n, count)) * rng.choice((-1.0, 1.0), (n, count))


def _moved(points: np.ndarray, r: int, variables: Sequence[int]) -> np.ndarray:
    """(n, 1 + variables, count): the points, and each again with one of ``variables`` moved alone, in turn to another place of
    the range and to a neighbouring one, at which a formula with values at few inputs probably still has one."""
    n, count = points.shape
    bounds = RANGES[r]
    low, high = bounds or (1.0, float(WHOLE))
    far, step = _moves(n, count)
    step = step * (high - low) if bounds else np.sign(step)
    near = np.where((points + step < low) | (points + step > high), points - step, points + step)
    other = np.where(np.arange(count) % 2 == 0, _inputs(far, r), near)
    moved = np.repeat(points[:, None], 1 + len(variables), axis=1)
    for position, variable in enumerate(variables):
        moved[variable, 1 + position] = other[variable]
    return moved


@functools.lru_cache(maxsize=None)
def _groups(r: int) -> np.ndarray:
    """(3 roles, GROUPS, 3 points): the inputs of the groups in range ``r`` for the variable that stands out first, the one that
    stands out second, and all others. Within a group each moves by a few hundredths of the range, or by up to four whole numbers."""
    rng = np.random.default_rng(3000 + r)
    if RANGES[r] is None:
        base = rng.permuted(np.tile(np.arange(5.0, WHOLE - 3), (GROUPS, 1)), axis=1)[:, :3]
        steps = rng.permuted(np.tile((-2.0, -1.0, 1.0, 2.0), (GROUPS, 3, 1)), axis=2)[:, :, :2]
        steps[::2] *= 2             # even steps: a formula with values at every second number has one at all three points or at none
    else:
        low, high = _inputs(np.array([0.06, 0.94]), r)
        cells = rng.permuted(np.tile(np.arange(6), (GROUPS, 1)), axis=1)[:, :3]
        base = low + (high - low) * (cells + rng.random((GROUPS, 3))) / 6
        steps = (high - low) * rng.uniform(0.02, 0.06, (GROUPS, 3, 2)) * rng.choice((-1.0, 1.0), (GROUPS, 3, 2))
    return (base[:, :, None] + np.concatenate([np.zeros((GROUPS, 3, 1)), steps], axis=2)).transpose(1, 0, 2)


def _placed(r: int, roles: np.ndarray, groups: int, beside: float = BESIDE) -> np.ndarray:
    """(n, placements, groups, 3): the inputs of the first groups of range ``r`` for variables with these ``roles`` (n, placements). Those that
    share a value are ``beside`` it, each by another part of the range, so that (x**2 - y**2)/(x - y) has one; whole numbers are not."""
    columns = _groups(r)[:, :groups][roles]
    bounds = RANGES[r]
    if beside and bounds:
        columns = columns + (beside * (bounds[1] - bounds[0]) * np.arange(1, len(roles) + 1)[:, None] * (roles == 2))[..., None, None]
    return columns


@functools.lru_cache(maxsize=None)
def _roles(n: int) -> np.ndarray:
    """(n, placements): the role of each variable (0, 1 or 2) when any two of them stand out, in either order."""
    pairs = list(itertools.permutations(range(n), 2)) or [(0, 0)]
    roles = np.full((n, len(pairs)), 2)
    for placement, (first, second) in enumerate(pairs):
        roles[second, placement] = 1
        roles[first, placement] = 0
    return roles


@functools.lru_cache(maxsize=None)
def _draw_columns(n: int) -> np.ndarray:
    """(n, ranges * GROUPS, 3): the inputs of all groups with one of the placements of :func:`_roles` each, all in turn."""
    rng = np.random.default_rng(3100 + n)
    roles = _roles(n)
    parts = []
    for r in range(len(RANGES)):
        placements = np.concatenate([rng.permutation(roles.shape[1]) for _ in range(-(-GROUPS // roles.shape[1]))])[:GROUPS]
        parts.append(_placed(r, roles[:, placements], GROUPS)[:, np.arange(GROUPS), np.arange(GROUPS)])
    return np.concatenate(parts, axis=1)


# ------------------------------------------------------------------------------------------------------ directions

def _directions(formula: Formula, live: Sequence[int], rest: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """(2, ...): the directions of the formula at groups of points, ``columns`` (live variables, ..., 3), the other variables at
    ``rest``, and their rounding errors. A direction is the angle of the two differences in a group, between 0 and pi; NaN
    where a value is missing, all are equal, or rounding leaves the differences too few digits for ``NEAR``."""
    points = np.empty((len(formula.names), *columns.shape[1:]))
    points[:] = rest.reshape(-1, *(1,) * (columns.ndim - 1))
    points[list(live)] = columns
    y, error = _measured(formula, points)
    first, second = y[..., 1] - y[..., 0], y[..., 2] - y[..., 0]
    size = np.hypot(first, second)
    with np.errstate(all="ignore"):
        rounding = error.max(axis=-1) / size
        return np.stack([np.where(rounding <= NEAR / 5, np.arctan2(first, second) % math.pi, np.nan), rounding])       # false where size is 0


def _all_directions(formula: Formula, live: Sequence[int], rest: np.ndarray, r: int, groups: int, beside: float = BESIDE) -> np.ndarray:
    """(2, placements, groups): the directions in range ``r`` with any two of the live variables standing out, and their errors."""
    roles = _roles(len(live))
    step = max(1, 100_000 // (3 * groups))
    return np.concatenate([_directions(formula, live, rest, _placed(r, roles[:, start:start + step], groups, beside))
                           for start in range(0, roles.shape[1], step)], axis=1)


def _near(left: np.ndarray, right: np.ndarray, tolerance: Any = NEAR) -> np.ndarray:
    """Whether two directions agree within the tolerance; 0 and pi are the same one. False where one is missing."""
    apart = np.abs(left - right)
    return (apart < tolerance) | (apart > math.pi - tolerance)


class _Reading(NamedTuple):
    """Which variables of a formula matter."""
    range: int                          # where it was read
    rest: np.ndarray                    # inputs at which it has a value, for the variables that do not matter
    choices: list[tuple[int, ...]]      # the variables that matter; and again without the one that matters most rarely, without two, ...
    often: tuple[int, ...]              # the variables that matter more than rarely in this or any other range


def _reading(formula: Formula, rare: float, count: int) -> tuple[_Reading | None, bool]:
    """Moves each variable alone, at points at which the formula has a value; and whether it lost values to rounding. A variable
    that matters at no more than the share ``rare`` of 16 points is moved at ``count`` further ones, and left out of all but
    the first choices if the share stays as small, or if it never has more than a slight effect. No reading: too few values, or it is constant."""
    n = len(formula.names)
    r, lost, most = 0, False, 200 if count <= 100 else 1000
    points = _inputs(_generic_units(n), 0)[:, :16]
    values = _values(formula, _moved(points, 0, range(n)))
    if np.isfinite(values.y[0]).sum() < 12 or not values.size:
        for r in range(len(RANGES)):
            columns, generic = formula.at_generic_points(r, 1000)
            lost |= generic.lost
            with_value = np.flatnonzero(np.isfinite(generic.y))
            if len(with_value) < FEWEST_POINTS or not generic.size:
                continue
            points, most = columns[:, with_value[:32]], 1000
            values = _values(formula, _moved(points, r, range(n)))
            if values.size:
                break
        else:
            return None, lost
    effects, known = _effects(values)
    matters, some = effects > EQUAL, (effects > SLIGHT).any(axis=1)
    start = int((np.isfinite(values.y).sum(axis=0) - matters[matters.sum(axis=1) <= rare * known.sum(axis=1)].sum(axis=0)).argmax())
    often, seen = matters.sum(axis=1), known.sum(axis=1)
    seldom = np.flatnonzero((often <= rare * seen) & (seen >= 3))
    if len(seldom):
        columns, generic = formula.at_generic_points(r, most)
        further = columns[:, np.flatnonzero(np.isfinite(generic.y))[-count:]]
        effects, known = _effects(_values(formula, _moved(further, r, seldom)))
        often[seldom] += (effects > EQUAL).sum(axis=1)
        some[seldom] |= (effects > SLIGHT).any(axis=1)
        seen[seldom] += known.sum(axis=1)
    share = np.where(seen >= 3, often / np.maximum(seen, 1), 1.0)
    order = [int(variable) for variable in np.argsort(share, kind="stable") if share[variable] or some[variable]]
    choices = [tuple(sorted(order[left_out:])) for left_out in range(len(order)) if not left_out or share[order[left_out - 1]] <= rare]
    if not choices:
        return None, lost
    often = set(choices[-1])
    for k in range(len(RANGES)):
        others = [variable for variable in range(n) if variable not in often]
        if others and k != r:
            columns, generic = formula.at_generic_points(k, 200)
            with_value = np.flatnonzero(np.isfinite(generic.y))[:32]
            if len(with_value) >= FEWEST_POINTS and generic.size:
                effects, known = _effects(_values(formula, _moved(columns[:, with_value], k, others)))
                often.update(np.array(others)[(effects > EQUAL).sum(axis=1) > rare * known.sum(axis=1)].tolist())
    return _Reading(r, points[:, start], choices, tuple(sorted(often))), lost


def _choices_by_range(formula: Formula, rare: float) -> Iterator[tuple[int, ...]]:
    """The variables that matter at any of 64 points of a range, and those that matter at more than the share ``rare`` of them, for every range.
    A term may take away a formula's values in one range and be 0 in another, and only there its variable does not matter."""
    for r in range(len(RANGES)):
        for stop in (200, 1000):
            columns, generic = formula.at_generic_points(r, stop)
            with_value = np.flatnonzero(np.isfinite(generic.y))[:64]
            if len(with_value) >= FEWEST_POINTS:
                break
        if len(with_value) < FEWEST_POINTS or not generic.size:
            continue
        effects, known = _effects(_values(formula, _moved(columns[:, with_value], r, range(len(formula.names)))))
        seen = known.sum(axis=1)
        share = np.where(seen >= 3, (effects > EQUAL).sum(axis=1) / np.maximum(seen, 1), 1.0)
        for least in (0.0, rare):
            yield tuple(np.flatnonzero(share > least).tolist())


def _effects(values: _Values) -> tuple[np.ndarray, np.ndarray]:
    """For the values at :func:`_moved`, by moved variable and point: by how much moving it changes the formula beyond what
    rounding does, as a part of the formula's size there (0 without both values), and whether both values are there."""
    size = np.abs(values.y - values.middle) + values.size
    change = np.abs(values.y[1:] - values.y[0])
    known = np.isfinite(change)
    with np.errstate(all="ignore"):
        effects = (change - ROUNDING * (values.error[1:] + values.error[0])) / np.maximum(size[1:], size[0])
    return np.where(known, effects, 0.0), known


def _matters(formula: Formula, columns: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """By variable and point: whether each variable has an effect at the points ``at`` of ``columns``, moved alone to its value at another
    of the points; and whether that could be told."""
    points = np.repeat(columns[:, None, at], 1 + len(columns), axis=1)
    for variable, other in enumerate(np.random.default_rng(7000).integers(0, columns.shape[1], (len(columns), len(at)))):
        points[variable, 1 + variable] = columns[variable, other]
    effects, known = _effects(_values(formula, points, alike=False))
    return effects > EQUAL, known


def _changes_alike(draw: Formula, law: Formula, columns: np.ndarray, law_columns: np.ndarray, places: Iterable[tuple[int, int]],
                   both: np.ndarray, known: np.ndarray, a: float, decades: bool = False) -> bool:
    """Whether the draw changes a times as much as the law, whichever variable of the law is moved. The points at which the two are equal can
    show a part of the law only: where one term is much larger than the others, or where the draw has no value as soon as another term counts.

    ``places`` gives the law's variables as pairs, the place in the draw and the place in the law; ``both`` and ``known`` the points at which
    both have a value and at which the law has. A variable moves alone to its value at another point, 100 times among ``both`` and 100 times
    among ``known``. If that never changes the law by more than the tolerance of a comparison, the variable is not held against the draw. If it does,
    the draw has to follow in more than half of the cases in which it has values exact enough to show the change, and in one at least. Two values
    take part in a change, so a draw that differs from the law at a share 1 - ``MOST`` of the points does not follow in up to twice as many
    cases. The tolerance is that of :func:`_agreement`; with ``decades`` no larger than ``EQUAL`` of the value itself: where some of the
    points have much larger values than others, as at a law's own inputs, the small ones count too."""
    places, rng = list(places), np.random.default_rng(7001)
    start = np.concatenate([np.resize(both, 100), np.resize(known, 100)])
    moved, law_moved = (np.repeat(points[:, None, start], 1 + len(places), axis=1) for points in (columns, law_columns))
    for row, (place, law_place) in enumerate(places, start=1):
        others = np.concatenate([rng.choice(both, 100), rng.choice(known, 100)])
        moved[place, row] = law_moved[law_place, row] = law_columns[law_place, others]
    values, law_values = _values(draw, moved, alike=False), _values(law, law_moved, alike=False)
    with np.errstate(all="ignore"):
        sizes = np.abs(law_values.y - law_values.middle) + law_values.size
        if decades:
            sizes = np.minimum(np.abs(law_values.y), sizes)
        changes, tolerance = law_values.y[1:] - law_values.y[0], EQUAL * sizes + ROUNDING * law_values.error
        tolerance = tolerance[1:] + tolerance[0]
        seen = np.abs(changes) > 2 * tolerance
        tolerance = abs(a) * tolerance + ROUNDING * (values.error[1:] + values.error[0])
        shown = seen & np.isfinite(values.y[1:] - values.y[0]) & (np.abs(a * changes) > 2 * tolerance)
        follows = shown & (np.abs(values.y[1:] - values.y[0] - a * changes) <= tolerance)
    return bool(np.all((2 * follows.sum(axis=1) > shown.sum(axis=1)) | ~seen.any(axis=1)))


def _shares(formula: Formula, columns: np.ndarray, count: int = 64) -> np.ndarray:
    """At what share of up to ``count`` of the points ``columns`` at which the formula has a value each variable matters; 1 where that
    cannot be told."""
    with_value = np.flatnonzero(np.isfinite(_values(formula, columns, alike=False).y))
    if not len(with_value):
        return np.ones(len(columns))
    matters, known = _matters(formula, columns, with_value[np.linspace(0, len(with_value) - 1, min(count, len(with_value))).astype(int)])
    seen = known.sum(axis=1)
    return np.where(seen >= 3, matters.sum(axis=1) / np.maximum(seen, 1), 1.0)


def _decades(n: int) -> np.ndarray:
    """(n, 4096): points over 24 decades, the second half with negative values too."""
    rng = np.random.default_rng(5000)
    columns = 10.0 ** rng.uniform(-12, 12, (n, 4096))
    columns[:, 2048:] *= rng.choice((-1.0, 1.0), columns[:, 2048:].shape)
    return columns


def _apart(values: _Values) -> tuple[np.ndarray, np.ndarray]:
    """The lookup at a law's own inputs. (GROUPS_THERE, 5): groups of five points with neighbouring values, the first ``FIRST_THERE`` from its
    smallest values to its largest, and the others too; and (GROUPS_THERE, 10, 2): for every three of the five the two differences of the
    values, divided by their length, NaN where one is much smaller than the other or rounding leaves it too few digits: there a law
    has no direction of its own."""
    order = np.argsort(values.y, kind="stable")
    steps = [step for step in (1, 2, 4, 8, 16, 32) if 4 * step < len(order)]
    points = np.concatenate([order[np.arange(len(order) - 4 * step)[:, None] + step * np.arange(5)] for step in steps])
    first = np.concatenate([np.arange(len(order) - 4 * step) + 2 * step for step in steps])
    differences = _differences(values.y[points])
    size = np.abs(differences)
    gaps = np.minimum(size.min(axis=-1), np.abs(differences[..., 1] - differences[..., 0]))
    with np.errstate(all="ignore"):
        clear = (gaps >= 0.02 * size.max(axis=-1)) & (values.error[points].max(axis=-1)[:, None] <= NEAR / 10 * gaps)
        directions = np.where(clear[..., None], differences / np.hypot(*np.moveaxis(differences, -1, 0))[..., None], np.nan)
    best: list[int] = []
    for count in (FIRST_THERE, GROUPS_THERE - FIRST_THERE):
        parts = [np.flatnonzero(first * count // len(order) == part) for part in range(count)]
        found = [part[np.lexsort((part, clear[part].sum(axis=1)))[-1]] for part in parts if len(part)]
        best += found + found[:1] * (count - len(found))
    return points[best], directions[best]


_THREE = np.array(list(itertools.combinations(range(5), 3)))


def _differences(y: np.ndarray) -> np.ndarray:
    """(..., 10, 2): for every three of five values the differences of the second and the third from the first."""
    return y[..., _THREE[:, 1:]] - y[..., _THREE[:, :1]]


def _directions_alike(y: np.ndarray, directions: np.ndarray, errors: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For each row of values ``y`` (rows, groups, 5), and ``directions`` (rows, groups, 10, 2) as :func:`_apart` gives them: how many threes of
    points have the direction, and how many have one. A three of which a value is missing, or has too few digits left by its
    rounding ``errors``, has none."""
    row, group = np.nonzero(np.isfinite(y).sum(axis=-1) >= 3)
    first, second = np.moveaxis(_differences(y[row, group]), -1, 0)
    length = np.hypot(first, second)
    there = np.moveaxis(directions[row, group], -1, 0)
    apart = np.abs(first * there[1] - second * there[0])
    known = np.isfinite(apart) & (length > 0)
    if errors is not None:
        known &= ROUNDING * errors[row, group][:, _THREE].max(axis=-1) <= NEAR * length
    alike = known & (apart < NEAR * length)
    return np.bincount(row, alike.sum(axis=-1), len(y)).astype(int), np.bincount(row, known.sum(axis=-1), len(y)).astype(int)


def _fitting(formula: Formula, orders: np.ndarray, inputs: np.ndarray, directions: np.ndarray, others: np.ndarray) -> np.ndarray:
    """(hits, 2): each of the ``orders`` and each law under which the draw has the law's directions at its ``inputs`` (:func:`_apart`) in a
    third or more of the threes of points in which both have one, the most similar first. ``others`` are the values of the draw's
    other variables at these inputs.

    All orders and laws are compared at two groups, and dropped if more than ten threes have a direction in both and none agrees. Two
    formulas that differ at a share 1 - ``MOST`` of the points are dropped only if they do so at three or more of the five
    points in each of the two groups. A point without a value, or with too few digits left, drops none."""
    laws, n = len(directions), len(inputs)
    tried = np.stack(np.divmod(np.arange(len(orders) * laws), laws), axis=1)
    alike, known = np.zeros((2, len(tried)), dtype=int)
    variables = np.full((len(orders), len(others)), n)                  # which variable of the law each of the draw's stands for, n: none
    np.put_along_axis(variables, orders, np.arange(n)[None], axis=1)

    def compare(some: np.ndarray, groups: list[int]) -> None:
        tables = np.concatenate([np.broadcast_to(inputs[None], (len(others), *inputs.shape)), others[:, None]], axis=1)[:, :, :, groups]
        tables = tables.reshape(len(others), (n + 1) * laws, len(groups), -1)
        at_once = 2 * BLOCK // len(groups)
        for start in range(0, len(some), at_once):
            part = some[start:start + at_once]
            order, law = tried[part].T
            choices, there = variables[order].T * laws + law, directions[law[:, None], groups]
            y = formula.evaluate_choices(tables, choices)
            counts = np.array(_directions_alike(y, there))
            differ = np.flatnonzero(3 * counts[0] < counts[1])
            if len(differ):
                errors = np.abs(formula.evaluate_choices(tables, choices[:, differ], _SHAKES[2]) - y[differ]) * (2.0 ** -52 / SHAKE)
                counts[:, differ] = _directions_alike(y[differ], there[differ], errors)
            alike[part] += counts[0]
            known[part] += counts[1]
    with np.errstate(all="ignore"):
        compare(np.arange(len(tried)), [1, 4])
        compare(np.flatnonzero((alike > 0) | (known <= 10)), [0, 2, 3, 5])
        compare(np.flatnonzero((3 * alike >= known) & (known < ENOUGH)), list(range(FIRST_THERE, GROUPS_THERE)))
    hits = np.flatnonzero((alike >= FEWEST_GROUPS) & (3 * alike >= known))
    return tried[hits[np.argsort(-alike[hits], kind="stable")]]


def _cancelling(inputs: np.ndarray, size: int, scale: int) -> np.ndarray:
    """(size, ...): inputs for the variables of a draw that cancel. They take any value that leaves the draw enough digits: 1.5 to 5
    times the size of the law's variable number ``scale`` at each point, or 1.5 to 5 where the law has no such variable."""
    factors = np.random.default_rng(9000).uniform(1.5, 5.0, (size, *inputs.shape[1:]))
    return factors * (np.abs(inputs[scale]) if scale < len(inputs) else 1.0)


def _swaps(formula: Formula, live: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """The places of the ``live`` variables of a law, those together that can change places: that changes no value in any of ``RANGES``."""
    compared = []
    for columns, values in (formula.at_generic_points(r, 1000) for r in range(len(RANGES))):
        known = np.isfinite(values.y)
        if known.sum() >= FEWEST_POINTS:
            compared.append((columns[:, known], values._replace(y=values.y[known], error=values.error[known])))

    def can_change(pair: list[int]) -> bool:
        for columns, values in compared:
            changed = columns.copy()
            changed[pair] = columns[pair[::-1]]
            others = _values(formula, changed)
            if np.isfinite(others.y).sum() < MOST * len(values.y) or not _unchanged(values, others):
                return False
        return bool(compared)
    together: list[list[int]] = []
    for place, variable in enumerate(live):
        for places in together:
            if can_change([live[places[0]], variable]):
                places.append(place)
                break
        else:
            together.append([place])
    return tuple(map(tuple, together))


def _how_many_orders(together: tuple[tuple[int, ...], ...]) -> int:
    return math.factorial(sum(map(len, together))) // math.prod(math.factorial(len(places)) for places in together)


def _different_orders(together: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """(orders, places): every order of the variables, and of those that differ only by swaps of places that are ``together`` one."""
    n = sum(map(len, together))
    orders, free = np.empty((1, n), dtype=np.int8), np.arange(n, dtype=np.int8)[None]
    for places in together:
        chosen = list(itertools.combinations(range(free.shape[1]), len(places)))
        left = [[u for u in range(free.shape[1]) if u not in some] for some in chosen]
        orders = np.repeat(orders, len(chosen), axis=0)
        orders[:, places] = free[:, chosen].reshape(-1, len(places))
        free = free[:, left].reshape(len(orders), -1)
    return orders


class _OrderNotSettled(Exception):
    """The order of a draw's variables stays open."""
    finding = UNDECIDED


class _TooLong(_OrderNotSettled):
    finding = TOO_LONG


class _Tries:
    """How often one draw is evaluated to find the order of its variables: once per order, in every range and for every law whose directions
    leave it open, and at the laws' own inputs; and ``PROOF_TRIES`` times for every order that is compared at more points. ``count`` is
    that times the operators of the draw. What would take it above ``OPERATIONS`` is not begun."""

    def __init__(self, formula: Formula) -> None:
        self.operators = sum(isinstance(step[0], Operator) for step in formula.steps)
        self.count = 0

    def take(self, more: int) -> None:
        if self.count + more * self.operators > OPERATIONS:
            raise _TooLong
        self.count += more * self.operators


def _orders(draw: np.ndarray, law: np.ndarray) -> Iterator[tuple[int, ...]]:
    """The orders of the variables (the law's variable j is the draw's variable order[j]) under which the directions of both
    agree within ``SETTLED`` and their rounding errors. Both are (2, n, n, groups): the directions by the two variables that
    stand out, and their errors. For every pair of variables they agree at half or more of the groups in which both have one,
    and at a quarter or more of those in which the one with fewer has one; for all pairs together at three quarters."""
    n = law.shape[1]
    # Of the draw's variables u, v in the place of the law's i, j: in how many groups both have a direction, and not the same.
    shared, apart = np.zeros((2, n, n, n, n), dtype=np.int32)
    fits = np.zeros((n, n, n, n), dtype=bool)
    counts = [np.isfinite(directions).sum(axis=-1) for directions in (draw[0], law[0])]
    for u in range(n):
        both = np.isfinite(draw[0, u])[:, None, None] & np.isfinite(law[0])[None]
        tolerance = SETTLED + ROUNDING * (draw[1, u][:, None, None] + law[1][None])
        shared[u] = both.sum(axis=-1)
        apart[u] = (both & ~_near(draw[0, u][:, None, None], law[0][None], tolerance)).sum(axis=-1)
        fits[u] = (2 * apart[u] <= shared[u]) & (4 * (shared[u] - apart[u]) >= np.minimum(counts[0][u][:, None, None], counts[1][None]))
    fits &= fits.transpose(1, 0, 3, 2)
    if n > 1:
        alone = np.eye(n, dtype=bool)
        fits &= ~alone[:, :, None, None] & ~alone[None, None]
    # Which variable can take which place: for every other variable there must be a place that fits.
    possible = np.ones((n, n), dtype=bool)
    for _ in range(n if n > 1 else 0):
        fewer = possible & (np.einsum("uvij,vj->uvi", fits, possible, dtype=np.int32) + alone[:, :, None] > 0).all(axis=1)
        if (fewer == possible).all():
            break
        possible = fewer
    places = np.argsort(possible.sum(axis=0), kind="stable")        # the place with the fewest candidates is filled first
    steps = 0
    stack: list[tuple[int, ...]] = [()]
    while stack:
        chosen = stack.pop()
        if len(chosen) == n:
            order = np.empty(n, dtype=int)
            order[places] = chosen
            pairs = (order[:, None], order, *np.ogrid[:n, :n])
            if 4 * apart[pairs].sum() <= shared[pairs].sum():
                yield tuple(order.tolist())
                steps += ORDER_STEPS
        else:
            i, taken = places[len(chosen)], (list(chosen), places[:len(chosen)])
            free = possible[:, i].copy()
            free[taken[0]] = False
            free &= fits[:, taken[0], i, taken[1]].all(axis=1)
            candidates = np.flatnonzero(free)
            differing, agreeing = (counts[candidates][:, taken[0], i, taken[1]].sum(axis=1) for counts in (apart, shared))
            stack.extend((*chosen, int(candidates[k])) for k in np.lexsort((agreeing, -differing)))         # the best comes last
            steps += 1
        if steps > STEPS:
            raise _OrderNotSettled


# ----------------------------------------------------------------------------------------------------------- laws

class Comparison(NamedTuple):
    found: str | None               # EVERYWHERE, MOSTLY, UNDECIDED, TOO_LONG, or None: no held-out law
    law: str | None                 # the law's tokens; None too if the search at the laws' own inputs would take too many steps
    idle: tuple[str, ...]           # the draw's variables without an effect
    range: int | None               # the range in which the draw was read; None: it has too few values in all of them
    points: Mapping[int, int] = {}  # for a law found by its values in RANGES: how many points it was compared at, by range
    groups: int = 0                 # in how many groups of neighbouring inputs the draw has a direction: 0 if it has values, but nowhere enough


class _Law(NamedTuple):
    text: str
    live: tuple[int, ...]           # the variables that matter
    rest: np.ndarray                # inputs for the others


def _stored(directions: np.ndarray) -> np.ndarray:
    """Directions as whole numbers of 32 bits, 2**32 for pi, so that the difference of two runs on beyond pi by itself; 0 for none."""
    units = np.round(np.where(np.isfinite(directions), directions, 0.0) * (2.0 ** 32 / math.pi)).astype(np.int64)
    return np.where(np.isfinite(directions), np.maximum(units, 1), 0).astype(np.uint32)


def _placements(directions: np.ndarray) -> np.ndarray:
    """The share of the placements with a direction, by group, in the precision in which :class:`_Table` keeps it."""
    return np.isfinite(directions).mean(axis=0).astype(np.float32)


class _Table:
    """The directions of laws with n variables in one range, as :func:`_stored`, one row per placement of the two variables that
    stand out."""

    def __init__(self, groups: int) -> None:
        self.rows = self.count = 0
        self.directions = np.empty((groups, 0), dtype=np.uint32)
        self.places = np.empty(0, dtype=np.int32)                       # of the law of each row in the next two
        self.laws = np.empty(0, dtype=np.int32)
        self.shares = np.empty((groups, 0), dtype=np.float32)           # the share of a law's placements with a direction, by group

    def add(self, law: int, directions: np.ndarray) -> None:
        """Adds a law; laws come in ascending order."""
        self._resize(self.rows + len(directions), self.count + 1)
        self.directions[:, self.rows:self.rows + len(directions)] = _stored(directions).T
        self.places[self.rows:self.rows + len(directions)] = self.count
        self.laws[self.count], self.shares[:, self.count] = law, _placements(directions)
        self.rows += len(directions)
        self.count += 1

    def _resize(self, rows: int, laws: int, exactly: bool = False) -> None:
        for name, used, needed in (("directions", self.rows, rows), ("places", self.rows, rows), ("laws", self.count, laws), ("shares", self.count, laws)):
            array = getattr(self, name)
            if exactly or needed > array.shape[-1]:
                larger = np.empty((*array.shape[:-1], needed if exactly else max(needed, 2 * used, 8)), dtype=array.dtype)
                larger[..., :used] = array[..., :used]
                setattr(self, name, larger)

    def like(self, draw: np.ndarray) -> np.ndarray:
        """The laws that have the draw's direction with some placement, once per group in which they have it."""
        known = np.flatnonzero(draw[:len(self.directions)])
        table = self.directions[known, :self.rows] if len(known) < len(self.directions) else self.directions[:, :self.rows]
        near = np.uint32(NEAR * 2.0 ** 32 / math.pi)
        hits = np.flatnonzero(table - (draw[known] - near)[:, None] < 2 * near)
        if not hits.size:
            return self.laws[:0]
        groups, rows = np.divmod(hits, self.rows)
        there = table[groups, rows] != 0
        return self.laws[np.unique(self.places[rows[there]].astype(np.int64) * GROUPS + groups[there]) // GROUPS]

    def share(self, law: int) -> np.ndarray:
        """In which share of its placements the law has a direction, per group."""
        place = np.searchsorted(self.laws[:self.count], law)
        return self.shares[:, place] if place < self.count and self.laws[place] == law else np.zeros(len(self.shares))

    def expected(self, laws: np.ndarray, draw: np.ndarray) -> np.ndarray:
        """In how many groups each law should have the draw's direction if it were the draw: the share of its placements with a
        direction, summed over the groups in which the draw has one."""
        places = np.searchsorted(self.laws[:self.count], laws)
        here = self.laws[np.minimum(places, self.count - 1)] == laws
        known = np.flatnonzero(draw[:len(self.shares)])
        return np.where(here, self.shares[known[:, None], np.where(here, places, 0)].sum(axis=0), 0.0)

    def __getstate__(self) -> dict[str, Any]:
        self._resize(self.rows, self.count, exactly=True)
        return dict(self.__dict__)


class HeldOutValues:
    """The held-out laws as values: :meth:`add` registers one, :meth:`find` compares a draw with all of them.
    ``operators`` are the engine's (:func:`engine_operators`)."""

    def __init__(self, operators: Mapping[str, Operator]) -> None:
        self._operators = dict(operators)
        self._laws: list[_Law] = []                                         # a law once per choice of variables
        self._tables: dict[tuple[int, int, bool], _Table] = {}              # by range, number of variables, and whether the laws wait for it
        self._elsewhere: dict[tuple[str, str], tuple[np.ndarray, _Values]] = {}     # laws with too few values in RANGES, by text and
        #                                                                     kind of inputs: (points, variables), values
        self._whole: dict[tuple[str, str], tuple[list[int], np.ndarray]] = {}       # which of the law's variables these are, and the points
        #                                                                     with all of them: (variables, points)
        self._shown: dict[str, list[int]] = {}                              # which of a law's variables have an effect at any inputs of it
        #                                                                     given so far
        self._free_laws: set[str] = set()                                   # the laws with free constants whose form is registered
        self._free_forms: dict[int, set[tuple[str, ...]]] = {}              # by number of variables
        self._groups_there: dict[int, tuple] = {}                           # what _groups_elsewhere gives; not saved
        self._inputs_there: dict[int, np.ndarray] = {}                      # what _mixed gives; not saved
        self._outcomes: dict[str, str | None] = {}                          # per formula registered here; not saved
        self._formulas: dict[str, Formula] = {}                             # laws compared lately
        #: The laws that cannot be compared by value and are held out by their form only, as (pool, law, reason), the pool as its
        #: place in the catalog's ``holdout_pools``.
        self.by_form_only: list[tuple[int, str, str]] = []
        #: What this comparison held out in this process, by finding.
        self.refused: Counter = Counter()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "layout": LAYOUT, "points": points_digest(), "refused": Counter(),
                "_outcomes": {}, "_formulas": {}, "_groups_there": {}, "_inputs_there": {}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        if state.pop("layout", None) != LAYOUT:
            raise ValueError("these held-out laws were stored by another version of this package: register the pools again")
        if state.pop("points", None) != points_digest():
            raise ValueError("these held-out laws were stored at other inputs than this version of numpy gives: register the pools again")
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len({law.text for law in self._laws} | {text for text, _ in self._elsewhere})

    # ------------------------------------------------------------------------------------------------- registration

    def add(self, tokens: Sequence[str], inputs: Callable[[], Mapping[str, np.ndarray]] | None = None) -> str | None:
        """Registers a law and returns None, or the reason why it cannot be compared by value. ``inputs`` gives inputs of
        the law's own problem, by variable."""
        text = " ".join(tokens)
        if _FREE in tokens:
            if text not in self._outcomes:
                self._outcomes[text] = None if self._only_scaled(list(tokens)) else FREE_CONSTANTS
            if self._outcomes[text]:
                return self._outcomes[text]
            text = " ".join(fill_constants(tokens))
        try:
            formula = Formula(text.split(), self._operators)
        except Unreadable as exc:
            return f"{UNREADABLE}: {exc}"
        if not formula.names:
            return CONSTANT
        own = self._own(formula, inputs)
        matter = None if own is None else tuple(np.flatnonzero(_shares(formula, own) > RARE).tolist())
        key = f"{text} | {matter}"
        if key in self._outcomes:
            return self._outcomes[key]
        outcome = self._add(text, formula, own, matter)
        if outcome is None and (own is None or (text, "own") in self._elsewhere or (text, "decades") not in self._elsewhere):
            self._outcomes[key] = None                                      # if not, a later pool may have the inputs that this one lacks
        return outcome

    @staticmethod
    def _own(formula: Formula, inputs: Callable[[], Mapping[str, np.ndarray]] | None) -> np.ndarray | None:
        """(variables, points): the inputs of the law's own problem, or None if there are none or it has too few values there."""
        try:
            columns = inputs() if inputs is not None else {}
            own = np.stack([np.asarray(columns[name], dtype=float) for name in formula.names])
        except Exception:   # noqa: BLE001 -- a problem that cannot be realized has no inputs to offer
            return None
        values = _values(formula, own, alike=False)
        return own if values.size and np.isfinite(values.y).sum() >= FEWEST_POINTS else None

    def _add(self, text: str, formula: Formula, own: np.ndarray | None, matter: tuple[int, ...] | None) -> str | None:
        """A law is compared at the usual inputs if it does there what it does at its own: the variables that ``matter`` there matter here
        too, more than rarely, and it has values in ``ENOUGH`` groups, also with its outer constants (:meth:`_buried`). If not, it is
        compared at its own, and at some over 24 decades; and at the usual ones all the same if it has no inputs of its own or the
        comparison does not find it there. A law that is then still not found, as it stands, cannot be compared by value: that it has values in
        many groups with some of its variables moved does not say that it has them with all."""
        reading, _ = _reading(formula, 2 * RARE, 512)
        usual, groups = self._usual(formula, reading, matter)
        if groups < ENOUGH or self._buried(text, formula):
            elsewhere = self._add_elsewhere(text, formula, own, reading.often if reading else ())
            if own is not None and elsewhere and self._as_it_stands(text) in PROVEN:
                return None
            usual, groups = self._usual(formula, reading, None)
        for live, parts in usual:
            assert reading is not None
            if parts and not self._known(formula, live, reading.rest, parts) and not any((law.text, law.live) == (text, live) for law in self._laws):
                for key, directions in parts.items():
                    self._tables.setdefault(key, _Table(directions.shape[1])).add(len(self._laws), directions)
                self._laws.append(_Law(text, live, reading.rest))
        found = self._as_it_stands(text)
        return None if found in PROVEN else found or self._why_not(formula, own)

    def _buried(self, text: str, formula: Formula) -> bool:
        """Whether a constant added to the whole law takes the digits of its values at most of the usual inputs, as in 1.5 + sin(1e-16 * x1)."""
        written = Formula(text.split(), self._operators, whole=True)
        with_digits, all_values = (np.isfinite(law.at_generic_points(0, 200)[1].y).sum() for law in (written, formula))
        return bool(2 * with_digits < all_values)

    def _as_it_stands(self, text: str) -> str | None:
        """The finding for a law as it stands. One that is compared at inputs of its own is asked by its values there alone first, which takes
        as long however many other laws are, and among all laws if these do not show it."""
        alone = HeldOutValues(self._operators)
        alone._formulas, alone._whole = self._formulas, self._whole
        alone._elsewhere = {(text, kind): self._elsewhere[text, kind] for kind in ("own", "decades") if (text, kind) in self._elsewhere}
        found = alone.find(text.split()).found if alone._elsewhere else None
        return found if found in PROVEN else self.find(text.split()).found

    @staticmethod
    def _usual(formula: Formula, reading: _Reading | None, matter: tuple[int, ...] | None) -> tuple[list, float]:
        """The directions of a law at the usual inputs, for every choice of variables that leaves out none that matters, as (variables, directions by
        range, number of variables, and whether it waits for the range), and in how many groups it has one."""
        if reading is None:
            return [], 0.0
        if matter is None:
            matter = reading.often
        elif not set(matter) <= set(reading.often):
            return [], 0.0
        usual, most = [], 0.0
        for live in dict.fromkeys((*reading.choices, tuple(sorted({*reading.choices[0], *reading.often})))):
            if not set(matter) <= set(live):
                continue
            groups = 0.0
            parts: dict[tuple[int, int, bool], np.ndarray] = {}
            for r in range(len(RANGES)):
                waits = groups < ENOUGH
                directions, _ = _all_directions(formula, live, reading.rest, r, GROUPS)
                if np.isfinite(directions).any():
                    parts[r, len(live), waits] = directions
                groups += waits * float(np.isfinite(directions).mean(axis=0).sum())
            usual.append((live, parts))
            most = max(most, groups)
        return usual, most

    @staticmethod
    def _why_not(formula: Formula, own: np.ndarray | None) -> str:
        """The reason why a law cannot be compared by value, from its values at all inputs tried."""
        columns = [_inputs(_generic_units(len(formula.names)), r) for r in range(len(RANGES))]
        columns = np.concatenate([_decades(len(formula.names)), *([] if own is None else [own]), *columns], axis=1)
        with np.errstate(all="ignore"):
            y = np.broadcast_to(formula.evaluate(columns, _SHAKES[:1]), (1, columns.shape[1]))[0]
        if (np.abs(y) < LARGEST).sum() < FEWEST_POINTS:
            return TOO_LARGE if np.isfinite(y).sum() >= FEWEST_POINTS else NO_VALUES
        if not _spread(y[np.abs(y) < LARGEST])[1]:
            return CONSTANT
        usual = [formula.at_generic_points(r, 1000)[1] for r in range(len(RANGES))]
        others = [_values(formula, part, alike=False) for part in ([] if own is None else [own]) + [_decades(len(formula.names))]]
        here, there = (any(np.isfinite(values.y).sum() >= FEWEST_POINTS for values in part) for part in (usual, others))
        if there and not here and len(formula.names) > OWN_VARIABLES:
            return TOO_WIDE
        return TOO_FEW if here or there else ROUNDED_AWAY

    def _known(self, formula: Formula, live: tuple[int, ...], rest: np.ndarray, parts: dict[tuple[int, int, bool], np.ndarray]) -> bool:
        """Whether a law stored before is the same function: equal as it would be for a draw, and in every range, not only in the one that settles it
        there, with a value wherever this one has one, and in the same groups. A draw may have values only where two laws differ that are
        equal elsewhere."""
        shares, tries = {key: _placements(directions) for key, directions in parts.items()}, _Tries(formula)
        for law, ranges in self._like(_directions(formula, live, rest, _draw_columns(len(live)))[0], len(live)):
            others = {key: table.share(law) for key, table in self._tables.items() if key[1] == len(live)}
            if all(np.array_equal(share, shares.get(key, 0 * share)) for key, share in others.items()) and shares.keys() <= others.keys() \
                    and self._prove(formula, live, rest, law, ranges, tries, every_range=True)[0] == EVERYWHERE:
                return True
        return False

    def _only_scaled(self, tokens: list[str]) -> bool:
        """Whether the free constants of a law only stretch and shift it: members of its family with constants of both signs and
        of sizes between 0.05 and 20 are equal wherever they have values."""
        alone = HeldOutValues(self._operators)
        if alone.add(fill_constants(tokens)) is not None:
            return False
        equal = 0
        for member in range(1, 9):
            found = alone.find(fill_constants(tokens, member))
            if found.groups:
                if found.found != EVERYWHERE:
                    return False
                equal += 1
        return equal >= 4

    def is_new(self, tokens: Sequence[str]) -> bool:
        """Whether a law with free constants is given for the first time, and its form is still to be registered."""
        text = " ".join(tokens)
        new = text not in self._free_laws
        self._free_laws.add(text)
        return new

    def register_form(self, spelling: Sequence[str]) -> None:
        """Registers a form of a law whose constants are free: its spelling under the key ``nameless``."""
        self._free_forms.setdefault(len(set(filter(is_variable, spelling))), set()).add(tuple(spelling))

    def has_form(self, spelling: Sequence[str]) -> bool:
        return tuple(spelling) in self._free_forms.get(len(set(filter(is_variable, spelling))), ())

    def _add_elsewhere(self, text: str, formula: Formula, own: np.ndarray | None, often: tuple[int, ...]) -> bool:
        """Registers a law at up to 200 inputs of its problem and at as many over 24 decades, no value twice; whether it could at either.
        Inputs count only if they show the whole law: every variable that has an effect at any inputs (``often``: at the usual ones) must
        have one there, more than rarely. Over many decades one term is mostly so much larger than the others that a formula shows
        nothing else, so there only the points at which every variable has an effect are used. Inputs of its problem that do not show the
        whole law are kept in ``_whole`` only: they are not searched, but what is found over the decades has to hold there.

        Which variables have an effect is one fact about a law, whichever pool shows it and in which order the pools come: if a later
        pool shows a further one, what was stored without it is dropped. If several pools show the whole law, it is compared at the
        inputs of the first of them."""
        tried = {}
        for kind, columns in (("own", own), ("decades", _decades(len(formula.names)))):
            if columns is None:
                continue
            values = _values(formula, columns, alike=False)
            _, kept = np.unique(values.y, return_index=True)
            kept = np.sort(kept[np.isfinite(values.y[kept])])
            if len(kept) >= FEWEST_POINTS and values.size:
                matters, known = _matters(formula, columns[:, kept], np.arange(len(kept)))
                share = matters.sum(axis=1) / np.maximum(known.sum(axis=1), 1)
                tried[kind] = columns, values, kept, matters, set(np.flatnonzero(share > (0 if kind == "decades" else RARE)).tolist())
        live = sorted(set(often).union(self._shown.get(text, ()), *(matter for *_, matter in tried.values())))
        if self._shown.setdefault(text, live) != live:
            self._shown[text] = live
            for stored, kind in itertools.product((self._elsewhere, self._whole), ("own", "decades")):
                stored.pop((text, kind), None)
            self._groups_there, self._inputs_there = {}, {}
            self._outcomes = {key: outcome for key, outcome in self._outcomes.items() if not key.startswith(f"{text} | ")}
        for kind, (columns, values, kept, matters, matter) in tried.items():
            if (text, kind) in self._elsewhere or not 0 < len(live) <= OWN_VARIABLES:
                continue
            if not matter.issuperset(live):
                if kind == "own":
                    self._whole.setdefault((text, kind), (live, columns[:, kept[:200]]))
                continue
            kept = (kept[matters[live].all(axis=0)] if kind == "decades" else kept)[:200]
            if len(kept) >= FEWEST_POINTS:
                self._elsewhere[text, kind] = columns[np.ix_(live, kept)].T, values._replace(y=values.y[kept], error=values.error[kept])
                self._whole[text, kind] = live, columns[:, kept]
                self._inputs_there = {}
        return any((text, kind) in self._elsewhere for kind in ("own", "decades"))

    # --------------------------------------------------------------------------------------------------- comparison

    def find(self, tokens: Sequence[str]) -> Comparison:
        """The held-out law that the draw equals, with its own numbers; one that it equals at every point rather than another.
        Raises :class:`Unreadable`."""
        formula = Formula(tokens, self._operators)
        names = formula.names
        if not names:
            return Comparison(None, None, (), None)
        reading, _ = _reading(formula, RARE, 64)
        best = Comparison(None, None, (), None)
        required: tuple[int, ...] = ()
        tries = _Tries(formula)
        if reading:
            idle = tuple(name for name in dict.fromkeys(filter(is_variable, tokens)) if name not in {names[u] for u in reading.choices[0]})
            best = Comparison(None, None, idle, reading.range)
            required = reading.often
            tried: set[tuple[int, ...]] = {()}
            choices = [*reading.choices, tuple(sorted({*reading.choices[0], *reading.often}))]
            for live in itertools.chain(choices, _choices_by_range(formula, RARE)):
                if live in tried:
                    continue
                tried.add(live)
                directions, _ = _directions(formula, live, reading.rest, _draw_columns(len(live)))
                best = best._replace(groups=max(best.groups, int(np.isfinite(directions).sum())))
                for law, ranges in self._like(directions, len(live)):
                    found, points = self._prove(formula, live, reading.rest, law, ranges, tries)
                    if found and (best.found not in PROVEN or found == EVERYWHERE):
                        best = best._replace(found=found, law=self._laws[law].text, points=points)
                    if found == EVERYWHERE:
                        return best
        if best.found is None:
            found, text = self._find_elsewhere(formula, required, tries)
            best = best._replace(found=found, law=text)
        return best

    def _like(self, directions: np.ndarray, n: int) -> list[tuple[int, list[int]]]:
        """The laws with n variables that have the draw's direction in a third or more of the groups in which they should if they were
        the same function, the most similar first, each with the ranges in which they share some, the one with most first."""
        read: list[tuple[int, np.ndarray, _Table, np.ndarray]] = []         # range, the draw's directions there, table, laws hit
        groups = 0
        for r, here in enumerate(_stored(directions).reshape(len(RANGES), GROUPS)):
            for waits in (True, False) if groups < ENOUGH else (True,):
                table = self._tables.get((r, n, waits))
                if table:
                    read.append((r, here, table, table.like(here)))
            groups += np.count_nonzero(here)
        laws, counts = np.unique(np.concatenate([hits for *_, hits in read]) if read else np.empty(0, dtype=np.int32), return_counts=True)
        laws, counts = laws[counts >= FEWEST_GROUPS], counts[counts >= FEWEST_GROUPS]
        if not laws.size:
            return []
        alike = 3 * counts >= sum(table.expected(laws, here) for _, here, table, _ in read)
        found = []
        for _, law in sorted(zip((-counts[alike]).tolist(), laws[alike].tolist())):
            shared: Counter[int] = Counter()
            for r, _, _, hits in read:                                      # a range with two tables is there twice
                shared[r] += int((hits == law).sum())
            found.append((law, [r for r, count in shared.most_common() if count >= FEWEST_GROUPS or r == shared.most_common(1)[0][0]]))
        return found

    def _formula(self, text: str) -> Formula:
        if text not in self._formulas:
            if len(self._formulas) >= 256:
                self._formulas.clear()
            self._formulas[text] = Formula(text.split(), self._operators)
        return self._formulas[text]

    def _prove(self, formula: Formula, live: tuple[int, ...], rest: np.ndarray, law: int, ranges: Sequence[int],
               tries: _Tries, every_range: bool = False) -> tuple[str | None, dict[int, int]]:
        """Whether one order of the variables, one a and one b make the law the draw at generic points, and at how many of each
        range they were compared. The order is looked for in each of ``ranges`` until one is proven. With ``every_range`` they must be equal
        as for a draw, and in every range as well."""
        n = len(live)
        first, second = (_roles(n) == 0).argmax(axis=0), (_roles(n) == 1).argmax(axis=0)
        of_law, tried, unsettled = self._laws[law], set(), None
        for r in ranges:
            both = np.full((2, 2, n, n, GROUPS), np.nan)
            both[0][:, first, second] = _all_directions(formula, live, rest, r, GROUPS, beside=0)
            both[1][:, first, second] = _all_directions(self._formula(of_law.text), of_law.live, of_law.rest, r, GROUPS, beside=0)
            try:
                for order in self._candidates(both, formula, live, rest, of_law, r, tries):
                    if order not in tried:
                        tried.add(order)
                        tries.take(PROOF_TRIES)
                        found, points = self._compare(formula, live, of_law, order)
                        if found == EVERYWHERE and every_range:
                            found, points = self._compare(formula, live, of_law, order, every_range=True)
                        if found:
                            return found, points
            except _OrderNotSettled as reason:
                unsettled = reason.finding
        return unsettled, {}

    def _candidates(self, both: np.ndarray, formula: Formula, live: tuple[int, ...], rest: np.ndarray, law: _Law, r: int,
                    tries: _Tries) -> Iterator[tuple[int, ...]]:
        """The orders that fit the directions in range ``r``, ``both`` the draw's and the law's (:func:`_orders`). Where these leave too
        many, as for a law in which many variables can change places or where the two share few directions, every order is tried
        at the law's generic points of the range; of orders that differ by a swap that keeps the law's values, one."""
        try:
            yield from _orders(*both)
            return
        except _OrderNotSettled:
            of_law = self._formula(law.text)
            together = _swaps(of_law, law.live)
            columns, values = of_law.at_generic_points(r, 1000)
            known = np.flatnonzero(np.isfinite(values.y))
            if len(known) < FEWEST_POINTS:
                raise
            tries.take(_how_many_orders(together))
        points, directions = _apart(values._replace(y=values.y[known], error=values.error[known]))
        inputs = columns[np.ix_(law.live, known)][:, None, points]
        orders = _different_orders(together)
        others = np.broadcast_to(rest[:, None, None, None], (len(rest), *inputs.shape[1:]))
        for start in range(0, len(orders), BLOCK):
            some = orders[start:start + BLOCK]
            for order, _ in _fitting(formula, np.array(live)[some], inputs, directions[None], others):
                yield tuple(some[order].tolist())

    def _compare(self, formula: Formula, live: tuple[int, ...], law: _Law, order: tuple[int, ...],
                 every_range: bool = False) -> tuple[str | None, dict[int, int]]:
        """The finding for one order of the variables: in every range in which both have values at ``FEWEST_POINTS`` generic points
        or more, up to the first in which they have at ``MOST_POINTS``, and there with each variable moved alone (:func:`_changes_alike`);
        and at how many points of each range they were compared. The law's variables that do not matter take any value. With
        ``every_range`` all ranges are compared, and the law must have a value at every point at which the formula has one."""
        of_law = self._formula(law.text)
        found: str | None = None
        points: dict[int, int] = {}
        for r in range(len(RANGES)):
            here, count, a = None, 0, 0.0
            for stop, needed in ((200, MOST_POINTS), (1000, FEWEST_POINTS))[every_range:]:
                columns, values = formula.at_generic_points(r, stop)
                if np.isfinite(values.y).sum() < needed:
                    continue                    # the law cannot make them more
                law_columns = _inputs(_generic_units(len(of_law.names), 4500), r)[:, :stop].copy()       # not the draw's points
                law_columns[list(law.live)] = columns[[live[u] for u in order]]
                law_values = _values(of_law, law_columns)
                if every_range and (np.isfinite(values.y) & ~np.isfinite(law_values.y)).any():
                    return None, points
                here, count, a = _agreement(values, law_values)
                if count >= MOST_POINTS:
                    break
            if count < FEWEST_POINTS:
                continue                        # nothing to compare here
            points[r] = count
            known = np.isfinite(law_values.y)
            if here is None or not _changes_alike(formula, of_law, columns, law_columns, zip([live[u] for u in order], law.live),
                                                  np.flatnonzero(known & np.isfinite(values.y)), np.flatnonzero(known), a):
                return None, points
            found = MOSTLY if MOSTLY in (here, found) else EVERYWHERE
            if count >= MOST_POINTS and not every_range:
                break
        return found, points

    def _find_elsewhere(self, formula: Formula, required: tuple[int, ...], tries: _Tries) -> tuple[str | None, str | None]:
        """The law, of those compared at inputs of their own, that the draw equals there. The draw's variables may take the law's in any order.
        One that has an effect at the usual inputs, as the ``required`` ones, or for a draw without values there at any of the laws'
        inputs, is one of the law's; the others may be, or may cancel (:func:`_cancelling`). Over many decades both may show one
        term only: there the two must be equal at the inputs of the law's problem too, or if they have no values in common at these, at
        the usual ones.

        Every order is tried, unless that would take more than ``OPERATIONS``, with those at the usual inputs. A draw that was not seen
        to change at any of these inputs, whichever variable is moved, is a constant as far as it has values, and none of the laws is."""
        size = len(formula.names)
        try:
            if size > 1 and self._elsewhere:
                required = required or self._required_elsewhere(formula)
                if not required and not _values(formula, self._mixed(size), alike=False).size:
                    return None, None
                tries.take(self._tries(size, required))
            for (text, kind), order, scale in self._fits_elsewhere(formula, required):
                tries.take(PROOF_TRIES)
                found, _ = self._equal_there(formula, text, kind, order, scale)
                if found and kind == "decades":
                    places, law_columns = self._whole[text, kind]
                    equal, compared = self._equal_there(formula, text, "own", order, scale)
                    if not compared:
                        equal, points = self._compare(formula, tuple(range(size)), _Law(text, tuple(places), law_columns[:, 0]), order)
                        compared = bool(points)
                    found = found if equal or not compared else None
                if found:
                    return found, text
        except _OrderNotSettled as reason:
            return reason.finding, None
        return None, None

    def _equal_there(self, formula: Formula, text: str, kind: str, order: tuple[int, ...], scale: int) -> tuple[str | None, bool]:
        """The finding for one order of the variables at a law's inputs of one ``kind``, "own" or "decades", also with each variable moved
        alone; and whether they could be compared there."""
        if (text, kind) not in self._whole:
            return None, False
        places, law_columns = self._whole[text, kind]
        rows, law_values = self._elsewhere.get((text, kind)) or (law_columns[places].T, _values(self._formula(text), law_columns, alike=False))
        columns = _cancelling(rows.T, len(formula.names), scale)
        columns[list(order)] = rows.T
        values = _values(formula, columns, alike=False)
        found, count, a = _agreement(values, law_values)
        if found and not _changes_alike(formula, self._formula(text), columns, law_columns, zip(order, places),
                                        np.flatnonzero(np.isfinite(values.y)), np.arange(len(rows)), a, decades=True):
            found = None
        return found, count >= FEWEST_POINTS

    def _fits_elsewhere(self, formula: Formula, required: tuple[int, ...]) -> Iterator[tuple[tuple[str, str], tuple[int, ...], int]]:
        """The laws compared at inputs of their own that the draw may be (:func:`_fitting`), each with the places that its variables take in the
        draw and the ``scale`` of the variables that cancel. Every order is tried."""
        size = len(formula.names)
        others = [u for u in range(size) if u not in required]
        for n, (keys, inputs, directions, different) in self._groups_elsewhere().items():
            if not len(required) <= n <= size:
                continue
            chosen = np.array([(*required, *some) for some in itertools.combinations(others, n - len(required))])
            for some in np.split(chosen, range(0, len(chosen), max(1, BLOCK // len(different)))[1:]):
                orders = some[:, different].reshape(-1, n)
                step = max(1, BLOCK // len(orders))
                for start in range(0, len(keys), step):
                    here = inputs[:, start:start + step]
                    for scale in range(n + 1 if size > n else 1):
                        for order, law in _fitting(formula, orders, here, directions[start:start + step], _cancelling(here, size, scale)):
                            yield keys[start + law], tuple(orders[order].tolist()), scale

    def _required_elsewhere(self, formula: Formula) -> tuple[int, ...]:
        """The variables of a draw with an effect at more than ``RARE`` of the inputs of the laws compared at their own."""
        return tuple(np.flatnonzero(_shares(formula, self._mixed(len(formula.names))) > RARE).tolist())

    def _tries(self, size: int, required: Sequence[int]) -> int:
        """How often a draw with ``size`` variables is evaluated at the inputs of a law, all laws together: once for every order in which
        the ``required`` variables and any others can take the places of the law's, and every value of those that cancel."""
        tries = 0
        for n, (keys, _, _, different) in self._groups_elsewhere().items():
            if n >= len(required):
                tries += math.comb(size - len(required), n - len(required)) * len(different) * (n + 1 if size > n else 1) * len(keys)
        return tries

    def _mixed(self, size: int) -> np.ndarray:
        """(size, points): inputs of all laws compared at inputs of their own, each variable taking any of theirs, and points over 24
        decades, half of them positive."""
        if size not in self._inputs_there:
            rng = np.random.default_rng(6000)
            count = max(8, 2048 // len(self._elsewhere))
            laws = [rows[:count, rng.integers(0, rows.shape[1], size)].T for rows, _ in self._elsewhere.values()]
            self._inputs_there[size] = np.concatenate([*laws, _decades(size)[:, 2048 - 512:2048 + 512]], axis=1)
        return self._inputs_there[size]

    def _groups_elsewhere(self) -> dict[int, tuple[list[tuple[str, str]], np.ndarray, np.ndarray, np.ndarray]]:
        """Of the laws compared at inputs of their own, by their number of variables: which laws they are, the inputs of their groups
        (variables, laws, GROUPS_THERE, 5), their directions there (laws, GROUPS_THERE, 10, 2), as :func:`_apart` gives them, and every
        order of the variables. Laws registered since the last call are added."""
        known = sum(len(keys) for keys, *_ in self._groups_there.values())
        for key, (rows, values) in itertools.islice(self._elsewhere.items(), known, None):
            points, directions = _apart(values)
            n, inputs = rows.shape[1], rows.T[:, None, points]
            if n not in self._groups_there:
                self._groups_there[n] = [], inputs[:, :0], directions[None][:0], np.array(list(itertools.permutations(range(n))), dtype=np.int8)
            keys, others, known_directions, orders = self._groups_there[n]
            self._groups_there[n] = [*keys, key], np.concatenate([others, inputs], axis=1), np.concatenate([known_directions, directions[None]]), orders
        return self._groups_there

    def without(self, tokens: Sequence[str], idle: Sequence[str], r: int) -> list[list[str]]:
        """The draw with a number in place of its idle variables, if they cancel: 0, 1, 2 or inputs at which it has values,
        as far as that gives the draw's values in range ``r``. For the comparison by form with the laws whose constants are
        free: none if no such law has as many variables as the draw has left."""
        formula = Formula(tokens, self._operators)
        if len(set(formula.names).difference(idle)) not in self._free_forms or not self._cancel(formula, idle, r):
            return []
        reading, _ = _reading(formula, RARE, 64)
        assert reading is not None
        numbers: list[dict[str, str]] = [dict.fromkeys(idle, number) for number in ("0", "1", "2")]
        numbers.append({name: repr(float(reading.rest[formula.names.index(name)])) if name in formula.names else "1.0" for name in idle})
        columns, values = formula.at_generic_points(r, 1000)
        variants = []
        for number in numbers:
            variant = [number.get(token, token) for token in tokens]
            reduced = Formula(variant, self._operators)
            if reduced.names and _unchanged(values, _values(reduced, columns[[formula.names.index(name) for name in reduced.names]])):
                variants.append(variant)
        return variants

    @staticmethod
    def _cancel(formula: Formula, idle: Sequence[str], r: int) -> bool:
        """Whether the draw keeps its values when the idle variables take those of another point: in range ``r`` and in every
        range of positive inputs in which it has values. A variable that a larger term hides in one range has an effect in
        another."""
        moved = [u for u, name in enumerate(formula.names) if name in idle]
        compared = False
        for k, bounds in enumerate(RANGES):
            if k != r and bounds is not None and bounds[0] < 0:
                continue
            columns, values = formula.at_generic_points(k, 1000)
            points = np.flatnonzero(np.isfinite(values.y))
            if len(points) < FEWEST_POINTS:
                continue                        # the draw has no values here
            here = columns[:, points]
            other = here.copy()
            other[moved] = np.roll(here[moved], 1, axis=1)
            if not _unchanged(_values(formula, here), _values(formula, other)):
                return False
            compared = True
        return compared


def _unchanged(one: _Values, other: _Values) -> bool:
    """Whether two formulas have the same value wherever both have one, at ``FEWEST_POINTS`` points or more."""
    both = np.isfinite(one.y) & np.isfinite(other.y)
    y, z, errors = one.y[both], other.y[both], one.error[both] + other.error[both]
    return len(y) >= FEWEST_POINTS and not bool((np.abs(y - z) > EQUAL * np.abs(y) + ROUNDING * errors).any())


def points_digest() -> bytes:
    """A digest of the fixed inputs at which laws are stored. Another release of numpy may draw others from the same seeds, and what
    was stored at these fits no others."""
    digest = hashlib.sha256(_SHAKES.astype("<f8").tobytes() + np.float64(BESIDE).tobytes())
    for r in range(len(RANGES)):
        digest.update(np.round(_groups(r), 9).astype("<f8").tobytes())
    return digest.digest()


def fill_constants(tokens: Sequence[str], member: int = 0) -> list[str]:
    """The tokens with a number in place of each free constant, chosen by the formula itself whatever the names of its variables:
    between 0.3 and 5, or for a further ``member`` of the family between 0.05 and 20, of either sign."""
    names = {name: f"x{position}" for position, name in enumerate(dict.fromkeys(filter(is_variable, tokens)))}
    rng = random.Random(zlib.crc32(" ".join([*(names.get(token, token) for token in tokens), str(member)]).encode()))

    def number() -> str:
        return repr(round(rng.choice((-1, 1)) * 0.05 * 400 ** rng.random(), 4) if member else round(rng.uniform(0.3, 5.0), 3))
    return [number() if token == _FREE else token for token in tokens]
