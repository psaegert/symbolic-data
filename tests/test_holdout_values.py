"""The family key `values`: a draw that computes a held-out law with its own numbers is held out however it is written, a
draw that only comes close to one is not, and the other keys do not change."""
import itertools
import multiprocessing
import operator
import os
import pickle
import random
import re
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from symbolic_data._generate import holdout_values as H
from symbolic_data.derivation_prior import DerivationCatalog
from symbolic_data.errors import NoValidSampleFoundError
from symbolic_data.generative import HOLDOUT_FAMILIES, HOLDOUT_SIMPLIFY_MODE, HOLDOUT_EFFORT, LampleChartonCatalog

# Made-up laws.
LAWS = {
    "difference": "- * x1 tanh x1 x2",
    "saturation": "/ * x1 cosh x1 + 1 * x2 * x1 cosh x1",
    "square": "* tanh x1 pow - x2 x3 2",
    "wave": "* x1 sin + * 1.7 x2 x3",
    "decay": "* tanh x1 exp neg / x2 pow x3 3",
    "ratio": "/ + x1 * 2 pow x2 3 + x3 * 5 x4",
    "root": "rootn + pow x1 4 * 3 pow sinh x2 2 2",
    "negative": "* cosh x2 log neg x1",
    "alternating": "* atan x2 pow -1 x1",
    "tiny": "/ 1 - cosh * 7.6e-12 / x1 x2 1",
    "decades": "/ 1 - cosh * 7.3e-11 / x1 x2 1",
    "seven": "* x3 * x4 * x5 * x6 * x7 inv + x1 x2",
    "half": "* tanh x3 log - x1 x2",
    "saturating": "* x2 - 1 tanh * 10 x1",
    "small angle": "* x2 - 1 cos * 1e-5 x1",
    "narrow": "* x3 acosh / x2 * 3 x1",
    "rare": "max * 3 x1 asinh x2",
    "flat": "+ x3 * 1e-6 tanh x1",
    "large constant": "+ 1e6 * x1 sinh x2",
    "large term": "+ * 1e4 x3 * x1 sinh x2",
    "five": "+ * x1 x2 * x3 exp - x4 x5",
    "six": "/ * x1 * x2 x3 + x4 * x5 sinh x6",
    "eight": "+ * x1 * x2 * x3 x4 / * x5 x6 + x7 x8",
}
# (law, a copy, what kind of copy). Each has its own numbers.
COPIES = [
    ("difference", "- * x7 tanh x7 x3", "other names"),
    ("ratio", "/ + x9 * 2 pow x2 3 + x4 * 5 x1", "other names"),
    ("difference", "- * x2 tanh x2 / + x12 x13 + / x12 x13 1", "a variable cancels"),
    ("difference", "- * x3 tanh / * x3 x9 x9 x1", "a variable cancels"),
    ("decay", "* tanh x1 exp neg / * x2 + x5 1 * pow x3 3 + 1 x5", "a variable cancels"),
    ("saturation", "inv + x2 inv * x1 cosh x1", "another spelling"),
    ("square", "+ * tanh x1 pow x2 2 - * tanh x1 pow x3 2 * 2 * tanh x1 * x2 x3", "another spelling"),
    ("decay", "/ tanh x1 exp / x2 pow x3 3", "another spelling"),
    ("wave", "* x1 + * sin * 1.7 x2 cos x3 * cos * 1.7 x2 sin x3", "another spelling"),
    ("root", "* pow x1 2 rootn + 1 * 3 pow / sinh x2 pow x1 2 2 2", "another spelling"),
    ("saturation", "- 4.25 * 0.3 / * x1 cosh x1 + 1 * x2 * x1 cosh x1", "scaled and shifted"),
    ("root", "+ 7 * -2.5 rootn + pow x1 4 * 3 pow sinh x2 2 2", "scaled and shifted"),
    ("square", "+ 1.5 * -3 + * tanh x6 pow x2 2 - * tanh x6 pow x3 2 * 2 * tanh x6 * x2 x3", "scaled, shifted, renamed and rewritten"),
    ("negative", "+ * cosh x4 log 3 * cosh x4 log * -0.33333333333333331 x8", "values at negative inputs only"),
    ("alternating", "- 3 * atan x5 pow -1 + x2 5", "values at whole numbers only"),
    ("tiny", "/ 3 - cosh * 7.6e-12 / x7 x2 1", "scaled, no values at ordinary inputs"),
    ("tiny", "+ - x4 x4 / 1 - cosh * 7.6e-12 / x7 x2 1", "a variable cancels, no values at ordinary inputs"),
    ("seven", "* x3 * x4 * x5 * x6 * x7 / - x1 x2 - pow x1 2 pow x2 2", "0/0 where two of many variables are equal"),
    ("seven", "/ * x9 * x4 * x1 * x6 x7 + x3 x2", "other names, many variables"),
    ("half", "* tanh x3 log pow - x1 x2 2", "values where the law has none"),
    ("half", "* tanh x3 log abs - x1 x2", "values where the law has none"),
    ("difference", "- * x1 tanh x1 exp log - x2 1", "no values where the law has some"),
    ("saturating", "/ x2 + 1 exp * 20 x1", "digits where the law has none"),
    ("small angle", "* x2 pow sin * 0.5e-5 x1 2", "digits where the law has none"),
    ("negative", "* cosh x2 log pow x1 2", "values where the law has none"),
    ("narrow", "* x3 acosh / x2 * 3 / + x1 x9 + / x9 x1 1", "a variable cancels, values at few inputs"),
    ("rare", "max asinh x5 * 3 x2", "a variable that matters at few inputs"),
    ("rare", "max * 3 x2 asinh / + x1 x3 + / x3 x1 1", "a variable cancels, another matters at few inputs"),
    ("flat", "+ / x9 1e-6 / sinh x2 cosh x2", "one variable has a millionth of the other's effect"),
    ("large constant", "- * 1000000 * x3 / - exp * 2 x4 1 * 2 exp x4 1e6", "a large constant part"),
    ("large term", "+ * x5 / - exp * 2 x4 1 * 2 exp x4 * 1e4 x3", "a large term"),
]
# Close to a law, and not a copy of it.
NEAR = [
    "- * x1 tanh x1 * 1.0001 x2",
    "- * x1 tanh x1 * 1.0000001 x2",
    "/ * x1 cosh x1 + 1.001 * x2 * x1 cosh x1",
    "* tanh x1 pow - x2 x3 2.0001",
    "* tanh x1 pow - x2 * 1.01 x3 2",
    "* x1 sin + * 1.7001 x2 x3",
    "+ / * x1 cosh x1 + 1 * x2 * x1 cosh x1 * 1e-6 x2",
    "tanh / * x1 cosh x1 + 1 * x2 * x1 cosh x1",
    "/ + x1 * 2 pow x2 3 + x3 * 5.01 x4",
    "/ 1 - cosh * 7.7e-12 / x1 x2 1",
    "* x3 * x4 * x5 * x6 * x7 inv + x1 * 1.001 x2",
    "* tanh x3 log abs - x1 * 1.001 x2",
    "* x2 pow sin * 0.5e-3 x1 2",
    "* x3 acosh / x2 * 3.001 x1",
    "+ x3 * 1.1e-6 tanh x1",
    "+ 1e6 * x1 sinh * 1.001 x2",
    "+ * 1e4 x3 * x1 sinh * 1.001 x2",
]


def _catalog(family="values", **config_):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update({"holdout_pools": [], "holdout_family": family, **config_})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LampleChartonCatalog.from_config(config)


class _Pool:
    """A frozen pool of laws in memory."""
    frozen = True
    name = "laws"

    def __init__(self, laws, inputs=None):
        self.problems = [types.SimpleNamespace(skeleton=law.split(), expression=None, meta={}, gt_kind="formula", eq_id=name, variables=["x1", "x2"],
                                               x_support=(inputs or {}).get(name)) for name, law in laws.items()]


def _register(catalog, laws, inputs=None):
    catalog.clear_holdouts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # laws that overflow on the probe grids, or have no values
        catalog.register_holdout_pool(_Pool(laws, inputs))
    return catalog


def _held(catalog, law):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return catalog.is_held_out(law.split(), [])


@pytest.fixture(scope="module")
def values():
    """A catalog that holds out LAWS."""
    rng = np.random.default_rng(1)
    own = {"tiny": np.column_stack([10 ** rng.uniform(8, 13, 200), rng.uniform(10, 1000, 200)])}
    return _register(_catalog(), LAWS, own)


@pytest.fixture(scope="module")
def catalog():
    """A catalog for the tests that register their own laws."""
    return _catalog()


@pytest.fixture(scope="module")
def index(catalog):
    """The comparison by value alone."""
    index = H.HeldOutValues(H.engine_operators(catalog.simplipy_engine))
    for law in LAWS.values():
        index.add(law.split())
    return index


def _find(index, law):
    return index.find(law.split()).found


# ------------------------------------------------------------------------------------------------ what is a copy

@pytest.mark.parametrize("name, copy, kind", COPIES, ids=[f"{name}: {kind}" for name, _, kind in COPIES])
def test_a_copy_is_found_by_its_values(index, values, name, copy, kind):
    comparison = index.find(copy.split())
    assert comparison.found == H.EVERYWHERE and comparison.law == LAWS[name]
    if comparison.groups:                   # else it was compared at the law's own inputs
        assert comparison.points and min(comparison.points.values()) >= H.FEWEST_POINTS
    assert _held(values, copy)


def _renamed(law, rng, most=200):
    """The law under every order of its names, or ``most`` random choices of names if there are more orders."""
    names = sorted({token for token in law.split() if token[0] == "x"})
    orders = itertools.permutations(names) if len(names) <= 5 else (rng.sample([f"x{i}" for i in range(1, 25)], len(names)) for _ in range(most))
    for order in orders:
        named = dict(zip(names, order))
        yield " ".join(named.get(token, token) for token in law.split())


def test_no_verdict_depends_on_a_name(index):
    rng = random.Random(1)
    for law in [*(copy for _, copy, _ in COPIES), *NEAR]:
        expected = index.find(law.split())
        for renamed in _renamed(law, rng):
            comparison = index.find(renamed.split())
            assert (comparison.found, comparison.law, comparison.points) == (expected.found, expected.law, expected.points), (law, renamed)


def test_a_law_is_found_whichever_variable_it_mentions_first(index):
    """The lookup takes the variables in the order in which the formula mentions them, so every order must lead to the law."""
    rng = random.Random(2)
    for law in LAWS.values():
        names = sorted({token for token in law.split() if token[0] == "x"})
        for order in itertools.permutations(names) if len(names) <= 5 else (rng.sample(names, len(names)) for _ in range(200)):
            mentioned = " ".join(["+"] * (len(order) - 1) + list(order))
            assert _find(index, f"+ * 0 {mentioned} {law}") == H.EVERYWHERE, (law, order)


# Copies and near-copies that the comparison by form (`nameless`) passes.
PASSED_BY_FORM = [copy for name, copy, kind in COPIES if (name, kind) in {
    ("square", "another spelling"), ("square", "scaled, shifted, renamed and rewritten")}] + [COPIES[2][1]]
NEAR_PASSED_BY_FORM = [NEAR[3], NEAR[6], NEAR[7]]


def test_the_comparison_by_value_makes_the_difference(values):
    nameless = _register(_catalog("nameless"), LAWS)
    for law in PASSED_BY_FORM:
        assert not _held(nameless, law) and _held(values, law), law
    for law in NEAR_PASSED_BY_FORM:
        assert not _held(nameless, law) and not _held(values, law), law


@pytest.mark.parametrize("law", NEAR)
def test_a_near_copy_passes(index, law):
    assert _find(index, law) is None


def test_every_law_is_found_as_printed_renamed_and_scaled(index):
    rng = random.Random(0)
    for law in LAWS.values():
        names = sorted({token for token in law.split() if token[0] == "x"})
        renamed = dict(zip(names, rng.sample([f"x{i}" for i in range(1, 25)], len(names))))
        other = " ".join(renamed.get(token, token) for token in law.split())
        for copy in (law, other, f"+ -2.5 * 0.7 {other}", f"- 3 {other}"):
            assert _find(index, copy) == H.EVERYWHERE, copy


def test_equal_at_nine_tenths_of_the_points_has_its_own_name(index):
    shares = {bound: np.mean([a * np.tanh(a) - b > bound for a, b in np.random.default_rng(0).uniform(0.3, 2, (4000, 2))]) for bound in (-1.5, -0.3)}
    assert shares[-1.5] > 0.94 and 0.5 < shares[-0.3] < 0.6
    assert _find(index, "max - * x1 tanh x1 x2 -1.5") == H.MOSTLY
    assert _find(index, "max - * x1 tanh x1 x2 -0.3") is None


@pytest.mark.parametrize("effect, choices", [("1e-3", [(0, 1, 2)]), ("0.6e-9", [(0, 1, 2), (0, 1)]), ("1e-12", [(0, 1)])])
def test_a_variable_with_an_effect_near_the_tolerance_is_tried_both_ways(index, effect, choices):
    """Else a law and its copy, read at different points, may disagree on whether it matters."""
    reading, _ = H._reading(H.Formula(f"+ * cosh x1 x2 * {effect} x3".split(), index._operators), H.RARE, 64)
    assert reading.choices == choices


def test_it_does_not_matter_at_which_points_a_draw_differs(index):
    """a and b come from many points: a draw that differs at up to a tenth of them is found wherever they are."""
    seen = 0
    for law, bound in itertools.product([LAWS[name] for name in ("difference", "square", "wave", "saturation")], np.arange(1.86, 1.97, 0.02)):
        names = sorted({token for token in law.split() if token[0] == "x"})
        draw = f"+ {law} max x9 {bound:.2f}"
        columns, _ = H.Formula(draw.split(), index._operators).at_generic_points(0, 200)
        if np.mean(columns[len(names)] <= round(bound, 2)) >= H.MOST:
            seen += 1
            assert _find(index, draw) == H.MOSTLY, draw
    assert seen > 12


def test_equality_at_large_inputs_must_hold_at_small_ones(index):
    """Between 4 and 40 each draw equals the law, because a much larger term hides the rest or because the draw's bound is
    not reached. At smaller inputs, where it has few values or only one, it does not."""
    index = H.HeldOutValues(index._operators)
    for law, draw in (("+ sinh * 2 x2 cos * x1 cosh x1", "+ sinh * 2 x3 * 0.1 acosh / x4 4"), ("+ * x1 tanh x1 cos x1", "max 7 + * x1 tanh x1 cos x1")):
        index.add(law.split())
        assert _find(index, law) == H.EVERYWHERE and _find(index, draw) is None


def test_a_large_constant_beside_small_values_changes_no_verdict(index):
    """The constant takes most digits from the law where the law is small. Whether that is seen decides which points count,
    how exactly they must agree, and in which range a draw is read."""
    index = H.HeldOutValues(index._operators)
    for law in ("* * * pow x1 22 - pow x1 2 1 - pow x1 4 1 - pow x1 10 1", "* pow x1 40 - pow x1 3 1", "+ pow x1 36 x1"):
        index.add(law.split())
        for a, b in itertools.product(("1e-4", "2e-6", "3e-7", "1e-7", "1e-8", "1e-9"), ("0.7", "3.5", "40.1")):
            draw = f"+ + * {a} {law.replace('x1', 'x7')} {b} - exp log x7 x7"
            assert _find(index, draw) == H.EVERYWHERE, draw
            assert _find(index, f"- / + * x9 + {b} * {a} {law.replace('x1', 'x7')} x3 x9 / x3 x9"), draw


def test_a_copy_with_values_at_a_part_of_the_points_is_found_wherever_they_are(index):
    index = H.HeldOutValues(index._operators)
    index.add("log x1".split())
    for bound in np.arange(0.1, 2.3, 0.1):                 # values below exp(-bound) only, for 2.2 at a fourth of 0.02 to 0.35
        assert _find(index, f"* 3 exp log - neg log x4 {bound:.1f}") == H.EVERYWHERE, bound


def test_only_ranges_in_which_both_have_values_are_compared(index):
    """The law has values at negative x1 only, its copy with the logarithm of the square everywhere."""
    comparison = index.find("* cosh x2 log pow x1 2".split())
    assert comparison.found == H.EVERYWHERE and comparison.range == 0
    assert comparison.points and all(H.RANGES[r] is not None and H.RANGES[r][0] < 0 for r in comparison.points)


def test_two_constants_show_nothing(catalog):
    """With x1 and x2 exchanged the root has values where the law has none, and at equal inputs both are 0."""
    index = H.HeldOutValues(H.engine_operators(catalog.simplipy_engine))
    index.add("* x3 rootn - x1 x2 2".split())
    assert max(index.find("* x3 rootn abs - x1 x2 2".split()).points.values()) >= H.MOST_POINTS
    constant = H._Values(np.ones(50), np.zeros(50), 1.0, 0.0, False)
    assert H._agreement(constant, constant)[:2] == (None, 0)


def test_refusals_are_counted_by_finding(values, monkeypatch):
    values.holdout_values.refused.clear()
    assert _held(values, COPIES[2][1]) and _held(values, LAWS["difference"])
    assert dict(values.holdout_values.refused) == {H.EVERYWHERE: 1}      # the second is refused by its form
    monkeypatch.setattr(values, "_held_out_by_form", lambda *_: False)
    assert _held(values, "max - * x1 tanh x1 x2 -1.5") and _held(values, LAWS["difference"]) and not _held(values, NEAR[0])
    assert dict(values.holdout_values.refused) == {H.EVERYWHERE: 2, H.MOSTLY: 1}


def test_an_unknown_token_is_held_out_and_counted(values, monkeypatch):
    monkeypatch.setattr(values, "_held_out_by_form", lambda *_: False)
    values.holdout_values.refused.clear()
    assert _held(values, "- x1 theta")
    assert dict(values.holdout_values.refused) == {H.UNREADABLE: 1}


def test_a_division_by_zero_gives_no_value(index):
    """The operators give infinity for 1/0, of a sign that means nothing: 1/(x1 - x2) and -1/(x2 - x1) differ there."""
    columns = np.array([[1.0, 2.0, 2.0], [1.0, 1.0, 2.0]])
    for law in ("tanh inv - x1 x2", "tanh / 3 - x1 x2", "tanh pow - x1 x2 -2", "tanh rootn - x1 x2 -3", "+ x1 inv inv - x1 x2"):
        assert np.isfinite(H.Formula(law.split(), index._operators).evaluate(columns)[0]).tolist() == [False, True, False], law
    assert np.isfinite(H.Formula("exp neg exp x1".split(), index._operators).evaluate(np.array([[1e3]]))[0]).all()      # 1/inf is 0
    assert _find(index, "+ - * x1 tanh x1 x2 inv inv - x3 x3") is None


# ----------------------------------------------------------------------------------- laws with free constants, and lists

def test_a_law_with_free_constants_is_held_out_after_leaving_out_a_variable(catalog):
    catalog = _register(catalog, {"free": "* atan x1 sin * <constant> x2"})
    assert catalog.holdouts_by_form_only == (("laws: free", H.FREE_CONSTANTS),)
    assert _held(catalog, "* atan x1 sin * 2.5 x2")
    catalog.holdout_values.refused.clear()
    assert _held(catalog, "* atan x1 sin * 2.5 / + x2 x3 + / x3 x2 1")
    assert dict(catalog.holdout_values.refused) == {H.REDUCED: 1}
    assert not _held(catalog, "* atan x1 sin * 2.5 / + x2 x3 + / x3 x2 1.1")
    # x3 cancels, or a larger term hides it at some inputs only
    catalog = _register(catalog, {"free": "* atan x1 exp * <constant> x2"})
    assert _held(catalog, "* atan x1 exp * 94.4 / + x2 x3 + / x3 x2 1")
    comparison = catalog.holdout_values.find("+ x3 * atan x1 exp * 94.4 x2".split())
    assert comparison.idle == ("x3",) and not _held(catalog, "+ x3 * atan x1 exp * 94.4 x2")
    # x3 has an effect below 0.2, where 1 in its place gives no value: the draw is compared with itself, at points where it has one
    draw = "+ * atan x1 exp * 2.5 x2 * max 0 - 0.2 x3 log - x1 x3"
    assert catalog.holdout_values.find(draw.split()).idle == ("x3",) and not _held(catalog, draw)
    # asked by form only when a law with free constants has as many variables as the draw has left
    values = catalog.holdout_values
    assert values.without("* atan x1 sin * 2.5 / + x2 x3 + / x3 x2 1".split(), ("x3",), 0)
    assert values.without("+ x4 * atan x1 sin * 2.5 / + x2 x3 + / x3 x2 1".split(), ("x3",), 0) == []


@pytest.mark.parametrize("few", ["rootn - 0.03 abs sin * 100 x1 2", "acosh * 1.02 cos * 90 x2"])
def test_a_draw_with_values_at_single_points_only_is_compared_without_a_variable_that_cancels(catalog, few):
    """It has values at 3 % and at 6 % of the points, and in no group of neighbouring ones."""
    catalog = _register(catalog, {"free": "* atan x1 sin * <constant> x2"})
    for law, held in (("* atan x1 sin * 2.5 x2", {H.REDUCED: 1}), ("* atan x1 sinh * 2.5 x2", {})):
        draw = f"/ + {law} * x3 {few} + / * x3 {few} {law} 1"
        comparison = catalog.holdout_values.find(draw.split())
        assert (comparison.found, comparison.idle, comparison.range, comparison.groups) == (None, ("x3",), 0, 0)
        catalog.holdout_values.refused.clear()
        assert _held(catalog, draw) == bool(held) and dict(catalog.holdout_values.refused) == held


# Laws with free constants, with one to four variables.
FREE = {"one": "tanh * <constant> x1", "two": "* atan x1 sin * <constant> x2", "three": "+ * x1 x2 cosh * <constant> x3", "four": "* + x1 x2 exp * <constant> - x3 x4"}


def test_a_draw_whose_values_a_variable_that_cancels_restricts_gets_an_answer(catalog):
    """acosh has values above 1 and acos below."""
    assert _held(_register(catalog, dict(FREE)), "* x5 + * acosh x4 - * x4 acos x4 inv x1 1") is False


def test_every_formula_gets_an_answer(catalog):
    """Draws of all kinds: with variables that cancel, with values at few points, at none, or everywhere."""
    catalog = _register(catalog, FREE)
    assert set(catalog.holdout_values._free_forms) == {1, 2, 3, 4} and len(catalog.holdouts_by_form_only) == 4
    parts = [*(law.replace("<constant>", "1.7") for law in FREE.values()), "* x1 sinh x2", "/ x3 log x1", "+ x4 exp exp x2"]
    hidden = ["* x5 x6", "* x5 rootn - 0.03 abs sin * 100 x1 2", "+ x5 acosh * 1.02 cos * 90 x2", "* x5 log neg cosh x1", "* x5 log - x6 x2", "inv - x5 x5"]
    draws = [f"{first} {part} {other}" for part, other in itertools.product(parts, parts + hidden) for first in ("+", "*")]
    draws += [f"/ + {part} {other} + / {other} {part} 1" for part, other in itertools.product(parts, hidden)]
    without_groups = 0
    for draw in draws:
        assert catalog._held_out_by_value(draw.split()) in (True, False) and _held(catalog, draw) in (True, False), draw
        comparison = catalog.holdout_values.find(draw.split())
        without_groups += bool(comparison.idle) and comparison.groups == 0
    assert len(draws) > 200 and without_groups > 10


def test_a_variable_cancels_only_if_that_was_seen(index):
    """No range has ten points at which the first formula has a value."""
    for few, cancels in (("log neg cosh x1", False), ("log cosh x1", True)):
        formula = H.Formula(f"- + {few} x2 x2".split(), index._operators)
        assert H.HeldOutValues._cancel(formula, ["x2"], 0) == cancels


def test_only_the_forms_of_laws_with_free_constants_are_asked_after_leaving_out_a_variable(catalog):
    """The draw is no law with its own numbers. With 0 for x3 its canonical form is undefined, like that of a law without
    values; with 1, it is the form of a law that is compared by value."""
    laws = {"free": "* atan x1 exp * <constant> x2", "undefined": "* tanh x1 acosh 0.3", "shifted": "* atan x1 sinh x2"}
    catalog = _register(catalog, laws)
    assert ("laws: undefined", H.NO_VALUES) in catalog.holdouts_by_form_only
    draw = "* atan x1 sinh + 1.5 + x2 min 0 inv x3"
    comparison = catalog.holdout_values.find(draw.split())
    forms = [catalog.holdout_family_prototype(reduced) for reduced in catalog.holdout_values.without(draw.split(), comparison.idle, comparison.range)]
    assert comparison.found is None and ['float("nan")'] in forms and catalog.holdout_family_prototype(laws["undefined"].split()) == ['float("nan")']
    assert not _held(catalog, draw)


def test_free_constants_that_only_scale_and_shift_are_compared_by_value(catalog):
    catalog = _register(catalog, {"free": "+ <constant> * <constant> sin * x1 pow x2 3"})
    assert catalog.holdouts_by_form_only == ()
    assert _find(catalog.holdout_values, "- 2 * 3.1 sin / * x5 * x2 pow x3 3 x5") == H.EVERYWHERE


@pytest.mark.parametrize("law, copy", [
    ("* x2 min x1 <constant>", "* x2 min 1.2 / + x1 x9 + / x9 x1 1"),
    ("+ * x2 x3 abs + x1 <constant>", "+ * x2 x3 abs - / + x1 x9 + / x9 x1 1 1.2"),
    ("* tanh x2 max x1 neg <constant>", "* tanh x2 max 1.2 / + x1 x9 + / x9 x1 1")])
def test_constants_that_only_scale_at_some_of_their_values_are_free(catalog, law, copy):
    """With a small positive constant each law is only scaled and shifted by it."""
    catalog = _register(catalog, {"free": law})
    assert catalog.holdouts_by_form_only == (("laws: free", H.FREE_CONSTANTS),)
    assert _held(catalog, copy) and dict(catalog.holdout_values.refused) == {H.REDUCED: 1}


def test_the_numbers_for_free_constants_do_not_depend_on_names():
    assert H.fill_constants("+ <constant> * x3 <constant>".split())[1::3] == H.fill_constants("+ <constant> * x17 <constant>".split())[1::3]
    members = [float(H.fill_constants("* x1 <constant>".split(), member)[2]) for member in range(1, 60)]
    assert min(members) < -5 and max(members) > 5 and min(map(abs, members)) < 0.2


def test_a_frozen_problem_with_the_constants_it_is_tested_with(catalog):
    pool = _Pool({"tested": "* atan x1 sin * <constant> x2"})
    pool.problems[0].expression = "* atan x1 sin * 2.5 x2".split()
    catalog.clear_holdouts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        catalog.register_holdout_pool(pool)
    assert catalog.holdouts_by_form_only == ()
    copy = "+ * * atan x1 sin * 2.5 x2 pow cos x3 2 * * atan x1 sin * 2.5 x2 pow sin x3 2"
    assert _find(catalog.holdout_values, copy) == H.EVERYWHERE and _held(catalog, copy)
    assert _find(catalog.holdout_values, copy.replace("2.5", "2.6")) is None


def test_a_generative_catalog_as_a_pool(catalog):
    pool = _catalog("precise")
    pool.skeletons = {tuple(LAWS["square"].split())}
    catalog.clear_holdouts()
    catalog.register_holdout_pool(pool)
    copy = dict((name, copy) for name, copy, kind in COPIES if kind == "another spelling")["square"]
    assert catalog.holdouts_by_form_only == () and _find(catalog.holdout_values, copy) == H.EVERYWHERE and _held(catalog, copy)


def test_laws_without_values_are_listed_with_the_reason_and_the_build_warns(catalog):
    catalog.clear_holdouts()
    laws = {"fine": LAWS["difference"], "constant": "* 2 np.pi", "undefined": "* tanh x2 log - -1 pow x1 2", "free": "* atan x1 exp * <constant> x2"}
    with pytest.warns(RuntimeWarning, match=r"3 law\(s\) cannot be compared by value"):
        catalog.register_holdout_pool(_Pool(laws))
    assert catalog.holdouts_by_form_only == (
        ("laws: constant", H.CONSTANT), ("laws: undefined", H.NO_VALUES), ("laws: free", H.FREE_CONSTANTS))
    assert pickle.loads(pickle.dumps(catalog)).holdouts_by_form_only == catalog.holdouts_by_form_only
    catalog.clear_holdouts()
    assert catalog.holdouts_by_form_only == () and len(catalog.holdout_values) == 0


def test_a_law_without_values_at_ordinary_inputs_is_compared_at_those_of_its_problem(values):
    elsewhere = values.holdout_values._elsewhere
    assert [key for key in elsewhere if key[0] != LAWS["narrow"]] == [
        (LAWS["tiny"], "own"), (LAWS["tiny"], "decades"), (LAWS["decades"], "decades")]
    own, decades = elsewhere[LAWS["tiny"], "own"][0], elsewhere[LAWS["tiny"], "decades"][0]
    assert own[:, 1].min() >= 10 and own[:, 1].max() <= 1000 and decades[:, 1].min() < 1e-3 and decades[:, 1].max() > 1e3


PHASE = "acos * sin / * x7 x2 {}e-38 cos / * x7 x2 {}e-38"        # with 7.4 a copy of acos(sin(x1 * x2 / 3.7e-38) / 2)


def test_a_law_with_values_at_its_own_inputs_only(catalog):
    """At any other inputs the argument of the sine has no digit after the point."""
    law = "acos / sin / * x1 x2 3.7e-38 2"
    catalog = _register(catalog, {"phase": law})
    assert catalog.holdouts_by_form_only == (("laws: phase", H.ROUNDED_AWAY),)
    own = np.random.default_rng(0).uniform((1e-20, 1e-18), (5e-20, 5e-18), (50, 2))
    catalog = _register(catalog, {"phase": law}, {"phase": own})
    assert catalog.holdouts_by_form_only == () and [kind for _, kind in catalog.holdout_values._elsewhere] == ["own"]
    assert _find(catalog.holdout_values, PHASE.format(7.4, 7.4)) == H.EVERYWHERE and _find(catalog.holdout_values, PHASE.format(7.41, 7.41)) is None


def test_a_law_that_is_not_found_at_its_own_inputs_is_compared_at_the_usual_ones(index):
    """There x3 has an effect only at its own size, 1e40, and x4 and x8 only near 1: they have no place in which they surely cancel."""
    law = "- + * {} tanh {} + {} + {} {} * 1e-40 * {} max 1 + 0.05 max {} {}"
    inputs = dict(zip([f"x{k}" for k in range(1, 9)], np.random.default_rng(0).uniform(0.5, 3, (8, 100))))
    inputs.update(x3=1e40 * inputs["x3"], x4=inputs["x4"] / 3, x8=inputs["x8"] / 3)
    index = H.HeldOutValues(index._operators)
    assert index.add(law.format("x6", "x7", "x1", "x2", "x5", "x3", "x4", "x8").split(), lambda: inputs) is None
    assert [kind for _, kind in index._elsewhere] == ["own"]
    for variables in (("x6", "x7", "x1", "x2", "x5", "x3", "x4", "x8"), ("x1", "x4", "x3", "x2", "x7", "x8", "x5", "x6")):
        assert _find(index, law.format(*variables)) == H.EVERYWHERE


RAW = "/ {} - cosh * 7.3e-11 / x1 x2 1"      # with a constant that leaves it no value at the usual inputs


def test_a_law_without_usual_values_is_compared_without_its_idle_variables(index):
    index = H.HeldOutValues(index._operators)
    assert index.add(RAW.format("* x1 / + x2 x3 + / x3 x2 1").split()) is None
    assert [points.shape[1] for points, _ in index._elsewhere.values()] == [2]
    assert _find(index, RAW.format("* x2 x1")) == H.EVERYWHERE and _find(index, RAW.format("* x1 x1")) is None


def test_variables_without_an_effect_are_left_out_where_most_values_are_lost(index):
    """Over many decades a constant takes the digits from most values; the others still show that x4 has no effect."""
    index = H.HeldOutValues(index._operators)
    assert index.add("* asinh x1 - exp * 4.8e-17 x2 1".split()) is None and index._elsewhere
    copy = "* 1.1e17 * asinh x5 - exp * 4.8e-17 x3 1"
    for draw in (copy, f"- / + * x8 + 3.34 {copy} x4 x8 / x4 x8", f"- + + {copy} 0.99 x4 x4"):
        assert _find(index, draw) == H.EVERYWHERE, draw


def test_more_than_six_variables_without_usual_values(catalog):
    law = RAW.format("* x1 * x3 * x4 * x5 * x6 x7")
    catalog = _register(catalog, {"wide": law, "six": RAW.format("* x1 * x3 * x4 * x5 x6")})
    assert catalog.holdouts_by_form_only == (("laws: wide", H.TOO_WIDE),) and "6 variables" in H.TOO_WIDE
    assert _held(catalog, law)      # by its form


def test_registering_a_law_takes_as_long_whatever_is_registered(index, monkeypatch):
    """A law without values at the usual inputs is looked for right away, among itself and not among all others."""
    index = H.HeldOutValues(index._operators)
    apart, calls = H._apart, []
    monkeypatch.setattr(H, "_apart", lambda values: calls.append(1) or apart(values))
    for number in range(1, 21):
        assert index.add(RAW.replace("{}", "x1").replace("7.3", f"{6 + number / 10:.1f}").split()) is None
        assert len(calls) == number
    assert [len(keys) for keys, *_ in index._groups_elsewhere().values()] == [20] and len(calls) == 40
    index.add(RAW.format("x2").split())
    assert sum(len(keys) for keys, *_ in index._groups_elsewhere().values()) == 21 and len(calls) == 42      # one more is one more


def test_more_than_six_variables_of_which_one_counts_at_large_inputs_only(catalog):
    """It has no place in which x7 counts: at the usual inputs it is the rest of the law, and holds that out."""
    rest = "+ * x1 tanh * x2 x3 * x4 cosh * x5 x6"
    own = np.random.default_rng(0).uniform(1, 3, (400, 7)) * np.array([1, 1, 1, 1, 1, 1, 1e13])
    pool = _Pool({"wide": f"+ {rest} * 1e-13 x7"}, {"wide": own})
    pool.problems[0].variables = [f"x{number}" for number in range(1, 8)]
    catalog.clear_holdouts()
    catalog.register_holdout_pool(pool)
    assert catalog.holdouts_by_form_only == () and not catalog.holdout_values._elsewhere and _held(catalog, rest)


def test_the_orders_of_many_variables_are_tried_at_few_inputs_first(index, monkeypatch):
    index = H.HeldOutValues(index._operators)
    index.add(RAW.format("* x1 * x3 * x4 * x5 x6").split())
    calls, agreement = [], H._agreement
    monkeypatch.setattr(H, "_agreement", lambda *values: calls.append(1) or agreement(*values))
    assert _find(index, RAW.format("* x1 * x3 * x4 * x5 pow x6 2")) is None and not calls
    assert _find(index, "/ * x7 * x3 * x4 * x5 x6 - cosh * 7.3e-11 / x7 x9 1") == H.EVERYWHERE and len(calls) < 60       # of 720 orders


def test_inputs_may_come_with_a_later_pool(catalog):
    catalog = _register(catalog, {"tiny": LAWS["tiny"]})
    assert [kind for _, kind in catalog.holdout_values._elsewhere] == ["decades"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        catalog.register_holdout_pool(_Pool({"again": LAWS["tiny"]}, {"again": np.random.default_rng(0).uniform((1e10, 10), (1e12, 1000), (50, 2))}))
    assert [kind for _, kind in catalog.holdout_values._elsewhere] == ["decades", "own"] and len(catalog.holdout_values) == 1


# ------------------------------------------------------------------------------ copies that are hard to find, and known gaps

RATIO = "/ 91300000 7043"        # a large constant, written as a ratio
SMALL, LARGE, ANY = (0.1, 1.0), (300.0, 2000.0), (1.0, 5.0)
# what it is: (law, bounds of its problem's inputs or None, a copy).
HARD = {
    "a steep decay": (f"* atan x3 inv cosh / * {RATIO} x1 x2", (SMALL, LARGE, (0.1, 10.0)),
                      f"/ * 2 atan x3 + exp / * {RATIO} x1 x2 exp / * neg {RATIO} x1 x2"),
    "a steep decay with one variable twice": (f"* sinh / x2 900 inv cosh / * {RATIO} x1 x2", (SMALL, LARGE),
                                              f"/ * 2 sinh / x2 900 + exp / * {RATIO} x1 x2 exp / * neg {RATIO} x1 x2"),
    "a steep step times its place": (f"* x2 inv + exp / * {RATIO} - x1 x2 x3 1", (SMALL, SMALL, LARGE), f"* x2 / + tanh / * / {RATIO} 2 - x2 x1 x3 1 2"),
    "a steep decay from its place": (f"+ x2 inv - exp / * {RATIO} - x1 x2 x3 1", ((0.2, 1.0), (1e-3, 0.1), LARGE),
                                     f"+ x2 / + inv tanh / * / {RATIO} 2 - x1 x2 x3 -1 2"),
    "a sum over a steep growth": (f"/ + x1 x2 + 1 * x2 cosh / * {RATIO} x3 x4", (ANY, ANY, SMALL, LARGE),
                                  f"/ + x1 x2 + 1 * / x2 2 + exp / * {RATIO} x3 x4 exp / * neg {RATIO} x3 x4"),
    "a power times a steep growth": ("* pow x1 3 - cosh / * 12963.2 x2 x3 1", ((1e-4, 1e-3), SMALL, LARGE),
                                     "* 2 * pow x1 3 pow sinh / * 6481.6 x2 x3 2"),
    "a power over a steep growth": ("/ * 3.3e-62 pow x1 4 - cosh / * 7.3e-11 x1 x2 1", ((1e12, 1e15), LARGE),
                                    "* 1.65e-62 * pow x1 4 pow sinh / * 3.65e-11 x1 x2 -2"),
    "a variable that cancels, at inputs of the law's own": ("/ * 3.3e-62 pow x1 4 - cosh / * 7.3e-11 x1 x2 1", ((1e12, 1e15), LARGE),
                                                            "* / tanh x1 - 1 / 2 + 1 exp * 2 x1 / * 3.3e-62 pow x3 4 - cosh / * 7.3e-11 x3 x2 1"),
    "a copy with values at few of the law's inputs": (
        "/ acosh x3 - exp / * 7.3e-11 x1 x2 1", None,
        "* / acosh x3 - exp / * 7.3e-11 x1 x2 1 * exp - log - x3 1 log - x3 1 exp - log - x2 1 log - x2 1"),
    "a variable that cancels above 1, at small inputs": (
        "* tanh x2 - exp * 1e25 x1 1", ((1e-26, 1e-24), (1e-9, 1e-7)), "* * tanh x2 - exp * 1e25 x1 1 exp - log - x3 1 log - x3 1"),
    "a variable that cancels at small sizes only, for rounding": (
        "* tanh x2 - exp * 1e25 x1 1", ((1e-26, 1e-24), (1e-9, 1e-7)), "* tanh x2 - exp * 1e25 - + x1 x3 x3 1"),
    "a steep step": ("* tanh x2 inv + exp * 200 - x2 x1 1", None, "/ * tanh x2 + tanh * 100 - x1 x2 1 2"),
    "a steeper step times a variable": ("/ x3 + exp * 2000 - x2 x1 1", None, "/ * x3 + tanh * 1000 - x1 x2 1 2"),
    "a step at a number": ("/ sinh x2 + exp * 124.8 - 1.47 x1 1", None, "/ * sinh x2 + tanh * 62.4 - x1 1.47 1 2"),
    "a step above most of a range": ("/ atan x1 + 1 exp * 54 - 3.1 x1", None, "/ * atan x1 + tanh * 27 - x1 3.1 1 2"),
    "a variable matters in another range only": ("+ * sinh x2 exp / -50 x1 * x3 log pow - x2 2.1 2", None, "+ * sinh x2 exp / -50 x1 * 2 * x3 log - x2 2.1"),
    "a pole at equal inputs": ("+ x1 * x2 tanh / 1.5 - x3 x4", None, "- + x1 / * 2 x2 + exp / 3 - x4 x3 1 x2"),
    "0/0 at equal inputs": ("+ x1 + x2 + x3 x4", None,
                            "+ / + * pow x1 4 * inv - x1 x3 inv - x1 x4 * pow x2 4 * inv - x2 x3 inv - x4 x2 - x1 x2 "
                            "/ + * pow x3 4 * inv - x1 x3 inv - x2 x3 * pow x4 4 * inv - x1 x4 inv - x4 x2 - x3 x4"),
    "0/0 at three pairs of equal inputs": ("* tanh * 1.3 + x5 x6 * + x1 x2 + x3 x4", None,
                                           "* tanh / * 1.3 - pow x5 2 pow x6 2 - x5 x6 * / - pow x1 2 pow x2 2 - x1 x2 / - pow x3 2 pow x4 2 - x3 x4"),
    "one variable above 1, another below": ("- + acosh x1 * 2 * x3 + * 5 x4 x5 asin x2", None,
                                            "- - - + acosh x1 pow + x3 + * 5 x4 x5 2 asin x2 pow x3 2 pow + * 5 x4 x5 2"),
    "the best range does not settle the order": ("+ x1 / acosh x2 x3", None,
                                                 "+ x1 / acosh x2 - - + x3 pow cosh x3 2 log * 2.33 exp pow sinh x3 2 0.1541317324223908"),
    "0 where any of three pairs are equal": ("* pow x7 1.3 * - x1 x2 * - x3 x4 - x5 x6", None, "* exp * 1.3 log x7 * - x1 x2 * - x3 x4 - x5 x6"),
    "digits at large inputs only": ("* 3.1e-12 * tanh / x2 1e3 pow x1 2", None, "+ * 3.1e-12 * tanh / x2 1e3 pow x1 2 - tanh x3 - 1 / 2 + 1 exp * 2 x3"),
    "values at large inputs only": ("* x2 - 1 tanh / 5e3 x1", None, "/ * 2 x2 + 1 exp / 1e4 x1"),
}


@pytest.mark.parametrize("law, bounds, copy", HARD.values(), ids=HARD)
def test_a_copy_that_is_hard_to_find(catalog, law, bounds, copy):
    rng = np.random.default_rng(3)
    own = None if bounds is None else {"law": np.column_stack([np.exp(rng.uniform(*np.log(pair), 400)) for pair in bounds])}
    pool = _Pool({"law": law}, own)
    if own:
        pool.problems[0].variables = [f"x{position + 1}" for position in range(len(bounds))]
    catalog.clear_holdouts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        catalog.register_holdout_pool(pool)
    assert catalog.holdouts_by_form_only == ()
    for draw in (law, copy, f"+ 0.3 * -1.7 {copy}"):
        assert _find(catalog.holdout_values, draw) is not None and _held(catalog, draw), draw


def _own(*bounds, signs=(1, 1, 1), rows=400):
    rng = np.random.default_rng(3)
    return {f"x{position}": sign * np.exp(rng.uniform(*np.log(pair), rows)) for position, (pair, sign) in enumerate(zip(bounds, signs), start=1)}


def _alone(index, law, own=None):
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split(), own and (lambda: own)) is None
    return index


@pytest.mark.parametrize("low, high", [(0.0, 0.1), (0.05, 0.15), (0.85, 0.95)])
def test_a_copy_with_values_in_one_band_of_the_law_is_found_at_the_inputs_of_its_problem(index, low, high):
    """A tenth of the inputs: none of the first groups of points lies there, some of the further ones do."""
    law, own = "* tanh x2 - exp * 1e25 x1 1", _own((1e-26, 1e-24), (1e-9, 1e-7))
    low, high = np.quantile(np.tanh(own["x2"]) * np.expm1(1e25 * own["x1"]), (low, high))
    assert _find(_alone(index, law, own), f"+ {law} rootn min 0 * - {law} {low:.6g} - {high:.6g} {law} 2") == H.EVERYWHERE


@pytest.mark.parametrize("signs", [(-1, 1), (-1, -1)])
def test_a_variable_that_cancels_may_need_positive_values_where_the_law_has_negative_ones(index, signs):
    index = _alone(index, "* tanh x2 - exp * 1e25 x1 1", _own((1e-26, 1e-24), (1e-9, 1e-7), signs=signs))
    assert _find(index, "* tanh x2 - exp * 1e25 - + x1 exp log x3 x3 1") == H.EVERYWHERE


def test_a_variable_with_an_effect_at_large_inputs_does_not_cancel(index):
    """The law has values at large inputs only; x9 has an effect there, and none at 1.5 to 5, where variables that cancel are tried."""
    index = _alone(index, "acos * 8e-17 x1", _own((1.3e15, 1.1e16)))
    assert _find(index, "* acos * 8e-17 x1 + 1 tanh max 0 - x9 1000") is None


def test_a_law_of_which_a_constant_takes_the_digits_at_some_inputs_only_is_compared_at_the_usual_ones(index):
    index = _alone(index, "+ 3.162e+08 * x1 tanh x2", _own((1, 5), (0.5, 3)))
    assert not index._elsewhere and _find(index, "+ * x1 tanh x2 max 0 - x1 2.2") == H.EVERYWHERE       # equal between 0.3 and 2


@pytest.mark.parametrize("law, limit", [
    ("* x1 + x2 tanh * 3 x3", "rootn min 0 - sin * 131 x9 0.99 2"),             # values at about one in twenty x9
    ("* x1 + x2 tanh * 3 x3", "rootn min 0 - x8 36.4 2"),                       # values at x8 >= 36.4 only
    ("+ * x1 + x2 tanh * 3 x3 max 0 - -16 x4", "+ rootn min 0 - x9 5.978 2 rootn min 0 - sin * 131 x9 0.9 2")])
def test_the_range_that_shows_which_variables_matter_may_be_any(index, law, limit):
    assert _find(_alone(index, law), f"+ {law} {limit}") == H.EVERYWHERE


def _operators(index, draw):
    return sum(isinstance(step[0], H.Operator) for step in H.Formula(draw.split(), index._operators).steps)


CANCELS = "* atan x3 inv cosh / * / 91300000 7043 x1 x2", "* {} * exp - log x8 log x8 exp - log x9 log x9"      # a law, and a copy of it


@pytest.mark.parametrize("limit, found", [(243, H.TOO_LONG), (244, H.EVERYWHERE)])
def test_the_tries_at_the_inputs_of_a_law_are_counted(index, monkeypatch, limit, found):
    """144: three choices of the law's variables in six orders, four sizes of those that cancel, two kinds of inputs. And 100 for the proof. Each
    try counts once for every operator, so a longer copy with these tries is above a limit that the short one keeps."""
    law, copy = CANCELS[0], CANCELS[1].format(CANCELS[0])
    index = _alone(index, law, _own((0.1, 1), (300, 2000), (0.1, 10)))
    monkeypatch.setattr(H, "OPERATIONS", limit * _operators(index, copy))
    assert _find(index, copy) == found
    longer = f"* {copy} exp - log atan x3 log atan x3"
    assert _operators(index, longer) == _operators(index, copy) + 4 and _find(index, longer) == H.TOO_LONG


@pytest.fixture
def counted(monkeypatch):
    """The operations counted so far, after every step of a search."""
    counts, take = [], H._Tries.take
    monkeypatch.setattr(H._Tries, "take", lambda tries, more: (take(tries, more), counts.append(tries.count))[0])
    return counts


def test_a_hundred_laws_of_six_variables_leave_a_copy_with_eight_below_the_limit(index, counted):
    """720 orders, seven sizes of the two that cancel, and 100 for the proof. The laws compared at inputs of their own add up."""
    law = RAW.format("* x3 + x4 * x5 + x6 tanh * x1 x2")
    index = _alone(index, law)
    assert [points.shape[1] for points, _ in index._elsewhere.values()] == [6]
    copy = f"* {law} * exp - log x7 log x7 exp - log x8 log x8"
    assert _find(index, copy) == H.EVERYWHERE and counted[-1] == (720 * 7 + 100) * _operators(index, copy)
    assert 100 * counted[-1] < H.OPERATIONS


def test_the_limit_does_not_depend_on_the_names_of_the_variables(index, counted):
    law, copy = CANCELS[0], CANCELS[1].format(CANCELS[0])
    index = _alone(index, law, _own((0.1, 1), (300, 2000), (0.1, 10)))
    names = ["x1", "x2", "x3", "x8", "x9"]
    for others in itertools.islice(itertools.permutations(names), 0, None, 7):
        counted.clear()
        assert _find(index, " ".join(dict(zip(names, others)).get(token, token) for token in copy.split())) == H.EVERYWHERE
        assert counted[-1] == 244 * _operators(index, copy)


@pytest.mark.parametrize("draw, found", [
    ("+ rootn min 0 - x1 x2 2 rootn min 0 - x2 x3 2", None),                                        # 0 where x1 >= x2 >= x3, and no value elsewhere
    ("+ 2.5 + rootn min 0 - x1 x2 2 rootn min 0 - x2 x3 2", None),                                  # 2.5 there
    ("+ rootn min 0 - x1 x2 2 / - 1e11 x3 abs - 1e11 x3", H.TOO_LONG)])                             # 1, and -1 where x3 is above 1e11
def test_a_draw_that_is_constant_at_all_inputs_is_no_law_in_any_order(index, monkeypatch, draw, found):
    """None of the three has a variable with an effect at more than a fifth of the inputs. One with two values is compared: here that takes too long."""
    index = _alone(index, "* atan x3 inv cosh / * / 91300000 7043 x1 x2", _own((0.1, 1), (300, 2000), (0.1, 10)))
    assert _find(index, draw) is None and index._required_elsewhere(H.Formula(draw.split(), index._operators)) == ()
    monkeypatch.setattr(H, "OPERATIONS", 1)
    assert _find(index, draw) == found


def test_a_law_whose_search_at_its_own_inputs_takes_too_long_is_not_compared_by_value(index, monkeypatch):
    monkeypatch.setattr(H, "OPERATIONS", 1)
    own = _own((0.1, 1), (300, 2000), (0.1, 10))
    assert H.HeldOutValues(index._operators).add("* atan x3 inv cosh / * / 91300000 7043 x1 x2".split(), lambda: own) == H.TOO_LONG


def test_a_law_without_groups_is_not_stored(index):
    index = H.HeldOutValues(index._operators)
    assert index.add("- - + rootn * acos x2 log x2 2 tanh x1 x1 x5".split()) == H.TOO_FEW and len(index) == 0


def test_a_copy_without_values_at_the_inputs_of_the_problem_is_compared_over_the_decades(index):
    """The problem's x1 lies above 0.1, the draw has values below 0.05 only. The usual inputs confirm what the decades show."""
    law = "* atan x3 inv cosh / * / 91300000 7043 x1 x2"
    index = _alone(index, law, _own((0.1, 1), (300, 2000), (0.1, 10)))
    assert _find(index, f"+ {law} rootn min 0 - 0.05 x1 2") == H.EVERYWHERE


def test_a_draw_is_not_dropped_after_two_groups_if_few_of_their_points_have_a_direction(index):
    """The draw differs from the law at 6 % of the inputs, and has no value at a quarter of them."""
    law, own = "* tanh x2 - exp * 1e25 x1 1", _own((1e-26, 1e-24), (1e-9, 1e-7))
    draw = f"+ + {law} * 1.16448e+09 max 0 * - {law} 1.17631e-09 - 2.03506e-09 {law} rootn min 0 * - {law} 1.7904e-08 - {law} 2.42475e-07 2"
    assert _find(_alone(index, law, own), draw) == H.MOSTLY


@pytest.mark.parametrize("law, limit", [
    ("+ x4 * 3.79e-10 pow x5 2", "- x4 * 1.6 x5"),
    ("+ rootn + * 5 x4 rootn * 2 x4 3 3 * 3.79e-10 * x5 tanh + x5 * pow x5 5 cosh x5", "- x4 * 1.6006228944830365 x5")])
def test_a_small_term_is_seen_where_the_law_has_values_and_the_draw_has_none(index, law, limit):
    assert _find(_alone(index, law), f"+ {law} rootn min 0 {limit} 2") == H.EVERYWHERE


def test_two_laws_that_differ_at_one_in_a_hundred_inputs_are_both_stored(index):
    """They differ between 24.16 and 24.56, at none of the first 200 points of the range from 4 to 40. The draw has values around there only."""
    law, index = "* x2 * tanh x3 log x1", H.HeldOutValues(index._operators)
    for stored in (f"+ {law} * 0.3 max 0 * - x1 24.16 - 24.556 x1", law):
        assert index.add(stored.split()) is None
    assert len(index) == 2 and index.find(f"+ {law} rootn min 0 * - x1 22.738 - 25.978 x1 2".split())[:2] == (H.EVERYWHERE, law)


def test_the_reason_of_a_law_with_many_variables_and_some_usual_values(index):
    law = "+ + x5 + x6 + x7 x8 + x10 acosh atanh + / - abs * 3.71453155 x4 x9 x10 1"
    assert H.HeldOutValues(index._operators).add(law.split()) == H.TOO_FEW


def test_a_law_registered_again_is_not_compared_again(index, monkeypatch):
    index = _alone(index, "* x1 tanh x2")
    monkeypatch.setattr(index, "_add", None)
    assert index.add("* x1 tanh x2".split()) is None


LOGS = "log(w - 1) - log(w^2 - 1) + log(w + 1)"                                              # 0, with values where w is above 1 only

# The examples in docs/holdout.md of what the key does not hold out, and of what it holds out though it is no copy: the law, the formula that is
# asked, and the bounds of x and y in the law's problem if the example is about these.
PASS = {
    "fewer than seven digits": ("1e-22*x^2*tanh(y)", "1e-22*x^2*tanh(y) + (tanh(z) - 1 + 2/(1 + exp(2*z)))"),
    "logarithms that take digits": ("1e-22*x^2*tanh(y)", f"law + {LOGS}"),
    "logarithms without values where the law has some": ("asin(x)*tanh(y)", f"law + {LOGS.replace('w', 'x')}"),
    "a function with its inverse": ("5*x + y*tanh(y) + 3", "sin(asin(5*x + y*(1 - 2/(1 + exp(2*y))) + 3))"),
    "whole numbers that rounding leaves no whole ones": ("y*(2*x + (-1)^x)", "y*(2*x + (-1)^(sqrt(x)^2*tanh(y)/(1 - 2/(1 + exp(2*y)))))"),
    "values only where x has no effect": ("log(y) + tanh(20*x)", "log(y) + tanh(20*x) + sqrt(min(0, x - 2))"),
    "values only where x, y and z have no effect": ("w + tanh(12 + x/(1 - y - z))", "w + tanh(12 + exp(log(x) - log(1 - y - z)))"),
    "a term as small as the tolerance, and a limit": ("cbrt(5*x + cbrt(2*x)) + 3.79e-10*y*tanh(y + y^5*cosh(y))", "law + sqrt(min(0, w - 1.97))"),
    "few values": ("sqrt(x - atanh(x))", "law + sqrt(min(0, -0.7 - x))"),
    "values in one band": ("acos(8e-17*x)", "s + sqrt(min(0, (s - 1)*(1.1 - s)))", (1.3e15, 1.1e16)),
    "a large number": ("x*(exp(4e18*y) - 1)", "2*x*exp(2e18*y)*sinh(2e18*y)"),
    "values only where a term of the law has no effect": ("x*tanh(x) + max(0, 1 - y)", "x*tanh(x) + sqrt(min(0, y - 1))"),
    "without a term near the tolerance": ("x*tanh(x) - y + 6e-11*z^2", "x*tanh(x) - y"),
    "a division by an infinity": ("x*y^2", "x*y^2 + 1/(1/(x - abs(x)))"),
    "digits at the inputs of the problem only": ("y*sinh(1e-20*x)", "y*(exp(2e-20*x) - 1)/(2*exp(1e-20*x))", (1e19, 3e20), (1, 5)),
    "a difference of squares": ("1e-30*x*tanh(y)", "((1e-30*x + tanh(y))^2 - (1e-30*x - tanh(y))^2)/4", (1e29, 1e31), (0.1, 5)),
    "a wrong value where inputs are equal": ("tanh(w) + sqrt((x - y)^2 + z^2)", "1 - 2/(1 + exp(2*w)) + (x - y)/cos(atan2(z, x - y))"),
    "a variable that cancels": ("log(1e-9*exp(-y)*(exp(1e-20*x) - 1))", f"log(1e-9*exp(-y)*(exp(1e-20*x) - 1) + {LOGS})", (1e19, 3e20), (0.1, 5)),
    "values beyond 1e100": ("x*(1e150*tanh(y) + 3e149)", "x*(1.3e150 - 2e150/(1 + exp(2*y)))"),
    "values only where another law has none": ("f + sqrt(min(0, x + 19.2))", "f + sqrt(min(0, -14 - x)) + 3*max(0, -19.2 - x)"),
}
NO_COPIES = {
    "equal in one range": ("x*tanh(y)", "x*tanh(y) + 3*exp(-90*z)"),
    "the form of a law with free constants": ("tanh(<constant>*x) + <constant>*y", "tanh(2*x) + 3*y*abs(z)/z"),
}
NAMES = {"f": "(y + z)*(v + w*x)", "s": "acos(8e-17*x)"}
# What the page says about an example: what a formula is equal to at some inputs.
READINGS = {"-x", "w + 1", "abs(z)", "1e-20*x*y", "tanh(2*x) + 3*y"}


def _tokens(engine, text, **names):
    """The tokens of a formula as the page writes it, with x, y, z, w and v for the variables."""
    for name, meaning in {**NAMES, **names}.items():
        text = re.sub(rf"\b{name}\b", lambda _: f"({meaning})", text)
    arity, stack = {**engine.operator_arity, "sqrt": 1, "cbrt": 1}, []
    for token in reversed(engine.read_infix(re.sub(r"\b[v-z]\b", lambda name: f"x{'xyzwv'.index(name[0]) + 1}", text))):
        parts = list(itertools.chain(*(stack.pop() for _ in range(arity.get(token, 0)))))
        stack.append(["rootn", *parts, "2" if token == "sqrt" else "3"] if token in ("sqrt", "cbrt") else [token, *parts])
    return " ".join(stack.pop())


def _ask(catalog, law, formula, *bounds):
    """Whether the whole key, by value and by form, holds out the law and the formula if this is the only law; after ``f`` if it is written with it."""
    engine, own = catalog.simplipy_engine, _own(*bounds, (1, 2))
    laws = {**({"f": _tokens(engine, "f")} if re.search(r"\bf\b", law) else {}), "law": _tokens(engine, law)}
    _register(catalog, laws, {"law": np.stack([own["x1"], own["x2"]], axis=1)} if bounds else None)
    return _held(catalog, laws["law"]), _held(catalog, _tokens(engine, formula, law=law))


@pytest.mark.parametrize("example", PASS.values(), ids=PASS)
def test_what_the_docs_say_is_not_held_out(catalog, example):
    """Should one of these be held out one day, the sentence in docs/holdout.md goes."""
    assert _ask(catalog, *example) == (True, False)


@pytest.mark.parametrize("example", NO_COPIES.values(), ids=NO_COPIES)
def test_what_the_docs_say_is_held_out_though_it_is_no_copy(catalog, example):
    assert _ask(catalog, *example) == (True, True)


@pytest.mark.parametrize("start, end, examples", [
    ("What `values` does not hold out", "**Held out without being a copy.**", PASS), ("**Held out without being a copy.**", "**How many copies pass**", NO_COPIES)])
def test_every_formula_in_these_parts_of_the_docs_is_asked(start, end, examples):
    page = (Path(__file__).resolve().parent.parent / "docs" / "holdout.md").read_text(encoding="utf-8")
    named = {re.sub(r"\s+", " ", formula) for formula in re.findall(r"`([^`]+)`", page[page.index(start):page.index(end)])} - {"values"}
    asked = [text for law, formula, *_ in examples.values() for text in (law, formula)] + [f"{name} = {text}" for name, text in NAMES.items()]
    assert {formula for formula in named - READINGS if not any(formula in text for text in asked)} == set()
    assert {formula for _, formula, *_ in examples.values() if not any(part in formula for part in named - READINGS)} == set()


@pytest.mark.parametrize("plain_first", [True, False])
def test_which_of_two_laws_that_are_equal_where_both_have_values_comes_first(index, plain_first):
    """The draw has values at x1 <= -14 only, and differs from the plain law below -19.2, where the other one has none."""
    law, index = "* + x2 x3 + x4 * x5 x1", H.HeldOutValues(index._operators)
    for stored in (law, f"+ {law} rootn min 0 + x1 19.2 2")[::1 if plain_first else -1]:
        index.add(stored.split())
    draw = f"+ + {law} rootn min 0 - -14 x1 2 * 3 max 0 - -19.2 x1"
    assert (len(index), _find(index, draw)) == ((1, None) if plain_first else (2, H.EVERYWHERE))


def test_a_law_with_values_everywhere_may_be_held_out_by_its_form_only(index):
    """x4 has an effect at a quarter of the inputs between 200 and 5,000: the law is stored without it, and asked for with it."""
    assert H.HeldOutValues(index._operators).add("+ + * x1 tanh x2 max 0 - x3 1000 max 0 - x4 3800".split()) == H.TOO_FEW


# --------------------------------------------------------------------------------------- what the numbers of the method do

def _agreement(g, f, g_error=0.0, f_error=0.0):
    def values(y, error):
        return H._Values(y, np.broadcast_to(np.asarray(error, dtype=float), y.shape), *H._spread(y[np.isfinite(y)]), False)
    return H._agreement(values(g, g_error), values(f, f_error))[:2]


def test_how_many_points_must_agree():
    """Nine tenths, but with fewer than 100 points in common all; and with fewer than ten nothing is shown."""
    f = np.random.default_rng(0).normal(size=1000)
    differ = np.arange(1000) % 100 < 8                                      # 8 % of the points
    assert _agreement(np.where(differ, 9.0, 3 * f + 1), f) == (H.MOSTLY, 1000)
    assert _agreement(np.where(differ, 9.0, 3 * f + 1)[:100], f[:100]) == (H.MOSTLY, 100)
    assert _agreement(np.where(differ, 9.0, 3 * f + 1)[:99], f[:99]) == (None, 99)
    assert _agreement(np.where(np.arange(1000) % 100 < 12, 9.0, 3 * f + 1), f) == (None, 1000)
    assert _agreement(3 * f[:10] + 1, f[:10]) == (H.EVERYWHERE, 10) and _agreement(3 * f[:9] + 1, f[:9]) == (None, 9)


@pytest.mark.parametrize("bound, found", [(-1.3, H.MOSTLY), (-1.0, None)])
def test_a_draw_that_differs_at_a_seventh_of_the_points_is_no_copy(index, bound, found):
    a, b = np.random.default_rng(0).uniform(0.3, 2, (2, 4000))
    assert np.mean(a * np.tanh(a) - b > bound) == pytest.approx({-1.3: 0.93, -1.0: 0.86}[bound], abs=0.02)
    assert _find(index, f"max - * x1 tanh x1 x2 {bound}") == found


def test_b_comes_from_the_more_exact_half_of_the_points():
    """Rounding moves 55 of 100 values by up to 1e-7, all the same way; the other 45 are exact."""
    f = np.random.default_rng(1).normal(size=100)
    error = np.where(np.arange(100) < 55, 1e-7, 0.0)
    assert _agreement(2 * f + 1 + error, f, error) == (H.EVERYWHERE, 100)
    assert _agreement(2 * f + 1 + np.where(np.arange(100) < 12, 1e-7, 0.0), f) == (None, 100)


def test_the_slope_comes_from_the_points_that_show_one():
    """On the flat part of a step, where 85 of 100 values lie, rounding leaves the draw two values, and slopes between them that are too large."""
    rng = np.random.default_rng(2)
    f = np.concatenate([rng.uniform(0, 5e-17, 85), rng.uniform(0.1, 0.9, 15)])
    g = 3 * f + 1
    assert len(np.unique(g[:85])) == 2 and _agreement(g, f, 5e-16) == (H.EVERYWHERE, 100)
    assert _agreement(g + 1e-3 * f ** 2, f, 5e-16)[0] is None


def test_equality_at_few_points_of_an_earlier_range_counts(index):
    """Between 1.5 and 6 the draw equals the law; between 0.3 and 2 it has values at 20 of 200 points, and there it differs."""
    index = H.HeldOutValues(index._operators)
    index.add("* x1 tanh x2".split())
    differs = "+ * x1 tanh x2 * max 0 - 2 x1 exp * 0.5 log - x1 1.9"
    assert H.FEWEST_POINTS <= np.isfinite(H.Formula(differs.split(), index._operators).at_generic_points(0, 200)[1].y).sum() < H.MOST_POINTS
    assert _find(index, differs) is None and _find(index, "+ * x1 tanh x2 * 0 log - x1 1.9") == H.EVERYWHERE


@pytest.mark.parametrize("law, copies, near", [
    ("rootn - x8 atanh x8 2",                                               # x8 between -1 and 0: at 17 % of the points of one range
     ("rootn + x3 * 0.5 log / - 1 x3 + 1 x3 2", "- 3 * 2 pow - x1 atanh x1 1/2"),
     ("rootn - x3 * 1.01 atanh x3 2", "rootn - x3 sinh x3 2", "rootn neg atanh x3 2", "rootn neg x3 2", "atanh x3")),
    ("asin + x4 / + x2 + x5 + x8 exp x5 x1",                                # a sine between -1 and 1: at 20 %
     ("asin + x1 / + + x2 x3 + x4 exp x3 x5", "acos + / + x2 + + x3 exp x3 x4 x5 x1"),
     ("asin + x1 / + x2 + * 1.01 x3 + x4 exp x3 x5", "asin + x1 / + x2 + x4 exp x3 x5", "asin + x1 / + x2 + x3 + x4 cosh x3 x5", "asin + x1 / exp x3 x5")),
    ("inv * x5 + 71.7 + acosh * -2 x8 * 10.9 asin x7",                      # the logarithm has no digits left at most of 24 decades
     ("inv * x3 + 71.7 + acosh - log * 2.85 exp * -2 x1 1.0473189942805592 * 10.9 asin x2",),
     ("inv * x3 + 71.7 + acosh * -2.02 x1 * 10.9 asin x2", "inv * x3 + 71.7 * 10.9 asin x2", "inv x3")),
    ("- / asin x2 x1 * x1 pow - log x2 / x2 x1 1/3",                        # over 24 decades one of the two terms is all there is
     ("- * x3 pow - log x4 / x4 x3 1/3 / asin x4 x3",),
     ("- / asin x2 x1 * x1 pow - log x2 / x2 x1 1/4", "* x1 pow - log x2 / x2 x1 1/3", "/ asin x2 x1"))])
def test_a_law_with_values_at_few_of_the_usual_inputs(index, law, copies, near):
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split()) is None
    for draw in (law, *copies):
        assert _find(index, draw) == H.EVERYWHERE, draw
    for draw in near:
        assert _find(index, draw) is None, draw


# Which of the laws in data/holdout_values_laws.txt, all drawn by the package's own prior, and of these are not compared by value.
BY_FORM = {
    "+ x10 acosh atanh + / - abs * 3.71453155 x4 x9 x10 1": H.TOO_FEW,
    "- - + rootn * acos x2 log x2 2 tanh x1 x1 x5": H.TOO_FEW,
    "/ * x4 inv pow - acosh atanh x6 / 2 x9 1/4 * x1 x8": H.TOO_FEW,
    "acos / sin / * x1 x2 3.7e-38 2": H.ROUNDED_AWAY,
    "/ * x1 * x3 * x4 * x5 * x6 x7 - cosh * 7.3e-11 / x1 x2 1": H.TOO_WIDE,
    "* tanh x2 log - -1 pow x1 2": H.NO_VALUES,
    "+ x3 * x1 + 1e200 cosh x2": H.TOO_LARGE,
    "* atan x1 exp * <constant> x2": H.FREE_CONSTANTS,
    "/ tanh 2 np.pi": H.CONSTANT}


def test_exactly_these_laws_are_held_out_by_their_form_only(index):
    """A law that joins them is lost for the comparison by value. 25 of the drawn ones have values at few of the usual inputs."""
    with open(os.path.join(os.path.dirname(__file__), "data", "holdout_values_laws.txt"), encoding="utf-8") as handle:
        laws = dict.fromkeys([*handle.read().splitlines(), *BY_FORM])
    assert len(laws) == 282
    alone = {law: H.HeldOutValues(index._operators) for law in laws}
    reasons = {law: index.add(law.split()) for law, index in alone.items()}
    assert {law: reason for law, reason in reasons.items() if reason is not None} == BY_FORM
    assert all(_find(alone[law], law) for law in laws if law not in BY_FORM)


HIDDEN = "+ inv acosh - inv pow atanh * x8 atanh x8 3 x8 * 1.86e-10 * x9 + acosh / * x6 * x9 x10 - x10 atanh rootn atan x6 4 1"


@pytest.mark.parametrize("law, found, reason", [
    # Values at 3 % of the points of one range: moving two of the four variables gives directions in enough groups, moving all does not.
    (HIDDEN, None, H.TOO_FEW),
    # Eleven variables with nearly the same weight: 39,916,800 orders, and the directions tell none of them apart.
    ("tanh " + "+ " * 10 + " ".join(f"* {1 + place * 1e-8:.12g} x{place + 1}" for place in range(11)), H.UNDECIDED, H.UNDECIDED)])
def test_a_law_that_is_not_found_as_it_stands_is_held_out_by_its_form_only(catalog, law, found, reason):
    _register(catalog, {"hidden": law})
    assert _find(catalog.holdout_values, law) == found
    assert catalog.holdouts_by_form_only == (("laws: hidden", reason),) and _held(catalog, law)


def test_a_law_in_two_pools_is_stored_once_and_listed_for_both(catalog):
    """The answer for a draw names the law, and not a pool. The list of the laws held out by their form only names every pool with the law."""
    laws, draws = {"hidden": HIDDEN, "plain": "- * x1 tanh x1 x2"}, ("+ 3 * 2 - * x5 tanh x5 x4", "- * x1 tanh x1 * x2 x2", HIDDEN)
    values = _register(catalog, laws).holdout_values
    stored, answers = len(values._laws), [values.find(draw.split())[:2] for draw in draws]
    assert answers == [(H.EVERYWHERE, laws["plain"]), (None, None), (None, None)]
    second = _Pool(laws)
    second.name = "more laws"
    catalog.register_holdout_pool(second)
    assert len(values._laws) == stored and [values.find(draw.split())[:2] for draw in draws] == answers
    assert catalog.holdouts_by_form_only == (("laws: hidden", H.TOO_FEW), ("more laws: hidden", H.TOO_FEW))
    assert all(_held(catalog, draw) for draw in (draws[0], HIDDEN))


def test_a_law_is_also_stored_without_a_variable_that_matters_rarely(index):
    """x2 has an effect where sin(7*x2) > 0.97, at 8 % of the points: a draw without x2 equals the law at the others."""
    index = H.HeldOutValues(index._operators)
    index.add("+ * x1 cosh x1 max 0 - sin * 7 x2 0.97".split())
    assert _find(index, "* x5 cosh x5") == H.MOSTLY


def test_a_third_of_the_groups_is_enough(index):
    """The draw differs from the law at 9 % of the points, and has another direction in every group that holds one of them."""
    for draw in ("+ - * x1 tanh x1 x2 max 0 - sin * 131 x2 0.96", "+ - * x1 tanh x1 x2 max 0 - sin * 152 x1 0.96"):
        assert _find(index, draw) == H.MOSTLY


def test_two_laws_that_differ_only_in_where_they_have_values_are_both_stored(index):
    index = H.HeldOutValues(index._operators)
    for law in ("* cosh x2 log neg x1", "* cosh x2 log abs x1"):
        index.add(law.split())
    assert len(index) == 2 and _find(index, "* cosh x2 log x1") == H.EVERYWHERE     # equals the second where the first has no value
    index.add("* cosh x4 / log pow x3 2 2".split())
    assert len(index) == 2                                                          # is the second


@pytest.mark.parametrize("laws", [("* cosh x2 log abs x1", "* cosh x2 log neg x1"), ("* cosh x2 log neg x1", "* cosh x2 log abs x1")])
def test_a_law_with_fewer_values_than_a_stored_one_is_stored_too(index, laws):
    """The draw differs from the first law at positive x3, where the second has no value."""
    index = H.HeldOutValues(index._operators)
    for law in laws:
        assert index.add(law.split()) is None
    assert len(index) == 2 and index.find("* cosh x4 + log abs x3 max 0 x3".split())[:2] == (H.EVERYWHERE, "* cosh x2 log neg x1")


@pytest.mark.parametrize("name", ["difference", "wave"])
def test_a_new_variable_may_take_the_values_away_in_one_range_and_be_idle_in_another(index, name):
    """Between 0.3 and 2 the draw has values at x9 >= 1.97 only, and there no other value of x9 to compare with. Between 4 and 40 x9 has no effect."""
    draw = f"+ {LAWS[name]} rootn min 0 - x9 1.97 2"
    assert _find(index, draw) == H.EVERYWHERE and _find(index, f"+ {draw} * 0.1 x9") is None


@pytest.mark.parametrize("first, second, draw", [
    ("* x1 x2", "+ * x1 x2 * x2 max 0 - x1 5", "+ * x1 + x3 max 0 - x3 5 rootn min 0 - x3 5.5 2"),
    ("+ tanh x1 cosh x2", "+ tanh abs x1 cosh x2", "+ - cosh x1 tanh x2 rootn min 0 neg x2 2")])
def test_two_laws_that_are_equal_in_one_range_and_differ_in_another_are_both_stored(index, first, second, draw):
    """Between 0.3 and 2 they are equal. The draw has values only where they differ, and is the second one."""
    for laws in ((first, second), (second, first)):
        index = H.HeldOutValues(index._operators)
        for law in laws:
            assert index.add(law.split()) is None
        assert len(index) == 2 and index.find(draw.split())[:2] == (H.EVERYWHERE, second)


@pytest.mark.parametrize("limit", ["- x1 0.021", "- 4900 x1"])
def test_a_law_with_a_few_more_values_than_a_stored_one_is_stored_too(index, limit):
    """They lie in none of the groups. A draw may have so few values itself that one of these counts."""
    index = H.HeldOutValues(index._operators)
    for law in (f"+ * x2 log x1 rootn min 0 {limit} 2", "* x2 log x1"):
        assert index.add(law.split()) is None
    assert len(index) == 2
    index.add(f"+ * x4 log x3 rootn min 0 {limit.replace('x1', 'x3')} 2".split())
    assert len(index) == 2                                                          # is the first


def test_a_law_is_left_out_only_if_a_draw_would_be_equal_to_the_stored_one_too(index):
    """They differ by about the tolerance: at 1,000 whole numbers it is a little larger than the difference, at the 200 of a draw a little smaller."""
    index = H.HeldOutValues(index._operators)
    for law in ("- pow 1.9 x1 pow -1 x1", "- pow 1.9 x1 * 0.9 pow -1 x1"):
        assert index.add(law.split()) is None and _find(index, law) == H.EVERYWHERE
    assert len(index) == 2


def test_a_law_is_stored_once_if_only_some_placements_have_values(index):
    """The share of the placements of the variables that have values in a group is stored in 32 bits, and compared in 32 bits."""
    index = H.HeldOutValues(index._operators)
    for law in ("* tanh x3 log - x1 x2", "* log - x1 x2 tanh x3"):
        index.add(law.split())
    shares = next(iter(index._tables.values())).share(0)
    assert len(index) == 1 and (shares != shares.astype(float).round(12)).any()


def test_a_draw_that_differs_from_a_law_by_less_than_the_tolerance_is_a_copy(index):
    """The last term is 6e-11 of the law's size at most of the points, and more than 1e-9 of its value where that is near 0."""
    index = H.HeldOutValues(index._operators)
    index.add("+ - * x1 tanh x1 x2 * 6e-11 pow x3 2".split())
    assert _find(index, "+ - * x5 tanh x5 x2 * 6e-11 pow x1 3") == H.EVERYWHERE
    assert _find(index, "+ - * x5 tanh x5 x2 * 6e-8 pow x1 3") is None


def test_a_law_with_values_at_large_negative_inputs(index):
    index = H.HeldOutValues(index._operators)
    assert index.add("+ * x2 log - neg x1 100 tanh x2".split()) is None
    assert _find(index, "+ * x2 / log pow + x1 100 2 2 tanh x2") == H.EVERYWHERE


def test_directions_near_0_and_near_pi_are_the_same():
    near = np.array([1e-7, np.pi - 1e-7])
    assert H._near(near, near[::-1]).all() and not H._near(near, np.array([np.pi - 1e-3, 1e-3])).any()
    table = H._Table(1)
    table.add(0, near[:1, None])
    assert list(table.like(H._stored(near[1:]))) == [0] and not len(table.like(H._stored(near[1:] - 1e-3)))


def test_a_free_constant_of_a_draw_gets_a_number(values, monkeypatch):
    monkeypatch.setattr(values, "_held_out_by_form", lambda *_: False)
    values.holdout_values.refused.clear()
    assert _held(values, f"+ <constant> * <constant> {COPIES[2][1]}") and dict(values.holdout_values.refused) == {H.EVERYWHERE: 1}
    assert not _held(values, f"+ <constant> * <constant> {NEAR[0]}")


def test_a_law_with_values_between_a_third_and_one_only(index):
    index = H.HeldOutValues(index._operators)
    law = "* acos x1 * acos x2 * acos x3 * acos x4 * acos x5 rootn - x6 0.36 2"
    assert index.add(law.split()) is None and not index._elsewhere
    comparison = index.find(law.split())
    assert comparison.found == H.EVERYWHERE and comparison.points[1] >= H.MOST_POINTS


# ------------------------------------------------------------------------------------- where the comparison is asked

BY_VALUE = ("* x1 tanh * 2 x2", "* x1 - 1 / 2 + exp * 4 x2 1")       # a law, and a copy that no other key holds out


def test_sampling_asks_by_value(monkeypatch):
    for family, held in (("nameless", False), ("values", True)):
        catalog = _register(_catalog(family), {"law": BY_VALUE[0]})
        monkeypatch.setattr(catalog.skeleton_sampler, "sample", lambda *_: BY_VALUE[1].split())
        skeleton, _, _ = catalog.sample_skeleton(new=True, decontaminate=False, rng=np.random.default_rng(0))
        assert _held(catalog, " ".join(skeleton)) == held
        if held:
            with pytest.raises(NoValidSampleFoundError):
                catalog.sample_skeleton(new=True, rng=np.random.default_rng(0))
        else:
            assert catalog.sample_skeleton(new=True, rng=np.random.default_rng(0))[0] == skeleton


@pytest.mark.parametrize("seed", [743, 1389, 1696, 2925])
def test_sampling_draws_with_values_at_single_points_only(seed):
    """Each of these draws has a variable without an effect, and no value in any group of neighbouring points."""
    operators = {"+": 10, "-": 10, "*": 10, "/": 5, "acosh": 6, "log": 6, "asin": 4, "exp": 8, "cosh": 4, "rootn": 4}
    sizes = {"n_operator_distribution": "length_proportional", "min_operators": 8, "max_operators": 12, "power": 1, "max_length": 30, "max_tries": 1}
    catalog = _register(_catalog(simplify=False, operator_weights=operators, sample_strategy={**sizes, "independent_dimensions": True}), FREE)
    skeleton, _, _ = catalog.sample_skeleton(new=True, rng=np.random.default_rng(seed))
    comparison = catalog.holdout_values.find(H.fill_constants(skeleton))
    assert comparison.idle and comparison.groups == 0


def test_the_derivation_prior_asks_by_value(monkeypatch):
    for family, held in (("nameless", False), ("values", True)):
        path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
        with open(path, encoding="utf-8") as handle:
            config = {**yaml.safe_load(handle), "type": "derivation", "holdout_family": family, "derivation": {"max_tries": 3}}
        catalog = _register(DerivationCatalog.from_config(config), {"law": BY_VALUE[0]})
        monkeypatch.setattr(catalog, "_draw_regimes", {}, raising=False)
        monkeypatch.setattr(catalog, "_draw_approximation", None, raising=False)
        monkeypatch.setattr(catalog, "draw_skeleton", lambda rng: BY_VALUE[1].split())
        if held:
            with pytest.raises(NoValidSampleFoundError):
                catalog.sample_skeleton(new=True, rng=np.random.default_rng(0))
            assert catalog.derivation_redrawn["held out"] == 3
        else:
            assert catalog.sample_skeleton(new=True, rng=np.random.default_rng(0))[0] == tuple(BY_VALUE[1].split())


def test_stored_skeletons_are_removed_by_value():
    for family, left in (("nameless", 2), ("values", 1)):
        catalog = _catalog(family)
        catalog.skeletons = {tuple(BY_VALUE[1].split()), ("cosh", "x1")}
        _register(catalog, {"law": BY_VALUE[0]})
        assert len(catalog.skeletons) == left and ("cosh", "x1") in catalog.skeletons


def test_a_law_from_a_file_is_compared_at_the_inputs_its_problem_declares(tmp_path):
    """At any others the argument of the sine has no digit after the point."""
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.safe_dump({"phase": {"prepared": "acos(sin(v1*v2/3.7e-38)/2)", "vars": {
        "v1": {"sample_type": ["uni", "pos"], "sample_range": [1e-20, 5e-20]}, "v2": {"sample_type": ["uni", "pos"], "sample_range": [1e-18, 5e-18]}}}}))
    catalog = _catalog(holdout_pools=[str(path)])
    assert catalog.holdouts_by_form_only == () and [kind for _, kind in catalog.holdout_values._elsewhere] == ["own"]
    assert _held(catalog, PHASE.format(7.4, 7.4)) and not _held(catalog, PHASE.format(7.41, 7.41))


# ------------------------------------------------------------------------------------------ inputs beside each other

def test_variables_that_share_a_value_lie_beside_each_other(index):
    """At equal inputs 1/(x3 - x4) has no value. 1e-8 of the range apart it is large, and has half of its digits left."""
    index = H.HeldOutValues(index._operators)
    for law, copy in (("/ x1 - x3 x4", "/ * x1 + x3 x4 - pow x3 2 pow x4 2"), ("* x3 / - pow x1 2 pow x2 2 - x1 x2", "* x3 + x1 x2")):
        assert index.add(law.split()) is None and _find(index, copy) == H.EVERYWHERE


def test_three_poles_at_once_are_the_limit(index):
    """Of any pair that stands out, one or two poles are left beside it. They take the digits from most groups: those that
    are left are enough."""
    law = "+ inv pow - x5 x6 2 + inv pow - x1 x2 2 inv pow - x3 x4 2"
    copy = "+ + inv + - pow x3 2 * 2 * x3 x4 pow x4 2 inv pow - x2 x1 2 inv pow - x6 x5 2"
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split()) is None and not index._elsewhere
    formula = H.Formula(law.split(), index._operators)
    beside, equal = (np.isfinite(H._all_directions(formula, range(6), np.zeros(6), 0, H.GROUPS, beside)[0]).mean() for beside in (H.BESIDE, 0))
    assert equal == 0 and 0.05 < beside < 0.5 and _find(index, copy) == H.EVERYWHERE


# ---------------------------------------------------------------------------------- whole numbers, and inputs of its own

@pytest.mark.parametrize("copy", [
    "* pow -1 x1 exp log cosh x2", "* pow -1 / + x1 x3 + / x3 x1 1 cosh x2", "* pow -1 - + x1 log + x2 1 log + x2 1 cosh x2"])
def test_a_law_with_values_at_whole_numbers_only(index, copy):
    """Beside a whole number (-1)**x has no value, and in a copy rounding takes some of the whole numbers, too."""
    index = H.HeldOutValues(index._operators)
    index.add("* pow -1 x1 cosh x2".split())
    assert _find(index, copy) == H.EVERYWHERE


def test_a_law_with_values_at_even_numbers_only(index):
    index = H.HeldOutValues(index._operators)
    index.add("+ rootn pow -1 x1 2 * x1 log x2".split())
    assert _find(index, "+ rootn pow -1 x1 2 / * x1 log pow x2 2 2") == H.EVERYWHERE


@pytest.mark.parametrize("law, copy", [
    # an exponent that rounding leaves whole at a part of the numbers: the first twenty would be too few
    ("+ * 2 atan x1 pow -1 x1", "+ * 2 atan x1 pow -1 * pow rootn x1 2 2 / tanh x1 - 1 / 2 + 1 exp * 2 x1"),
    # 60**11 is more than 2**53, up to which whole numbers are exact: beyond it x2 is lost, below it the copy is compared
    ("* pow -1 x1 x2", "* pow -1 x1 - + pow x1 11 x2 pow x1 11")])
def test_whole_numbers_that_rounding_spoils_do_not_count(index, law, copy):
    index = H.HeldOutValues(index._operators)
    index.add(law.split())
    assert _find(index, copy) == H.EVERYWHERE


def test_inputs_count_only_if_they_show_the_whole_law(index):
    """At the inputs of its problem x4 is too small to have an effect. There, the law is every formula that differs from it in x4 only."""
    rng = np.random.default_rng(0)
    own = {name: np.exp(rng.uniform(*np.log(pair), 400)) for name, pair in
           {"x1": (1, 5), "x2": (1e12, 1e15), "x3": (300, 6000), "x4": (1e-31, 1e-30)}.items()}
    law = "+ x4 / x1 - cosh / * 7.3e-11 x2 x3 1"
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split(), lambda: own) is None and [kind for _, kind in index._elsewhere] == ["decades"]
    assert _find(index, law) == H.EVERYWHERE and _find(index, "+ pow x4 2 / x1 - cosh / * 7.3e-11 x2 x3 1") is None


def test_over_many_decades_only_points_count_at_which_every_variable_has_an_effect(index):
    """x3 has one at a few of a hundred points. At the others the law is every formula that differs from it in x3 only."""
    law = "+ * x2 - exp * 1e-14 x1 1 * 1e-29 x3"
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split()) is None and [kind for _, kind in index._elsewhere] == ["decades"]
    assert _find(index, "+ * 2 * x2 * exp * 5e-15 x1 sinh * 5e-15 x1 * 1e-29 x3") == H.EVERYWHERE
    assert _find(index, "+ * x2 - exp * 1e-14 x1 1 * 1e-29 tanh x3") is None


def test_a_law_is_compared_at_its_own_inputs_if_other_variables_matter_there(index):
    """At inputs of order one x1 + x2*(exp(1e-13*x3) - 1) is x1; x3 lies between 1e12 and 1e13 in its problem."""
    law, copy = "+ x1 * x2 - exp * 1e-13 x3 1", "+ x1 * * 2 x2 * exp * 0.5e-13 x3 sinh * 0.5e-13 x3"
    rng = np.random.default_rng(0)
    own = {"x1": rng.uniform(1, 5, 400), "x2": rng.uniform(1, 5, 400), "x3": rng.uniform(1e12, 1e13, 400)}
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split(), lambda: own) is None and (law, "own") in index._elsewhere
    assert _find(index, copy) == H.EVERYWHERE and _find(index, "+ x1 * x2 x3") is None


def test_a_factor_is_not_the_law_if_it_is_the_law_at_the_usual_inputs_only(index):
    """At these the other factor is infinite, or -1 to the last digit. At the inputs of the law's problem it is neither."""
    law, copy = "* x1 - exp * 4.4e18 * x2 rootn + x3 x4 2 1", "* * x5 exp * 2.2e18 * x6 rootn + x2 x3 2 sinh * 2.2e18 * x6 rootn + x2 x3 2"
    rng = np.random.default_rng(0)
    own = {name: np.exp(rng.uniform(*np.log(pair), 400)) for name, pair in {"x1": (1, 5), "x2": (1e-19, 1e-18), "x3": (1, 5), "x4": (1, 10)}.items()}
    with_inputs, without = H.HeldOutValues(index._operators), H.HeldOutValues(index._operators)
    assert with_inputs.add(law.split(), lambda: own) is None and without.add(law.split()) is None
    for draw in ("x1", "abs x1", "- 1 x1", "* x2 x1"):
        assert _find(with_inputs, draw) is None, draw
    assert _find(with_inputs, copy) == H.EVERYWHERE and _find(without, "- 1 x1") == H.EVERYWHERE


def _numbers(kind, rng):
    """400 inputs of a made-up problem, for one variable."""
    if kind == "0, 0 or 2":
        return np.where(np.arange(400) % 3, 0.0, 2.0)
    if kind == "few large":                                         # one in twelve of the first 200, one in three of the others
        return np.where(np.arange(400) % np.repeat((12, 3), 200), 1e-6, 1e3) * rng.uniform(1, 2, 400)
    return rng.uniform(*kind, 400)


# (law, inputs of its problem, a draw that equals the law where both have values, or at nine tenths of these points, and a copy)
PARTS = {
    "no values where x2 is 0, at the law's own inputs": (
        "+ * 3e-13 rootn x1 2 * x2 log x3", ((1e-12, 1e-10), "0, 0 or 2", (1e3, 1e6)),
        "+ * x1 x2 / * 4 log x3 x2", "/ + * 6e-13 rootn x1 2 * x2 log pow x3 2 2"),
    "few values where x2 is 0, and inexact ones": (
        "+ * 3e-13 rootn x1 2 * x2 log x3", ((1e-12, 1e-10), "0, 0 or 2", (1e3, 1e6)),
        "+ + + * x1 x2 * x2 log x3 min 0 rootn - 2e5 - x3 * 1e7 x2 2 - * x3 / 10 x3 10", "- * x2 log x3 * -3e-13 rootn x1 2"),
    "no values where x2 counts, at the usual inputs": (
        "+ * x1 tanh x1 max 0 - x2 1", ((1, 5), (0.5, 5)),
        "+ * x5 tanh x5 + max 0 - 0.35 x7 rootn min 0 - 1 x7 2", "/ - pow * x5 tanh x5 2 pow max 0 - x7 1 2 - * x5 tanh x5 max 0 - x7 1"),
    "one large term, at the law's own inputs": (
        "+ * 1e-12 x1 * x2 log x3", ((1e20, 1e22), "few large", (1e4, 1e6)),
        "+ x4 / x5 x6", "+ * 1e-12 x4 * 2 * x5 log rootn x6 2"),
    "one large term, at the usual inputs": (
        "+ x1 * 3e-34 exp * 30 x2", ((1, 5), (1, 3)),
        "+ x5 * 1e-12 pow x7 3", "+ x5 * 3e-34 pow exp * 15 x7 2"),
}


@pytest.mark.parametrize("law, kinds, draw, copy", PARTS.values(), ids=PARTS)
def test_a_draw_that_equals_a_part_of_a_law_is_no_copy(index, monkeypatch, law, kinds, draw, copy):
    """At the points compared the draw is the law, but one of the law's variables has no effect there, or one that the draw does not follow."""
    rng = np.random.default_rng(0)
    own = {f"x{position + 1}": _numbers(kind, rng) for position, kind in enumerate(kinds)}
    index = H.HeldOutValues(index._operators)
    assert index.add(law.split(), lambda: own) is None
    assert _find(index, draw) is None and _find(index, copy) == H.EVERYWHERE and _find(index, law) == H.EVERYWHERE
    monkeypatch.setattr(H, "_changes_alike", lambda *_, **__: True)
    assert _find(index, draw) in (H.EVERYWHERE, H.MOSTLY)


def test_a_copy_with_few_values_follows_the_law_at_these(index):
    """A pair of the law's inputs that differ in one variable is rarely one at which the copy has two values."""
    law = "- * x1 cosh x1 * 20 pow x2 2"
    index = H.HeldOutValues(index._operators)
    index.add(law.split())
    comparison = index.find(f"pow rootn {law} 2 2".split())
    assert comparison.found == H.EVERYWHERE and comparison.points[0] < H.MOST_POINTS


def test_a_variable_without_a_visible_effect_is_not_held_against_a_draw(index):
    """x9 matters in none of the ranges, and x7 by a part that depends on it, too small to be seen at most of the points."""
    law = "+ tanh x1 + * x2 x3 * 2e-9 * x7 + 1 * 1e-3 x9"
    index = H.HeldOutValues(index._operators)
    index.add(law.split())
    assert _find(index, law) == H.EVERYWHERE


@pytest.mark.parametrize("law, bounds", [
    ("+ x1 * 5e-14 log + 1 x2", ((1e-14, 1e-13), (0.1, 3.0))),
    ("* x1 cosh / x2 4e9", ((1e-9, 1e-7), (1e9, 1e10)))])
def test_a_law_is_not_reduced_if_the_inputs_of_its_problem_are_known(index, law, bounds):
    """At inputs of order one each law is linear in x1. Stored like that, it would hold out every such formula."""
    rng = np.random.default_rng(0)
    own = {f"x{position + 1}": np.exp(rng.uniform(*np.log(pair), 400)) for position, pair in enumerate(bounds)}
    for inputs, found in ((None, H.EVERYWHERE), (lambda: own, None)):
        index = H.HeldOutValues(index._operators)
        assert index.add(law.split(), inputs) is None and _find(index, law) == H.EVERYWHERE
        assert _find(index, "+ 2 * 3 x5") == found


def test_a_variable_that_cancels_is_no_multiple_of_another():
    """As 2 * x1 it would make x1 * x3 the law x1**2."""
    values = H._cancelling(np.ones((2, 1, 5)), 3, 0)
    assert values.shape == (3, 1, 5) and len(np.unique(values)) == 15 and values.min() >= 1.5


@pytest.mark.parametrize("law, own, draw, copy", [
    ("acos * 8e-17 x1", ((1.3e15, 1.1e16),), "x1", "- 2 asin / x3 1.25e16"),
    ("acos * 8e-17 x1", ((1.3e15, 1.1e16),), "acos sin * 3e-17 x1", "/ + acos * 8e-17 x1 x5 + / x5 acos * 8e-17 x1 1"),
    ("acos * 8e-17 x1", ((1.3e15, 1.1e16),), "acos tanh * 8e-17 x1", "* 3 asin * 8e-17 x2"),
    ("inv pow + * 1.5e-20 x1 1 1/2", ((7e18, 6e19),), "x1", "* 2 pow + * 1.5e-20 x1 1 -1/2"),
    ("cosh * 6.6e-16 x1", ((9e14, 6e15),), "pow x1 2", "pow sinh * 3.3e-16 x2 2"),
    ("+ * 1.1e-17 * x1 atanh cos * 1.1e-17 x1 / * 4e-13 * pow x1 2 x2 x3", ((3e16, 2e17), (3e-22, 2e-21), (0.3, 2.0)), "/ * x1 pow x2 2 x3",
     "+ 3 + * x3 atanh cos * 1.1e-17 x3 / * 3.63636363636363636e4 * pow x3 2 x1 x2")])
def test_a_match_over_many_decades_needs_evidence_from_other_inputs(index, law, own, draw, copy):
    """Over most of 24 decades these laws show their first term only. At the inputs of their problems they do not, and the usual inputs cannot tell:
    the laws have no digits left there."""
    index, rng = H.HeldOutValues(index._operators), np.random.default_rng(0)
    own = {f"x{position + 1}": np.exp(rng.uniform(*np.log(pair), 400)) for position, pair in enumerate(own)}
    assert index.add(law.split(), lambda: own) is None and [kind for _, kind in index._elsewhere] == ["own", "decades"]
    assert _find(index, draw) is None and _find(index, copy) == H.EVERYWHERE


def test_a_constant_that_buries_the_law_at_the_usual_inputs_counts(index):
    """Without the 3/2 the law shows all its digits there, as x1. With it none are left: it is at home at the inputs of its problem."""
    index = H.HeldOutValues(index._operators)
    own = {"x1": np.random.default_rng(0).uniform(1e15, 3e16, 400)}
    assert index.add("+ sin * 1e-16 x1 3/2".split(), lambda: own) is None and _find(index, "x1") is None
    assert _find(index, "- 2 * 3 sin / x4 1e16") == H.EVERYWHERE
    index = H.HeldOutValues(index._operators)
    own = {"x1": np.random.default_rng(0).uniform(1e18, 9e19, 400)}
    assert index.add("+ * 3e-20 x1 1".split(), lambda: own) is None
    assert _find(index, "- log * 3.26 exp * 3e-20 x1 0.18") == _find(index, "x2") == H.EVERYWHERE


def test_an_order_is_not_dropped_for_values_with_too_few_digits(index):
    """x2 cancels, but where x1 is 1e-13 it takes the digits of x1: at the second and the fifth group, which are looked at first."""
    inputs = np.random.default_rng(0).uniform(1, 2, (1, 1, H.GROUPS_THERE, 5))
    inputs[:, :, [1, 4]] *= 1e-13
    differences = H._differences(inputs[0])
    directions = differences / np.hypot(*np.moveaxis(differences, -1, 0))[..., None]
    draw, others = H.Formula("- + x1 x2 x2".split(), index._operators), np.full((2, 1, H.GROUPS_THERE, 5), 3.0)
    assert H._fitting(draw, np.array([[0], [1]]), inputs, directions, others).tolist() == [[0, 0]]
    inputs[:, :, [1, 4]] = np.random.default_rng(1).uniform(1, 2, (1, 1, 2, 5))         # other values, with all their digits
    assert H._fitting(H.Formula(["x1"], index._operators), np.array([[0]]), inputs, directions, others[:1]).tolist() == []


def test_only_threes_of_points_with_enough_digits_have_a_direction():
    line = np.array([[[1.0, 2.0, 3.5, 4.0, 6.0]]])
    points = line + 1e-3 * np.array([0, 1, -2, 4, -8])
    differences = H._differences(line)
    directions = differences / np.hypot(*np.moveaxis(differences, -1, 0))[..., None]
    assert [int(count[0]) for count in H._directions_alike(3 * line + 7, directions)] == [10, 10]
    assert [int(count[0]) for count in H._directions_alike(points, directions)] == [0, 10]
    assert [int(count[0]) for count in H._directions_alike(points, directions, np.full(line.shape, 1e-3))] == [0, 0]
    missing = np.where(line == 1.0, np.nan, points)
    assert [int(count[0]) for count in H._directions_alike(missing, directions)] == [0, 4]


def test_one_direction_in_common_finds_no_law(index):
    formula, index = H.Formula("* tanh x1 cosh x2".split(), index._operators), H.HeldOutValues(index._operators)
    index.add("* tanh x1 cosh x2".split())
    directions, _ = H._directions(formula, index._laws[0].live, index._laws[0].rest, H._draw_columns(2))
    groups = np.flatnonzero(np.isfinite(directions))
    for count, found in ((1, 0), (2, 1), (len(groups), 1)):
        assert len(index._like(np.where(np.isin(np.arange(directions.size), groups[:count]), directions, np.nan), 2)) == found


def test_a_draw_has_to_change_with_the_law_in_more_than_half_of_the_cases(index):
    """At usual inputs the two are equal at more than nine tenths of the points."""
    index = H.HeldOutValues(index._operators)
    index.add("+ * x1 tanh x1 max 0 - x2 1.8".split())
    assert _find(index, "+ * x1 tanh x1 + * 5 max 0 - x2 1.85 max 0 - x2 1.8") is None and _find(index, "+ * x1 tanh x1 max 0 - x2 1.8") == H.EVERYWHERE


@pytest.mark.parametrize("draw", [
    "x1", "+ x1 x1", "/ * x1 x2 * x3 + x4 x5", "- + * x1 tanh x2 * x3 exp x4 pow / x5 + x1 x2 2", "min acos x1 rootn - x2 * x3 x1 2",
    "* + 1 x1 inv - x2 * 3 + x2 pow x3 x4"])
@pytest.mark.parametrize("rows", [1, 40, 5000])
def test_parts_computed_once_give_the_same_values(index, draw, rows):
    formula, rng = H.Formula(draw.split(), index._operators), np.random.default_rng(0)
    tables = rng.normal(size=(len(formula.names), 7, 2, 5)) * 3
    tables[:, 0, 0] = 0
    choices = rng.integers(0, 7, (len(formula.names), rows))
    columns = tables[np.arange(len(tables))[:, None], choices]
    expected = np.broadcast_to(formula.evaluate(columns.reshape(len(columns), -1), H._SHAKES[:1]), (1, columns[0].size)).reshape(rows, 2, 5)
    with np.errstate(all="ignore"):
        assert np.array_equal(formula.evaluate_choices(tables, choices), expected, equal_nan=True)


def test_a_draw_with_many_variables_and_no_usual_values_is_not_tried_in_every_order(index, monkeypatch):
    """Which of its variables matter is settled first; ten in the places of a law's five would be 30,240 orders."""
    index = H.HeldOutValues(index._operators)
    index.add(RAW.format("* x1 * x3 * x4 * x5 x6").split())
    evaluate, points = H.Formula.evaluate, []
    monkeypatch.setattr(H.Formula, "evaluate", lambda self, columns, *shakes: points.append(columns.shape[1]) or evaluate(self, columns, *shakes))
    assert _find(index, RAW.format("* x1 * x3 * x4 * x5 * x6 * x7 * x8 * x9 x10")) is None and sum(points) < 200_000


@pytest.mark.parametrize("numerator", ["* x3 * x4 * x5 x6", "* x3 + x4 * x5 tanh x6"])
def test_a_draw_with_many_variables_that_hardly_matter_is_tried_in_every_order(index, monkeypatch, numerator):
    """Any five of the nine beside x1 in the places of a law's six are 90,720 orders, each tried with seven values of the variables that are
    left. At all 30 points of the first groups that would be 19 million points; ten are enough for most."""
    index = H.HeldOutValues(index._operators)
    index.add(RAW.format(numerator).split())
    assert {n: len(orders) for n, (*_, orders) in index._groups_elsewhere().items()} == {6: 720}
    evaluate, points = H.Formula.evaluate, []
    monkeypatch.setattr(H.Formula, "evaluate", lambda self, columns, *shakes: points.append(columns.shape[1]) or evaluate(self, columns, *shakes))
    assert _find(index, "* x1 tanh + 100 pow + + + + + + + + x2 x3 x4 x5 x6 x7 x8 x9 x10 2") is None and sum(points) < 8_000_000
    assert max(points) <= 10 * H.BLOCK
    assert _find(index, RAW.format(numerator)) == H.EVERYWHERE


def test_a_copy_with_many_variables_that_cancel_is_found(index):
    index = H.HeldOutValues(index._operators)
    index.add(RAW.format("* x3 + x4 * x5 tanh x6").split())
    law = RAW.format("* x3 + x4 * x5 tanh x6")
    copy = " ".join({f"x{k}": f"x{k + 3}" for k in range(1, 7)}.get(token, token) for token in law.split())
    assert _find(index, f"/ + {copy} + x1 * x2 x3 + / + x1 * x2 x3 {copy} 1") == H.EVERYWHERE


def _alike(tiny):
    """tanh of the sum of six variables whose weights differ by a few 1e-8: their directions tell none of the 720 orders apart."""
    return "tanh " + "+ " * 5 + " ".join(f"* {1 + (place + tiny * place ** 2) * 1e-8:.12g} x{place + 1}" for place in range(6))


@pytest.mark.parametrize("laws, limit", [
    ((_alike(0), _alike(0.2)), 100_000),                             # 720 orders and 720 proofs each, in one range: 72,720 tries
    ((_alike(0), RAW.format("* x3 + x4 * x5 tanh x6")), 73_000)])    # the second one takes 720, at inputs of its own
def test_the_tries_of_a_draw_are_counted_over_all_laws(index, monkeypatch, laws, limit):
    monkeypatch.setattr(H, "OPERATIONS", limit * _operators(index, _alike(0.4)))
    both = H.HeldOutValues(index._operators)
    for law in laws:
        alone = H.HeldOutValues(index._operators)
        assert alone.add(law.split()) is None and _find(alone, _alike(0.4)) is None
        both.add(law.split())
    assert _find(both, _alike(0.4)) == H.TOO_LONG and _find(both, laws[0]) == H.EVERYWHERE


# --------------------------------------------------------------------------------------- variables that change places

def test_an_order_that_differs_by_a_swap_that_the_law_allows_is_no_other_order(index):
    """At the points at which the draw is x1 * ... * x6, any of the 720 orders of these variables fits."""
    index = H.HeldOutValues(index._operators)
    law = "* x1 * x2 * x3 * x4 * x5 * x6 + 1 max 0 - x7 1"
    assert index.add(law.split()) is None and not index._elsewhere
    assert H._swaps(index._formula(law), range(7)) == ((0, 1, 2, 3, 4, 5), (6,))
    draw = "* x1 * x2 * x3 * x4 * x5 * x6 + + 1 max 0 - 0.35 x7 rootn min 0 - 1 x7 2"
    assert _find(index, draw) is None
    assert _find(index, "* x7 * x6 * x5 * x4 * x3 * x2 / - 1 pow max 0 - x1 1 2 - 1 max 0 - x1 1") == H.EVERYWHERE


@pytest.mark.parametrize("law, sizes, usual", [
    ("* x1 * x2 exp * 1e-14 x1", (1e14, 1e14), ((0, 1),)),                            # at the usual inputs it is x1 * x2
    ("* x1 * x2 - exp * 1e-12 + x1 x2 1", (1e12, 1e12), ((0, 1),)),
    ("+ * x1 x2 * 1e-9 tanh x1", (1e6, 1e6), ((0,), (1,)))])                          # at its own it is
def test_variables_may_change_places_at_some_inputs_only(index, law, sizes, usual):
    index = H.HeldOutValues(index._operators)
    assert H._swaps(H.Formula(law.split(), index._operators), (0, 1)) == usual
    own = np.random.default_rng(0).uniform(1, 3, (2, 400)) * np.array(sizes)[:, None]
    index.add(law.split(), lambda: dict(zip(("x1", "x2"), own)))
    for draw in (law, law.replace("x1", "x3")):
        assert _find(index, draw) == H.EVERYWHERE


@pytest.mark.parametrize("copy", [
    "/ atan x3 - cosh * 4e-17 * x1 / - pow + 1e25 x2 2 + 1e50 pow x2 2 2e25 1",
    "/ atan x3 - cosh * 4e-17 * / - pow + 1e25 x2 2 + 1e50 pow x2 2 2e25 x1 1"])
def test_variables_that_change_places_may_have_other_sizes_in_the_problem(index, copy):
    """((1e25 + x2)^2 - (1e50 + x2^2)) / 2e25 is x2, and has digits only if x2 is large. With x1 in the place of x2 the law is the same."""
    rng = np.random.default_rng(0)
    own = {"x1": 10 ** rng.uniform(-9, -8, 400), "x2": 10 ** rng.uniform(24, 25, 400), "x3": rng.uniform(1, 5, 400)}
    index = H.HeldOutValues(index._operators)
    assert index.add("/ atan x3 - cosh * 4e-17 * x1 x2 1".split(), lambda: own) is None
    assert _find(index, copy) == H.EVERYWHERE and _find(index, copy.replace("atan", "tanh")) is None


def test_variables_that_change_places_over_the_decades_may_not_in_a_later_pool(index):
    """x1 is the larger one in its problem, by more than the 24 decades."""
    index = H.HeldOutValues(index._operators)
    law = "/ + 1 * 1e-30 x1 - 1 cosh * 1e-16 * x1 x2"
    assert index.add(law.split()) is None and _find(index, law) == H.EVERYWHERE
    own = np.random.default_rng(0).uniform(1, 3, (2, 400)) * np.array([[1e30], [1e-14]])
    assert index.add(law.split(), lambda: dict(zip(("x1", "x2"), own))) is None
    for draw in (law, "/ + 1 * 1e-30 x3 - 1 cosh * 1e-16 * x2 x3", "/ + 1 * 1e-30 x2 pow sinh * 0.5e-16 * x1 x2 2"):
        assert _find(index, draw) == H.EVERYWHERE


LATER = "+ * rootn - x1 1e5 2 sinh x2 max 0 - 3 abs - x3 1e5"
LATER_INPUTS = {"all": ((1.1e5, 9e5), (1, 5), (1e5 - 3, 1e5 + 3)), "not x3": ((1.1e5, 9e5), (1, 5), (1, 5)), "only x3": ((1e5, 1e5), (1, 5), (1e5 - 3, 1e5 + 3)),
                "none": None}


@pytest.mark.parametrize("pools", [("all", "not x3"), ("not x3", "all"), ("all", "none"), ("none", "all"), ("not x3", "none", "all"), ("not x3", "all", "not x3")])
def test_which_variables_have_an_effect_does_not_depend_on_the_order_of_the_pools(index, pools):
    """Between 1 and 5 x3 has no effect, and over many decades none that shows. One pool with inputs around 1e5 is enough to show it."""
    rng = np.random.default_rng(0)
    bounds = {name: None if pairs is None else {f"x{position + 1}": rng.uniform(*pair, 400) for position, pair in enumerate(pairs)}
              for name, pairs in LATER_INPUTS.items()}
    index = H.HeldOutValues(index._operators)
    for pool in pools:
        assert index.add(LATER.split(), None if bounds[pool] is None else lambda: bounds[pool]) is None
        assert _find(index, LATER) == H.EVERYWHERE
    assert {kind: places for (_, kind), (places, _) in index._whole.items()} == {"own": [0, 1, 2]}
    assert index._elsewhere.keys() == index._whole.keys() and not index._laws
    for draw in ("* rootn - x1 1e5 2 sinh x2", "+ * rootn - x1 1e5 2 sinh x2 - x4 x4", LATER.replace("sinh", "cosh")):
        assert _find(index, draw) is None, draw


@pytest.mark.parametrize("pools", [("not x3", "only x3"), ("only x3", "not x3")])
def test_a_law_that_no_pool_shows_as_a_whole_is_not_compared_by_value(index, pools):
    """One pool shows x1 and x2, the other one x3. Without the second one the first would do."""
    rng = np.random.default_rng(0)
    inputs = [{f"x{position + 1}": rng.uniform(*pair, 400) for position, pair in enumerate(LATER_INPUTS[pool])} for pool in pools]
    index = H.HeldOutValues(index._operators)
    first = index.add(LATER.split(), lambda: inputs[0])
    assert (first, _find(index, LATER)) == ((None, H.EVERYWHERE) if pools[0] == "not x3" else (H.TOO_FEW, None))
    assert index.add(LATER.split(), lambda: inputs[1]) == H.TOO_FEW
    assert not (index._elsewhere or index._groups_there or index._inputs_there) and _find(index, LATER) is None
    assert [index.add(LATER.split(), lambda: own) for own in inputs] == [H.TOO_FEW] * 2


@pytest.mark.parametrize("draw, held", [
    ("+ x1 * x2 atan x2", False), ("- 3 + x3 * x4 atan x4", False),
    ("acos * 8e-17 + x1 * x2 atan x2", True), ("acos * 8e-17 + x4 * x5 atan x5", True), ("- 1.5 acos * 8e-17 + * x1 atan x1 x2", True)])
def test_inputs_that_do_not_show_every_variable_can_disprove_a_match(index, draw, held):
    """Over many decades acos(8e-17 * z) is mostly as good as a straight line. In the problem it is not, but there x2 has no effect."""
    rng = np.random.default_rng(0)
    own = {"x1": 10 ** rng.uniform(np.log10(1.3e15), np.log10(1.1e16), 400), "x2": rng.uniform(1, 5, 400)}
    index = H.HeldOutValues(index._operators)
    law = "acos * 8e-17 + x1 * x2 atan x2"
    assert index.add(law.split(), lambda: own) is None
    assert {kind for _, kind in index._elsewhere} == {"decades"}
    assert _find(index, draw) == (H.EVERYWHERE if held else None)


@pytest.mark.parametrize("pools, reasons", [((None, "near", None), (H.NO_VALUES, None, None)), (("three points", "near"), (H.TOO_FEW, None)), (("near", None), (None, None))])
def test_what_an_earlier_pool_could_not_show_is_no_outcome_for_a_later_one(index, pools, reasons):
    """The law has values within 0.0088 of 1000 only, and none at the usual inputs or over many decades."""
    near = np.random.default_rng(0).uniform(999.992, 1000.008, 400)
    inputs = {"near": near, "three points": np.repeat(near[:3], 20)}
    index = H.HeldOutValues(index._operators)
    law = "acos sinh * 100 - x1 1000"
    assert tuple(index.add(law.split(), None if pool is None else lambda: {"x1": inputs[pool]}) for pool in pools) == reasons
    assert _find(index, law) == H.EVERYWHERE


def test_a_later_pool_may_have_enough_inputs_for_a_law_compared_over_the_decades(index):
    """The first problem has three different points only, too few to compare the law there. All variables have an effect in both."""
    rng = np.random.default_rng(0)
    own = {"x1": 10 ** rng.uniform(-9, -8, 400), "x2": 10 ** rng.uniform(24, 25, 400), "x3": rng.uniform(1, 5, 400)}
    index = H.HeldOutValues(index._operators)
    law = "/ atan x3 - cosh * 4e-17 * x1 x2 1".split()
    assert index.add(law, lambda: {name: np.repeat(values[:3], 20) for name, values in own.items()}) is None
    assert [kind for _, kind in index._elsewhere] == ["decades"]
    assert index.add(law, lambda: own) is None and [kind for _, kind in index._elsewhere] == ["decades", "own"]


def test_a_law_is_recognized_in_a_range_with_two_tables(index):
    """The law has no values where x1 is small, so it waits for the third range. The other law has values in the first one: it is in the
    second table of the third range, in which the law is not."""
    index = H.HeldOutValues(index._operators)
    law = "* rootn - cosh x1 4 2 * sinh x2 * atan x3 * cosh x4 * + x5 3 exp x6"
    assert [index.add(tokens.split()) for tokens in ("* cosh x1 * atan x2 * sinh x3 * + x4 2 * exp x5 + x6 1", law)] == [None, None]
    assert {(2, 6, True), (2, 6, False)} <= index._tables.keys() and (0, 6, False) not in index._tables
    for draw in (law, f"- + {law} log - x1 2 log - x1 2"):
        assert _find(index, draw) == H.EVERYWHERE


# ---------------------------------------------------------------------------------------------------- saved and loaded

POOL = {"diff": {"prepared": "v1*tanh(v1) - v2", "vars": {name: {"sample_type": ["uni", "pos"], "sample_range": [1, 2]} for name in ("v1", "v2")}},
        "none": {"prepared": "tanh(v1)*log(-1 - v1**2)", "vars": {"v1": {"sample_type": ["uni", "pos"], "sample_range": [1, 2]}}}}


@pytest.fixture()
def pool_file(tmp_path):
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.safe_dump(POOL))
    return str(path)


def test_the_cache_and_a_saved_catalog_give_back_the_laws_and_the_list(tmp_path, pool_file):
    config = {"holdout_pools": [pool_file], "holdout_cache": str(tmp_path / "cache")}
    first = _catalog(**config)
    assert first.holdout_cache_status == "written"
    assert first.holdouts_by_form_only == ((f"{pool_file}: none", H.NO_VALUES),)
    with pytest.warns(RuntimeWarning, match=r"1 law\(s\) cannot be compared by value"):
        path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
        with open(path, encoding="utf-8") as handle:
            stored = {**yaml.safe_load(handle), "holdout_family": "values", **config}
        second = LampleChartonCatalog.from_config(stored)
    assert second.holdout_cache_status == "hit"
    first.save(str(tmp_path / "saved"), config=stored)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        third = LampleChartonCatalog.load(str(tmp_path / "saved"))
        if isinstance(third, tuple):
            third = next(part for part in third if isinstance(part, LampleChartonCatalog))
    copy = "+ 1 * 2 - * x3 tanh / * x3 x4 x4 x1"
    for catalog in (first, second, third, pickle.loads(pickle.dumps(second))):
        (pool,) = catalog.holdout_pools
        assert catalog.holdouts_by_form_only == ((f"{pool}: none", H.NO_VALUES),)
        assert _find(catalog.holdout_values, copy) == H.EVERYWHERE and _held(catalog, copy)


def test_the_list_names_the_pools_as_they_are_listed(tmp_path):
    pools = [str(tmp_path / name) for name in ("first.yaml", "second.yaml")]
    for pool in pools:
        with open(pool, "w", encoding="utf-8") as handle:
            yaml.safe_dump({"none": POOL["none"]}, handle)
    expected = tuple((f"{pool}: none", H.NO_VALUES) for pool in pools)
    for _ in ("written", "hit"):
        assert _catalog(holdout_pools=pools, holdout_cache=str(tmp_path / "cache")).holdouts_by_form_only == expected


def test_stored_laws_are_not_used_with_other_points(tmp_path, pool_file, monkeypatch):
    """Another release of numpy may draw other points from the same seeds."""
    config = {"holdout_pools": [pool_file], "holdout_cache": str(tmp_path / "cache")}
    catalog = _catalog(**config)
    stored = pickle.dumps(catalog.holdout_values)
    points = H._groups
    monkeypatch.setattr(H, "_groups", lambda r: points(r) + 1e-3)
    other = _catalog(**config)
    assert (catalog.holdout_cache_status, other.holdout_cache_status) == ("written", "written")
    with pytest.raises(ValueError, match="register the pools again"):
        pickle.loads(stored)
    monkeypatch.undo()
    assert _catalog(**config).holdout_cache_status == "hit" and len(pickle.loads(stored)) == 1


def test_laws_stored_in_another_layout_are_refused(index):
    """What an earlier version saved has no number."""
    index = H.HeldOutValues(index._operators)
    index.add(LAWS["difference"].split())
    state = index.__getstate__()
    assert H.HeldOutValues.__setstate__(H.HeldOutValues({}), dict(state)) is None
    for other in ({key: value for key, value in state.items() if key != "layout"}, {**state, "layout": H.LAYOUT - 1}):
        with pytest.raises(ValueError, match="register the pools again"):
            H.HeldOutValues({}).__setstate__(dict(other))


def test_a_worker_process_gives_the_same_verdicts(values):
    draws = [COPIES[2][1], COPIES[-1][1], NEAR[0], NEAR[-1]]
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert [pool.apply(operator.methodcaller("is_held_out", draw.split(), []), (values,)) for draw in draws] == [_held(values, draw) for draw in draws]


@pytest.mark.parametrize("family", ["legacy", "precise", "nameless"])
def test_the_other_keys_carry_nothing_of_it(family, tmp_path, pool_file):
    catalog = _catalog(family, holdout_pools=[pool_file], holdout_cache=str(tmp_path / "cache"))
    assert catalog.holdout_values is None and catalog.holdouts_by_form_only == ()
    (cached,) = (tmp_path / "cache").iterdir()
    assert set(pickle.loads(cached.read_bytes())) == {"format", "n_pools", "skeleton_hashes", "expression_images"}


def test_it_is_off_unless_chosen():
    assert "values" in HOLDOUT_FAMILIES
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.pop("holdout_family", None)
    assert LampleChartonCatalog.from_config(config).holdout_values is None


def test_a_catalog_pickled_before_the_key_existed_loads(values):
    state = values.__getstate__()
    del state["holdout_values"]
    state["holdout_family"] = "nameless"
    old = LampleChartonCatalog.__new__(LampleChartonCatalog)
    old.__setstate__(state)
    assert old.holdouts_by_form_only == () and _held(old, "- * x3 tanh x3 x9")


def test_it_registers_what_nameless_registers(values):
    nameless = _register(_catalog("nameless"), LAWS)
    assert values.holdout_manager.skeleton_hashes == nameless.holdout_manager.skeleton_hashes
    assert values.holdout_manager.expression_images == nameless.holdout_manager.expression_images


# ------------------------------------------------------------------------------------------------------ the method

def test_a_verdict_does_not_depend_on_the_last_digits(index, monkeypatch):
    """Another machine's arithmetic: every intermediate result, at every point, is changed by one part in 2**52 up or down,
    except whole numbers, which every machine adds and multiplies exactly."""
    rng = np.random.default_rng(0)
    evaluate = H.Formula.evaluate
    changed = []

    def rounded_otherwise(value):
        other = np.where(value == np.round(value), value, value * (1 + rng.choice((-1, 1), value.shape) * 2.0 ** -52))
        changed.append(np.mean((other != value)[np.isfinite(value)]) if np.isfinite(value).any() else np.nan)
        return other

    def other_machine(self, columns, *shakes):
        steps = list(self.steps)
        self.steps = [(step[0]._replace(function=lambda *a, f=step[0].function: rounded_otherwise(np.asarray(f(*a)))), *step[1:])
                      if isinstance(step[0], H.Operator) and step[0].name not in H._EXACT | {"pow"} else step for step in steps]
        try:
            return evaluate(self, columns, *shakes)
        finally:
            self.steps = steps

    monkeypatch.setattr(H.Formula, "evaluate", other_machine)
    for name, copy, _ in COPIES:
        assert _find(index, copy) == H.EVERYWHERE, copy
    for law in NEAR:
        assert _find(index, law) is None, law
    assert np.nanmedian(changed) > 0.9


def test_values_lost_to_rounding_are_no_values(index):
    formula = H.Formula("* cosh x1 - + x1 1e12 1e12".split(), index._operators)        # x1 * cosh(x1), to four digits
    assert np.isnan(H._values(formula, np.linspace(0.3, 1.99, 50)[None]).y).all()       # at whole numbers they are exact
    assert _find(index, "* tanh x1 pow - - + x2 1000000000000000.5 1000000000000000.5 x3 2") is None
    assert _find(index, "* tanh x1 pow - - + x2 100 100 x3 2") == H.EVERYWHERE


def test_rounding_errors_are_not_measured_too_small(index):
    """The changes that measure the error of two sums add, at whichever place of the formula the sums stand."""
    x = np.linspace(0.3, 2, 50)[None]
    for before in range(100):
        formula = H.Formula(f"+ + * 1e-9 {'cos ' * before} x1 40.1 * 1e-9 x1".split(), index._operators)
        _, error = H._measured(formula, x)
        assert error.min() > 0.5 * 2.0 ** -52 * 40.1, before


def test_an_argument_beyond_the_digits_of_a_double_gives_no_values(index):
    """sin(x1 * atan(x2) / 4e-31): its argument has no digit after the point, and which value comes out is chance."""
    assert index.find("sin / * x1 atan x2 3.7e-31".split()).range is None
    assert index.find("sin / * x1 atan x2 1.05e-3".split()).range == 0


def test_a_repeated_part_is_computed_once(index):
    formula = H.Formula("+ sin * x1 x2 * sin * x1 x2 exp sin * x1 x2".split(), index._operators)
    assert sum(isinstance(step[0], H.Operator) for step in formula.steps) == 5


def test_many_variables_that_look_alike_are_settled(index):
    law = "+ x1 + x2 + x3 + x4 + x5 + x6 + x7 * x8 x9"
    index.add(law.split())
    assert _find(index, "+ x9 + x8 + x7 + x6 + x5 + x4 + x3 * x2 x1") == H.EVERYWHERE
    assert _find(index, "+ x9 + x8 + x7 + x6 + x5 + x4 + x3 * x2 + 0.01 x1") is None


def test_an_order_that_is_not_settled_is_held_out(values, monkeypatch):
    monkeypatch.setattr(values, "_held_out_by_form", lambda *_: False)
    monkeypatch.setattr(H, "STEPS", 0)
    values.holdout_values.refused.clear()
    assert _held(values, COPIES[0][1]) and dict(values.holdout_values.refused) == {H.EVERYWHERE: 1}         # every order is tried
    assert not _held(values, NEAR[0])
    monkeypatch.setattr(H, "OPERATIONS", 1)
    assert _held(values, COPIES[0][1]) and dict(values.holdout_values.refused) == {H.EVERYWHERE: 1, H.TOO_LONG: 1}


def test_the_simplified_copy_is_held_out_too(values):
    engine = values.simplipy_engine
    for _, copy, _ in COPIES:
        canonical = " ".join(engine.simplify(copy.split(), mode=HOLDOUT_SIMPLIFY_MODE, effort=HOLDOUT_EFFORT))
        assert _held(values, canonical), (copy, canonical)
