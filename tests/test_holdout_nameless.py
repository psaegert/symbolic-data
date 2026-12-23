"""The family key `nameless`: a held-out law is held out whatever its variables are called, and nothing that `precise`
holds out is let through."""
import itertools
import os
import random
import types
import warnings

import pytest
import yaml

from symbolic_data._generate import labelling
from symbolic_data._generate.labelling import LabellingTooLarge, canonical_spelling, structural_labels
from symbolic_data.generative import HOLDOUT_EFFORT, HOLDOUT_SIMPLIFY_MODE, LampleChartonCatalog

# Laws whose first-appearance names follow the names they were written with.
NAME_DEPENDENT = [
    "/ * x1 x2 + x1 x3",
    "/ * x1 pow x2 3 pow x3 3",
    "+ * x1 pow x2 2 * x2 x3",
    "/ * x1 * pow x2 2 inv - x3 x4 x5",
]
# Laws with symmetries: look-alike variables that may be exchanged, and ones that may not.
SYMMETRIC = [
    "+ + x1 x2 + x3 x4",
    "+ * x1 x2 * x3 x4",
    "+ + * x1 x2 * x2 x3 * x3 x1",
    "- * x1 x4 * x2 x3",
    "sin - x1 x2",
    "/ - x1 x2 - x3 x4",
]


def _catalog(family):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    config = yaml.safe_load(open(path, encoding="utf-8"))
    config["holdout_pools"] = []
    config["holdout_family"] = family
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LampleChartonCatalog.from_config(config)


@pytest.fixture(scope="module")
def nameless():
    return _catalog("nameless")


@pytest.fixture(scope="module")
def precise():
    return _catalog("precise")


def _namings(law, count=24):
    tokens = law.split()
    names = sorted({t for t in tokens if labelling.is_variable(t)})
    orders = list(itertools.permutations(names))
    if len(orders) > count:
        orders = [tuple(names)] + random.Random(law).sample(orders, count - 1)
    for order in orders:
        mapping = dict(zip(names, order))
        yield [mapping.get(token, token) for token in tokens]


class _Pool:
    """A frozen pool of laws in memory."""
    frozen = True
    name = "laws"

    def __init__(self, laws):
        self.problems = [types.SimpleNamespace(skeleton=law.split(), expression=None, meta={}, gt_kind="formula", eq_id=f"L{i}")
                         for i, law in enumerate(laws)]


def _register(catalog, *laws):
    catalog.clear_holdouts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # several of these laws overflow on the probe grids
        catalog.register_holdout_pool(_Pool(laws))
    return catalog


def _canonical(catalog, tokens):
    """What the generator hands to the holdout check: the expression simplified under its own names."""
    return list(catalog.simplipy_engine.simplify(list(tokens), mode=HOLDOUT_SIMPLIFY_MODE, effort=HOLDOUT_EFFORT))


def _held(catalog, tokens):
    """Held out as written, and as the generator would hand it over."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (catalog.is_held_out(list(tokens), []),
                catalog.is_held_out(_canonical(catalog, tokens), [], assume_canonical=True))


def _spelling(catalog, tokens):
    return tuple(catalog._nameless_spelling(catalog.holdout_family_prototype(list(tokens), strict=True)))


def _rename(tokens, **names):
    return [names.get(token, token) for token in tokens]


@pytest.mark.parametrize("law", NAME_DEPENDENT + SYMMETRIC)
def test_every_naming_has_one_spelling(nameless, law):
    assert len({_spelling(nameless, tokens) for tokens in _namings(law)}) == 1


def test_names_from_a_wider_catalog_do_not_matter(nameless):
    law = "/ * x1 x2 + x1 x3".split()
    assert _spelling(nameless, _rename(law, x1="x15", x2="x20", x3="x18")) == _spelling(nameless, law)


@pytest.mark.parametrize("left, right", [
    ("+ + * x1 x2 * x2 x3 * x3 x1", "+ + * x1 x2 * x2 x3 * x3 x4"),     # a closed chain, an open one
    ("+ * x1 x2 * x3 x4", "+ * x1 x2 * x1 x3"),
    ("pow x1 2", "pow x1 3"),
    ("/ x1 + x1 x2", "/ x1 + x2 x3"),
    ("sin / x1 x2", "/ sin x1 x2"),
])
def test_different_laws_stay_apart(nameless, left, right):
    assert _spelling(nameless, left.split()) != _spelling(nameless, right.split())


@pytest.mark.parametrize("wrap", ["+ 0.6 * 1.7", "- 2.5 * 0.3", "neg * 4.2"])
def test_an_affine_wrap_shares_the_spelling_under_every_naming(nameless, wrap):
    for law in NAME_DEPENDENT:
        spelling = _spelling(nameless, law.split())
        for tokens in _namings(law, 6):
            assert _spelling(nameless, wrap.split() + tokens) == spelling


@pytest.mark.parametrize("law", NAME_DEPENDENT + SYMMETRIC)
def test_a_registered_law_is_held_out_under_every_naming(nameless, law):
    _register(nameless, law)
    assert all(_held(nameless, tokens) == (True, True) for tokens in _namings(law))
    assert _held(nameless, "+ sin x1 * x2 exp x3".split()) == (False, False)


# Laws whose values overflow the image layer, so that the structure alone must hold them out. The expression beside each
# is the same law: with other names, or with other constants.
def test_other_constants_that_reorder_the_operands_do_not_matter(nameless):
    _register(nameless, "sinh * + x3 + * 4.68 x4 * * -0.7 x2 x2 x3")
    assert _held(nameless, "sinh * + x3 + * -1 x4 * * -1 x2 x2 x3".split()) == (True, True)


@pytest.mark.parametrize("law, names", [
    ("cosh + * x3 x2 + * x2 * x1 x2 + * x3 x1 * x2 + x2 2", {"x1": "x20", "x2": "x4", "x3": "x9"}),
    ("cosh * + * * x4 x4 x3 + * x2 x3 x4 x2", {"x2": "x9", "x3": "x10", "x4": "x8"}),
])
def test_a_factoring_chosen_by_name_does_not_matter(nameless, law, names):
    """The canonical form picks one of two factorings by variable name, and renaming the result does not take that back."""
    renamed = _rename(law.split(), **names)
    if law.startswith("cosh * +"):
        assert len({_spelling(nameless, _canonical(nameless, tokens)) for tokens in _namings(law)}) == 2
    _register(nameless, law)
    assert _held(nameless, renamed) == (True, True)
    assert all(_held(nameless, tokens) == (True, True) for tokens in _namings(law))


def test_look_alike_variables_that_no_symmetry_exchanges_do_not_matter(nameless):
    law = "cosh + + + * x1 exp x1 * x2 exp x2 * x3 exp x4 * x4 exp x3"
    _register(nameless, law)
    assert all(_held(nameless, tokens) == (True, True) for tokens in _namings(law))


def test_nothing_the_precise_key_holds_out_is_let_through(nameless, precise):
    """`nameless` registers all that `precise` registers and compares all that it compares."""
    laws = NAME_DEPENDENT + SYMMETRIC + ["* x1 exp * -0.5 x2", "/ + x1 2 + x1 3", "+ * 2 pow x1 2 * 3 sin x2", "log + x1 x2"]
    _register(nameless, *laws)
    _register(precise, *laws)
    assert precise.holdout_skeletons <= nameless.holdout_skeletons and precise.holdout_y <= nameless.holdout_y
    for law in laws:
        for tokens in _namings(law, 6):
            for probe in (tokens, ["+", "0.6", "*", "1.7", *tokens]):
                assert not (any(_held(precise, probe)) and not all(_held(nameless, probe)))
    assert precise.holdout_family_prototype("/ * x2 x1 + x2 x3".split()) == nameless.holdout_family_prototype("/ * x2 x1 + x2 x3".split())


def test_a_law_with_many_variables_registers_a_sample_of_orders(nameless):
    law = "+ * x1 sin x2 + * x3 exp x4 + * x5 x6 pow x7 2"
    _register(nameless, law)
    assert all(_held(nameless, tokens) == (True, True) for tokens in _namings(law, 12))


def test_a_spelling_is_not_a_skeleton(nameless):
    manager = _register(nameless).holdout_manager
    manager.register_spelling("+ x1 sin x2".split())
    assert manager.has_spelling("+ x1 sin x2".split()) and not manager.has_skeleton("+ x1 sin x2".split())


def test_a_probe_with_more_variables_than_the_catalog_is_held_out(nameless):
    count = len(nameless.variables) + 1
    wide = ["+"] * (count - 1) + [token for index in range(count) for token in ("pow", f"x{index + 1}", str(index + 2))]
    _register(nameless, "/ x1 + x1 x2")
    with pytest.warns(RuntimeWarning, match="assuming held out"):
        assert nameless.is_held_out(wide, [])


def _images(catalog, tokens, closed=True):
    """The image keys of an expression as written (no family key in between): those at the points closed under
    exchanging variables, or those on the plain grids."""
    from symbolic_data._generate.holdout import HoldoutManager, _columns_used
    from simplipy.utils import codify
    engine = catalog.simplipy_engine
    code = codify(engine.prefix_to_infix(engine.operators_to_realizations(list(tokens)), realization=True),
                  list(catalog.variables))
    manager = catalog.holdout_manager
    assert isinstance(manager, HoldoutManager)
    keys = manager._evaluate_to_keys(engine.code_to_lambda(code), 0, len(catalog.variables), _columns_used(tokens))
    return {key for key in keys if key[1] != "__unevaluable__" and (key[1] == "orbit") == closed}


@pytest.mark.parametrize("law", NAME_DEPENDENT + SYMMETRIC[:-1])
def test_every_naming_has_one_image(nameless, precise, law):
    if max(int(t[1:]) for t in law.split() if labelling.is_variable(t)) > len(nameless.variables):
        pytest.skip("the test catalog has fewer variables")
    images = {frozenset(_images(nameless, tokens)) for tokens in _namings(law)}
    assert len(images) == 1 and next(iter(images))


def test_the_default_image_follows_the_names(precise):
    assert len({frozenset(_images(precise, tokens, closed=False)) for tokens in _namings("/ * x1 x2 + x1 x3")}) > 1
    assert not _images(precise, "/ * x1 x2 + x1 x3".split())


def test_the_plain_images_are_kept(nameless, precise):
    """The closed points come on top of the default key's images, so no law has fewer images than under it."""
    for law in NAME_DEPENDENT + ["* - x1 x2 * - x3 x4 - x5 x6", "+ x1 + x2 + x3 + x4 + x5 * x6 x7"]:
        plain = _images(nameless, law.split(), closed=False)
        assert plain and plain == _images(precise, law.split(), closed=False)


def test_a_law_with_tiny_values_has_an_image(nameless):
    law = "* 1e-30 / x1 + x1 * x2 x2".split()
    assert _images(nameless, law) == _images(nameless, law[2:]) != set()


def test_images_share_affine_wraps_and_tell_laws_apart(nameless):
    law = "/ x1 + x1 x2".split()
    image = _images(nameless, law)
    assert _images(nameless, "+ 0.6 * 1.7".split() + law) == image
    assert _images(nameless, "- 2.5 * 0.3".split() + law) == image
    assert _images(nameless, "/ x1 + x2 x2".split()).isdisjoint(image)
    assert _images(nameless, "/ x1 - x1 x2".split()).isdisjoint(image)


def test_another_spelling_is_held_out_by_its_image_under_every_naming():
    """A respelling that reaches another prototype is caught by the image layer, whatever its variables are called."""
    catalog = _catalog("nameless")
    law = "* + x1 x2 + x1 x3".split()
    other = "+ pow x1 2 + * x1 x3 + * x1 x2 * x2 x3".split()
    assert _spelling(catalog, law) != _spelling(catalog, other)
    catalog.holdout_manager.expression_images |= _images(catalog, law)
    assert all(catalog.is_held_out(tokens, []) for tokens in _namings(" ".join(other)))


def test_wide_expressions_are_probed_at_exchangeable_points():
    from symbolic_data._generate.holdout import _orbit_points
    for n_variables in (1, 2, 5, 6, 24):
        for grid in (0, 1):
            points, block = _orbit_points(grid, n_variables)
            assert points.shape[1] == n_variables and len(points) % block == 0 and len(points) >= 480
            order = random.Random(n_variables).sample(range(n_variables), n_variables)
            for start in (0, len(points) - block):
                rows = points[start:start + block]
                assert sorted(map(tuple, rows)) == sorted(map(tuple, rows[:, order]))


def test_the_other_keys_are_unchanged(precise):
    """The default key still names variables by first appearance: these prototypes are fixed by saved holdout caches."""
    assert precise.holdout_family == "precise"
    found = {tuple(precise.holdout_family_prototype(tokens)) for tokens in _namings("/ * x1 x2 + x1 x3")}
    assert found == {tuple("/ * x1 x2 + x1 x3".split()), tuple("/ * x1 x2 + x2 x3".split())}


# ------------------------------------------------------------------ the names themselves
ARITY = {"+": 2, "-": 2, "*": 2, "/": 2, "neg": 1, "inv": 1, "sin": 1, "pow": 2}


def test_names_are_a_bijection():
    labels = structural_labels("+ * x7 x3 sin x9".split(), ARITY)
    assert sorted(labels) == ["x3", "x7", "x9"] and sorted(labels.values()) == ["x1", "x2", "x3"]


def test_operand_order_and_the_spelling_of_a_difference_leave_the_names():
    spellings = ["- x5 sin x2", "+ x5 neg sin x2", "+ neg sin x2 x5", "neg - sin x2 x5"]
    assert len({tuple(sorted(structural_labels(text.split(), ARITY).items())) for text in spellings}) == 1


def test_a_long_symmetric_sum_is_named_quickly_and_an_endless_search_stops(monkeypatch):
    pairs = [f"* x{2 * i + 1} x{2 * i + 2}" for i in range(12)]
    law = " ".join(["+"] * 11 + pairs).split()
    assert sorted(canonical_spelling(law, ARITY)) == sorted(law)
    monkeypatch.setattr(labelling, "MAX_LABELLINGS", 10)
    with pytest.raises(LabellingTooLarge):
        canonical_spelling(law, ARITY)


def test_a_spelling_keeps_the_expression():
    assert canonical_spelling("- x5 / sin x2 x5".split(), ARITY) == canonical_spelling("+ neg * inv x7 sin x1 x7".split(), ARITY)
    assert sorted(canonical_spelling("pow + x9 1 x4".split(), ARITY)) == sorted("pow + x1 1 x2".split())
    assert canonical_spelling("pow x1 x2".split(), ARITY) == "pow x1 x2".split() or canonical_spelling(
        "pow x1 x2".split(), ARITY) == "pow x2 x1".split()
    assert canonical_spelling("3".split(), ARITY) == ["3"]


# Terms f(a, b) for which f(x1, x1) + f(x2, x2) + f(x3, x4) + f(x4, x3) has look-alike variables that no symmetry exchanges:
# refinement leaves all four in one class, but only x1 with x2 and x3 with x4 can be exchanged.
LOOPS = ["* A sin B", "* sin A cos B", "* sin A exp B", "* cos A exp B", "* exp A sin B", "* exp A cos B", "sin * A sin B", "sin * A exp B",
         "cos * A sin B", "exp * A cos B", "/ A sin B", "/ A exp B", "pow A sin B", "pow A cos B", "pow A exp B", "* A pow B 2", "* A pow B 3",
         "* pow A 5 pow B 4", "* pow A 2 pow B 3", "sin * A pow B 2", "exp * A pow B 2", "* A inv sin B", "neg * A cos B", "- A sin B",
         "* A exp B"]


@pytest.mark.parametrize("term", LOOPS)
def test_a_choice_is_skipped_only_for_a_symmetry_that_keeps_the_classes(term):
    arity = {**ARITY, "cos": 1, "exp": 1}
    law = " ".join(["+ + +"] + [term.replace("A", a).replace("B", b) for a, b in (("x1", "x1"), ("x2", "x2"), ("x3", "x4"), ("x4", "x3"))])
    assert len({tuple(canonical_spelling(tokens, arity)) for tokens in _namings(law)}) == 1


def test_a_plain_sum_is_ordered_at_once(monkeypatch):
    monkeypatch.setattr(labelling, "MAX_LABELLINGS", 1)
    law = (" ".join(["+"] * 23) + " " + " ".join(f"x{i}" for i in range(1, 25))).split()
    assert sorted(structural_labels(law, ARITY).values()) == sorted(set(law) - {"+"})


def test_an_expression_that_cannot_be_named_is_held_out_and_cannot_be_registered(nameless, monkeypatch):
    _register(nameless, "/ x1 + x1 x2")
    monkeypatch.setattr(labelling, "MAX_LABELLINGS", 1)
    law = "+ * x1 x2 * x3 x4"
    assert nameless.is_held_out(law.split(), [])
    with pytest.raises(LabellingTooLarge):
        _register(nameless, law)
