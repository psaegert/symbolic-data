"""A consumer's length test for fresh skeletons (``LampleChartonCatalog.length_test``): a skeleton it refuses is redrawn
by the rule of ``sample_strategy.max_length`` and counted; without one, nothing changes."""
import os
import pickle

import numpy as np
import pytest
import yaml

from symbolic_data import ProblemCatalog, ProblemSource, build_catalog
from symbolic_data.derivation import derive, network
from symbolic_data.errors import NoValidSampleFoundError
from symbolic_data.generative import LONG_FOR_TEST, LONG_STORED

SEED = 20261223
#: Over the length of about half of the derivation draws and of the tree draws.
SHORT = 12
LONG = 1024


def _catalog(kind, max_length=LONG, **derivation):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["type"] = kind
    config["simplipy_engine"] = "base"          # loads in a tenth of a second
    config["sample_strategy"] = {**config["sample_strategy"], "max_length": max_length, "max_tries": 50}
    if kind == "derivation":
        config["variables"] = [f"x{i}" for i in range(1, 25)]
        config["derivation"] = {"networks": {"share": 0.25}, **derivation}
    return build_catalog(config)


def _draws(catalog, n=30):
    """``n`` fresh skeletons, drawn as ``iter_entries`` draws them (a failed draw is drawn again), and the state the
    random numbers are left in."""
    rng, draws = np.random.default_rng(SEED), []
    while len(draws) < n:
        try:
            draws.append(tuple(catalog.sample_skeleton(new=True, rng=rng)[0]))
        except NoValidSampleFoundError:
            continue
    return draws, rng.bit_generator.state


KINDS = ["derivation", "lample_charton"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_refused_skeleton_is_redrawn_by_the_rule_of_max_length(kind):
    """The same bound as ``max_length`` and as a length test: the same draws from the same random numbers, and as many
    redraws, each under its own cause by name."""
    by_config = _catalog(kind, max_length=SHORT)
    by_test = _catalog(kind)
    by_test.length_test = lambda skeleton: len(skeleton) <= SHORT
    expected, state = _draws(by_config)
    draws, test_state = _draws(by_test)
    assert draws == expected and test_state == state
    assert max(map(len, draws)) <= SHORT
    n = by_config.length_redrawn[LONG_STORED]
    assert n > 0
    assert dict(by_config.length_redrawn) == {"longer than max_length simplified": n}
    assert dict(by_test.length_redrawn) == {"refused by the length test": n}
    if kind == "derivation":
        assert by_test.derivation_redrawn[LONG_FOR_TEST] == n
        assert by_test.derivation_redrawn[LONG_STORED] == 0


def test_a_refused_network_is_redrawn_as_a_network(monkeypatch):
    """Whether a draw is a network is decided once: every redraw of a call comes from the generator of its first."""
    catalog = _catalog("derivation", networks={"share": 0.5}, max_redraws=10)
    catalog.length_test = lambda skeleton: False
    calls = []
    for name, module in (("network", network), ("plain", derive)):
        sample = module.sample
        monkeypatch.setattr(module, "sample", lambda *args, _name=name, _sample=sample, **kwargs:
                            (calls[-1].append(_name), _sample(*args, **kwargs))[1])
    rng = np.random.default_rng(SEED)
    for _ in range(8):
        calls.append([])
        with pytest.raises(NoValidSampleFoundError):
            catalog.draw_skeleton(rng)
    assert {tuple(sorted(set(generators))) for generators in calls} == {("network",), ("plain",)}


@pytest.mark.parametrize("kind", KINDS)
def test_a_test_that_keeps_everything_changes_no_draw(kind):
    plain, tested = _catalog(kind), _catalog(kind)
    assert plain.length_test is None
    tested.length_test = lambda skeleton: True
    assert _draws(plain) == _draws(tested)
    assert not plain.length_redrawn and not tested.length_redrawn


@pytest.mark.parametrize("kind", KINDS)
def test_max_length_limits_what_the_test_is_asked(kind):
    """The test sees each simplified skeleton up to ``max_length``, as the catalog would return it, and no longer one."""
    catalog = _catalog(kind, max_length=SHORT)
    asked = []

    def length_test(skeleton):
        asked.append(skeleton)
        return len(skeleton) > 3

    catalog.length_test = length_test
    draws, _ = _draws(catalog)
    assert {type(skeleton) for skeleton in asked} == {tuple}      # the function cannot edit the skeleton
    assert max(map(len, asked)) <= SHORT
    assert set(draws) <= set(asked)
    assert min(map(len, draws)) > 3
    assert catalog.length_redrawn[LONG_STORED] > 0
    assert catalog.length_redrawn[LONG_FOR_TEST] == sum(len(skeleton) <= 3 for skeleton in asked) > 0


def test_a_test_that_refuses_everything_stops_the_draw():
    catalog = _catalog("derivation", max_redraws=20, networks={"share": 0.0})
    catalog.length_test = lambda skeleton: False
    with pytest.raises(NoValidSampleFoundError, match=LONG_FOR_TEST):
        catalog.draw_skeleton(np.random.default_rng(SEED))


@pytest.mark.parametrize("cause, attribute", [("refused by the length test", "length_test"),
                                              ("held out", "is_held_out")])
def test_the_tree_catalog_names_what_it_gave_up_on(cause, attribute):
    catalog = _catalog("lample_charton")
    setattr(catalog, attribute, lambda *args, **kwargs: attribute == "is_held_out")
    with pytest.raises(NoValidSampleFoundError) as error:
        catalog.sample_skeleton(new=True, rng=np.random.default_rng(1))
    assert str(error.value) == f"No skeleton accepted in 50 tries; redrawn by cause: {{'{cause}': 50}}"


@pytest.mark.parametrize("kind", KINDS)
def test_an_answer_that_is_not_a_bool_is_an_error(kind):
    """At the first skeleton: a source draws again after a refusal, so a function without a ``return`` would never
    show itself."""
    catalog = _catalog(kind)
    for answer in (None, 1, "yes"):
        catalog.length_test = lambda skeleton, answer=answer: answer
        with pytest.raises(TypeError, match=f"length_test must return True .* got {answer!r}"):
            catalog.too_long(["x1"])
    source = ProblemSource({"catalog": catalog, "sampling": {"n_support": 16}}, rng=np.random.default_rng(SEED))
    source.catalog.length_test = len
    with pytest.raises(TypeError, match="length_test must return True"):
        next(iter(source))
    assert not catalog.length_redrawn
    catalog.length_test = lambda skeleton: np.bool_(len(skeleton) < 2)
    assert catalog.too_long(["x1"]) is None
    assert catalog.too_long(["sin", "x1"]) == "refused by the length test"


@pytest.mark.parametrize("kind", KINDS)
def test_a_catalog_pickled_before_the_length_test_draws(kind):
    catalog = _catalog(kind)
    del catalog.length_test, catalog.length_redrawn
    restored = pickle.loads(pickle.dumps(catalog))
    assert restored.length_test is None and restored.length_redrawn == {}
    assert _draws(restored) == _draws(_catalog(kind))
    assert restored.too_long(["x1"] * (LONG + 1)) == LONG_STORED and restored.length_redrawn == {LONG_STORED: 1}


def test_a_catalog_of_fixed_problems_refuses_a_length_test():
    catalog = ProblemCatalog.from_problems([])
    with pytest.raises(TypeError, match="a ProblemCatalog takes no length_test"):
        catalog.length_test = lambda skeleton: True
    assert not hasattr(catalog, "length_test")


def test_the_parts_of_a_split_keep_the_test():
    catalog = _catalog("lample_charton")
    catalog.create(4, rng=np.random.default_rng(SEED))
    catalog.length_test = lambda skeleton: len(skeleton) <= SHORT
    for part in catalog.split(0.5, random_state=0):
        assert max(map(len, _draws(part)[0])) <= SHORT
        assert part.length_redrawn[LONG_FOR_TEST] > 0
    assert not catalog.length_redrawn


def test_stored_skeletons_are_not_tested():
    catalog = _catalog("lample_charton")
    catalog.create(5, rng=np.random.default_rng(SEED))
    catalog.length_test = lambda skeleton: False
    skeleton, _, _ = catalog.sample_skeleton(rng=np.random.default_rng(SEED))
    assert skeleton in catalog.skeletons and not catalog.length_redrawn


@pytest.mark.parametrize("kind", KINDS)
def test_a_source_draws_from_the_tested_catalog(kind):
    source = ProblemSource({"catalog": _catalog(kind), "sampling": {"n_support": 16}}, rng=np.random.default_rng(SEED))
    source.catalog.length_test = lambda skeleton: len(skeleton) <= SHORT
    problems = iter(source)
    lengths = [len(next(problems).skeleton) for _ in range(20)]
    assert max(lengths) <= SHORT
    assert source.catalog.length_redrawn[LONG_FOR_TEST] > 0
