"""A consumer's length test for fresh skeletons (``LampleChartonCatalog.length_test``): a skeleton it refuses is redrawn
by the rule of ``sample_strategy.max_length`` and counted; without one, nothing changes."""
import os

import numpy as np
import pytest
import yaml

from symbolic_data import ProblemSource, build_catalog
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
    """The same bound as ``max_length`` and as a length test: the same draws from the same random numbers (so a refused
    network is redrawn as a network), and as many redraws, under the test's own cause."""
    by_config = _catalog(kind, max_length=SHORT)
    by_test = _catalog(kind)
    by_test.length_test = lambda skeleton: len(skeleton) <= SHORT
    expected, state = _draws(by_config)
    draws, test_state = _draws(by_test)
    assert draws == expected and test_state == state
    assert max(map(len, draws)) <= SHORT
    n = by_config.length_redrawn[LONG_STORED]
    assert n > 0
    assert dict(by_config.length_redrawn) == {LONG_STORED: n}
    assert dict(by_test.length_redrawn) == {LONG_FOR_TEST: n}
    if kind == "derivation":
        assert by_test.derivation_redrawn[LONG_FOR_TEST] == n
        assert by_test.derivation_redrawn[LONG_STORED] == 0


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
        asked.append(tuple(skeleton))
        return len(skeleton) > 3

    catalog.length_test = length_test
    draws, _ = _draws(catalog)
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
