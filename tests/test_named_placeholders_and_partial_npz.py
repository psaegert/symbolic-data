"""A placeholder names the skeleton it could not realize; a frozen ``.npz`` loads a chosen subset of its problems."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from symbolic_data import ProblemCatalog, ProblemSource
from symbolic_data.errors import CatalogEntryError, NoValidSampleFoundError

ROOT = Path(__file__).resolve().parent.parent
RECIPE = ROOT / "configs" / "test" / "catalog_train.yaml"
NGUYEN = str(ROOT / "assets" / "catalogs" / "nguyen.yaml")


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _recipe(**extra):
    cfg = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    cfg["type"] = "lample_charton"
    cfg.update(extra)
    return cfg


def _failing_realize(seen, error):
    """A stand-in for ``catalog.realize`` that records each entry and fails it."""
    def realize(entry, *args, **kwargs):
        seen.append(entry)
        raise error
    return realize


def test_generate_mode_placeholders_name_their_skeleton(monkeypatch):
    source = ProblemSource({"catalog": _recipe(), "sampling": {"size": 4, "n_support": 16, "noise": 0.0,
                                                              "max_trials": 3}},
                           rng=np.random.default_rng(0))
    seen = []
    monkeypatch.setattr(source.catalog, "realize", _failing_realize(seen, NoValidSampleFoundError("no valid rows")))
    problems = list(source)
    assert len(problems) == 4 and all(p.is_placeholder for p in problems)
    assert len(seen) == 4 * 3                                  # every trial of every entry
    for k, problem in enumerate(problems):
        assert problem.placeholder_reason == "max_trials_exhausted"
        assert problem.skeleton == tuple(seen[3 * k].skeleton) and problem.skeleton


def test_set_mode_placeholders_name_their_skeleton(monkeypatch, tmp_path):
    seed = ProblemSource({"catalog": _recipe(), "sampling": {"size": 1}}).catalog
    seed.create(4, rng=np.random.default_rng(1))
    frozen = sorted(tuple(s) for s in seed.skeletons)
    spec = tmp_path / "frozen.yaml"         # a string ref with inline skeletons iterates a finite set
    spec.write_text(yaml.safe_dump(_recipe(skeletons=[list(s) for s in frozen])), encoding="utf-8")
    source = ProblemSource({"catalog": str(spec),
                            "sampling": {"n_support": 16, "n_validation": 0, "noise": 0.0, "method": "iterate",
                                         "max_trials": 1}})
    assert source.mode == "set"
    seen = []
    monkeypatch.setattr(source.catalog, "realize", _failing_realize(seen, NoValidSampleFoundError("no valid rows")))
    problems = list(source)
    assert [p.skeleton for p in problems] == [tuple(entry.skeleton) for entry in seen]
    assert sorted(p.skeleton for p in problems) == frozen


def test_a_permanent_entry_error_names_the_skeleton_and_the_reason(monkeypatch):
    source = ProblemSource({"catalog": _recipe(), "sampling": {"size": 2, "n_support": 16, "noise": 0.0}},
                           rng=np.random.default_rng(2))
    seen = []
    monkeypatch.setattr(source.catalog, "realize", _failing_realize(seen, CatalogEntryError("entry cannot compile")))
    problems = list(source)
    assert len(seen) == 2                                      # a permanent error is not retried
    assert [p.placeholder_reason for p in problems] == ["entry cannot compile"] * 2
    assert [p.skeleton for p in problems] == [tuple(entry.skeleton) for entry in seen]


def test_declarative_placeholders_stay_named_by_their_id(monkeypatch, engine):
    source = ProblemSource({"catalog": NGUYEN, "sampling": {"n_support": 8, "n_validation": 0, "noise": 0.0,
                                                            "method": "iterate", "max_trials": 1}},
                           simplipy_engine=engine)
    monkeypatch.setattr(source.catalog, "realize", _failing_realize([], NoValidSampleFoundError("no valid rows")))
    problems = list(source)
    assert len(problems) == 12 and all(p.is_placeholder and p.skeleton is None for p in problems)
    assert all(p.eq_id for p in problems)


@pytest.fixture(scope="module")
def frozen_file(engine, tmp_path_factory):
    source = ProblemSource({"catalog": NGUYEN, "sampling": {"n_support": 6, "n_validation": 2, "method": "iterate"}},
                           simplipy_engine=engine)
    catalog = source.to_catalog(name="nguyen-frozen")
    return catalog, catalog.save(tmp_path_factory.mktemp("npz") / "frozen.npz")


def _same(a, b):
    assert a.eq_id == b.eq_id and a.skeleton == b.skeleton and a.expression == b.expression
    for field in ("x_support", "y_support", "y_support_noisy", "x_validation", "y_validation", "y_validation_noisy"):
        assert np.array_equal(getattr(a, field), getattr(b, field))


def test_from_npz_loads_the_chosen_problems_in_order(frozen_file):
    catalog, path = frozen_file
    subset = ProblemCatalog.from_npz(path, indices=[5, 0, 11, 5])
    assert len(subset.problems) == 4 and subset.frozen and subset.name == catalog.name
    for problem, index in zip(subset.problems, [5, 0, 11, 5]):
        _same(problem, catalog.problems[index])


def test_from_npz_without_indices_loads_every_problem(frozen_file):
    catalog, path = frozen_file
    whole = ProblemCatalog.from_npz(path)
    assert len(whole.problems) == len(catalog.problems) == 12
    for a, b in zip(whole.problems, catalog.problems):
        _same(a, b)
    assert ProblemCatalog.from_npz(path, indices=[]).problems == []


@pytest.mark.parametrize("index", [12, -1])
def test_from_npz_refuses_an_index_outside_the_file(frozen_file, index):
    _, path = frozen_file
    with pytest.raises(IndexError, match="outside the file's 12 problems"):
        ProblemCatalog.from_npz(path, indices=[0, index])
