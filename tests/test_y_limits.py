"""The limits on y that three benchmarks' authors draw their points under (tools/catalog_build/y_limits.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "catalog_build"))
import build_formula_catalogs as F  # noqa: E402
import y_limits as Y  # noqa: E402

from symbolic_data._evaluation import evaluate, load_engine  # noqa: E402
from symbolic_data.catalog import ProblemCatalog  # noqa: E402
from symbolic_data.inputs import constraint_mask, draw_rows, spec_for_test_rows  # noqa: E402

CATALOGS = REPO / "assets" / "catalogs"
NSRWH = ["nsrwh-train-nc", "nsrwh-train-wc", "nsrwh-only-five-variables-nc", "nsrwh-only-five-variables-wc"]
LIMITS = {**{name: ("<", 65504) for name in [*NSRWH, "reproduction-bias-not-included-test-sets"]},
          "symformer-in-domain-synthetic-evaluation": ("<=", 10_000_000)}


def _entries(name: str) -> dict:
    return yaml.load((CATALOGS / f"{name}.yaml").read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["expressions"]


def test_every_problem_of_the_three_benchmarks_names_its_limit_and_no_other_problem_of_the_survey_does():
    for name, (op, limit) in LIMITS.items():
        for eq_id, entry in _entries(name).items():
            assert entry["row_constraints"] == [Y.constraint(entry["prepared"], op, limit)], (name, eq_id)
            assert entry["y_rule"] and "authors_test_unrealizable" not in entry, (name, eq_id)
    with_a_rule = {p.stem for p in CATALOGS.glob("*.yaml") if "\n    y_rule:" in p.read_text()}
    assert with_a_rule == {*LIMITS, "livermore2"}


@pytest.mark.parametrize("name", list(LIMITS))
def test_the_constraint_keeps_exactly_the_rows_whose_target_is_within_the_limit(name):
    """The constraint repeats the formula, in the constraints' own spelling: it has to compute the target."""
    op, limit = LIMITS[name]
    engine, catalog = load_engine(None), ProblemCatalog.from_yaml(CATALOGS / f"{name}.yaml")
    beyond = 0
    respelled = [k for k, e in catalog.entries.items() if Y.constraint(e.prepared, op, limit) != f"abs({e.prepared}) {op} {limit}"]
    for eq_id in dict.fromkeys([*respelled[:12], *list(catalog.entries)[::25]]):
        entry = catalog.entries[eq_id]
        compiled = catalog._compiled(entry, engine)
        order = compiled["variable_order"]
        regions = [(entry.variables, entry.meta)] + ([spec_for_test_rows(entry.variables, entry.meta)] if "test" in entry.meta else [])
        for variables, meta in regions:
            x = draw_rows(variables, meta, order, 2000, np.random.default_rng(3))
            with np.errstate(all="ignore"):
                y = np.broadcast_to(np.asarray(evaluate(compiled, {k: x[:, i] for i, k in enumerate(order)}), dtype=float).reshape(-1), 2000)
                within = np.abs(y) < limit if op == "<" else np.abs(y) <= limit
            finite = np.isfinite(y)
            assert np.array_equal(constraint_mask(meta, x, order)[finite], within[finite]), eq_id
            beyond += int((finite & ~within).sum())
    assert beyond > 0                                                     # the limit does turn rows away in this catalog


def test_the_three_rare_test_regions_are_drawn_as_the_authors_draw_them():
    engine, name = load_engine(None), "nsrwh-only-five-variables-nc"
    catalog = ProblemCatalog.from_yaml(CATALOGS / f"{name}.yaml")
    rare = {k for k, e in catalog.entries.items() if "draws_per_point" in e.meta.get("test", {})}
    assert {("fresh-77", k) for k in rare} == Y.RARE_TEST_POINTS and len(rare) == 3
    for eq_id in rare:
        entry = catalog.entries[eq_id]
        assert entry.meta["test"]["draws_per_point"] == 5000
        rows = catalog.realize(entry, 32, np.random.default_rng(5), engine=engine, part="test")
        assert np.abs(rows.y).max() < 65504 and np.abs(rows.x).max() > 10     # beyond the range the points to fit come from


def test_a_function_is_spelled_as_the_constraints_know_it():
    assert Y.constraint("asin(v1) + Abs(v2)*cot(v1*(v2 + 1))", "<", 10) == "abs(arcsin(v1) + abs(v2)*(1/tan(v1*(v2 + 1)))) < 10"
    assert Y.constraint("acot(cot(v1))", "<", 10) == "abs(arctan(1/((1/tan(v1))))) < 10"


def test_a_set_whose_authors_name_no_limit_gets_none():
    entry = {"prepared": "exp(v1)", "row_constraints": ["v1 > 0"]}
    assert Y.limited("fresh-30", "Korns-15", entry) is entry
    assert Y.limited("fresh-84", "x", entry)["row_constraints"] == ["v1 > 0", "abs(exp(v1)) <= 10000000"]


def test_a_test_region_without_a_valid_point_stops_the_build(monkeypatch):
    def entry():
        return {"raw": "log(x)", "prepared": "log(v1)", "n_variables": 1,
                "vars": {"v1": {"name": "x", "sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]},
                         "v0": {"name": "y"}},
                "test": {"vars": {"v1": {"sample_range": [-2.0, -1.0]}}}}
    with pytest.raises(SystemExit, match="no valid point in the authors' test region"):
        F.check({"a": entry()}, 8, load_engine(None))
    monkeypatch.setattr(F, "NO_TEST_POINT", {"a"})
    entries = {"a": entry()}
    assert F.check(entries, 8, load_engine(None)) == {} and "authors_test_unrealizable" in entries["a"] and "test" not in entries["a"]
