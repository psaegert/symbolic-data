"""srbf's four problem types (ruled 2026-12-01; tools/catalog_build/problem_types.py, tags/problem_types.json): the
list covers every release problem exactly once, its expansion is the per-problem list, and every catalog carries the
types (each problem's ``problem_type``, each catalog's ``problem_types``)."""
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "tools" / "catalog_build"


def _module(name):
    sys.path.insert(0, str(BUILD))
    spec = importlib.util.spec_from_file_location(name, BUILD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _module("problem_types")
P = _module("paths")


def test_the_list_states_its_types_rule_and_evidence():
    doc = T.document()
    assert tuple(doc["types"]) == T.TYPES and doc["version"] >= 1 and doc["rule"] and doc["borderline_rulings"]
    for unit in doc["units"]:
        assert unit["type"] in T.TYPES and unit["unit"] in ("benchmark", "catalog", "subset", "problem"), unit
        assert (unit["key"] is None) == (unit["unit"] == "benchmark"), unit
        assert unit["rationale"] and "\n" not in unit["rationale"] and unit["problems"] >= 1, unit
        if unit["basis"] == "authors":
            assert unit["quote"] and unit["source"], unit
        else:
            assert unit["basis"] == "evidence (no author statement)" and unit["quote"] is None, unit
    text = json.dumps(doc)
    assert not re.search(r"(?i)private|sealed|decrypt|password|labeler|/home/", text)
    assert P.public(doc) == doc


def test_every_release_problem_takes_exactly_one_unit_and_the_expansion_is_the_per_problem_list():
    rows = T.release()
    assert len({(r["catalog"], r["eq_id"]) for r in rows}) == len(rows)
    hits = Counter()
    for r in rows:
        found = T.resolve(r["benchmark"], r["catalog"], r["eq_id"], r["subset"])
        assert found is not None, r
        i, unit = found
        assert unit["type"] == r["type"], (r, unit)
        hits[i] += 1
    units = T.document()["units"]
    assert set(hits) == set(range(len(units))), "a unit no release problem takes"
    assert all(units[i]["problems"] == n for i, n in hits.items())
    counts = T.document()["counts"]
    for t in T.TYPES:
        assert counts[t]["problems"] == sum(1 for r in rows if r["type"] == t)
        assert counts[t]["benchmarks"] == len({r["benchmark"] for r in rows if r["type"] == t})
    reference = os.environ.get("SYMBOLIC_DATA_TYPES_REFERENCE")          # the labelling's own per-problem file
    if reference:
        want = {tuple(sorted(r.items())) for r in json.load(open(reference))}
        assert {tuple(sorted(r.items())) for r in rows} == want


def _catalog_problems(path: Path):
    """(name, metadata, problems) of a release catalog file: problems eq_id -> (subset, problem_type)."""
    if path.suffix == ".yaml":
        doc = P.load_yaml(path)
        meta = doc["metadata"]
        frozen = {"erbench-syneq": "release__erbench-syneq.json", "erbench-oeis": "erbench-oeis.json"}.get(meta["name"])
        keep = set(json.loads(P.frozen_path(frozen).read_text())["ids"]) if frozen else None
        out = {str(k): (str(e.get("subset")), e.get("problem_type")) for k, e in doc["expressions"].items()
               if keep is None or str(k) in keep}
        return meta["name"], meta, out
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["_meta"].item()))
    out = {str(p["eq_id"]): (str((p.get("meta") or {}).get("subset")), (p.get("meta") or {}).get("problem_type"))
           for p in m["problems"]}
    return m["catalog"]["name"], m["catalog"].get("meta") or {}, out


def test_every_catalog_carries_its_problems_types():
    """Each release catalog's problems are the per-problem list's rows of that catalog (with their subsets), each
    problem carries its problem_type and the catalog its problem_types counts. Data catalogs are checked where a local
    build exists (build/data-catalogs, Hugging Face only)."""
    render = _module("render_draws")
    data = ROOT / "build" / "data-catalogs"
    files = render.release_catalogs(ROOT, data if data.exists() else None)
    by_catalog: dict[str, dict[str, tuple[str, str]]] = {}
    for r in T.release():
        by_catalog.setdefault(r["catalog"], {})[r["eq_id"]] = (r["subset"], r["type"])
    seen = set()
    for path in files:
        name, meta, problems = _catalog_problems(path)
        name = name if path.name != "fastsrb.v2.yaml" else "fastsrb"
        seen.add(name)
        assert problems == by_catalog[name], name
        assert meta.get("problem_types") == T.release_counts(name), name
    in_git = {name for name, rows in by_catalog.items()
              if any((d / f"{name}{s}").exists() for d in (ROOT / "assets/catalogs", ROOT / "assets_sa/catalogs")
                     for s in (".yaml", ".npz"))} | {"fastsrb"}
    assert in_git <= seen | {"fastsrb"}
    if data.exists():
        assert seen == set(by_catalog)


@pytest.mark.parametrize("unit, subset, want", [
    ({"unit": "problem", "key": "p1", "catalog": "c"}, "s", "problem"),
    ({"unit": "subset", "key": "s", "catalog": None}, "s", "subset"),
    ({"unit": "catalog", "key": "c", "catalog": "c"}, "s", "catalog"),
])
def test_the_most_specific_unit_wins(monkeypatch, unit, subset, want):
    units = [{"benchmark": "b", "unit": "benchmark", "key": None, "catalog": None, "type": "measured"},
             {"benchmark": "b", **unit, "type": "synthetic"}]
    monkeypatch.setattr(T, "_by_benchmark", lambda: {"b": list(enumerate(units))})
    assert T.resolve("b", "c", "p1", subset)[1]["unit"] == want
    assert T.type_of("b", "c", "p2", "other") == ("synthetic" if want == "catalog" else "measured")


def test_the_problem_types_are_the_one_classification():
    """The per-catalog origin tag the problem types replace is gone from the tag files and every catalog's metadata."""
    for name in ("tags.json", "judged.json"):
        rows = json.loads((BUILD / "tags" / name).read_text())
        assert not any(k.startswith("origin") for r in rows for k in r), name
    from symbolic_data import catalog_metadata
    for folder in (ROOT / "assets/catalogs", ROOT / "assets_sa/catalogs"):
        for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.npz")]):
            tags = catalog_metadata(path).get("tags")
            assert not (isinstance(tags, dict) and "origin" in tags), path.name


def test_apply_writes_each_problems_type_after_its_subset(tmp_path, monkeypatch):
    C = _module("catalog_tags")
    units = [{"benchmark": "toy-bench", "unit": "benchmark", "key": None, "catalog": None, "type": "handcrafted"},
             {"benchmark": "toy-bench", "unit": "problem", "key": "e2", "catalog": "toy", "type": "scientific"}]
    monkeypatch.setattr(C.problem_types, "_by_benchmark", lambda: {"toy-bench": list(enumerate(units))})
    monkeypatch.setattr(C.problem_types, "release", lambda: [
        {"catalog": "toy", "benchmark": "toy-bench", "eq_id": "e1", "subset": "toy", "type": "handcrafted"},
        {"catalog": "toy", "benchmark": "toy-bench", "eq_id": "e2", "subset": "toy", "type": "scientific"}])
    import yaml
    text = ("metadata:\n  name: toy\n  version: 1\n  benchmark: \"toy-bench\"\nexpressions:\n"
            "  e1:\n    subset: \"toy\"\n    raw: x\n  e2:\n    raw: x**2\n")
    path = tmp_path / "toy.yaml"
    path.write_text(text)
    row = {"catalog": "toy", "tags": [], "benchmark": "toy-bench", "srbf_changes": [], "subset_rule": True}
    C.apply_yaml(path, row, {})
    doc = yaml.safe_load(path.read_text())
    assert doc["metadata"]["problem_types"] == {"scientific": 1, "handcrafted": 1}
    assert {k: e["problem_type"] for k, e in doc["expressions"].items()} == {"e1": "handcrafted", "e2": "scientific"}
    lines = path.read_text().splitlines()
    assert lines[lines.index("  e1:") + 1:lines.index("  e1:") + 3] == ['    subset: "toy"', '    problem_type: "handcrafted"']
    assert C.apply_yaml(path, row, {}) == "unchanged"
