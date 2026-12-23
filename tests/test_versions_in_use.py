"""tags/versions_in_use.json and what it is for: changed problems never go out under a version that is already in use."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/catalog_build"))
import build_formula_catalogs as F  # noqa: E402
import paths as P  # noqa: E402
import versions_in_use as V  # noqa: E402


@pytest.mark.parametrize("catalog", ["geobench", "kan-toy-functions"])
def test_changed_problems_do_not_reuse_a_version_in_use(catalog, monkeypatch):
    """Both catalogs are at version 2, which is published and was rendered."""
    before = P.load_yaml(P.CATALOGS / f"{catalog}.yaml")["expressions"]
    assert P.version_of(catalog) == P.used_version(catalog) == 2
    V.check_version(catalog, before, copy.deepcopy(before))

    planted = copy.deepcopy(before)
    first = next(iter(planted))
    planted[first]["prepared"] = f"2*({planted[first]['prepared']})"
    with pytest.raises(SystemExit, match=f"{catalog}: 1 problem changed .*version above 2"):
        V.check_version(catalog, before, planted)
    planted.pop(first)
    with pytest.raises(SystemExit, match="version above 2"):
        V.check_version(catalog, before, planted)
    monkeypatch.setitem(P.VERSIONS, catalog, 3)
    V.check_version(catalog, before, planted)


@pytest.mark.parametrize("tag, catalog", [("fresh-66", "kan-toy-functions"), ("critic-0", "geobench"),
                                          ("fresh-104", "decomposable-nsr-synthetic-e1-e13")])
def test_a_rebuild_passes_where_nothing_changed_and_stops_before_it_overwrites_a_change(tag, catalog, tmp_path, monkeypatch):
    """The builder itself, against the committed file with everything catalog_tags.py has added to it."""
    target = tmp_path / f"{catalog}.yaml"
    shutil.copy(P.CATALOGS / target.name, target)
    monkeypatch.setattr(sys, "argv", ["build_formula_catalogs.py", "--only", tag, "--out", str(tmp_path)])
    before = P.load_yaml(target)["expressions"]
    F.main()
    built = P.load_yaml(target)["expressions"]
    assert all("problem_type" in e for e in before.values()) and not any("problem_type" in e for e in built.values())
    assert {k: V.definition(e) for k, e in built.items()} == {k: V.definition(e) for k, e in before.items()}

    first = next(iter(built))
    planted = target.read_text().replace(f"  {first}:\n", f"  {first}:\n    planted: true\n", 1)
    target.write_text(planted)
    with pytest.raises(SystemExit, match=f"{catalog}: 1 problem changed \\({first}\\).*version above 2"):
        F.main()
    assert target.read_text() == planted


def test_the_table_follows_the_manifests_and_never_goes_down():
    table = {"a": {"published": 1, "rendered": 3}, "b": {"published": None, "rendered": 1}}
    published = V.published_versions({"a": {"type": "catalog", "versions": {"1": {}, "2": {}, "10": {}}}, "c": {"versions": {"1": {}}}})
    rendered = V.rendered_versions({"catalogs": {"a": {"version": 2}, "b": {"version": 2}, "d": {"version": None}}})
    assert V.updated(table, [published], [rendered]) == {
        "a": {"published": 10, "rendered": 3}, "b": {"published": None, "rendered": 2}, "c": {"published": 1, "rendered": None}}


@pytest.mark.parametrize("column", ["published", "rendered"])
def test_an_outdated_entry_in_either_column_is_found_and_corrected(column, tmp_path, monkeypatch, capsys):
    current = {"a": {"published": 2, "rendered": 2}, "b": {"published": 1, "rendered": 1}}
    planted = copy.deepcopy(current)
    planted["a"][column] = 1
    (tmp_path / "hub.json").write_text(json.dumps({"a": {"versions": {"1": {}, "2": {}}}, "b": {"versions": {"1": {}}}}))
    (tmp_path / "draws.json").write_text(json.dumps({"catalogs": {"a": {"version": 2}, "b": {"version": 1}}}))
    monkeypatch.setattr(V, "TABLE", tmp_path / "table.json")
    manifests = ["--published", str(tmp_path / "hub.json"), "--rendered", str(tmp_path / "draws.json")]

    V.TABLE.write_text(json.dumps({"about": "x", "catalogs": planted}))
    with pytest.raises(SystemExit, match=f"in 1 places:\na: {column} 2, the table says 1"):
        V.main([*manifests, "--check"])
    assert json.loads(V.TABLE.read_text())["catalogs"] == planted                      # --check writes nothing
    V.main(manifests)
    assert json.loads(V.TABLE.read_text()) == {"about": "x", "catalogs": current}
    V.main([*manifests, "--check"])
    assert "is up to date" in capsys.readouterr().out
