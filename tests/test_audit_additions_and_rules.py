"""The catalog builders' rules (tools/catalog_build): compilations kept whole (residue members copied from the
matched problem already in the release), the rule for paper-vs-code conflicts (follow what produced the authors'
published results), the added sets (LLM-SR oscillators, BMS Rössler, Brum et al.), the overlap fingerprint, the problem
flags, and the metadata catalog_tags.py writes (stars from the deviations, notes, flags)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

BUILD = Path(__file__).resolve().parents[1] / "tools" / "catalog_build"
REPO = BUILD.parents[1]


def _module(name, folder=BUILD):
    sys.path.insert(0, str(BUILD))
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = _module("build_formula_catalogs")
P = _module("paths")
T = _module("catalog_tags")
S = _module("scrbenchmark_rows")
D = _module("build_srsd_dummy", REPO / "tools")


# ------------------------------------------------------------------------------------------ compilations kept whole
def test_every_residue_member_copies_an_existing_problem_under_its_own_id_and_subset():
    sets = F.residues()
    assert {s["catalog"] for s in sets.values()} == {
        "scrbenchmark", "dgsr-additional-feynman", "dgsr-feynman-d-2-d-5-subsets", "shape-constrained-sr-synthetic",
        "kan-feynman-no-units-subset", "rsrm-constant-optimization-benchmark"}
    member = sets["interrupted-4"]["members"][0]
    entry = F.copied(member, REPO / "assets/catalogs")
    source = yaml.safe_load((REPO / "assets/catalogs/feynman.yaml").read_text())["expressions"][member["copy_of"].split(":")[1]]
    assert entry["prepared"] == source["prepared"] and entry["vars"] == source["vars"]
    assert entry["subset"] == member["subset"] and entry["meta"]["same_as"] == member["copy_of"]


@pytest.mark.parametrize("catalog, total", [("scrbenchmark", 120), ("dgsr-additional-feynman", 32),
                                            ("dgsr-feynman-d-2-d-5-subsets", 15), ("shape-constrained-sr-synthetic", 19),
                                            ("rsrm-constant-optimization-benchmark", 97)])
def test_the_compilations_hold_their_published_size(catalog, total):
    doc = yaml.safe_load((REPO / f"assets/catalogs/{catalog}.yaml").read_text())
    assert len(doc["expressions"]) == total


def test_every_scrbenchmark_formula_computes_its_authors_published_rows():
    rows = json.loads(S.SAMPLE.read_text())["problems"]
    entries = S.entries()
    assert set(rows) == set(entries) and all(len(r) == S.SAMPLE_ROWS for r in rows.values())
    found = {k: S.deviation(e, np.array(rows[k])) for k, e in entries.items()}
    assert not {k: d for k, d in found.items() if not S.fits(*d)}


def test_a_copy_that_differs_from_its_compilation_takes_the_compilations_formula():
    member = next(m for m in F.residues()["critic-1"]["members"] if m["id"] == "FeynmanBonus6")
    built = F.copied(member, REPO / "assets/catalogs", F.RULE_FIXES[("critic-1", "FeynmanBonus6")])
    assert built == S.entries()["FeynmanBonus6"] and "same_as" not in built["meta"]
    rows = np.array(json.loads(S.SAMPLE.read_text())["problems"]["FeynmanBonus6"])
    for form in built["accept"]:
        assert S.fits(*S.deviation({**built, "prepared": form}, rows)), form
    plain = F.copied(member, REPO / "assets/catalogs")                       # FastSRB's problem: epsilon not squared
    assert not S.fits(*S.deviation(plain, rows))


def _srsd_misses(entries):
    """The problems whose formula misses the first rows SRSD publishes for them. The rows are rounded to float32 (at most
    1.4e-3 of the target, I.30.3), and a target below 1e-37 is 0 or a few digits there: such a row is left out."""
    rows = {k: np.array(v) for k, v in json.loads(D.SAMPLE.read_text())["problems"].items()}
    assert set(rows) == set(entries) and all(len(v) == D.SAMPLE_ROWS for v in rows.values())
    rows = {k: v[np.abs(v[:, -1]) >= 1e-37] for k, v in rows.items()}
    assert all(len(v) for v in rows.values())
    return {k for k, e in entries.items() for undefined, largest in [S.deviation(e, rows[k])] if undefined or largest > 2e-3}


def test_every_srsd_dummy_formula_computes_srsds_published_rows():
    entries = P.load_yaml(P.CATALOGS / "srsd-dummy.yaml")["expressions"]
    assert _srsd_misses(entries) == set(D.EQ_FUNC_FORMS) == {"I.34.14", "B13"}       # the rows follow another law there
    assert _srsd_misses({k: {**e, "prepared": D.eq_func_form(k, e) or e["prepared"]} for k, e in entries.items()}) == set()


def test_srsd_dummy_takes_its_own_law_where_srsds_data_differ_from_fastsrb():
    spec = json.loads((REPO / "assets/upstream/srsd/srsd_dummy_spec.json").read_text())
    built = D.build(spec, D.FASTSRB, D.CURRENT)[0]["expressions"]
    shipped = P.load_yaml(D.CURRENT)["expressions"]
    label = [{**e, "meta": {k: v for k, v in e["meta"].items() if k != "base_catalog"}} for x in (built, shipped) for e in x.values()]
    assert list(built) == list(shipped) and label[:len(built)] == label[len(built):]
    fastsrb = P.load_yaml(D.FASTSRB)["expressions"]
    assert {k for k in built if built[k]["raw"] != fastsrb[k]["raw"]} == set(D.LAW_FIXES) == {"III.9.52"}
    law = built["III.9.52"]
    assert _srsd_misses({**shipped, "III.9.52": {**law, "prepared": law["accept"][0]}}) == set(D.EQ_FUNC_FORMS)
    unsquared = D.renumber(fastsrb["III.9.52"]["prepared"], {"v1": "v2", "v2": "v3", "v3": "v4", "v4": "v5", "v5": "v7"})
    assert "III.9.52" in _srsd_misses({**shipped, "III.9.52": {**law, "prepared": unsquared}})


# ------------------------------------------------------------------------------------------- paper vs code (data)
def _record(tag, eq_id):
    return next(p for p in P.final_problems() if p["set"] == tag and p["id"] == eq_id)


def test_dgsr_a32_and_ai_feynman_i_16_6_follow_the_code_and_the_data():
    a32 = F.fixed(_record("interrupted-5", "Feynman-A-32"))
    assert {(v["low"], v["high"]) for v in a32["variables"]} == {(1.0, 3.0)}
    i166 = F.fixed(_record("interrupted-6", "I.16.6"))
    variables, latent, _ = F.inputs_of(i166)
    assert variables["v1"]["expr"] == "u/c" and variables["v2"]["expr"] == "v/c"
    assert latent["c"]["sample_range"] == [1.0, 5.0]
    korns = F.fixed(_record("fresh-30", "Korns-15"))
    assert {(v["low"], v["high"]) for v in korns["variables"]} == {(0.0, 50.0)}


def test_a_patch_naming_an_input_the_record_lacks_is_refused(monkeypatch):
    monkeypatch.setitem(F.RULE_FIXES, ("fresh-30", "Korns-15"), {"variables": {"nope": {"low": 0.0}}})
    with pytest.raises(KeyError, match="no inputs"):
        F.fixed(_record("fresh-30", "Korns-15"))


def test_weber_fechner_keeps_the_authors_half_grid():
    from symbolic_data._evaluation import load_engine
    problem = F.points_problem(F.fixed(_record("critic-2", "weber_fechner_law")), "t-points", "t", load_engine(None))
    x = np.asarray(problem.x_support)
    assert len(x) == 5050 and np.all(x[:, 0] <= x[:, 1])


# ------------------------------------------------------------------------------------------------- the added sets
def test_the_added_sets_are_read_as_survey_records():
    added = P.additions()
    assert set(added["sets"]) == {"llm-sr-oscillators", "bms-rossler", "brum-2025"}
    by_set = {}
    for p in P.final_problems():
        by_set.setdefault(p["set"], []).append(p)
    assert len(by_set["llm-sr-oscillators"]) == 2 and len(by_set["bms-rossler"]) == 2 and len(by_set["brum-2025"]) == 28
    assert P.data_set_record("bms-rossler")["datasets"][0]["noise_sd"] == 5.0
    assert all(p.get("gt_reason") and p.get("gt_fvu_bound") for p in by_set["bms-rossler"])
    assert P.licenses()["bms-rossler"]["redistribute"] == "yes, restricted repo"


def test_the_dynamical_systems_generator_regenerates_the_recorded_bytes():
    import hashlib
    G = _module("sr_dynamical_systems")
    rows = G.generate()
    assert len(rows) == 28
    for rec in P.data_set_record("brum-2025")["datasets"]:
        for role, want in rec["arrays"].items():
            assert hashlib.sha256(np.ascontiguousarray(rows[rec["id"]][role]).tobytes()).hexdigest() == want["sha256"]


# ---------------------------------------------------------------------------------------------- overlap and flags
def test_the_law_fingerprint_ignores_renaming_and_rewriting_but_not_constants():
    ov = _module("overlap")
    assert ov.law_key("v1*v2 + sin(v1)") == ov.law_key("sin(v2) + v2*v1")
    assert ov.law_key("2*(v1 + v2)") == ov.law_key("2*v1 + 2*v2")
    assert ov.law_key("v1*v2 + sin(v1)") != ov.law_key("v1*v2 + 2*sin(v1)")


def test_flag_helpers():
    x = np.linspace(0.0, 1.0, 50)[:, None]
    assert T._single_input_r2(np.column_stack([x, np.ones_like(x)]), 3 * x[:, 0] + 1) > 0.999
    assert T._single_input_r2(x, np.sin(20 * x[:, 0])) < 0.5
    assert T._ordered(x, {"random": 0.2}) and not T._ordered(x, "given")
    assert set(T.FLAGS) == {"trivial", "low-signal", "target-leak", "tiny", "ordered"}


# ---------------------------------------------------------------------------- the metadata catalog_tags.py writes
def _yaml(tmp_path, display=None):
    head = "metadata:\n  name: toy\n" + (f"  display_name: {display}\n" if display else "") + "  version: 1\n"
    path = tmp_path / "toy.yaml"
    path.write_text(head + "  source_record: catalog-prep/sets/fresh-1.json\n  description: a toy\nexpressions:\n  e: {}\n")
    return path


def test_apply_writes_benchmark_star_notes_and_flags_and_removes_record_ids(tmp_path):
    path = _yaml(tmp_path)
    dev = {"changes": [{"kind": "filled", "problems": 1, "text": "x"}], "follows_first_publication": ["as Keijzer"],
           "paper_vs_code": ["the code's range"]}
    row = {"tags": ["srbf-modified"], "benchmark": "toy-bench", "srbf_changes": dev["changes"],
           "srbf_notes": T.notes_of(dev), "star": T.starred_by(dev), "problem_flags": {"trivial": ["e"]}}
    T.apply_yaml(path, row, {})
    md = yaml.safe_load(path.read_text())["metadata"]
    assert md["benchmark"] == "toy-bench" and md["display_name"] == "toy*" and md["problem_flags"] == {"trivial": ["e"]}
    assert md["tags"] == {"tags": ["srbf-modified"]}             # no origin: the problem types replace it
    assert md["srbf_notes"] == ["Follows the defining publication: as Keijzer", "Paper and code differ: the code's range"]
    assert "source_record" not in md and md["description"] == "a toy"
    T.apply_yaml(path, {**row, "star": False, "srbf_notes": [], "problem_flags": {}}, {})
    md = yaml.safe_load(path.read_text())["metadata"]
    assert "display_name" not in md and "srbf_notes" not in md and "problem_flags" not in md


def test_every_deviation_earns_a_star_running_part_of_a_benchmark_included():
    assert all(T.starred_by({"changes": [{"kind": k, "problems": 1, "text": "x"}]}) for k in ("part", "changed", "filled", "kept"))
    assert not T.starred_by({"changes": [], "follows_first_publication": ["as Keijzer"], "compilation_code": ["x"]})


# ------------------------------------------------------------------------------------------------ the review round
def test_a_catalog_whose_problems_changed_carries_its_bumped_version():
    files = {"fastsrb": "fastsrb.v2"}                                     # fastsrb@1 stays as hosted in fastsrb.yaml
    for name, version in P.VERSIONS.items():
        path = REPO / "assets/catalogs" / f"{files.get(name, name)}.yaml"
        if path.exists():
            assert yaml.safe_load(path.read_text().split("\nexpressions:", 1)[0])["metadata"]["version"] == version, name
        elif (REPO / "assets/catalogs" / f"{name}.npz").exists():
            from symbolic_data import catalog_metadata
            assert catalog_metadata(REPO / "assets/catalogs" / f"{name}.npz")["version"] == version, name


def test_a_data_build_with_another_pandas_stops(monkeypatch):
    monkeypatch.setattr(P, "build_environment", lambda: {"pandas": "0.0.1"})
    monkeypatch.delenv("SYMBOLIC_DATA_ANY_PANDAS", raising=False)
    with pytest.raises(SystemExit, match="pandas"):
        P.check_build_environment()
    monkeypatch.setenv("SYMBOLIC_DATA_ANY_PANDAS", "1")
    assert P.check_build_environment()["pandas"] == "0.0.1"


def test_physo_appendix_b_follows_the_authors_scripts():
    wave = F.fixed(_record("fresh-57", "appb-wave-interference"))
    assert [v["name"] for v in wave["variables"]] == ["E_1", "dPhi"] and "3.5" in wave["formula"]
    planck = F.fixed(_record("fresh-57", "appb-black-body-photon-count"))
    assert "6.123" in planck["formula"]


def test_all_27_kan_formulas_have_inputs_and_the_20_draw_ai_feynman_variables():
    kan = [p for p in P.final_problems() if p["set"] == "interrupted-6"]
    assert len(kan) == 21                                          # 1 + 20 (the 6 others are copies of feynman entries)
    i918 = next(p for p in kan if p["id"] == "I.9.18")
    variables, latent, _ = F.inputs_of(F.fixed(i918))
    assert variables["v1"]["expr"] == "m2/m1" and latent["x1"]["sample_range"] == [3.0, 4.0]
    doc = yaml.safe_load((REPO / "assets/catalogs/kan-feynman-no-units-subset.yaml").read_text())
    assert len(doc["expressions"]) == 27


def test_compilations_follow_their_own_code_and_standalone_sets_their_defining_publication():
    k14 = F.fixed(_record("fresh-46", "Korns-14"))
    assert k14["formula"].startswith("22.0 + ")
    k15 = {v["name"]: (v["low"], v["high"]) for v in F.fixed(_record("fresh-46", "Korns-15"))["variables"]}
    assert k15["x2"] == (0.0, 50.0) and k15["x0"] == (-50.0, 50.0)
    n9 = F.fixed(_record("fresh-31", "Nguyen-9"))
    assert {(v["low"], v["high"]) for v in n9["variables"]} == {(0.0, 1.0)}
    legacy = F.fixed(_record("interrupted-1", "Korns-15"))
    assert [v["name"] for v in legacy["variables"]] == ["x_0", "x_1", "x_2", "x_3"]
    assert F.fixed(_record("interrupted-1", "Uy2011-F9")) == _record("interrupted-1", "Uy2011-F9")
    korns = yaml.safe_load((REPO / "assets/catalogs/korns.yaml").read_text())["expressions"]
    assert "22.0-(4.2" in korns["Korns-14"]["prepared"].replace(" ", "") or "-4.2" in korns["Korns-14"]["prepared"]


# ------------------------------------------------------------------- nested averaging: benchmark > subset > problem
def test_the_middle_level_is_the_part_then_the_authors_subset_then_the_catalog():
    assert T.middle_level("soose-fc", "iid", "fc") == ("fc", "iid")
    assert T.middle_level("fastsrb", "easy", None) == ("easy", None)
    assert T.middle_level("keijzer-points", "all", None) == ("keijzer", None)
    assert T.middle_level("gecco-2013-2017-real-restricted", None, None) == ("gecco-2013-2017-real", None)


def test_the_subset_writer_changes_nothing_but_the_subsets(tmp_path):
    text = ("metadata:\n  name: toy\n  version: 1\nexpressions:\n  e1:\n    raw: x\n    subset: all\n    vars:\n"
            "      v1:\n        name: x\n  'e.2':\n    raw: y\n    subset: iid\n")
    new = T.subsets_yaml(text, "toy", "fc", {})
    doc = yaml.safe_load(new)
    assert doc["expressions"]["e1"]["subset"] == "fc" and "subset_detail" not in doc["expressions"]["e1"]
    assert doc["expressions"]["e.2"]["subset"] == "fc" and doc["expressions"]["e.2"]["subset_detail"] == "iid"
    assert doc["expressions"]["e1"]["vars"] == {"v1": {"name": "x"}}


def test_sibling_catalogs_share_one_benchmark_and_every_release_problem_has_a_subset():
    rows = json.loads((BUILD / "tags" / "benchmarks.json").read_text())
    of = {c: b["benchmark"] for b in rows for c in b["catalogs"]}
    assert {of[c] for c in ("erbench-syneq", "erbench-oeis", "erbench-public-legacy-formulas")} == {"erbench"}
    assert {of[c] for c in ("soose-nc", "soose-wc", "soose-fc")} == {"soose"}
    assert of["llm-sr-oscillators"] == of["llm-sr-bactgrow"] == "llm-sr"
    assert of["feynman"] != of["srbench-2021-strogatz"] and of["kim-et-al-eql-benchmark-functions"] != of["eql-cart-pendulum"]
    for name in ("soose-fc", "keijzer", "scrbenchmark"):
        doc = yaml.safe_load((REPO / f"assets/catalogs/{name}.yaml").read_text())
        assert all(e.get("subset") for e in doc["expressions"].values()), name
