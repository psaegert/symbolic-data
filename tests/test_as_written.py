"""Formulas as written (owner rulings 2026-11-26/27; tools/catalog_build/as_written.py): a catalog's prepared formula is
the authors' formula with 1:1 renames only, pi and e stay names, named constants become numbers, and every prepared
formula computes its raw formula as SimpliPy reads it (formula_gate)."""
import importlib.util
import sys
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


A = _module("as_written")
G = _module("formula_gate")
P = _module("paths")


@pytest.fixture(scope="module")
def engine():
    from symbolic_data._evaluation import load_engine
    return load_engine(None)


# ------------------------------------------------------------------------------------------------------ the renames
def test_only_the_names_change_and_the_spacing_stays():
    assert A.as_written("Y * A * x / d", {"Y": "v1", "A": "v2", "x": "v3", "d": "v4"}) == "v1 * v2 * v3 / v4"
    assert A.as_written("3.0 + (2.13*log(x4))", {"x4": "v5"}) == "3.0 + (2.13*log(v5))"
    assert A.as_written("(x+y)**2 - x**2", {"x": "v1", "y": "v2"}) == "(v1+v2)**2 - v1**2"


def test_pi_and_e_stay_names_and_named_constants_become_numbers():
    assert A.as_written("2*pi*r", {"r": "v1"}) == "2*pi*v1"
    assert A.as_written("E**x", {"x": "v1"}) == "e**v1"                       # sympy's E is Euler's number
    assert A.as_written("E*x", {"E": "v1", "x": "v2"}) == "v1*v2"            # an input named E stays an input
    assert A.as_written("G*m/c**2", {"m": "v1"}, {"G": 6.6743e-11, "c": "2.99792458e8"}) == \
        "6.6743e-11*v1/2.99792458e8**2"
    assert A.as_written("a - b", {"a": "v1"}, {"b": -1.5}) == "v1 - (-1.5)"


def test_sympy_spellings_simplipy_reads_otherwise_are_renamed():
    assert A.as_written("-2*pi*Symbol('I')*U", {"I": "v1", "U": "v2"}) == "-2*pi*v1*v2"
    assert A.as_written("Sum(1/i, (i, 1, x))", {"x": "v1"}) == "harmonic(v1)"
    assert A.as_written("log(x_0/x_1, 10) + log(x_2, E)", {"x_0": "v1", "x_1": "v2", "x_2": "v3"}) == \
        "logn(10, v1/v2) + log(v3)"
    assert A.as_written("Abs(x) + arcsin(x) + cot(x) + ln(x)", {"x": "v1"}) == "Abs(v1) + arcsin(v1) + cot(v1) + ln(v1)"


@pytest.mark.parametrize("formula", ["Piecewise((x, x > 0), (-x, True))", "hyper((1, 2), (3,), x)", "x + q",
                                     "x if x > 0 else 0", "gamma(x)"])
def test_what_renames_cannot_write_is_refused(formula):
    with pytest.raises(A.NotWritable):
        A.as_written(formula, {"x": "v1"})


def test_the_heads_left_as_written_are_the_heads_simplipy_reads(engine):
    from symbolic_data.token_ops import written_arity
    arity = written_arity(engine)
    assert A.OPERATORS | A.DEFINED == {h for h in arity if h.isidentifier()}
    assert A.ALIASES == set(engine.operator_aliases)
    for head in sorted(A.READABLE):
        n = arity.get(head) or arity[engine.operator_aliases[head]]
        args = ", ".join(["x"] * n)
        assert engine.read_infix(f"{head}({args})", mask_numbers=False)[1:] == ["x"] * n, head


# ---------------------------------------------------------------------------------------------------------- the gate
def test_the_gate_evaluates_the_prepared_formula_as_simplipy_reads_it(engine):
    box = [(0.5, 2.0), (0.5, 2.0)]
    ok = G.compare("cot(x)*sqrt(y) + E**x", ["x", "y"], "cot(v1)*sqrt(v2) + e**v1", box, engine=engine)
    # sympy evaluates sqrt(y) and exp(x), SimpliPy rootn(y, 2) and e**x: the same values to a few ulps, not bit for bit
    # (which ulp depends on the platform's math library); a misreading moves them by far more
    assert ok["ok"] and ok["max_rel"] <= 4 * np.finfo(float).eps
    with pytest.raises(G.GateError):                                    # the inputs swapped: another law
        G.gate("cat", "p", "x/y", ["x", "y"], "v2/v1", box, engine=engine)
    with pytest.raises(G.GateError):                                    # 1/2*x is not 1/(2*x)
        G.gate("cat", "p", "1/(2*x)", ["x", "y"], "1/2*v1", box, engine=engine)


def test_a_pinned_points_truth_that_misses_its_rows_stops_the_build(engine):
    B = _module("build_formula_catalogs")
    from symbolic_data._evaluation import compile_expression
    x = np.linspace(1.0, 2.0, 16)[:, None]
    compiled = compile_expression(engine, "t", "sqrt(v1)", {"v1": {}})
    B.points_gate("cat-points", "t", compiled, x, np.sqrt(x[:, 0]))
    with pytest.raises(B.formula_gate.GateError):
        B.points_gate("cat-points", "t", compiled, x, np.sqrt(x[:, 0]) + 1e-6)


# ------------------------------------------------------------------------------------------------- the catalogs
def _entries():
    W = _module("written_catalogs")
    for folder in (ROOT / "assets/catalogs", ROOT / "assets_sa/catalogs"):
        for path in sorted(folder.glob("*.yaml")):
            if path.stem.startswith("lample-charton") or path.name == "fastsrb.yaml":    # recipes; fastsrb@1 as hosted
                continue
            doc = P.load_yaml(path)
            items = list(doc["expressions"].items())
            if len(items) > 2000:                                       # ERBench SynEq: a fixed sample
                items = items[::16]
            for eq_id, entry in items:
                yield W, path.stem, str(eq_id), entry


def test_every_prepared_formula_is_its_raw_formula_as_written(engine):
    """SimpliPy reads each prepared formula as the tree of its raw formula (or of the target the authors fit) with the
    raw names renamed to inputs or numbers: nothing reordered, simplified, expanded or folded, pi and e as names."""
    bad = []
    for W, catalog, eq_id, entry in _entries():
        formula, assigned = W.authors_formula(str(entry["raw"]))
        target = str(entry.get("target") or "")
        if target.startswith("the authors fit "):
            formula = target[len("the authors fit "):].split(", not the published law itself")[0]
        inputs = {(spec or {}).get("name") for key, spec in entry["vars"].items() if key != "v0"}
        if W.align(formula, str(entry["prepared"]), engine, assigned, inputs) is None:
            bad.append(f"{catalog}:{eq_id}")
            continue
        tree = engine.read_infix(str(entry["prepared"]).replace("^", "**"), mask_numbers=False)
        if any(W._PI.match(t) or W._E.match(t) for t in tree) and not any(
                W._PI.match(t) or W._E.match(t) for t in engine.read_infix(formula.replace("^", "**"), mask_numbers=False)
                if not t.startswith("zq")):
            bad.append(f"{catalog}:{eq_id} (pi or e as digits)")
    assert not bad, f"{len(bad)} prepared formulas are not as written: {bad[:20]}"


def test_no_catalog_falls_below_a_published_or_rendered_version():
    from symbolic_data import catalog_metadata
    for folder in (ROOT / "assets/catalogs", ROOT / "assets_sa/catalogs"):
        for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.npz")]):
            if path.name == "fastsrb.yaml":
                continue                                                # fastsrb@1, kept byte-identical
            meta = catalog_metadata(path)
            if "name" not in meta:                                       # a generative recipe (lample-charton)
                continue
            name, version = meta["name"], int(meta["version"])
            assert version >= P.used_version(name), (path.name, version, P.used_version(name))
            if name in P.VERSIONS:
                assert version == P.version_of(name), (path.name, version, P.version_of(name))


def _problems(catalog: str):
    """A catalog in git: {id: has a ground truth}, or None where the catalog is not in git (a data build)."""
    import json
    for folder in (ROOT / "assets/catalogs", ROOT / "assets_sa/catalogs"):
        if (folder / f"{catalog}.yaml").exists():
            return {str(k): not e.get("needs_simplipy") for k, e in P.load_yaml(folder / f"{catalog}.yaml")["expressions"].items()}
        if (folder / f"{catalog}.npz").exists():
            with np.load(folder / f"{catalog}.npz", allow_pickle=False) as z:
                meta = json.loads(str(z["_meta"].item()))
            return {str(p["eq_id"]): bool(p.get("expression")) for p in meta["problems"]}
    return None


def test_every_problem_level_change_is_recorded_and_holds():
    """tags/problem_changes.json: each removed problem is gone and its drop is listed with a reason (tags/dropped.json),
    each returned problem is back, each truth that now exists exists; every drop of 2026-11-30 is listed per problem."""
    rows = P.problem_changes()
    kinds = {"removed", "returned", "truth-now-exists", "rows-changed"}
    dropped = P.dropped()
    for r in rows:
        assert r["kind"] in kinds and r["catalog"] and r["id"] and r["reason"], r
        have = _problems(r["catalog"])
        if r["kind"] == "removed":
            assert have is None or r["id"] not in have, r
            row = dropped.get(r["catalog"]) or {}
            assert row.get("reason") and (row.get("members") is None or r["id"] in row["members"]), r
        elif have is not None:
            assert r["id"] in have, r
            if r["kind"] == "truth-now-exists":
                assert have[r["id"]], r
    removed = {(r["catalog"], r["id"]) for r in rows if r["kind"] == "removed"}
    for name, row in dropped.items():
        if row.get("ruled") == "2026-11-30":
            listed = {i for c, i in removed if c == name}
            assert listed and (row["members"] is None or listed == set(row["members"])), name
            assert row["problems"] == len(listed), name
