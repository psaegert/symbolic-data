"""Tests for the level-1 ProblemCatalog + load_catalog.

Curated catalogs are HF artifacts (not bundled). Tests load them by LOCAL PATH from the repo's
``assets/catalogs/`` source-of-truth copies, so the suite stays hermetic (no network / no manifest).
"""
from pathlib import Path

import pytest

from symbolic_data import CatalogEntry, ProblemCatalog, load_catalog

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "catalogs"
CURATED_COUNTS = {"fastsrb": 120, "feynman": 100, "nguyen": 12}


def _local(name: str) -> ProblemCatalog:
    return load_catalog(str(ASSETS / f"{name}.yaml"))


CURATED_VERSIONS = {"keijzer": 3, "korns": 3, "nguyen": 2, "poly": 3, "vladislavleva": 2, "fastsrb.v2": 4, "neat": 2,
                    "jin": 2, "soose-nc": 2, "soose-wc": 2, "soose-fc": 2, "constant": 2,
                    "feynman": 3}   # feynman: catalog tags (2026-11); keijzer, korns, poly, fastsrb, feynman: formulas as written


@pytest.mark.parametrize("name,count", CURATED_COUNTS.items())
def test_load_curated_catalog_counts_and_metadata(name, count):
    cat = _local(name)
    assert isinstance(cat, ProblemCatalog)
    assert cat.name == name
    assert cat.version == CURATED_VERSIONS.get(name, 1)   # bumped where the 2026-10-05 source audit fixed an entry
    assert cat.source == "local"
    assert len(cat) == count
    assert len(list(cat.iter_expressions())) == count
    # metadata carried through (incl. sampling defaults + conventions note)
    assert cat.meta.get("name") == name
    assert "sampling_defaults" in cat.meta
    assert "conventions" in cat.meta


def test_entry_structure_and_vars():
    cat = _local("feynman")
    entry = cat["I.6.2a"]
    assert isinstance(entry, CatalogEntry)
    assert entry.raw and entry.prepared
    assert "v1" in entry.variables
    v1 = entry.variables["v1"]
    assert "sample_range" in v1 and "sample_type" in v1
    # extra (non-structured) keys land in meta
    assert "sources" in entry.meta


def test_nguyen_sampling_default_is_20():
    cat = _local("nguyen")
    assert cat.meta["sampling_defaults"]["n_points"] == 20


def test_to_from_yaml_roundtrip(tmp_path):
    cat = _local("nguyen")
    out = tmp_path / "nguyen.yaml"
    cat.to_yaml(out)
    reloaded = ProblemCatalog.from_yaml(out)
    assert reloaded.name == cat.name and reloaded.version == cat.version
    assert set(reloaded.entries) == set(cat.entries)
    e0 = next(iter(cat.entries))
    assert reloaded[e0].raw == cat[e0].raw
    assert reloaded[e0].variables == cat[e0].variables


def test_flat_yaml_form_is_accepted():
    cat = ProblemCatalog.from_yaml({"Eq1": {"raw": "x1", "prepared": "v1", "vars": {"v1": {}}}}, name="adhoc")
    assert cat.name == "adhoc" and len(cat) == 1 and cat["Eq1"].raw == "x1"


def test_override_version_wins_and_roundtrip_is_lossless():
    # A resolver/arg-provided version must win over a stale embedded metadata block, in memory
    # AND through to_yaml -- never a silent revert/downgrade.
    mapping = {"metadata": {"name": "feynman", "version": 1}, "expressions": {"E1": {"raw": "x"}}}
    cat = ProblemCatalog.from_yaml(mapping, version=2)
    assert cat.version == 2
    assert cat.meta["version"] == 2  # in-memory consistency (not the stale block's 1)
    assert cat.to_mapping()["metadata"]["version"] == 2  # no downgrade on save
    cat2 = ProblemCatalog.from_yaml(mapping, name="renamed")
    assert cat2.name == "renamed" and cat2.to_mapping()["metadata"]["name"] == "renamed"


def test_metadata_only_structured_catalog_is_not_a_phantom_entry():
    cat = ProblemCatalog.from_yaml({"metadata": {"name": "empty", "version": 3}})
    assert len(cat) == 0          # NOT a single phantom entry named "metadata"
    assert cat.name == "empty"    # NOT the default "catalog"
    assert cat.version == 3


def test_declarative_realize_covers_the_evaluation_path():
    # A2 + FIRST direct coverage of the declarative realize path (ProblemCatalog.realize ->
    # _evaluation.compile_expression/evaluate). After A2 the evaluated callable is built from the SAME
    # simplified prefix reported as ground truth, so realizing a curated entry yields finite y and a
    # populated reported expression without raising.
    import numpy as np
    from simplipy import SimpliPyEngine
    from symbolic_data.errors import NoValidSampleFoundError

    engine = SimpliPyEngine.load("acj-4-llm_0.16", install=True)
    cat = _local("nguyen")
    rng = np.random.default_rng(0)
    realized_any = False
    for entry in cat.iter_expressions():
        try:
            rex = cat.realize(entry, n_points=8, rng=rng, engine=engine)
        except NoValidSampleFoundError:
            continue
        assert rex.expression and len(rex.expression) > 0        # reported GT expression is populated
        if np.isfinite(np.asarray(rex.y, dtype=np.float64)).all():
            realized_any = True
            break
    assert realized_any, "expected at least one curated entry to realize to finite y"


def test_declarative_realize_surfaces_concrete_ground_truth():
    # Option B: a curated realize reports the CONCRETE expression + its constants (matching the
    # generative catalog), while `skeleton` stays the masked structural / recovery form.
    import numpy as np
    from simplipy import SimpliPyEngine
    from symbolic_data.errors import NoValidSampleFoundError

    engine = SimpliPyEngine.load("acj-4-llm_0.16", install=True)
    cat = _local("feynman")   # Feynman formulas carry concrete constants (e.g. 2, pi)
    rng = np.random.default_rng(0)
    found = False
    for entry in cat.iter_expressions():
        try:
            rex = cat.realize(entry, 8, rng, engine=engine)
        except NoValidSampleFoundError:
            continue
        if "<constant>" in rex.skeleton:                 # an entry whose GT has real constants
            assert "<constant>" not in rex.expression    # `expression` is the CONCRETE formula, not the skeleton
            assert len(rex.constants) > 0                 # the concrete constant values are surfaced
            found = True
            break
    assert found, "expected a Feynman entry with concrete constants to surface them"
