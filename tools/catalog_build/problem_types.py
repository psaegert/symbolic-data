"""srbf's four problem types (ruled 2026-12-01): synthetic, scientific, handcrafted, measured.

srbf's headline averages the four types equally. tags/problem_types.json holds the type of every release problem as a
list of units: a benchmark, or a catalog, subset or problem of it where the type is not uniform over the benchmark;
each with its type, its basis (the benchmark authors' own statement, quoted with its source, or the evidence where the
authors make none), a rationale and its problem count. A problem takes its most specific unit: its problem row, else
its subset's, else its catalog's, else its benchmark's; a row naming a catalog applies to that catalog only, and among
rows of the same unit the first one listed wins. tags/problem_types_release.json lists every release problem with its
type (the list's expansion over the release; tests/test_problem_types.py checks both). catalog_tags.py apply writes
each problem's ``problem_type`` (beside its ``subset``) and each catalog's ``problem_types`` counts.
"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

TAGS = Path(__file__).resolve().parent / "tags"
TYPES = ("synthetic", "scientific", "handcrafted", "measured")


@lru_cache(maxsize=1)
def document() -> dict[str, Any]:
    return json.loads((TAGS / "problem_types.json").read_text())


@lru_cache(maxsize=1)
def _by_benchmark() -> dict[str, list[tuple[int, dict[str, Any]]]]:
    out: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for i, unit in enumerate(document()["units"]):
        out[unit["benchmark"]].append((i, unit))
    return out


def resolve(benchmark: str, catalog: str, eq_id: str, subset: str | None) -> tuple[int, dict[str, Any]] | None:
    """The unit (its index in the list and its row) a problem takes, or None where its benchmark has none."""
    units = _by_benchmark().get(benchmark, [])
    for kind, key in (("problem", str(eq_id)), ("subset", str(subset)), ("catalog", catalog)):
        for i, unit in units:
            if unit["unit"] == kind and unit["key"] == key and unit.get("catalog") in (None, catalog):
                return i, unit
    for i, unit in units:
        if unit["unit"] == "benchmark":
            return i, unit
    return None


def type_of(benchmark: str, catalog: str, eq_id: str, subset: str | None) -> str | None:
    found = resolve(benchmark, catalog, eq_id, subset)
    return found[1]["type"] if found else None


@lru_cache(maxsize=1)
def release() -> list[dict[str, str]]:
    """Every release problem with its type (tags/problem_types_release.json)."""
    doc = json.loads((TAGS / "problem_types_release.json").read_text())
    return [dict(zip(doc["columns"], row)) for row in doc["rows"]]


def release_counts(catalog: str) -> dict[str, int]:
    """A catalog's release problems by type (its ``problem_types`` metadata)."""
    counts = {t: 0 for t in TYPES}
    for row in release():
        if row["catalog"] == catalog:
            counts[row["type"]] += 1
    return {t: n for t, n in counts.items() if n}
