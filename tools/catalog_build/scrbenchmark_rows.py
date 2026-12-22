"""SCRBenchmark's catalog against the rows its authors publish.

SCR-Benchmarks publishes 100,000 rows of every problem (SCRBenchmark/Data/Test/<problem>.csv: the inputs, then the
target). srbf copies 105 of the 120 problems from FastSRB (residues_2026-11.json), whose laws follow SRSD, so a copy can
pose another law than SCR-Benchmarks does. This script evaluates every problem's ``prepared`` formula, as SimpliPy reads
it, on all published rows, prints how many rows it leaves without a value and its largest relative deviation from the
published target, and ends with an error if a formula misses its rows. ``--sample`` writes the first rows of every file
to assets/upstream/scrbenchmark/published_rows.json, which the test suite holds the catalog against.

    scrbenchmark_rows.py --rows <folder> [--sample]          # a file the folder lacks is downloaded (1 GB for all 120)
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formula_gate  # noqa: E402  a prepared formula as SimpliPy reads it
import paths  # noqa: E402

COMMIT = "2869bd564ff5eaa859577f02504752411bed817f"
URL = f"https://raw.githubusercontent.com/prescriptiveanalytics/SCR-Benchmarks/{COMMIT}/SCRBenchmark/Data/Test"
SAMPLE = paths.REPO / "assets" / "upstream" / "scrbenchmark" / "published_rows.json"
SAMPLE_ROWS = 5       # the first rows of each file (the authors drew them at random)
RTOL = 1e-9           # the largest relative deviation asked of a formula (float64 evaluation orders differ by far less)


def entries() -> dict[str, dict[str, Any]]:
    return paths.load_yaml(paths.CATALOGS / "scrbenchmark.yaml")["expressions"]


def deviation(entry: dict[str, Any], rows: np.ndarray) -> tuple[int, float]:
    """The entry's formula on published ``rows`` (its inputs in order, then the target): the number of rows on which it
    has no finite value, and its largest relative deviation from the target on the others."""
    keys = sorted((k for k in entry["vars"] if k != "v0"), key=lambda k: int(k[1:]))
    if rows.shape[1] != len(keys) + 1:
        raise ValueError(f"{len(keys)} inputs, but rows of {rows.shape[1]} columns")
    y = rows[:, -1]
    value = formula_gate._values(formula_gate.simplipy_function(entry["prepared"], keys), list(rows[:, :-1].T))
    ok = np.isfinite(value)
    apart = np.abs(value[ok] - y[ok])
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(apart == 0, 0.0, apart / np.abs(y[ok]))
    return int((~ok).sum()), float(relative.max(initial=0.0))


def fits(undefined: int, largest: float) -> bool:
    """Whether a formula with this ``deviation`` is the authors'."""
    return undefined == 0 and largest <= RTOL


def published(folder: Path, problem: str) -> Path:
    path = folder / f"{problem}.csv"
    if not path.exists():
        with urllib.request.urlopen(f"{URL}/{problem}.csv", timeout=300) as response:
            data = response.read()
        path.write_bytes(data)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="the folder of the authors' csv files")
    ap.add_argument("--sample", action="store_true", help=f"write the first {SAMPLE_ROWS} rows of every file")
    a = ap.parse_args()
    folder = Path(a.rows)
    folder.mkdir(parents=True, exist_ok=True)
    sample, bad = {}, []
    for problem, entry in entries().items():
        rows = np.loadtxt(published(folder, problem), delimiter=",", skiprows=1, ndmin=2)
        undefined, largest = deviation(entry, rows)
        print(f"{problem:22s} {len(rows):7d} rows, {undefined:6d} without a value, largest relative deviation "
              f"{largest:.3g}", flush=True)
        sample[problem] = rows[:SAMPLE_ROWS].tolist()
        if not fits(undefined, largest):
            bad.append(problem)
    if a.sample:
        head = {"source": f"{URL}/<problem>.csv",
                "rows": f"the first {SAMPLE_ROWS} rows of each file, each the inputs, then the target"}
        lines = [f"{json.dumps(problem)}: {json.dumps(rows)}" for problem, rows in sample.items()]    # a line each
        SAMPLE.write_text(json.dumps(head, indent=1)[:-2] + ',\n "problems": {\n  ' + ",\n  ".join(lines) + "\n }\n}\n")
        print(f"-> {SAMPLE}")
    print(f"{len(sample)} problems, {len(bad)} miss their published rows: {bad}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
