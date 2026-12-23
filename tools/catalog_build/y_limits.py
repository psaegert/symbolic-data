"""The limit on y under which two benchmarks' authors draw their points, as the entries' ``row_constraints``.

NSRwH (Bendinelli et al. 2023) and Reproduction-bias (Sato and Sato) keep a point only where |y| < 65504, the largest
number of half precision, for the points to fit and for the points to test on. A set without an entry here has no limit:
srbf sets none of its own. What counts is how the authors draw the points a method is scored on. SymFormer's |y| <= 1e7
(dataset/utils/expression.py) is not here: it chooses formulas, and the points of its scoring (model/runner.py,
sample_points) only have to be finite.
"""
from __future__ import annotations

import re
from typing import Any

LIMIT = 65504
_NSRWH = ("NSRwH keeps only points with |y| < 65504, to fit and to test (Bendinelli et al. 2023, App. A.1 and C.2; "
          "data.py l.1039 and l.1228 @3060cb8)")
#: Per set of the survey the sentence that goes into the entry.
Y_LIMITS: dict[str, str] = {
    "fresh-75": _NSRWH, "fresh-76": _NSRWH, "fresh-77": _NSRWH, "fresh-78": _NSRWH,
    "fresh-87": "Reproduction-bias keeps only points with |y| < 65504 (Sato and Sato; data.py l.1060 @7a153ec, called for the "
                "points to fit in exp.py l.772 and for the points to test in l.566)",
}
#: Five formulas are defined and within the limit on fewer than 1 in 150 points of their test region, too few for the 200
#: rows an entry may draw per point. NSRwH's code draws 5,000 rows per test point (data.py l.1200), and so do these entries.
DRAWS_PER_POINT = 5000
RARE_TEST_POINTS = {("fresh-77", f"only_five_variables_nc-{n}") for n in ("004", "062", "142", "157", "210")}

_NUMPY_NAMES = {"asin": "arcsin", "Abs": "abs"}


def constraint(prepared: str) -> str:
    """The limit on the formula's own value, in the functions a row constraint knows."""
    for ours, numpys in _NUMPY_NAMES.items():
        prepared = re.sub(rf"\b{ours}\(", f"{numpys}(", prepared)
    return f"abs({prepared}) < {LIMIT}"


def limited(tag: str, eq_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """``entry`` under its authors' limit on y, or as it is where they set none. The test rows take the constraint over."""
    if tag not in Y_LIMITS:
        return entry
    out = {**entry, "row_constraints": [*entry.get("row_constraints", []), constraint(entry["prepared"])], "y_rule": Y_LIMITS[tag]}
    if (tag, eq_id) in RARE_TEST_POINTS:
        out["test"] = {**entry["test"], "draws_per_point": DRAWS_PER_POINT}
    return out
