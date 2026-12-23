"""The limits on y under which three benchmarks' authors draw their points, as the entries' ``row_constraints``.

NSRwH (Bendinelli et al. 2023) and Reproduction-bias (Sato and Sato) keep a point only where |y| < 65504, the largest
number of the half precision they compute in, for the points to fit and for the points to test on. SymFormer (Vastl et
al. 2024) keeps a formula's points only where every |y| <= 1e7; where one lies above, the whole set is drawn again, which
gives independent points the distribution that drawing the single point again gives them. A set without an entry here has
no limit: srbf sets none of its own.
"""
from __future__ import annotations

import re
from typing import Any

_NSRWH = ("<", 65504, "NSRwH keeps only points with |y| < 65504, to fit and to test (Bendinelli et al. 2023, App. A.1 and C.2; "
                      "data.py l.1039 and l.1228 @3060cb8)")
#: Per set of the survey: how |y| compares with the limit, the limit, and the sentence that goes into the entry.
Y_LIMITS: dict[str, tuple[str, int, str]] = {
    "fresh-75": _NSRWH, "fresh-76": _NSRWH, "fresh-77": _NSRWH, "fresh-78": _NSRWH,
    "fresh-87": ("<", 65504, "Reproduction-bias keeps only points with |y| < 65504, to fit and to test (Sato and Sato; data.py "
                             "l.1060 and l.1267 @7a153ec)"),
    "fresh-84": ("<=", 10_000_000, "SymFormer draws a formula's points again when one has |y| > 1e7 (Vastl et al. 2024, "
                                   "arXiv:2205.15764; dataset_utils/expression.py l.272 @35bc93c)"),
}
#: Three formulas are defined and within the limit on less than 1 in 200 points of their test region. NSRwH's code draws
#: 5,000 rows per test point (data.py l.1200), and so do these entries.
DRAWS_PER_POINT = 5000
RARE_TEST_POINTS = {("fresh-77", f"only_five_variables_nc-{n}") for n in ("004", "157", "210")}

_NUMPY_NAMES = {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "Abs": "abs"}


def _rewrite_call(text: str, name: str, left: str, right: str) -> str:
    """``name(u)`` as ``left u right``, for every call and any argument in balanced brackets."""
    while found := re.search(rf"\b{name}\(", text):
        end, depth = found.end(), 1
        while depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        text = f"{text[:found.start()]}{left}{text[found.end():end - 1]}{right}{text[end:]}"
    return text


def constraint(prepared: str, op: str, limit: int) -> str:
    """The limit on the formula's own value, in the functions a row constraint knows."""
    for ours, numpys in _NUMPY_NAMES.items():
        prepared = re.sub(rf"\b{ours}\(", f"{numpys}(", prepared)
    prepared = _rewrite_call(_rewrite_call(prepared, "acot", "arctan(1/(", "))"), "cot", "(1/tan(", "))")
    return f"abs({prepared}) {op} {limit}"


def limited(tag: str, eq_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """``entry`` under its authors' limit on y, or as it is where they set none. The test rows take the constraint over."""
    if tag not in Y_LIMITS:
        return entry
    op, limit, rule = Y_LIMITS[tag]
    out = {**entry, "row_constraints": [*entry.get("row_constraints", []), constraint(entry["prepared"], op, limit)],
           "y_rule": rule}
    if (tag, eq_id) in RARE_TEST_POINTS:
        out["test"] = {**entry["test"], "draws_per_point": DRAWS_PER_POINT}
    return out
