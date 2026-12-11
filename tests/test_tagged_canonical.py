"""``tagged_canonical`` is simplify IN the tagged dialect -- a different normal form
from the prefix-dialect canonical, not a respelling of it. Specimens below are
measured engine output (acj-4-llm_0.16, simplipy 0.16.0, 2026-12-11), pinned; each was checked against its input
numerically. Since 0.16 a number is one token in both dialects (``1.4`` and ``3/2`` stay whole, where 0.14 and 0.15
wrote ``<mul> 7 <div> 5 </mul>``), and a negative power is the reciprocal of the positive power inside the product;
re-measure when a SimpliPy release changes the canonical form."""
import pytest

from simplipy import SimpliPyEngine

from symbolic_data.token_ops import tagged_canonical


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


# infix -> the tagged canonical (measured, not derived)
SPECIMENS = [
    ("log(v1+1.4)+log(((v1)**(2))+1.3)",
     ["<add>", "log", "<add>", "v1", "1.4", "</add>",
      "log", "<add>", "pow", "v1", "2", "1.3", "</add>", "</add>"]),
    ("(1+2*v1)**(-3/2)",
     ["<mul>", "<div>", "pow", "<add>", "<mul>", "2", "v1", "</mul>", "1", "</add>", "3/2", "</mul>"]),
    ("exp(-(1+v1)**(-1))*(1+v1)**(-2)",
     ["<mul>", "exp", "neg", "<mul>", "<div>", "<add>", "v1", "1", "</add>", "</mul>",
      "<div>", "pow", "<add>", "v1", "1", "</add>", "2", "</mul>"]),
    ("exp(-(v1+exp(-v1)))",
     ["exp", "<add>", "<sub>", "v1", "exp", "neg", "v1", "</add>"]),
]


@pytest.mark.parametrize("infix,expected", SPECIMENS)
def test_tagged_canonical_is_simplify_in_the_tagged_dialect(engine: SimpliPyEngine, infix: str, expected: list[str]) -> None:
    assert tagged_canonical(engine, engine.read_infix(infix)) == expected


def test_converting_the_prefix_canonical_is_not_the_tagged_canonical(engine: SimpliPyEngine) -> None:
    # The design reason this helper exists: the two dialects canonicalize to different
    # normal forms (796 of 3,628 curated-catalog expressions differ). Here the prefix
    # canonical keeps ``neg`` OUTSIDE the sum; the tagged canonical distributes it
    # into a ``<sub>`` section.
    prefix = engine.read_infix("exp(-(v1+exp(-v1)))")
    converted = engine.to_tagged(engine.simplify(prefix))
    assert converted == ["exp", "neg", "<add>", "v1", "exp", "neg", "v1", "</add>"]
    assert tagged_canonical(engine, prefix) != converted
