"""The derivation prior (``symbolic_data.derivation``) and its catalog (``type: derivation``)."""
import hashlib
import os
from collections import Counter
from fractions import Fraction as Fr

import numpy as np
import pytest
import yaml

from symbolic_data import build_catalog
from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation_prior import MAX_REDRAWS, MAX_WRITTEN, DerivationCatalog
from symbolic_data.errors import NoValidSampleFoundError

SEED = 20261216

# sha256 over the prefix tokens of the first 100 draws of derive.sample (rng [SEED, i]), one line per draw; the
# 24-name value pins the n_names path. Both are independent of PYTHONHASHSEED (checked with two seeds). Re-pinned when
# even powers began to be inverted on the branch through the initial value (draw 29 changed, the other 99 did not), and
# when sums began to collect like terms (18 draws changed, none between accepted and refused), and when balances began
# to take both signs where one sign has no real solution (5 draws changed), a start at 0 stopped sitting on a pole or
# root of the rate (1) and restoring-force rates began to be solved in the cos form only (1), and when relations that make
# a constant of a law depend on the law's variable began to be drawn again (the 12 draws that had one: 0, 10, 21, 28, 32,
# 36, 46, 65, 78, 82, 88 and 92); in both name sets, none between accepted and refused.
GOLDEN = {17: "7c9bffd8c373ea8cd73b3098c67dd37f531d9ec69a0d69e45353d920837a5b98",
          24: "e3cc56bd24b789d4c76d321740432e85612e78d2dddcf40ccf47a2fb04bb689e"}


def _draws_hash(n_names: int, n: int = 100) -> str:
    h = hashlib.sha256()
    for i in range(n):
        tokens = D.sample(np.random.default_rng([SEED, i]), n_names=n_names)[2]
        h.update(" ".join(str(t) for t in tokens).encode() + b"\n")
    return h.hexdigest()


@pytest.mark.parametrize("n_names", [17, 24])
def test_draws_are_pinned(n_names):
    assert _draws_hash(n_names) == GOLDEN[n_names]


def test_names_come_from_the_first_n_names_variables():
    """Every accepted draw names its quantities from the first n_names variables. A draw the generator refuses has no
    names (draw 124 of these seeds: its law sqrt(q7) = 1.7 q1 / q11 has no real solution, since q11 < 0)."""
    seen, refused = set(), 0
    for i in range(200):
        try:
            _, _, _, names = D.sample(np.random.default_rng([SEED, i]), n_names=24)
        except D.REFUSED:
            refused += 1
            continue
        assert all(1 <= int(v[1:]) <= 24 for v in names.values())
        seen.update(names.values())
    assert refused < 20
    assert any(int(v[1:]) > 17 for v in seen)


def test_exact_numbers_are_bounded():
    big = 2 ** X.MAX_NUMBER_BITS
    assert X.number(big - 1).n[1] == big - 1
    with pytest.raises(X.NumberTooLarge):
        X.number(big)
    with pytest.raises(X.NumberTooLarge):
        X.number(Fr(1, big))
    with pytest.raises(X.NumberTooLarge):           # refused before computing 3^200
        X.power(X.number(3), 200)
    with pytest.raises(X.NumberTooLarge):
        X.mul(X.number(2 ** 40), X.number(2 ** 40))


def test_substitution_is_bounded():
    x = X.Q(0)
    for _ in range(6):                              # x0 appears 64 times
        x = X.mul(X.add(x, X.Q(1)), X.add(x, X.Q(2)))
    r = X.Q(3)
    for _ in range(10):                             # a replacement of about 6,000 nodes: 64 copies exceed the budget
        r = X.mul(X.add(r, X.Q(4)), X.add(r, X.Q(5)))
    with pytest.raises(X.ExpressionTooLarge):
        X.subst(x, 0, r)


def _chain(kind, levels):
    """A raw tree nesting `levels` deep with q1 at the bottom, under functions or under cores (built without the
    constructors, which would not change it here but are not what is tested)."""
    n = ("s", 1)
    for _ in range(levels - 1):
        n = ("f", "sin", n) if kind == "f" else ("core", ("x",), (("x", n),))
    return X.E(n)


@pytest.mark.parametrize("kind", ["f", "core"])
def test_a_substitution_up_to_the_depth_bound_executes_and_one_level_more_is_refused_by_name(kind):
    x = _chain(kind, X.SUBST_DEPTH)
    out = X.subst(x, 1, X.Q(2))                        # q1 at the bound's depth, replaced by a leaf: exactly the bound
    assert X._shape(out.n)[1] == X.SUBST_DEPTH
    assert X.symbols(out) == {2}                       # walk() runs on it
    with pytest.raises(X.ExpressionTooLarge, match="nest beyond"):
        X.subst(x, 1, X.E(("f", "sin", ("s", 2))))      # one level more
    with pytest.raises(X.ExpressionTooLarge, match="nest beyond"):
        X.subst(_chain(kind, X.SUBST_DEPTH + 1), 3, X.Q(2))   # too deep already, q absent


def test_the_depth_bound_stands_in_for_a_recursion_error(monkeypatch):
    """Nested cores take two frames per level to rebuild: without the bound, 600 levels exceed the default recursion
    limit; with it, the same substitution is refused by name."""
    x = _chain("core", 600)
    with pytest.raises(X.ExpressionTooLarge):
        X.subst(x, 1, X.Q(2))
    monkeypatch.setattr(X, "SUBST_DEPTH", 10 ** 6)
    with pytest.raises(RecursionError):
        X.subst(x, 1, X.Q(2))


def test_a_draw_whose_elimination_nests_past_the_depth_bound_is_refused_by_name(monkeypatch):
    """A draw whose elimination chain nests past SUBST_DEPTH levels is refused for it. With the bound out of the way the
    same draw goes on to a cycle in its elimination, another refusal, so the bound is what stops it."""
    def draw():
        return D.sample(np.random.default_rng([77, 13821]), n_names=24, bind_units=True, angle=0.0, approx=0.0)
    with pytest.raises(X.ExpressionTooLarge, match="nest beyond"):
        draw()
    monkeypatch.setattr(X, "SUBST_DEPTH", 10 ** 6)
    with pytest.raises(D.CyclicElimination):
        draw()


def _config(**derivation):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["variables"] = [f"x{i}" for i in range(1, 25)]
    cfg["sample_strategy"] = {**cfg["sample_strategy"], "max_length": 1024}
    cfg["derivation"] = derivation
    return cfg


def test_catalog_type_is_registered():
    catalog = build_catalog({"type": "derivation", **_config()})
    assert isinstance(catalog, DerivationCatalog)


def test_catalog_draws_and_counts_redraws():
    catalog = DerivationCatalog.from_config(_config())
    rng = np.random.default_rng(SEED)
    for _ in range(40):
        skeleton, code, constants = catalog.sample_skeleton(new=True, decontaminate=False, rng=rng)
        assert any(t in catalog.variables for t in skeleton)
        assert code is not None
    assert sum(catalog.derivation_redrawn.values()) > 0
    assert set(catalog.derivation_redrawn) <= {
        "longer than max_written as written", "every variable cancelled", "a stored skeleton",
        "longer than max_length simplified", "non-finite literal", "infix failed"} | {
        k for k in catalog.derivation_redrawn if k.startswith(("generator refused ", "simplify "))}


def test_max_written_default_and_off():
    """The default redraws draws longer than 128 tokens as written; ``max_written: null`` keeps them."""
    assert MAX_WRITTEN == 128

    def lengths(catalog, n=150):
        rng, out = np.random.default_rng(SEED + 1), []
        original = D.sample

        def spy(*args, **kwargs):
            result = original(*args, **kwargs)
            spy.last = len(result[2])
            return result
        D.sample = spy
        try:
            for _ in range(n):
                catalog.draw_skeleton(rng)
                out.append(spy.last)
        finally:
            D.sample = original
        return out

    capped = DerivationCatalog.from_config(_config())
    assert max(lengths(capped)) <= 128
    assert capped.derivation_redrawn["longer than max_written as written"] > 0
    uncapped = DerivationCatalog.from_config(_config(max_written=None))
    assert max(lengths(uncapped)) > 128
    assert uncapped.derivation_redrawn["longer than max_written as written"] == 0


def test_weights_override_reaches_the_generator():
    no_elimination = {"p_sub": {"param": 0.0, "ratio": 0.0, "indep": 0.0, "arg": 0.0}, "r_rate": 0.0}
    catalog = DerivationCatalog.from_config(_config(weights=no_elimination))
    rng = np.random.default_rng(SEED + 2)
    counts = Counter()
    original = D.sample

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        counts[len(D.laws(result[0]))] += 1
        return result
    D.sample = spy
    try:
        for _ in range(30):
            catalog.draw_skeleton(rng)
    finally:
        D.sample = original
    assert set(counts) == {1}                       # no elimination: every draw is a single law


@pytest.mark.parametrize("derivation, needle", [
    ({"weights": {"ref_exps": {1: 1.0}}}, r"derivation.weights: unknown keys \['ref_exps'\]; valid keys are .*'ref_exp'"),
    ({"weights": {"p_sub": {}, "extra_term": 0.5}}, r"unknown keys \['extra_term'\]"),
    ({"max_writen": 64}, r"derivation: unknown keys \['max_writen'\]; valid keys are .*'max_written'"),
    ({"weights": [0.5]}, "must be a mapping"),
    ({"max_redraws": 0}, "integer >= 1"),
    ({"max_redraws": None}, "integer >= 1"),
])
def test_unknown_or_malformed_keys_are_refused(derivation, needle):
    with pytest.raises(ValueError, match=needle):
        DerivationCatalog.from_config(_config(**derivation))


def test_a_config_that_accepts_no_draw_stops_with_the_counts():
    """Every draw is longer than zero tokens as written, so every draw is redrawn; the call stops after max_redraws."""
    assert MAX_REDRAWS == 10_000
    catalog = DerivationCatalog.from_config(_config(max_written=0, max_redraws=50))
    with pytest.raises(NoValidSampleFoundError, match=r"50 consecutive.*'longer than max_written as written': 50"):
        catalog.draw_skeleton(np.random.default_rng(SEED))
    assert catalog.derivation_redrawn["longer than max_written as written"] == 50


@pytest.mark.parametrize("raised,cause", [
    (D.Unsolvable("outside the integral table"), "generator refused Unsolvable"),
    (D.NoUnitCompletion("units"), "generator refused NoUnitCompletion"),
    (D.CyclicElimination("cyclic elimination"), "generator refused CyclicElimination"),
    (TypeError("unhashable type: 'list'"), "generator error TypeError"),
    (KeyError(3), "generator error KeyError")])
def test_refusals_and_unexpected_generator_errors_are_counted_apart(monkeypatch, raised, cause):
    """A draw the generator refuses on purpose (REFUSED) is redrawn as a refusal; any other exception is an
    unexpected generator error, redrawn too but under its own cause, so that a count of them can be required to be
    zero (a bug turned into a redraw would otherwise look like a refusal)."""
    def broken(*args, **kwargs):
        raise raised
    monkeypatch.setattr(D, "sample", broken)
    catalog = DerivationCatalog.from_config(_config(max_redraws=3))
    with pytest.raises(NoValidSampleFoundError):
        catalog.draw_skeleton(np.random.default_rng(SEED))
    assert dict(catalog.derivation_redrawn) == {cause: 3}


def test_generator_errors_count_toward_the_bound(monkeypatch):
    def broken(*args, **kwargs):
        raise TypeError("broken")
    monkeypatch.setattr(D, "sample", broken)
    catalog = DerivationCatalog.from_config(_config(max_redraws=7))
    with pytest.raises(NoValidSampleFoundError, match=r"'generator error TypeError': 7"):
        catalog.draw_skeleton(np.random.default_rng(SEED))


def test_the_bound_counts_consecutive_redraws_only():
    """Accepted draws reset the count: many calls with a few redraws each never reach a small bound."""
    catalog = DerivationCatalog.from_config(_config(max_redraws=5))
    rng = np.random.default_rng(SEED + 3)
    for _ in range(60):
        catalog.draw_skeleton(rng)
    assert sum(catalog.derivation_redrawn.values()) >= 10
