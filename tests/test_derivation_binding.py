"""Binding units in the derivation prior (derive.W["bind_units"]). With the flag off the pinned draws of
test_derivation_prior.py and test_derivation_networks.py hold unchanged."""
import hashlib
from collections import Counter
from fractions import Fraction as Fr

import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N
from symbolic_data.derivation_prior import DerivationCatalog, check_derivation_params

SEED = 20261216
BOUND = {"bind_units": True}
COMPLETIONS = ("matched an existing quantity", "matched a new quantity of a setting kind", "declared scale")

# sha256 over the first 100 bound draws (rng [SEED, i], setting_kinds 1.5 given explicitly): the prefix tokens of an
# accepted draw, or the cause of a refused one, one line per draw; independent of PYTHONHASHSEED (checked with two
# seeds). Re-pinned when sums began to collect like terms (22 draws changed, none between accepted and refused), and
# when balances began to take both signs where one sign has no real solution (3 draws changed) and a draw whose sign
# premises hold at no point began to be refused (draw 47; no other draw between accepted and refused), when an
# order-2 law whose time can lie before its start began to be redrawn (draw 95: t = asin((y - r) / A) / w), and when
# relations that make a constant of a law depend on the law's variable began to be drawn again (the 15 draws that had
# one: 5, 25, 29, 31, 37, 48, 53, 55, 75, 77, 81, 87, 89, 93 and 95; draw 29 is now refused, `ZeroRate`). In draws 81 and
# 95 the relation drawn instead leads to an order-2 law whose time can lie before its start, so both rules act on them.
BOUND_GOLDEN = "f208b389e84fa7b027cea35173b61ee2cfb7c120d1b254690073d6e107ed7ef2"


def _rank(units):
    return int(np.linalg.matrix_rank(np.array([[float(c) for c in u] for u in units]))) if units else 0


def _draws(n, seed=SEED, sampler=None, **kw):
    """(formula, generator) of the accepted draws among n; a generator error is a redraw, as in the catalog."""
    sampler = sampler or (lambda rng: D.sample(rng, **kw))
    out = []
    for i in range(n):
        try:
            tr, e, raw, names = sampler(np.random.default_rng([seed, i]))
        except Exception:                                      # noqa: BLE001
            continue
        out.append((e, D.LAST["gen"]))
    return out


def _dims(g):
    return [k for k in g.kinds if any(k)]


def _outside_span(draws):
    """(inputs outside the span of their draw's dimensional setting units, inputs, draws) over the draws whose setting
    has at most 2 dimensional units: with 3 the span is all units and the check says nothing."""
    outside = total = n = 0
    for e, g in draws:
        kinds = _dims(g)
        if len(kinds) > 2:
            continue
        n += 1
        for q in X.symbols(e):
            total += 1
            outside += _rank(kinds + [g.unit[q]]) != _rank(kinds)
    return outside, total, n


def _bound_line(i):
    try:
        tokens = D.sample(np.random.default_rng([SEED, i]), bind_units=True, setting_kinds=1.5)[2]
        return " ".join(str(t) for t in tokens)
    except Exception as ex:   # noqa: BLE001 -- a refused draw (the catalog redraws it)
        return "error: " + type(ex).__name__


def test_bound_draws_are_pinned():
    h = hashlib.sha256()
    for i in range(100):
        h.update(_bound_line(i).encode() + b"\n")
    assert h.hexdigest() == BOUND_GOLDEN


def test_the_setting_is_drawn_first():
    g = D.Gen(np.random.default_rng(SEED), **BOUND)
    assert g.kinds[-1] == D.Z and D.Z not in g.kinds[:-1]
    assert len(set(g.kinds)) == len(g.kinds) >= 2
    assert D.Gen(np.random.default_rng(SEED)).kinds is None          # off: no setting, no extra random number


def test_every_input_unit_lies_in_the_span_of_the_setting():
    draws = _draws(300, **BOUND)
    assert len(draws) >= 290
    outside, total, n = _outside_span(draws)
    assert n >= 120 and total > 600 and outside == 0                  # about 56 % of settings have <= 2 dimensional units
    derived = sum(g.unit[q] not in g.kinds for e, g in draws for q in X.symbols(e))
    assert derived / sum(len(X.symbols(e)) for e, g in draws) < 0.15  # derived units are the exception (about 5 %)


def test_the_span_check_fails_when_fresh_units_are_not_bound(monkeypatch):
    monkeypatch.setattr(D.Gen, "fresh_unit", lambda self: self.rand_unit())
    outside, total, n = _outside_span(_draws(150, **BOUND))
    assert n >= 50 and outside > 0.1 * total


def test_far_fewer_units_than_unbound():
    def distinct(draws):
        return np.mean([len({g.unit[q] for q in X.symbols(e)}) for e, g in draws])
    assert distinct(_draws(200, **BOUND)) < 0.6 * distinct(_draws(200))


def test_bound_terms_are_unit_homogeneous():
    draws = _draws(300, **BOUND)
    assert sum(g.unit_stats["terms"] for e, g in draws) > 1200
    assert all(g.unit_stats["unit check failed"] == 0 for e, g in draws)


def test_the_unit_check_catches_a_wrong_completion_exponent(monkeypatch):
    bind = D.Gen.bind

    def wrong(self, res, used, facs):
        coef = bind(self, res, used, facs)
        if coef is None:
            b, a = facs.pop()
            facs.append((b, 2 * a))
        return coef
    monkeypatch.setattr(D.Gen, "bind", wrong)
    assert sum(g.unit_stats["unit check failed"] for e, g in _draws(100, **BOUND)) > 20


def test_completions_are_counted_on_the_accepted_terms_only():
    draws = _draws(300, **BOUND)
    for e, g in draws:
        s = g.unit_stats
        assert sum(s[k] for k in COMPLETIONS) == s["incomplete terms"] - g.violations["C1"]
        assert s["rescue"] <= sum(s[k] for k in COMPLETIONS)
    assert set().union(*(g.unit_stats for e, g in draws)) <= {*COMPLETIONS, "rescue", "terms", "incomplete terms"}
    assert sum(g.unit_tries["term redrawn"] for e, g in draws) > 0


def _shares(draws):
    v, s = Counter(), Counter()
    for e, g in draws:
        v.update(g.violations)
        s.update(g.unit_stats)
    return {"C1": (v["C1"], s["incomplete terms"]), "C2": (v["C2"], s["terms"])}


@pytest.mark.parametrize("kind", ["C1", "C2"])
def test_term_redraws_keep_the_priced_violation_rates(kind):
    """A term drawn again keeps its site's C1 and C2 outcomes, so binding cannot select relaxed terms: the accepted
    shares under binding (scales 0, the most redraws) stay within sampling error of the unbound prior's."""
    (hu, nu), (hb, nb) = (_shares(_draws(600, **kw))[kind] for kw in ({}, {**BOUND, "scales": 0}))
    pu, pb = hu / nu, hb / nb
    se = (pu * (1 - pu) / nu + pb * (1 - pb) / nb) ** 0.5
    assert abs(pb - pu) < 3 * se


def _wrap_relations(monkeypatch, log):
    """Record, per relation drawn (each attempt of a rate law included), the scale budget at its start and the
    declared scales it granted."""
    for name in ("balance", "_rate1", "_rate2"):
        orig = getattr(D.Gen, name)

        def wrapped(self, *a, _orig=orig, _name=name, **k):
            start, before = self.scale_budget, self.unit_stats["declared scale"]
            try:
                return _orig(self, *a, **k)
            finally:
                log.append((_name, start, self.unit_stats["declared scale"] - before))
        monkeypatch.setattr(D.Gen, name, wrapped)


@pytest.mark.parametrize("scales", [1, 2])
def test_declared_scales_per_relation(monkeypatch, scales):
    log = []
    _wrap_relations(monkeypatch, log)
    _draws(200, **BOUND, scales=scales)
    assert len(log) > 300
    assert all(start == scales for _, start, _ in log)                # every relation, a redrawn rate law too, starts full
    assert all(0 <= granted <= scales for _, _, granted in log)
    assert sum(granted for _, _, granted in log) > 50
    assert any(name != "balance" for name, _, _ in log)


def test_no_declared_scale_when_scales_is_zero():
    draws = _draws(150, **BOUND, scales=0)
    assert len(draws) >= 140
    assert all(g.unit_stats["declared scale"] == 0 for e, g in draws)
    assert sum(g.unit_tries["term redrawn"] for e, g in draws) > 0


def test_one_declared_scale_then_unbound():
    g = D.Gen(np.random.default_rng(SEED), **BOUND)
    res = (Fr(7), Fr(0), Fr(0))                                      # no kind (components 0, +-1, +-2) reaches 7 by MATCH
    g.scale_budget = 1
    assert g.bind(res, set(), []) is not None                        # the declared scale
    assert g.unit_stats["declared scale"] == 1 and g.scale_budget == 0
    with pytest.raises(D.UnitsUnbound):
        g.bind(res, set(), [])
    assert g.unit_stats["rescue"] == 2


def test_a_term_that_never_completes_fails(monkeypatch):
    def unbound(self, res, used, facs):
        raise D.UnitsUnbound(res)
    monkeypatch.setattr(D.Gen, "bind", unbound)
    failures = 0
    for i in range(30):
        try:
            D.sample(np.random.default_rng([SEED, i]), **BOUND)
        except D.NoUnitCompletion:
            failures += 1
            g = D.LAST["gen"]
            assert g.unit_tries["term redrawn"] >= g.W["term_tries"] and g.unit_tries["term failed"] >= 1
        except Exception:                                      # noqa: BLE001
            pass
    assert failures > 0
    assert issubclass(D.NoUnitCompletion, D.Unsolvable)               # a rate law catches it and is drawn again


def test_networks_take_units_from_the_setting():
    draws = _draws(120, sampler=lambda rng: N.sample(rng, {"share": 1.0}, **BOUND))
    assert len(draws) >= 50
    outside, total, n = _outside_span(draws)
    assert n >= 20 and total > 60 and outside == 0


@pytest.mark.parametrize("bad", [{"term_tries": 0}, {"term_tries": 2.5}, {"scales": -1}, {"scales": 1.5},
                                 {"setting_kinds": -1}, {"unit_comp": {0: 1.0}},
                                 {"unit_comp": {0: 0.5, 1: 1e-200, -1: 0.5}}, {"unit_comp": {0: 0.5, 1: float("nan")}},
                                 {"unit_comp": {0: 1.0, 1: -0.1}}])
def test_binding_knobs_are_validated(bad):
    with pytest.raises(ValueError):
        D.Gen(np.random.default_rng(SEED), **BOUND, **bad)
    with pytest.raises(ValueError):
        check_derivation_params({"weights": {**BOUND, **bad}})


def test_the_setting_is_capped_at_the_reachable_units():
    w = {"unit_comp": {0: 0.9, 1: 0.1}, "setting_kinds": 50}
    assert D.reachable_units({**D.W, **w}) == 7
    for i in range(20):
        g = D.Gen(np.random.default_rng([SEED, i]), **BOUND, **w)
        assert len(_dims(g)) <= 7


def test_setting_units_follow_unit_comp():
    """A one-unit setting is a unit with its unit_comp probability renormalized over the dimensional units (what
    drawing rand_unit until a dimensional unit comes up gives); a uniform draw over the units would fail this."""
    comp = D.W["unit_comp"]
    total = sum(comp.values())

    def prob(u):                                               # rand_unit's probability of u, renormalized without Z
        return np.prod([comp[int(c)] / total for c in u]) / (1 - (comp[0] / total) ** D.D)
    n, counts = 3000, Counter()
    for i in range(n):
        g = D.Gen(np.random.default_rng([SEED, i]), **BOUND, setting_kinds=0)
        assert len(g.kinds) == 2
        counts[g.kinds[0]] += 1
    likeliest = sorted(counts, key=lambda u: -prob(u))[:6]
    assert len(likeliest) == 6
    for u in likeliest:
        pu = prob(u)
        assert abs(counts[u] / n - pu) < 4 * (pu * (1 - pu) / n) ** 0.5, (u, counts[u] / n, pu)


def test_rare_dimensional_units_draw_without_retries():
    """Every setting unit takes one draw however rare the dimensional units are (no rejection loop)."""
    w = {"unit_comp": {0: 0.999999, 1: 1e-6}, "setting_kinds": 50}
    for i in range(5):
        g = D.Gen(np.random.default_rng([SEED, i]), **BOUND, **w)
        assert len(_dims(g)) == len(set(_dims(g))) <= 7


def test_the_catalog_passes_the_flag_and_counts_unit_failures(monkeypatch):
    from test_derivation_prior import _config
    catalog = DerivationCatalog.from_config(_config(weights={"bind_units": True, "setting_kinds": 1.5}))
    rng = np.random.default_rng(SEED + 5)
    catalog.draw_skeleton(rng)
    assert D.LAST["gen"].kinds is not None                           # the flag reached the generator

    def unbound(self, res, used, facs):
        raise D.UnitsUnbound(res)
    monkeypatch.setattr(D.Gen, "bind", unbound)
    for _ in range(100):                                       # a draw fails only where a term needs a completion
        try:
            catalog.draw_skeleton(rng)
        except Exception:                                      # noqa: BLE001 -- every draw may be redrawn
            pass
        if catalog.derivation_redrawn["generator refused NoUnitCompletion"]:
            break
    assert catalog.derivation_redrawn["generator refused NoUnitCompletion"] > 0
