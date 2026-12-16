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
from symbolic_data.derivation_prior import DerivationCatalog

SEED = 20261216
BOUND = {"bind_units": True}

# sha256 over the prefix tokens of the first 100 bound draws (rng [SEED, i], setting_kinds 1.5 given explicitly);
# independent of PYTHONHASHSEED (checked with two seeds).
BOUND_GOLDEN = "a2c48bfdc9bae53104e6bc9eb0b9fb7ea7bbffd016d8781a51152c1ee71b8120"


def _rank(units):
    return int(np.linalg.matrix_rank(np.array([[float(c) for c in u] for u in units]))) if units else 0


def _bound_draws(n, seed=SEED, **extra):
    out = []
    for i in range(n):
        try:
            tr, e, raw, names = D.sample(np.random.default_rng([seed, i]), **{**BOUND, **extra})
        except D.Unsolvable:
            continue
        out.append((e, D.LAST["gen"]))
    return out


def _outside_span(draws):
    """Inputs whose unit is not in the span of their draw's setting units, and the number of inputs."""
    outside = total = 0
    for e, g in draws:
        kinds = [k for k in g.kinds if any(k)]
        for q in X.symbols(e):
            total += 1
            outside += _rank(kinds + [g.unit[q]]) != _rank(kinds)
    return outside, total


def test_bound_draws_are_pinned():
    h = hashlib.sha256()
    for i in range(100):
        tokens = D.sample(np.random.default_rng([SEED, i]), bind_units=True, setting_kinds=1.5)[2]
        h.update(" ".join(str(t) for t in tokens).encode() + b"\n")
    assert h.hexdigest() == BOUND_GOLDEN


def test_the_setting_is_drawn_first():
    g = D.Gen(np.random.default_rng(SEED), **BOUND)
    assert g.kinds[-1] == D.Z and D.Z not in g.kinds[:-1]
    assert len(set(g.kinds)) == len(g.kinds) >= 2
    assert D.Gen(np.random.default_rng(SEED)).kinds is None          # off: no setting, no extra random number


def test_every_input_unit_lies_in_the_span_of_the_setting():
    draws = _bound_draws(300)
    assert len(draws) >= 290
    outside, total = _outside_span(draws)
    assert total > 1500 and outside == 0
    for e, g in draws:                                               # at most 1 + (dimensional kinds) setting units
        used = {g.unit[q] for q in X.symbols(e) if g.unit[q] in g.kinds}
        assert len(used) <= 1 + sum(1 for k in g.kinds if any(k))
    derived = sum(g.unit[q] not in g.kinds for e, g in draws for q in X.symbols(e))
    assert derived / total < 0.15                                    # derived units are the exception (about 5 %)


def test_the_span_check_fails_when_fresh_units_are_not_bound(monkeypatch):
    monkeypatch.setattr(D.Gen, "fresh_unit", lambda self: self.rand_unit())
    outside, total = _outside_span(_bound_draws(100))
    assert outside > 0.1 * total


def test_far_fewer_units_than_unbound():
    def distinct(draws):
        return np.mean([len({g.unit[q] for q in X.symbols(e)}) for e, g in draws])
    unbound = []
    for i in range(200):
        tr, e, raw, names = D.sample(np.random.default_rng([SEED, i]))
        unbound.append((e, D.LAST["gen"]))
    assert distinct(_bound_draws(200)) < 0.6 * distinct(unbound)


def test_one_declared_scale_per_relation_then_redraw():
    g = D.Gen(np.random.default_rng(SEED), **BOUND)
    res = (Fr(7), Fr(0), Fr(0))                                      # no kind (components 0, +-1, +-2) reaches 7 by MATCH
    g.scale_budget = 1
    assert g.bind(res, set(), []) is not None                        # the declared scale
    assert g.unit_stats["declared scale"] == 1 and g.scale_budget == 0
    with pytest.raises(D.UnitsUnbound):
        g.bind(res, set(), [])
    assert g.unit_stats["rescue"] == 2


def test_no_declared_scale_when_scales_is_zero():
    draws = _bound_draws(150, scales=0)
    assert len(draws) >= 140
    assert all(g.unit_stats["declared scale"] == 0 for e, g in draws)
    assert sum(g.unit_stats["term redrawn"] for e, g in draws) > 0


def test_completions_are_counted():
    draws = _bound_draws(200)
    total = sum((g.unit_stats for e, g in draws), start=Counter())
    for key in ("matched an existing quantity", "matched a new quantity of a setting kind", "declared scale",
                "term redrawn", "rescue"):
        assert total[key] > 0, key
    assert set(total) <= {"matched an existing quantity", "matched a new quantity of a setting kind", "declared scale",
                          "term redrawn", "draw redrawn", "rescue"}


def test_a_term_that_never_completes_redraws_the_draw(monkeypatch):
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
            assert g.unit_stats["term redrawn"] >= g.W["term_tries"] and g.unit_stats["draw redrawn"] >= 1
        except D.Unsolvable:
            pass
    assert failures > 0


def test_networks_take_units_from_the_setting():
    draws = []
    for i in range(80):
        try:
            tr, e, raw, names = N.sample(np.random.default_rng([SEED, i]), {"share": 1.0}, **BOUND)
        except Exception:                                            # noqa: BLE001 -- a refused network is redrawn
            continue
        draws.append((e, D.LAST["gen"]))
    assert len(draws) >= 40
    outside, total = _outside_span(draws)
    assert total > 100 and outside == 0


def test_the_catalog_passes_the_flag_and_counts_unit_redraws():
    from test_derivation_prior import _config
    catalog = DerivationCatalog.from_config(_config(weights={"bind_units": True, "setting_kinds": 1.5}))
    rng = np.random.default_rng(SEED + 5)
    for _ in range(20):
        catalog.draw_skeleton(rng)
    assert all(not cause.startswith("generator error UnitsUnbound") for cause in catalog.derivation_redrawn)
