"""A quantity that a solution holds constant must not depend on what it is constant along: an order-1 or order-2 law is
integrated along its variable with everything but the variable and the state constant, and dx/ds is taken with everything
but s constant. Otherwise y = y0 + v t with y0 = c/t^2 would be written as a solution of dy/dt = v. In a law solved for one
of its constants, k = ln(y0/y)/t, the state must not be given by the variable, nor the variable by the state."""
from fractions import Fraction as Fr

import numpy as np
import pytest

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import network as N
from symbolic_data.derivation.solve import Rejected

SEED = 5021
BIND = {"bind_units": True, "angle": 0.04, "approx": 0.5, "angle_fns": {"sin": 1, "cos": 1, "tan": 1}}


def tied_constants(tr):
    """(law, quantity, variable) for every constant of a law that depends on the law's variable or state, and for a state
    that depends on the variable or a variable that depends on the state, read from the finished derivation alone: the
    relations between the quantities, followed downwards."""
    below = {}

    def collect(n):
        for q, sub in (n[2] if n[0] == "SUB" else []):
            below[q] = D._held(sub[1] if sub[0] == "SUB" else sub, set()) - {q}
            collect(sub)
    collect(tr)

    def reach(q):
        out, stack = set(), [q]
        while stack:
            q = stack.pop()
            if q not in out:
                out.add(q)
                stack.extend(below.get(q, ()))
        return out
    found = []
    for n in D._law_nodes(tr):
        if n[0] in ("R1", "R2"):
            d, y, t, out = n[3], n[3]["y"][1], n[3]["t"][1], n[1][1]
            own = {y, t} - {out}
            direct = set(D.quantities([d["r"], [term[-1] for term in d["terms"]]])) & own       # named in a term itself
            found += [(n[0], v, v) for v in direct]
            held = [q for q in D.quantities(n) if q != out]
        elif n[0] == "DIFF":                                   # ("DIFF", q, s, x's relation)
            own = {n[2][1]}
            held = [q for q in D.quantities(n[3]) if q != n[3][1][1]]
        else:
            continue
        found += [(n[0], q, v) for q in held for v in own - {q} if v in reach(q)]
    return found


def draws(sampler, n, seed=SEED):
    for i in range(n):
        try:
            yield i, sampler(np.random.default_rng([seed, i])), D.LAST["gen"]
        except (Rejected, *D.REFUSED):
            continue


@pytest.mark.parametrize("name, sampler", [
    ("default", lambda rng: D.sample(rng)[0]),
    ("bound units, angle", lambda rng: D.sample(rng, **BIND)[0]),
    ("networks", lambda rng: N.sample(rng, {"share": 1.0}, **BIND)[0]),
    ("variable exponents", lambda rng: D.sample(rng, tau=1.0)[0]),
])
def test_no_constant_of_a_law_depends_on_its_variable(name, sampler):
    n = redrawn = laws = 0
    for i, tr, g in draws(sampler, 400):
        assert tied_constants(tr) == [], (name, i)
        n += 1
        redrawn += any(D.TIED in k for k in g.redraws)
        laws += any(m[0] in ("R1", "R2", "DIFF") for m in D._law_nodes(tr))
    assert n > 200 and laws > 40 and redrawn > 0               # the rule is met, or the assertion above says nothing


def test_the_reader_of_these_tests_finds_a_tied_constant(monkeypatch):
    """Negative control: with the rule off, the same reading finds draws that break it."""
    monkeypatch.setattr(D.Gen, "ties", lambda self, node, out: False)
    monkeypatch.setattr(D.Gen, "keep_apart", lambda self, qs, own: None)
    seen = [(f, tr) for _, tr, _ in draws(lambda rng: D.sample(rng)[0], 2000) for f in tied_constants(tr)]
    assert {"R1", "R2"} <= {f[0] for f, _ in seen}
    pairs = [(n[0], *ends) for _, tr in seen for n in D._law_nodes(tr) if n[2] == "parameter"
             for ends in ((n[3]["y"][1], n[3]["t"][1]), (n[3]["t"][1], n[3]["y"][1]))]
    assert any(f in pairs for f, _ in seen)                    # also a state given by its variable, or the reverse


def term(*factors, sign=1, coef=None):
    return ("T", sign, coef, [(("q", q), Fr(a)) for q, a in factors])


def balance(q, *terms):
    return ("BAL", ("q", q), "subject", [term((q, 1), sign=-1), *terms])


Y, T, V, Y0, NEW, FAR = range(6)


def drift():
    """A generator that has accepted dY/dT = V, Y(0) = Y0, solved for Y; NEW and FAR are further quantities."""
    g = D.Gen(np.random.default_rng(0))
    for _ in range(6):
        g.newq(D.Z)
    node = ("R1", ("q", Y), "dependent", {
        "y": ("q", Y), "t": ("q", T), "p": Fr(1), "r": None, "terms": [(Fr(0), Fr(0), term((V, 1)))], "param": None,
        "regime": "real", "tanh": False, "phase": False, "y0": ("q", Y0), "t0": None})
    assert not g.ties(node, Y)
    g.settle_constants(node, Y)
    return g


@pytest.mark.parametrize("out, relation", [
    (Y0, balance(Y0, term((T, -2), coef=("c", "fit", 1.29)))),          # y = 1.29/t^2 + v t
    (Y0, balance(Y0, term((T, 1), (NEW, 1)))),                          # y = t (a - v)
    (V, balance(V, term((T, 1), (NEW, 1)))),                            # y = y0 + a t^2: not what dy/dt = a t gives
])
def test_a_constant_given_by_the_laws_variable_is_refused(out, relation):
    assert drift().ties(relation, out)


@pytest.mark.parametrize("out, relation", [
    (T, balance(T, term((NEW, 1), (V, -1)))),                           # the time asked for: t = L/v
    (Y0, balance(Y0, term((FAR, 2), (NEW, 1)))),                        # a start value given by another place
    (Y0, balance(Y0, term((V, 1), (NEW, 1)))),                          # ... or by another constant
])
def test_what_does_not_touch_the_variable_stays_possible(out, relation):
    assert not drift().ties(relation, out)


K, STATE, TIME, START, MASS, VOLUME = range(6)


@pytest.mark.parametrize("out, relation, tied", [
    (STATE, balance(STATE, term((MASS, 1), (TIME, 2))), True),          # k = ln(y0 / (a t^2)) / t: k depends on t
    (TIME, balance(TIME, term((STATE, 1), (MASS, -1))), True),          # t = y / v: the same, seen from the other side
    (START, balance(START, term((STATE, 1), (MASS, 1))), True),         # the start value is a constant as before
    (STATE, balance(STATE, term((MASS, 1), (VOLUME, -1))), False),      # y = m / V
    (TIME, balance(TIME, term((MASS, 1), (VOLUME, -1))), False),        # t = L / v
])
def test_a_law_solved_for_its_constant_keeps_state_and_variable_apart(out, relation, tied):
    """dy/dt = -k y solved for k = ln(y0 / y) / t."""
    g = D.Gen(np.random.default_rng(0))
    for _ in range(6):
        g.newq(D.Z)
    node = ("R1", ("q", K), "parameter", {
        "y": ("q", STATE), "t": ("q", TIME), "p": Fr(1), "r": None, "terms": [(Fr(1), Fr(0), term((K, 1), sign=-1))],
        "param": ("q", K), "regime": "real", "tanh": False, "phase": False, "y0": ("q", START), "t0": None})
    assert not g.ties(node, K)
    g.settle_constants(node, K)
    assert g.ties(relation, out) is tied
    if out == STATE and not tied:                              # state and variable may share a third quantity ...
        g.settle_constants(relation, STATE)
        assert not g.ties(balance(TIME, term((MASS, 1))), TIME)
        assert g.ties(balance(MASS, term((TIME, 1))), MASS)    # ... which must not be given by either


def test_the_rule_passes_down_to_the_laws_below_a_constant():
    g = drift()
    g.settle_constants(balance(Y0, term((NEW, 1), (FAR, 1))), Y0)       # y0 = a b ...
    assert g.ties(balance(NEW, term((T, 1))), NEW)                      # ... so a must not be given by t
    g.settle_constants(balance(T, term((5, 1))), T)
    assert g.reach(T) == {T, FAR}


def test_a_variable_exponent_names_the_law_s_own_variable():
    g = drift()
    d = {"y": ("q", NEW), "t": ("q", FAR), "p": Fr(1), "terms": [(Fr(1), Fr(0), term((V, 1), sign=-1))], "param": None,
         "regime": "real", "tanh": False, "phase": False, "y0": ("q", Y0), "t0": None}
    for exponent, tied in ((("q", FAR), True), (("q", V), False)):
        r = ("T", 1, None, [(("q", V), exponent)])                      # a reference value v^t, or v^v
        assert g.ties(("R1", ("q", NEW), "dependent", {**d, "r": r}), NEW) is tied


def test_a_slot_with_no_free_relation_refuses_the_draw_by_name(monkeypatch):
    calls = []
    monkeypatch.setattr(D.Gen, "ties", lambda self, node, out: calls.append(out) or True)
    monkeypatch.setattr(D, "TIE_TRIES", 7)
    with pytest.raises(D.TiedConstant, match="every relation drawn depends"):
        D.sample(np.random.default_rng(3))
    assert len(calls) == 7 and issubclass(D.TiedConstant, D.Unsolvable) and D.TiedConstant in D.Unsolvable.__subclasses__()


def test_a_redrawn_relation_leaves_no_trace(monkeypatch):
    """The generator's books after a redraw are those before it: quantities, counts, what is priced, the angle premise."""
    g = D.Gen(np.random.default_rng(1), **BIND)
    out = g.newq(g.fresh_unit())
    before, angle, seen = g.snapshot(), (g.angle_pending, dict(g.approx_stats)), []

    def draw():
        seen.append((g.snapshot(), (g.angle_pending, dict(g.approx_stats))))
        return g.balance(g.unit[out], out, "subject")
    answers = iter([True, True, False])
    monkeypatch.setattr(D.Gen, "ties", lambda self, node, q: next(answers))
    g.untied(draw, out, "order 0, subject")
    assert len(seen) == 3 and all(s == (before, angle) for s in seen)
    assert g.redraws[f"order 0, subject: {D.TIED}"] == 2
