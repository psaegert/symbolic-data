"""Networks in the derivation prior (``symbolic_data.derivation.network``), the joint elimination and the explicit
readout (``symbolic_data.derivation.solve``)."""
import hashlib
import os
from collections import Counter
from fractions import Fraction as Fr

import numpy as np
import pytest
import yaml

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N
from symbolic_data.derivation import solve as S
from symbolic_data.derivation_prior import DerivationCatalog

sympy = pytest.importorskip("sympy")

SEED = 9137
P, Q = S.Poly, X.Q

# sha256 over the first 100 network draws (rng [SEED, i], networks {share: 1}): the prefix tokens of an accepted draw,
# or the cause of a refused one, one line per draw. Re-pinned when sums began to collect like terms (4 draws changed,
# none between accepted and refused; independent of PYTHONHASHSEED, checked with two seeds), and when balances began to
# take both signs where one sign has no real solution (2 draws changed, none between accepted and refused), and when
# relations that make a constant of a law depend on the law's variable began to be drawn again (the 2 draws that had one,
# 21 and 45; none between accepted and refused).
NET_GOLDEN = "cba69a3cd9d2ac7dbb90bbf3486920b187587ae0772f7236f52ee5e94176519b"

CAUSES = {"network singular", "network inconsistent", "network too large", "network no state", "consequence zero",
          "target cancels", "readout zero", "consequence divisible by target", "readout degree > 2",
          "readout not explicit", "readout branch not uniform", "readout trivial"}


def _line(i, params=None):
    try:
        tokens = N.sample(np.random.default_rng([SEED, i]), params or {"share": 1.0})[2]
        return " ".join(str(t) for t in tokens)
    except S.Rejected as r:
        return "refused: " + r.cause
    except Exception as ex:   # noqa: BLE001 -- a generator error of a substituted law
        return "error: " + type(ex).__name__


def test_network_draws_are_pinned():
    h = hashlib.sha256()
    for i in range(100):
        h.update(_line(i).encode() + b"\n")
    assert h.hexdigest() == NET_GOLDEN


# ================================================================ joint elimination
def _rows(matrix, rhs):
    return [({u: a for u, a in enumerate(row) if a is not None}, b) for row, b in zip(matrix, rhs)]


x, y, z, w = (Q(i) for i in range(100, 104))


@pytest.mark.parametrize("matrix, rhs, cause", [
    ([[x, y], [2 * x, 2 * y]], [z, 2 * z], "singular"),          # a dependent row, consistent: x0, x1 not determined
    ([[x, y], [2 * x, 2 * y]], [z, w], "inconsistent"),           # the rows constrain z and w
    ([[x, None], [None, None]], [z, w], "inconsistent"),          # a row without unknowns: 0 = w
    ([[x + y, None], [z, None], [None, w]], [1, 1, 1], "inconsistent"),   # over-determined, independent
    ([[x, y, x + y], [y, x, x + y], [x + y, x + y, 2 * (x + y)]], [z, z, 2 * z], "singular"),
])
def test_joint_elimination_refuses_singular_and_inconsistent_systems(matrix, rhs, cause):
    n = len(matrix[0])
    with pytest.raises(S.Rejected, match=cause):
        S.solve_linear(_rows(matrix, rhs), range(n), np.random.default_rng(0))


def _check_solution(matrix, rhs, sol):
    """Substitute x_j = N_j / D into every row: sum_j a_j N_j - b D is the zero polynomial; and compare with sympy's
    solution at random rational points."""
    for row, b in zip(matrix, rhs):
        lhs = P.const(0)
        for j, a in enumerate(row):
            if a is not None:
                lhs = lhs + S.from_tree(X.wrap(a)) * sol.num[j]
        assert (lhs - S.from_tree(X.wrap(b)) * sol.den).is_zero()
    syms = {q: sympy.Symbol(f"q{q}") for q in range(100, 104)}
    xs = sympy.symbols(f"u0:{len(matrix[0])}")
    eqs = [sum((_sym(X.wrap(a), syms) * xs[j] for j, a in enumerate(row) if a is not None), sympy.Integer(0)) - _sym(X.wrap(b), syms)
           for row, b in zip(matrix, rhs)]
    (ref,) = sympy.linsolve(eqs, xs)
    rng = np.random.default_rng(1)
    for _ in range(3):
        env = {q: Fr(int(rng.integers(2, 50)), int(rng.integers(2, 50))) for q in syms}
        sub = {syms[q]: sympy.Rational(v.numerator, v.denominator) for q, v in env.items()}
        for j in range(len(xs)):
            assert sympy.Rational(*_nd(sol.num[j].evaluate(env) / sol.den.evaluate(env))) == ref[j].subs(sub)


def _nd(v):
    return v.numerator, v.denominator


def _sym(e, syms):
    """An expression tree as a sympy expression (independent of the package's evaluator)."""
    return _sym_n(e.n if isinstance(e, X.E) else e, syms)


def _sym_n(n, syms):
    k = n[0]
    if k == "n":
        v = Fr(n[1])
        return sympy.Rational(v.numerator, v.denominator)
    if k == "s":
        return syms[n[1]]
    if k == "+":
        return sympy.Add(*[_sym_n(c, syms) for c in n[1]])
    if k == "*":
        return sympy.Mul(*[_sym_n(c, syms) for c in n[1]])
    if k == "^":
        return sympy.Pow(_sym_n(n[1], syms), _sym_n(n[2], syms))
    if k == "f":
        return getattr(sympy, n[1])(_sym_n(n[2], syms))
    raise ValueError(k)


@pytest.mark.parametrize("matrix, rhs", [
    ([[x, y], [y, x + y]], [z, w]),                                                   # a 2 x 2 core
    ([[1, None, -1, None], [x, -1, None, None], [None, y, None, -1], [None, None, x + y, z + w]], [0, 0, 0, w]),
    ([[x + y, y, None, None], [y, y + z, z, None], [None, z, z + w, w], [None, None, w, w + x]], [x, 0, 0, z]),  # 4 x 4 core
    ([[x, y], [y, x + y], [x + y, x + 2 * y]], [z, w, z + w]),                       # over-determined, consistent
])
def test_joint_elimination_solves_regular_systems(matrix, rhs):
    sol = S.solve_linear(_rows(matrix, rhs), range(len(matrix[0])), np.random.default_rng(0))
    _check_solution(matrix, rhs, sol)


def test_joint_elimination_core_is_bounded():
    qs = [Q(110 + i) for i in range(30)]
    matrix = [[qs[(i * 5 + j) % 30] + qs[(i * 7 + 2 * j + 1) % 30] for j in range(5)] for i in range(5)]
    with pytest.raises(S.Rejected, match="too large"):
        S.solve_linear(_rows(matrix, [qs[0]] * 5), range(5), np.random.default_rng(0))


# ================================================================ explicit readout
T = 7     # the target's quantity id
xp, yp = P.var(100), P.var(101)


@pytest.mark.parametrize("coefficients, cause", [
    ({2: xp, 1: yp}, "consequence divisible by target"),          # t (x t + y) = 0
    ({2: xp, 1: yp, 0: P.const(0)}, "consequence divisible by target"),
    ({1: xp * yp}, "readout zero"),                                # x y t = 0
    ({0: xp - yp}, "target cancels"),                              # x - y = 0: no target
    ({0: P.const(0), 1: xp - xp}, "consequence zero"),             # 0 = 0
    ({3: P.const(1), 0: -xp}, "readout degree > 2"),
    ({1: xp * P.var(T), 0: yp}, "readout not explicit"),           # the target in a coefficient
])
def test_readout_refuses_by_cause(coefficients, cause):
    with pytest.raises(S.Rejected, match=cause):
        S.readout(coefficients, T, states=[{100: Fr(2), 101: Fr(3), T: Fr(1)}])


def test_readout_divides_out_monomial_factors():
    r = S.readout({1: xp ** 2 * yp, 0: -(xp ** 2) * yp * P.var(102)}, T)
    assert r.degree == 1 and r.tree == Q(102)
    assert r.coefficients[1].t == P.const(1).t and r.coefficients[0].t == (-P.var(102)).t   # the recorded consequence
    r = S.readout({2: xp * yp, 1: -(xp ** 2) * yp - xp * yp ** 2, 0: xp ** 2 * yp ** 2}, T,
                  states=[{100: Fr(2), 101: Fr(3), T: Fr(2)}])          # x y (t - x)(t - y)
    assert (r.coefficients[2].t, r.coefficients[0].t) == (P.const(1).t, (xp * yp).t)


@pytest.mark.parametrize("roots, true_root, branch", [
    ((xp, -yp), xp, "+"),               # (t - x)(t + y): the positive root
    ((xp, 2 * xp), xp, "-"),            # (t - x)(t - 2x): the smaller root
    ((xp, 2 * xp), 2 * xp, "+"),
])
def test_readout_records_the_branch_of_a_quadratic(roots, true_root, branch):
    r1, r2 = roots
    coefficients = {2: P.const(1), 1: -(r1 + r2), 0: r1 * r2}
    rng = np.random.default_rng(3)
    states = []
    for _ in range(3):
        env = {100: Fr(int(rng.integers(1, 30)), int(rng.integers(1, 30))), 101: Fr(int(rng.integers(1, 30)), 7)}
        env[T] = true_root.evaluate(env)
        states.append(env)
    r = S.readout(coefficients, T, states)
    assert r.degree == 2 and r.branch == branch
    for env in states:
        assert S.value(r.tree, env) == env[T]


def test_readout_refuses_a_branch_that_changes_between_states():
    coefficients = {2: P.const(1), 1: -(xp + yp), 0: xp * yp}      # (t - x)(t - y), true root x
    states = [{100: Fr(1), 101: Fr(2), T: Fr(1)}, {100: Fr(3), 101: Fr(2), T: Fr(3)}]
    with pytest.raises(S.Rejected, match="readout branch not uniform"):
        S.readout(coefficients, T, states)


# ================================================================ networks
LAYOUT = {   # the topologies, restated: passive (a, b): e = phi_a - phi_b, flow a -> b; source (-, +): e = phi_+ - phi_-
    "series": lambda m: (m + 1, [(k, k + 1) for k in range(m)] + [(m, 0)]),
    "parallel": lambda m: (2, [(0, 1)] * m + [(1, 0)]),
    "bridge": lambda m: (4, [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2), (3, 0)]),
}


def _net_case(topology, p, source, observed, target):
    """A hand-built network (quantity ids: c_k = k, then e_0..e_m, then f_0..f_m; index m is the source) and its
    readout for the target from the observed quantities, named c0, e1, e_s, f_s and so on."""
    m = len(p)
    c, e, f = list(range(m)), list(range(m, 2 * m + 1)), list(range(2 * m + 1, 3 * m + 2))
    net = N.Net(topology, [Fr(x) for x in p], c, e, f, source)
    name = {**{f"c{k}": c[k] for k in range(m)}, **{f"e{k}": e[k] for k in range(m)},
            **{f"f{k}": f[k] for k in range(m)}, "e_s": e[m], "f_s": f[m]}
    rel = N.consequence(net, name[target], [name[q] for q in observed], np.random.default_rng(0))
    states = [net.state(np.random.default_rng(i)) for i in range(2)]
    return net, name, S.readout(rel.coefficients(name[target]), name[target], states)


@pytest.mark.parametrize("topology, p, observed, truth", [
    ("parallel", [1, 2], ["c0", "c1", "e_s"], lambda v: v["c0"] * v["e_s"] + v["c1"] * v["e_s"] ** 2),
    ("series", [1, 2], ["c1", "e0", "e_s"], lambda v: v["c1"] * (v["e_s"] - v["e0"]) ** 2),
    ("parallel", [1, Fr(1, 2), 1], ["c0", "c1", "c2", "e_s"],
     lambda v: (v["c0"] + v["c2"]) * v["e_s"] + v["c1"] * S.root(v["e_s"], Fr(1, 2))),
])
def test_a_parameter_fixed_by_the_premises_is_traded_for_its_flow(topology, p, observed, truth):
    """The non-linear component's difference is fixed by the linear premises (a loop with observed differences): its
    flow is the parameter instead, and the readout equals the closed form at fresh exact states."""
    net, name, rd = _net_case(topology, p, "difference", observed, "f_s")
    for i in range(10, 20):
        st = net.state(np.random.default_rng(i))
        v = {q: st[name[q]] for q in name}
        assert S.value(rd.tree, st) == truth(v) == st[name["f_s"]]


def test_a_dependent_observed_set_with_a_parameter_is_still_refused():
    # e0 and e2 both equal the source's difference: the observed set is dependent with either parameter
    with pytest.raises(S.Rejected, match="network inconsistent"):
        _net_case("parallel", [1, 2, 1], "difference", ["c0", "c1", "e0", "e2"], "f_s")


def _qs(d, key):
    return [q for _, q in d[key]]


def _premises(d, vals):
    """The premises of the network in d at vals (quantity id -> sympy number): every residual must be 0. Node balance
    at every node, loop compatibility as the existence of node potentials, and every law f = c e^p."""
    p, c, e, f = d["exponents"], _qs(d, "coefficients"), _qs(d, "differences"), _qs(d, "flows")
    m = len(p)
    nodes, edges = LAYOUT[d["topology"]](m)
    out = []
    for v in range(nodes):
        out.append(sum((vals[f[i]] for i, (a, b) in enumerate(edges) if a == v), sympy.Integer(0))
                   - sum((vals[f[i]] for i, (a, b) in enumerate(edges) if b == v), sympy.Integer(0)))
    phi, todo = {0: sympy.Integer(0)}, True
    while todo:
        todo = False
        for i, (a, b) in enumerate(edges):
            drop = vals[e[i]] if i < m else -vals[e[i]]       # phi_a - phi_b
            if a in phi and b not in phi:
                phi[b], todo = phi[a] - drop, True
            elif b in phi and a not in phi:
                phi[a], todo = phi[b] + drop, True
    for i, (a, b) in enumerate(edges):
        out.append((phi[a] - phi[b]) - (vals[e[i]] if i < m else -vals[e[i]]))
    for k in range(m):
        out.append(vals[f[k]] - vals[c[k]] * vals[e[k]] ** sympy.Rational(p[k].numerator, p[k].denominator))
    return out


def _state(d, rng):
    """An exact positive state of the network in d, solved by sympy: random rationals for the coefficients and the
    source value (for a non-linear component, its coefficient and difference as sixth powers instead)."""
    p, c, e, f = d["exponents"], _qs(d, "coefficients"), _qs(d, "differences"), _qs(d, "flows")
    m = len(p)
    value = e[m] if d["source"] == "difference" else f[m]
    nodes, edges = LAYOUT[d["topology"]](m)
    for _ in range(20):
        def r():
            return sympy.Rational(int(rng.integers(1, 25)), int(rng.integers(1, 25)))
        vals = {}
        for k in range(m):
            vals[c[k]] = r() ** 6 if p[k] != 1 else r()
            if p[k] != 1:
                vals[e[k]] = r() ** 6
        if all(pk == 1 for pk in p):
            vals[value] = r()
        syms = {q: sympy.Symbol(f"q{q}") for q in e + f if q not in vals}
        full = {**vals, **syms}
        eqs = [res for res in _premises(d, full) if res != 0]
        (sol,) = sympy.linsolve(eqs, list(syms.values()))
        state = {**vals, **{q: s for q, s in zip(syms, sol)}}
        if d["topology"] == "bridge" or all(v > 0 for v in state.values()):
            return state
    raise AssertionError("no positive state")


def _accepted(n, params, seed=SEED):
    out = []
    for i in range(n):
        try:
            tr = N.sample(np.random.default_rng([seed, i]), params)[0]
        except S.Rejected as r:
            assert r.cause in CAUSES, r.cause
            continue
        except (X.NumberTooLarge, X.ExpressionTooLarge, D.Unsolvable, X.NotIsolable, ZeroDivisionError, RecursionError):
            continue
        out.append((tr, D.LAST["gen"]))
    return out


def test_every_readout_satisfies_the_premises():
    """Substitute the readout into node balance, loop compatibility and the laws, exactly, at sample states solved
    independently of the package (sympy)."""
    draws = _accepted(160, {"share": 1.0, "nonlinear": 0.6})
    assert len(draws) > 60
    assert any(N.network_of(tr)[3]["degree"] == 2 for tr, _ in draws)
    assert any(any(p != 1 for p in N.network_of(tr)[3]["exponents"]) for tr, _ in draws)
    rng = np.random.default_rng(5)
    for tr, _ in draws:
        node = N.network_of(tr)
        t, d = node[1][1], node[3]
        syms = {q: sympy.Symbol(f"q{q}") for q in _qs(d, "coefficients") + _qs(d, "differences") + _qs(d, "flows")}
        readout = _sym(d["readout"], syms)
        assert X.symbols(d["readout"]) <= set(_qs(d, "observed"))
        for _ in range(2):
            state = _state(d, rng)
            value = readout.subs({syms[q]: state[q] for q in _qs(d, "observed")})
            substituted = {**state, t: value}
            for residual in _premises(d, substituted):
                assert sympy.simplify(residual) == 0, (d["topology"], residual)


def test_units_are_consistent():
    """One across and one through unit per network, a coefficient's unit from its law, and the readout homogeneous:
    scaling every quantity by its unit scales the readout by the target's unit."""
    rng = np.random.default_rng(6)
    for tr, g in _accepted(80, {"share": 1.0, "nonlinear": 0.6}, seed=SEED + 1):
        node = N.network_of(tr)
        t, d = node[1][1], node[3]
        p, c, e, f = d["exponents"], _qs(d, "coefficients"), _qs(d, "differences"), _qs(d, "flows")
        assert len({g.unit[q] for q in e}) == 1 and len({g.unit[q] for q in f}) == 1
        for k in range(len(p)):
            assert g.unit[f[k]] == D.uadd(g.unit[c[k]], D.uscale(g.unit[e[k]], p[k]))
        state = {q: Fr(v.p, v.q) for q, v in _state(d, rng).items()}
        base = S.value(d["readout"], state)
        for dim in range(D.D):
            lam = Fr(2) ** 6
            scaled = {q: v * S.root(lam, g.unit[q][dim]) for q, v in state.items()}
            assert S.value(d["readout"], scaled) == base * S.root(lam, g.unit[t][dim])


def test_topologies_and_component_counts_occur():
    topologies, counts, kinds = Counter(), Counter(), Counter()
    for i in range(2000):
        try:
            tr = N.sample(np.random.default_rng([SEED + 2, i]), {"share": 1.0})[0]
        except S.Rejected:
            continue
        except Exception:   # noqa: BLE001 -- a generator error of a substituted law
            continue
        node = N.network_of(tr)
        d = node[3]
        topologies[d["topology"]] += 1
        counts[len(d["exponents"])] += 1
        kinds["coefficient" if node[1] in d["coefficients"] else "flow" if node[1] in d["flows"] else "difference"] += 1
    assert set(topologies) == {"series", "parallel", "bridge"}
    assert set(counts) == {2, 3, 4, 5}
    assert set(kinds) == {"coefficient", "flow", "difference"}


def test_a_coefficient_may_be_a_law_of_the_generator():
    draws = _accepted(150, {"share": 1.0})
    substituted = [tr for tr, _ in draws if tr[0] == "SUB"]
    assert substituted
    for tr in substituted:
        d = N.network_of(tr)[3]
        assert {q for q, _ in tr[2]} <= set(_qs(d, "coefficients"))
        assert D.laws(tr)[0] == "NET." + d["topology"]


# ================================================================ the catalog
def _config(**derivation):
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["variables"] = [f"x{i}" for i in range(1, 25)]
    cfg["sample_strategy"] = {**cfg["sample_strategy"], "max_length": 1024}
    cfg["derivation"] = derivation
    return cfg


def test_share_zero_changes_no_draw(monkeypatch):
    """At share 0 the catalog's only random numbers are the generator's: replaying its calls of derive.sample on a
    fresh generator of the same seed gives the same draws; and the skeletons equal those without the key."""
    def skeletons(catalog):
        rng, calls, original = np.random.default_rng(SEED), [], D.sample

        def spy(*args, **kwargs):
            try:
                out = original(*args, **kwargs)
            except Exception as ex:   # noqa: BLE001
                calls.append(type(ex).__name__)
                raise
            calls.append(" ".join(map(str, out[2])))
            return out
        monkeypatch.setattr(D, "sample", spy)
        try:
            return [catalog.draw_skeleton(rng) for _ in range(12)], calls
        finally:
            monkeypatch.setattr(D, "sample", original)

    plain, plain_calls = skeletons(DerivationCatalog.from_config(_config()))
    zero, zero_calls = skeletons(DerivationCatalog.from_config(_config(networks={"share": 0, "nonlinear": 0.9})))
    assert zero == plain and zero_calls == plain_calls
    rng = np.random.default_rng(SEED)
    for recorded in zero_calls:
        try:
            replayed = " ".join(map(str, D.sample(rng, n_names=24)[2]))
        except Exception as ex:   # noqa: BLE001
            replayed = type(ex).__name__
        assert replayed == recorded


def test_network_draws_through_the_catalog():
    catalog = DerivationCatalog.from_config(_config(networks={"share": 1.0}))
    rng = np.random.default_rng(SEED)
    spy, original = Counter(), N.sample

    def counting(*args, **kwargs):
        spy["network"] += 1
        return original(*args, **kwargs)
    N.sample = counting
    try:
        for _ in range(20):
            skeleton = catalog.draw_skeleton(rng)
            assert any(t in catalog.variables for t in skeleton)
    finally:
        N.sample = original
    assert spy["network"] >= 20
    network_causes = {k for k in catalog.derivation_redrawn if k in CAUSES}
    assert network_causes, dict(catalog.derivation_redrawn)


@pytest.mark.parametrize("networks, needle", [
    ({"shares": 0.5}, r"derivation.networks: unknown keys \['shares'\]; valid keys are .*'share'"),
    ({"share": 0.5, "topologies": {}}, r"unknown keys \['topologies'\]"),
    ({"topology": {"ladder": 1}}, r"derivation.networks.topology: unknown keys \['ladder'\]"),
    ({"topology": {"series": 0}}, "positive sum"),
    ({"share": 1.5}, r"share must be a number in \[0, 1\]"),
    ({"swap": 1.0}, r"swap must be a number in \[0, 1\)"),
    ({"nonlinear": "high"}, "nonlinear must be a number"),
    ([0.5], "must be a mapping"),
])
def test_unknown_or_malformed_network_keys_are_refused(networks, needle):
    with pytest.raises(ValueError, match=needle):
        DerivationCatalog.from_config(_config(networks=networks))
