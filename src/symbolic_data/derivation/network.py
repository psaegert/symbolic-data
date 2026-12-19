"""Networks for the derivation prior (``derivation.networks``): typed two-terminal components joined at nodes, solved
jointly and read out in any direction.

Every component k has an across quantity e_k (the difference of the node potentials at its terminals) and a through
quantity f_k (the flow through it). The premises are

- node balance: the flows into every node sum to zero (a row for every node but the last);
- loop compatibility: the differences around every loop sum to zero (a row for every fundamental loop of a spanning
  tree);
- a law for every passive component, from its material response: f_k = c_k e_k^p_k, a power law with one coefficient
  c_k; p_k = 1 (linear) unless drawn otherwise;
- one driving source, a component whose difference or whose flow is given (the source value), so the solution is not
  trivial.

Topologies: ``series`` (m components in one loop with the source), ``parallel`` (m components and the source between
two nodes) and ``bridge`` (two paths of two components each, joined between their middle nodes by a fifth, the source
across the ends), with m = 2..5 passive components (a bridge has 5). Units come from the generator: one across unit
and one through unit per network, drawn by ``Gen.fresh_unit`` (a setting kind under binding units), so every
across-through product has the same unit; the coefficient's unit follows from its law, unit(f) - p unit(e).

A draw picks a target (a flow, a difference or a coefficient) and an observed set of m + 1 quantities: the
coefficients and the source value, with the target removed and, with probability ``swap`` each, a further one
replaced by a flow or a difference; a target among them is always replaced. A coefficient that is not observed drops
its component's law from the premises. The premises are then linear in the remaining flows and differences: every
non-linear law has its coefficient and one of its two quantities observed (its other quantity is a monomial of them),
or it is the one law left out, one of its quantities treated as a parameter and eliminated afterwards: its difference
e, or its flow f if the linear premises fix e (e treated as free would then contradict them). The linear system
is solved jointly (``solve.solve_linear``, refused as ``network singular`` or ``network inconsistent`` before any
readout), the consequence for the target is formed (the target times the common determinant minus its numerator; for
a coefficient, its law with the solved flow and difference; with a parameter, the resultant of the target's affine
relation in the parameter and the law raised to an integer power), and ``solve.readout`` reads the target out
explicitly (degree at most 2 in the target, the root's branch recorded) or refuses it by cause. A readout on fewer than
three observed quantities is refused as ``readout trivial``: it restates one premise (one component's law, a node or
loop with two terms) or equates two quantities. Every accepted readout is checked
exactly at sample states that satisfy the premises.

Observed coefficients may then be eliminated by laws of the existing generator, through its substitution step
(``Gen.substitute``, as for every law's quantities). A network draw returns the same 4-tuple as ``derive.sample``.
"""
from fractions import Fraction as Fr

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import solve as S

TOPOLOGIES = ("series", "parallel", "bridge")
DEFAULTS = {
    "share": 0.0,             # probability that a catalog draw is a network draw (0: none, no random number used)
    "topology": {"series": 1.0, "parallel": 1.0, "bridge": 1.0},   # topology weights
    "nonlinear": 0.2,         # probability that one component of a series or parallel network has a power p != 1
    "swap": 0.3,              # probability of each further observed coefficient or source value replaced by a flow or difference
}
W = dict(
    components={2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},    # passive components of a series or parallel network
    source={"difference": 0.5, "flow": 0.5},        # the source's given quantity
    target={"flow": 1.0, "difference": 1.0, "coefficient": 1.0},
    exponent={2: 0.4, Fr(1, 2): 0.4, 3: 0.1, Fr(1, 3): 0.1},     # a non-linear component's power
)
STATES = 2                    # exact sample states for the branch and the check of every readout
ONE, ZERO = S.ONE_P, S.ZERO_P


def check_params(params):
    """Refuse unknown keys and malformed values in ``derivation.networks`` (ValueError naming them)."""
    if not isinstance(params, dict):
        raise ValueError(f"derivation.networks must be a mapping (got {params!r})")
    unknown = sorted(set(params) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"derivation.networks: unknown keys {unknown}; valid keys are {list(DEFAULTS)}")
    for key in ("share", "nonlinear", "swap"):
        v = params.get(key, DEFAULTS[key])
        hi_ok = (lambda x: x < 1) if key == "swap" else (lambda x: x <= 1)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0 <= v and hi_ok(v)):
            raise ValueError(f"derivation.networks.{key} must be a number in [0, 1{')' if key == 'swap' else ']'} (got {v!r})")
    topo = params.get("topology", DEFAULTS["topology"])
    if not isinstance(topo, dict) or not topo:
        raise ValueError(f"derivation.networks.topology must be a non-empty mapping of weights (got {topo!r})")
    unknown = sorted(set(topo) - set(TOPOLOGIES))
    if unknown:
        raise ValueError(f"derivation.networks.topology: unknown keys {unknown}; valid keys are {list(TOPOLOGIES)}")
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0 for w in topo.values()) or not sum(topo.values()) > 0:
        raise ValueError(f"derivation.networks.topology: weights must be numbers >= 0 with a positive sum (got {topo!r})")


def settings(params):
    check_params(params or {})
    return {**DEFAULTS, **(params or {})}


def layout(topology, m):
    """(number of nodes, edges (a, b)): the m passive components first, the source (from - to +) last."""
    if topology == "series":
        return m + 1, [(k, k + 1) for k in range(m)] + [(m, 0)]
    if topology == "parallel":
        return 2, [(0, 1)] * m + [(1, 0)]
    if topology == "bridge":
        return 4, [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2), (3, 0)]
    raise ValueError(topology)


def loops(nodes, edges):
    """Fundamental loops of a breadth-first spanning tree from node 0: lists of (edge, +1 along a -> b, -1 against)."""
    adj = [[] for _ in range(nodes)]
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, i))
        adj[b].append((a, i))
    parent, queue, tree = {0: None}, [0], set()
    while queue:
        x = queue.pop(0)
        for y, i in adj[x]:
            if y not in parent:
                parent[y] = (x, i)
                tree.add(i)
                queue.append(y)

    def up(x):                                                 # [(node, edge to its parent)] up to the root
        out = []
        while parent[x] is not None:
            out.append((x, parent[x][1]))
            x = parent[x][0]
        return out

    def path(x, y):                                            # tree path x -> y as [(edge, sign)]
        ux, uy = up(x), up(y)
        nx, ny = [n for n, _ in ux] + [0], [n for n, _ in uy] + [0]
        lca = next(n for n in nx if n in ny)
        out = []
        for n, i in ux:
            if n == lca:
                break
            out.append((i, 1 if edges[i][0] == n else -1))     # n -> parent(n)
        down = []
        for n, i in uy:
            if n == lca:
                break
            down.append((i, 1 if edges[i][1] == n else -1))    # parent(n) -> n
        return out + down[::-1]

    return [[(i, 1)] + path(b, a) for i, (a, b) in enumerate(edges) if i not in tree]


class Net:
    """A drawn network: layout, powers, quantity ids (c: coefficients; e, f: differences and flows, the source last)."""

    def __init__(self, topology, p, c, e, f, source):
        self.topology, self.p, self.c, self.e, self.f, self.source = topology, p, c, e, f, source
        self.m = len(p)
        self.nodes, self.edges = layout(topology, self.m)
        self.value = e[self.m] if source == "difference" else f[self.m]

    def premises(self, law_of=None):
        """Rows (terms [(Poly coefficient, quantity)], constant Poly) meaning sum(terms) + constant = 0: node balance,
        loop compatibility, and the linear laws f_k - c_k e_k = 0 of the components in law_of (default: every linear
        component)."""
        rows = []
        for v in range(self.nodes - 1):
            terms = []
            for i, (a, b) in enumerate(self.edges):
                if a == v:
                    terms.append((ONE, self.f[i]))
                if b == v:
                    terms.append((-ONE, self.f[i]))
            rows.append((terms, ZERO))
        for loop in loops(self.nodes, self.edges):            # the source's drop from - to + is -e_source
            rows.append(([(S.Poly.const(s if i < self.m else -s), self.e[i]) for i, s in loop], ZERO))
        for k in (range(self.m) if law_of is None else law_of):
            if self.p[k] == 1:
                rows.append(([(ONE, self.f[k]), (-S.Poly.var(self.c[k]), self.e[k])], ZERO))
        return rows

    def component(self, q):
        for k in range(self.m + 1):
            if q in (self.e[k], self.f[k]) or (k < self.m and q == self.c[k]):
                return k
        raise KeyError(q)

    def state(self, rng, tries=20):
        """An exact state that satisfies every premise: random positive rationals for the coefficients and the source
        value, the rest solved. A non-linear component's coefficient and difference are drawn instead (as perfect
        powers, so that every power in its law is rational) and the source value is solved. Series and parallel
        states are positive in every quantity."""
        nl = [k for k in range(self.m) if self.p[k] != 1]
        for _ in range(tries):
            vals = {}
            for k in range(self.m):
                if k in nl:
                    L = self.p[k].numerator * self.p[k].denominator
                    vals[self.c[k]], vals[self.e[k]] = _rnd(rng) ** L, _rnd(rng) ** L
                    vals[self.f[k]] = vals[self.c[k]] * S.root(vals[self.e[k]], self.p[k])
                else:
                    vals[self.c[k]] = _rnd(rng)
            if not nl:
                vals[self.value] = _rnd(rng)
            unknowns = [q for q in self.e + self.f if q not in vals]
            rows = []
            for terms, const in self.premises():
                coef, rhs = {}, -const.evaluate(vals)
                for a, q in terms:
                    if q in vals:
                        rhs -= a.evaluate(vals) * vals[q]
                    else:
                        coef[q] = coef.get(q, Fr(0)) + a.evaluate(vals)
                rows.append((coef, rhs))
            sol = S.solve_numeric(rows, unknowns)
            if sol is None:
                continue
            vals.update(sol)
            if self.topology == "bridge" or all(v > 0 for v in vals.values()):
                return vals
        raise S.Rejected("network no state")


def _rnd(rng):
    return Fr(int(rng.integers(1, 20)), int(rng.integers(1, 20)))


def direction(g, net, swap):
    """(target, observed): see the module docstring."""
    params = net.c + [net.value]
    kind = g.cat(W["target"])
    pool = net.c if kind == "coefficient" else net.f if kind == "flow" else net.e
    t = pool[int(g.rng.integers(len(pool)))]
    observed = [q for q in params if q != t]
    n = 1 if t in params else 0
    while n < len(params) and g.r() < swap:
        n += 1
    for i in range(n):
        free = [q for q in net.e + net.f if q != t and q not in observed]
        if i > 0 or t not in params:
            out = [q for q in observed if q in params]
            observed.remove(out[int(g.rng.integers(len(out)))])
        observed.append(free[int(g.rng.integers(len(free)))])
    return t, observed


def consequence(net, t, observed, rng):
    """The consequence for t as a Poly in t and the observed quantities (see the module docstring). With a parameter,
    its difference is tried first and its flow if the linear premises fix the difference (``network inconsistent``
    with the difference free); a dependent observed set is refused either way."""
    try:
        return _consequence(net, t, observed, rng, "e")
    except S.Rejected as r:
        if r.cause != "network inconsistent" or _parameter(net, set(observed)) is None:
            raise
    return _consequence(net, t, observed, rng, "f")


def _parameter(net, obs):
    """The non-linear component whose coefficient is observed and whose difference and flow are not, or None."""
    for k in range(net.m):
        if net.p[k] != 1 and net.c[k] in obs and net.e[k] not in obs and net.f[k] not in obs:
            return k
    return None


def _consequence(net, t, observed, rng, side):
    """The consequence with the parameter's difference (side "e") or flow (side "f") as a free symbol."""
    obs = set(observed)
    known = {q: S.Poly.var(q) for q in observed}
    rows, param = net.premises(law_of=[k for k in range(net.m) if net.c[k] in obs]), None
    for k in range(net.m):
        ck, ek, fk, pk = net.c[k], net.e[k], net.f[k], net.p[k]
        if ck not in obs or pk == 1:
            continue
        if ek in obs and fk in obs:                            # all three observed: the law constrains them
            rows.append(([(ONE, fk)], -(S.Poly.var(ck) * S.Poly.var(ek, pk))))
        elif ek in obs:
            known[fk] = S.Poly.var(ck) * S.Poly.var(ek, pk)
        elif fk in obs:
            known[ek] = S.Poly.var(fk, 1 / pk) * S.Poly.var(ck, -1 / pk)
        else:                                                  # the parameter: e_k or f_k, eliminated after the solve
            param = k
            v = ek if side == "e" else fk
            known[v] = S.Poly.var(v)
    unknowns = [q for q in net.e + net.f if q not in known]
    system = []
    for terms, const in rows:
        coef, rhs = {}, -const
        for a, q in terms:
            if q in known:
                rhs = rhs - a * known[q]
            else:
                coef[q] = coef.get(q, ZERO) + a
        system.append((coef, rhs))
    try:
        sol = S.solve_linear(system, unknowns, rng)
    except S.Rejected as r:
        raise S.Rejected(f"network {r.cause}") from None

    def frac(q):
        return (known[q], ONE) if q in known else (sol.num[q], sol.den)

    T = S.Poly.var(t)
    if t in net.c:                                             # t^b e^a = f^b, e = Ne / De, f = Nf / Df
        j = net.c.index(t)
        a, b = net.p[j].numerator, net.p[j].denominator
        (Ne, De), (Nf, Df) = frac(net.e[j]), frac(net.f[j])
        if De.t == Df.t:
            k = min(a, b)
            rel = T ** b * Ne ** a * De ** (b - k) - Nf ** b * De ** (a - k)
        else:
            rel = T ** b * Ne ** a * Df ** b - Nf ** b * De ** a
    elif param is not None and t == v:
        rel = None
    else:
        N, Dn = frac(t)
        rel = T * Dn - N
    if param is not None:                                      # f = c e^(a/b) raised to b, with v = e or v = f
        k = param
        a, b = net.p[k].numerator, net.p[k].denominator
        if side == "e":                                        # c^b v^a Df^b = Nf^b, f = Nf / Df
            Nf, Df = frac(net.f[k])
            law = S.Poly.var(net.c[k], b) * S.Poly.var(v, a) * Df ** b - Nf ** b
        else:                                                  # v^b De^a = c^b Ne^a, e = Ne / De
            Ne, De = frac(net.e[k])
            law = S.Poly.var(v, b) * De ** a - S.Poly.var(net.c[k], b) * Ne ** a
        if rel is None:                                        # the target is v itself
            rel = law
        else:                                                  # rel = A + B v: v = -A / B into the law
            Tc = rel.coefficients(v)
            if set(Tc) - {0, 1}:
                raise AssertionError("the target's relation is not affine in the parameter")
            A, B = Tc.get(0, ZERO), Tc.get(1, ZERO)
            if not B.is_zero():
                Lc = law.coefficients(v)
                dl = int(max(Lc))
                rel = ZERO
                for i, Li in Lc.items():
                    rel = rel + Li * (-A) ** int(i) * B ** (dl - int(i))
    return rel


def draw(g, params=None):
    """Draw one network and its readout on the generator g; returns (trajectory, target)."""
    P = settings(params)
    topology = g.cat(P["topology"])
    m = 5 if topology == "bridge" else int(g.cat(W["components"]))
    source = g.cat(W["source"])
    Ue, Uf = g.fresh_unit(), g.fresh_unit()
    p = [Fr(1)] * m
    if topology != "bridge" and g.r() < P["nonlinear"]:
        p[int(g.rng.integers(m))] = Fr(g.cat(W["exponent"]))
    c = [g.newq(D.uadd(Uf, D.uscale(Ue, pk), -1)) for pk in p]
    e = [g.newq(Ue) for _ in range(m + 1)]
    f = [g.newq(Uf) for _ in range(m + 1)]
    net = Net(topology, p, c, e, f, source)
    t, observed = direction(g, net, P["swap"])
    rel = consequence(net, t, observed, g.rng)
    states = [net.state(g.rng) for _ in range(STATES)]
    rd = S.readout(rel.coefficients(t), t, states)
    used = X.symbols(rd.tree)
    if not used <= set(observed):
        raise AssertionError("a readout contains a quantity that is not observed")
    if len(used) < 3:
        raise S.Rejected("readout trivial")
    d = {"topology": topology, "exponents": tuple(p), "source": source,
         "coefficients": tuple(("q", q) for q in c), "differences": tuple(("q", q) for q in e),
         "flows": tuple(("q", q) for q in f), "observed": tuple(("q", q) for q in observed),
         "degree": rd.degree, "branch": rd.branch, "readout": rd.tree}
    node = ("NET", ("q", t), topology, d)
    for q in c + e + f:
        if q == t:
            continue
        if q in used:
            g.count[q] = 1
        else:
            g.dead.add(q)
    g.outs.add(t)
    g.tau_of[id(node)], g.viol_of[id(node)] = g.eps, {}
    return g.substitute(node, t, "root", rd.tree, only={q for q in c if q in used}), t


def network_of(tr):
    """The NET node of a network trajectory."""
    return tr[1] if tr[0] == "SUB" else tr


def sample(rng, params=None, n_names=17, **kw):
    """One network draw: (trajectory, expression tree, prefix tokens, names), as ``derive.sample``. kw: overrides of
    the generator's weights (``derive.W``), used by the laws that eliminate coefficients. Raises ``solve.Rejected``
    with a cause for a refused network or readout."""
    g = D.Gen(rng, **kw)
    D.LAST["gen"] = g
    tr, _ = draw(g, params)
    e = D.premised(tr)
    names = D.name_quantities(rng, tr, e, n_names)
    return tr, e, X.prefix(e, names), names
