"""A derivation prior: formulas drawn as derivations.

A draw is a law for the output, then a recursive elimination of the law's inputs by slot kind (a subcritical branching
process): an input may be replaced by another law for it, and every law is solved exactly for its slot's quantity on
expr.py's tree (no sympy). A law is a relation plus Isolate for the slot's quantity. Relations: a balance (a
unit-homogeneous sum of terms) of order 0, an order-1 rate law solved by separation and an integral table, a linear
order-2 rate law, and rates as factors (a rate quantity is eliminated by differentiating its quantity's law). The
Buckingham factorisation q = M Phi(groups) (Factorise: a ratio eliminated by an arbitrary-component law) is available
and off by default (p_arb = 0).

Realism: every site of a constraint C1-C4 breaks it with probability eps * rel[C], fixed for all draws; eps is set by
the share of draws without a violation (half at the default weights). Each draw records its violations and its code
length (bits). tau in [0, 1] relaxes the constraints per draw instead (Factorise only).
"""
from fractions import Fraction as Fr
import bisect
import collections
import itertools
import numpy as np
from symbolic_data.derivation import approx as A
from symbolic_data.derivation import expr as X

D = 3
Z = (Fr(0),) * D
REF_EXP = {1: 30, -1: 30, 2: 16, -2: 16, 3: 9, -3: 9, 4: 4, -4: 4, 5: 1, -5: 1, Fr(1, 2): 6, Fr(-1, 2): 6,
           Fr(1, 4): 3, Fr(-1, 4): 3, Fr(3, 2): 2, Fr(-3, 2): 2}
FAM_W = {"abs": .5, "exp": 1, "log": 1, "sin": 1, "cos": 1, "tan": 1, "asin": .25, "acos": .25, "atan": .25,
         "sinh": .25, "cosh": .25, "tanh": .25, "asinh": .1, "acosh": .1, "atanh": .1}      # operator-family weights
W = dict(
    # ---- operation per slot kind; arg takes balances only at tau = 0 (C3)
    # ---- order of the law per slot kind; arg takes order 0 only at tau = 0 (C3)
    order={"root": {0: .78, 1: .15, 2: .07}, "param": {0: .86, 1: .10, 2: .04}, "ratio": {0: .55, 1: .30, 2: .15},
           "indep": {0: .90, 1: .10}, "arg": {0: 1.0}},
    # ---- role of the slot quantity in its relation
    role_balance={"subject": .75, "inside": .20, "collected": .05},
    role_rate={"dependent": .80, "independent": .10, "parameter": .10},
    # ---- balance width and form
    extra_terms=0.5, root_extra_terms=3.75, free_factors=0.9, root_free_factors=1.6,   # root 3.75: mixture median 27 (reference prior 26)
    like=0.30,                                   # a right-hand term is a like quantity to the subject's power
    pair=0.25, pair_minus=0.6, pair_swap=0.5,    # ... or a like copy of the previous term
    term_minus=0.26,
    subject_exp={1: .80, 2: .10, -1: .07, Fr(1, 2): .03},
    target_exp={1: .80, 2: .10, -1: .10},
    factor_exp={1: .67, -1: .20, 2: .07, -2: .02, Fr(1, 2): .02, Fr(-1, 2): .01, 3: .01},
    complete_exp={1: .6, -1: .3, 2: .07, -2: .03},
    # ---- order-1 rate laws: modeling choices only; no weight names a solution
    p_state=0.7,             # a right-hand term depends on the state u = y - r
    p_time=0.1,              # ... or on the independent quantity t (non-autonomous)
    p_ref=0.35,              # the law has a reference state r (an equilibrium, an environment)
    p_restore=0.7,           # a state-dependent term restores (negative sign): stable systems
    regime={"complex": .70, "double": .05, "real": .25},     # only where the signs leave the discriminant open
    y0_zero=0.3,             # the initial value (or the phase) is zero where that is finite
    t0_zero=0.9,             # time measured from the start (t0 = 0) where H(0) is finite: real formulas
                             # rarely carry a t0 inside an argument
    p_tanh=0.5,              # notation: symmetric real roots written with tanh rather than a Moebius map
    # ---- order 2
    p_velocity=0.3,          # a state-dependent term of a force law depends on the rate (damping) rather than the position
    sup_form={"cos": .30, "sin": .20, "cos+sin": .20, "phase": .30},   # notation of a two-constant solution
    unit_amp=0.6,            # a dimensionless amplitude is 1
    # ---- rates as factors
    r_rate=0.07,             # a new free factor is the rate of a quantity with respect to an independent quantity
    # ---- elimination
    p_sub={"param": .25, "ratio": .35, "indep": .08, "arg": .03},
    p_arb=0.0,               # Factorise: off by default
    # ---- units and constants
    unit_comp={0: .55, 1: .17, -1: .17, 2: .055, -2: .055}, complete_match=0.6, unit_const=0.35, theta_q=1.5,
    coef={"none": .80, "exact": .13, "pi": .04, "fit": .03},
    exact={2: 4, 3: 2, 4: 1.5, Fr(1, 2): 4, Fr(1, 3): 1, Fr(3, 2): 1, Fr(1, 4): 1, Fr(2, 3): .5, Fr(3, 4): .5, 5: .5, 8: .3},
    pi_q={1: .4, 2: .25, 4: .15, Fr(1, 2): .1, Fr(1, 4): .05, Fr(3, 4): .05}, pi_a={1: .79, 2: .1, -1: .06, Fr(1, 2): .05},
    p_full=0.5, max_digits=15, box_scale=5.0,
    # ---- binding units (off: every draw as before, no extra random number)
    bind_units=False,        # the setting's kinds are drawn first; a term's unit is completed only by matching
    setting_kinds=1.5,       # kinds in the setting: 1 + Poisson(setting_kinds) distinct dimensional units, plus
                             # dimensionless; every quantity drawn fresh takes one of them (mean 2.5 dimensional kinds)
    scales=1,                # declared scales (a dimensional coefficient) per relation, the last way to complete
    term_tries=30,           # tries for a term to complete its unit, then NoUnitCompletion (its rate law or the
                             # draw is redrawn)
    # ---- realism constraints: C2 functions by the family weights; C4 exponents by the exponent table
    fam_w=FAM_W, ref_exp=REF_EXP, varexp=0.1,
    rel={"C1": 1.0, "C2": 0.4, "C3": 1.0, "C4": 1.0},     # relative site rates
    eps=0.060,               # per-site violation rate: half the draws have no violation (root width 3.75)
    tau_beta=(1.0, 3.0),     # Factorise only: Phi's sites break at a per-draw rate ~ Beta(1, 3)
    # ---- angle premise and the approximation step (off: every draw as before, no extra random number)
    angle=0.0,               # share of draws with an angle premise: a balance term carries one projection factor
                             # f(theta) of a dimensionless angle input theta (a component along a direction)
    angle_fns={"sin": 1, "cos": 1, "tan": 1},
    approx=0.5,              # share of angle premises whose relation takes the small-angle step (approx.py)
    angle_bound=0.1,         # the step's regime: |theta| <= angle_bound
    approx_rtol=0.01,        # the step's criterion: the composed formula within this relative error of its parent's
)
MATCH = [1, -1, 2, -2, Fr(1, 2), Fr(-1, 2)]
TIE_TRIES = 100     # relations drawn for one slot that tie a constant to its law's variable, before the draw is refused
TIED = "a constant depends on the variable of its law"         # the cause Gen.redraws counts them under


def uadd(a, b, s=1):
    return tuple(x + s * y for x, y in zip(a, b))


def uscale(a, k):
    return tuple(x * Fr(k) for x in a)


def reachable_units(w):
    """Distinct non-zero units that unit_comp can draw (components with positive weight, D dimensions)."""
    support = [c for c, p in w["unit_comp"].items() if p > 0]
    return len(support) ** D - (1 if 0 in support else 0)


def unit_weights(w):
    """Every dimensional unit unit_comp can draw and its probability under rand_unit (the product of its
    components'), in a fixed order."""
    comp = {c: p for c, p in w["unit_comp"].items() if p > 0}
    total = sum(comp.values())
    units, probs = [], []
    for u in itertools.product(comp, repeat=D):
        if any(u):
            units.append(tuple(Fr(c) for c in u))
            probs.append(float(np.prod([comp[c] / total for c in u])))
    return units, np.array(probs)


def check_binding(w):
    """Refuse malformed binding-units knobs (ValueError naming them)."""
    tries, scales, lam = w["term_tries"], w["scales"], w["setting_kinds"]
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise ValueError(f"derivation.weights.term_tries must be an integer >= 1 (got {tries!r})")
    if isinstance(scales, bool) or not isinstance(scales, int) or scales < 0:
        raise ValueError(f"derivation.weights.scales must be an integer >= 0 (got {scales!r})")
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not lam >= 0:
        raise ValueError(f"derivation.weights.setting_kinds must be a number >= 0 (got {lam!r})")
    comp = w["unit_comp"]
    if not isinstance(comp, dict) or any(isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p < float("inf")
                                         for p in comp.values()):
        raise ValueError(f"derivation.weights.unit_comp must map components to finite weights >= 0 (got {comp!r})")
    if reachable_units(w) < 1:
        raise ValueError("derivation.weights.unit_comp reaches no dimensional unit, so binding units has no setting")
    _, probs = unit_weights(w)
    if not (np.all(np.isfinite(probs)) and np.all(probs > 0)):
        raise ValueError("derivation.weights.unit_comp gives some dimensional unit a probability that underflows to 0 "
                         "(a weight too small against the others); binding units draws the setting from these")


def check_angle(w):
    """Refuse malformed angle-premise knobs (ValueError naming them)."""
    for key in ("angle", "approx"):
        v = w[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise ValueError(f"derivation.weights.{key} must be a number in [0, 1] (got {v!r})")
    for key, top in (("angle_bound", 1.0), ("approx_rtol", 1.0)):
        v = w[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= top:
            raise ValueError(f"derivation.weights.{key} must be a number in (0, {top:g}] (got {v!r})")
    fns = w["angle_fns"]
    if (not isinstance(fns, dict) or not fns or set(fns) - set(A.SERIES)
            or any(isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 for p in fns.values())
            or not sum(fns.values()) > 0):
        raise ValueError(f"derivation.weights.angle_fns must map some of {sorted(A.SERIES)} to weights >= 0 with a "
                         f"positive sum (got {fns!r})")


class Gen:
    def __init__(self, rng, tau=0.0, **kw):
        self.rng, self.W, self.tau = rng, {**W, **kw}, tau
        self.eps = self.W["eps"]
        self.violations, self.bits = collections.Counter(), 0.0     # priced violations; code length in bits
        self.viol_of = {}                                      # id(relation node) -> violations made while drawing it
        self.unit, self.count, self.role, self.dead, self.outs = {}, {}, {}, set(), set()
        self.at_root = False
        self.tau_of = {}                                       # id(relation node) -> tau it was drawn at (explorer)
        self.redraws, self.solved = collections.Counter(), collections.Counter()   # solver conditioning
        self.rate_of, self.law_of = {}, {}                     # rate quantity -> (quantity, independent); eliminated -> law
        self.below = {}                                        # eliminated -> the quantities its relation holds
        self.apart = collections.defaultdict(set)              # quantity -> the quantities it must not depend on
        self.unit_stats = collections.Counter()                # terms of the accepted tree, how incomplete ones were completed
        self.unit_tries = collections.Counter()                # binding units: attempts discarded for want of a completion
        self.kinds, self.scale_budget, self.sites = None, 0, []    # sites: the C1/C2 rolls of the terms being drawn
        self.angle_pending = False                             # an angle premise not yet placed in a balance
        self.approx_stats = collections.Counter()              # angle premises, steps, and how the steps settled
        if self.W["angle"]:
            check_angle(self.W)
        if self.W["bind_units"]:
            check_binding(self.W)
            self.kinds = self.setting()

    # ---------------------------------------------------------------- primitives
    def r(self):
        return self.rng.random()

    def relax(self, kind):
        """A site of constraint kind (C1-C4): broken with probability eps * rel[kind]. Both outcomes are priced."""
        p = min(1.0, self.eps * self.W["rel"][kind])
        hit = p > 0 and self.r() < p
        self.bits += -np.log2(p if hit else 1 - p) if 0 < p < 1 else 0.0
        if hit:
            self.violations[kind] += 1
        return hit

    def relax_site(self, kind):
        """relax() once per term site: a term drawn again (binding units) keeps its site's C1 and C2 outcomes, so the
        retries cannot select the relaxed outcome and the priced rates hold. A reused outcome is priced again, since
        the retry restored the code length and the violations."""
        if not self.sites:
            return self.relax(kind)
        site = self.sites[-1]
        if kind not in site:
            site[kind] = self.relax(kind)
            return site[kind]
        hit, p = site[kind], min(1.0, self.eps * self.W["rel"][kind])
        self.bits += -np.log2(p if hit else 1 - p) if 0 < p < 1 else 0.0
        if hit:
            self.violations[kind] += 1
        return hit

    def flip(self, p):
        """True with probability p, priced."""
        hit = self.r() < p
        self.bits += -np.log2(p if hit else 1 - p) if 0 < p < 1 else 0.0
        return hit

    def cat(self, d):
        k = list(d)
        p = np.array([d[x] for x in k], float)
        p = p / p.sum()
        i = int(self.rng.choice(len(k), p=p))
        self.bits += -np.log2(p[i])
        return k[i]

    def pois(self, lam):
        n = int(self.rng.poisson(lam))
        self.bits += (lam - n * np.log(lam) + sum(np.log(j) for j in range(2, n + 1))) / np.log(2) if lam > 0 else 0.0
        return n

    def newq(self, unit, role="param"):
        q = len(self.unit)
        self.unit[q], self.count[q], self.role[q] = unit, 0, role
        return q

    def use(self, q):
        self.count[q] += 1
        return ("q", q)

    def rand_unit(self):
        return tuple(Fr(self.cat(self.W["unit_comp"])) for _ in range(D))

    def setting(self):
        """Binding units: the setting's kinds, drawn before any relation: 1 + Poisson(setting_kinds) distinct
        dimensional units and the dimensionless kind. The units are drawn one by one without replacement, each with
        its unit_comp probability renormalized over the units not yet drawn: the distribution of drawing rand_unit
        until a new dimensional unit comes up, at a cost that does not grow as the dimensional units get rare."""
        k = min(1 + self.pois(self.W["setting_kinds"]), reachable_units(self.W))
        units, p = unit_weights(self.W)
        kinds = []
        for _ in range(k):
            q = p / p.sum()
            i = int(self.rng.choice(len(units), p=q))
            self.bits += -np.log2(q[i])
            kinds.append(units[i])
            p[i] = 0.0
        return kinds + [Z]

    def fresh_unit(self):
        """The unit of a quantity drawn fresh: one of the setting's kinds under binding units, else drawn by
        unit_comp (rand_unit, as before)."""
        if self.kinds is None:
            return self.rand_unit()
        i = int(self.rng.integers(len(self.kinds)))
        self.bits += np.log2(len(self.kinds))
        return self.kinds[i]

    def live(self, used):
        return [q for q in self.unit if q not in used and q not in self.dead and q not in self.outs and self.count[q]]

    def pick(self, used):
        live = self.live(used)
        w = np.array([self.count[q] for q in live] + [self.W["theta_q"]], float)
        i = int(self.rng.choice(len(w), p=w / w.sum()))
        return live[i] if i < len(live) else self.newq(self.fresh_unit())

    def fitted(self):
        while True:
            v = abs(float(self.rng.standard_cauchy())) * self.W["box_scale"]
            if self.r() >= self.W["p_full"]:
                v = float(f"{v:.{int(self.rng.integers(1, self.W['max_digits'] + 1))}g}")
            if v not in (0.0, 1.0):
                return ("c", "fit", v)

    def coefficient(self):
        k = self.cat(self.W["coef"])
        if k == "exact":
            return ("c", "exact", Fr(self.cat(self.W["exact"])))
        if k == "pi":
            return ("c", "pi", (Fr(self.cat(self.W["pi_q"])), Fr(self.cat(self.W["pi_a"]))))
        return self.fitted() if k == "fit" else None

    def exponent(self, table):
        if self.relax("C4"):                                  # C4: the reference exponent table, or a variable exponent
            if self.r() < self.W["varexp"]:
                return ("q", self.pick(set()))
            return Fr(self.cat(self.W["ref_exp"]))
        return Fr(self.cat(table))

    # ---------------------------------------------------------------- terms
    def term(self, U, excl, sign=1, min_free=0, coef_ok=True, pre=()):
        """A signed monomial completed to unit U (C1 relaxed: left incomplete). C2 relaxed: one factor may be a
        function, from the full vocabulary, of a term of any unit. Under binding units a term that cannot complete its
        unit, or whose function argument finds no completion, is drawn again with its site's C1 and C2 outcomes kept
        (term_tries times, then NoUnitCompletion, an Unsolvable: a rate law is redrawn, else the draw)."""
        if self.kinds is None:
            return self._term(U, excl, sign, min_free, coef_ok, pre)
        self.sites.append({})
        try:
            for _ in range(self.W["term_tries"]):
                snap, budget = self.snapshot(), self.scale_budget
                try:
                    return self._term(U, excl, sign, min_free, coef_ok, pre)
                except (UnitsUnbound, NoUnitCompletion):          # the latter: the function argument's own term failed
                    self.restore(snap)
                    self.scale_budget = budget
                    self.unit_tries["term redrawn"] += 1
        finally:
            self.sites.pop()
        self.unit_tries["term failed"] += 1
        raise NoUnitCompletion("units: a term found no completion")

    def _term(self, U, excl, sign, min_free, coef_ok, pre):
        facs, used = list(pre), set(excl) | {b[1] for b, _ in pre if b[0] == "q"}
        for b, _ in pre:
            if b[0] == "q":
                self.count[b[1]] += 1
        if self.relax_site("C2"):                             # C2: a function atom
            arg = self.term(self.fresh_unit(), used, min_free=1)
            facs.append((("f", self.cat(self.W["fam_w"]), 1, arg), Fr(1)))
        k = self.W["root_free_factors" if self.at_root else "free_factors"]
        for _ in range(max(min_free - len(pre), self.pois(k))):
            q = self.rate_factor(used) if self.r() < self.W["r_rate"] else self.pick(used)
            used.add(q)
            self.count[q] += 1
            facs.append((("q", q), self.exponent(self.W["factor_exp"])))
        res, coef = U, None
        for b, a in facs:
            if b[0] == "q" and not isinstance(a, tuple):
                res = uadd(res, uscale(self.unit[b[1]], a), -1)
        self.unit_stats["terms"] += 1
        if res != Z:
            self.unit_stats["incomplete terms"] += 1
        relaxed = res != Z and self.relax_site("C1")
        if res != Z and not relaxed:                          # C1: complete the unit
            if self.kinds is not None:
                coef = self.bind(res, used, facs)
            else:
                cands = [(q, a) for q in self.unit if q not in used and q not in self.dead and q not in self.outs
                         for a in MATCH if uscale(self.unit[q], a) == res]
                if cands and self.r() < self.W["complete_match"]:
                    q, a = cands[int(self.rng.integers(len(cands)))]
                    facs.append((("q", q), Fr(a)))
                    self.count[q] += 1
                elif self.r() < self.W["unit_const"]:
                    coef = self.fitted()
                else:
                    a = Fr(self.cat(self.W["complete_exp"]))
                    q = self.newq(uscale(res, 1 / a))
                    self.count[q] += 1
                    facs.append((("q", q), a))
        if self.kinds is not None and not relaxed and not any(isinstance(a, tuple) for _, a in facs):
            left = U
            for b, a in facs:
                if b[0] == "q":
                    left = uadd(left, uscale(self.unit[b[1]], a), -1)
            scaled = coef is not None
            if left != (res if scaled else Z):
                self.unit_stats["unit check failed"] += 1
        if coef is None and coef_ok:
            coef = self.coefficient()
        return ("T", sign, coef, facs)

    def bind(self, res, used, facs):
        """Binding units: complete a term's leftover unit res (appends to facs; returns a declared scale or None).
        By matching: an existing quantity to an exponent in MATCH (with probability complete_match when a new quantity
        of a setting kind could match too, as before), else a new quantity of a setting kind. Else the relation's
        declared scale, a fitted coefficient carrying res (at most `scales` per relation). Else UnitsUnbound: the term
        is drawn again. A rescue (no existing quantity matches, where the unbound prior invented a quantity or a
        constant) is counted with the term's completion, so only on the accepted tree."""
        free = [q for q in self.unit if q not in used and q not in self.dead and q not in self.outs]
        old = [(q, a) for q in free for a in MATCH if uscale(self.unit[q], a) == res]
        new = [(k, a) for k in self.kinds for a in MATCH if uscale(k, a) == res]
        if not old:
            self.unit_stats["rescue"] += 1
        if old and (not new or self.r() < self.W["complete_match"]):
            q, a = old[int(self.rng.integers(len(old)))]
            self.unit_stats["matched an existing quantity"] += 1
        elif new:
            k, a = new[int(self.rng.integers(len(new)))]
            q = self.newq(k)
            self.unit_stats["matched a new quantity of a setting kind"] += 1
        else:
            if self.scale_budget > 0:
                self.scale_budget -= 1
                self.unit_stats["declared scale"] += 1
                return self.fitted()
            raise UnitsUnbound(res)
        facs.append((("q", q), Fr(a)))
        self.count[q] += 1
        return None

    def pair_copy(self, t, sign):
        qs = [b[1] for b, _ in t[3] if b[0] == "q" and b[1] not in self.dead]
        if not qs:
            return None
        swap = {q for q in qs if self.r() < self.W["pair_swap"]} or {qs[int(self.rng.integers(len(qs)))]}
        new = {q: self.newq(self.unit[q], self.role[q]) for q in swap}
        for q in new.values():
            self.count[q] += 1
        return ("T", sign, t[2], rename(t[3], new))

    def amplitude(self, U):
        """An amplitude or initial value of unit U: a new quantity, or 1 for a dimensionless output (unit_amp)."""
        if U == Z and self.r() < self.W["unit_amp"]:
            return None
        return self.use(self.newq(U))

    # ---------------------------------------------------------------- relations
    def balance(self, U, out, role, force=None):
        """Sum of terms = 0. force: a quantity that must appear (Differentiate's variable)."""
        excl = {out} | ({force} if force is not None else set())
        width = self.W["root_extra_terms" if self.at_root else "extra_terms"]
        pre_f = [(("q", force), Fr(1))] if force is not None else []
        if role == "collected":                                # q^a (1 + S) = rest  (conic, ...)
            a = Fr(self.cat(self.W["target_exp"]))
            Ua = uscale(U, a)
            self.count[out] += 2
            t1 = ("T", 1, None, [(("q", out), a)])
            t2 = self.term(Ua, excl, 1, min_free=1, coef_ok=False, pre=[(("q", out), a)])
            self.count[out] -= 1                               # term() counted the pre factor once more
            rest = [self.term(Ua, excl, -1, min_free=1, pre=pre_f if i == 0 else ())
                    for i in range(1 + self.pois(width / 2))]
            return self.project(("BAL", ("q", out), role, [t1, t2] + rest))
        p = Fr(self.cat(self.W["subject_exp"]))
        if role == "inside":                                   # s^p = q^a F + ...  (v^2 = u^2 + 2as for s)
            s = self.newq(self.fresh_unit())
            excl.add(s)
            self.count[s] += 1
            subj = ("T", -1, None, [(("q", s), p)])
            Ut = uscale(self.unit[s], p)
            first = self.term(Ut, excl, 1, pre=[(("q", out), Fr(self.cat(self.W["target_exp"])))] + pre_f)
        else:
            self.count[out] += 1
            subj = ("T", -1, None, [(("q", out), p)])
            Ut = uscale(U, p)
            first = self.rhs(Ut, U, p, excl, None, pre_f)
        terms = [subj, first]
        Us = self.unit[s] if role == "inside" else U               # like terms are like the subject (s or out)
        for _ in range(self.pois(width)):
            terms.append(self.rhs(Ut, Us, p, excl, terms[-1], ()))
        return self.project(("BAL", ("q", out), role, two_signs(terms)))

    def project(self, node):
        """The draw's angle premise, if still pending, placed in this balance: one of its terms other than the subject
        (uniformly) takes a projection factor f(theta), f by angle_fns, theta a new dimensionless angle input that is
        never eliminated. With probability approx the relation then takes the small-angle step (an APPROX node; its
        order is settled after composition, see settle)."""
        if not self.angle_pending:
            return node
        self.angle_pending = False
        _, out, role, terms = node
        if len(terms) < 2:                                     # balance() builds the subject and at least one term
            raise AssertionError(f"an angle premise needs a balance term other than the subject; got {len(terms)} term")
        th = self.newq(Z, role="angle")
        self.count[th] += 1
        self.dead.add(th)
        fn = self.cat(self.W["angle_fns"])
        i = 1 + int(self.rng.integers(len(terms) - 1))
        self.bits += np.log2(len(terms) - 1)
        T = terms[i]
        atom = (("f", fn, 1, ("T", 1, None, [(("q", th), Fr(1))])), Fr(1))
        terms = terms[:i] + [("T", T[1], T[2], T[3] + [atom])] + terms[i + 1:]
        node = ("BAL", out, role, terms)
        self.approx_stats["angle premise"] += 1
        if not self.flip(self.W["approx"]):
            return node
        self.approx_stats["step"] += 1
        info = {"angle": ("q", th), "fn": fn, "term": i, "bound": float(self.W["angle_bound"]),
                "rtol": float(self.W["approx_rtol"]), "order": A.ORDERS[0]}
        return ("APPROX", out, role, node, info)

    def rhs(self, Ut, U, p, excl, prev, pre):
        sign = -1 if self.r() < self.W["term_minus"] else 1
        u = self.r()
        if not pre and u < self.W["like"]:                     # a like quantity to the subject's power
            return ("T", sign, None, [(self.use(self.newq(U)), p)])
        if not pre and prev is not None and u < self.W["like"] + self.W["pair"]:
            c = self.pair_copy(prev, -prev[1] if self.r() < self.W["pair_minus"] else prev[1])
            if c is not None:
                return c
        return self.term(Ut, excl, sign, min_free=1, pre=pre)

    def scale(self, U, excl):
        """A scale or offset of unit U: a term (for a dimensionless U it may be the number 1)."""
        t = self.term(U, excl, coef_ok=U == Z)
        return t if (t[3] or t[2]) else None

    # ---------------------------------------------------------------- order-1 rate laws
    def snapshot(self):
        return (dict(self.unit), dict(self.count), dict(self.role), set(self.dead), set(self.outs), dict(self.rate_of),
                collections.Counter(self.violations), self.bits, collections.Counter(self.unit_stats))

    def restore(self, s):
        self.unit, self.count, self.role, self.dead, self.outs = dict(s[0]), dict(s[1]), dict(s[2]), set(s[3]), set(s[4])
        self.rate_of, self.violations, self.bits = dict(s[5]), collections.Counter(s[6]), s[7]
        self.unit_stats = collections.Counter(s[8])

    def rate1(self, U, out, role, force=None):
        """An order-1 rate law solved by the declared solver. A relation the solver cannot solve for the slot's quantity
        is redrawn with the slot, the order and the role fixed: the prior is conditioned on
        solvability, and the redraws are counted."""
        root, self.at_root = self.at_root, False               # rate laws use the non-root width tables
        try:
            while True:
                snap, budget = self.snapshot(), self.scale_budget
                try:
                    node = self._rate1(U, out, role, force)
                    ex_r1(node)                                  # raises if unsolvable or not isolable for the role
                    self.solved[f"order 1, {role}"] += 1
                    return node
                except (Unsolvable, X.NotIsolable, ZeroDivisionError) as e:
                    self.restore(snap)
                    self.scale_budget = budget
                    if isinstance(e, NoUnitCompletion):
                        self.unit_tries["rate law redrawn"] += 1
                    else:
                        self.redraws[f"order 1, {role}: {e}"[:80]] += 1
        finally:
            self.at_root = root

    def rate_term(self, Us, Ur, Uy, Ut, p, excl, prev, pre):
        """(state exponent a, time exponent b, coefficient term) of one right-hand term."""
        u = self.r()
        if not pre and u < self.W["like"]:                     # an inflow: a like quantity with the rate's unit, to the power p
            sign = -1 if self.r() < self.W["term_minus"] else 1
            return Fr(0), Fr(0), ("T", sign, None, [(self.use(self.newq(Ur)), p)])
        if not pre and prev is not None and u < self.W["like"] + self.W["pair"]:
            c = self.pair_copy(prev[2], -prev[2][1] if self.r() < self.W["pair_minus"] else prev[2][1])
            if c is not None:                                  # a parallel channel: same dependence, parameters swapped
                return prev[0], prev[1], c
        a = self.exponent(self.W["factor_exp"]) if self.r() < self.W["p_state"] else Fr(0)
        b = self.exponent(self.W["factor_exp"]) if self.r() < self.W["p_time"] else Fr(0)
        if not isinstance(a, Fr) or not isinstance(b, Fr):
            raise Unsolvable("variable exponent on the state or the time")
        sign = (-1 if self.r() < self.W["p_restore"] else 1) if a else (-1 if self.r() < self.W["term_minus"] else 1)
        U = uadd(uadd(Us, uscale(Uy, a), -1), uscale(Ut, b), -1)
        return a, b, self.term(U, excl, sign, min_free=0 if (a or b) else 1, pre=pre)

    def _rate1(self, U, out, role, force):
        if role == "dependent":
            y, t = out, (force if force is not None else self.newq(self.fresh_unit(), "indep"))
        elif role == "independent":
            t, y = out, self.newq(self.fresh_unit())
            self.role[t] = "indep"
        else:                                                  # parameter: out is a factor of the first term
            y, t = self.newq(self.fresh_unit()), (force if force is not None else self.newq(self.fresh_unit(), "indep"))
        self.count[y] += 1
        self.count[t] += 1
        Uy, Ut = self.unit[y], self.unit[t]
        p = Fr(self.cat(self.W["subject_exp"]))
        Ur = uadd(Uy, Ut, -1)                                  # the rate's unit
        Us = uscale(Ur, p)
        excl = {y, t} | ({out} if role == "parameter" else set())
        r = self.scale(Uy, excl) if self.r() < self.W["p_ref"] else None
        terms = []
        for i in range(1 + self.pois(self.W["extra_terms"])):
            pre = [(("q", out), Fr(1))] if role == "parameter" and i == 0 else []
            terms.append(self.rate_term(Us, Ur, Uy, Ut, p, excl, terms[-1] if terms else None, pre))
        d = {"y": ("q", y), "t": ("q", t), "p": p, "r": r, "terms": terms,
             "param": ("q", out) if role == "parameter" else None,
             "regime": self.cat(self.W["regime"]), "tanh": self.r() < self.W["p_tanh"]}
        py, pt = plans(d)                                      # raises Unsolvable outside the integral table
        if any(pl.get("open") and pl["sq"] == 0 for pl in (py, pt)):
            raise Unsolvable("a double root the terms do not make")   # c0 = c1^2 / (4 c2) would hold only by chance
        d["phase"] = py["name"] in PHASE and not (role == "independent" and py["name"] in BRANCHED)
        if d["phase"]:                                         # the constant is a phase inside a periodic/hyperbolic function
            d["y0"] = None if self.r() < self.W["y0_zero"] else self.use(self.newq(Z))
        else:                                                  # ... else an initial value (in a bounded domain: not 0)
            zero = zero_ok(py, r is None) and py["name"] not in ("asin", "acosh")
            d["y0"] = None if (self.r() < self.W["y0_zero"] and zero) else self.use(self.newq(Uy))
        d["t0"] = None if (self.r() < self.W["t0_zero"] and zero_ok(pt, True)) else self.use(self.newq(Ut, "indep"))
        return ("R1", ("q", out), role, d)

    # ---------------------------------------------------------------- order-2 laws
    def rate2(self, U, out, role, force=None):
        """An order-2 (force) law solved by characteristic roots; redrawn with slot, order and role fixed."""
        root, self.at_root = self.at_root, False
        try:
            while True:
                snap, budget = self.snapshot(), self.scale_budget
                try:
                    node = self._rate2(U, out, role, force)
                    ex_r2(node)
                    self.solved[f"order 2, {role}"] += 1
                    return node
                except (Unsolvable, X.NotIsolable, ZeroDivisionError) as e:
                    self.restore(snap)
                    self.scale_budget = budget
                    if isinstance(e, NoUnitCompletion):
                        self.unit_tries["rate law redrawn"] += 1
                    else:
                        self.redraws[f"order 2, {role}: {e}"[:80]] += 1
        finally:
            self.at_root = root

    def force_term(self, Us, Uy, Uv, Ut, excl, prev, pre):
        """(dependence: u | v | src, exponent a, time exponent b, coefficient term) of one term of a force law."""
        u = self.r()
        if not pre and u < self.W["like"]:                     # a like term: an applied source with the subject's unit
            sign = -1 if self.r() < self.W["term_minus"] else 1
            return "src", Fr(0), Fr(0), ("T", sign, None, [(self.use(self.newq(Us)), Fr(1))])
        if not pre and prev is not None and u < self.W["like"] + self.W["pair"]:
            c = self.pair_copy(prev[3], -prev[3][1] if self.r() < self.W["pair_minus"] else prev[3][1])
            if c is not None:
                return prev[0], prev[1], prev[2], c
        dep = ("v" if self.r() < self.W["p_velocity"] else "u") if self.r() < self.W["p_state"] else "src"
        a = self.exponent(self.W["factor_exp"]) if dep != "src" else Fr(0)
        b = self.exponent(self.W["factor_exp"]) if self.r() < self.W["p_time"] else Fr(0)
        if not isinstance(a, Fr) or not isinstance(b, Fr):
            raise Unsolvable("variable exponent on the state or the time")
        sign = (-1 if self.r() < self.W["p_restore"] else 1) if dep != "src" else (-1 if self.r() < self.W["term_minus"] else 1)
        Ud = {"u": Uy, "v": Uv, "src": Z}[dep]
        U = uadd(uadd(Us, uscale(Ud, a), -1), uscale(Ut, b), -1)
        return dep, a, b, self.term(U, excl, sign, min_free=0 if (dep != "src" or b) else 1, pre=pre)

    def _rate2(self, U, out, role, force):
        if role == "dependent":
            y, t = out, (force if force is not None else self.newq(self.fresh_unit(), "indep"))
        elif role == "independent":
            t, y = out, self.newq(self.fresh_unit())
            self.role[t] = "indep"
        else:
            y, t = self.newq(self.fresh_unit()), (force if force is not None else self.newq(self.fresh_unit(), "indep"))
        self.count[y] += 1
        self.count[t] += 1
        Uy, Ut = self.unit[y], self.unit[t]
        Uv = uadd(Uy, Ut, -1)
        Us = uadd(Uv, Ut, -1)                                  # the second rate's unit
        excl = {y, t} | ({out} if role == "parameter" else set())
        r = self.scale(Uy, excl) if self.r() < self.W["p_ref"] else None
        terms = []
        for i in range(1 + self.pois(self.W["extra_terms"])):
            pre = [(("q", out), Fr(1))] if role == "parameter" and i == 0 else []
            terms.append(self.force_term(Us, Uy, Uv, Ut, excl, terms[-1] if terms else None, pre))
        d = {"y": ("q", y), "t": ("q", t), "r": r, "terms": terms, "param": ("q", out) if role == "parameter" else None,
             "regime": self.cat(self.W["regime"]), "form": self.cat(self.W["sup_form"])}
        pl = plan2(d)
        if pl["open"]:                                         # the drawn regime is read only where the terms leave the
            d["regime"] = CASE_OF.get(discriminant_sign(pl["G"]), d["regime"])   # case open once they are collected
        case, form = plan2(d)["case"], d["form"]
        if case == "double":                                   # a double root holds by construction, not by chance
            d["terms"] = critical(d["terms"], d["param"])
        need_B = case in ("free", "double", "drag", "real") or (case in ("osc", "damped") and form == "cos+sin") or \
            (case == "hyp" and form in ("cos+sin", "phase"))
        if case in ("free", "drag"):                           # an additive initial position, zero where allowed
            d["A"] = None if self.r() < self.W["y0_zero"] else self.use(self.newq(Uy))
        else:
            d["A"] = self.amplitude(Uy)
        d["B"] = self.amplitude(Uv if case in ("free", "double") else Uy) if need_B else None
        d["phi"] = self.use(self.newq(Z)) if case in ("osc", "damped") and form == "phase" else None
        return ("R2", ("q", out), role, d)

    # ---------------------------------------------------------------- rates as factors
    def rate_factor(self, used):
        """A new factor that is the rate of a quantity x with respect to an independent quantity s: d x / d s."""
        x = self.pick(used)
        ind = [q for q in self.live(used | {x}) if self.role[q] == "indep"]
        w = np.array([self.count[q] for q in ind] + [self.W["theta_q"]], float)
        i = int(self.rng.choice(len(w), p=w / w.sum()))
        s_ = ind[i] if i < len(ind) else self.newq(self.fresh_unit(), "indep")
        q = self.newq(uadd(self.unit[x], self.unit[s_], -1))
        self.rate_of[q] = (x, s_)
        return q

    def rate_law(self, q, kind):
        """Eliminate a rate quantity q = dx/ds: differentiate x's law, drawn with s forced in.
        x is eliminated by the same law, so x and dx/ds keep one meaning. None: not eliminable (x's law lacks s)."""
        x, s_ = self.rate_of[q]
        if self.apart[q] & (self.reach(x) | self.reach(s_)) or s_ in self.apart[x]:
            self.redraws[f"rate kept: {TIED}"] += 1            # it stays an input: its law would tie a constant
            return None
        if s_ in self.dead and (s_ not in self.law_of or q in quantities(self.law_of[s_])):
            return None                                        # s's own law contains this rate: a cycle
        if x in self.dead:
            L = self.law_of.get(x)
            rel = L[1] if L is not None and L[0] == "SUB" else L
            if rel is None or s_ not in quantities(rel) or q in quantities(L):
                return None                                    # x's law lacks s, or contains this rate (a cycle)
            held = [c for c in quantities(rel) if c not in (x, s_)]
            if any(s_ in self.reach(c) for c in held):         # x's law is not one with constants along s
                self.redraws[f"rate kept: {TIED}"] += 1
                return None
            self.keep_apart(held, {s_})
            self.below[q] = [x, s_]
            self.keep_apart([x, s_], self.apart[q])
            self.dead.add(q)
            return [(q, ("DIFF", ("q", q), ("q", s_), rel))]
        if x in self.outs:
            return None
        self.dead.update({q, x})
        self.below[q] = [x, s_]
        self.keep_apart([x, s_], self.apart[q])
        kx = "indep" if self.role[x] == "indep" else "ratio" if self.unit[x] == Z else "param"
        L = self.law(kx, x, force=s_)
        self.law_of[x] = L
        rel = L[1] if L[0] == "SUB" else L
        return [(x, L), (q, ("DIFF", ("q", q), ("q", s_), rel))]

    # ---------------------------------------------------------------- laws and elimination
    def law(self, kind, out, force=None):
        self.outs.add(out)
        U = self.unit[out]
        v0 = collections.Counter(self.violations)
        k = "param" if kind == "arg" and self.relax("C3") else kind      # C3: an arg slot may take any order
        order = self.cat(self.W["order"][k])
        self.at_root = kind == "root"
        budget, self.scale_budget = self.scale_budget, self.W["scales"]      # binding units: scales per relation
        if order == 0:
            role, draw = self.cat(self.W["role_balance"]) if force is None else "subject", self.balance
        else:
            role, draw = self.cat(self.W["role_rate"]) if force is None else "dependent", self.rate1 if order == 1 else self.rate2
        node = self.untied(lambda: draw(U, out, role, force=force), out, f"order {order}, {role}")
        self.settle_constants(node, out, force)
        self.at_root = False
        self.scale_budget = budget
        self.tau_of[id(node)] = self.eps
        self.viol_of[id(node)] = dict(self.violations - v0)
        return self.substitute(node, out, kind, ex(node))

    # What a solution holds constant. An order-1 or order-2 law is integrated along its variable t with everything but t
    # and the state y constant, and dx/ds is taken with everything but s constant in x's relation. So no law drawn below
    # such a constant may bring the variable (or the state) back; and where the law is solved for a constant,
    # k = ln(y0 / y) / t, no law may give the state by the variable or the variable by the state: with y = a t^2 the
    # constant k would depend on t. ``apart`` keeps, for each quantity, what it must not
    # depend on; the relation drawn for it must not hold any of that, and passes it on to its own quantities.
    def reach(self, q):
        """q and every quantity that the relations drawn so far make it depend on."""
        out, stack = set(), [q]
        while stack:
            q = stack.pop()
            if q not in out:
                out.add(q)
                stack.extend(self.below.get(q, ()))
        return out

    def keep_apart(self, qs, own):
        """The quantities qs, and all they depend on, must not depend on the quantities own."""
        if own:
            for q in qs:
                for p in self.reach(q):
                    self.apart[p] |= own

    def ties(self, node, out):
        """Whether the relation drawn for out makes a constant depend on the variable it is constant along: it holds a
        quantity that out must not depend on, or a term of a rate law names the law's own variable or state (only a
        variable exponent can: the terms are drawn without them)."""
        if self.apart[out] & set(quantities(node)):
            return True
        if node[0] not in ("R1", "R2"):
            return False
        d = node[3]
        return bool(({d["y"][1], d["t"][1]} - {out}) & set(quantities([d["r"], [term[-1] for term in d["terms"]]])))

    def untied(self, draw, out, slot):
        """The relation drawn for out, drawn again while it ties a constant to its law's variable (ties): the slot, the
        order and the role stay, as where a rate law has no solution (rate1). Counted in redraws. Refused by name
        (TiedConstant) after TIE_TRIES attempts."""
        for _ in range(TIE_TRIES):
            snap, scales, angle = self.snapshot(), self.scale_budget, (self.angle_pending, self.approx_stats.copy())
            node = draw()
            if not self.ties(node, out):
                return node
            self.restore(snap)
            self.scale_budget, (self.angle_pending, self.approx_stats) = scales, angle
            self.redraws[f"{slot}: {TIED}"] += 1
        raise TiedConstant(f"q{out}: every relation drawn depends on what it must be constant along")

    def settle_constants(self, node, out, force=None):
        """Record the relation accepted for out: what it holds, and what its quantities must not depend on. force: the
        quantity it will be differentiated by."""
        held = [q for q in quantities(node) if q != out]
        self.below[out] = held
        self.keep_apart(held, self.apart[out])
        own = {node[3]["y"][1], node[3]["t"][1]} - {out} if node[0] in ("R1", "R2") else set() if force is None else {force}
        for q in held:                                         # a law solved for a parameter holds both: y apart from t,
            self.keep_apart([q], own - {q})                    # and t from y, or the parameter would depend on them

    def substitute(self, node, out, kind, e, only=None):
        """Substitute: each quantity of the relation node (executed: e) other than out may be eliminated by a law of
        its own, drawn by slot kind. only: if given, the quantities that may be eliminated (all others are kept)."""
        inside = X.in_arguments(e) | X.in_roots(e)
        subs = []
        for q in quantities(node):
            if q == out or q in self.dead or q in self.outs or (only is not None and q not in only):
                continue
            kq = "arg" if (kind == "arg" or q in inside) else "indep" if self.role[q] == "indep" else \
                "ratio" if self.unit[q] == Z else "param"
            u, p = self.r(), self.W["p_sub"][kq]
            pa = self.W["p_arb"] if kq == "param" else 0.0
            self.bits += -np.log2(p if u < p else pa if u < p + pa else 1 - p - pa)
            if u < p:
                if q in self.rate_of:
                    sub = self.rate_law(q, kq)
                    if sub:
                        subs.extend(sub)
                    continue
                self.dead.add(q)
                L = self.law(kq, q)
                self.law_of[q] = L
                subs.append((q, L))
            elif kq == "param" and u < p + self.W["p_arb"]:
                self.dead.add(q)
                subs.append((q, self.factorise(q)))
        return ("SUB", node, subs) if subs else node

    def factorise(self, q):
        """q = M * phi, phi a dimensionless intermediate eliminated by a draw of the arbitrary component (Buckingham):
        a law at tau ~ Beta(tau_beta), as every arbitrary draw."""
        self.outs.add(q)
        phi = self.newq(Z)
        self.count[phi] += 1
        self.count[q] += 1
        budget, self.scale_budget = self.scale_budget, self.W["scales"]

        def product():
            M = self.term(self.unit[q], {q, phi}, coef_ok=False)
            return ("BAL", ("q", q), "factorise",
                    [("T", -1, None, [(("q", q), Fr(1))]), ("T", 1, M[2], M[3] + [(("q", phi), Fr(1))])])
        node = self.untied(product, q, "factorise")
        self.scale_budget = budget
        self.settle_constants(node, q)
        self.dead.add(phi)
        eps, self.eps = self.eps, float(self.rng.beta(*self.W["tau_beta"]))
        sub = self.law("ratio", phi)
        self.eps = eps
        return ("SUB", node, [(phi, sub)])

    def draw(self):
        if self.W["angle"] and self.flip(self.W["angle"]):     # no random number while the premise is off
            self.angle_pending = True
        y = self.newq(self.fresh_unit())
        law = self.law("root", y)
        if self.angle_pending:                                 # drawn, but the derivation holds no balance to take it
            self.angle_pending = False
            self.approx_stats["angle premise drawn, not placed"] += 1
        return law, y


# ---------------------------------------------------------------- structure helpers
def quantities(n, out=None):
    out = [] if out is None else out
    if isinstance(n, tuple) and len(n) == 2 and n[0] == "q":
        if n[1] not in out:
            out.append(n[1])
        return out
    if isinstance(n, (tuple, list)):
        for x in n:
            quantities(x, out)
    elif isinstance(n, dict):
        for x in n.values():
            quantities(x, out)
    return out


def rename(x, m):
    if isinstance(x, tuple) and x and x[0] == "q":
        return ("q", m.get(x[1], x[1]))
    if isinstance(x, tuple):
        return tuple(rename(y, m) for y in x)
    if isinstance(x, list):
        return [rename(y, m) for y in x]
    return x


# ---------------------------------------------------------------- execution (deterministic, exact, no sympy)
def num(c):
    if c[1] == "fit":
        return X.number(float(c[2]))
    if c[1] == "exact":
        return X.number(Fr(c[2]))
    q, a = c[2]
    return X.number(Fr(q)) * X.power(X.PI, Fr(a))


def opt(x, default):
    return ex(x) if x is not None else default


def ex(n):
    k = n[0]
    if k == "q":
        return X.Q(n[1])
    if k == "NET":                                             # a network's readout, solved when it was drawn
        return n[3]["readout"]
    if k == "T":
        e = X.number(n[1]) * (num(n[2]) if n[2] else 1)
        for b, a in n[3]:
            base = X.Q(b[1]) if b[0] == "q" else X.F(b[1], b[2] * ex(b[3]))
            e = e * X.power(base, X.Q(a[1]) if isinstance(a, tuple) else Fr(a))
        return e
    if k == "BAL":
        return X.isolate(X.add(*[ex(t) for t in n[3]]), 0, n[1][1])
    if k == "APPROX":
        return ex(A.produce(n))
    if k == "R1":
        return ex_r1(n)
    if k == "R2":
        return ex_r2(n)
    if k == "DIFF":
        return X.diff(ex(n[3]), n[2][1])
    return execute(n)


def shape(name, z, p=None):
    if name == "power":
        return X.power(z, p)
    return X.F(name, z)


# ---------------------------------------------------------------- the declared solver, order 1
class UnitsUnbound(Exception):
    """Binding units: a term's leftover unit has no completion; the term is drawn again (Gen.term)."""


class Unsolvable(ValueError):
    pass


class NoUnitCompletion(Unsolvable):
    """Binding units: a term found no completion in term_tries tries. Raised as an unsolvable relation, so a rate
    law's retry catches it, and otherwise the catalog redraws the draw (cause `generator refused NoUnitCompletion`)."""


class TiedConstant(Unsolvable):
    """A quantity that a solution holds constant found no relation free of the variable it is constant along."""


class ZeroRate(Unsolvable):
    """A rate law whose rate is identically 0 once the draw's solutions are substituted: its terms name one quantity
    twice with opposite signs (a two-term balance -qa + qb = 0 makes qa and qb one quantity), so the law states no
    mechanism. The same for an order-2 law whose restoring or damping terms cancel (_zero_rate). The draw is refused."""


class EmptyPremise(Unsolvable):
    """A law whose sign premises (premises()) are real at some of the region test's points but hold together at none
    (premise_region): the law as written makes no claim anywhere the draw is evaluated. The draw is refused."""


class NoPhase(Unsolvable):
    """An order-2 law in the phase form whose sign reading makes it an oscillation, A cos(w t + phi), while its draw
    drew no phase: the law was drawn in a case that has none (hyperbolic, two exponentials). Only the flip test meets
    it (premises(): the restoring coefficient's sign reversed), where it means no law under the other sign."""


class CyclicElimination(RecursionError):
    """Eliminating the intermediates did not finish in 100 rounds (a law that refers to itself through others)."""


# The generator's deliberate refusals of a draw: the catalog redraws them as "generator refused <name>". Any other
# exception that escapes sample() is unexpected, redrawn as "generator error <name>" and counted apart.
REFUSED = (Unsolvable, X.NotIsolable, X.ExpressionTooLarge, X.NumberTooLarge, CyclicElimination,
           ZeroDivisionError)   # a division by an exact zero while solving: unsolvable, as in Gen.rate1/rate2


PHASE = {"atan", "asin", "asinh", "acosh", "atanh"}     # outer functions whose integration constant is written as a phase
BRANCHED = {"atan", "asin", "acosh"}   # ... that invert a function that is not one-to-one (tan, sin periodic; cosh even)


def phase_start(d):
    """Whether an order-1 law's integration constant is a phase (else an initial value y0 at t0), as drawn with the law
    (d["phase"]); a law without the key, one built by hand, takes a phase where its outer function is in PHASE.

    A law solved for its time t never takes a phase for a BRANCHED outer function: t = (outer(u) - phase) / k inverts
    the periodic or even function on its principal branch only, so a phase off that branch puts the start, the
    solution's value at t0, on another branch than the formula's (atan(tan(phase)) = phase - m pi). With an initial
    value, t = t0 + (outer(u) - outer(u0)) / k, which is on the start's own branch by construction."""
    if "phase" in d:
        return d["phase"]
    return plans(d)[0]["name"] in PHASE


def refuse_cancelled(groups):
    """Refuse a rate law one of whose groups of terms (equal dependence on the state and the time) has coefficients that
    cancel: the solver would take it for a law that has the group, and read a sign or divide by a rate that is 0."""
    for Ts in groups.values():
        if len(Ts) > 1 and X.add(*[ex(T) for T in Ts]) == X.ZERO:
            raise Unsolvable("terms of equal exponents cancel")


def _groups(d):
    """Combine equal (state, time) exponents and separate the variables: f(u) and g(t) as
    {exponent: coefficient terms}, the coefficients on one side and None (= 1) on the other."""
    keys, yt = {}, {d["y"][1], d["t"][1]}
    for a, b, T in d["terms"]:
        if yt & set(quantities(T)):                            # a coefficient that varies with y or t (a C4 exponent)
            raise Unsolvable("a coefficient depends on the state or the time")
        keys.setdefault((a, b), []).append(T)
    refuse_cancelled(keys)                                     # y t - y t
    As, Bs = {a for a, _ in keys}, {b for _, b in keys}
    if len(Bs) == 1:
        (b,) = Bs
        return {a: Ts for (a, _), Ts in keys.items()}, {b: None}
    if len(As) == 1:
        (a,) = As
        return {a: None}, {b: Ts for (_, b), Ts in keys.items()}
    raise Unsolvable("not separable")


def _term_sign(Ts):
    """The sign that all terms of a combined coefficient are written with, 0 where they are written with both."""
    s = {T[1] for T in Ts}
    return s.pop() if len(s) == 1 else 0


def _sign(Ts):
    """_term_sign as a decision of the law being built: premises() records each call and reverses one at a time, so a law
    asks each of its signs once."""
    if Ts is None:
        return 1
    s = _term_sign(Ts)
    if s and ASSUME["on"]:                                     # premises(): record the decision, reverse one
        j = len(ASSUME["calls"])
        ASSUME["on"] = False
        try:
            ASSUME["calls"].append((ASSUME["law"], Ts, s, _coef(Ts)))
        finally:
            ASSUME["on"] = True
        if j == ASSUME["flip"]:
            ASSUME["hit"] = True
            return -s
    return s


def _coef(Ts):
    return X.ONE if Ts is None else X.add(*[ex(T) for T in Ts])


def integral(P, m, regime, tanh):
    """_integral's plan, with zero_obstacle: is 0 an obstacle of the rate side P (a fractional power, or a lowest power
    other than 0: a pole or a root there), as the replay's integration reads it (paths.Side.zero)?"""
    pl = _integral(P, m, regime, tanh)
    pl["zero_obstacle"] = min(P) != 0 or any(Fr(k).denominator != 1 for k in P)
    return pl


def _integral(P, m, regime, tanh):
    """The integral table for the integrand (sum_k c_k v^k)^m: the row and the outer function's name
    (pow with exponent e, log, atan, asin, asinh, acosh, atanh, ratio = a Moebius-invertible log, sum = termwise)."""
    keys, m = sorted(P), Fr(m)
    sg = {k: _sign(P[k]) for k in keys}
    frac = m.denominator != 1
    if len(keys) == 1:                                         # a monomial c v^a
        a = keys[0]
        e = a * m + 1
        flip = frac and sg[a] < 1                              # a root of c v with c < 0: write |c| (-v)
        if flip and (a != 1 or sg[a] == 0):
            raise Unsolvable("fractional power of a negative monomial")
        return {"row": "mono", "a": a, "e": e, "flip": flip, "name": "log" if e == 0 else "pow", "sg": sg[a]}
    if m == 1:
        return {"row": "sum", "keys": keys, "name": "sum"}
    if keys == [0, 1]:                                         # affine: a shifted monomial
        e = m + 1
        flip = frac and sg[1] < 1
        if flip and sg[1] == 0:
            raise Unsolvable("fractional power of an affine form of unknown sign")
        return {"row": "affine", "e": e, "flip": flip, "name": "log" if e == 0 else "pow"}
    if m == -1 and len(keys) == 2 and 1 in keys:               # Bernoulli c1 v + ck v^k (k = 2: the logistic)
        return {"row": "bern", "k": [k for k in keys if k != 1][0], "name": "log", "sg_low": sg[keys[0]]}
    if m in (-1, Fr(-1, 2)) and 2 in keys and set(keys) <= {0, 1, 2}:
        s2 = sg[2]
        if s2 == 0:
            raise Unsolvable("quadratic coefficient of unknown sign")
        opened = False
        if keys == [0, 2] and sg[0] != 0:
            sq = sg[0] * s2                                    # the sign of q = K/c2 follows from the terms' signs
        elif keys == [1, 2]:
            sq = -1                                            # K = -c1^2/(4 c2): two real roots
        elif sg[0] * s2 < 0:                                   # c0 c2 < 0: q = (4 c0 c2 - c1^2) / (4 c2^2) < 0, two
            sq = -1                                            # real roots whatever c1 (the drawn regime is not read)
        else:
            sq = {"complex": 1, "real": -1, "double": 0}[regime]   # the discriminant's sign is open: the regime decides
            opened = True
        if m == -1:
            name = "atan" if sq > 0 else ("atanh" if tanh else "ratio") if sq < 0 else "pow"
        elif s2 > 0:
            name = "asinh" if sq > 0 else "acosh" if sq < 0 else "log"
        elif sq < 0:
            name = "asin"
        else:
            raise Unsolvable("root of a negative quadratic")
        return {"row": "quad", "sq": sq, "name": name, "open": opened}
    raise Unsolvable(f"outside the integral table: {[str(k) for k in keys]} at m = {m}")


def _quad_q(C):
    """q = K/c2 of the quadratic row c2 (w^2 + q) with coefficients C ({0, 1, 2}: c0, c1, c2; c1 may be absent)."""
    c2, c1, c0 = C[2], C.get(1), C.get(0, X.ZERO)
    return (c0 - c1 * c1 / (4 * c2) if c1 is not None else c0) / c2


def plans(d):
    f, g = _groups(d)
    py, pt = integral(f, -1 / d["p"], d["regime"], d["tanh"]), integral(g, 1 / d["p"], d["regime"], d["tanh"])
    py["y_side"] = True
    # the sign of the right-hand side where it is one monomial on each side: the direction of the flow
    py["flow"] = py["sg"] * pt["sg"] if py["row"] == pt["row"] == "mono" else 0
    if Fr(d["p"]).denominator % 2 == 0 and py["flow"] < 0:
        raise Unsolvable("an even root of the rate equal to a negative right-hand side")
    return py, pt


def two_signs(terms):
    """A balance solvable for its subject: where every term has one sign and a positive magnitude, the subject's power
    q^p equals minus a positive sum, which has a real solution only for p = odd / odd (q negative). For any other p
    the first term after the subject takes the other sign. A term with a factor of either sign (a cosine), or an odd
    power, leaves the balance as drawn."""
    p = Fr(terms[0][3][0][1])
    if (p.numerator % 2 and p.denominator % 2) or len({T[1] for T in terms}) != 1:
        return terms
    if all(X.positive(ex(("T", 1) + tuple(T[2:])).n) for T in terms):
        return [terms[0], ("T", -terms[1][1]) + tuple(terms[1][2:])] + list(terms[2:])
    return terms


def zero_ok(pl, plain):
    """May the integration variable start at 0 (y0 = 0 or t0 = 0)? Only where the integral is finite there.
    plain: the variable is exactly 0 at the start (no reference shift)."""
    if not plain:
        return True
    if pl.get("y_side") and pl["zero_obstacle"]:              # a pole, a root or a domain end of the rate at 0: the
        return False                                           # start would sit on it (more than one solution, or none)
    if pl["row"] == "mono":                                     # from 0 only where the flow leaves 0 into the domain
        return pl["name"] == "pow" and pl["e"] > 0 and pl.get("flow", 1) > 0
    if pl["row"] == "bern":                                     # the lower power dominates near 0 and must be a source
        return 1 - pl["k"] > 0 and pl["sg_low"] > 0
    if pl["row"] == "sum":
        return all(k > -1 for k in pl["keys"])
    return True                                                # affine and quadratic rows are shifted or finite at 0


def build(pl, C, m):
    """The integral as A * outer(inner(v)) (or termwise for sum, Moebius roots for ratio), exact, no sympy."""
    row, name, m = pl["row"], pl["name"], Fr(m)
    if row == "mono":
        a, e = pl["a"], pl["e"]
        cm = X.power(-C[a] if pl["flip"] else C[a], m)
        A = cm if e == 0 else cm / X.number(e)
        if pl["flip"]:                                         # (|c| w)^m with w = -v, dv = -dw
            return {"A": -A, "name": name, "e": e, "inner": lambda v: -v}
        return {"A": A, "name": name, "e": e, "inner": lambda v: v}
    if row == "affine":                                        # (c1 (v - rho))^m, rho = -c0/c1
        rho, e = -C[0] / C[1], pl["e"]
        cm = X.power(-C[1] if pl["flip"] else C[1], m)
        A = cm if e == 0 else cm / X.number(e)
        if pl["flip"]:
            return {"A": -A, "name": name, "e": e, "inner": lambda v: rho - v}
        return {"A": A, "name": name, "e": e, "inner": lambda v: v - rho}
    if row == "bern":                                          # z = v^(1-k): dz/((1-k)(c1 z + ck))
        k = pl["k"]
        c1, ck = C[1], C[k]
        return {"A": X.power(X.number(1 - k) * c1, -1), "name": "log", "e": 0, "bern": k,
                "inner": lambda v: c1 * X.power(v, 1 - k) + ck}
    if row == "quad":                                          # c2 (w^2 + q), w = v - rho, q = K/c2 (completed square)
        c2, c1 = C[2], C.get(1)
        rho = -c1 / (2 * c2) if c1 is not None else X.ZERO
        q = _quad_q(C)
        if m == -1:
            if name == "atan":                                 # (1/c2) q^(-1/2) atan(w q^(-1/2))
                iq = X.power(q, Fr(-1, 2))
                return {"A": iq / c2, "name": "atan", "inner": lambda v: (v - rho) * iq}
            if name == "pow":                                  # double root: -1/(c2 w)
                return {"A": -1 / c2, "name": "pow", "e": Fr(-1), "inner": lambda v: v - rho}
            s = X.power(-q, Fr(1, 2))
            if name == "atanh":                                # -(1/(c2 s)) atanh(w/s), |w| < s
                return {"A": -1 / (c2 * s), "name": "atanh", "inner": lambda v: (v - rho) / s}
            return {"A": 1 / (2 * s * c2), "name": "ratio", "roots": (rho + s, rho - s)}   # (1/(2 s c2)) log((w-s)/(w+s))
        if name == "asinh":                                    # m = -1/2: c2^(-1/2) asinh(w q^(-1/2))
            iq = X.power(q, Fr(-1, 2))
            return {"A": X.power(c2, Fr(-1, 2)), "name": "asinh", "inner": lambda v: (v - rho) * iq}
        if name == "log":                                      # double root under the root: c2^(-1/2) log w
            return {"A": X.power(c2, Fr(-1, 2)), "name": "log", "e": 0, "inner": lambda v: v - rho}
        s = X.power(-q, Fr(1, 2))
        if name == "acosh":
            return {"A": X.power(c2, Fr(-1, 2)), "name": "acosh", "inner": lambda v: (v - rho) / s}
        return {"A": X.power(-c2, Fr(-1, 2)), "name": "asin", "inner": lambda v: (v - rho) / s}
    if row == "sum":                                           # termwise, not invertible unless one term
        return {"name": "sum", "A": X.ONE, "G": lambda v: X.add(*[
            C[k] * (_log_abs(v) if k == -1 else X.power(v, k + 1) / X.number(k + 1)) for k in C])}
    raise Unsolvable(row)


def _log_abs(v):
    """log|v|, the integral of 1/v on either side of 0 (log v where v is known positive): a start below 0 integrates
    on its own side."""
    return X.F("log", v if X.positive(v.n) else X.F("abs", v))


def _outer(Gs, v):
    n = Gs["name"]
    if n == "pow":
        return X.power(Gs["inner"](v), Gs["e"])
    if n == "ratio":
        r1, r2 = Gs["roots"]
        return X.F("log", (v - r1) / (v - r2))
    if n == "sum":
        return Gs["G"](v)
    return X.F(n, Gs["inner"](v))


def _delta(Gs, v, c):
    """A (outer(v) - outer(c)), a difference of logs written as the log of a ratio."""
    n, A = Gs["name"], Gs["A"]
    if n == "log":
        return A * X.F("log", Gs["inner"](v) / Gs["inner"](c))
    if n == "ratio":
        r1, r2 = Gs["roots"]
        return A * X.F("log", ((v - r1) / (v - r2)) / ((c - r1) / (c - r2)))
    return A * (_outer(Gs, v) - _outer(Gs, c))


def _solve(Gs, V, R, q, c=None, phase=None, at=None):
    """Solve A (outer(V) - outer(c)) = R, or A (outer(V) - phase) = R, for quantity q (once in V). at: q's value at
    the start (V = c), so an even power is inverted on the branch through the start."""
    n, A = Gs["name"], Gs["A"]
    if n == "sum":
        raise X.NotIsolable("termwise integral")
    if n == "ratio":
        if phase is not None:                                  # a phase drawn for another outer function (an atan
            raise X.NotIsolable("a phase start meets a partial-fraction integral")   # law under a reversed sign)
        r1, r2 = Gs["roots"]
        E = X.F("exp", X.F("log", (c - r1) / (c - r2)) + R / A)   # folds to ((c - r1)/(c - r2)) exp(R/A)
        return X.isolate(V, X.moebius(E, r1, r2), q, at)
    if n == "log":
        return X.isolate(X.F("log", Gs["inner"](V)), X.F("log", Gs["inner"](c)) + R / A, q, at)
    K0 = phase if phase is not None else _outer(Gs, c)
    return X.isolate(_outer(Gs, V), K0 + R / A, q, at)


def ex_r1(n):
    """Execute an order-1 rate law: separate, integrate by the table, isolate the slot's quantity."""
    _, (_, out), role, d = n
    f, g = _groups(d)
    py, pt = plans(d)
    Cy, Ct = {k: _coef(v) for k, v in f.items()}, {k: _coef(v) for k, v in g.items()}
    Gy = build(py, Cy, -1 / d["p"])
    Gt = build(pt, Ct, 1 / d["p"])
    for pl, C in ((py, Cy), (pt, Ct)):
        if pl.get("open"):                                     # a drawn regime: the formula is its case's (q > 0 or < 0)
            _regime_premise(X.number(pl["sq"]) * _quad_q(C))
    Y, T = ex(d["y"]), ex(d["t"])
    r = opt(d["r"], X.ZERO)
    U, T0 = Y - r, opt(d["t0"], X.ZERO)
    if phase_start(d):                                         # constant: a phase
        phase, U0 = opt(d["y0"], X.ZERO), None
    else:                                                      # constant: an initial value
        phase, U0 = None, opt(d["y0"], X.ZERO) - r
    if role == "independent":
        dG = Gy["A"] * (_outer(Gy, U) - phase) if phase is not None else _delta(Gy, U, U0)
        return _solve(Gt, T, dG, d["t"][1], c=T0, at=T0)
    sol = _solve(Gy, U, _delta(Gt, T, T0), d["y"][1], c=U0, phase=phase,
                 at=None if phase is not None else opt(d["y0"], X.ZERO))
    if role == "dependent":
        return sol
    return X.isolate(sol, Y, d["param"][1])


# ---------------------------------------------------------------- the declared solver, order 2
def coef_mul(c1, c2, k=Fr(1)):
    """The coefficient c1 * c2 * k of a product of two terms (None for 1; k a positive Fraction): exact and pi factors
    stay exact, a fitted factor makes the product a fitted value."""
    parts = [c for c in (c1, c2) if c is not None]
    if any(c[1] == "fit" for c in parts):
        v = float(k)
        for c in parts:
            v *= float(c[2]) if c[1] != "pi" else float(c[2][0]) * float(np.pi) ** float(c[2][1])
        return ("c", "fit", v)
    q, a = Fr(k), Fr(0)
    for c in parts:
        if c[1] == "exact":
            q *= Fr(c[2])
        else:
            q, a = q * Fr(c[2][0]), a + Fr(c[2][1])
    if a != 0:
        return ("c", "pi", (q, a))
    return None if q == 1 else ("c", "exact", q)


def _written_product(c1, c2, k):
    """coef_mul for a restoring coefficient of a double root, which must equal its share of c1^2 / 4 exactly as the
    law is written: a fitted factor is read as the decimal it is written as (its shortest repr), and the product is
    written as the float whose shortest decimal is that product. Where no float is (more digits than a float keeps,
    or a fitted factor times pi), the law cannot be written critical: Unsolvable, so it is redrawn."""
    parts = [c for c in (c1, c2) if c is not None]
    if not any(c[1] == "fit" for c in parts):
        return coef_mul(c1, c2, k)
    if any(c[1] == "pi" for c in parts):
        raise Unsolvable("a double root with a fitted and a pi coefficient")
    v = Fr(k)
    for c in parts:
        v *= Fr(repr(c[2])) if c[1] == "fit" else Fr(c[2])
    f = float(v)
    if Fr(repr(f)) != v:
        raise Unsolvable("a double root whose restoring coefficient has more digits than a float keeps")
    return ("c", "fit", f)


def critical(terms, param):
    """The force law y'' = Uc (y - r) + Vc y' + S made critically damped: its restoring terms are replaced by
    -(1/4) (sum of the damping terms)^2, expanded term by term, so that c0 = c1^2 / 4 holds identically (c0 = -Uc,
    c1 = -Vc) and the double root's solution (A + B t) exp(-c1 t / 2) solves it. The units agree by construction. A
    law solved for a parameter that sits in a restoring term is not taken (Unsolvable)."""
    vs = [T for dep, a, b, T in terms if dep == "v"]
    if param is not None and any(dep == "u" and param[1] in quantities(T) for dep, a, b, T in terms):
        raise Unsolvable("a double root with the parameter in the restoring force")
    us = []
    for i, Ti in enumerate(vs):
        for j in range(i, len(vs)):
            Tj = vs[j]
            pw = []                                            # (base, exponent) with equal bases merged; a function
            for base, e in list(Ti[3]) + list(Tj[3]):          # factor's base holds lists, so it is compared, not hashed
                k = next((k for k, (b, f) in enumerate(pw) if b == base and not isinstance(f, tuple)), None)
                if k is None or isinstance(e, tuple):          # a variable exponent stays a factor of its own
                    pw.append((base, e))
                else:
                    pw[k] = (base, pw[k][1] + e)
            c = _written_product(Ti[2], Tj[2], Fr(1, 4) if i == j else Fr(1, 2))
            us.append(("u", Fr(1), Fr(0), ("T", -Ti[1] * Tj[1], c, [(base, e) for base, e in pw if e != 0])))
    return us + [t for t in terms if t[0] != "u"]


def _monomial(T):
    """The term T as (rational coefficient, power of pi, {factor: exponent}), a fitted coefficient read as the decimal
    it is written as. Equal factors are merged; a power with a variable exponent is a factor of its own."""
    _, sign, c, facs = T
    k, pi, out = Fr(sign), Fr(0), collections.Counter()
    if c is not None:
        if c[1] == "pi":
            k, pi = k * Fr(c[2][0]), Fr(c[2][1])
        else:
            k *= Fr(repr(c[2])) if c[1] == "fit" else Fr(c[2])
    for b, a in facs:
        base = X.Q(b[1]) if b[0] == "q" else X.F(b[1], b[2] * ex(b[3]))
        if isinstance(a, tuple):
            base, a = X.power(base, X.Q(a[1])), 1
        out[base] += Fr(a)
    return k, pi, out


def _sum_sign(monomials):
    """The sign of a sum of monomials (_monomial) for every positive value of its quantities, read once like terms are
    collected: 1 or -1 where all the terms left have that sign, 0 where none is left, None where it is not known: terms
    of both signs, a term with a factor of open sign (a log, a sine), or powers of pi that cancel to within rounding."""
    like = {}
    for k, pi, facs in monomials:
        key = frozenset((b, a) for b, a in facs.items() if a != 0)
        like.setdefault(key, collections.Counter())[pi] += k
    signs = set()
    for key, by_pi in like.items():
        ks = [(k, pi) for pi, k in by_pi.items() if k != 0]
        if not ks:                                             # the like terms cancel
            continue
        total = ks[0][0] if len(ks) == 1 else sum(float(k) * float(np.pi) ** float(pi) for k, pi in ks)
        if len(ks) > 1 and abs(total) <= 1e-12 * sum(abs(float(k)) * float(np.pi) ** float(pi) for k, pi in ks):
            return None
        if any(_written_sign(X.power(b, a).n) != 1 for b, a in key):
            return None
        signs.add(1 if total > 0 else -1)
    return 0 if not signs else signs.pop() if len(signs) == 1 else None


def discriminant_sign(G):
    """The sign of an order-2 law's discriminant c1^2/4 - c0, for every positive value of its quantities, where its
    terms fix it: 1 (two real roots, a growth), -1 (complex roots, an oscillation), 0 (a double root), None (open: the
    drawn regime decides). c0 = -Uc and c1 = -Vc are the sums of the restoring and the damping terms G (plan2). Their
    written signs can leave it open while the sum, multiplied out and with its like terms collected, has one sign:
    y'' = -(1/q^2) y - (1/q) y' has 1/(4 q^2) - 1/q^2 = -3/(4 q^2). Gen._rate2 asks this once, as it draws the law, and
    keeps the answer as the law's regime, so every later execution, and the checker, reads the same case."""
    U, V = [_monomial(T) for T in G["u"]], [_monomial(T) for T in G.get("v", ())]
    if _sum_sign(U) == 1:                                      # a square is never negative
        return 1
    return _sum_sign(U + [(k1 * k2 / 4, p1 + p2, collections.Counter({b: f1[b] + f2[b] for b in f1.keys() | f2.keys()}))
                          for k1, p1, f1 in V for k2, p2, f2 in V])


CASE_OF = {1: "real", -1: "complex", 0: "double"}              # the regime a discriminant's sign (discriminant_sign) is


def plan2(d, sign=_sign):
    """y'' = Uc (y - r) + Vc y' + S with constant coefficients: the case follows from which terms are present and their
    signs; the regime decides only where the signs leave the discriminant open (open), and is what the collected terms
    fix where they do (discriminant_sign). sign: _sign where the law is built, _term_sign to read the case of a law
    that has been built."""
    yt, G = {d["y"][1], d["t"][1]}, {}
    for dep, a, b, T in d["terms"]:
        if yt & set(quantities(T)):
            raise Unsolvable("a coefficient depends on the state or the time")
        if b != 0:
            raise Unsolvable("a time-dependent coefficient")
        if dep != "src" and a != 1:
            raise Unsolvable("a non-linear force law")
        G.setdefault(dep, []).append(T)
    refuse_cancelled(G)
    if "u" not in G:
        return {"case": "drag" if "v" in G else "free", "G": G, "open": False}
    su = sign(G["u"])
    if "v" not in G:
        opened = su == 0                                       # a restoring term of mixed signs: the regime decides
        su = su or {"complex": -1, "double": -1, "real": 1}[d["regime"]]
        return {"case": "osc" if su < 0 else "hyp", "G": G, "open": opened}
    if su > 0:                                                 # anti-restoring: c0 < 0, two real roots
        return {"case": "real", "G": G, "open": False}
    return {"case": {"complex": "damped", "double": "double", "real": "real"}[d["regime"]], "G": G, "open": True}


RATE_NOT_INVERTED = ("sin", "phase")    # forms of an order-2 solution not solved for a rate of its restoring force


EARLY = "an oscillation's time that can lie before the law's start"


def _written_sign(n, signed=()):
    """The sign that a node's written form fixes for positive quantities: 1 where it is never negative, -1 where it is
    never positive, None where its form leaves it open (a difference, a log, a sine). signed: quantities of open sign.
    Unlike expr.positive it reads a sum whose terms have one sign."""
    k = n[0]
    if k == "n":
        return 1 if n[1] >= 0 else -1
    if k == "pi":
        return 1
    if k == "s":
        return None if n[1] in signed else 1
    if k == "+":
        signs = {_written_sign(t, signed) for t in n[1]}
        return signs.pop() if len(signs) == 1 else None
    if k == "*":
        signs = [_written_sign(f, signed) for f in n[1]]
        return None if None in signs else 1 if signs.count(-1) % 2 == 0 else -1
    if k == "^":
        b = _written_sign(n[1], signed)
        if b == 1:
            return 1
        if n[2][0] != "n" or not isinstance(n[2][1], Fr):
            return None
        a = n[2][1]                                            # an even power, or a root that is real only for a base
        if a.numerator % 2 == 0 or not (a.denominator == 1 or abs(a) == Fr(1, 3)):     # >= 0 (rootn keeps the sign)
            return 1
        return b
    if k == "f" and n[1] in NON_NEGATIVE:
        return 1
    if k == "f" and n[1] in ODD_INCREASING:
        return _written_sign(n[2], signed)
    return None


def _early(case, e, signed=()):
    """Can the time e that an order-2 law of this case (plan2) was solved for lie before the law's start, t = 0, although
    the law takes the value again after it? Only for an oscillation, which takes each value many times: its time is acos
    or asin on the principal branch, the first time from the start on only where it is not negative. In the cos form it
    never is negative; in the sin form asin takes the sign of the displacement from the equilibrium relative to the
    amplitude, so that sign must be known; in the phase form (acos(x) - phi) / w is negative wherever phi > acos(x). The
    other laws solved for their time have no such value: A + B exp(-k t) and A sinh(k t) take each value once, and acosh,
    the later of the two times of A cosh(k t), is never negative. signed: quantities of open sign (_written_sign)."""
    return case == "osc" and _written_sign(e.n, signed) != 1


def ex_r2(n):
    """Execute an order-2 (force) law. Solved for a parameter in its restoring force (the rate that the solution holds
    under a square root, a frequency or a growth rate), only in the cos form: acos or acosh of the point's relative
    displacement is the angle of the first passage from the turning-point start, never negative, so its square gives
    the rate back at every point. In the sin form the inverse (asin, asinh) is odd, and its square loses the sign of a
    negative displacement; in the phase form the passage's branch depends on the phase, which the written inverse
    cannot follow. Both are refused (Unsolvable), so the law is redrawn. Solved for its time, an oscillation is
    refused where its principal time can lie before the start (_early)."""
    _, (_, out), role, d = n
    pl = plan2(d)
    case, G, form = pl["case"], pl["G"], d["form"]
    if role == "parameter" and form in RATE_NOT_INVERTED and any(out in quantities(T) for T in G.get("u", ())):
        raise Unsolvable("a rate in the restoring force solved through an odd inverse or a phase")
    sm = lambda k: X.add(*[ex(x) for x in G[k]]) if k in G else None  # noqa: E731
    Uc, Vc, S = sm("u"), sm("v"), sm("src")
    if pl["open"] and case != "double":                        # a drawn regime: the formula is its case's (the double
        c0, c1 = -Uc, -Vc if Vc is not None else None          # root holds by construction, critical())
        _regime_premise({"osc": c0, "hyp": Uc}[case] if c1 is None else
                        c0 - c1 * c1 / 4 if case == "damped" else c1 * c1 / 4 - c0)
    Y, T = ex(d["y"]), ex(d["t"])
    A = opt(d["A"], X.ZERO if case in ("free", "drag") else X.ONE)
    B = opt(d["B"], X.ONE)
    f = lambda name: (lambda x: X.F(name, x))  # noqa: E731
    exp, cos, sin, cosh, sinh = f("exp"), f("cos"), f("sin"), f("cosh"), f("sinh")

    def osc(f1, f2, arg):                                      # a two-constant solution in the drawn notation
        if form == "cos":
            return A * f1(arg)
        if form == "sin":
            return A * f2(arg)
        if form == "cos+sin":
            return A * f1(arg) + B * f2(arg)
        if f1 is cos:
            if d["phi"] is None:
                raise NoPhase("an oscillation in the phase form, drawn in a case without a phase")
            return A * cos(arg + ex(d["phi"]))
        return A * exp(arg) + B * exp(-arg)                    # hyperbolic "phase" form: two exponentials

    if case == "free":                                         # y'' = S
        e = A + B * T + (S * T * T / 2 if S is not None else X.ZERO)
    elif case == "drag":                                       # y'' = Vc y' + S
        e = A + B * exp(Vc * T) + (-(S / Vc) * T if S is not None else X.ZERO)
    else:
        yeq = opt(d["r"], X.ZERO) - (S / Uc if S is not None else X.ZERO)      # equilibrium: Uc (y - r) + S = 0
        if case == "osc":
            h = osc(cos, sin, X.power(-Uc, Fr(1, 2)) * T)
        elif case == "hyp":
            h = osc(cosh, sinh, X.power(Uc, Fr(1, 2)) * T)
        else:
            c0, c1 = -Uc, -Vc
            decay = exp(-(c1 / 2) * T)
            if case == "damped":
                h = decay * osc(cos, sin, X.power(c0 - c1 * c1 / 4, Fr(1, 2)) * T)
            elif case == "double":
                h = (A + B * T) * decay
            else:
                L = X.power(c1 * c1 / 4 - c0, Fr(1, 2))
                h = decay * (A * exp(L * T) + B * exp(-L * T))
        e = yeq + h
    if role == "dependent":
        return e
    if role == "independent":
        time = X.isolate(e, Y, d["t"][1])
        if _early(case, time):
            raise Unsolvable(EARLY)
        return time
    return X.isolate(e, Y, d["param"][1])


def _resolve(e, memo):
    for _ in range(100):
        pending = X.symbols(e) & set(memo)
        if not pending:
            return e
        for p in sorted(pending):
            e = X.subst(e, p, memo[p])
    raise CyclicElimination("cyclic elimination")


def _zero_rate(node, memo):
    """Is the rate law's right-hand side identically 0 under the solutions memo: does every group of equal (state, time)
    exponents have coefficients that sum to 0 once the intermediates are substituted? For an order-2 law, also where
    only its restoring or its damping terms do: its case was read from them, so its formula would hold a frequency or a
    decay that is 0. A source that sums to 0 leaves the law's case and its solution."""
    groups = {}
    for *key, T in node[3]["terms"]:                           # order 1: (a, b); order 2: (dependence, a, b)
        groups.setdefault(tuple(key), []).append(T)

    def zero(Ts):
        return _resolve(X.add(*[ex(T) for T in Ts]), memo) == X.ZERO
    if node[0] == "R2" and any(zero(Ts) for key, Ts in groups.items() if key[0] != "src"):
        return True
    return all(zero(Ts) for Ts in groups.values())


_ATOMS = (str, int, float, bool, Fr, type(None))


def _held(n, out):
    """The quantities a law's node holds, a network readout's included."""
    stack = [n]
    while stack:
        x = stack.pop()
        if type(x) in _ATOMS:                                  # names, numbers: no quantity
            continue
        if isinstance(x, tuple):
            if len(x) == 2 and x[0] == "q":
                out.add(x[1])
            else:
                stack.extend(x)
        elif isinstance(x, list):
            stack.extend(x)
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, X.E):
            out |= X.symbols(x)
    return out


def exec_order(subs, order):
    """The intermediates in the order execute runs their laws: from the last created to the first, except that every
    intermediate a law holds runs before the law, so that the law is built knowing which of its quantities may be
    negative (X.SIGNED). A cycle, if one were drawn, is left to execute's fixed-point substitution."""
    rank = {q: k for k, q in enumerate(reversed(order))}
    out, done, path = [], set(), set()

    def visit(q):
        if q in done or q in path:
            return
        path.add(q)
        for p in sorted((_held(subs[q], set()) & subs.keys()) - {q}, key=rank.get):
            visit(p)
        path.discard(q)
        done.add(q)
        out.append(q)
    for q in reversed(order):
        visit(q)
    return out


ASSUME = {"on": False, "law": None, "calls": [], "flip": None, "own": None, "asked": set(), "roots": [],
          "base": None, "hit": False, "marks": None, "start": None}


class _Unchanged(Exception):
    """The flip test's law came out as in the draw (execute): nothing after it can differ."""


def _resume(marks, flip=None, own=None):
    """Where the flip test resumes the draw's execution (execute): the position of the law that holds the reversed
    decision (the flip-th _sign call, or the law solved for own), the number of decisions recorded before it, the
    quantities then possibly negative, and the draw's order of execution (exec_order), from its marks (premises)."""
    if flip is not None:
        k = bisect.bisect_right([m[1] for m in marks], flip) - 1
    else:
        k = next((k for k, m in enumerate(marks[:-1]) if m[0] == own), None)
    return None if k is None or k < 0 else (k, marks[k][1], marks[k][2], [m[0] for m in marks[:-1]])


def _law_q(n):
    return n[1][1] if n[0] in ("BAL", "R1", "R2", "DIFF", "APPROX") and n[1][0] == "q" else None


NON_NEGATIVE = {"abs", "exp", "cosh", "acos", "acosh"}         # functions >= 0 wherever they are real
ODD_INCREASING = {"asin", "atan", "sinh", "tanh", "asinh", "atanh"}  # ... of the sign of their argument


def _odd_in(Ts, signed):
    """Does a term of Ts hold, in an odd or non-integer power, a factor that may be negative (so that its sign is not
    the written one wherever that factor is negative): a quantity of `signed`, or a function whose sign is open (log,
    sin, cos, tan of positive quantities; _sign_open)? A function of a quantity of `signed` counts in any power."""
    for T in Ts:
        for base, a in T[3]:
            odd = isinstance(a, tuple) or Fr(a).denominator != 1 or Fr(a).numerator % 2
            if base[0] == "q":
                if base[1] in signed and odd:
                    return True
            elif set(quantities(base)) & signed or (odd and _sign_open(base)):
                return True
    return False


def _sign_open(base):
    """May the function factor base (name, scale, argument), of positive quantities, be negative?"""
    if base[1] in NON_NEGATIVE:
        return False
    if base[1] in ODD_INCREASING:
        return not X.positive((base[2] * ex(base[3])).n)
    return True


def premises(tr, info=None):
    """The draw's sign assumptions that its laws need, as premises: {law's quantity: [E, ...]}, each E > 0 where the
    derivation's assumption holds; where one is <= 0 the law as written makes no claim (or none that is unique: past the
    zero of a squared rate's solution, a branch point), or its formula is another (the checker leaves such points out). One case puts points where the law and its formula both hold outside: the
    other solution of an order-1 law with an even rate power that is not autonomous, which the checker cannot read
    (_both_branches). A law rests on an assumption where it reads a coefficient's sign from its terms' written
    signs (_sign: the order-1 integral row, the order-2 case) while a term holds a factor that may be negative in an
    odd or non-integer power (a quantity of X.SIGNED, a function of open sign: _odd_in), the premise being that the
    coefficient has that sign; or where it takes its own quantity as positive while solving for it (expr.positive) and
    that quantity's law is not known positive, the premise being that the quantity is positive. The assumption is a
    premise only where it changes the law: executed again with that one decision reversed (the other sign; the
    quantity taken as possibly negative), the draw gives another formula or none. A law that inverts an even-numerator
    power takes the inverted base z positive (_root_premises: z > 0); that premise has no flip test, since no other
    formula exists for z < 0. It is not recorded where the formula serves both signs of z and the checker reads both
    (_both_branches: a z that changes sign under the time reflection, _odd_in_time), nor past an inverse that took one
    branch of a function that is not one-to-one (expr._root).
    Network readouts, solved when the network is drawn, are not covered. info (a dict), if
    given, gets the draw's formula (`e`) and its intermediates' solutions (`memo`) from the same execution."""
    ASSUME.update(on=True, calls=[], flip=None, own=None, law=None, asked=set(), roots=[], marks=[])
    signed, memo = set(), {}
    try:
        e = execute(tr, signed, memo)
    finally:
        marks = ASSUME["marks"]
        ASSUME.update(on=False, marks=None)
    if info is not None:
        info.update(e=e, memo=memo)
    calls, asked, roots = ASSUME["calls"], ASSUME["asked"], ASSUME["roots"]
    out = {}
    for law, z in roots:                                       # an even-numerator inversion's z > 0 (_root_premises)
        if law is not None:
            out.setdefault(law, []).append(z)
    ASSUME["base"] = memo                                      # each law as the draw built it (_changes)
    try:
        for j, (law, Ts, s, coef) in enumerate(calls):
            if law is not None and _odd_in(Ts, signed):
                ASSUME["start"] = _resume(marks, flip=j)
                if _changes(tr, e, flip=j):
                    out.setdefault(law, []).append(X.number(s) * coef)
        for q in sorted(asked & signed):
            ASSUME["start"] = _resume(marks, own=q)
            if _changes(tr, e, own=q):
                out.setdefault(q, []).append(X.Q(q))
    finally:
        ASSUME.update(base=None, start=None)
    return out


def _changes(tr, base, flip=None, own=None):
    """The flip test: does the draw give another formula than base (its formula), or none, with one decision reversed:
    the sign read at the flip-th _sign call, or the quantity own taken as possibly negative while solving for it? Run
    by premises(), the execution resumes at the law that holds the reversed decision, with every law before it as the
    draw built it (ASSUME["start"], ASSUME["base"]): nothing before that law is reversed. Where that law comes out as
    the draw built it, the execution stops there with the answer no: every later law is built from the same solutions
    and the same possibly negative quantities, so it comes out as in the draw, and so does the formula. "None" is a
    refusal the generator names (REFUSED); any other exception is a generator error and is raised, never read as an
    answer."""
    ASSUME.update(flip=flip, own=own, law=None, calls=[], asked=set(), roots=[], on=flip is not None, hit=False)
    try:
        f = execute(tr)
        return f.n != base.n and X.prefix(f, None) != X.prefix(base, None)
    except _Unchanged:
        return False
    except REFUSED:                                            # no law under the other assumption, by a named cause
        return True
    finally:
        ASSUME.update(on=False, flip=None, own=None, calls=[], asked=set(), roots=[], hit=False)


REGION_POINTS = 64   # points of the region test (premise_region)


def premise_region(P, memo, tr=None):
    """Refuse the draw (EmptyPremise) where a law's sign premises P (premises()) are real at some of REGION_POINTS
    points but hold together at none: points drawn as the replay checker draws them (replay.draw_point: alternating
    p/q and the same spread over eight decades, each time past the starts of tr's laws that read it), evaluated at its
    working precision (replay.DPS) and with its exceptions (replay.PREMISE_OPEN), from a fixed seed, so the draw's own
    random stream is not touched, with every solved quantity given by its own solution (memo, the root's included).
    A premise that is real at none of the points
    is not decided here: it is made of the law's own coefficients and quantities, so that part of the law is not real
    there either. It is left out of the law's conjunction on its own, so it cannot hide another premise of the law that
    is real and holds nowhere. Where a law's other premises are never real together, the law is not decided."""
    if not P:
        return
    from . import replay as R                                  # the checker's evaluator and leaves (imports derive)
    rng = np.random.default_rng(0)
    laws = {q: [_resolve(p, memo) for p in ps] for q, ps in P.items()}
    syms = set().union(*(X.symbols(p) for ps in laws.values() for p in ps))
    starts = []
    if tr is not None:                                         # a time in a premise is drawn past its start
        starts = [(t, t0) for t, t0 in R.law_starts(_law_nodes(tr), set(quantities(tr)) - set(memo)) if t in syms]
    leaves = sorted(syms | {t0 for _, t0 in starts})
    regime = {n[4]["angle"][1]: n[4]["bound"] for n in approx_nodes(tr)} if tr is not None else {}
    rows = {q: [] for q in laws}                               # per law, its premises' values at each point
    with R.mpmath.workdps(R.DPS):
        for i in range(REGION_POINTS):
            point = R.draw_point(rng, leaves, starts, bool(i % 2))
            for q, bound in regime.items():                    # an approximation step's angle: inside its regime
                if q in point:
                    point[q] = R._regime_leaf(rng, -bound, bound)
            env = {q: R.mp(v) for q, v in point.items()}
            for q in list(laws):
                vs = [_premise_value(p, env, R) for p in laws[q]]
                if all(v is not None and v > 0 for v in vs):  # holds here, whichever premises are left out
                    del laws[q]
                else:
                    rows[q].append(vs)
            if not laws:
                return
    empty = []
    for q in sorted(laws):
        kept = [k for k in range(len(laws[q])) if any(vs[k] is not None for vs in rows[q])]
        real = [vs for vs in rows[q] if kept and all(vs[k] is not None for k in kept)]
        if real and not any(all(vs[k] > 0 for k in kept) for vs in real):
            empty.append(q)
    if empty:
        raise EmptyPremise(f"the sign premises of q{empty[0]} are real but hold at none of {REGION_POINTS} points")


def _premise_value(p, env, R):
    """A premise's value at a point, or None where it is not real (or too large to evaluate)."""
    try:
        return R.value(p.n, env)
    except R.PREMISE_OPEN:
        return None


def execute(tr, signed_out=None, memo_out=None, angles=None):
    """Eliminate every intermediate everywhere it occurs. Laws are executed in exec_order, so each law is built
    knowing which of its quantities may be negative (an intermediate whose own law is not known positive, or the
    angle of an approximation step, whose regime [-bound, bound] holds both signs): only then may a root of a square
    drop its abs, sqrt(q^2) = |q|, exactly. angles: those angles, where tr no longer holds its step (its parent);
    by default, the angles of tr's own steps."""
    subs, order = {}, []

    def collect(n):
        for q, sub in (n[2] if n[0] == "SUB" else []):
            subs[q] = sub[1] if sub[0] == "SUB" else sub
            order.append(q)
            collect(sub)
    collect(tr)
    X.SIGNED.clear()
    memo = {}
    try:
        marks = ASSUME["marks"]
        if ASSUME["start"] is None:
            seq, k0 = exec_order(subs, order), 0
            start_signs(tr, angles)
        else:                                                  # the flip test resumes at its law (_changes)
            k0, ncalls, signed, seq = ASSUME["start"]
            memo.update((q, ASSUME["base"][q]) for q in seq[:k0])
            X.SIGNED.update(signed)
            ASSUME["calls"] = [None] * ncalls                  # the decisions before it keep their numbers
        for q in seq[k0:]:
            if marks is not None:                              # premises(): where each law starts
                marks.append((q, len(ASSUME["calls"]), frozenset(X.SIGNED)))
            e = _ex_law(q, subs[q], memo)
            memo[q] = e
            if not X.positive(e.n):
                X.SIGNED.add(q)
            if ASSUME["hit"]:                                  # the flip test's reversed decision is in this law
                ASSUME["hit"] = False
                if ASSUME["base"] is not None and q in ASSUME["base"] and e.n == ASSUME["base"][q].n:
                    raise _Unchanged
        # the final substitution runs to a fixed point (memo entries may hold intermediates resolved after them)
        root = tr[1] if tr[0] == "SUB" else tr
        if marks is not None:
            marks.append((None, len(ASSUME["calls"]), frozenset(X.SIGNED)))
        e = _ex_law(_law_q(root), root, memo)
        for n in [root] + [subs[q] for q in order]:
            if n[0] in ("R1", "R2") and _zero_rate(n, memo):
                raise ZeroRate(f"the rate of q{n[1][1]}, or a restoring or damping term of it, is identically 0")
            if n[0] == "R2" and n[2] == "independent" and _early(plan2(n[3], _term_sign)["case"], e if n is root else
                                                                 _resolve(memo[n[1][1]], memo), X.SIGNED):
                raise Unsolvable(EARLY)                        # its displacement's sign is open once the laws are in
        if signed_out is not None:
            signed_out.update(X.SIGNED)
        if memo_out is not None:
            memo_out.update(memo)
        return e
    finally:
        X.SIGNED.clear()


def _ex_law(q, n, memo):
    """ex of the law for quantity q, resolved; under premises(): which law is built, the quantities it takes as
    positive, the bases it takes as positive where it inverts an even-numerator power (_root_premises), and q taken as
    possibly negative while solving for it where that assumption is reversed."""
    if not (ASSUME["on"] or ASSUME["own"] is not None):
        return _resolve(ex(n), memo)
    ASSUME["law"] = q
    own = q is not None and q == ASSUME["own"]
    if own:
        X.SIGNED.add(q)
        ASSUME["hit"] = True
    X.ASKED = set() if ASSUME["on"] else None
    outer, X.ROOTS = X.ROOTS, ([] if ASSUME["on"] else X.ROOTS)
    try:
        e = _resolve(ex(n), memo)
    finally:
        roots, X.ROOTS = X.ROOTS, outer
        if X.ASKED is not None and q in X.ASKED:
            ASSUME["asked"].add(q)
        X.ASKED = None
        if ASSUME["on"] and not _past_branch_point(n):
            _root_premises(q, [z for z in roots if not (_both_branches(n) and _odd_in_time(n, z))])
        ASSUME["law"] = None
        if own:
            X.SIGNED.discard(q)
    return e


def _past_branch_point(n):
    """Does the law hold past a branch point of its own solution, so that a root premise would hide a miss there? An
    order-1 law solved for its dependent quantity with an even rate power ((dy/dt)^k = RHS, k of even numerator) has
    two solutions through its start; past the zero of the base it inverts, the squared law's solution is not unique
    (a branch point), and the law still claims its rate there. Such a law records no root premise: the checker reads
    those points, where the rate law holds or misses, and leaves the integrated value undecided (replay: "integrated
    value: branch point"). A premise there would put a formula that misses at those points outside its premises,
    where no check reads it."""
    return n[0] == "R1" and n[2] == "dependent" and Fr(n[3]["p"]).numerator % 2 == 0


def _both_branches(n):
    """May the law's solved formula serve both solutions through its start, so that a root premise would put points
    where the law and the formula both hold outside it? An order-1 law with an even rate power ((dy/dt)^k = RHS, k of
    even numerator) has two, of either sign of dy/dt; the solver takes the positive root. Where the law is autonomous
    (no t on its right-hand side), the other solution is the solver's reflected in time about the start t0, which the
    checker reads (replay._reflection: "inverse (other branch)"). A parameter solved through the rate's root is even in
    the inverted base z (b = z^2), and that z changes sign under the reflection: z <= 0 is then no lost sign but the
    other solution. Only such a root records no premise (_odd_in_time); any other root of the law keeps its premise.
    Example: (dy/dt)^2 = q6 - q4 y^2 with a phase, solved for q6, inverts z = y / sin(phase + sqrt(q4) t), the
    amplitude, which does not change sign under the reflection: z <= 0 marks where no real q6 fits, and the premise
    stays. Where the law is not autonomous, the checker has no reading of the other solution (it is not the
    reflection): its points would be held against the solver's solution and miss, so the premise is kept and those
    points stay outside (counted as the law's outside points; lost coverage, not a hidden error)."""
    if n[0] != "R1" or n[2] != "parameter":
        return False
    d = n[3]
    return Fr(d["p"]).numerator % 2 == 0 and all(b == 0 for _, b, _ in d["terms"])


MIRROR_POINTS = 16   # points of the reflection test (_odd_in_time)


def _odd_in_time(n, z):
    """Does the inverted base z change sign under the checker's time reflection about the law's start, z at t' = 2 t0 - t
    equal to -z at t (t0 = 0 where the law has none)? Tested at MIRROR_POINTS positive points drawn as the checker draws
    them (replay.draw_point), from a fixed seed, at its working precision (replay.DPS): odd where z and its reflection
    are real at some point and cancel to a part in 10^20 at every point where both are. Then the formula, even in z,
    takes the same value at a point and at its reflection, so z <= 0 is the reflected solution, which the checker reads.
    Odd to that tolerance, not exactly: z = t + 10^-25 (t0 = 0) counts as odd, z = t + 10^-15 does not. At the
    checker's points the difference is harmless: so small a term moves the formula far less than the checks'
    tolerance (replay.TOL), so the reflected reading holds where the exact one would. A z without the law's time is
    never odd."""
    from . import replay as R                                  # the checker's evaluator and leaves (imports derive)
    d = n[3]
    t, t0 = d["t"][1], (d["t0"][1] if d["t0"] is not None else None)
    syms = X.symbols(z)
    if t not in syms:
        return False
    leaves, rng, decided = sorted(syms | ({t0} if t0 is not None else set())), np.random.default_rng(0), 0
    with R.mpmath.workdps(R.DPS):
        tol = R.mpmath.mpf(10) ** -20
        for i in range(MIRROR_POINTS):
            env = {q: R.mp(v) for q, v in R.draw_point(rng, leaves, [], bool(i % 2)).items()}
            start = env[t0] if t0 is not None else R.mp(0)
            a, b = _premise_value(z, env, R), _premise_value(z, {**env, t: 2 * start - env[t]}, R)
            if a is None or b is None:
                continue
            if abs(a + b) > tol * (abs(a) + abs(b)):
                return False
            decided += 1
    return decided > 0


def _regime_premise(z):
    """Under premises(): record z > 0 as a premise of the law being built (ASSUME["law"]), where its regime was drawn
    because the terms' signs leave the case open: z is the case's condition, the radicand of the formula's root (the
    order-1 quadratic row's q, or -q, for its complex or two-real-roots case; the order-2 case's -Uc, Uc, c0 - c1^2/4
    or c1^2/4 - c0 for oscillation, growth, damping or two real roots). Where z <= 0 the law has a real solution of
    another case, which the formula is not, so the derivation makes no claim there. There is no flip test: the other
    case is another formula by definition. A double root drawn where the signs leave it open is refused (order 1) or
    made by construction (order 2, critical()), so it records nothing."""
    if not ASSUME["on"] or ASSUME["law"] is None:
        return
    asked, X.ASKED = X.ASKED, None
    try:
        if not X.positive(z.n):
            ASSUME["roots"].append((ASSUME["law"], z))
    finally:
        X.ASKED = asked


def _root_premises(q, roots):
    """Under premises(): record z > 0 as a premise of q's law for each z the law inverted as b = z^(1/e) where
    expr._root records it: e of even denominator, or e of odd numerator and denominator written as a principal power
    (below). With an even denominator (b^(1/2) = z, so b = z^2) the inverse has an even numerator; it is real for z < 0
    too, where b^e = z has no real b: there the formula continues as if the law still held (a k = 1/2 decay past its
    extinction, say). The derivation took z > 0 when it inverted, and no other formula exists for z < 0, so there is no
    flip test. An e of odd numerator and odd denominator records z only where the vocabulary writes its inverse as a
    principal power (expr.principal_odd_root: b = z^(1/5), z^(1/7), z^(5/3)), which is not real for z < 0 although the
    law's real (odd) root exists there; z > 0 is then the formula's domain as written. Its other inverses are real on
    both sides and keep the sign: an integer power (b = z^3) and z^(+-1/3), written as a real root (rootn). An inverse
    of odd numerator with an even denominator (b = z^(1/2), z^(3/2)) records nothing: it is not real for z < 0, a limit
    of the formula's domain, not a lost sign. A z the isolation reached through a function that is not one-to-one (asin
    of sin, an even power's root, abs) is not recorded (expr._root): z <= 0 may mark where that inverse took the wrong
    branch, which a premise would hide, so the law is checked there as everywhere else. That covers inverses taken
    inside one isolation only: a function that is not one-to-one applied forward, written into the law's right-hand side
    by its own construction (a time formula from an asin, atan or acosh row whose time side is t^(1/2) or t^(-1/2)), can
    still feed a root premise; that is a limit of the formula's domain rather than a lost branch, and a miss it hid
    would show as the law's outside_misses, which keep the law from passing. A z known positive (expr.positive, its
    quantities not taken as positive on its account) is no premise; a sum is never known positive, so a sum of positive
    quantities is recorded, and it holds wherever its leaves are positive."""
    asked, X.ASKED = X.ASKED, None
    try:
        ASSUME["roots"].extend((q, z) for z in roots if not X.positive(z.n))
    finally:
        X.ASKED = asked


def laws(n, out=None):
    """(op, role) of every law in the derivation, root first."""
    out = [] if out is None else out
    s = n[1] if n[0] == "SUB" else n
    out.append(f"{s[0]}.{s[2] if s[0] in ('BAL', 'R1', 'R2', 'NET', 'APPROX') else 'd'}")
    for _, sub in (n[2] if n[0] == "SUB" else []):
        laws(sub, out)
    return out


LAST = {}


def sample(rng, tau=0.0, n_names=17, **kw):
    """One draw: (trajectory, expression tree, prefix tokens, names). Names are drawn after the shape from x1..x{n_names}:
    distinct while there are at most n_names quantities, the rest uniformly with repeats."""
    g = Gen(rng, tau=tau, **kw)
    LAST["gen"] = g                                            # the generator of the last draw (solver counters)
    tr, top = g.draw()
    tr, _ = settle(g, tr)                                     # the approximation step's order, or its parent
    e = premised(tr)
    names = name_quantities(rng, tr, e, n_names)
    return tr, e, X.prefix(e, names), names


def premised(tr):
    """execute(tr), with the draw refused (EmptyPremise) where a law's sign premises hold nowhere (premise_region)."""
    info = {}
    P = premises(tr, info)
    memo, root = dict(info["memo"]), _law_q(tr[1] if tr[0] == "SUB" else tr)
    if root is not None:
        memo[root] = info["e"]                                 # the root law's own quantity: the draw's formula
    premise_region(P, memo, tr)
    return info["e"]


def _law_nodes(n, out=None):
    """Every law of the derivation n (SUB nodes unwrapped), root first."""
    out = [] if out is None else out
    out.append(n[1] if n[0] == "SUB" else n)
    for _, sub in (n[2] if n[0] == "SUB" else []):
        _law_nodes(sub, out)
    return out


def map_approx(x, f):
    """The trajectory x with every APPROX node n replaced by f(n) (also inside a rate's differentiated law)."""
    if isinstance(x, tuple) and x and x[0] == "APPROX":
        return f(x)
    if isinstance(x, tuple):
        return tuple(map_approx(y, f) for y in x)
    if isinstance(x, list):
        return [map_approx(y, f) for y in x]
    return x


def step_angles(tr):
    """The angle quantities of tr's approximation steps."""
    return {n[4]["angle"][1] for n in approx_nodes(tr)}


def start_signs(tr, angles=None):
    """Set the sign context tr is executed in before its first law (X.SIGNED): the quantities that may be negative
    from the start, the angles of tr's approximation steps (their regime [-bound, bound] holds both signs), or the
    given angles instead, where tr no longer holds its step (its parent). execute and the checker's replay of the
    trajectory (replay.Context) both start here, so the two build each law in the same context."""
    X.SIGNED.clear()
    X.SIGNED.update(step_angles(tr) if angles is None else set(angles))


def approx_nodes(x, out=None):
    """The APPROX nodes of a trajectory, each once."""
    out = [] if out is None else out
    if isinstance(x, tuple) and x and x[0] == "APPROX":
        if x not in out:
            out.append(x)
    elif isinstance(x, (tuple, list)):
        for y in x:
            approx_nodes(y, out)
    return out


def settle(g, tr):
    """Execute tr, settling its approximation step: the composed formula is checked against the formula of the parent
    relation (approx.check) at each order in turn, and the first order that holds is kept; when none holds, or the
    check cannot be made, the step is not taken (the parent stays). Counted in g.approx_stats. A draw without a step
    is executed as before and uses no random number here. Returns (trajectory, formula)."""
    nodes = approx_nodes(tr)
    if not nodes:
        return tr, execute(tr)
    if len(nodes) > 1:
        raise AssertionError("a draw holds one angle premise")
    _, _, _, parent, info = nodes[0]
    seed = int(g.rng.integers(2 ** 63))                         # one number, whatever the outcome: the check points
    plain = map_approx(tr, lambda n: n[3])
    e_parent = execute(plain, angles={info["angle"][1]})
    for order in A.ORDERS:
        at = map_approx(tr, lambda n: n[:4] + ({**n[4], "order": order},))
        e = execute(at)
        try:                                                   # the same points at every order
            verdict = A.check(e, e_parent, info["angle"][1], info["bound"], info["rtol"], np.random.default_rng(seed))
        except A.Unsupported:
            verdict = "unverifiable"
        if verdict == "holds":
            g.approx_stats[f"taken at order {order}"] += 1
            return at, e
        if verdict == "unverifiable":
            break
    g.approx_stats[f"refused ({verdict})"] += 1
    return plain, e_parent


def regimes(tr, e, names):
    """{variable name: bound} for the angle of each approximation step in tr whose angle is in the formula e: the
    range |theta| <= bound its data must be drawn in."""
    syms = X.symbols(e)
    return {names[n[4]["angle"][1]]: n[4]["bound"] for n in approx_nodes(tr) if n[4]["angle"][1] in syms}


def approximation(tr, e, names):
    """The approximation step of tr whose angle is in the formula e, as {"angle": its variable name, "bound", "rtol",
    "parent": the prefix tokens of the formula the parent relations give}; None when there is none. The realizer
    checks the data of e against the parent on its rows (approx.line_misses). "parent" is None when the parent holds a
    quantity that e lost (terms that cancel once the series is in): the data have no column for it."""
    syms = X.symbols(e)
    nodes = [n for n in approx_nodes(tr) if n[4]["angle"][1] in syms]
    if not nodes:
        return None
    info = nodes[0][4]
    parent = execute(map_approx(tr, lambda n: n[3]), angles=step_angles(tr))
    return {"angle": names[info["angle"][1]], "bound": info["bound"], "rtol": info["rtol"],
            "parent": X.prefix(parent, names) if X.symbols(parent) <= syms else None}


def name_quantities(rng, tr, e, n_names):
    """Variable names for the quantities of e, drawn after the shape from x1..x{n_names} in the order the trajectory
    tr introduces them: distinct while there are at most n_names, the rest uniformly with repeats."""
    order = quantities(tr)
    qs = sorted(X.symbols(e), key=lambda q: order.index(q) if q in order else 10 ** 6 + q)
    picks = list(rng.choice(n_names, min(n_names, len(qs)), replace=False)) + list(rng.integers(0, n_names, max(0, len(qs) - n_names)))
    return {q: f"x{int(i) + 1}" for q, i in zip(qs, picks)}
