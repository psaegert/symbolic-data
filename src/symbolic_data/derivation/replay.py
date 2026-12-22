"""Replay checker for the derivation prior: does a draw's formula follow from its premises? Offline only, never in the
data stream (it costs tens of milliseconds to seconds per draw).

Every law of a trajectory is checked against its premise, written out again from the law's own data (its terms,
exponents, coefficients, network layout) and evaluated with mpmath at 40 digits, independently of the generator's
solver:

- a balance (``BAL``): the sum of its terms vanishes at the law's solution;
- an order-1 rate law (``R1``): (dy/dt)^p = sum_k c_k (y - r)^a_k t^b_k along the solution, compared as
  (dy/dt)^num = RHS^den for p = num/den (an even root of the rate fixes no sign), and the initial value y(t0) = y0
  (t(y0) = t0 when solved for t) where the constant is one (not a phase). Solved for a coefficient, the law's solution
  for y must meet y(t0) = y0 and the coefficient's value at the point must put the point on it (or on the solution
  for t). The rate comes from the solution by numerical differentiation, implicitly where the law is solved for t or
  for a coefficient. The point must also lie on the law's solution through its start (``integrated value``, the
  separated law integrated from the start, paths.Law1): a rate law and its start hold at every point of a formula
  that jumps between solutions where it is not evaluated;
- an order-2 law (``R2``): y'' = sum c_u (y - r) + sum c_v y' + sum c_s along the solution, and the point on the
  solution through y(0), y'(0) (``integrated value``, propagated by the matrix exponential, paths.propagate2);
- a rate (``DIFF``): q equals the partial derivative of x's law with respect to s (the law's other quantities held
  fixed, as the generator defines the rate); a held quantity that itself depends on s is reported as a note;
- a network (``NET``): at exact states on the network's solution set (random potentials, path flows and the
  coefficients that follow, positive in every quantity), the readout of the observed quantities equals the target.
  These points lie on the premises' variety, so this replaces an ideal-membership test of the polynomial system.

Values come from random rational points: positive leaves (every quantity is positive by construction), alternately
narrow and spread over eight decades, the intermediates computed bottom-up from their own laws. Every law gets
min_points evaluated points where it is real at all, and an order-1 law whose sign of y0 - r was unknown when it was
solved gets side_points on each side of its reference state. The composition is checked too: the formula at the leaves
equals the root law's value. A point where a value is not real or not finite is skipped for the laws that need it.

A check holds where its residual is within TOL of its scale. One that misses is evaluated again at 160 and 640
digits (and at as many digits as the point's largest value has, up to MAX_DPS, where that is more; beyond 2^MAG_MAX,
as many as its largest value that enters a sum has, since a product is rounded relative to its size: _settle). A
miss where values beyond 2^MAG_MAX enter a sum is not decided (LARGE_MISS). One that still misses gets a float floor: how far its residual moves when every float literal of the solutions and the
formula moves by FLOAT_EPS (the generator folds float coefficients, so a steep function can carry their rounding
above TOL; a wrong solution misses by far more). Holds within the floor are counted (``float``).

Verdicts per law: ``pass`` (every check holds at every evaluated point), ``fail`` (a check misses at an evaluated
point), ``undecided`` (none misses, but one is not decided at a point: a LARGE_MISS, the law's step budget spent
(CAP), or a value check the path does not decide; or a point a premise puts outside, where the law's checks run
with the premise set aside, does not decide them all and none misses: ``outside: <reason>``), ``extinction`` (every miss is the rate law's past the time its solution reaches the reference state, where
y - r changes sign or touches zero between t0 and the point's t: a decay continued past zero; the law holds
everywhere else; where every point lies past it, points are drawn before the extinction time, and with none found
there the law is undecided), ``no real point`` (the law's own solution is not real at any point where its inputs are, such as q
from q^2 + x^2 = 0), ``unevaluated`` (its inputs are never real, or its values are beyond 2^MAG_MAX, which TooLarge
skips and counts apart), ``misses outside a premise`` (none misses inside its premises, but its formula misses at a
point a premise puts outside: _misses_outside, counted apart to be read). A draw takes the first verdict of fail,
misses outside a premise, undecided, no real point, unevaluated, extinction, pass that any of its laws or its
composition has.

New node kinds register a rule in RULES: rule(ctx, q, node, env) -> [(check name, residual, scale)], raising Skip
where the point is outside the law's domain.
"""
from fractions import Fraction as Fr

import math

import mpmath

from symbolic_data.derivation import approx as A
from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N
from symbolic_data.derivation import paths as P

DPS = 40
TOL = 1e-12           # relative residual below which a premise holds (a wrong law leaves residuals of order 1)
FLOOR = 1e-30         # absolute residual that holds whatever the scale (values that cancel to zero)
MAG_MAX = 2 ** 17     # largest binary exponent of a value evaluated (about 10^39456)
TRIG_MAX = 2 ** 12    # largest binary exponent of a trigonometric argument (its reduction costs that many bits)

FUNCS = {"exp": mpmath.exp, "log": mpmath.log, "sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan,
         "asin": mpmath.asin, "acos": mpmath.acos, "atan": mpmath.atan, "sinh": mpmath.sinh, "cosh": mpmath.cosh,
         "tanh": mpmath.tanh, "asinh": mpmath.asinh, "acosh": mpmath.acosh, "atanh": mpmath.atanh, "abs": abs}
DOMAIN = {"log": lambda a: a > 0, "asin": lambda a: abs(a) <= 1, "acos": lambda a: abs(a) <= 1,
          "acosh": lambda a: a >= 1, "atanh": lambda a: abs(a) < 1}


class Skip(Exception):
    """A value at this point is not real or not finite."""


class Pole(Skip):
    """A division by exactly zero (a power of 0 with a negative exponent): the formula or the law has a pole or a
    removable singularity at this point of its inputs ((e^(k t) - 1) / k at k = 0), a set of measure zero that decides
    nothing about the formula: counted apart (POLE), never a fail. A value not real on an open set (an even root of a
    negative number, a log of one) is not such a point."""


class TooLarge(Skip):
    """A value beyond 2^MAG_MAX in magnitude (or a trigonometric argument beyond 2^TRIG_MAX): far outside any float,
    and costly to evaluate. Such points are skipped and counted apart (never read as a law without real points)."""


class TooSmall(TooLarge):
    """A nonzero value below 2^-MAG_MAX in magnitude (exp of a large negative argument, a power of one): the formula's
    own value may still be moderate (y0 e^(-K t) + r), so a formula that raises it is not decided at the point, never
    failed as too large."""


class Unsupported(Exception):
    """A node the checker cannot evaluate."""


EDGE = {"test": False}       # while on, a power whose negative base is a rounding residue reads that base as 0
PRECISION_EDGE = "precision edge"   # the undecided reason of a point failing only by such a base (_edge_moves)
SIDES = {"log": None}   # while a list, each order-1 value check adds the side of its law's obstacles the formula's
#                         state lies on: BEYOND one, WITHIN (a value the check measures), or None (_obstacle_moves)
BEYOND, WITHIN = "beyond", "within"


# ---------------------------------------------------------------- evaluation
def mp(v):
    if isinstance(v, Fr):
        return mpmath.mpf(v.numerator) / v.denominator
    return mpmath.mpf(v)


def _real(v):
    if isinstance(v, mpmath.mpc) or not mpmath.isfinite(v):
        raise Skip
    return v


JITTER = {"eps": 0, "pattern": 0, "only": None, "dir": 1, "seen": None}   # a relative change of every float literal
# (the float error a check can carry); only: move this one literal alone (_strict_floor, _realness_moves), in
# direction dir (+1 or -1); seen: a set that collects the float literals an evaluation reads
FLOAT_PATTERNS = 4                   # patterns of directions in which the literals move, for a check's float floor
FLOAT_SHRINK = (1, 2 ** 4, 2 ** 8, 2 ** 12)   # divisors of FLOAT_EPS, tried in turn where no pattern evaluates
SATURATED = 1e-3   # a miss whose residual the moves shift by this share of its scale may be past their linear regime
DEEP_SHRINK = tuple(2 ** k for k in range(16, 129, 16))   # further divisors of FLOAT_EPS for such a miss (_deep_floor)
EARLY_TRIES, EARLY_DECADES = 50, 30   # points drawn before the extinction time: tries, decades toward the start
FLOAT_CAP = 400    # evaluations under moved literals per draw (all float floors of a check() together)
FLOAT_EVALS = {"n": 0, "cap": None}   # the draw's count so far, and its cap (check() sets both)


class FloatCapped(Exception):
    """The draw's float-floor evaluations are spent (FLOAT_CAP): a floor still to be measured is not, and the check
    it was for is not decided at the point (float), never a hold."""


def _jitter_sign(x):
    """The direction (+1 or -1) in which float literal x moves under the current pattern; 0 for every literal but
    JITTER["only"] where that is set (one literal moves alone, in direction JITTER["dir"])."""
    if JITTER["only"] is not None:
        return JITTER["dir"] if x == JITTER["only"] else 0
    return 1 if hash(x if not JITTER["pattern"] else (x, JITTER["pattern"])) & 1 else -1


# While on: the largest binary magnitude of any value the evaluation produces (mag), and of any value that can enter a
# sum (cancel): an operand of a sum node, a value of a whole formula or a term (which the checks add and subtract).
TRACK = {"on": False, "mag": 0, "cancel": 0, "depth": 0, "wide": 0}   # wide: the sums of _wider's evaluations


def value(n, env):
    """An expr.py node at quantity values env (id -> mpf). While TRACK is on, also the largest magnitude seen."""
    top = TRACK["depth"] == 0
    TRACK["depth"] += 1
    try:
        v = _value(n, env)
    finally:
        TRACK["depth"] -= 1
    if TRACK["on"] and v and mpmath.isfinite(v):
        TRACK["mag"] = max(TRACK["mag"], int(mpmath.mag(v)))
        if top:
            _summand(v)
    return v


def _summand(*vs):
    """Track the magnitude of values that enter a sum (TRACK["cancel"]): only a sum can cancel, so only these need
    digits beyond the residual's; a product, a power or a function value is rounded relative to its own size."""
    if TRACK["on"]:
        for v in vs:
            if v and mpmath.isfinite(v):
                TRACK["cancel"] = max(TRACK["cancel"], int(mpmath.mag(v)))


def _value(n, env):
    k = n[0]
    if k == "n":
        v = mp(n[1])
        if JITTER["seen"] is not None and isinstance(n[1], float):
            JITTER["seen"].add(n[1])
        if JITTER["eps"] and isinstance(n[1], float):
            v *= 1 + mpmath.mpf(JITTER["eps"]) * _jitter_sign(n[1])   # in mpmath: a move below 1e-16 is not lost
        return v
    if k == "pi":
        return +mpmath.pi
    if k == "s":
        return env[n[1]]
    if k == "+":
        vs = [value(t, env) for t in n[1]]
        _summand(*vs)
        return _real(mpmath.fsum(vs))
    if k == "*":
        out = mpmath.mpf(1)
        for f in n[1]:
            out *= value(f, env)
        return _real(out)
    if k == "^":
        b, e = value(n[1], env), value(n[2], env)
        if b < 0 and n[2][0] == "n" and isinstance(n[2][1], Fr) and abs(n[2][1]) == CUBE_ROOT:
            return -_pow(-b, e)                                # written as rootn(b, 3): the real cube root
        if b < 0 and e != int(e) and EDGE["test"] and _residue(n[1], env, b):
            b = mpmath.mpf(0)                                  # the digits cannot tell this base from 0 (_edge_moves)
        return _pow(b, e)
    if k == "f":
        return _fn(n[1], value(n[2], env))
    raise Unsupported(k)


CUBE_ROOT = Fr(1, 3)   # x^(+-1/3) is written as rootn(x, 3) (expr._pre), real for x < 0 as the written form reads it


def _residue(node, env, b):
    """Is base b (< 0, node's value at env at the working precision of p bits) a rounding residue: at 2p + 64 bits its
    value is not negative, or smaller than |b| by more than 2^(p/2)? A base truly negative keeps its value as the
    digits grow; one negative by less than about 2^(-3p/2) of its terms is taken for a residue (_edge_moves)."""
    p = mpmath.mp.prec
    try:
        with mpmath.workprec(2 * p + 64):
            b2 = value(node, env)
    except (Skip, ZeroDivisionError):
        return False
    return b2 >= 0 or abs(b2) < abs(b) * mpmath.mpf(2) ** (-(p // 2))


def _pow(b, e):
    if e == 0:
        return mpmath.mpf(1)                                   # a factor of exponent 0 is absent: t^0 = 1 at t = 0 too
    if b == 0 and e < 0:
        raise Pole
    if b < 0 and e != int(e):
        raise Skip
    if b != 0 and _beyond(b, e):
        raise TooSmall if (e > 0) == (abs(b) < 1) else TooLarge
    return _real(b ** e)


def _beyond(b, e):
    """|e| * |log2 |b|| > MAG_MAX: decided from b's binary exponent m (log2 |b| lies in [m - 1, m)) where that bound
    settles it, else by the logarithm at the working precision. The decisions are the logarithm's, at the cost of an
    exponent read: a full logarithm at 16,000 digits takes about 2 ms, and a precision ladder evaluates every power."""
    if isinstance(b, mpmath.mpf):
        m = mpmath.mag(b)
        low, high = (m - 1, m) if m >= 1 else (-m, 1 - m)   # |log2 |b||, at least / at most
        if abs(e) * high <= MAG_MAX:
            return False
        if abs(e) * low > MAG_MAX:
            return True
    return abs(e) * abs(mpmath.log(abs(b), 2)) > MAG_MAX


GROWTH = {"exp", "sinh", "cosh"}
PERIODIC = {"sin", "cos", "tan"}


def _fn(name, a):
    if name in DOMAIN and not DOMAIN[name](a):
        raise Skip
    if name in GROWTH and abs(a) > MAG_MAX * mpmath.ln2:
        raise TooSmall if name == "exp" and a < 0 else TooLarge
    if name in PERIODIC and a != 0 and mpmath.mag(a) > TRIG_MAX:
        raise TooLarge
    return _real(FUNCS[name](a))


def coef_value(c):
    if c is None:
        return mpmath.mpf(1)
    if c[1] == "fit":
        return mpmath.mpf(c[2])
    if c[1] == "exact":
        return mp(Fr(c[2]))
    q, a = c[2]
    return mp(Fr(q)) * _pow(+mpmath.pi, mp(Fr(a)))


def _as_written(x):
    """x with every fitted coefficient read as the decimal number it is written as (the shortest repr of its float),
    exactly; a coefficient of exactly 1 as none."""
    if isinstance(x, tuple) and len(x) == 3 and x[0] == "c" and x[1] in ("fit", "exact"):
        v = Fr(repr(x[2])) if x[1] == "fit" else Fr(x[2])
        return None if v == 1 else ("c", "exact", v)
    if isinstance(x, (tuple, list)):
        return type(x)(_as_written(y) for y in x)
    return x


def critical_as_written(d):
    """Is the order-2 law critically damped as written: are its restoring terms the expansion of -(1/4) (sum of its
    damping terms)^2 (derive.critical), with every fitted coefficient read as the decimal number it is written as?
    The generator makes its double root that way and folds a fitted coefficient's square to a float (6.556^2 / 4 to
    10.745284): in binary the two literals miss the double root by a rounding (3e-17 relative), which the e-folds of
    a long propagation amplify past the tolerance (a miss of 2e-8 after 27,700 e-folds), while the law as written has
    it exactly. Where the folded float is not the exact decimal product (0.25 * 1.6 * 1.6 is 0.6400000000000001), the
    law as written is not critical, and it is checked as written."""
    if D.plan2(d)["case"] != "double":
        return False
    terms = _as_written(d["terms"])
    try:                                                       # the restoring terms made again from the others
        made = D.critical([t for t in terms if t[0] != "u"], d["param"])
    except D.Unsolvable:
        return False
    return [t for t in made if t[0] == "u"] == [t for t in terms if t[0] == "u"]


def term_value(T, env):
    """A term ("T", sign, coefficient, [(base, exponent)]) written out from its data (not through expr.py)."""
    out = T[1] * coef_value(T[2])
    for b, a in T[3]:
        base = env[b[1]] if b[0] == "q" else _fn(b[1], mp(b[2]) * term_value(b[3], env))
        out *= _pow(base, env[a[1]] if isinstance(a, tuple) else mp(Fr(a)))
    _summand(out)
    return _real(out)


def _qid(x):
    return None if x is None else x[1]


# ---------------------------------------------------------------- the trajectory
class Context:
    """A draw's laws and their solutions under the generator's sign context (derive.execute), and the values of every
    quantity at one point (leaves given, intermediates bottom-up from their own laws)."""

    def __init__(self, tr, e=None):
        self.tr = tr
        self.rel, self.order = {}, []

        def collect(n):
            for q, sub in (n[2] if n[0] == "SUB" else []):
                self.rel[q] = sub[1] if sub[0] == "SUB" else sub
                self.order.append(q)
                collect(sub)
        collect(tr)
        root = tr[1] if tr[0] == "SUB" else tr
        self.root = root[1][1]
        self.rel[self.root] = root
        self.sol, self.xsol, self.ysol, self.tsol, self.sides, memo = {}, {}, {}, {}, {}, {}
        self.budget = {}                                       # steps left per law (check's cap); none: no limit
        self.deep_budget = {}                                  # the deep path rungs' own steps per law (_deep_path)
        self.critical = {}                                     # order-2 laws: critically damped as written
        D.start_signs(tr)                                      # execute's own start: the step angles may be negative
        try:                                                   # the same loop as derive.execute, keeping each law's solution
            for q in D.exec_order({q: self.rel[q] for q in self.order}, self.order):
                self.sol[q] = D.ex(self.rel[q])
                if self.rel[q][0] == "DIFF":
                    self.xsol[q] = D.ex(self.rel[q][3])
                self._dependent(q)
                memo[q] = D._resolve(self.sol[q], memo)
                if not X.positive(memo[q].n):
                    X.SIGNED.add(q)
            self.sol[self.root] = D.ex(root)
            self._dependent(self.root)
            self.e = D._resolve(self.sol[self.root], memo)
        finally:
            X.SIGNED.clear()
        if e is not None and self.e != e:
            raise AssertionError("the replayed execution differs from the draw's formula")
        self.needs = {}
        self.inputs = {q: (X.symbols(self.sol[q]) | X.symbols(self.xsol[q]) if q in self.xsol else X.symbols(self.sol[q]))
                       for q in self.sol}
        for q, n in self.rel.items():                          # what a law's check reads: its relation and its solution
            self.needs[q] = self.inputs[q] | set(D.quantities(n)) | {q}
        self.leaves = sorted(set().union(*self.inputs.values()) - set(self.sol)
                             | set(q for q in D.quantities(self.tr) if q not in self.sol))
        self.premises = D.premises(tr)                         # the sign assumptions its laws need (OUTSIDE)
        self.steps = D.approx_nodes(tr)                        # approximation steps: their angles' regimes, and the
        self.regime = {n[4]["angle"][1]: n[4] for n in self.steps}     # formula the parent relations give
        self.e_parent = None
        self.interval = None                                   # the angle's interval when checked at realized rows
        if self.steps:
            X.SIGNED.clear()
            self.e_parent = D.execute(D.map_approx(tr, lambda n: n[3]), angles=D.step_angles(tr))

    def _dependent(self, q):
        """An order-1 law: whether the sign of y0 - r (the start against the reference state, which picks the branch of
        an even root through the start) was unknown when it was solved (self.sides); solved for a parameter, also its
        solution for y (the same law in the dependent role, which the solver builds first and inverts for the
        parameter) and, where the solver has one, for t. The dependent solution also where a value check starts from
        it: an order-2 law in another role (its start at t = 0), an order-1 law solved for t whose constant is a phase
        (its start at t0). All in the solver's sign context."""
        n = self.rel[q]
        if n[0] == "R1" and n[3]["r"] is not None and not D.phase_start(n[3]):
            b0 = D.opt(n[3]["y0"], X.ZERO) - D.ex(n[3]["r"])
            if not (X.positive(b0.n) or X.positive((-b0).n)):
                self.sides[q] = True
        if n[0] == "R1" and n[2] == "parameter":
            self.ysol[q] = D.ex(("R1", n[3]["y"], "dependent", n[3]))
            try:
                self.tsol[q] = D.ex(("R1", n[3]["t"], "independent", n[3]))
            except (D.Unsolvable, X.NotIsolable, ZeroDivisionError):
                pass
        phase = n[0] == "R1" and D.phase_start(n[3])
        if n[2] == "independent" and phase or n[0] == "R2" and n[2] != "dependent":
            try:                                               # the start of the value check (_start1, _integrated2)
                self.ysol[q] = D.ex((n[0], n[3]["y"], "dependent", n[3]))
            except (D.Unsolvable, X.NotIsolable, ZeroDivisionError):
                pass

    def depends(self, q, s, seen=None):
        """Does quantity q depend on s through the laws of intermediates?"""
        seen = set() if seen is None else seen
        if q == s:
            return True
        if q not in self.sol or q in seen:
            return False
        seen.add(q)
        return any(self.depends(x, s, seen) for x in self.inputs[q])

    def values(self, leaves):
        """Every quantity's value at the leaves given; an intermediate that is not real there (and every law that
        needs it) is left out."""
        env, busy, failed = dict(leaves), set(), set()
        self.why = {}                                          # quantities whose own value was too large here

        def get(q):
            if q in env:
                return env[q]
            if q in failed:
                raise Skip
            if q in busy:
                raise AssertionError(f"cyclic laws at q{q}")
            busy.add(q)
            try:
                for x in self.inputs[q]:
                    get(x)
                try:
                    env[q] = value(self.sol[q].n, env)
                except TooLarge as ex:
                    self.why[q] = SMALL if isinstance(ex, TooSmall) else LARGE
                    raise
                except (Pole, ZeroDivisionError) as ex:
                    self.why[q] = POLE
                    raise Pole from ex
            except Skip:
                failed.add(q)
                raise
            finally:
                busy.discard(q)
            return env[q]
        for q in self.sol:
            try:
                get(q)
            except Skip:
                pass
        return env


def _d(f, x, n):
    """The n-th derivative of f at x by central differences with the step 2^-(prec + 10) max(|x|, 1): mpmath's own
    default, 2^-(prec + 10) whatever x is, where |x| <= 1, and a step relative to |x| above. A fixed step rounds away
    at large x (above about 2^(prec + 30), x plus the step is x at mpmath's working precision, and the derivative comes
    out 0); a relative step at a tiny x (10^-4000) is so small that f(x + h) - f(x) cancels below the working
    precision wherever f varies on a scale near 1, and the derivative comes out 0 again."""
    if n == 0:
        return f(x)
    if abs(x) <= 1:
        return mpmath.diff(f, x, n)
    return mpmath.diff(f, x, n, h=abs(x) * mpmath.ldexp(1, -mpmath.mp.prec - 10))


def _diff(ctx, q, env, var, n=1):
    f = (lambda x: value(ctx.sol[q].n, {**env, var: x}))
    return _real(_d(f, env[var], n))


def _diff2(ctx, q, env, a, b, order):
    """The mixed derivative d^i/da^i d^j/db^j of q's solution (order = (i, j)), each variable with its own step."""
    i, j = order
    inner = (lambda x: _d(lambda y: value(ctx.sol[q].n, {**env, a: x, b: y}), env[b], j))
    return _real(_d(inner, env[a], i))


# ---------------------------------------------------------------- rules: one per law kind
def _out_power(T, q):
    """The exponent of quantity q as a factor of term T (None: q is not a factor of T)."""
    for b, a in T[3]:
        if b == ("q", q) and not isinstance(a, tuple):
            return Fr(a)
    return None


def _cofactor(T, q):
    """Term T without its factor q^a (the one _out_power reads)."""
    for i, (b, a) in enumerate(T[3]):
        if b == ("q", q) and not isinstance(a, tuple):
            return (*T[:3], T[3][:i] + T[3][i + 1:])
    return T


def rule_balance(ctx, q, node, env):
    """Sum of terms = 0. Where q enters as q^a with an even denominator (sqrt(q) = rest), the solution extends the
    relation beyond the rest's sign, so the relation is compared as q^num = (-rest/S)^den, S the sum of the terms'
    cofactors of q^a (each term evaluated without that factor, so that the comparison also holds at q = 0)."""
    vals = [term_value(T, env) for T in node[3]]
    powers = {_out_power(T, q) for T in node[3]} - {None}
    if len(powers) == 1 and next(iter(powers)).denominator % 2 == 0:
        a = next(iter(powers))
        S = mpmath.fsum(term_value(_cofactor(T, q), env) for T in node[3] if _out_power(T, q) is not None)
        rest = [v for T, v in zip(node[3], vals) if _out_power(T, q) is None]
        if S == 0:
            raise Skip
        lhs, rhs = _pow(env[q], mp(a.numerator)), _pow(-mpmath.fsum(rest) / S, mp(a.denominator))
        scale = abs(lhs) + _pow(mpmath.fsum(abs(v) for v in rest) / abs(S), mp(a.denominator))
        return [("balance (rationalized)", lhs - rhs, scale)]
    return [("balance", mpmath.fsum(vals), mpmath.fsum(abs(v) for v in vals))]


# ---------------------------------------------------------------- does the premise have a real solution here?
def _exact(x):
    """A finite mpf as an exact Fraction (mpf.man_exp drops the sign)."""
    sign, man, exp, _ = mpmath.mpf(x)._mpf_
    v = Fr(int(man)) * Fr(2) ** int(exp)
    return -v if sign else v


def _poly_rem(a, b):
    """The remainder of polynomial a by b (coefficient lists, lowest degree first, exact)."""
    a = list(a)
    while len(a) >= len(b):
        f, k = a[-1] / b[-1], len(a) - len(b)
        for i, c in enumerate(b):
            a[i + k] -= f * c
        a.pop()
        while a and a[-1] == 0:
            a.pop()
    return a


def _variations(chain, x):
    """Sign changes of the Sturm chain at x (a Fraction, or +-1 for +-infinity as ("inf", sign))."""
    signs = []
    for poly in chain:
        if isinstance(x, tuple):
            v = poly[-1] * (x[1] ** (len(poly) - 1))
        else:
            v = sum(c * x ** i for i, c in enumerate(poly))
        if v:
            signs.append(v > 0)
    return sum(1 for u, w in zip(signs, signs[1:]) if u != w)


def _real_roots(P, lo, hi):
    """The number of distinct real roots of P (exact coefficients, lowest degree first, P(lo), P(hi) nonzero) in
    (lo, hi], by Sturm's theorem; lo, hi Fractions or ("inf", -1) / ("inf", 1)."""
    if len(P) < 2:                                             # a nonzero constant has no roots
        return 0
    chain = [P, [i * c for i, c in enumerate(P)][1:]]
    while len(chain[-1]) > 1:
        r = _poly_rem(chain[-2], chain[-1])
        if not r:
            break
        chain.append([-c for c in r])
    return _variations(chain, lo) - _variations(chain, hi)


def _balance_real(node, q, env, large):
    """Has the balance sum_i C_i q^a_i = 0 a real solution q at this point (the other quantities at their values)?
    q enters every term only as a power factor (the generator draws it so), so with m the lowest common denominator
    of the exponents and v = q^(1/m), the balance is a polynomial in v (times v^-k), whose real roots in q's domain
    (q >= 0 where an exponent is not an integer, as a power of a negative base is not real; q != 0 where an exponent
    is negative) Sturm's theorem counts exactly from the coefficients as evaluated. large: the formula is too large to
    evaluate here; then the balance counts as solvable only where each of its nonzero real solutions lies within the
    magnitudes the checker evaluates, 2^-(MAG_MAX - 1) to 2^(MAG_MAX - 1) (a solution too small is as far outside as one
    too large). None where q enters otherwise (a variable exponent, inside a function)."""
    coef = {}
    for T in node[3]:
        if any(b[0] != "q" and q in D.quantities(b) for b, _ in T[3]):
            return None
        a = _out_power(T, q)
        if a is None and q in D.quantities(T):
            return None
        a = a if a is not None else Fr(0)
        coef[a] = coef.get(a, 0) + _exact(term_value(T, {**env, q: mpmath.mpf(1)}))
    coef = {a: c for a, c in coef.items() if c != 0}
    if not any(a != 0 for a in coef):
        return None
    m = 1
    for a in coef:
        m = m * a.denominator // math.gcd(m, a.denominator)
    n = {int(a * m): c for a, c in coef.items()}
    k = min(n)
    if max(n) - k > 24:                                        # a degree Sturm's exact chain would take too long on
        return None
    P = [Fr(0)] * (max(n) - k + 1)
    for e, c in n.items():
        P[e - k] = c
    zero = k > 0                                               # v = 0 (q = 0) is a root only if every power is positive
    positive = m > 1
    big = Fr(2) ** ((MAG_MAX - 1) // m)
    roots = _real_roots(P, Fr(0), ("inf", 1)) + (0 if positive else _real_roots(P, ("inf", -1), Fr(0)))
    if not roots and not zero:
        return False
    if not large:
        return True
    within = _real_roots(P, 1 / big, big) + (0 if positive else _real_roots(P, -big, -1 / big))
    return within == roots and bool(roots or zero)


def _force_real(node, env):
    """Has the order-2 law y'' = Uc (y - r) + Vc y' + S (dependent role) a real solution of its declared case at this
    point? It is linear with constant coefficients, so a real solution through any real start exists for all t; the
    case the solver declared (from the terms' signs and the regime) is real where its condition holds at the
    coefficients' values: Vc != 0 (drag), -Uc > 0 (oscillation), Uc > 0 (hyperbolic), c0 - c1^2/4 > 0 (damped) or
    < 0 (two real roots), with c0 = -Uc, c1 = -Vc; the double root holds by construction; and Uc != 0 where a source
    sets the equilibrium. The law has no real solution where a coefficient, the source or the reference state r is
    not real itself: term_value raises Skip there, and the point stays undecided."""
    d = node[3]
    pl = D.plan2(d)
    case, G = pl["case"], pl["G"]
    sm = {k: mpmath.fsum(term_value(T, env) for T in G[k]) if k in G else None for k in ("u", "v", "src")}
    if d["r"] is not None:
        term_value(d["r"], env)
    Uc, Vc = sm["u"], sm["v"]
    if case == "free":
        return True
    if case == "drag":
        return Vc != 0
    if sm["src"] is not None and not Uc:
        return False
    if case == "osc":
        return -Uc > 0
    if case == "hyp":
        return Uc > 0
    if case == "double":
        return True
    disc = -Uc - Vc * Vc / 4
    return disc > 0 if case == "damped" else disc < 0


class Why(str):
    """A reason a point is skipped (UPSTREAM, OWN, ...), equal to it as a string, with a detail (.detail): why the
    premise was not decided, or what it found."""

    def __new__(cls, why, detail):
        out = super().__new__(cls, why)
        out.detail = detail
        return out


def _premise_real(ctx, q, node, env, large=False):
    """Where the law's formula is not real (or too large to evaluate, large) at a point: has the law itself (the
    premise) a real solution for its quantity there? True: yes, so the point is a fail; False or (False, why): no;
    None or (None, why): not decided. Balances are decided exactly (_balance_real), order-2 laws in the dependent
    role by the condition of their declared case (_force_real; too large is not decided for them), order-1 laws in
    the dependent and independent roles by integrating the law from its start (_rate1_real); the parameter role, the
    other roles of order-2 laws, rates and network states are not decided."""
    if node[0] == "BAL":
        return _balance_real(node, q, env, large)
    if node[0] == "R2" and node[2] == "dependent" and not large:
        return _force_real(node, env)
    if node[0] == "R1":
        return _rate1_real(ctx, q, node, env, large)
    return None, f"{node[0]} {node[2]}"


def _rate1_real(ctx, q, node, env, large=False):
    """Has an order-1 law a real solution through its start at the point? In the dependent role: does the solution
    exist up to t (it may blow up, go extinct or leave its domain on the way: paths.Law1.premise_t); solved for t: is
    the point's y on the solution at some time (premise_u). A start that is not real, or a path the integration does
    not decide (a branch point, a root of g for an even root of the rate, the step budget), is not decided. Where the
    formula is too large to evaluate (large), the dependent role's premise also needs the solution's value within the
    magnitudes the checker evaluates (paths.Law1.within, as _balance_real does for a balance's solutions)."""
    d, role = node[3], node[2]
    if role == "parameter" or large and role != "dependent":
        return None, f"R1 {role}"
    try:
        rv = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
        py, _ = D.plans(d)
        law = law1(d, env)
        u0, t0, _ = _start1(ctx, q, node, env, rv, py)
        with mpmath.workdps(PATH_DPS):
            if role == "dependent":
                out = law.premise_t(u0, t0, env[d["t"][1]], *(_branch1(ctx, q, node, env, t0) if law.even else (0,)))
                if large and out is True and not law.within(u0, t0, env[d["t"][1]], MAG_MAX - 1):
                    out = False, "beyond the magnitude bound"
            else:
                out = law.premise_u(u0, t0, env[d["y"][1]] - rv,
                                    *(_branch1(ctx, q, node, env, u0 + rv) if law.even else (0,)))
    except P.Undecided as ex:
        return None, ex.reason
    except (P.NotReal, KeyError):
        return None, "not real"
    return out


BRANCH_ZERO, BRANCH_UNREAD = "branch not read: rate 0 at the start", "branch not read: no formula rate at the start"


def _branch1(ctx, q, node, env, at):
    """(sign, why): the sign of the formula's own rate y' at the law's start, which picks which of the two solutions
    of an even numerator it follows: dy/dt at t = t0 (at) in the dependent role, dt/dy at y = y0 (at) solved for t
    (dt/dy has the sign of y'). 0 where it is not read, with the reason: the rate is 0 there (g(t0) = 0, a start both
    solutions leave at rate 0), or the formula has no real rate there."""
    var = node[3]["t" if node[2] == "dependent" else "y"][1]
    try:
        sg = _sgn(_real(_d(lambda v: value(ctx.sol[q].n, {**env, var: v}), at, 1)))
    except (Skip, ZeroDivisionError, KeyError):                # TooLarge included
        return 0, BRANCH_UNREAD
    return sg, BRANCH_ZERO


def _no_rate(node, env, d):
    """The exception for a point where the formula gives the rate y' as a division by exactly zero (dt/dy = 0): a
    Pole where the law's own rate is infinite there (a term (y - r)^a with a < 0 at y = r, or t^b with b < 0 at
    t = 0), a single point of the inputs that decides nothing about the formula; Skip (a rate that is not real)
    otherwise, which fails where the law has a real solution there."""
    if node[0] != "R1":
        return Skip()
    rv = term_value(d["r"], env) if d["r"] is not None else 0
    u, t = env[d["y"][1]] - rv, env[d["t"][1]]
    if any((a < 0 and u == 0) or (b < 0 and t == 0) for a, b, _ in d["terms"]):
        return Pole()
    return Skip()


def _vertical(d, env):
    """Is the law vertical at the point's coefficients (paths.Law1: written for dt/dy, p < 0, with a side that
    vanishes identically, so that dt/dy = 0 along its solution t = t0)? Only there does a formula's dt/dy = 0 read
    as the law's rate; elsewhere it is a division by exactly zero (_no_rate)."""
    if Fr(d["p"]) >= 0:
        return False
    try:
        return law1(d, env).vertical
    except P.Undecided:
        return False


def _rates(ctx, q, node, env, d):
    """(y, t, y', y'' or None) along the solution, from the law's solution for its slot quantity."""
    y, t, role = d["y"][1], d["t"][1], node[2]
    second = node[0] == "R2"
    if role == "dependent":
        y1 = _diff(ctx, q, env, t)
        y2 = _diff(ctx, q, env, t, 2) if second else None
    elif role == "independent":
        T1 = _diff(ctx, q, env, y)
        if T1 == 0 and not second and _vertical(d, env):      # dt/dy = 0 is the vertical law's own rate (y'
            return env[y], env[t], mpmath.inf, None            # infinite), which (y')^p, p < 0, reads as 0
        if T1 == 0:
            raise _no_rate(node, env, d)
        y1 = 1 / T1
        y2 = -_diff(ctx, q, env, y, 2) / T1 ** 3 if second else None
    else:
        Pt, Py = _diff2(ctx, q, env, t, y, (1, 0)), _diff2(ctx, q, env, t, y, (0, 1))
        if Py == 0:
            raise _no_rate(node, env, d)
        y1 = -Pt / Py
        y2 = None
        if second:
            Ptt, Pty, Pyy = (_diff2(ctx, q, env, t, y, o) for o in ((2, 0), (1, 1), (0, 2)))
            y2 = -(Ptt + 2 * Pty * y1 + Pyy * y1 * y1) / Py
    return env[y], env[t], y1, y2


def rule_rate1(ctx, q, node, env):
    """(dy/dt)^p = RHS along the solution, and the start: y(t0) = y0 (dependent role, and a law solved for a
    parameter, through its solution for y, which the parameter's solution must invert), t(y0) = t0 (independent
    role). A rate law that misses past the time its solution reaches the reference state (extinction) is named so
    (_extinct)."""
    d = node[3]
    yv, tv, y1, _ = _rates(ctx, q, node, env, d)
    rv = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
    parts = [term_value(T, env) * _pow(yv - rv, mp(a)) * _pow(tv, mp(b)) for a, b, T in d["terms"]]
    p = Fr(d["p"])
    lhs = _real(y1 ** p.numerator)
    rhs = _real(mpmath.fsum(parts) ** p.denominator)
    law = (RATE_LAW, lhs - rhs, abs(lhs) + mpmath.fsum(abs(x) for x in parts) ** p.denominator)
    py, _ = D.plans(d)
    role = node[2]
    y0 = env[d["y0"][1]] if d["y0"] is not None else mpmath.mpf(0)
    t0 = env[d["t0"][1]] if d["t0"] is not None else mpmath.mpf(0)
    ysol = ctx.sol[q] if role == "dependent" else ctx.ysol.get(q)
    if not _holds(law[1], law[2]) and ysol is not None and not D.phase_start(d) and _reaches(d) and \
            _extinct(ysol, d, env, rv, t0):
        law = (RATE_EXTINCT,) + law[1:]
    out = [law]
    if role == "parameter":
        out.append(_inverse(ctx, q, d, env, yv, tv))
    if not D.phase_start(d):                                   # the constant is an initial value: y(t0) = y0
        if role == "independent":
            at = value(ctx.sol[q].n, {**env, d["y"][1]: y0})
            out.append(("initial value", at - t0, abs(at) + abs(t0)))
        else:
            at = value(ysol.n, {**env, d["t"][1]: t0})
            out.append(("initial value", at - y0, abs(at) + abs(y0) + abs(rv)))
    out.append(_integrated1(ctx, q, node, env, rv, py))
    return out


VALUE = "integrated value"
RATE_LAW = "rate law"
RATE_EXTINCT = RATE_LAW + " past extinction"   # a rate-law miss past the time the formula reaches its reference
RESTS = RATE_EXTINCT + ": the solution rests at its reference state, the formula does not"   # one outside a premise
NO_SOLUTION = (VALUE + " past blow-up", VALUE + " past domain end")   # the integrator finds that the
#                                                                       solution through the start ended before t
PATH_DPS = 50      # digits of the path integrals (their inputs keep the digits they were computed at)
PATH = {"deep": None}   # while set, the order-1 value check's path integrals take these digits instead (_deep_path)


def law1(d, env):
    """The law at the point's coefficient values as paths.Law1: f(u) = sum_a C_a u^a and g(t) = sum_b C_b t^b, the
    coefficients of equal exponents summed (the law is separable by construction: one side is a single power)."""
    As = {Fr(a) for a, _, _ in d["terms"]}
    Bs = {Fr(b) for _, b, _ in d["terms"]}
    side = {}
    for a, b, T in d["terms"]:
        side.setdefault(Fr(a) if len(Bs) == 1 else Fr(b), []).append(term_value(T, env))
    sums = {k: mpmath.fsum(v) for k, v in side.items()}
    if len(Bs) == 1:
        return P.Law1(sums, {Bs.pop(): mpmath.mpf(1)}, 1 / Fr(d["p"]))
    if len(As) == 1:
        return P.Law1({As.pop(): mpmath.mpf(1)}, sums, 1 / Fr(d["p"]))
    raise P.Undecided("not separable")


def _start1(ctx, q, node, env, rv, py):
    """(u0, t0, |y0| + |r|): the law's start, y0 - r at t0. For a constant that is a phase (phase_start), y0 is the
    dependent solution's value at t0."""
    d = node[3]
    t0 = env[d["t0"][1]] if d["t0"] is not None else mpmath.mpf(0)
    if not D.phase_start(d):
        y0 = env[d["y0"][1]] if d["y0"] is not None else mpmath.mpf(0)
    else:
        sol = ctx.sol[q] if node[2] == "dependent" else ctx.ysol.get(q)
        if sol is None:
            raise P.Undecided("no start")
        try:
            y0 = value(sol.n, {**env, d["t"][1]: t0})
        except (Skip, ZeroDivisionError):                      # TooLarge included
            raise P.Undecided("no start") from None
    return y0 - rv, t0, abs(y0) + abs(rv)


def _integrated1(ctx, q, node, env, rv, py):
    """The value check of an order-1 law (paths.Law1.check): the point lies on the law's solution through its start,
    found by integrating the separated law from the start (independently of the solver's integral table and its
    inversion). A rate law and its start hold at every point of a formula that jumps from one solution to another
    where its own values are not evaluated (a step of exp(K s) exp(-K s) with s a sign switch, say); this check reads
    the formula's value against the start at every point. Returns the check (VALUE, residual, scale); a point past
    the time the solution blows up or leaves its domain (VALUE past blow-up / domain end, counted apart) or goes
    extinct (VALUE past extinction, as the rate law's); (VALUE, reason) where the path does not decide the point.
    Solved for t, a point whose y the solution never reaches from the start on (beyond an obstacle it does not pass,
    past its end, or only before the start) has no time on the law at all: counted apart (VALUE past NEVER_REACHED);
    one it reaches, at another time than the formula's (past its end, or before the start, say), is a miss."""
    d = node[3]
    try:
        law = law1(d, env)
        u0, t0, du0 = _start1(ctx, q, node, env, rv, py)
        yv, tv = env[d["y"][1]], env[d["t"][1]]
        with mpmath.workdps(max(PATH_DPS, PATH["deep"] or 0)):
            branch = _branch1(ctx, q, node, env, u0 + rv) if law.even and node[2] == "independent" else (0,)
            if node[2] == "independent" and _before(tv, t0):    # a time before the start: outside the premises
                reached = law.premise_u(u0, t0, yv - rv, *branch)
                if reached is not True:                         # not reached from the start on: no time for the point
                    return (f"{VALUE} past {NEVER_REACHED}", mpmath.mpf(1), mpmath.mpf(1))
                return (VALUE, mpmath.mpf(1), mpmath.mpf(1))    # reached after the start: the formula's time is wrong
            out = law.check(u0, t0, yv - rv, tv, abs(yv) + abs(rv), du0, TOL)
            if SIDES["log"] is not None:                        # which side of the law's obstacles (_obstacle_moves)
                SIDES["log"].append(BEYOND if out == ("beyond", P.OBSTACLE) else WITHIN if out[0] == "value" else None)
            if node[2] == "independent" and out[0] in ("past", "beyond"):   # is the point's y reached at all?
                reached = law.premise_u(u0, t0, yv - rv, *branch)
                if reached is not True:                         # never: the law has no time for the point
                    return (f"{VALUE} past {NEVER_REACHED}", mpmath.mpf(1), mpmath.mpf(1))
                out = ("beyond", None)                          # reached, at another time than the formula's
    except P.Undecided as ex:
        return (VALUE, ex.reason)
    except P.NotReal:
        return (VALUE, "value at a root")
    if out[0] == "past":
        return (f"{VALUE} past {out[1]}", mpmath.mpf(1), mpmath.mpf(1))
    EQUI["last"] = (ctx, q, node, env, py, yv)                 # a miss, or a value a floor may still decide: the
    if out[0] == "beyond":                                     # point's start, for _deep_path (_equilibrium_start)
        return (VALUE, mpmath.mpf(1), mpmath.mpf(1))
    return (VALUE, out[1], out[2])


EQUI = {"last": None, "law": None}   # the law, point and formula value of the last order-1 value check
#                                     (_integrated1, _deep_path), and the law _check is settling (_equilibrium_start)
EQUILIBRIUM = "start at an equilibrium within the digits"   # a value miss the path cannot leave its start for


def _equilibrium_start(probe, digits):
    """The reason a value miss is not decided where the law's start lies on an equilibrium of its rate within the
    digits of the path integrals (digits), or None. The path from such a start reads the rate there as 0, cannot
    leave, and puts every other y past the start's end or never reached, while the solution leaves after a time of
    order log(1 / distance) / rate' (a phase start A tanh(phi) at phi = -23,333 lies within 2 e^-46,667 of -A, and
    the solution leaves it by t of order 1e-485). Measured at the point: the rate's terms at the start, |sum| / sum
    of |terms|, the law's coefficients, its reference state and its start evaluated again at 4, 16, ... times the
    digits, at most MAX_DPS, until the sum is resolved (nonzero at those digits). Not decided only where that
    distance is resolved, so the start is not the law's equilibrium (a start the digits up to MAX_DPS put on it is
    one, and its miss stays), lies below 10^-digits, and the formula's value at the point is not the start's (a
    formula that stays at its start is a constant one, and its miss stays). The reason names the distance and the
    digits. Only for the law being settled (EQUI["law"], set by _check): a probe of any other law keeps the miss."""
    ctx, q, node, env, py, yv = probe
    if q != EQUI["law"]:                                       # a probe left by another law's check: the miss stays
        return None
    d = node[3]
    dps = 4 * digits
    while True:
        try:
            with mpmath.workdps(dps):
                law = law1(d, env)
                if law.f is None or law.E < 0:                 # (dt/dy = 0 there: the solution leaves at once)
                    return None
                rv = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
                u0 = _start1(ctx, q, node, env, rv, py)[0]
                parts = [c * _pow(u0, mp(k)) if k else c for k, c in law.f.terms]
                rate, scale = abs(mpmath.fsum(parts)), mpmath.fsum(abs(x) for x in parts)
                if not scale:
                    return None
                if rate > scale * mpmath.mpf(10) ** (20 - dps):    # resolved at these digits
                    rel, uv = rate / scale, yv - rv
                    break
        except (Skip, ZeroDivisionError, P.Undecided, P.NotReal):  # TooLarge included: not measured
            return None
        if dps >= MAX_DPS:                                     # on the equilibrium as far as any digits tell
            return None
        dps = min(4 * dps, MAX_DPS)
    if rel >= mpmath.mpf(10) ** -digits:                       # the path resolves the start: the miss stands
        return None
    if abs(uv - u0) <= mpmath.mpf(10) ** -digits * (abs(uv) + abs(u0)):   # the formula stays at its start
        return None
    return f"{EQUILIBRIUM}: 10^{int(mpmath.floor(mpmath.log10(rel)))} of its rate's terms, path digits {digits}"


NO_COEFFICIENT = "no coefficient value"   # a point no value of the law's coefficient puts on its solution
NEVER_REACHED = "never reached"           # solved for t: a point's y the solution through the start never reaches
UNMEASURED = "floor unmeasured: "         # a miss whose float floor no move measured, with the moves' reasons
SCALED_SATURATES = "scaled move saturates"   # ... or whose smaller move, scaled back to the literal's rounding, reaches
#                                             SATURATED of the scale (_small_move_floor)
BELOW_ROUNDING = "below the literal's rounding"   # ... or which misses by more than the smaller move as measured but
#                                                   less than scaled back (_small_move_floor)


def _float_open(c):
    """Is c a miss its float floor leaves undecided (the floor spans the scale, or no move measured it)?"""
    return len(c) == 2 and (c[1] == "float" or str(c[1]).startswith(UNMEASURED))


def _coefficient(ctx, q, leaves, res):
    """A law solved for a coefficient whose value check still misses at the point (after more digits and its float
    floor), or that its float floor leaves undecided: is there a value of the coefficient that puts the point on the
    law's solution through the start? Where the formula's value is within TOL of such a value (order 1, _backward1),
    the check holds by that backward error. Where there is one and the formula's is not near it, the formula gives the
    wrong one, and the miss stays a fail (an undecided check stays undecided). Where there is none, the premise has no
    solution at the point: the formula is real where no coefficient is, and the point is counted apart (VALUE past
    NO_COEFFICIENT), as a value past a blow-up is. Where that is not decided, the miss is not decided either (never a
    pass). Decided once per point, at the working precision, within the law's step budget."""
    n = ctx.rel[q]
    miss = [i for i, c in enumerate(res) if c[0] == VALUE and (len(c) > 2 and not _ok(c) or _float_open(c))] \
        if isinstance(res, list) else []                       # a miss, or a check its float floor leaves undecided
    if not miss:
        return res
    on, TRACK["on"] = TRACK["on"], False
    P.STEPS["left"] = ctx.budget.get(q)
    try:
        with mpmath.workdps(DPS):
            env = ctx.values({x: mp(v) for x, v in leaves.items()})
            exists = (_coefficient1 if n[0] == "R1" else _coefficient2)(ctx, q, n, env)
            back = _backward1(n, env, exists) if isinstance(exists, list) else None
        why = "coefficient not decided"
    except P.Undecided as ex:                                  # the step budget is spent
        exists, why, back = None, ex.reason, None
    except (Skip, ZeroDivisionError, KeyError):
        exists, why, back = None, "coefficient not decided", None
    finally:
        TRACK["on"] = on
        if q in ctx.budget:
            ctx.budget[q] = P.STEPS["left"]
        P.STEPS["left"] = None
    if back is not None:                                       # the formula's value is within TOL of one that reaches
        return [back if i in miss else c for i, c in enumerate(res)]
    if exists:
        return res
    out = list(res)
    for i in miss:
        out[i] = (f"{VALUE} past {NO_COEFFICIENT}", mpmath.mpf(1), mpmath.mpf(1)) if exists is False else (VALUE, why)
    return out


def _coefficient1(ctx, q, node, env):
    """Order 1 (see _coefficient): the values of C that put the point on a solution (a non-empty list), False, or None
    (not decided). Decided where the law is a single power,
    y'^p = C u^a t^b, from a start given as data (not a phase): C is affine in the coefficient (a factor of the first
    term's), so it takes every real value as the coefficient does, and the obstacles of f (all at u = 0) do not move
    with it. A point beyond one of them from the start is on no solution through the start. Otherwise the relation
    C^-E Phi_1(u) = Gamma_1(t) (|C| for an even numerator, of either sign) gives every candidate for C, and the point
    is on a solution iff one of them passes the value check. Laws of several powers are not decided."""
    d = node[3]
    rv = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
    py, _ = D.plans(d)
    As, Bs = {Fr(a) for a, _, _ in d["terms"]}, {Fr(b) for _, b, _ in d["terms"]}
    if len(As) > 1 or len(Bs) > 1 or D.phase_start(d):
        return None
    u0, t0, du0 = _start1(ctx, q, node, env, rv, py)
    yv, t = env[d["y"][1]], env[d["t"][1]]
    u, du = yv - rv, abs(yv) + abs(rv)
    a, b, E = As.pop(), Bs.pop(), 1 / Fr(d["p"])
    one = mpmath.mpf(1)
    with mpmath.workdps(PATH_DPS):
        unit = P.Law1({a: one}, {b: one}, E)
        if u == u0 or t == t0:
            return None
        if unit.obstacle(u0, 1 if u > u0 else -1, upto=u) is not None:
            return False                                       # beyond u = 0 from the start, whatever C is
        phi, path = unit.f.integral(u0, u), unit._gpath(t0, t)
        if path is None or not phi or not path[0] or not mpmath.isfinite(phi):
            return None
        x, e = path[0] / phi, -1 / mp(E)                       # C^-E = x (|C|^-E = |x| for an even numerator)
        if unit.even:
            mags = [abs(x) ** e]
        elif E.denominator == 1 and E % 2 == 0:
            mags = [x ** e] if x > 0 else []
        else:
            mags = [mpmath.sign(x) * abs(x) ** e]
        signs = (1, -1) if unit.even or (E.denominator == 1 and E % 2 == 0) else (1,)
        found = []
        for m in mags:
            for sg in signs:
                C = sg * m
                if not C or not mpmath.isfinite(C):
                    continue
                out = P.Law1({a: C}, {b: one}, E).check(u0, t0, u, t, du, du0, TOL)
                if out[0] == "value" and _holds(out[1], out[2]):
                    found.append(C)
    return found or False


def _backward1(node, env, Cs):
    """The coefficient's backward error for an order-1 value check that misses (_coefficient), as the inverse check
    has (_backward): the law's single power has the coefficient C, affine in the law's coefficient p where p is a
    factor of one term, to the first power; each C that puts the point on a solution through the start (Cs, from
    _coefficient1) gives the p* that does. The composition can be ill-conditioned where the formula is not: a rate
    that cancels 10^27 to 10^6 carries the rounding of a folded float literal (1 / 1.1 as a float) at its whole size,
    and the solution through the start with it misses the point by everything. Where the formula's p is within TOL of
    a p*, the check (VALUE, p - p*, |p| + |p*|) holds; else None."""
    d, p = node[3], node[3]["param"][1]
    hit = [T for _, _, T in d["terms"] if any(b == ("q", p) for b, _ in T[3])]
    if len(hit) != 1 or [x for b, x in hit[0][3] if b == ("q", p)] != [1]:
        return None
    alpha = term_value(hit[0], {**env, p: mpmath.mpf(1)})
    beta = mpmath.fsum(term_value(T, env) for _, _, T in d["terms"] if T is not hit[0])
    if not alpha or not mpmath.isfinite(alpha):
        return None
    for C in Cs:
        ps = (C - beta) / alpha
        c = (VALUE, env[p] - ps, abs(env[p]) + abs(ps))
        if _ok(c):
            return c
    return None


def _inverse(ctx, q, d, env, yv, tv):
    """The parameter's value at the point puts the point on the law's solution through the start: the solution for y
    there gives the point's y, or the solution for t (where the solver has one) gives its t. Either direction may be
    the one that is a function along the whole solution (t(y) is, for dt/dy = k (y - r), on both sides of r). A point
    where one direction misses and the other is not real or not finite there (a parameter of exactly 0, say) is left
    undecided (Skip).

    Where a direction misses, it is judged by the parameter's backward error instead (_backward): how far the
    parameter's value must move to put the point on that solution. The composition can be ill-conditioned where the
    parameter's formula is not: a formula that holds its parameter to the rounding of a float literal (1/c folded to
    a float, say) can give a solution for y that is off by its whole size, where the solution subtracts two nearly
    equal terms that the parameter enters (c p - K with K far above c p - K).

    A rate fixed only up to its sign ((dy/dt)^k = RHS with k even) has two solutions through the start, of either
    sign of dy/dt; the solver's is the one with the positive root, and a parameter's formula found through it (in y^2,
    say) serves both. Where the law is autonomous (its right-hand side holds no t), the other solution is the solver's
    reflected in time about t0, y(2 t0 - t), and a point it reaches is counted as "inverse (other branch)" where the
    reflected solution also follows the law there (_reflection)."""
    res, open_ = [], False
    p, tq = d["param"][1], d["t"][1]
    t0 = env[d["t0"][1]] if d["t0"] is not None else mpmath.mpf(0)
    mirror = Fr(d["p"]).numerator % 2 == 0 and all(b == 0 for _, b, _ in d["terms"])
    for sol, s, v in ((ctx.ysol[q], d["y"][1], yv), (ctx.tsol.get(q), tq, tv)):
        if sol is None:
            continue
        try:
            at = value(sol.n, env)
        except (Skip, ZeroDivisionError):
            open_ = True
            continue
        res.append(("inverse", at - v, abs(at) + abs(v)))
        if _holds(at - v, res[-1][2]):
            return res[-1]
        back = _backward(sol, env, p, at - v, v)
        if back is not None and _ok(back):
            return back
        if mirror:
            try:
                other = _reflection(ctx, q, d, sol, env, s == tq, t0, tv, v)
            except (Skip, ZeroDivisionError):
                continue
            if other is not None:
                return other
    if not res or open_:
        raise Skip
    return res[0]


def _reflection(ctx, q, d, sol, env, for_t, t0, tv, v):
    """The point on the other solution through the start of an autonomous law with an even rate power: the solver's
    solution reflected in time about t0, y(2 t0 - t) for the solution for y, 2 t0 - t(y) for the solution for t (tv:
    the point's t, v: the point's value of the direction). Two checks: the reflected solution meets the point, and its
    own residual (_own_residual) holds there: the solver's solution at the reflected point follows its own branch,
    dy/dt = +RHS^(1/k), so that a point past the reflected solution's zero (where it rises again, a solution of the
    squared law only through y = r) is not on it. Each has its own float floor (_reflection_floor). Returns the check
    to report: "inverse (other branch)" where both hold, the own residual (failing) where only the first does, None
    where the point is not on the reflected solution."""
    tq = d["t"][1]

    def checks(env):
        other = 2 * t0 - value(sol.n, env) if for_t else value(sol.n, {**env, tq: 2 * t0 - tv})
        return (other - v, abs(other) + abs(v)), _own_residual(sol, d, env, for_t, t0, tv)
    (m, ms), (o, os_) = checks(env)
    fm = fo = 0
    if not (_holds(m, ms) and _holds(o, os_)) and not JITTER["eps"]:
        try:
            fm, fo = _reflection_floor(ctx, q, env, checks, m, o, ms, os_)
        except FloatCapped:                                    # not measured: whether the point is on it is open
            return ("inverse (other branch)", "float")
    if isinstance(fm, str):                                    # no floor measured: whether it is on it is open
        return ("inverse (other branch)", UNMEASURED + fm)
    if not _holds(m, ms, fm):
        return None
    if isinstance(fo, str):
        return ("inverse (other branch): own residual", UNMEASURED + fo)
    if not _holds(o, os_, fo):
        return ("inverse (other branch): own residual", o, os_, fo)
    return ("inverse (other branch)", m, ms, fm)


def _own_residual(sol, d, env, for_t, t0, tv):
    """The residual of the root form dy/dt = +RHS^(1/k) of the law (dy/dt)^k = RHS^j (the solver's branch, of the
    positive root) for the solver's solution at the reflected point: at y(2 t0 - t) for the solution for y (where the
    reflected solution has the opposite rate, -dy/dt, and so follows the law's other root), at the point's y for the
    solution for t (dy/dt = 1 / (dt/dy)). Skip where the right-hand side's root is not real there."""
    yq, tq, pw = d["y"][1], d["t"][1], Fr(d["p"])
    rv = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
    if for_t:
        yat = env[yq]
        slope = _real(_d(lambda y: value(sol.n, {**env, yq: y}), yat, 1))
        if not slope:
            raise Skip
        rate = 1 / slope
    else:
        s = 2 * t0 - tv
        yat = value(sol.n, {**env, tq: s})
        rate = _real(_d(lambda x: value(sol.n, {**env, tq: x}), s, 1))
    parts = [term_value(T, env) * _pow(yat - rv, mp(a)) for a, _, T in d["terms"]]
    root = _pow(_real(mpmath.fsum(parts) ** pw.denominator), mp(Fr(1, pw.numerator)))
    return rate - root, abs(rate) + mpmath.fsum(abs(x) for x in parts) ** mp(Fr(pw.denominator, pw.numerator))


def _float_moves(measure, valid=lambda r: True, shrink=FLOAT_SHRINK):
    """measure() with every float literal moved by FLOAT_EPS / s, once per pattern of directions, keeping the results
    that evaluate (no Skip) and are valid; for the first s in FLOAT_SHRINK at which any is kept. Returns (results, s);
    a floor is the largest move of a residual over them, read against the literal's own rounding, FLOAT_EPS /
    ROUNDING, where s is larger (_small_move_floor). Where a value is steep in a literal (sin of an argument near
    10^16, which 9 ulp of a literal turn by a few radians), every pattern at FLOAT_EPS can take a value out of its
    domain or the check onto another branch; a smaller move then measures the float error, at most the literal's own
    rounding. ([], 1) where no move evaluates. Each
    evaluation counts against the draw's FLOAT_CAP; past it FloatCapped."""
    for s in shrink:
        out = []
        for pattern in range(FLOAT_PATTERNS):
            if FLOAT_EVALS["cap"] is not None and FLOAT_EVALS["n"] >= FLOAT_EVALS["cap"]:
                raise FloatCapped
            FLOAT_EVALS["n"] += 1
            JITTER["eps"], JITTER["pattern"] = FLOAT_EPS / s, pattern
            try:
                r = measure()
            except (Skip, ZeroDivisionError):                 # TooLarge included
                continue
            finally:
                JITTER["eps"], JITTER["pattern"] = 0, 0
            if valid(r):
                out.append(r)
        if out:
            return out, s
    return [], 1


def _reflection_floor(ctx, q, env, checks, m, o, ms, os_):
    """The float floors of the two reflected-branch checks: the largest move of each residual over FLOAT_PATTERNS
    patterns in which every float literal of the coefficient's formula (its value at the point is evaluated again) and
    of the solution moves by FLOAT_EPS (_float_moves; where no pattern evaluates there, a smaller move, read against
    the literal's own rounding as in _settle). The reflected solution subtracts nearly equal terms where the
    formula holds the coefficient to a float's rounding (1/c folded to a float with c a literal of the law), as the
    principal direction does (_backward). Each floor is read as in _settle (_small_move_floor), against its check's
    residual and scale (m, ms; o, os_): a floor, or the reason it is not measured (a string)."""
    moves, s = _float_moves(lambda: checks({**env, q: value(ctx.sol[q].n, env)}))
    fm = max((abs(mj - m) for (mj, _), _ in moves), default=mpmath.mpf(0))
    fo = max((abs(oj - o) for _, (oj, _) in moves), default=mpmath.mpf(0))
    return _small_move_floor(fm, s, m, ms), _small_move_floor(fo, s, o, os_)


def _small_move_floor(move, s, res, scale):
    """The float floor of a check with residual res and scale from its largest move under the patterns at FLOAT_EPS / s
    (_float_moves), or the reason it is not measured (a string, after UNMEASURED). At s = 1 the move itself. At
    s > ROUNDING (where no pattern at FLOAT_EPS evaluates, near a domain's edge), the move is of a literal moved by less
    than its own rounding, about FLOAT_EPS / ROUNDING: the miss holds within the move as measured; scaled back to the
    rounding (s / ROUNDING times) the move is what that rounding may move the residual, so a miss beyond the scaled
    move fails, and one between the two is not decided (BELOW_ROUNDING): a scaled move assumes the residual linear in
    the literal, which a bounded steep term is not, so it can pass a wrong formula. Where the scaled move reaches
    SATURATED of the scale it bounds nothing (SCALED_SATURATES), unless the check holds without a floor."""
    if s <= ROUNDING or _holds(res, scale):
        return move
    scaled = move * mpmath.mpf(s) / ROUNDING
    if scaled >= SATURATED * scale:
        return SCALED_SATURATES
    if _holds(res, scale, move):
        return move
    return BELOW_ROUNDING if _holds(res, scale, scaled) else scaled


BACKWARD_STEPS = 6   # Newton steps in log|sol| at most, after the first step in sol, for a backward error (_backward)


def _backward(sol, env, p, miss, v):
    """The parameter's backward error for a direction that misses by `miss`: the value p* of the parameter that puts
    the point on that solution (|sol(p*) - v| within TOL), found by Newton steps from the parameter's value; then the
    check (inverse, p - p*, |p| + |p*|), which holds where p* is within TOL of the parameter's value.

    The first step is in sol itself, step = miss / (d sol / d p). Where it does not land and sol and v have one sign,
    up to BACKWARD_STEPS more are taken in log|sol| - log|v|: a solution exponential in the parameter (y0 exp(t k(p)))
    is linear there, while in sol a step from a point the composition puts off by a factor of 100 lands nowhere near.
    That is where the composition is ill-conditioned and the formula is not: a rate that cancels 10^12 to 10^-4 carries
    the rounding of a folded float literal (1 / 6.67 as a float) at a factor of e^5 in y, while the parameter's own
    formula is right to 1e-16. Each step must reduce |log|sol| - log|v||, and keep sol's sign; where one does not, the
    miss stands. None where a derivative is not real, finite and nonzero, a step does not reduce the residual, or no
    step lands."""
    pv = env[p]

    def at(x):
        return value(sol.n, {**env, p: x})

    try:
        slope = _real(_d(at, pv, 1))
        if not slope or not mpmath.isfinite(slope):
            return None
        x = pv - miss / slope
        landed = at(x)
        if _holds(landed - v, abs(landed) + abs(v)):
            return ("inverse", pv - x, abs(pv) + abs(x))
        y0 = v + miss                                          # the direction's value at the parameter's value
        if not v or not y0 or (y0 > 0) != (v > 0):
            return None
        x, res = pv, mpmath.log(abs(y0)) - mpmath.log(abs(v))
        for _ in range(BACKWARD_STEPS):
            slope = _real(_d(lambda u: mpmath.log(abs(at(u))), x, 1))
            if not slope or not mpmath.isfinite(slope):
                return None
            x = x - res / slope
            landed = at(x)
            if not landed or (landed > 0) != (v > 0):
                return None
            if _holds(landed - v, abs(landed) + abs(v)):
                return ("inverse", pv - x, abs(pv) + abs(x))
            new = mpmath.log(abs(landed)) - mpmath.log(abs(v))
            if abs(new) >= abs(res):                           # a step that does not reduce the residual: the miss
                return None                                    # stands
            res = new
    except (Skip, ZeroDivisionError):
        return None
    return None


EXTINCT = mpmath.mpf(10) ** -10     # |y - r| at the extinction time, relative to its values at the ends of [t0, t]
STILL = 3                           # decades in a row at which the scan's solution equals its value at the end


def _reaches(d):
    """Can a solution of (dy/dt)^p = sum c_k (y - r)^a_k t^b_k reach the reference state r in finite time and stay
    there, so that a formula continued past it is extinction rather than a wrong formula? The rate RHS^(1/p) must
    vanish at y = r (every a_k / p > 0: y = r is then a solution too), and its leading power near r, e = a_k / p
    (the smallest for p > 0, the largest for p < 0), must be below 1, where the time to reach r, the integral of
    dy / (y - r)^e, is finite. A rate with a term that does not vanish at r (dy/dt = -k, a = 0) passes through r
    and follows the law on the other side, and one with e >= 1 approaches r without reaching it."""
    p = Fr(d["p"])
    es = []
    for a, _, _ in d["terms"]:
        if isinstance(a, tuple):
            return False
        es.append(Fr(a) / p)
    if not es or min(es) <= 0:
        return False
    return (min(es) if p > 0 else max(es)) < 1


def _extinct(ysol, d, env, rv, t0):
    """Does the solution y(s) reach the reference state r (y - r = 0) strictly between t0 and the point's t? Then a
    rate law that misses at t misses past the extinction time: the solution of a decay that reaches its reference in
    finite time, continued past it, where the formula no longer follows the rate law (it rises again, as
    (sqrt(y0) - k t / 2)^2 from dy/dt = -k sqrt(y)). Asked only where the law can reach r (_reaches). Both ends must
    be clear of zero (a solution that starts at its reference state has not reached it). Found as a sign change of
    y - r between the ends or between points of a scan of the interval, or as a minimum of |y - r| inside it that is
    zero within EXTINCT of its values at the ends. The scan spaces its points evenly and also geometrically towards
    each end, a decade at a time, down to the working precision: until the point equals the end, or the solution there
    has equalled its value at the end within 10^-(DPS - 2) for STILL decades in a row (DPS, not the digits of a
    precision rung, so that the scan is as long at 2,000 digits as at 40). A fast decay reaches its reference within a
    tiny fraction of the interval after t0 (10^-5000 of it, say, where t0 = 0). Its values are not tracked for the
    precision rung (_magnitude): the scan decides where y - r reaches zero, and the values it passes on the way (near
    a pole, say) are not the check's."""
    on, TRACK["on"] = TRACK["on"], False
    try:
        return _scan(ysol, d, env, rv, t0)
    finally:
        TRACK["on"] = on


def _towards(u, end, toward, width, uend):
    """Scan points end + toward * 10^-k * width for k = 1, 2, ... down to the working precision (_extinct)."""
    out, still, eps, k = [], 0, mpmath.mpf(10) ** (2 - DPS), 1
    while True:
        x = end + toward * mpmath.mpf(10) ** -k * width
        if x == end:
            return out
        P.tick()
        ux = u(x)
        out.append((x, ux))
        still = still + 1 if ux is not None and abs(ux - uend) <= eps * abs(uend) else 0
        if still >= STILL:
            return out
        k += 1


def _scan(ysol, d, env, rv, t0):
    tq = d["t"][1]
    lo, hi = sorted((mp(t0), mp(env[tq])))
    if lo == hi:
        return False

    def u(s):
        try:
            return value(ysol.n, {**env, tq: s}) - rv
        except Skip:
            return None
    ua, ub = u(lo), u(hi)
    if ua is None or ub is None or not ua or not ub:
        return False
    zero = EXTINCT * min(abs(ua), abs(ub))
    width = hi - lo
    scan = [(lo, ua), (hi, ub)] + [(lo + mpmath.mpf(i) / 64 * width, None) for i in range(1, 64)]
    scan = [(x, ux if ux is not None or x in (lo, hi) else u(x)) for x, ux in scan]
    scan += _towards(u, lo, 1, width, ua) + _towards(u, hi, -1, width, ub)
    scan = sorted(((x, ux) for x, ux in scan if ux is not None and lo <= x <= hi), key=lambda p: p[0])
    for (x1, u1), (x2, u2) in zip(scan, scan[1:]):
        if u1 * u2 < 0 and _crosses_zero(u, x1, u1, x2, u2, zero):
            return True
    k = min(range(1, len(scan) - 1), key=lambda i: abs(scan[i][1]), default=None)
    if k is None:
        return False
    a, b = scan[k - 1][0], scan[k + 1][0]
    g = (mpmath.sqrt(5) - 1) / 2
    c, e = b - g * (b - a), a + g * (b - a)
    uc, ue = u(c), u(e)
    m, um = scan[k]
    for _ in range(120):
        if uc is None or ue is None:
            break
        if abs(uc) < abs(ue):
            b, e, ue = e, c, uc
            c = b - g * (b - a)
            uc = u(c)
        else:
            a, c, uc = c, e, ue
            e = a + g * (b - a)
            ue = u(e)
        for x, ux in ((c, uc), (e, ue)):
            if ux is not None and abs(ux) < abs(um):
                m, um = x, ux
    return lo < m < hi and abs(um) <= zero


def _crosses_zero(u, x1, u1, x2, u2, zero):
    """Is the sign change of u between x1 and x2 a zero (|u| at most `zero` where it changes sign) rather than a pole?
    Bisection to the working precision."""
    for _ in range(4 * mpmath.mp.prec):
        m = (x1 + x2) / 2
        if m in (x1, x2):
            break
        um = u(m)
        if um is None:
            return False
        if not um:
            return True
        if (um < 0) == (u1 < 0):
            x1, u1 = m, um
        else:
            x2, u2 = m, um
    return min(abs(u1), abs(u2)) <= zero


def rule_rate2(ctx, q, node, env):
    d = node[3]
    yv, tv, y1, y2 = _rates(ctx, q, node, env, d)
    rv = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
    parts = []
    for dep, a, b, T in d["terms"]:
        c = term_value(T, env)
        parts.append(c * (yv - rv) if dep == "u" else c * y1 if dep == "v" else c)
    rhs = mpmath.fsum(parts)
    return [("force law", y2 - rhs, abs(y2) + mpmath.fsum(abs(x) for x in parts)), _integrated2(ctx, q, node, env, rv)]


def _integrated2(ctx, q, node, env, rv):
    """The value check of an order-2 law: the point lies on the law's solution through its start, the value and the
    derivative at t = 0 of the dependent solution (the formula itself in the dependent role), propagated to the
    point's t by the matrix exponential (paths.propagate2), independently of the solver's characteristic roots. The
    propagated value is a sum of parts that cancel where the start lies (nearly) on the faster-decaying mode alone; it
    is computed again at as many digits as the cancellation costs (from the size of the parts against the formula's
    value), every input taken as the number it is at the point, so that its rounding stays a thousandth of the
    tolerance. Not decided (VALUE, "large") where that is more than MAX_DPS."""
    d = node[3]
    G = D.plan2(d)["G"]
    sol = ctx.sol[q] if node[2] == "dependent" else ctx.ysol.get(q)
    if sol is None:
        return (VALUE, "no start")
    tv, yv = env[d["t"][1]], env[d["y"][1]]
    if _before(tv, 0):                                         # solved for t, a time before the start (t = 0)
        return (VALUE, "before the start")

    if q not in ctx.critical:
        ctx.critical[q] = critical_as_written(d)

    def run():
        return _propagated2(d, G, sol, env, tv, ctx.critical[q])
    target = max(TOL * abs(yv), FLOOR) / 1000                  # the rounding the propagated value may carry
    try:
        at, size = run()
        if size * mpmath.mpf(10) ** (3 - mpmath.mp.dps) > target:
            need = int(mpmath.log10(size / target)) + 13
            if need > MAX_DPS:
                return (VALUE, "large")
            with mpmath.workdps(need):                             # its products count at their digits
                at, size = run()
    except P.Undecided as ex:
        return (VALUE, ex.reason)
    except (Skip, ZeroDivisionError):                          # TooLarge included
        return (VALUE, "no start")
    return (VALUE, at - yv, abs(at) + abs(yv))


def _propagated2(d, G, sol, env, tv, critical=False):
    """The order-2 law's solution through its start (the dependent solution's value and derivative at t = 0, at the
    point's values env), propagated to tv: (value, size of its parts) (paths.propagate2). For a law critically damped
    as written (critical_as_written) the double root is taken exactly: Uc = -Vc^2 / 4 at the working precision."""
    sm = {k: mpmath.fsum(term_value(T, env) for T in G[k]) if k in G else mpmath.mpf(0) for k in ("u", "v", "src")}
    if critical:
        sm["u"] = -sm["v"] * sm["v"] / 4
    r = term_value(d["r"], env) if d["r"] is not None else mpmath.mpf(0)
    f = (lambda x: value(sol.n, {**env, d["t"][1]: x}))
    y0, v0 = f(mpmath.mpf(0)), _real(_d(f, mpmath.mpf(0), 1))
    return P.propagate2(sm["u"], sm["v"], sm["src"], r, y0, v0, tv)


SCAN_DECADES, SCAN_STEPS = 12, 8    # the coefficient scan of an order-2 law: decades either side, steps per decade


def _coefficient2(ctx, q, node, env):
    """Order 2 (see _coefficient): True where a value is found: the propagated value minus the point's changes sign
    between two neighbours of a scan of the coefficient (both signs, SCAN_STEPS per decade, SCAN_DECADES decades
    either side of its value at the point, outward from it), and bisection there ends at a value whose propagated
    value meets the point within TOL (a sign change across a pole of the start, which bisection also narrows, does
    not count). The start is the dependent solution's at each value, in the law's declared case (a value outside it,
    where that solution is not real, is passed over). None where none is found: a scan does not show that none
    exists."""
    d = node[3]
    G, sol, pq = D.plan2(d)["G"], ctx.ysol.get(q), d["param"][1]
    if sol is None:
        return None
    yv, tv = env[d["y"][1]], env[d["t"][1]]
    base = abs(env[pq]) or mpmath.mpf(1)

    def miss(K):
        try:
            at, _ = _propagated2(d, G, sol, {**env, pq: K}, tv, ctx.critical.get(q, False))
        except (Skip, ZeroDivisionError):
            return None
        return (at - yv, abs(at) + abs(yv)) if mpmath.isfinite(at) else None

    def root(lo, mlo, hi):
        for _ in range(200):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                return False
            mm = miss(mid)
            if mm is None:
                return False
            if _holds(*mm):
                return True
            if _sgn(mm[0]) == _sgn(mlo[0]):
                lo, mlo = mid, mm
            else:
                hi = mid
        return False
    for sign in (1, -1):
        prev = {1: (sign * base, miss(sign * base)), -1: None}
        prev[-1] = prev[1]
        if prev[1][1] is not None and _holds(*prev[1][1]):
            return True
        for j in range(1, SCAN_DECADES * SCAN_STEPS + 1):
            for way in (1, -1):
                K = sign * base * mpmath.mpf(10) ** (way * j / mpmath.mpf(SCAN_STEPS))
                m, (K1, m1) = miss(K), prev[way]
                if m is not None and m1 is not None and (_holds(*m) or _sgn(m[0]) * _sgn(m1[0]) < 0 and root(K1, m1, K)):
                    return True
                prev[way] = (K, m)
    return None


def _sgn(x):
    return (x > 0) - (x < 0)


def rule_diff(ctx, q, node, env):
    s = node[2][1]
    f = (lambda x: value(ctx.xsol[q].n, {**env, s: x}))
    part = _real(_d(f, env[s], 1))
    return [("rate", env[q] - part, abs(env[q]) + abs(part))]


def rule_approx(ctx, q, node, env):
    """An approximation step: the produced relation (approx.produce: the parent with its atom replaced by the series)
    holds at the law's solution, as a balance. That the produced relation stands in for its parent is checked on the
    composed formula (_approximation)."""
    return rule_balance(ctx, q, A.produce(node), env)


def rule_network(ctx, q, node, env):
    """No check at a trajectory point: the law's value is its readout by construction. A network is checked at states
    of the network itself (_network_point)."""
    return []


RULES = {"BAL": rule_balance, "R1": rule_rate1, "R2": rule_rate2, "DIFF": rule_diff, "NET": rule_network,
         "APPROX": rule_approx}


# ---------------------------------------------------------------- networks: states on the premises' solution set
def _paths(nodes, edges, s, t):
    out = []

    def walk(x, path):
        if x == t:
            out.append(list(path))
            return
        for i, (a, b) in enumerate(edges):
            if a == x and i not in path:
                walk(b, path + [i])
    walk(s, [])
    return out


def network_state(d, rng):
    """A state of a network that satisfies its premises, as exact rationals plus the laws that complete it: node
    potentials decreasing along every passive component (so every difference, the drop along the component, is
    positive) and flows summed from positive flows along source-to-sink paths through the passive components (node
    balance). Each coefficient follows from its law f = c e^p (network_values)."""
    m = len(d["exponents"])
    nodes, edges = N.layout(d["topology"], m)
    passive, (sa, sb) = edges[:m], edges[m]
    order, indeg = [], [0] * nodes                             # topological order of the passive components' graph
    for a, b in passive:
        indeg[b] += 1
    ready = [v for v in range(nodes) if indeg[v] == 0]
    while ready:
        v = ready.pop(0)
        order.append(v)
        for a, b in passive:
            if a == v:
                indeg[b] -= 1
                if indeg[b] == 0:
                    ready.append(b)
    if len(order) != nodes or order[0] != sb or order[-1] != sa:
        raise Unsupported("network layout")
    levels = sorted({Fr(int(rng.integers(1, 1000)), 37) for _ in range(4 * nodes)}, reverse=True)[:nodes]
    if len(levels) < nodes:
        raise Unsupported("network potentials")
    phi = {v: levels[i] for i, v in enumerate(order)}
    flow = [Fr(0)] * (m + 1)
    for path in _paths(nodes, passive, sb, sa):
        w = Fr(int(rng.integers(1, 20)), int(rng.integers(1, 20)))
        for i in path:
            flow[i] += w
        flow[m] += w
    if any(f == 0 for f in flow):
        raise Unsupported("a component on no source-to-sink path")
    return {"phi": phi, "flow": flow, "passive": passive, "source": (sa, sb)}


def network_values(d, state):
    """Every coefficient, difference and flow of the state, at the working precision."""
    m, (sa, sb), phi, flow = len(d["exponents"]), state["source"], state["phi"], state["flow"]
    vals = {}
    for k, (a, b) in enumerate(state["passive"]):
        e_k = mp(phi[a] - phi[b])
        vals[d["differences"][k][1]], vals[d["flows"][k][1]] = e_k, mp(flow[k])
        vals[d["coefficients"][k][1]] = mp(flow[k]) / _pow(e_k, mp(Fr(d["exponents"][k])))
    vals[d["differences"][m][1]], vals[d["flows"][m][1]] = mp(phi[sb] - phi[sa]), mp(flow[m])
    return vals


def _network_point(node, state):
    d, t = node[3], node[1][1]
    vals = network_values(d, state)
    v = value(d["readout"].n, vals)
    return [("network state", vals[t] - v, abs(vals[t]) + abs(v))]


# ---------------------------------------------------------------- the check
def _holds(res, scale, floor=0):
    return abs(res) <= max(TOL * scale, FLOOR, floor)


def _ok(c):
    """A check (name, residual, scale[, float floor]) holds; one the path does not decide, (name, reason), is not a
    miss (it is counted as undecided, _record)."""
    if len(c) == 2:
        return True
    return _holds(c[1], c[2], c[3] if len(c) > 3 else 0)


PRECISIONS = (DPS, 160, 640)    # a check that fails is evaluated again at more digits before it counts as failing
MAX_DPS = 50000                 # the most digits a check is evaluated at, for points with values beyond 10^600
FLOAT_EPS = 1e-15               # relative move of every float literal that measures a check's float error (about 9 ulp)
ROUNDING = 9                    # FLOAT_EPS / ROUNDING is about the unit roundoff, 2^-53: a literal's own rounding
UPSTREAM, OWN, LARGE, POLE = "upstream", "own", "large", "pole"   # why a law is not evaluable at a point: an input
# is not real there, its own value is not, a value is too large (TooLarge), or a division by exactly zero (Pole)
TIE = "tie"   # a side of the separated rate vanishes and the law's model does not decide it (_tied): apart like a pole
BEFORE = "before the start"   # the point's time is before the law's start: outside the premises, not checked
OUTSIDE = "outside a sign premise"   # a sign the derivation assumed for the law does not hold there: not checked
SMALL = "small"             # a value below 2^-MAG_MAX where the law has a solution: not decided (never a fail);
# also one below the wider bound that the formula meets at every rung of the ladder (_wider, _settle)
LARGE_MISS = "large miss"   # a check misses while values exceed 2^MAG_MAX: the miss is not decided (_settle)
CAP = "cap"                 # the law's step budget is spent (check's cap)
STEP = "approximation"          # key of the approximation step's criterion among a point's results
NO_REAL = "no real formula"     # a point where the formula is not real but the law has a real solution (_evaluate)
TOO_LARGE = "formula too large"  # a point where the formula exceeds even the wider bound, or misses there (_evaluate)


def _evaluate(ctx, q, n, env):
    """The law's checks at the point; UPSTREAM where an input is not real, OWN / LARGE where its own value or one its
    check needs is not real / too large, unless the law itself has a real solution there (_premise_real): then the
    point fails ("no real formula" / "formula too large"). OWN carries what the premise found (Why). Every step of
    the law's path computations counts against its budget (ctx.budget, paths.STEPS); past it the point is CAP. Under
    the deep path rungs (PATH["deep"] set, _deep_path) the steps count against the law's deep budget instead
    (ctx.deep_budget), so a rung that spends it leaves the law's budget, and its other points, as they were."""
    budget = ctx.deep_budget if PATH["deep"] is not None else ctx.budget
    if budget.get(q, 1) < 0:
        return CAP
    P.STEPS["left"] = budget.get(q)
    try:
        return _evaluate_within(ctx, q, n, env)
    except P.Undecided:                                        # the budget is spent
        return CAP
    finally:
        if q in budget:
            budget[q] = P.STEPS["left"]
        P.STEPS["left"] = None


def _evaluate_within(ctx, q, n, env):
    if any(x not in env for x in ctx.needs[q] - {q}):
        return UPSTREAM
    if q not in env:
        why = ctx.why.get(q, OWN)
    else:
        try:
            return RULES[n[0]](ctx, q, n, env)
        except TooLarge as ex:
            why = SMALL if isinstance(ex, TooSmall) else LARGE
        except (Pole, ZeroDivisionError):                      # a division by exactly zero: a single point (Pole)
            why = POLE
        except Skip:                                           # a value the check needs is not real (or infinite) here
            why = OWN
    if why == POLE:
        return POLE
    if why == SMALL:                                           # a value below 2^-MAG_MAX: the formula's may be moderate
        res = _wider(ctx, q, n, env)
        if isinstance(res, list) and all(_ok(c) for c in res):
            return res
    try:
        real = _premise_real(ctx, q, n, {x: v for x, v in env.items() if x != q}, why != OWN)
    except (Skip, ZeroDivisionError):
        real = None, "not real"
    if isinstance(real, tuple):
        real, detail = real
        if why == OWN:
            why = Why(OWN, f"{'not decided' if real is None else 'no real solution'}: {detail}")
    elif real is False and why == OWN:
        why = Why(OWN, "no real solution")
    if real:
        if why == SMALL:                                       # a solution exists: the formula is not decided here
            return SMALL
        if why == LARGE:                                       # an intermediate value may overflow, not the formula's
            res = _wider(ctx, q, n, env)
            if isinstance(res, list) and all(_ok(c) for c in res):
                return res
        return [(TOO_LARGE if why == LARGE else NO_REAL, mpmath.mpf(1), mpmath.mpf(1))]
    return LARGE if why == SMALL else why


WIDER = 16    # a formula too large to evaluate is evaluated once more with a magnitude bound this many times as wide
WIDE = {"small": False}   # the evaluation at the wider bound met a value below even that bound (_wider, _settle)


def _wider(ctx, q, n, env):
    """The law's checks with the magnitude bound WIDER times as wide (MAG_MAX), or None where its values exceed even
    that or are not real: a formula whose intermediate values overflow while its value and the law's do not (x e^K /
    (y e^K)) is evaluated there, and holds or fails by its checks. Its sums can cancel too (K^2 + c - K^2, with K =
    2^77,000: a discriminant's root less its leading term), and the digits that resolves are more than the law's own
    values call for. While TRACK is on (_magnitude), the magnitudes of the values that enter its sums are tracked
    apart (TRACK["wide"]) where the evaluation completes: they size the rung of _settle's ladder this evaluation
    needs, at most MAX_DPS digits, and nothing else (the law's own values do not include them). An evaluation that
    leaves even the wider bound or is not real sizes nothing, and its point fails as before. A value below even the wider bound (exp of an argument
    beyond it, e^(-2^77000)) sets WIDE["small"]: no number of digits evaluates the formula there (_settle)."""
    global MAG_MAX
    saved, on, kept = MAG_MAX, TRACK["on"], (TRACK["mag"], TRACK["cancel"])
    MAG_MAX, TRACK["cancel"] = saved * WIDER, 0
    try:
        res = RULES[n[0]](ctx, q, n, env if q in env else {**env, q: value(ctx.sol[q].n, env)})
        if on:                                                 # only an evaluation that completes sizes a rung: one
            TRACK["wide"] = max(TRACK["wide"], TRACK["cancel"])   # beyond even the wider bound, or not real, is
        return res                                             # "formula too large" or not real at every rung
    except TooSmall:
        WIDE["small"] = True
        return None
    except (Skip, ZeroDivisionError):
        return None
    finally:
        MAG_MAX, (TRACK["mag"], TRACK["cancel"]) = saved, kept


def _point(ctx, leaves, only=None, sides=None):
    """{law: [(check, residual, scale)], or UPSTREAM / OWN where it is not evaluable at this point} and the
    composition's (key None), at the working precision; only: the laws to check (default all), and the step's
    criterion (key STEP) where only holds STEP: a sweep counts the step at its full points only, so a point drawn
    for another law's extra points, or a law's rung, does not evaluate it. sides (a dict) gets, for each law in
    ctx.sides evaluated here, the sign of y0 - r at the point."""
    on, TRACK["on"] = TRACK["on"], False                       # the values of the quantities: each law has its own
    try:
        env = ctx.values({q: mp(v) for q, v in leaves.items()})
    finally:
        TRACK["on"] = on
    out = {}
    if sides is not None:
        for q in ctx.sides:
            d = ctx.rel[q][3]
            try:
                b0 = (env[d["y0"][1]] if d["y0"] is not None else 0) - term_value(d["r"], env)
            except (KeyError, Skip, TooLarge):
                continue
            if b0:
                sides[q] = 1 if b0 > 0 else -1
    for q, n in ctx.rel.items():
        if only is not None and q not in only:
            continue
        out[q] = BEFORE if _before_start(n, env) else OUTSIDE if _outside(ctx, q, env) else _evaluate(ctx, q, n, env)
    if ctx.steps and ctx.interval is None and (only is None or STEP in only):   # (with realized rows, the step is
        try:                                                   # checked there)
            out[STEP] = _approximation(ctx, env)
        except Skip:
            out[STEP] = OWN
    if ctx.root not in env:
        out[None] = UPSTREAM
    else:
        try:
            ev, rv = value(ctx.e.n, env), env[ctx.root]
            out[None] = [("composition", ev - rv, abs(ev) + abs(rv))]
        except TooLarge:
            out[None] = LARGE
        except Skip:
            out[None] = OWN
    return out


def _before_start(node, env):
    """Is the point outside the derivation's premises for this law: its time before the law's start (t < t0; an
    order-2 law starts at t = 0), where t is given (the dependent and parameter roles)? Such a point is not checked
    (BEFORE, counted apart): the law makes no claim there."""
    if node[0] not in ("R1", "R2") or node[2] == "independent":
        return False
    d = node[3]
    try:
        t0 = env[d["t0"][1]] if d.get("t0") is not None else 0
        return _before(env[d["t"][1]], t0)
    except KeyError:
        return False


PREMISE_OPEN = (KeyError, Skip, Unsupported, ZeroDivisionError, ValueError, OverflowError)   # a premise's value not
# decided at a point: not real there, too large, or a quantity not evaluated (_outside, derive.premise_region)


def _outside(ctx, q, env):
    """Is the point outside a sign premise of the law (derive.premises: a sign the derivation assumed for it, where the
    assumption changes the law)? Such a point is not checked (OUTSIDE, counted apart): the law as written makes no
    claim there. Only a premise that is real and not positive puts the point outside. One that is not real there, or
    reads a quantity not evaluated at the point, leaves the point to the law's own evaluation: a premise is made of
    the law's own coefficients and quantities, so the law is not real there either (own, upstream)."""
    on, TRACK["on"] = TRACK["on"], False
    try:
        for p in ctx.premises.get(q, ()):
            try:
                if not value(p.n, env) > 0:
                    return True
            except PREMISE_OPEN:
                continue
        return False
    finally:
        TRACK["on"] = on


def _misses_outside(ctx, q, leaves):
    """For a point a sign premise puts outside law q (OUTSIDE): does the law's formula miss there? The point's checks
    with q's premises set aside, decided as at a point inside them (more digits, the float floor, a coefficient's own
    check), on a step budget of their own (ctx.outside_budget), so the law's budget is unchanged; no point is drawn.
    A premise that puts misses outside either marks where the law makes no claim or hides a wrong formula (asin's
    branch, its square taken); the count (outside_misses) keeps the law from passing (_verdict), and the misses are
    read. A miss is set apart only where no solution through the law's start continues to the point: a value check
    past the solution's end (_apart), and the rate law where the point's value check reads past a blow-up or the
    domain's end (_claimed), so that the law claims nothing there and the formula's continuation (y = z^(-2) past
    the blow-up of dy/dt = q2 y^(3/2), which follows dy/dt = -q2 y^(3/2)) is not its solution. Every other miss
    counts. Past a branch point solutions through the start exist, not unique but each bound by the rate law. Past
    an extinction one exists too, the rest state y = r (unique forward for a decay, dy/dt = -k sqrt(y)), and a
    formula that leaves it, (sqrt(y0) - k t / 2)^2 rising again, misses the rate law there: that miss counts here,
    named for why (RESTS, _resting), though inside the premises it is counted apart (_extinct). A check that is not
    decided there (the outside budget spent, CAP; a miss beyond 2^MAG_MAX; a value check the path does not decide)
    is not a hold either: it keeps the law from passing, as at a point inside. Returns the names of the checks that
    miss at the point and the reasons that leave one undecided, as _record counts them (both empty where every
    check is decided and holds)."""
    premises, ctx.premises = ctx.premises, {**ctx.premises, q: ()}
    budget, ctx.budget = ctx.budget, ctx.outside_budget
    try:
        with mpmath.workdps(DPS):
            res = _point(ctx, leaves, only={q})[q]
        EQUI["law"] = q
        res = _settle(lambda: _point(ctx, leaves, only={q})[q], res)
        if ctx.rel[q][0] in ("R1", "R2") and ctx.rel[q][2] == "parameter":
            res = _coefficient(ctx, q, leaves, res)
        res = _tied(res)
    finally:
        ctx.premises, ctx.budget = premises, budget
    rec = _rec(q, "", "")
    _record(rec, _resting(_claimed(res)))
    return sorted(name for name, (_, fails) in rec["checks"].items() if fails), sorted(rec["undecided"])


def _resting(res):
    """A rate-law miss past the extinction, at a point outside a premise: counted, named for why (RESTS)
    (_misses_outside), where inside the premises it is counted apart (_record)."""
    if isinstance(res, list):
        return [(RESTS,) + c[1:] if c[0] == RATE_EXTINCT else c for c in res]
    return res


def _claimed(res):
    """The checks of a point outside a premise that the law claims (_misses_outside): all of them, but the rate law's
    where the point's value check finds that the solution through the law's start ends before the point (it blows up
    or leaves its domain: VALUE past blow-up / domain end, the integrator's own finding). Never by a branch point, a
    point no solution reaches for another reason (NEVER_REACHED, NO_COEFFICIENT), or a premise alone."""
    if isinstance(res, list) and any(c[0] in NO_SOLUTION for c in res):
        return [c for c in res if c[0] not in (RATE_LAW, RATE_EXTINCT)]
    return res


def _before(t, t0):
    """Is time t before the law's start t0 (outside the derivation's premises)?"""
    return t < t0


def _approximation(ctx, env):
    """The step's criterion at one setting, the definition of approx.line_misses evaluated in exact arithmetic: with
    the other leaves at this point, theta takes approx.THETA_GRID evenly spaced values over the interval (the realized
    rows' span of theta when check() is given rows, else the regime [-bound, bound]) and its own value at the point.
    The point misses when the parent is not real there while the formula is, or when the largest |formula - parent|
    over the values where the parent is real exceeds rtol times the largest |parent| there (a formula not real where
    the parent is counts as infinite). Returned as one check whose residual is the excess over that bound (scale: the
    largest |parent|); a point where the formula itself is not real is not a data point (Skip). Like the realizer's
    check, it bounds the error at these values of theta, not between them (approx's module docstring)."""
    (theta, info), = ctx.regime.items()
    leaves = {q: env[q] for q in ctx.leaves if q in env and q != theta}
    lo, hi = ctx.interval if ctx.interval is not None else (-info["bound"], info["bound"])
    lo, hi, n = mp(lo), mp(hi), A.THETA_GRID
    own = {**leaves, theta: env[theta]}
    g = value(ctx.e.n, own)                                    # Skip: not a data point
    try:
        f = value(ctx.e_parent.n, own)
    except Skip:
        return [("approximation", mpmath.inf, abs(g))]
    top, worst = abs(f), abs(g - f)
    for i in range(n):
        point = {**leaves, theta: lo + (hi - lo) * mp(i) / (n - 1)}
        try:
            f = value(ctx.e_parent.n, point)
        except Skip:                                           # TooLarge included: not admissible
            continue
        top = max(top, abs(f))
        try:
            worst = max(worst, abs(value(ctx.e.n, point) - f))
        except Skip:
            worst = mpmath.inf
    return [("approximation", max(mp(0), worst - mp(info["rtol"]) * top), top)]


def _approximation_at(ctx, row):
    """_approximation at one realized row (exact leaf values), or OWN where the formula is not real there."""
    try:
        return _approximation(ctx, {q: mp(v) for q, v in row.items()})
    except Skip:
        return OWN


def _settle(compute, res=None, precisions=PRECISIONS, floor=True, strict=True):
    """compute() at each precision in turn until every check holds; then, where the check's own evaluation produces
    values of 2^m with more digits than the last precision, once more at that many digits plus 60 (at most MAX_DPS):
    terms of that size can cancel to a check's small residual, which fewer digits cannot resolve. Within 2^MAG_MAX the
    last rung has the digits the values need (at most about 39,500, below MAX_DPS; MAG_MAX is set by MAX_DPS this
    way). Values beyond 2^MAG_MAX (about 10^39456) are decided where they occur only inside products, powers and
    function values (w exp(K s)^2 exp(-K s)^2, whatever K): those are rounded relative to their own size, and only a
    sum can cancel, so the rung is sized by the values that enter a sum (an operand of a sum node, the value of a
    formula or a term, which the checks add and subtract; TRACK). Where those exceed 2^MAG_MAX too, no rung has the
    digits the check needs, and a check that fails is not decided at the point (LARGE_MISS, which makes the law
    undecided: a miss that more digits might resolve is not a pass). The same holds for a formula evaluated at the
    wider bound (_wider, where its intermediate values exceed 2^MAG_MAX): the sums of that evaluation size a rung of
    their own, at most MAX_DPS digits, and where they need more, a check that fails there is not decided either
    (LARGE_MISS); where it meets a value below even the wider bound at the last rung, no digits evaluate it, and the
    point is not decided as below the bound itself (SMALL). A check that still fails gets a float floor: how far its residual moves when every float
    literal of the solutions and the formula moves by FLOAT_EPS, at the digits of its last evaluation (so a residual
    that has no float literal moves by nothing and gets no floor). Each literal moves up or down; the floor is the
    largest move over FLOAT_PATTERNS patterns of these directions, since in any one pattern the moves of two literals
    can cancel; where no pattern evaluates, a smaller move (_float_moves, _small_move_floor). The generator folds
    float constants (a fitted coefficient times 1/2, say), so a solution carries their rounding, and a steep function
    (exp of a large argument) can raise it above TOL; a wrong solution leaves residuals far above the floor."""
    if res is not None and (not isinstance(res, list) or all(_ok(c) for c in res)):
        return res
    ladder = list(precisions[1 if res is not None else 0:])
    mag, cancel, wide = _magnitude(compute, precisions[0])
    need = int((mag if mag <= MAG_MAX else cancel) * 0.30103) + 60   # beyond the bound: sized by the sums
    if precisions[-1] < need <= MAX_DPS:
        ladder.append(need)
    wide_need = int(wide * 0.30103) + 60                       # the sums of an evaluation at the wider bound (_wider)
    if precisions[-1] < wide_need <= MAX_DPS:
        ladder = sorted(set(ladder) | {wide_need})
    for dps in ladder:
        WIDE["small"], EQUI["last"] = False, None
        with mpmath.workdps(dps):
            res = compute()
        if not isinstance(res, list) or all(_ok(c) for c in res):
            return res
    too_large = any(c[0] == TOO_LARGE and not _ok(c) for c in res)
    if ladder and too_large and WIDE["small"]:                 # a value below even the wider bound at the last rung:
        return SMALL                                           # not decided, as below the bound itself (_evaluate)
    if mag > MAG_MAX and cancel > MAG_MAX:                     # a sum beyond the bound: no rung has its digits
        return LARGE_MISS
    if wide_need > MAX_DPS and too_large:                      # even MAX_DPS does not resolve the wider evaluation's
        return LARGE_MISS                                      # sums: not decided
    if strict:                                                 # the path integrals at the ladder's digits
        if not ladder:                                         # res is not from an evaluation here: no probe
            EQUI["last"] = None
        res = _deep_path(compute, res, ladder or precisions[:1])
        if not isinstance(res, list) or all(_ok(c) for c in res):
            return res
    if not floor:
        return res
    names = {c[0] for c in res if len(c) > 2}                  # a check's floor from the moves that have that check
    capped = []

    def watched():
        r = compute()
        if r is CAP:                                           # the law's step budget ran out under a move
            capped.append(r)
        return r
    try:
        with mpmath.workdps(ladder[-1] if ladder else precisions[0]):   # (a branch can change with the literals)
            moves, s = _float_moves(watched, lambda m: isinstance(m, list) and any(c[0] in names for c in m))
    except FloatCapped:                                        # the draw's floors are spent: the misses are open
        return [c if _ok(c) or _apart(c[0]) else (c[0], "float") for c in res]   # a miss counted apart stays so
    moved, unsettled = {}, {}                                  # each check's residuals under the moves; the
    for m in moves:                                            # reasons a move left it undecided
        for c in m:
            if c[0] in names:
                if len(c) > 2:
                    moved.setdefault(c[0], []).append(c[1])
                else:
                    unsettled.setdefault(c[0], set()).add(c[1])
    out = []
    for c in res:
        if _ok(c):
            out.append(c)
            continue
        if c[0] == NO_REAL and strict:                         # undecided where a single literal's move leaves it
            dps = ladder[-1] if ladder else precisions[0]      # (_realness_moves: "float"), or where the digits do
            try:                                               # not decide a base's sign (_edge_moves)
                reason = None if _realness_moves(compute, dps) else "float"
                if reason is None and not _edge_moves(compute, dps):
                    reason = PRECISION_EDGE
            except FloatCapped:                                # not measured: the miss is open
                reason = "float"
            if reason is not None:
                out.append((c[0], reason))
                continue                                       # where both keep it, the floors below decide
        if c[0] not in moved:                                  # no move measured: where the moves were not decided
            if _apart(c[0]) or not (capped or c[0] in unsettled):   # (the step budget ran out under them, or the
                out.append(c)                                  # path left the check open), the miss is not either;
            else:                                              # where no move evaluates, it stands
                out.append((c[0], CAP if capped or CAP in unsettled.get(c[0], ())
                            else UNMEASURED + ", ".join(sorted(map(str, unsettled[c[0]])))))
            continue
        move = max(abs(v - c[1]) for v in moved[c[0]])
        floor = _small_move_floor(move, s, c[1], c[2])         # where none at FLOAT_EPS evaluates, the moves at
        dps = ladder[-1] if ladder else precisions[0]          # FLOAT_EPS / s: held within as measured, failed
        if isinstance(floor, str):                             # beyond the move scaled back to the literal's own
            out.append(c if _apart(c[0]) else (c[0], UNMEASURED + floor))   # rounding, and not decided between
            continue                                           # (or where the scaled move saturates)
        if move >= SATURATED * c[2]:
            floor = _deep_floor(compute, c[0], c[2], dps, move)
        if strict and floor < c[2] and not _holds(c[1], c[2], floor) and not _apart(c[0]):   # a fail: literal by literal
            try:
                floor = max(floor, _strict_floor(compute, c[0], dps))
            except FloatCapped:                                # not measured: the miss is open
                floor = mpmath.inf
        if floor >= c[2]:                                      # the literals' rounding alone spans the whole scale
            out.append(c if _apart(c[0]) else (c[0], "float"))  # (a miss counted apart is not a check of the law)
            continue
        if strict and c[0] == VALUE and not _holds(c[1], c[2], floor):   # a fail one literal's move takes across an
            try:                                               # obstacle of the law is not decided (_obstacle_moves)
                crossed = _obstacle_moves(compute, dps)
            except FloatCapped:                                # not measured: the miss is open
                crossed = True
            if crossed:
                out.append((c[0], "float"))
                continue
        out.append((*c[:3], floor))
    return out


def _deep_path(compute, res, rungs):
    """res with each order-1 value check that still misses after the whole ladder evaluated again with its path
    integrals at the ladder's digits (rungs above PATH_DPS, in turn) instead of PATH_DPS, where that decides it: it
    holds, or lies past the solution's end (counted apart). The ladder gives the formula's values more digits but its
    path integrals none: a law whose solution leaves its start for a blow-up within 1e-53 of the start's time (a
    coefficient near 3e49) puts the point's time within 1e-49 (relative) of the start's, below the resolution of
    PATH_DPS, where the end time and the point's time compare equal, and the check reads the point as past the
    blow-up. A miss the deeper path integrals do not decide (it still misses, or the step budget runs out under them)
    stays as it was, so the budget cannot turn a fail into an open point; its float floor follows. The rungs run on a
    step budget of their own (ctx.deep_budget, _evaluate): one that spends it leaves the law's budget unchanged, so
    neither the point's float floor nor the law's later points are left to a budget the rungs spent. Only a point still
    missing at every rung, of a law not yet failing (strict, _settle), pays the digits."""
    def kinds(r):
        return [VALUE if c[0].startswith(VALUE) else c[0] for c in r]

    probe = EQUI["last"]                                       # the start of the point res is for (_settle)
    for dps in rungs:
        if not isinstance(res, list) or not any(c[0] == VALUE and not _ok(c) for c in res):
            break
        if dps <= PATH_DPS:
            continue
        PATH["deep"] = dps
        try:
            with mpmath.workdps(dps):
                deep = compute()
        except (Skip, ZeroDivisionError):                      # TooLarge included: not evaluated
            continue
        finally:
            PATH["deep"] = None
        if not isinstance(deep, list) or kinds(deep) != kinds(res):
            continue                                           # (another set of checks: not decided here)
        res = [d if c[0] == VALUE and not _ok(c) and (len(d) > 2 and _ok(d) or _apart(d[0])) else c
               for c, d in zip(res, deep)]
    if probe is not None and isinstance(res, list) and any(c[0] == VALUE and not _ok(c) for c in res):
        reason = _equilibrium_start(probe, max([PATH_DPS] + list(rungs)))   # a start the deepest path digits
        if reason is not None:                                 # cannot leave: not decided
            res = [(VALUE, reason) if c[0] == VALUE and not _ok(c) else c for c in res]
    return res


def _no_real(r):
    """Does the point's result r fail as "no real formula" (NO_REAL)?"""
    return isinstance(r, list) and any(c[0] == NO_REAL and not _ok(c) for c in r)


def _realness_moves(compute, dps):
    """The float floor of realness ("the float floor covers realness"): does the point still fail as "no real formula"
    when any one of the float literals its evaluation reads moves alone by FLOAT_EPS, up or down (2k evaluations for k
    literals)? A start the derivation puts exactly on the edge of the formula's domain (a phase start of the tanh
    family saturated at the band's edge, a root whose radicand is exactly 0 at the start) can lie past that edge by
    the rounding of a literal alone (about 1e-16 relative): the formula is then not real where the law's real
    solution reaches, though in exact arithmetic it is. A point fails only where every such move keeps it failing;
    where one does not (the formula is real under it, or the point is no longer a fail), the point is not decided
    (float). What this can hide: a formula wrong only within about FLOAT_EPS (relative) of a domain edge, which
    float data cannot show either. A formula not real by more than the literals' rounding (a start outside its band
    by 1e-6, a principal odd root of a negative base) fails under every move. Every evaluation counts against the
    draw's FLOAT_CAP (FloatCapped)."""
    def tick():
        if FLOAT_EVALS["cap"] is not None and FLOAT_EVALS["n"] >= FLOAT_EVALS["cap"]:
            raise FloatCapped
        FLOAT_EVALS["n"] += 1

    def run():
        tick()
        try:
            return compute()
        except (Skip, ZeroDivisionError):                      # not evaluated: not shown to fail
            return None

    seen = set()
    JITTER["seen"] = seen
    try:
        with mpmath.workdps(dps):
            base = run()
    finally:
        JITTER["seen"] = None
    if not _no_real(base):
        return False
    for x in sorted(seen):
        for direction in (1, -1):
            JITTER["eps"], JITTER["only"], JITTER["dir"] = FLOAT_EPS, x, direction
            try:
                with mpmath.workdps(dps):
                    r = run()
            finally:
                JITTER["eps"], JITTER["only"], JITTER["dir"] = 0, None, 1
            if not _no_real(r):
                return False
    return True


def _edge_moves(compute, dps):
    """Does the point still fail as "no real formula" when a power whose negative base is a rounding residue
    (_residue) reads that base as 0, the value the digits cannot tell it from (EDGE)? A start the law puts exactly on
    the edge of the formula's domain (a radicand that is 0 there in exact arithmetic but is computed through rounded
    intermediate values) evaluates to a residue of either sign at any number of digits: the formula is not real there
    only by that rounding. Where the point no longer fails so, it is not decided (PRECISION_EDGE), never a hold; where
    it still does (another base truly negative), it fails. One evaluation, counted against the draw's FLOAT_CAP
    (FloatCapped). What this can hide: a base that is truly negative by less than about 2^(-3p/2) of its terms at the
    p bits of the ladder's last rung (below 1e-900 at 640 digits)."""
    if FLOAT_EVALS["cap"] is not None and FLOAT_EVALS["n"] >= FLOAT_EVALS["cap"]:
        raise FloatCapped
    FLOAT_EVALS["n"] += 1
    EDGE["test"] = True
    try:
        with mpmath.workdps(dps):
            r = compute()
    except (Skip, ZeroDivisionError):                          # not evaluated: still failing as it was
        return True
    finally:
        EDGE["test"] = False
    return _no_real(r)


def _obstacle_moves(compute, dps):
    """Does a single float literal's move by FLOAT_EPS, up or down, put the formula's state on the other side of an
    obstacle of its order-1 law (an equilibrium the solution approaches forever, a domain end) than it lies on as
    evaluated (SIDES: beyond the obstacle, or within it, where the check measures a value)? Where the solution has
    reached an equilibrium to within its own exponential decay, the formula's value there is the equilibrium written
    through folded float literals (a fitted coefficient's (c/2)^2, say), and a sum that cancels (s - c q / 2 with s
    near c q / 2) turns a literal's rounding into a miss above TOL on either side: beyond the equilibrium, which the
    check reads as a state never reached, or inside it, where the check's residual in time is flat (logarithmic) in
    the state; no float floor measures either. Where one literal's move crosses the obstacle, the miss is within the
    literals' reach and the point is not decided (float); where none does, the miss stands. What this can hide: a
    formula wrong only within the reach of a move of about FLOAT_EPS (relative, about 9 ulp) of its literals at an
    obstacle of its law, which float data cannot show either; a formula off by more (an equilibrium off by 1e-9
    relative) is crossed by no move. 2k + 1 evaluations for k literals, each counted against the draw's FLOAT_CAP
    (FloatCapped)."""
    def run():
        if FLOAT_EVALS["cap"] is not None and FLOAT_EVALS["n"] >= FLOAT_EVALS["cap"]:
            raise FloatCapped
        FLOAT_EVALS["n"] += 1
        SIDES["log"] = []
        try:
            with mpmath.workdps(dps):
                compute()
        except (Skip, ZeroDivisionError):                      # not evaluated: no side
            pass
        finally:
            sides, SIDES["log"] = set(SIDES["log"]) - {None}, None
        return sides

    seen = set()
    JITTER["seen"] = seen
    try:
        base = run()
    finally:
        JITTER["seen"] = None
    if len(base) != 1:                                         # no side, or not one: nothing to cross
        return False
    for x in sorted(seen):
        for direction in (1, -1):
            JITTER["eps"], JITTER["only"], JITTER["dir"] = FLOAT_EPS, x, direction
            try:
                sides = run()
            finally:
                JITTER["eps"], JITTER["only"], JITTER["dir"] = 0, None, 1
            if sides and sides != base:
                return True
    return False


STRICT_SHRINK = tuple(16 ** k for k in range(33))   # divisors of FLOAT_EPS for one literal's move (_strict_floor)
LINEAR = 2   # moves count as linear where each sixteenth of the move moves the residual by a sixteenth, within this


def _apart(name):
    """Is a miss of this check counted apart from the fails (past the extinction time, a blow-up or the domain's end, or
    at a y the solution never reaches from the start)?"""
    return name.endswith("past extinction") or name.startswith(VALUE + " past ")


def _strict_floor(compute, name, dps):
    """The float floor of a miss, measured before it counts as failing: the sum over the float literals the check reads
    of the move of its residual when that literal alone moves by FLOAT_EPS (a first-order bound, which no two literals
    can cancel, as they can in every pattern of directions: a literal and its folded inverse, 1.8122826349084997 and
    -0.5517903116974295, moved in opposite directions leave their product), each measured where it is linear: at
    FLOAT_EPS / s for the first s in STRICT_SHRINK at which moves 16 and 256 times smaller move the residual 16 and 256
    times less (each within LINEAR of the last; two such agreements, since one can come by chance where the moves are
    not linear at all), scaled back by s, and no more than the largest move of the residual measured for that literal
    at any of the sizes tried (FLOAT_EPS included). A literal whose moves are not linear at FLOAT_EPS can be one whose
    rounding alone turns a steep function (sin of an argument near 7e19, which half an ulp of a literal turns by 75
    radians) by anything within its range, in a term too small in the whole check for the moves to reach SATURATED of
    its scale: there the slope scaled back to FLOAT_EPS overstates the move by orders of magnitude (a term of weight
    10^-6 would get a floor near 0.2), while the moves measured stay within the term's range.
    Infinite where some literal's move is not measured (no evaluation, or no linear moves down to FLOAT_EPS / 16^32).
    Every evaluation counts against the draw's FLOAT_CAP."""
    def tick():
        if FLOAT_EVALS["cap"] is not None and FLOAT_EVALS["n"] >= FLOAT_EVALS["cap"]:
            raise FloatCapped
        FLOAT_EVALS["n"] += 1

    def residual():
        tick()
        try:
            r = compute()
        except (Skip, ZeroDivisionError):                      # TooLarge included
            return None
        vals = [c[1] for c in r if len(c) > 2 and c[0] == name] if isinstance(r, list) else []
        return vals[0] if vals else None

    seen = set()
    JITTER["seen"] = seen
    try:
        with mpmath.workdps(dps):
            base = residual()
    finally:
        JITTER["seen"] = None
    if base is None:
        return mpmath.inf
    bases = {}                                                 # the residual at the digits of each move

    def move(x, k):
        """The residual's move, scaled back by k, when literal x alone moves by FLOAT_EPS / k; None if not evaluated."""
        d = dps + int(math.log10(k)) + 10
        with mpmath.workdps(d):
            if d not in bases:
                bases[d] = residual()
            JITTER["eps"], JITTER["only"] = FLOAT_EPS / k, x
            try:
                r = residual()
            finally:
                JITTER["eps"], JITTER["only"] = 0, None
        return None if r is None or bases[d] is None else k * abs(r - bases[d])

    def linear(a, b):
        return a is not None and b is not None and (a == b == 0 or (a and b and 1 / LINEAR <= b / a <= LINEAR))

    total = mpmath.mpf(0)
    for x in sorted(seen):
        got = [move(x, STRICT_SHRINK[0]), move(x, STRICT_SHRINK[1])]
        for i in range(2, len(STRICT_SHRINK)):
            got.append(move(x, STRICT_SHRINK[i]))
            if linear(got[-3], got[-2]) and linear(got[-2], got[-1]):
                # no more than the literal moved the residual at any size measured, FLOAT_EPS included: a slope
                # scaled back to FLOAT_EPS overstates a bounded steep term, which no rounding moves by more than
                # its range (unchanged where the moves are linear at FLOAT_EPS: the largest is that move)
                total += min(got[-3], max(g / k for g, k in zip(got, STRICT_SHRINK) if g is not None))
                break
        else:
            return mpmath.inf
    return total


def _deep_floor(compute, name, scale, dps, measured):
    """The float floor of a miss whose residual the moves at FLOAT_EPS shift by SATURATED of its scale or more, where
    a move need not be linear in the literals (cos of a phase near 10^28, which 9 ulp of a literal turn by 10^13
    radians, moves by anything up to 2, so the largest move over the patterns falls short of the residual or exceeds
    it by chance): the moves at FLOAT_EPS / s for s in DEEP_SHRINK, at digits that resolve them, until one is below
    SATURATED of the scale; s times it, but no more than the largest move measured (measured, the move at FLOAT_EPS
    or the smallest size that evaluated, and every move here): a slope scaled back overstates a bounded steep term
    (K (sin(L) - sin(fl(L))) with L near 1e18 moves by at most 2 K under any rounding, while a move at FLOAT_EPS /
    2^16 scaled back by 2^16 can exceed the check's scale), as in _strict_floor. Infinite where none is. A floor of
    the check's whole scale or more decides nothing: the check is not decided at the point (_settle)."""
    for s in DEEP_SHRINK:
        with mpmath.workdps(dps + int(math.log10(s)) + 10):
            try:
                base = compute()
            except (Skip, ZeroDivisionError):                  # TooLarge included
                continue
            b = [c[1] for c in base if len(c) > 2 and c[0] == name] if isinstance(base, list) else []
            try:
                moves, _ = _float_moves(compute, lambda m: isinstance(m, list) and any(c[0] == name for c in m), (s,))
            except FloatCapped:                                # not measured: the check is not decided (float)
                return mpmath.inf
        vals = [c[1] for m in moves for c in m if len(c) > 2 and c[0] == name]
        if b and vals:
            move = max(abs(v - b[0]) for v in vals)
            measured = max(measured, move)
            if move < SATURATED * scale:
                return min(s * move, measured)
    return mpmath.inf


def _magnitude(compute, dps):
    """(mag, cancel, wide): the largest binary magnitude of the values compute() produces at dps digits, and of those
    that enter a sum (TRACK); the quantities' own values, which each law's check reads, included; the evaluation of
    the quantities from the leaves, the extinction scan and the evaluation at the wider bound (_wider) excluded; and
    that of the values entering a sum of the evaluation at the wider bound, apart (wide)."""
    TRACK["on"], TRACK["mag"], TRACK["cancel"], TRACK["depth"], TRACK["wide"] = True, 0, 0, 0, 0
    try:
        with mpmath.workdps(dps):
            compute()
    except (Skip, ZeroDivisionError):                          # TooLarge included
        pass
    finally:
        TRACK["on"], TRACK["depth"] = False, 0
    return TRACK["mag"], TRACK["cancel"], TRACK["wide"]


def _regime_leaf(rng, lo, hi):
    """A leaf inside an approximation's interval [lo, hi]: lo + (hi - lo) p/30, p in 0..30 (both edges included)."""
    lo, hi = Fr(lo).limit_denominator(10 ** 6), Fr(hi).limit_denominator(10 ** 6)
    return lo + (hi - lo) * Fr(int(rng.integers(0, 31)), 30)


def _leaf(rng, wide=False):
    """A random positive rational leaf: p/q with p, q in 1..30, times 10^k with k in -4..4 when wide (to reach regions
    that need leaves of different magnitudes, such as a start below its reference state, or a law real only there)."""
    v = Fr(int(rng.integers(1, 31)), int(rng.integers(1, 31)))
    return v * Fr(10) ** int(rng.integers(-4, 5)) if wide else v


def _starts(ctx):
    return law_starts(ctx.rel.values(), ctx.leaves)


def law_starts(laws, leaves):
    """(time, start) of every law read at a given time against a start, where both are leaves (an order-1 law in the
    dependent and parameter roles with a start of its own; order 2 and a start at 0 need none: leaves are positive)."""
    out = []
    for n in laws:
        if n[0] in ("R1", "R2") and n[2] != "independent" and n[3].get("t0") is not None:
            t, t0 = n[3]["t"][1], n[3]["t0"][1]
            if t in leaves and t0 in leaves:
                out.append((t, t0))
    return out


def draw_point(rng, leaves, starts, wide):
    """The checker's point: a positive leaf (_leaf) for each quantity of leaves, in their order, then every time moved
    past the starts it is read against (_from_starts). derive.premise_region draws its points the same way."""
    out = {q: _leaf(rng, wide) for q in leaves}
    _from_starts(out, starts, rng, wide)
    return out


def _from_starts(leaves, starts, rng, wide):
    """Times from their laws' starts on, the derivation's premises: a time leaf drawn before a start it is read
    against is drawn again past the latest of its starts, by a positive leaf, so that the points of a law are not
    spent before its start (where they are not checked). A time that is itself a start is settled first; the passes
    are bounded, and a time left before its start is counted apart at the point (`before`)."""
    for _ in range(len(starts)):
        late = sorted({t for t, t0 in starts if leaves[t] < leaves[t0]})
        if not late:
            return
        for t in late:
            leaves[t] = max(leaves[t0] for u, t0 in starts if u == t) + _leaf(rng, wide)


CAP_STEPS = 2_000_000   # default step budget per law: path integrand values, bisection steps, scan points


def check(tr, e=None, rng=None, min_points=16, max_points=32, extra_points=1000, side_points=4, side_tries=50,
          ctx=None, cap=CAP_STEPS, float_cap=FLOAT_CAP, rows=None):
    """Replay one draw (trajectory tr, formula e as derive.sample returns them). Returns a dict: verdict, laws (one
    entry per law: q, kind, role, holds, fails, skipped, own, float, verdict, worst relative residual, checks: {name:
    [holds, fails]}), composition (the same fields), notes.

    Points alternate between narrow leaves and leaves spread over eight decades; a time read against a law's start is
    drawn from that start on (the start plus a positive leaf), where the law makes its claim. Sweeps of every law run until each
    law is evaluated at min_points points (at most max_points sweeps). A law still short of min_points, or an order-1
    law whose start-against-reference sign was unknown when it was solved and that is evaluated on fewer than
    side_points points of a side, then gets up to extra_points more wide points of its own (laws: sides, the points
    where the law is real on each side; sides_tried, the points that reached each side). A side reached side_tries
    times is given up: the law is real at fewer than side_points of them. Leaves are positive, as the generator takes
    every input quantity to be, so a side can also stay out of reach in all the sweeps: a start whose sign the inputs
    fix although the solver could not tell it (y0 - r = q3 + q4, a sum, is not known positive; y0 - r = -1/(q3^2 q11)
    with q3 a signed intermediate). A check that misses is evaluated again at more digits, and then gets its float
    floor, before it counts.

    cap: the step budget of each law over all its points (None: no limit): every integrand value of its value check,
    bisection step of a root search, propagation and point of its extinction scan is one step, and every matrix
    product of an order-2 propagation counts as the steps its digits cost (paths.product_steps). A law that spends it is
    not decided at the points that follow (CAP), and its verdict is undecided. The checks at points outside a premise
    (_misses_outside) spend a budget of their own of the same size: spent, the outside points that follow are not
    decided either ("outside: cap"), which keeps the law from passing. float_cap: the evaluations under moved
    literals that all float floors of the draw may take together (None: no limit); a miss whose floor is still to be
    measured past it is not decided at its point (float), never a hold. The cap holds only within the call.

    A draw with an approximation step checks the step's criterion (_approximation). Given rows ({leaf quantity: its
    values on the realized rows}), it is checked at each row, over the interval of the angle the rows span, as the
    realizer checks it (approx.line_misses), and the sweeps draw the angle inside that interval; without rows, at
    the sweep points over the regime [-bound, bound]."""
    FLOAT_EVALS["n"], FLOAT_EVALS["cap"] = 0, float_cap
    try:
        return _check(tr, e, rng, min_points, max_points, extra_points, side_points, side_tries, ctx, cap, rows)
    finally:
        FLOAT_EVALS["cap"] = None


def _check(tr, e, rng, min_points, max_points, extra_points, side_points, side_tries, ctx, cap, rows):
    import numpy as np
    rng = np.random.default_rng(0) if rng is None else rng
    ctx = Context(tr, e) if ctx is None else ctx
    ctx.budget = {} if cap is None else {q: cap for q in ctx.rel}
    ctx.outside_budget = {} if cap is None else {q: cap for q in ctx.rel}   # _misses_outside's own steps
    ctx.deep_budget = {} if cap is None else {q: cap for q in ctx.rel}   # _deep_path's own steps
    ctx.interval = None
    if rows is not None and ctx.steps:
        (theta, _), = ctx.regime.items()
        ctx.interval = (Fr(float(min(rows[theta]))), Fr(float(max(rows[theta]))))
    EQUI["law"] = None                                        # set to each law before its points are settled
    laws = {q: _rec(q, n[0], n[2] if n[0] != "DIFF" else "rate") for q, n in ctx.rel.items()}
    laws[None] = _rec(None, "composition", "")
    if ctx.steps:
        laws[STEP] = _rec(STEP, STEP, "")
    notes = []
    for q, n in ctx.rel.items():
        if n[0] == "DIFF":
            held = [x for x in ctx.inputs[q] if x != n[2][1] and ctx.depends(x, n[2][1])]
            if held:
                notes.append(f"q{q} = d q{n[3][1][1]} / d q{n[2][1]} holds q{held} fixed, which depend on q{n[2][1]}")
        if n[0] == "NET":
            EQUI["law"] = q
            for _ in range(3):
                state = network_state(n[3], rng)
                _record(laws[q], _settle(lambda: _network_point(n, state)))

    side_count = {q: {1: 0, -1: 0} for q in ctx.sides}
    side_tried = {q: {1: 0, -1: 0} for q in ctx.sides}

    starts = _starts(ctx)

    def sweep(only, wide):
        leaves = draw_point(rng, ctx.leaves, starts, wide)
        for q in ctx.regime:                                   # an approximation step's angle: inside its regime
            if q in leaves:
                leaves[q] = _regime_leaf(rng, *(ctx.interval or (-ctx.regime[q]["bound"], ctx.regime[q]["bound"])))
        sides = {}
        with mpmath.workdps(DPS):
            first = _point(ctx, leaves, only=None if only is None else only - {None}, sides=sides)
        for q, res in first.items():
            if only is None or q in only:
                EQUI["law"] = q
                res = _settle(lambda: _point(ctx, leaves, only={q} - {None})[q], res, strict=not laws[q]["fails"])
                if q in ctx.rel and ctx.rel[q][0] in ("R1", "R2") and ctx.rel[q][2] == "parameter":
                    res = _coefficient(ctx, q, leaves, res)
                res = _tied(res)
                _record(laws[q], res)
                if res == OUTSIDE:
                    missed, open_ = _misses_outside(ctx, q, leaves)
                    laws[q]["outside_misses"] += bool(missed)
                    for name in missed:
                        _count(laws[q]["outside_checks"], name)
                    laws[q]["outside_undecided"] += bool(open_)      # not decided there: no pass (_verdict)
                    for reason in open_:
                        _count(laws[q]["undecided"], "outside: " + reason)
                if q in sides:
                    side_tried[q][sides[q]] += 1
                    side_count[q][sides[q]] += isinstance(res, list)

    def side_short(q):
        return q in side_count and any(side_count[q][s] < side_points and side_tried[q][s] < side_tries for s in (1, -1))

    def short(q, L):
        return L["points"] < min_points or side_short(q)

    for i in range(max_points):
        if all(L["points"] >= min_points for L in laws.values()):
            break
        sweep(None, wide=i % 2 == 1)
    for _ in range(extra_points):
        targets = {q for q, L in laws.items() if short(q, L)}
        if not targets:
            break
        sweep(targets, wide=True)

    def early(q, L):
        """Points of law q before its extinction time, for a law whose every rate-law point lies past it: the time
        drawn from the start on, then moved toward the start a decade at a time (t0 + (t - t0) 10^-k, k up to
        EARLY_DECADES) until the point is not past extinction; one point recorded per try, up to EARLY_TRIES tries, until
        the rate law holds at one. Only where the law's time (and its start) are leaves."""
        d = ctx.rel[q][3]
        t = d["t"][1]
        if t not in ctx.leaves or (d.get("t0") is not None and d["t0"][1] not in ctx.leaves):
            return
        for _ in range(EARLY_TRIES):
            leaves = draw_point(rng, ctx.leaves, starts, True)
            base = max([leaves[t0] for u, t0 in starts if u == t] + ([leaves[d["t0"][1]]] if d.get("t0") else [0]))
            off = leaves[t] - base
            for k in range(1, EARLY_DECADES + 1):
                leaves[t] = base + off / Fr(10) ** k
                with mpmath.workdps(DPS):
                    res = _point(ctx, leaves, only={q})[q]
                EQUI["law"] = q
                res = _tied(_settle(lambda: _point(ctx, leaves, only={q})[q], res, strict=not laws[q]["fails"]))
                if not isinstance(res, list):
                    break                                      # not evaluable at this point: the next try
                if not any(len(c) > 2 and not _ok(c) and c[0].endswith("past extinction") for c in res):
                    _record(L, res)
                    break
            if L["checks"].get("rate law", (0, 0))[0]:
                return

    for q, L in laws.items():
        if q is not None and L["extinct"] and not L["checks"].get("rate law", (0, 0))[0]:
            early(q, L)
            if not L["checks"].get("rate law", (0, 0))[0]:
                _count(L["undecided"], "no point before extinction")
    if ctx.interval is not None:
        for k in range(len(rows[next(iter(rows))])):
            row = {q: Fr(float(rows[q][k])) for q in ctx.leaves if q in rows}
            with mpmath.workdps(DPS):
                res = _approximation_at(ctx, row)
            EQUI["law"] = STEP
            _record(laws[STEP], _settle(lambda: _approximation_at(ctx, row), res))
    for q, n in side_count.items():
        laws[q]["sides"] = n
        laws[q]["sides_tried"] = side_tried[q]
    comp = laws.pop(None)
    step = laws.pop(STEP, None)
    extra = [comp] + ([step] if step else [])
    for L in [*laws.values(), *extra]:
        L["verdict"] = _verdict(L)
    vs = {L["verdict"] for L in [*laws.values(), *extra]}
    verdict = next(v for v in VERDICTS if v in vs)
    out = {"verdict": verdict, "laws": list(laws.values()), "composition": comp, "notes": notes}
    if step:
        out[STEP] = step
    return out


OUTSIDE_MISS = "misses outside a premise"   # a law that misses only where its premises put the point outside
VERDICTS = ("fail", OUTSIDE_MISS, "undecided", "no real point", "unevaluated", "extinction", "pass")   # a draw
# takes the first one any law has


def _rec(q, kind, role):
    return {"q": q, "kind": kind, "role": role, "points": 0, "holds": 0, "fails": 0, "extinct": 0, "skipped": 0,
            "own": 0, "large": 0, "pole": 0, "tie": 0, "before": 0, "outside": 0, "outside_misses": 0, "outside_checks": {}, "outside_undecided": 0, "float": 0, "worst": 0.0, "checks": {}, "undecided": {}, "premise": {}, "past": {}}


def _count(d, key):
    d[key] = d.get(key, 0) + 1


def _tied(results):
    """TIE where a side of the law's separated rate vanishes identically at the point (leaves drawn equal make a
    coefficient of the rate 0) and the law's constant-coefficient model does not decide the point (paths.VANISH: the
    other side is not real at the start or on the way), and no check misses there; else results. Where it decides it
    (paths.Law1: still, y = y0 at every time; vertical, for a law written for dt/dy, t = t0 for every y), the checks
    are decided. Such a point says nothing about the integrated law, as a pole says nothing about the formula: it is
    counted apart, and a law with no other point is unevaluated. A check that misses at the point still fails; a
    VANISH check at such a point counts as undecided (_record), never as a tie."""
    if isinstance(results, Why) and str(results.detail).endswith(P.VANISH):
        return TIE
    if not isinstance(results, list) or not any(len(c) == 2 and c[1] == P.VANISH for c in results):
        return results
    if any(len(c) > 2 and not _ok(c) and not _apart(c[0]) for c in results):
        return results
    return TIE


def _record(rec, results):
    """Count one point's results for a law: its checks, or why it was not evaluable there. Counted apart: undecided
    (a check missing beyond 2^MAG_MAX, "large"; the step budget spent, "cap"; a value below 2^-MAG_MAX where the law has
    a solution, "small"; a value check the path does not decide, by its reason), premise (where the formula is not real: what the premise found, or why it was not decided), past
    (a value past the time the solution blows up or leaves its domain: the formula is real where the law's solution
    no longer is)."""
    if not isinstance(results, list):
        rec["skipped"] += 1
        rec["own"] += results == OWN
        rec["large"] += results == LARGE
        rec["pole"] += results == POLE
        rec["tie"] += results == TIE
        rec["before"] += results == BEFORE
        rec["outside"] += results == OUTSIDE
        if results in (LARGE_MISS, CAP, SMALL):
            _count(rec["undecided"], {LARGE_MISS: "large", CAP: "cap", SMALL: "small"}[results])
        if getattr(results, "detail", None):
            _count(rec["premise"], results.detail)
        return
    rec["points"] += 1
    for c in results:
        if len(c) == 2:                                        # a check the path does not decide
            _count(rec["undecided"], f"{c[0]}: {c[1]}")
            continue
        ok = _ok(c)
        if not ok and c[0].endswith("past extinction"):         # a miss past the extinction time: counted apart
            rec["extinct"] += 1
            continue
        if not ok and c[0].startswith(VALUE + " past "):        # past a blow-up or the end of the domain: apart
            _count(rec["past"], c[0][len(VALUE + " past "):])
            continue
        rec["holds" if ok else "fails"] += 1
        rec["float"] += ok and not _holds(c[1], c[2])            # held only within its float floor
        rel = float(abs(c[1]) / c[2]) if c[2] else float(abs(c[1]))
        if not ok:
            rec["worst"] = max(rec["worst"], rel)
        h = rec["checks"].setdefault(c[0], [0, 0])
        h[0 if ok else 1] += 1


def _verdict(rec):
    """fail: a check misses at an evaluated point; misses outside a premise (OUTSIDE_MISS): none misses, but the law's
    formula misses at a point its derivation's premises put outside (outside_misses, _misses_outside; the checks that
    miss there, outside_checks), which marks either where the law makes no claim (a domain limit, a branch point, a
    tie), where the system continues in a way the formula does not describe (past an extinction, RESTS), or a wrong
    formula a premise hides, so the law does not pass and is counted apart, to be read (outside points where a check
    is not decided are counted beside it, outside_undecided); undecided: none misses, but one is not decided at a point
    (a miss beyond 2^MAG_MAX, the step budget spent, a value check the path does not decide), inside the premises or
    at a point outside them ("outside: <reason>"), so the law does not pass; extinction: every miss is past its extinction time and the rate law holds at other points (with none there,
    even after points drawn before the extinction time, check's early points, the law is undecided); pass: it holds at
    every evaluated point; else no real point (its own value is never real) or unevaluated."""
    if rec["fails"]:
        return "fail"
    if rec.get("outside_misses"):
        return OUTSIDE_MISS
    if rec["undecided"] or (rec["extinct"] and not rec["checks"].get("rate law", (0, 0))[0]):
        return "undecided"
    if rec["holds"]:
        return "extinction" if rec["extinct"] else "pass"
    return "no real point" if rec["own"] else "unevaluated"
