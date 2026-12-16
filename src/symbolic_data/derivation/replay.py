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
  for a coefficient;
- an order-2 law (``R2``): y'' = sum c_u (y - r) + sum c_v y' + sum c_s along the solution;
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
digits (and at as many digits as the point's largest value has, up to MAX_DPS, where that is more), and one that
still misses gets a float floor: how far its residual moves when every float literal of the solutions and the
formula moves by FLOAT_EPS (the generator folds float coefficients, so a steep function can carry their rounding
above TOL; a wrong solution misses by far more). Holds within the floor are counted (``float``).

Verdicts per law: ``pass`` (every check holds at every evaluated point), ``fail`` (a check misses at an evaluated
point), ``extinction`` (every miss is the rate law's past the time its solution reaches the reference state, where
y - r changes sign or touches zero between t0 and the point's t: a decay continued past zero; the law holds
everywhere else), ``no real point`` (the law's own solution is not real at any point where its inputs are, such as q
from q^2 + x^2 = 0), ``unevaluated`` (its inputs are never real, or its values are beyond 2^MAG_MAX, which TooLarge
skips and counts apart). A draw takes the first verdict of fail, no real point, unevaluated, extinction, pass that
any of its laws or its composition has.

New node kinds register a rule in RULES: rule(ctx, q, node, env) -> [(check name, residual, scale)], raising Skip
where the point is outside the law's domain.
"""
from fractions import Fraction as Fr

import math

import mpmath

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import expr as X
from symbolic_data.derivation import network as N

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


class TooLarge(Skip):
    """A value beyond 2^MAG_MAX in magnitude (or a trigonometric argument beyond 2^TRIG_MAX): far outside any float,
    and costly to evaluate. Such points are skipped and counted apart (never read as a law without real points)."""


class Unsupported(Exception):
    """A node the checker cannot evaluate."""


# ---------------------------------------------------------------- evaluation
def mp(v):
    if isinstance(v, Fr):
        return mpmath.mpf(v.numerator) / v.denominator
    return mpmath.mpf(v)


def _real(v):
    if isinstance(v, mpmath.mpc) or not mpmath.isfinite(v):
        raise Skip
    return v


JITTER = {"eps": 0, "pattern": 0}   # a relative change of every float literal (the float error a check can carry)
FLOAT_PATTERNS = 4                   # patterns of directions in which the literals move, for a check's float floor
FLOAT_SHRINK = (1, 2 ** 4, 2 ** 8, 2 ** 12)   # divisors of FLOAT_EPS, tried in turn where no pattern evaluates


def _jitter_sign(x):
    """The direction (+1 or -1) in which float literal x moves under the current pattern."""
    return 1 if hash(x if not JITTER["pattern"] else (x, JITTER["pattern"])) & 1 else -1


TRACK = {"on": False, "mag": 0}   # while on: the largest binary magnitude of any value the evaluation produces


def value(n, env):
    """An expr.py node at quantity values env (id -> mpf). While TRACK is on, also the largest magnitude seen."""
    v = _value(n, env)
    if TRACK["on"] and v and mpmath.isfinite(v):
        TRACK["mag"] = max(TRACK["mag"], int(mpmath.mag(v)))
    return v


def _value(n, env):
    k = n[0]
    if k == "n":
        v = mp(n[1])
        if JITTER["eps"] and isinstance(n[1], float):
            v *= 1 + JITTER["eps"] * _jitter_sign(n[1])
        return v
    if k == "pi":
        return +mpmath.pi
    if k == "s":
        return env[n[1]]
    if k == "+":
        return _real(mpmath.fsum(value(t, env) for t in n[1]))
    if k == "*":
        out = mpmath.mpf(1)
        for f in n[1]:
            out *= value(f, env)
        return _real(out)
    if k == "^":
        return _pow(value(n[1], env), value(n[2], env))
    if k == "f":
        return _fn(n[1], value(n[2], env))
    raise Unsupported(k)


def _pow(b, e):
    if b == 0 and e <= 0:
        raise Skip
    if b < 0 and e != int(e):
        raise Skip
    if b != 0 and abs(e) * abs(mpmath.log(abs(b), 2)) > MAG_MAX:
        raise TooLarge
    return _real(b ** e)


GROWTH = {"exp", "sinh", "cosh"}
PERIODIC = {"sin", "cos", "tan"}


def _fn(name, a):
    if name in DOMAIN and not DOMAIN[name](a):
        raise Skip
    if name in GROWTH and abs(a) > MAG_MAX * mpmath.ln2:
        raise TooLarge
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


def term_value(T, env):
    """A term ("T", sign, coefficient, [(base, exponent)]) written out from its data (not through expr.py)."""
    out = T[1] * coef_value(T[2])
    for b, a in T[3]:
        base = env[b[1]] if b[0] == "q" else _fn(b[1], mp(b[2]) * term_value(b[3], env))
        out *= _pow(base, env[a[1]] if isinstance(a, tuple) else mp(Fr(a)))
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
        X.SIGNED.clear()
        try:                                                   # the same loop as derive.execute, keeping each law's solution
            for q in reversed(self.order):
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

    def _dependent(self, q):
        """An order-1 law: whether the sign of y0 - r (the start against the reference state, which picks the branch of
        an even root through the start) was unknown when it was solved (self.sides); solved for a parameter, also its
        solution for y (the same law in the dependent role, which the solver builds first and inverts for the
        parameter) and, where the solver has one, for t. All in the solver's sign context."""
        n = self.rel[q]
        if n[0] == "R1" and n[3]["r"] is not None and D.plans(n[3])[0]["name"] not in D.PHASE:
            b0 = D.opt(n[3]["y0"], X.ZERO) - D.ex(n[3]["r"])
            if not (X.positive(b0.n) or X.positive((-b0).n)):
                self.sides[q] = True
        if n[0] == "R1" and n[2] == "parameter":
            self.ysol[q] = D.ex(("R1", n[3]["y"], "dependent", n[3]))
            try:
                self.tsol[q] = D.ex(("R1", n[3]["t"], "independent", n[3]))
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
                except TooLarge:
                    self.why[q] = LARGE
                    raise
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
    for P in chain:
        if isinstance(x, tuple):
            v = P[-1] * (x[1] ** (len(P) - 1))
        else:
            v = sum(c * x ** i for i, c in enumerate(P))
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


def _premise_real(ctx, q, node, env, large=False):
    """Where the law's formula is not real (or too large to evaluate, large) at a point: has the law itself (the
    premise) a real solution for its quantity there? True: yes, so the point is a fail; False: no; None: not decided.
    Balances are decided exactly (_balance_real), order-2 laws in the dependent role by the condition of their
    declared case (_force_real; too large is not decided for them); order-1 laws, the other roles, rates and network
    states are not decided: a real solution of an order-1 law at t needs it to exist from the start up to t."""
    if node[0] == "BAL":
        return _balance_real(node, q, env, large)
    if node[0] == "R2" and node[2] == "dependent" and not large:
        return _force_real(node, env)
    return None


def _rates(ctx, q, node, env, d):
    """(y, t, y', y'' or None) along the solution, from the law's solution for its slot quantity."""
    y, t, role = d["y"][1], d["t"][1], node[2]
    second = node[0] == "R2"
    if role == "dependent":
        y1 = _diff(ctx, q, env, t)
        y2 = _diff(ctx, q, env, t, 2) if second else None
    elif role == "independent":
        T1 = _diff(ctx, q, env, y)
        if T1 == 0:
            raise Skip
        y1 = 1 / T1
        y2 = -_diff(ctx, q, env, y, 2) / T1 ** 3 if second else None
    else:
        Pt, Py = _diff2(ctx, q, env, t, y, (1, 0)), _diff2(ctx, q, env, t, y, (0, 1))
        if Py == 0:
            raise Skip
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
    law = ("rate law", lhs - rhs, abs(lhs) + mpmath.fsum(abs(x) for x in parts) ** p.denominator)
    py, _ = D.plans(d)
    role = node[2]
    y0 = env[d["y0"][1]] if d["y0"] is not None else mpmath.mpf(0)
    t0 = env[d["t0"][1]] if d["t0"] is not None else mpmath.mpf(0)
    ysol = ctx.sol[q] if role == "dependent" else ctx.ysol.get(q)
    if not _holds(law[1], law[2]) and ysol is not None and py["name"] not in D.PHASE and _reaches(d) and \
            _extinct(ysol, d, env, rv, t0):
        law = ("rate law past extinction",) + law[1:]
    out = [law]
    if role == "parameter":
        out.append(_inverse(ctx, q, d, env, yv, tv))
    if py["name"] not in D.PHASE:                              # the constant is an initial value: y(t0) = y0
        if role == "independent":
            at = value(ctx.sol[q].n, {**env, d["y"][1]: y0})
            out.append(("initial value", at - t0, abs(at) + abs(t0)))
        else:
            at = value(ysol.n, {**env, d["t"][1]: t0})
            out.append(("initial value", at - y0, abs(at) + abs(y0) + abs(rv)))
    return out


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
        fm, fo = _reflection_floor(ctx, q, env, checks, m, o)
    if not _holds(m, ms, fm):
        return None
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


def _float_moves(measure, valid=lambda r: True):
    """measure() with every float literal moved by FLOAT_EPS / s, once per pattern of directions, keeping the results
    that evaluate (no Skip) and are valid; for the first s in FLOAT_SHRINK at which any is kept. Returns (results, s);
    a floor is s times the largest move of a residual over them, the move scaled back to FLOAT_EPS (linearly). Where
    a value is steep in a literal (sin of an argument near 10^16, which 9 ulp of a literal turn by a few radians),
    every pattern at FLOAT_EPS can take a value out of its domain or the check onto another branch; a smaller move
    then measures the same float error. ([], 1) where no move evaluates."""
    for s in FLOAT_SHRINK:
        out = []
        for pattern in range(FLOAT_PATTERNS):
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


def _reflection_floor(ctx, q, env, checks, m, o):
    """The float floors of the two reflected-branch checks: the largest move of each residual over FLOAT_PATTERNS
    patterns in which every float literal of the coefficient's formula (its value at the point is evaluated again) and
    of the solution moves by FLOAT_EPS (_float_moves). The reflected solution subtracts nearly equal terms where the
    formula holds the coefficient to a float's rounding (1/c folded to a float with c a literal of the law), as the
    principal direction does (_backward)."""
    moves, s = _float_moves(lambda: checks({**env, q: value(ctx.sol[q].n, env)}))
    fm = s * max((abs(mj - m) for (mj, _), _ in moves), default=mpmath.mpf(0))
    fo = s * max((abs(oj - o) for _, (oj, _) in moves), default=mpmath.mpf(0))
    return fm, fo


def _backward(sol, env, p, miss, v):
    """The parameter's backward error for a direction that misses by `miss`: one Newton step in the parameter,
    step = miss / (d sol / d p), taken only where the solution at the stepped value meets v (|sol - v| within TOL);
    then the check (inverse, step, |p| + |p - step|), which holds where the step is within TOL of the parameter's
    value. None where the derivative is not real, finite and nonzero, or the step does not land on the solution."""
    pv = env[p]
    try:
        slope = _real(_d(lambda x: value(sol.n, {**env, p: x}), pv, 1))
        if not slope or not mpmath.isfinite(slope):
            return None
        step = miss / slope
        landed = value(sol.n, {**env, p: pv - step})
    except (Skip, ZeroDivisionError):
        return None
    if not _holds(landed - v, abs(landed) + abs(v)):
        return None
    return ("inverse", step, abs(pv) + abs(pv - step))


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
    return [("force law", y2 - rhs, abs(y2) + mpmath.fsum(abs(x) for x in parts))]


def rule_diff(ctx, q, node, env):
    s = node[2][1]
    f = (lambda x: value(ctx.xsol[q].n, {**env, s: x}))
    part = _real(_d(f, env[s], 1))
    return [("rate", env[q] - part, abs(env[q]) + abs(part))]


def rule_network(ctx, q, node, env):
    """No check at a trajectory point: the law's value is its readout by construction. A network is checked at states
    of the network itself (_network_point)."""
    return []


RULES = {"BAL": rule_balance, "R1": rule_rate1, "R2": rule_rate2, "DIFF": rule_diff, "NET": rule_network}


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
    """A check (name, residual, scale[, float floor]) holds."""
    return _holds(c[1], c[2], c[3] if len(c) > 3 else 0)


PRECISIONS = (DPS, 160, 640)    # a check that fails is evaluated again at more digits before it counts as failing
MAX_DPS = 50000                 # the most digits a check is evaluated at, for points with values beyond 10^600
FLOAT_EPS = 1e-15               # relative move of every float literal that measures a check's float error (about 9 ulp)
UPSTREAM, OWN, LARGE = "upstream", "own", "large"   # why a law is not evaluable at a point: an input is not real
# there, its own value is not, or a value is too large (TooLarge)


def _evaluate(ctx, q, n, env):
    """The law's checks at the point; UPSTREAM where an input is not real, OWN / LARGE where its own value or one its
    check needs is not real / too large, unless the law itself has a real solution there (_premise_real): then the
    point fails ("no real formula" / "formula too large")."""
    if any(x not in env for x in ctx.needs[q] - {q}):
        return UPSTREAM
    if q not in env:
        why = ctx.why.get(q, OWN)
    else:
        try:
            return RULES[n[0]](ctx, q, n, env)
        except TooLarge:
            why = LARGE
        except (Skip, ZeroDivisionError):                      # a value the check needs is not real (or infinite) here
            why = OWN
    try:
        real = _premise_real(ctx, q, n, {x: v for x, v in env.items() if x != q}, why == LARGE)
    except (Skip, ZeroDivisionError):
        real = None
    if real:
        if why == LARGE:                                       # an intermediate value may overflow, not the formula's
            res = _wider(ctx, q, n, env)
            if isinstance(res, list) and all(_ok(c) for c in res):
                return res
        return [("formula too large" if why == LARGE else "no real formula", mpmath.mpf(1), mpmath.mpf(1))]
    return why


WIDER = 16    # a formula too large to evaluate is evaluated once more with a magnitude bound this many times as wide


def _wider(ctx, q, n, env):
    """The law's checks with the magnitude bound WIDER times as wide (MAG_MAX), or None where its values exceed even
    that or are not real: a formula whose intermediate values overflow while its value and the law's do not (x e^K /
    (y e^K)) is evaluated there, and holds or fails by its checks."""
    global MAG_MAX
    saved, on = MAG_MAX, TRACK["on"]
    MAG_MAX, TRACK["on"] = saved * WIDER, False                # its values lie beyond the bound: they size nothing
    try:
        return RULES[n[0]](ctx, q, n, env if q in env else {**env, q: value(ctx.sol[q].n, env)})
    except (Skip, ZeroDivisionError):
        return None
    finally:
        MAG_MAX, TRACK["on"] = saved, on


def _point(ctx, leaves, only=None, sides=None):
    """{law: [(check, residual, scale)], or UPSTREAM / OWN where it is not evaluable at this point} and the
    composition's (key None), at the working precision; only: the laws to check (default all). sides (a dict) gets,
    for each law in ctx.sides evaluated here, the sign of y0 - r at the point."""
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
        out[q] = _evaluate(ctx, q, n, env)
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


def _settle(compute, res=None, precisions=PRECISIONS, floor=True):
    """compute() at each precision in turn until every check holds; then, where the check's own evaluation produces
    values of 2^m with more digits than the last precision, once more at that many digits plus 60 (at most MAX_DPS):
    terms of that size can cancel to a check's small residual, which fewer digits cannot resolve. A check that still
    fails while those values exceed 2^MAG_MAX (beyond about 10^39456, as a power beyond the bound) is not decided at
    the point: LARGE, skipped as such. Within that bound the last rung has the digits the values need (at most about
    39,500, below MAX_DPS). A check that still fails gets a float floor: how far its residual moves when every float
    literal of the solutions and the formula moves by FLOAT_EPS, at the digits of its last evaluation (so a residual
    that has no float literal moves by nothing and gets no floor). Each literal moves up or down; the floor is the
    largest move over FLOAT_PATTERNS patterns of these directions, since in any one pattern the moves of two literals
    can cancel; where no pattern evaluates, a smaller move scaled back (_float_moves). The generator folds float
    constants (a fitted coefficient times 1/2, say), so a solution carries their rounding, and a steep function (exp
    of a large argument) can raise it above TOL; a wrong solution leaves residuals far above the floor."""
    if res is not None and (not isinstance(res, list) or all(_ok(c) for c in res)):
        return res
    ladder = list(precisions[1 if res is not None else 0:])
    mag = _magnitude(compute, precisions[0])
    need = int(mag * 0.30103) + 60
    if precisions[-1] < need <= MAX_DPS:
        ladder.append(need)
    for dps in ladder:
        with mpmath.workdps(dps):
            res = compute()
        if not isinstance(res, list) or all(_ok(c) for c in res):
            return res
    if mag > MAG_MAX:                                          # values beyond the magnitudes the checker evaluates
        return LARGE
    if not floor:
        return res
    names = [c[0] for c in res]                                # the same checks (a branch can change with the literals)
    with mpmath.workdps(ladder[-1] if ladder else precisions[0]):
        moves, s = _float_moves(compute, lambda m: isinstance(m, list) and [c[0] for c in m] == names)
    if not moves:
        return res
    return [c if _ok(c) else (*c[:3], s * max(abs(m[i][1] - c[1]) for m in moves)) for i, c in enumerate(res)]


def _magnitude(compute, dps):
    """The largest binary magnitude of the values compute() produces at dps digits (the quantities' own values, which
    each law's check reads, included; the evaluation of the quantities from the leaves, the extinction scan and the
    evaluation at the wider bound (_wider) excluded)."""
    TRACK["on"], TRACK["mag"] = True, 0
    try:
        with mpmath.workdps(dps):
            compute()
    except (Skip, ZeroDivisionError):                          # TooLarge included
        pass
    finally:
        TRACK["on"] = False
    return TRACK["mag"]


def _leaf(rng, wide=False):
    """A random positive rational leaf: p/q with p, q in 1..30, times 10^k with k in -4..4 when wide (to reach regions
    that need leaves of different magnitudes, such as a start below its reference state, or a law real only there)."""
    v = Fr(int(rng.integers(1, 31)), int(rng.integers(1, 31)))
    return v * Fr(10) ** int(rng.integers(-4, 5)) if wide else v


def check(tr, e=None, rng=None, min_points=16, max_points=32, extra_points=1000, side_points=4, side_tries=50,
          ctx=None):
    """Replay one draw (trajectory tr, formula e as derive.sample returns them). Returns a dict: verdict, laws (one
    entry per law: q, kind, role, holds, fails, skipped, own, float, verdict, worst relative residual, checks: {name:
    [holds, fails]}), composition (the same fields), notes.

    Points alternate between narrow leaves and leaves spread over eight decades. Sweeps of every law run until each
    law is evaluated at min_points points (at most max_points sweeps). A law still short of min_points, or an order-1
    law whose start-against-reference sign was unknown when it was solved and that is evaluated on fewer than
    side_points points of a side, then gets up to extra_points more wide points of its own (laws: sides, the points
    where the law is real on each side; sides_tried, the points that reached each side). A side reached side_tries
    times is given up: the law is real at fewer than side_points of them. Leaves are positive, as the generator takes
    every input quantity to be, so a side can also stay out of reach in all the sweeps: a start whose sign the inputs
    fix although the solver could not tell it (y0 - r = q3 + q4, a sum, is not known positive; y0 - r = -1/(q3^2 q11)
    with q3 a signed intermediate). A check that misses is evaluated again at more digits, and then gets its float
    floor, before it counts."""
    import numpy as np
    rng = np.random.default_rng(0) if rng is None else rng
    ctx = Context(tr, e) if ctx is None else ctx
    laws = {q: _rec(q, n[0], n[2] if n[0] != "DIFF" else "rate") for q, n in ctx.rel.items()}
    laws[None] = _rec(None, "composition", "")
    notes = []
    for q, n in ctx.rel.items():
        if n[0] == "DIFF":
            held = [x for x in ctx.inputs[q] if x != n[2][1] and ctx.depends(x, n[2][1])]
            if held:
                notes.append(f"q{q} = d q{n[3][1][1]} / d q{n[2][1]} holds q{held} fixed, which depend on q{n[2][1]}")
        if n[0] == "NET":
            for _ in range(3):
                state = network_state(n[3], rng)
                _record(laws[q], _settle(lambda: _network_point(n, state)))

    side_count = {q: {1: 0, -1: 0} for q in ctx.sides}
    side_tried = {q: {1: 0, -1: 0} for q in ctx.sides}

    def sweep(only, wide):
        leaves = {q: _leaf(rng, wide) for q in ctx.leaves}
        sides = {}
        with mpmath.workdps(DPS):
            first = _point(ctx, leaves, only=None if only is None else only - {None}, sides=sides)
        for q, res in first.items():
            if only is None or q in only:
                _record(laws[q], _settle(lambda: _point(ctx, leaves, only={q} - {None})[q], res))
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
    for q, n in side_count.items():
        laws[q]["sides"] = n
        laws[q]["sides_tried"] = side_tried[q]
    comp = laws.pop(None)
    for L in [*laws.values(), comp]:
        L["verdict"] = _verdict(L)
    vs = {L["verdict"] for L in [*laws.values(), comp]}
    verdict = next(v for v in VERDICTS if v in vs)
    return {"verdict": verdict, "laws": list(laws.values()), "composition": comp, "notes": notes}


VERDICTS = ("fail", "no real point", "unevaluated", "extinction", "pass")   # a draw takes the first one any law has


def _rec(q, kind, role):
    return {"q": q, "kind": kind, "role": role, "points": 0, "holds": 0, "fails": 0, "extinct": 0, "skipped": 0,
            "own": 0, "large": 0, "float": 0, "worst": 0.0, "checks": {}}


def _record(rec, results):
    """Count one point's results for a law: its checks, or why it was not evaluable there."""
    if not isinstance(results, list):
        rec["skipped"] += 1
        rec["own"] += results == OWN
        rec["large"] += results == LARGE
        return
    rec["points"] += 1
    for c in results:
        ok = _ok(c)
        if not ok and c[0].endswith("past extinction"):         # a miss past the extinction time: counted apart
            rec["extinct"] += 1
            continue
        rec["holds" if ok else "fails"] += 1
        rec["float"] += ok and not _holds(c[1], c[2])            # held only within its float floor
        rel = float(abs(c[1]) / c[2]) if c[2] else float(abs(c[1]))
        if not ok:
            rec["worst"] = max(rec["worst"], rel)
        h = rec["checks"].setdefault(c[0], [0, 0])
        h[0 if ok else 1] += 1


def _verdict(rec):
    """fail: a check misses at an evaluated point; extinction: every miss is a rate law's past its extinction time and
    the rate law holds at other points (with none there, the misses count as failures); pass: it holds at every
    evaluated point; else no real point (its own value is never real) or unevaluated."""
    if rec["fails"] or (rec["extinct"] and not rec["checks"].get("rate law", (0, 0))[0]):
        return "fail"
    if rec["holds"]:
        return "extinction" if rec["extinct"] else "pass"
    return "no real point" if rec["own"] else "unevaluated"
