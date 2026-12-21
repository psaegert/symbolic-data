"""The solution through a law's start, for the replay checker (replay.py): the value check along the path of order-1
and order-2 laws, and the premise of an order-1 law where its formula is not real.

Order 1. The generator draws only separable rate laws: y'^p = f(u) g(t) with u = y - r, f(u) = sum_a C_a u^a and
g(t) = sum_b C_b t^b, one of the two a single power and every coefficient constant (derive._groups refuses the rest).
With E = 1/p the law is y' = (f g)^E. For an odd numerator of p (p = +-1, +-1/2) E is an integer and the law has one
solution through its start; for an even numerator (p = +-2) y' = sigma |f g|^E with either sign sigma, where f g >= 0.
Integrating the separated law from the start (t0, u0) to (t, u):

    Phi(u) = int_u0^u f(v)^-E dv  =  sigma int_t0^t g(s)^E ds  =  sigma Gamma(t)

(|f|, |g| for an even numerator; sigma = 1 for an odd one). Each side is a one-dimensional integral: a single power in
closed form, a sum by tanh-sinh quadrature at the working precision (in pieces of at most a few decades, with the
tails where one power dominates in closed form), independently of the generator's integral table and of its
inversion.

From u0 the solution runs until the first obstacle of f in its direction: a root of f; u = 0 where an exponent is
fractional (the end of f's domain), negative (a pole of f) or positive with no constant term (a root of f at 0); or
infinity. Whether it reaches the obstacle in finite time follows exactly from the integrand's local power kappa there
(|u - u*|^kappa at a root of multiplicity mu, kappa = -mu E; |u|^(-a_min E) at 0; |u|^(-a_max E) at infinity): finite
iff kappa > -1 at a point, iff kappa < -1 at infinity. Reached, the obstacle ends the solution (kind):

- ``extinction``: f vanishes there with E > 0, so the rate does (a root that is not Lipschitz, as y' = -sqrt(y) at 0;
  past it the solution is not unique). With an even numerator the rate's sign may switch there instead: ``branch``;
- ``blow-up``: the value (infinity) or the rate (a root of f with E < 0, a pole of f with E > 0) becomes infinite;
- ``domain end``: f stays finite and nonzero at u = 0 where an exponent is fractional, so the solution leaves the
  real numbers there.

An obstacle that takes infinite time is never reached, and no value beyond it is on the solution. Where g has a root
between t0 and t the rate changes sign there: for an odd numerator the solution turns back (Phi(u(s)) = Gamma(s) still
holds, and it ends where Gamma leaves the range of Phi); for an even numerator y' = 0 there and the solution may switch
branch, so it is not unique (``g root``). A start on a root of f is the constant solution where the root is never
left (Lipschitz) and not unique where it is (``start on a branch point``).

Order 2. y'' = Uc (y - r) + Vc y' + S has constant coefficients and a constant source (derive.plan2 refuses the rest):
its solution through any start is the matrix exponential of z' = M z, z = (y, y', 1), so the value at t follows from
the value and the derivative at the law's start t = 0, where its constants are set.

Every step of a path computation (an integrand value, a bisection step, a propagation) counts against the law's
budget (STEPS, set by the checker); past it the computation raises Undecided("cap"). Steps, not seconds, so that a
check decides the same way on any machine.
"""
from fractions import Fraction as Fr

import math

import mpmath

END_TOL = mpmath.mpf(10) ** -15     # relative distance to an obstacle's time below which the end decides nothing
VANISH = "a side that vanishes"     # f = 0 or g = 0 identically, the other side not real at the start or on the way


class Undecided(Exception):
    """The path does not decide the point; reason names why."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class NotReal(Exception):
    """A side's value is not real at a point (a fractional power of a negative number, or a pole)."""


STEPS = {"left": None}   # steps left in the law's budget; None: no limit


def tick(n=1):
    """Count n steps against the budget; Undecided("cap") once it is spent."""
    if STEPS["left"] is not None:
        STEPS["left"] -= n
        if STEPS["left"] < 0:
            raise Undecided("cap")


INF = mpmath.inf
OBSTACLE = "obstacle"   # Law1.check: the formula's state lies beyond an obstacle of the law


def _sgn(x):
    return 1 if x > 0 else -1 if x < 0 else 0


def _mpq(k):
    return mpmath.mpf(k.numerator) / k.denominator


# ---------------------------------------------------------------- a side: P(x) = sum_k c_k x^k and its integrand
class Side:
    """P(x) = sum_k c_k x^k (k Fractions, c mpf) and the integrand P(x)^power (|P(x)|^power where even)."""

    def __init__(self, terms, power, even):
        self.terms = sorted((Fr(k), c) for k, c in terms.items() if c != 0)
        if not self.terms:
            raise Undecided(VANISH)
        self.power, self.even = Fr(power), even
        self.m = 1
        for k, _ in self.terms:
            self.m = self.m * k.denominator // math.gcd(self.m, k.denominator)
        self.lo, self.hi = self.terms[0][0], self.terms[-1][0]
        self.zero = self.m > 1 or self.lo != 0          # x = 0 is an obstacle (domain end, pole or root)
        self._P = self._sq = self._G = None

    def value(self, x):
        out = []
        for k, c in self.terms:
            if k == 0:
                out.append(c)
            elif x == 0:
                if k < 0:
                    raise NotReal
                out.append(mpmath.mpf(0))
            elif k.denominator == 1:
                out.append(c * x ** int(k))
            elif x < 0:
                raise NotReal
            else:
                out.append(c * mpmath.power(x, _mpq(k)))
        return mpmath.fsum(out)

    def phi(self, x):
        """The integrand at x."""
        tick()
        P = self.value(x)
        if P == 0 and self.power < 0:
            raise NotReal
        if self.even:
            return mpmath.power(abs(P), _mpq(self.power))
        return P ** int(self.power)

    def real_between(self, a, b):
        """Is P real and finite on the path between a and b? Only x = 0 can end its domain: P is not real below it
        where an exponent is fractional, and a pole there may end the path (an integral from 0 converges where its
        local power is above -1) but not lie inside it."""
        lo, hi = min(a, b), max(a, b)
        if self.m > 1 and lo < 0:
            return False
        if self.lo < 0 and lo < 0 < hi:
            return False
        return True

    # ------------------------------------------------------------ the integral of the integrand
    def integral(self, x0, x1):
        """int_x0^x1 of the integrand, the path between real and free of obstacles (the caller checks); an end may be
        +-INF or an obstacle where the integral converges. A single power in closed form; a sum by quadrature where no
        term dominates, and in closed form where one does (beyond cuts(): the leading term to the working precision),
        so that a path over thousands of decades costs no more than one over a few."""
        if x0 == x1:
            return mpmath.mpf(0)
        if len(self.terms) == 1:
            return self._mono(x0, x1)
        lo_x, hi_x = self.cuts()
        d = 1 if x1 > x0 else -1
        cuts = sorted((c for c in (-hi_x, -lo_x, mpmath.mpf(0), lo_x, hi_x) if d * (c - x0) > 0 and d * (x1 - c) > 0),
                      key=lambda c: d * c)
        pts, out = [x0] + cuts + [x1], []
        for a, b in zip(pts, pts[1:]):
            if max(abs(a), abs(b)) <= lo_x:
                out.append(self.lead(0)._mono(a, b))
            elif min(abs(a), abs(b)) >= hi_x:
                out.append(self.lead(-1)._mono(a, b))
            else:
                out.append(self._quad(a, b))
        return mpmath.fsum(out)

    def cuts(self):
        """(lo_x, hi_x): below lo_x in size the lowest term exceeds each other term by 2^(prec + 10 + log2 n), above
        hi_x the highest does; there the integrand is its leading term's to within the working precision."""
        bits = mpmath.mp.prec + 10 + len(self.terms).bit_length()
        (k0, c0), (k1, c1) = self.terms[0], self.terms[-1]
        lo_x = min((abs(c0 / c) / mpmath.mpf(2) ** bits) ** (1 / _mpq(k - k0)) for k, c in self.terms[1:])
        hi_x = max((abs(c / c1) * mpmath.mpf(2) ** bits) ** (1 / _mpq(k1 - k)) for k, c in self.terms[:-1])
        return lo_x, hi_x

    def lead(self, i):
        """The side of term i alone (0: the lowest, -1: the highest)."""
        k, c = self.terms[i]
        return Side({k: c}, self.power, self.even)

    def _quad(self, x0, x1):
        val, err = mpmath.quad(self.phi, _breaks(x0, x1), error=True, maxdegree=10)
        # an end on an integrable singularity (a root of f the solution reaches) costs half the digits
        if not mpmath.isfinite(val) or err > mpmath.mpf(10) ** (-(mpmath.mp.dps // 2)) * max(abs(val), 1):
            raise Undecided("quadrature")
        return val

    def _mono(self, x0, x1):
        """int (c x^k)^power dx in closed form: A x^e with e = k power (|c|, |x| where even)."""
        (k, c), = self.terms
        e = k * self.power
        A = mpmath.power(abs(c), _mpq(self.power)) if self.even else c ** int(self.power)
        whole = e.denominator == 1 and not self.even             # x^e real and signed for negative x

        def F(x):
            if x in (INF, -INF):
                if e + 1 < 0:
                    return mpmath.mpf(0)
                raise Undecided("an infinite integral")
            if e == -1:
                if x == 0:
                    raise Undecided("an infinite integral")
                return mpmath.log(abs(x))
            if x == 0:
                if e + 1 <= 0:
                    raise Undecided("an infinite integral")
                return mpmath.mpf(0)
            if whole:
                return x ** int(e + 1) / int(e + 1)
            if x < 0 and not self.even:
                raise NotReal
            return _sgn(x) * mpmath.power(abs(x), _mpq(e + 1)) / _mpq(e + 1)
        if e == -1 and (x0 < 0) != (x1 < 0):
            raise Undecided("an infinite integral")
        return A * (F(x1) - F(x0))

    # ------------------------------------------------------------ roots, exactly (Sturm's theorem in v = x^(1/m))
    def poly(self):
        """P as a polynomial in v = x^(1/m), exact coefficients lowest degree first, divided by v^(lo m) so that it
        does not vanish at v = 0 (x^lo times it is P(x))."""
        if self._P is None:
            n = {int(k * self.m): _exact(c) for k, c in self.terms}
            low = min(n)
            P = [Fr(0)] * (max(n) - low + 1)
            for e, c in n.items():
                P[e - low] = c
            self._P = P
        return self._P

    def _v(self, x):
        if x in (INF, -INF):
            return ("inf", 1 if x > 0 else -1)
        return _exact(x) if self.m == 1 else _exact(mpmath.root(x, self.m))

    def _x(self, v):
        return v if self.m == 1 else v ** self.m

    def is_root(self, x):
        """Is x (exactly) a root of P? x = 0 is one where every exponent is positive."""
        if x == 0:
            return self.lo > 0
        try:
            return _peval(self.poly(), self._v(x)) == 0
        except (ValueError, ZeroDivisionError):
            return False

    def roots(self, a, b):
        """The roots of P strictly between a and b (x = 0 excluded: an obstacle of its own), with multiplicities,
        ordered from a towards b: [(x, mu)]. a, b finite or infinite, on one side of 0 where m > 1."""
        P = self.poly()
        if len(P) < 2:
            return []
        lo, hi = (a, b) if a < b else (b, a)
        vl, vh = self._v(lo), self._v(hi)
        if self._sq is None:
            self._G = _gcd(P, _deriv(P))
            self._sq = P if len(self._G) <= 1 else _div(P, self._G)
        sq = self._sq
        out = []
        for il, ih in _isolate(sq, vl, vh):
            mu, G = 1, self._G
            while len(G) > 1 and _count(G, il, ih) > 0:
                mu, G = mu + 1, _gcd(G, _deriv(G))
            out.append((self._x(_refine(sq, il, ih)), mu))
        out = [(x, mu) for x, mu in out if x != 0 and lo < x < hi]
        return out if a < b else out[::-1]

    def kappa(self, at, mu=1):
        """The integrand's local power: |x - at|^kappa at a finite point (a root of multiplicity mu, or 0 with the
        lowest exponent), |x|^kappa at infinity."""
        if at in (INF, -INF):
            return self.hi * self.power
        if at == 0:
            return self.lo * self.power
        return mu * self.power


def _finite_at(kappa, at):
    return kappa < -1 if at in (INF, -INF) else kappa > -1


def _breaks(x0, x1):
    """Break points for the quadrature from x0 to x1: geometric where the path spans decades, 0 where it crosses 0."""
    if x0 in (INF, -INF):
        return _breaks(x1, x0)[::-1]
    if x1 in (INF, -INF):
        mid = x0 + _sgn(x1) * max(abs(x0), 1)
        return _breaks(x0, mid) + [x1]
    if x0 != 0 and x1 != 0 and (x0 < 0) != (x1 < 0):
        return _breaks(x0, mpmath.mpf(0)) + _breaks(mpmath.mpf(0), x1)[1:]
    a, b = abs(x0), abs(x1)
    if a == 0 or b == 0 or max(a, b) / min(a, b) < 10:
        return [x0, x1]
    n = min(int(abs(mpmath.log10(b / a)) / 4) + 1, 512)      # at most four decades a piece, up to 2,048 decades
    s = _sgn(x0 + x1)
    return [x0] + [s * a * (b / a) ** (mpmath.mpf(j) / n) for j in range(1, n)] + [x1]


# ---------------------------------------------------------------- order 1: obstacles, the value check, the premise
def _defined(exps, a, b):
    """Are the powers x^k (k in exps) real and finite for every x between a and b? As Side.value: a fractional power is
    not real below 0, a negative power not finite at 0."""
    lo, hi = min(a, b), max(a, b)
    if lo < 0 and any(k.denominator != 1 for k in exps):
        return False
    return not (lo <= 0 <= hi and any(k < 0 for k in exps))


class Law1:
    """y' = (f(u) g(t))^E: f, g as Sides with powers -E and E. Where a side vanishes identically at the point's
    coefficients (leaves drawn equal make every coefficient of f, or of g, 0), the law's own model, its coefficients
    held constant over the path, decides the point; f or g is then None. For E > 0 the rate is 0 along the whole path:
    the law is still (self.still), and its solution through the start stays there, u = u0 at every time. For E < 0
    (the law gives dt/dy, which is 0) the rate is infinite: the law is vertical (self.vertical), and its solution is
    t = t0 for every u, so no time after the start is on it."""

    def __init__(self, fterms, gterms, E):
        E = Fr(E)
        self.E, self.even = E, E.denominator % 2 == 0
        self.vanished = {}                                     # a side whose every coefficient is 0: its powers
        self.f, self.g = self._side(fterms, -E, "f"), self._side(gterms, E, "g")
        vanished = self.f is None or self.g is None
        self.still, self.vertical = vanished and E > 0, vanished and E < 0

    def _side(self, terms, power, name):
        try:
            return Side(terms, power, self.even)
        except Undecided as ex:
            if ex.reason != VANISH:
                raise
            self.vanished[name] = [Fr(k) for k in terms]
            return None

    def _still(self, u0, t0=None, t=None):
        """A still or vertical law (see the class): the vanished side's written powers must be real at the start (for
        f) or along the path (for g, where t is given), as they must be where their coefficients do not cancel
        (Side.value: a fractional power is not real below 0, a negative one not finite at 0), else the start or the
        path is not real (Undecided); and the other side must be real at the start, f(u0), or along the path, g on
        [t0, t]; else the side's vanishing does not decide the rate there, and Undecided(VANISH). False where no side
        vanished. A vertical law is read the same way, although its solution, t = t0, never leaves t0 and sweeps u:
        g is read along [t0, t], not at t0 alone, and the vanished side's powers at u0 only, not along u (a limit for
        a negative t0, or a fractional power of u with u < 0 away from u0)."""
        if not (self.still or self.vertical):
            return False
        if not _defined(self.vanished.get("f", ()), u0, u0):  # 0 u^(1/2) at u0 < 0: not real
            raise Undecided("start not real")
        if t is not None and not _defined(self.vanished.get("g", ()), t0, t):
            raise Undecided("not real on the path")
        try:
            if self.f is not None:
                self.f.value(u0)
            if self.g is not None and t is not None and not self.g.real_between(t0, t):
                raise NotReal
        except NotReal:
            raise Undecided(VANISH) from None
        return True

    def _kind(self, at):
        """What reaching an obstacle of f means: extinction / branch / blow-up / domain end (see the module)."""
        if at in (INF, -INF):
            return "blow-up"
        if at == 0 and self.f.lo == 0:
            return "domain end"
        vanishes = at != 0 or self.f.lo > 0                    # f -> 0 there (else a pole of f)
        if vanishes == (self.E > 0):
            return "branch" if self.even else "extinction"
        return "blow-up"

    def obstacle(self, u0, d, upto=None):
        """The first obstacle of f from u0 in direction d, strictly beyond u0 (and strictly before upto, where given):
        (x, kind, reached in finite time), or None."""
        f = self.f
        if f.m > 1 and u0 < 0:
            raise Undecided("start not real")
        if f.m > 1 and u0 == 0 and d < 0:                      # f is real only for u >= 0: the domain ends here
            return mpmath.mpf(0), "domain end", True
        end = upto if upto is not None else INF * d
        zero = f.zero and d * (0 - u0) > 0 and (upto is None or d * upto > 0)
        stop = mpmath.mpf(0) if zero else end
        roots = f.roots(u0, stop) if stop != u0 else []
        if roots:
            x, mu = roots[0]
            return x, self._kind(x), _finite_at(f.kappa(x, mu), x)
        if zero:
            return mpmath.mpf(0), self._kind(0), _finite_at(f.kappa(0), 0)
        if upto is None:
            return end, "blow-up", _finite_at(f.kappa(end), end)
        return None

    def start(self, u0):
        """None for an ordinary start (the rate is finite and nonzero there, or infinite: the solution leaves at once,
        Phi finite from u0, to either side the rate points); "constant" for a start at which the rate vanishes and
        that the solution never leaves (Lipschitz: Phi infinite from u0), and for a still law; raises where the rate
        vanishes and the solution may leave (start on a branch point: not unique) or the start is not real."""
        if self._still(u0):
            return "constant" if self.still else None
        f = self.f
        if f.m > 1 and u0 < 0:
            raise Undecided("start not real")
        root, pole = f.is_root(u0), u0 == 0 and f.lo < 0
        if not (root or pole):
            return None
        if root == (self.E < 0):                               # an infinite rate: the solution leaves at once
            leaves = [d for d in (1, -1) if self.toward(u0, d) == d]
            if len(leaves) != 1 and not self.even:             # to both sides (y y' = c from y = 0), or to none
                raise Undecided("start on a branch point")
            return None
        if u0 == 0:
            kap = f.kappa(0)
        else:
            P, v0, mu = f.poly(), f._v(u0), 0
            while P and _peval(P, v0) == 0:
                mu, P = mu + 1, _deriv(P)
            kap = f.kappa(u0, mu)
        if _finite_at(kap, u0):
            raise Undecided("start on a branch point")
        return "constant"

    def toward(self, u0, d, of="phi"):
        """The sign of the integrand (of="phi") or of f (of="value") just beyond u0 in direction d (before the first
        obstacle; 0 where the domain ends at u0)."""
        x, _, _ = self.obstacle(u0, d)
        if x == u0:
            return 0
        probe = (u0 + x) / 2 if x not in (INF, -INF) else u0 + d * max(abs(u0), 1)
        return _sgn(getattr(self.f, of)(probe)) or 1

    def ends(self, u0):
        """The first obstacle each way from u0: {d: (Phi there, its kind (None: never reached, Phi infinite), x)}."""
        f, out = self.f, {}
        for d in (1, -1):
            x, kind, finite = self.obstacle(u0, d)
            out[d] = (f.integral(u0, x), kind, x) if finite else (INF * d * self.toward(u0, d), None, x)
        return out

    def interval(self, u0):
        """The values Phi takes on the solution through u0, (lo, hi), with the obstacle's kind at each end."""
        return sorted((e[:2] for e in self.ends(u0).values()), key=lambda e: e[0])

    def _gpath(self, t0, t):
        """Gamma(t) and its extremes over [t0, t]; None where g is not real on the path; Undecided("g root") for an
        even numerator where g has a root between (a root at 0 included)."""
        g = self.g
        if t0 == t:
            return mpmath.mpf(0), mpmath.mpf(0), mpmath.mpf(0)
        if not g.real_between(t0, t):
            return None
        roots = g.roots(t0, t)
        if g.lo > 0 and min(t0, t) < 0 < max(t0, t):
            roots.append((mpmath.mpf(0), 1))
        if roots and self.even:
            raise Undecided("g root")
        G = g.integral(t0, t)
        ext = [mpmath.mpf(0), G] + [g.integral(t0, x) for x, _ in roots]
        return G, min(ext), max(ext)

    def check(self, u0, t0, u, t, du=0, du0=0, tol=0):
        """The value check at a point (u, t) of the formula, one of:
        ("value", residual, scale, why) -- how far sigma Gamma(t) lies from the values Phi takes on the formula's
            state within its tolerance, u +- tol du (du: the absolute size of u, |y| + |r| where u = y - r is a
            difference; the band is cut at an obstacle, where Phi may be infinite, so that a value that the
            evaluation cannot tell from a state the solution approaches forever holds), and its scale (the sizes of
            both sides and how far they move with the start's and the times' rounding); why names the reason a miss
            is not decided (an even numerator whose solution reaches a branch point before t may switch branch
            there), or None;
        ("past", kind) -- the solution through the start ends (kind) before t;
        ("beyond", OBSTACLE) -- the formula's state lies beyond an obstacle the solution has not passed by t (an
            equilibrium it approaches, a domain end);
        ("beyond", None) -- the formula's state lies where its rate is not real on the path;
        raises Undecided."""
        w = tol * du
        if self._still(u0, t0, t) and self.vertical:           # the point is on t = t0 only
            return "value", abs(t - t0), abs(t) + abs(t0), None
        if self._still(u0, t0, t) or self.start(u0) == "constant":
            return "value", max(abs(u - u0) - w, 0), du + du0, None
        f, g = self.f, self.g
        gp = self._gpath(t0, t)
        if gp is None:
            return "past", "domain end"
        G, gmin, gmax = gp
        ends = self.ends(u0)
        (lo, klo), (hi, khi) = sorted((e[:2] for e in ends.values()), key=lambda e: e[0])
        switch = None
        if self.even:
            sf = self.toward(u0, _sgn(u - u0) or 1, "value")
            sg = _sgn(g.value(t)) or _sgn(g.value(t0))
            if sf * sg < 0:
                return "beyond", None                          # y'^2 = f g < 0 on this path: no real rate
            if (abs(G) >= hi and khi == "branch") or (abs(G) >= -lo and klo == "branch"):
                switch = "branch point"
            elif abs(G) >= max(hi, -lo):
                if _near(abs(G), max(hi, -lo)):
                    raise Undecided("at the end")
                return "past", khi if hi >= -lo else klo
        else:
            if _near(gmin, lo) or _near(gmax, hi):
                raise Undecided("at the end")
            if gmin <= lo:
                return "past", klo
            if gmax >= hi:
                return "past", khi
        xm, xp = ends[-1][2], ends[1][2]
        a, b = max(u - w, xm), min(u + w, xp)
        if a > b or a == b and (a == xm or a == xp):           # the whole band lies beyond an obstacle
            if switch:
                raise Undecided(switch)
            return "beyond", OBSTACLE
        Pa = ends[-1][0] if a == xm else f.integral(u0, a)
        Pb = ends[1][0] if b == xp else f.integral(u0, b)
        band = (min(Pa, Pb), max(Pa, Pb))
        res = min(_off(G, band), _off(-G, band)) if self.even else _off(G, band)
        size = max((abs(x) for x in (Pa, Pb) if x not in (INF, -INF)), default=mpmath.mpf(0))
        scale = _moves(f, u0, du0) + _moves(g, t, abs(t)) + _moves(g, t0, abs(t0)) + size + abs(G)
        if switch and res > tol * scale:
            raise Undecided(switch)
        return "value", res, scale, None

    def premise_t(self, u0, t0, t, sigma=0, unread="branch not read"):
        """Has the law a real solution through the start at time t? True, or (False, why); raises Undecided. For an
        even numerator two solutions leave the start, y' = sigma |f g|^E with sigma = +-1, and sigma (the sign of the
        formula's own rate at the start) picks the formula's. Where sigma is not read (0), only a no that holds on both
        solutions is decided (no direction has a real rate, or both end before t); else Undecided(unread): accepting
        whichever solution passes would decide for the formula by default."""
        if self._still(u0, t0, t) and self.vertical:
            return True if t == t0 else (False, "not real on the path")
        if self._still(u0, t0, t) or self.start(u0) == "constant":
            return True
        gp = self._gpath(t0, t)
        if gp is None:
            return False, "not real on the path"
        G, gmin, gmax = gp
        (lo, klo), (hi, khi) = self.interval(u0)
        if self.even:
            sg = _sgn(self.g.value(t)) or _sgn(self.g.value(t0))
            if all(self.toward(u0, d, "value") * sg <= 0 for d in (1, -1)):
                return False, "not real on the path"
            if not sigma:                                      # decided only where both solutions say no
                res = [self.premise_t(u0, t0, t, s) for s in (1, -1)]
                if any(r is True for r in res):
                    raise Undecided(unread)
                return res[0]
            end, kind = (hi, khi) if sigma * G >= 0 else (-lo, klo)  # the formula's solution: Phi(u) = sigma Gamma(t)
            if abs(G) < end:
                return True
            if _near(abs(G), end):
                raise Undecided("at the end")
            if kind == "branch":
                raise Undecided("branch point")
            return False, kind
        if _near(gmin, lo) or _near(gmax, hi):
            raise Undecided("at the end")
        if gmin <= lo:
            return False, klo
        if gmax >= hi:
            return False, khi
        return True

    def premise_u(self, u0, t0, u, sigma=0, unread="branch not read"):
        """Is u on the solution through the start at some time t >= t0 (the law solved for t)? True, or (False, why);
        raises Undecided. Only times from the start on count: a law starts at t0, and a time before it is outside the
        derivation's premises. For an even numerator the rate is real only where f g >= 0 on the way (f's sign toward
        u, g's after t0); where it is not, the solution through the start has no real rate toward u (`not real on the
        path`). Its two solutions leave the start toward the two sides of u0, y' = sigma |f g|^E, and sigma (the
        direction of the formula's own, the sign of its dt/dy at the start) picks the formula's: a u on the other side
        is never reached on it, unless it reaches a branch point of f on its way, where it may turn (Undecided("branch
        point")). Where sigma is not read (0), only a no that holds on both solutions is decided; else Undecided(unread):
        accepting whichever solution passes would decide for the formula by default."""
        if self._still(u0) and self.vertical:                  # every u, at t0
            return True
        if self.start(u0) == "constant":
            return True if u == u0 else (False, "never reached")
        if self.even and u != u0:
            if not sigma:                                      # decided only where both solutions say no
                res = [self.premise_u(u0, t0, u, s) for s in (_sgn(u - u0), -_sgn(u - u0))]
                if any(r is True for r in res):
                    raise Undecided(unread)
                return res[0]
            if _sgn(u - u0) != sigma:
                x, kind, finite = self.obstacle(u0, sigma)
                if kind == "branch" and finite and self.premise_u(u0, t0, x, sigma) is True:
                    raise Undecided("branch point")            # it may turn there and come back toward u
                return False, "never reached"
        f, g = self.f, self.g
        sf = self.toward(u0, _sgn(u - u0) or 1, "value") if self.even else 1
        if u != u0:
            ob = self.obstacle(u0, _sgn(u - u0), upto=u)
            if ob is not None:
                return False, ob[1] if ob[2] else "never reached"
        P = f.integral(u0, u)
        reach, real = [mpmath.mpf(0)], not self.even
        for end in self._ends(t0):                             # Gamma forward in time from t0
            if end == t0:
                continue
            d = _sgn(end - t0)
            roots = g.roots(t0, end)
            if g.lo > 0 and g.m == 1 and d * (0 - t0) > 0:     # a root of g at 0, between t0 and the end
                roots.append((mpmath.mpf(0), 1))
                roots.sort(key=lambda r: d * r[0])
            if roots and self.even:
                raise Undecided("g root")                      # y' = 0 there: the solution may switch branch
            if self.even:
                probe = (t0 + end) / 2 if end not in (INF, -INF) else t0 + d * max(abs(t0), 1)
                if sf * (_sgn(g.value(probe)) or 1) < 0:
                    continue                                   # y'^2 = f g < 0 this way in time: no real rate
                real = True
            reach += [g.integral(t0, x) for x, _ in roots]
            if _finite_at(g.kappa(end), end):
                reach.append(g.integral(t0, end))
            else:                                              # Gamma diverges, with the integrand's sign at the end
                last = roots[-1][0] if roots else t0
                probe = (last + end) / 2 if end not in (INF, -INF) else last + d * max(abs(last), 1)
                reach.append(INF * d * (_sgn(g.phi(probe)) or 1))
        if not real:
            return False, "not real on the path"
        if self.even:
            return True if abs(P) < max(abs(x) for x in reach) else (False, "never reached")
        return True if min(reach) < P < max(reach) else (False, "never reached")

    def within(self, u0, t0, t, bits):
        """Is the state u = y - r of the solution through the start at t within 2^-bits < |u| < 2^bits (or 0), where
        premise_t holds (the solution exists at t)? The state, not y: a formula r + (y0 - r) exp(-K) with exp(-K)
        beyond the bound is not evaluable, although its value is about r. For an odd numerator: Phi is monotone
        between the start's obstacles, so u(t) lies at or beyond a state v in the direction of motion iff
        |Phi(v)| <= |Gamma(t)|; the states tried are 2^(2^k) in that direction, up to the bound, so that a solution of
        moderate size is settled without integrating to 2^bits. An even numerator (two solutions through the start)
        is not decided. A still law stays at its start."""
        big = mpmath.mpf(2) ** bits

        def inside(u):
            return u == 0 or 1 / big < abs(u) < big
        if self._still(u0, t0, t):                             # still: u0; vertical: only at t0, the start
            return inside(u0)
        if self.even:
            raise Undecided("an even root of the rate")
        if self.start(u0) == "constant":
            return inside(u0)
        G = self._gpath(t0, t)[0]
        f = self.f
        if G == 0:
            return inside(u0)
        d = next(d for d in (1, -1) if self.toward(u0, d) * d == _sgn(G))   # the direction of motion
        x, _, _ = self.obstacle(u0, d)                         # the solution stays before it (premise_t)
        if not inside(u0):
            raise Undecided("start beyond the bound")

        def between(v):                                        # strictly between the start and the obstacle
            return d * (v - u0) > 0 and d * (x - v) > 0

        def beyond(v):                                         # u(t) at or beyond v (v between)
            return abs(f.integral(u0, v)) <= abs(G)
        far = d * big                                          # |u| = 2^bits in the direction of motion
        if between(far):
            k = 6
            while 2 ** k < bits:
                v = d * mpmath.mpf(2) ** (2 ** k)
                if between(v) and not beyond(v):
                    break                                      # u(t) lies before v, well inside the bound
                k += 1
            else:
                if beyond(far):
                    return False
        near, after = -d / big, d / big                        # |u| < 2^-bits around u = 0
        if between(near) and beyond(near) and not (between(after) and beyond(after)):
            return False
        return True

    def _ends(self, t0):
        """The end of the times the law covers from its start: forward only (t >= t0, the derivation's premises)."""
        return (self._tspan(t0)[1],)

    def _tspan(self, t0):
        """The times around t0 at which g is real and finite: 0 ends them where an exponent is fractional or
        negative."""
        g = self.g
        if g.m > 1 and t0 < 0:
            raise Undecided("start not real")
        if not (g.m > 1 or g.lo < 0):
            return -INF, INF
        return (mpmath.mpf(0), INF) if t0 >= 0 else (-INF, mpmath.mpf(0))


def _moves(side, x, dx):
    """How far a side's integral moves when its end x moves by dx: |integrand(x)| dx."""
    if dx == 0:
        return 0
    try:
        v = abs(side.phi(x)) * dx
    except NotReal:
        raise Undecided("value at a root") from None
    if not mpmath.isfinite(v):
        raise Undecided("value at a root")
    return v


def _off(x, band):
    """How far x lies outside the interval band (0 inside it)."""
    lo, hi = band
    return lo - x if x < lo else x - hi if x > hi else mpmath.mpf(0)


def _near(a, b):
    return a not in (INF, -INF) and b not in (INF, -INF) and abs(a - b) <= END_TOL * max(abs(a), abs(b))


# ---------------------------------------------------------------- order 2: the matrix exponential from t = 0
def propagate2(Uc, Vc, S, r, y0, v0, t):
    """y(t) of y'' = Uc (y - r) + Vc y' + S from y(0) = y0, y'(0) = v0, and the size of the parts that add up to it
    (the sum of their magnitudes: its rounding at the working precision)."""
    tick()
    M = mpmath.matrix([[0, 1, 0], [Uc, Vc, S - Uc * r], [0, 0, 0]])
    P = expm(M * t)
    parts = [P[0, 0] * y0, P[0, 1] * v0, P[0, 2]]
    return mpmath.fsum(parts), mpmath.fsum(abs(x) for x in parts)


def product_steps(prec):
    """The steps one product of 3 x 3 matrices costs at prec bits: about 3 integrand values at the path precision,
    growing as prec^1.46 past a few thousand bits (measured: 3, 4, 6, 23 and 155 steps at 170, 3,300, 10,000, 33,000
    and 133,000 bits)."""
    return 3 + math.ceil(20 * (prec / 33223) ** 1.46)


def expm(A):
    """mpmath.expm(A) (scaling and squaring of the Taylor series, the same arithmetic), with every matrix product
    counted against the budget (product_steps at its precision). The squarings are counted before they are done: the
    number of them grows with the norm's binary magnitude (a time of 2^134000 needs 134000 squarings at 268000 more
    bits), so a propagation that would take hours is not decided (Undecided("cap")) at once; one that needs more
    steps than the budget has left is not attempted and spends nothing, so the law's other points are still checked."""
    A = mpmath.matrix(A)
    prec = mpmath.mp.prec
    j = int(max(1, mpmath.mag(mpmath.mnorm(A, "inf"))))
    j += int(0.5 * prec ** 0.5)
    with mpmath.workprec(prec + 10 + 2 * j):
        w = product_steps(mpmath.mp.prec)
        if STEPS["left"] is not None and w * j > STEPS["left"]:
            raise Undecided("cap")                             # more than the budget left: not attempted
        tick(w * j)
        tol = +mpmath.eps
        A = A / 2 ** j
        T = A
        Y = A ** 0 + A
        k = 2
        while True:
            tick(w)
            T *= A * (1 / mpmath.mpf(k))
            if mpmath.mnorm(T, "inf") < tol:
                break
            Y += T
            k += 1
        for _ in range(j):
            Y = Y * Y
    Y *= 1
    return Y


# ---------------------------------------------------------------- exact polynomials (lowest degree first)
def _exact(x):
    sign, man, exp, _ = mpmath.mpf(x)._mpf_
    v = Fr(int(man)) * Fr(2) ** int(exp)
    return -v if sign else v


def _peval(P, x):
    out = Fr(0)
    for c in reversed(P):
        out = out * x + c
    return out


def _ints(P):
    """P times a positive rational: coprime integer coefficients, the same signs everywhere."""
    if not P:
        return []
    den = math.lcm(*(Fr(c).denominator for c in P))
    out = [int(Fr(c) * den) for c in P]
    g = math.gcd(*out) or 1
    return [c // g for c in out]


def _isign(C, x):
    """The sign of the integer polynomial C at the Fraction x = n / d, in integers: C(n / d) d^deg by Horner (exact,
    without the gcd of every Fraction product)."""
    n, d = x.numerator, x.denominator
    acc, dk = C[-1], 1
    for c in reversed(C[:-1]):
        dk *= d
        acc = acc * n + c * dk
    return (acc > 0) - (acc < 0)


def _deriv(P):
    return [i * c for i, c in enumerate(P)][1:]


def _rem(a, b):
    a = list(a)
    while a and len(a) >= len(b):
        f, k = a[-1] / b[-1], len(a) - len(b)
        for i, c in enumerate(b):
            a[i + k] -= f * c
        a.pop()
        while a and a[-1] == 0:
            a.pop()
    return a


def _gcd(a, b):
    while b:
        a, b = b, _rem(a, b)
    return [c / a[-1] for c in a] if a else a


def _div(a, b):
    a, q = list(a), [Fr(0)] * max(len(a) - len(b) + 1, 1)
    while a and len(a) >= len(b):
        f, k = a[-1] / b[-1], len(a) - len(b)
        q[k] = f
        for i, c in enumerate(b):
            a[i + k] -= f * c
        a.pop()
    return q


def _chain(P):
    """P's Sturm sequence, each member as coprime integers (a positive factor changes no sign)."""
    chain = [_ints(P), _ints(_deriv(P))]
    while len(chain[-1]) > 1:
        r = _rem([Fr(c) for c in chain[-2]], [Fr(c) for c in chain[-1]])
        if not r:
            break
        chain.append(_ints([-c for c in r]))
    return chain


def _var(chain, x):
    signs = []
    for P in chain:
        v = P[-1] * (x[1] ** (len(P) - 1)) if isinstance(x, tuple) else _isign(P, x)
        if v:
            signs.append(v > 0)
    return sum(1 for u, w in zip(signs, signs[1:]) if u != w)


def _count(P, a, b, chain=None):
    """Distinct real roots of P in (a, b] (Sturm); a, b Fractions or ("inf", +-1)."""
    if len(P) < 2:
        return 0
    ch = chain or _chain(P)
    return _var(ch, a) - _var(ch, b)


def _log2(x):
    """floor(log2 x) of a positive Fraction, within one."""
    return x.numerator.bit_length() - x.denominator.bit_length()


def _split(lo, hi, bits):
    """A short point strictly between lo < hi: 0 where they straddle it; where they are far apart (one over four
    times the other), a power of two near their geometric mean, so a root many orders below the bound is reached in
    a few steps; else their mean rounded to `bits` significant bits (the integers of a bisection stay that short)."""
    if lo < 0 < hi:
        return Fr(0)
    s = 1 if hi > 0 else -1
    a, b = sorted((abs(lo), abs(hi)))
    if a == 0:
        mid = b / 2 ** 64
    elif b > 4 * a:
        mid = Fr(2) ** ((_log2(a) + _log2(b)) // 2 + 1)
    else:
        mid = (a + b) / 2
        k = bits - _log2(mid)
        mid = Fr(round(mid * Fr(2) ** k)) / Fr(2) ** k
    if not a < mid < b:
        mid = (a + b) / 2
    return s * mid


def _isolate(P, a, b):
    """Intervals (lo, hi], one root of the square-free P in each, covering its roots in (a, b)."""
    ch = _chain(P)
    cauchy = 1 + max(abs(c / P[-1]) for c in P[:-1]) if len(P) > 1 else Fr(1)
    lo = -cauchy if isinstance(a, tuple) else a
    hi = cauchy if isinstance(b, tuple) else b
    out, todo = [], [(lo, hi)]
    while todo:
        tick()
        x, y = todo.pop()
        n = _count(P, x, y, ch)
        if n == 0:
            continue
        if n == 1:
            out.append((x, y))
            continue
        mid = _split(x, y, 64)
        todo += [(mid, y), (x, mid)]
    if not isinstance(b, tuple) and _isign(ch[0], b) == 0:      # (a, b) is open: a root at b is not between
        out = [(x, y) for x, y in out if y != b]
    return sorted(out)


def _refine(P, lo, hi):
    """The root of the square-free P in (lo, hi] at the working precision, relative to its size however small:
    bisection on P's exact sign (a simple root)."""
    C = _ints(P)
    if _isign(C, hi) == 0:
        return mpmath.mpf(hi.numerator) / hi.denominator
    s_lo = _isign(C, lo) > 0
    eps = Fr(2) ** (-mpmath.mp.prec - 8)
    while hi - lo > eps * min(abs(hi), abs(lo)):              # relative to the root (never 0: P(0) != 0)
        tick()
        mid = _split(lo, hi, mpmath.mp.prec + 16)
        v = _isign(C, mid)
        if v == 0:
            return mpmath.mpf(mid.numerator) / mid.denominator
        if (v > 0) == s_lo:
            lo = mid
        else:
            hi = mid
    return mpmath.mpf(hi.numerator) / hi.denominator
