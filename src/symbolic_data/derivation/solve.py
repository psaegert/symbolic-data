"""Certified joint elimination of a small linear system, and an explicit readout of one target from its consequence.

Both work on exact Laurent polynomials over Q whose exponents may be rational (``Poly``: a sum of terms
``c * q1^a1 * q2^a2 ...``); expression trees (``expr.E``) are converted to and from them. Quantities are nonzero by
construction, so a monomial in quantities is a nonzero divisor.

``solve_linear`` (joint elimination). ``sum_j a_rj x_j = b_r`` for each row r, the entries expression trees or Polys
free of the unknowns. Before any elimination, the rank of ``A`` and of ``[A | b]`` is computed exactly at
``POINTS`` random rational points (a Schwartz-Zippel test: a nonzero polynomial vanishes at a random point of a range
of size N with probability at most its degree / N, so the largest rank found is the generic rank with high
probability). ``rank([A | b]) > rank(A)``: the rows constrain the known quantities, ``Rejected("inconsistent")``.
``rank(A) < n``: the unknowns are not determined, ``Rejected("singular")``. More rows than unknowns are allowed when
the system is consistent and of full rank; a set of independent rows is kept. The elimination then uses pivots that
are nonzero by construction (a number, or a monomial), in Markowitz order (fewest fill-ins); these divide only by
monomials, so the result stays a Laurent polynomial. The remaining core, whose coefficients are sums, is solved by
Cramer's rule with cofactor determinants; it has at most ``MAX_CORE`` unknowns, else ``Rejected("too large")``. Every
unknown is returned as ``N_j / D`` with one common determinant ``D``, and the solution is checked exactly at a point.

``readout`` (explicit readout). A consequence ``sum_i a_i t^i = 0`` whose coefficients are Polys free of the target t
is read out as an explicit closed form for t, or rejected by cause:

- every coefficient zero: ``consequence zero`` (the relation is 0 = 0);
- only ``a_0`` nonzero: ``target cancels`` (the relation constrains the other quantities only);
- ``a_0`` zero: ``readout zero`` if one coefficient is left (the only root is t = 0), else
  ``consequence divisible by target``;
- degree above 2: ``readout degree > 2``.

The monomial factor common to all coefficients is divided out. Degree 1 gives ``t = -a_0 / a_1``. Degree 2 gives
``t = (-a_1 + s sqrt(a_1^2 - 4 a_2 a_0)) / (2 a_2)``; the branch ``s`` is the one that holds at sample states (exact
values of every quantity), and must be the same at all of them (else ``readout branch not uniform``); it is recorded.
The readout is then evaluated exactly at every sample state and must equal the target's value there.
"""
from fractions import Fraction as Fr
from math import gcd

from symbolic_data.derivation import expr as X

POINTS = 3            # random rational points of the rank and consistency test
POINT_RANGE = 1000    # coordinates are integers in [2, POINT_RANGE] (raised to a power where exponents are fractions)
MAX_CORE = 4          # unknowns left for Cramer's rule after the exact pivots
MAX_TERMS = 4000      # a polynomial with more terms raises Rejected("expression too large")


class Rejected(ValueError):
    """A system or a consequence that is refused; ``cause`` names why (counted by the catalog)."""

    def __init__(self, cause):
        super().__init__(cause)
        self.cause = cause


class NotExact(ValueError):
    """An exact value that is not rational (a root of a number that is not a perfect power), or a non-algebraic node."""


# ================================================================ exact numbers
def _iroot(n, k):
    """The integer k-th root of n >= 0, rounded down."""
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            return x
        x = y


def root(x, r):
    """x ** r for a Fraction x and a rational r, exactly; NotExact where the value is irrational or undefined."""
    x, r = Fr(x), Fr(r)
    if r.denominator == 1:
        if x == 0 and r < 0:
            raise NotExact("0 to a negative power")
        return x ** int(r)
    if x == 0:
        if r > 0:
            return Fr(0)
        raise NotExact("0 to a negative power")
    b = r.denominator
    if x < 0:
        if b % 2 == 0:
            raise NotExact("an even root of a negative number")
        return (-1) ** (r.numerator % 2) * root(-x, r)
    n, d = _iroot(x.numerator, b), _iroot(x.denominator, b)
    if n ** b != x.numerator or d ** b != x.denominator:
        raise NotExact(f"{x} is not a perfect power of order {b}")
    return Fr(n, d) ** r.numerator


def value(x, env):
    """The exact value of an expression tree at env (quantity id -> Fraction); NotExact where it is not rational."""
    return _val(x.n if isinstance(x, X.E) else x, env)


def _val(n, env):
    k = n[0]
    if k == "n":
        return Fr(n[1])
    if k == "s":
        return Fr(env[n[1]])
    if k == "+":
        return sum((_val(c, env) for c in n[1]), Fr(0))
    if k == "*":                                               # roots of positive factors are taken together:
        out, roots = Fr(1), {}                                 # x^(1/2) y^(1/2) = (x y)^(1/2), exact if x y is a square
        for c in n[1]:
            if c[0] == "^":
                b, e = _val(c[1], env), _val(c[2], env)
                if e.denominator != 1 and b > 0:
                    roots[e.denominator] = roots.get(e.denominator, Fr(1)) * b ** e.numerator
                    continue
                out *= root(b, e)
            else:
                out *= _val(c, env)
        for q, x in sorted(roots.items()):
            out *= root(x, Fr(1, q))
        return out
    if k == "^":
        return root(_val(n[1], env), _val(n[2], env))
    raise NotExact(f"no exact value for a {k!r} node")


# ================================================================ Laurent polynomials with rational exponents
def _mmul(a, b):
    if not a:
        return b
    if not b:
        return a
    d = dict(a)
    for v, e in b:
        x = d.get(v, 0) + e
        if x:
            d[v] = x
        else:
            del d[v]
    return tuple(sorted(d.items()))


def _mpow(m, r):
    return tuple((v, e * r) for v, e in m)


class Poly:
    """An exact Laurent polynomial over Q with rational exponents: {monomial: coefficient}, a monomial being a sorted
    tuple of (quantity id, nonzero Fraction exponent)."""
    __slots__ = ("t",)

    def __init__(self, t=None):
        self.t = t if t is not None else {}
        if len(self.t) > MAX_TERMS:
            raise Rejected("expression too large")

    @staticmethod
    def const(c):
        c = Fr(c)
        return Poly({(): c} if c else {})

    @staticmethod
    def var(q, e=1):
        e = Fr(e)
        return Poly({((q, e),): Fr(1)} if e else {(): Fr(1)})

    # ---- arithmetic
    def __add__(self, o):
        o = _poly(o)
        t = dict(self.t)
        for m, c in o.t.items():
            x = t.get(m, 0) + c
            if x:
                t[m] = X._bounded(x)
            else:
                t.pop(m, None)
        return Poly(t)

    __radd__ = __add__

    def __neg__(self):
        return Poly({m: -c for m, c in self.t.items()})

    def __sub__(self, o):
        return self + (-_poly(o))

    def __rsub__(self, o):
        return _poly(o) + (-self)

    def __mul__(self, o):
        o = _poly(o)
        t = {}
        for m1, c1 in self.t.items():
            for m2, c2 in o.t.items():
                m = _mmul(m1, m2)
                x = t.get(m, 0) + c1 * c2
                if x:
                    t[m] = X._bounded(x)
                else:
                    t.pop(m, None)
            if len(t) > MAX_TERMS:
                raise Rejected("expression too large")
        return Poly(t)

    __rmul__ = __mul__

    def __pow__(self, k):
        """A non-negative integer power, or any rational power of a monomial."""
        k = Fr(k)
        if self.is_monomial() and (k.denominator != 1 or k < 0):
            ((m, c),) = self.t.items()
            return Poly({_mpow(m, k): root(c, k)})
        if k.denominator != 1 or k < 0:
            raise Rejected("readout not explicit")
        out, base, n = Poly.const(1), self, int(k)
        while n:
            if n & 1:
                out = out * base
            n >>= 1
            if n:
                base = base * base
        return out

    def inverse(self):
        """1 / self for a monomial (a nonzero divisor)."""
        return self ** -1

    # ---- structure
    def is_zero(self):
        return not self.t

    def is_const(self):
        return not self.t or (len(self.t) == 1 and () in self.t)

    def is_monomial(self):
        return len(self.t) == 1

    def vars(self):
        return {v for m in self.t for v, _ in m}

    def coefficients(self, q):
        """{exponent of q: Poly free of q}."""
        out = {}
        for m, c in self.t.items():
            e = dict(m).get(q, Fr(0))
            rest = tuple((v, a) for v, a in m if v != q)
            out.setdefault(e, {})[rest] = c
        return {e: Poly(t) for e, t in out.items()}

    def content(self):
        """The monomial common to every term: q^min where all exponents of q are positive, q^max where all are negative."""
        return _content([self])

    def evaluate(self, env):
        total = Fr(0)
        for m, c in self.t.items():
            x = c
            for v, e in m:
                x *= root(env[v], e)
            total += x
        return total

    def __repr__(self):
        return repr(to_tree(self))


ZERO_P, ONE_P = Poly(), Poly.const(1)


def _poly(x):
    if isinstance(x, Poly):
        return x
    if isinstance(x, (int, Fr)):
        return Poly.const(x)
    return from_tree(x)


def _content(polys):
    """The monomial common to every term of every Poly, in the Laurent sense: q^min where every exponent of q is
    positive, q^max where every exponent of q is negative (a quantity missing from a term has exponent 0 there)."""
    terms = [dict(m) for p in polys for m in p.t]
    out = []
    for v in sorted(set().union(*terms)) if terms else []:
        es = [d.get(v, Fr(0)) for d in terms]
        lo, hi = min(es), max(es)
        if lo > 0:
            out.append((v, lo))
        elif hi < 0:
            out.append((v, hi))
    return tuple(out)


def divide_monomial(p, m):
    return Poly({_mmul(k, _mpow(m, -1)): c for k, c in p.t.items()})


# ---------------------------------------------------------------- trees <-> Polys
def from_tree(x):
    """A Poly from an expression tree of numbers, quantities, sums, products and numeric powers; Rejected("not
    polynomial") for anything else (a function, pi, a float, a root of a sum)."""
    return _from(x.n if isinstance(x, X.E) else x)


def _from(n):
    k = n[0]
    if k == "n":
        if isinstance(n[1], float):
            raise Rejected("not polynomial")
        return Poly.const(n[1])
    if k == "s":
        return Poly.var(n[1])
    if k == "+":
        out = ZERO_P
        for c in n[1]:
            out = out + _from(c)
        return out
    if k == "*":
        out = ONE_P
        for c in n[1]:
            out = out * _from(c)
        return out
    if k == "^" and n[2][0] == "n" and not isinstance(n[2][1], float):
        b = _from(n[1])
        if b.is_monomial() or (n[2][1].denominator == 1 and n[2][1] >= 0):
            try:
                return b ** n[2][1]
            except NotExact:
                raise Rejected("not polynomial")
    raise Rejected("not polynomial")


def _num_content(cs):
    g = 0
    lcm = 1
    for c in cs:
        g = gcd(g, c.numerator)
        lcm = lcm * c.denominator // gcd(lcm, c.denominator)
    sign = -1 if all(c < 0 for c in cs) else 1
    return Fr(sign * g, lcm)


def _mono_tree(m):
    return X.mul(*[X.power(X.Q(v), e) for v, e in m]) if m else X.ONE


def to_tree(p):
    """An expression tree for a Poly: numeric content and common monomial factored out, terms in a fixed order."""
    if p.is_zero():
        return X.ZERO
    items = sorted(p.t.items(), key=lambda mc: (-sum(e for _, e in mc[0]), mc[0]))
    mono = p.content()
    num = _num_content([c for _, c in items])
    inv = _mpow(mono, -1)
    terms = [X.mul(X.number(c / num), _mono_tree(_mmul(m, inv))) for m, c in items]
    return X.mul(X.number(num), _mono_tree(mono), X.add(*terms))


# ================================================================ numeric linear algebra (exact)
def _integer_rows(M):
    """Each row scaled by the lcm of its denominators: integer rows with the same row space."""
    out = []
    for row in M:
        lcm = 1
        for x in row:
            lcm = lcm * x.denominator // gcd(lcm, x.denominator)
        out.append([int(x * lcm) for x in row])
    return out


def ranks(M, n):
    """(rank of the first n columns, rank of all columns) of a Fraction matrix, by fraction-free (Bareiss) elimination
    whose pivots are taken in the first n columns first."""
    A = _integer_rows(M)
    rows, cols = len(A), (len(A[0]) if A else 0)
    r, prev = 0, 1
    for c in list(range(n)) + list(range(n, cols)):
        if c == n:
            rank_a = r
        p = next((i for i in range(r, rows) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(r + 1, rows):
            A[i] = [(A[r][c] * A[i][j] - A[i][c] * A[r][j]) // prev for j in range(cols)]
        prev = A[r][c]
        r += 1
    if cols == n:
        rank_a = r
    return rank_a, r


def solve_numeric(rows, unknowns):
    """Exact Gauss-Jordan for rows [(dict unknown -> Fraction, rhs Fraction)]; None if the unknowns are not determined
    or the rows are inconsistent."""
    U = list(unknowns)
    M = [[Fr(c.get(u, 0)) for u in U] + [Fr(b)] for c, b in rows]
    n, r, piv = len(U), 0, []
    for col in range(n):
        p = next((i for i in range(r, len(M)) if M[i][col]), None)
        if p is None:
            return None
        M[r], M[p] = M[p], M[r]
        inv = 1 / M[r][col]
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col]:
                f = M[i][col]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(col)
        r += 1
    if any(M[i][n] for i in range(r, len(M))):
        return None
    return {U[col]: M[i][n] for i, col in enumerate(piv)}


# ================================================================ joint elimination
class Solution:
    """x_j = num[j] / den for every unknown j (Polys)."""

    def __init__(self, den, num, core):
        self.den, self.num, self.core = den, num, core


def _points(variables, rng, polys):
    """POINTS random points: positive integers, raised to the lcm of the exponent denominators so that every
    fractional power of a quantity is exact."""
    L = 1
    for p in polys:
        for m in p.t:
            for _, e in m:
                L = L * e.denominator // gcd(L, e.denominator)
    return [{v: Fr(int(rng.integers(2, POINT_RANGE + 1))) ** L for v in sorted(variables)} for _ in range(POINTS)]


def det(M):
    """Cofactor (Laplace) expansion along the row with the most zero entries."""
    n = len(M)
    if n == 0:
        return ONE_P
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    i = min(range(n), key=lambda r: (-sum(x.is_zero() for x in M[r]), r))
    total = ZERO_P
    for j in range(n):
        if M[i][j].is_zero():
            continue
        term = M[i][j] * det([row[:j] + row[j + 1:] for k, row in enumerate(M) if k != i])
        total = total + term if (i + j) % 2 == 0 else total - term
    return total


def solve_linear(rows, unknowns, rng):
    """Solve sum_j a_rj x_j = b_r jointly (see the module docstring). rows: [(dict unknown -> tree or Poly, tree or
    Poly)]. Returns a Solution; raises Rejected("inconsistent" | "singular" | "too large")."""
    U = list(unknowns)
    n = len(U)
    A = [{u: _poly(a) for u, a in c.items()} for c, _ in rows]
    A = [{u: a for u, a in r.items() if not a.is_zero()} for r in A]
    b = [_poly(r) for _, r in rows]
    if set(U) & {v for p in [*b, *[a for r in A for a in r.values()]] for v in p.vars()}:
        raise ValueError("an unknown occurs in a coefficient")
    if any(set(r) - set(U) for r in A):
        raise ValueError("a row names an unknown that is not in unknowns")
    polys = [*b, *[a for r in A for a in r.values()]]
    pts = _points({v for p in polys for v in p.vars()}, rng, polys)

    # ---- the gate: exact rank and consistency at random rational points
    rank_a = rank_ab = 0
    for env in pts:
        M = [[A[i][u].evaluate(env) if u in A[i] else Fr(0) for u in U] + [b[i].evaluate(env)] for i in range(len(A))]
        ra, rab = ranks(M, n) if M else (0, 0)
        rank_a, rank_ab = max(rank_a, ra), max(rank_ab, rab)
    if rank_ab > rank_a:
        raise Rejected("inconsistent")
    if rank_a < n:
        raise Rejected("singular")
    keep = list(range(len(A)))
    if len(A) > n:                                         # consistent and of full rank: keep n independent rows
        env, keep, M = pts[0], [], []
        for i in range(len(A)):
            row = [A[i][u].evaluate(env) if u in A[i] else Fr(0) for u in U]
            if ranks(M + [row], n)[0] > len(M):
                keep.append(i)
                M.append(row)
        if len(keep) < n:
            raise AssertionError("joint elimination: fewer independent rows than the gate's rank")
    A0, b0 = [dict(A[i]) for i in keep], [b[i] for i in keep]
    A, b = [dict(r) for r in A0], list(b0)

    # ---- exact pivots (numbers, monomials) in Markowitz order
    active, order, idx = list(range(len(A))), [], {u: j for j, u in enumerate(U)}
    while True:
        cols = {}
        for r in active:
            for u in A[r]:
                cols[u] = cols.get(u, 0) + 1
        best = None
        for r in active:
            for u, a in A[r].items():
                if not a.is_monomial():
                    continue
                key = ((len(A[r]) - 1) * (cols[u] - 1), 0 if a.is_const() else 1, r, idx[u])
                if best is None or key < best[0]:
                    best = (key, r, u)
        if best is None:
            break
        _, r, u = best
        inv = A[r][u].inverse()
        for s in active:
            if s == r or u not in A[s]:
                continue
            f = A[s].pop(u) * inv
            for v, a in A[r].items():
                if v == u:
                    continue
                x = A[s].get(v, ZERO_P) - f * a
                if x.is_zero():
                    A[s].pop(v, None)
                else:
                    A[s][v] = x
            b[s] = b[s] - f * b[r]
        order.append((u, r))
        active.remove(r)

    # ---- the core: Cramer's rule
    done = {u for u, _ in order}
    core_u = [u for u in U if u not in done]
    if len(core_u) != len(active) or any(not A[r] for r in active):
        raise AssertionError("joint elimination: an empty row after the gate found full rank")
    if len(core_u) > MAX_CORE:
        raise Rejected("too large")
    M = [[A[r].get(u, ZERO_P) for u in core_u] for r in active]
    den = det(M)
    if den.is_zero():
        raise AssertionError("joint elimination: a zero determinant after the gate found full rank")
    num = {}
    for j, u in enumerate(core_u):
        num[u] = det([row[:j] + [b[r]] + row[j + 1:] for row, r in zip(M, active)])

    # ---- back substitution, last pivot first
    for u, r in reversed(order):
        acc = b[r] * den
        for v, a in A[r].items():
            if v != u:
                acc = acc - a * num[v]
        num[u] = acc * A[r][u].inverse()

    # ---- check: every kept row holds exactly at a point
    env = pts[0]
    d = den.evaluate(env)
    vals = {u: num[u].evaluate(env) for u in U}
    for r, rhs in zip(A0, b0):
        if sum((a.evaluate(env) * vals[u] for u, a in r.items()), Fr(0)) != rhs.evaluate(env) * d:
            raise AssertionError("joint elimination: a row does not hold at the check point")
    return Solution(den, num, len(core_u))


# ================================================================ explicit readout
class Readout:
    """An explicit readout t = tree; degree of the consequence in t; branch: None, "+", "-" or "double"."""

    def __init__(self, tree, degree, branch, coefficients):
        self.tree, self.degree, self.branch, self.coefficients = tree, degree, branch, coefficients


def _sign(x):
    return (x > 0) - (x < 0)


def _cleared(a):
    """The coefficients times the monomial that clears every negative power, then without their common monomial."""
    terms = [dict(m) for c in a.values() for m in c.t]
    lo = {}
    for d in terms:
        for v, e in d.items():
            lo[v] = min(lo.get(v, Fr(0)), e)
    clear = tuple((v, -e) for v, e in sorted(lo.items()) if e < 0)
    a = {i: c * Poly({clear: Fr(1)}) for i, c in a.items()}
    m = _content(list(a.values()))
    return {i: divide_monomial(c, m) for i, c in a.items()}


def _balanced(a):
    """The coefficients times the monomial that makes the sum of absolute exponents over all their terms smallest: each
    quantity's exponents shifted by minus their (lower) median."""
    terms = [dict(m) for c in a.values() for m in c.t]
    shift = []
    for v in sorted(set().union(*terms)):
        es = sorted(d.get(v, Fr(0)) for d in terms)
        med = es[(len(es) - 1) // 2]
        if med:
            shift.append((v, -med))
    return {i: c * Poly({tuple(shift): Fr(1)}) for i, c in a.items()}


def _explicit(a, deg, target, states):
    """(tree, branch) of the explicit root of sum_i a_i t^i = 0 that holds at the states (degree 1 or 2)."""
    a0, a1, a2 = a.get(0, ZERO_P), a.get(1, ZERO_P), a.get(2, ZERO_P)
    lead = a1 if deg == 1 else a2
    if _num_content(list(lead.t.values())) < 0:              # a leading coefficient with every term negative: negate
        a0, a1, a2 = -a0, -a1, -a2
    if deg == 1:
        return X.mul(to_tree(-a0), X.power(to_tree(a1), -1)), None
    disc = a1 * a1 - 4 * a2 * a0
    if disc.is_zero():
        return X.mul(to_tree(-a1), X.power(to_tree(2 * a2), -1)), "double"
    if a1.is_zero():                                           # t = s sqrt(-a0 / a2): s is the sign of t
        signs = {_sign(Fr(st[target])) for st in states}
    else:                                                      # t = (-a1 + s sqrt(disc)) / (2 a2): 2 a2 t + a1 = s sqrt(disc)
        try:
            signs = {_sign(2 * a2.evaluate(st) * Fr(st[target]) + a1.evaluate(st)) for st in states}
        except NotExact:
            raise Rejected("readout not exact at a sample state") from None
    if len(signs) != 1 or 0 in signs:
        raise Rejected("readout branch not uniform")
    s = signs.pop()
    if a1.is_zero():
        tree = X.mul(s, X.sqrt(X.mul(to_tree(-a0), X.power(to_tree(a2), -1))))
    else:
        tree = X.mul(X.add(to_tree(-a1), X.mul(s, X.sqrt(to_tree(disc)))), X.power(to_tree(2 * a2), -1))
    return tree, "+" if s > 0 else "-"


def readout(coefficients, target, states=()):
    """Read the target t out of sum_i a_i t^i = 0 (coefficients: {i: Poly or tree}); see the module docstring.
    states: dicts quantity id -> Fraction, each an exact state that satisfies the premises (the target's value
    included); they decide the branch of a degree-2 readout, and the readout must equal the target's value at each."""
    a = {}
    for i, c in coefficients.items():
        c = _poly(c)
        if Fr(i).denominator != 1 or i < 0:
            raise Rejected("readout not explicit")
        if target in c.vars():
            raise Rejected("readout not explicit")
        if not c.is_zero():
            a[int(i)] = c
    if not a:
        raise Rejected("consequence zero")
    if set(a) == {0}:
        raise Rejected("target cancels")
    if 0 not in a:
        raise Rejected("readout zero" if len(a) == 1 else "consequence divisible by target")
    deg = max(a)
    if deg > 2:
        raise Rejected("readout degree > 2")
    m = _content(list(a.values()))                        # divide out the common monomial factor
    a = {i: divide_monomial(c, m) for i, c in a.items()}
    tree, branch = None, None
    for form in (_cleared(a), _balanced(a)):                  # without negative powers, or balanced: the shorter
        t_, b_ = _explicit(form, deg, target, states)
        if tree is None or len(X.prefix(t_, None)) < len(X.prefix(tree, None)):
            tree, branch = t_, b_
    for st in states:
        try:
            ok = value(tree, st) == Fr(st[target])
        except (NotExact, ZeroDivisionError):
            raise Rejected("readout not exact at a sample state")
        if not ok:
            raise Rejected("readout check failed")
    return Readout(tree, deg, branch, a)
