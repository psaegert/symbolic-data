"""A minimal expression tree for executing derivations without sympy, which is too slow for drawing training data.
It only builds, substitutes and writes prefix tokens; every simplification is left to SimpliPy.

Constructors flatten sums and products, fold numbers (exact Fractions; a float makes a float), drop 0 and 1, combine
equal bases in a product, merge a power of a power and distribute a numeric power over a product. The last two apply
only where they are exact: an integer outer exponent, or a base known to be positive (quantities are positive by
construction; a sum never is, so sqrt((a - b)^2) stays). They keep slot kinds (under a root, inside an argument) as
a symbolic algebra system would see them. Nothing else is rewritten.

Nodes (tuples inside E):
  ("n", v)              a number, v a Fraction or a float
  ("pi",)               the constant pi
  ("s", q)              quantity q
  ("+", terms)          a sum (tuple, >= 2 terms)
  ("*", factors)        a product (tuple, >= 2 factors; at most one number, first)
  ("^", base, exp)      a power (exp a node)
  ("f", name, arg)      an elementary function, or abs
  ("core", toks, vars)  an arbitrary core as prefix tokens; vars maps its variable tokens to nodes (PHI)
"""
import collections
import math
from fractions import Fraction as Fr


class E:
    __slots__ = ("n",)

    def __init__(self, n):
        self.n = n

    def __add__(self, o): return add(self, o)
    def __radd__(self, o): return add(o, self)
    def __sub__(self, o): return add(self, mul(-1, o))
    def __rsub__(self, o): return add(o, mul(-1, self))
    def __mul__(self, o): return mul(self, o)
    def __rmul__(self, o): return mul(o, self)
    def __truediv__(self, o): return mul(self, power(o, -1))
    def __rtruediv__(self, o): return mul(o, power(self, -1))
    def __pow__(self, e): return power(self, e)
    def __neg__(self): return mul(-1, self)
    def __eq__(self, o): return isinstance(o, E) and self.n == o.n or (not isinstance(o, E) and isnum(self) and self.n[1] == o)
    def __hash__(self): return hash(self.n)
    def __repr__(self): return " ".join(prefix(self, None))


def wrap(x):
    if isinstance(x, E):
        return x
    if isinstance(x, (int, Fr)):
        return E(("n", Fr(x)))
    if isinstance(x, float):
        return E(("n", x))
    raise TypeError(type(x))


def isnum(x):
    return x.n[0] == "n"


MAX_NUMBER_BITS = 64        # see _bounded


class NumberTooLarge(Exception):
    """An exact number beyond MAX_NUMBER_BITS (a generator error, so the catalog redraws)."""


def _bounded(v):
    """Exact arithmetic is unbounded: exponents multiply through substitution chains, and without a bound a rare draw
    builds coefficients with millions of digits, which hangs or exhausts a data worker. A Fraction whose numerator or denominator
    needs more than MAX_NUMBER_BITS bits raises NumberTooLarge, which the catalog redraws like any generator error."""
    if isinstance(v, Fr) and max(abs(v.numerator).bit_length(), v.denominator.bit_length()) > MAX_NUMBER_BITS:
        raise NumberTooLarge(f"an exact number beyond {MAX_NUMBER_BITS} bits")
    return v


def number(v):
    return E(("n", v if isinstance(v, float) else _bounded(Fr(v))))


PI = E(("pi",))
ONE, ZERO = number(1), number(0)


def Q(q):
    return E(("s", q))


def add(*xs):
    """Flatten, fold numbers, and collect like terms: terms equal but for their numeric coefficient combine into one
    (q t - q t = 0, 2 cosh(x) q + cosh(x) q = 3 cosh(x) q); a term that has no like term is kept as written."""
    terms, c = [], Fr(0)
    for x in map(wrap, xs):
        for t in (x.n[1] if x.n[0] == "+" else (x.n,)):
            if t[0] == "n":
                c = _bounded(c + t[1])
            else:
                terms.append(t)
    terms = _collect(terms)
    if any(t[0] == "+" for t in terms):                       # a collected c (a + b) with c = 1: flatten it again
        return add(*map(E, terms), E(("n", c)))
    if c != 0:
        terms.append(("n", c))
    if not terms:
        return ZERO
    return E(terms[0]) if len(terms) == 1 else E(("+", tuple(terms)))


def _split(t):
    """A term as (its numeric coefficient, the rest)."""
    if t[0] == "*" and t[1][0][0] == "n":
        rest = t[1][1:]
        return t[1][0][1], rest[0] if len(rest) == 1 else ("*", rest)
    return Fr(1), t


def _collect(terms):
    """Combine terms with equal rests (_split), in the order the rests first appear; a combined coefficient of 0
    drops the rest. Terms whose float coefficients do not sum to a finite float (1e308 r + 1e308 r) stay as written."""
    groups = {}
    for t in terms:
        k, rest = _split(t)
        groups.setdefault(rest, []).append((k, t))
    out = []
    for rest, members in groups.items():
        if len(members) == 1:
            out.append(members[0][1])
            continue
        k = Fr(0)
        for kk, _ in members:
            k = _bounded(k + kk)
        if isinstance(k, float) and not math.isfinite(k):
            out.extend(t for _, t in members)
            continue
        if k != 0:
            out.append(rest if k == 1 else mul(E(("n", k)), E(rest)).n)
    return out


def mul(*xs):
    """Flatten, fold numbers, and combine equal bases with numeric exponents (q * q^-1 = 1, q * q = q^2)."""
    order, expo, other, c = [], {}, [], Fr(1)
    for x in map(wrap, xs):
        for f in (x.n[1] if x.n[0] == "*" else (x.n,)):
            if f[0] == "n":
                c = _bounded(c * f[1])
                continue
            b, a = (f[1], f[2][1]) if f[0] == "^" and f[2][0] == "n" else (f, Fr(1))
            if b[0] == "n":                                    # a power of a number stays as written (sqrt(2))
                other.append(f)
                continue
            if b not in expo:
                order.append(b)
                expo[b] = 0
            expo[b] = _bounded(expo[b] + a)
    facs = []
    for b in order:
        a = expo[b]
        if a == 0:
            continue
        facs.append(b if a == 1 else power(E(b), a).n)
    facs += other
    if c == 0:
        return ZERO
    if c != 1:
        facs.insert(0, ("n", c))
    if not facs:
        return ONE
    return E(facs[0]) if len(facs) == 1 else E(("*", tuple(facs)))


def power(b, e):
    b, e = wrap(b), wrap(e)
    if isnum(e):
        v = e.n[1]
        if v == 1:
            return b
        if v == 0:
            return ONE
        if isnum(b) and isinstance(b.n[1], Fr) and isinstance(v, Fr) and v.denominator == 1 and b.n[1] != 0:
            bits = max(abs(b.n[1].numerator).bit_length(), b.n[1].denominator.bit_length())
            if bits > 1 and abs(int(v)) * (bits - 1) > MAX_NUMBER_BITS:   # refuse before computing (2^(10^6) hangs)
                raise NumberTooLarge(f"an exact power beyond {MAX_NUMBER_BITS} bits")
            return number(b.n[1] ** int(v))
        whole = isinstance(v, Fr) and v.denominator == 1
        if b.n[0] == "^" and b.n[2][0] == "n" and (whole or positive(b.n[1])):     # (x^a)^b = x^(ab)
            return power(E(b.n[1]), mul(E(b.n[2]), e))
        if isnum(b) and isinstance(b.n[1], float) and b.n[1] > 0:
            return number(float(b.n[1]) ** float(v))
        if b.n[0] == "*" and (whole or sum(not positive(f) for f in b.n[1]) <= 1) and not negative(b.n):
            return mul(*[power(E(f), e) for f in b.n[1]])                            # (x y)^a = x^a y^a
    return E(("^", b.n, e.n))


def positive(n):
    """Known positive: a quantity (positive by construction), pi, a positive number, exp/cosh/abs, products and powers
    of these. A sum is never assumed positive."""
    k = n[0]
    if k in ("s", "pi"):
        return True
    if k == "n":
        return n[1] > 0
    if k == "f":
        return n[1] in ("exp", "cosh")
    if k == "^":
        return positive(n[1])
    if k == "*":
        return all(positive(f) for f in n[1])
    return False


def F(name, x):
    return E(("f", name, wrap(x).n))


def sqrt(x):
    return power(x, Fr(1, 2))


def core(toks, groups):
    """PHI's core: round-13 prefix tokens whose variable tokens map to nodes."""
    return E(("core", tuple(toks), tuple(sorted((v, wrap(g).n) for v, g in groups.items()))))


# ---------------------------------------------------------------- structure
def args_add(x):
    return [E(t) for t in x.n[1]] if x.n[0] == "+" else [x]


def args_mul(x):
    return [E(f) for f in x.n[1]] if x.n[0] == "*" else [x]


def is_fn(x, name):
    return x.n[0] == "f" and x.n[1] == name


def fn_arg(x):
    return E(x.n[2])


def walk(n):
    yield n
    k = n[0]
    if k in ("+", "*"):
        for c in n[1]:
            yield from walk(c)
    elif k == "^":
        yield from walk(n[1])
        yield from walk(n[2])
    elif k == "f":
        yield from walk(n[2])
    elif k == "core":
        for _, g in n[2]:
            yield from walk(g)


def symbols(x):
    n = x.n if isinstance(x, E) else x
    return {m[1] for m in walk(n) if m[0] == "s"}


def in_arguments(x):
    """Quantities inside a function argument or a non-numeric exponent."""
    s = set()
    for m in walk(x.n):
        if m[0] == "f":
            s |= symbols(m[2])
        elif m[0] == "^" and m[2][0] != "n":
            s |= symbols(m[2])
    return s


def in_roots(x):
    """Quantities under a non-integer numeric power."""
    s = set()
    for m in walk(x.n):
        if m[0] == "^" and m[2][0] == "n" and not (isinstance(m[2][1], Fr) and m[2][1].denominator == 1):
            s |= symbols(m[1])
    return s


SUBST_BUDGET = 100_000     # see subst
SUBST_DEPTH = 250          # see subst


class ExpressionTooLarge(Exception):
    """A substitution would build a tree beyond SUBST_BUDGET nodes or SUBST_DEPTH levels of nesting (the catalog
    redraws, as for any generator error)."""


def _shape(n, q=None):
    """Size, nesting depth, occurrences of quantity q and the depth of its deepest occurrence, without recursion (so
    that it can measure a tree too deep for walk)."""
    size = depth = occ = deep = 0
    stack = [(n, 1)]
    while stack:
        m, d = stack.pop()
        size += 1
        depth = max(depth, d)
        k = m[0]
        if k == "s":
            if m[1] == q:
                occ += 1
                deep = max(deep, d)
        elif k in ("+", "*"):
            stack.extend((c, d + 1) for c in m[1])
        elif k == "^":
            stack += [(m[1], d + 1), (m[2], d + 1)]
        elif k == "f":
            stack.append((m[2], d + 1))
        elif k == "core":
            stack.extend((g, d + 1) for _, g in m[2])
    return size, depth, occ, deep


def subst(x, q, r):
    """Replace quantity q by node r, rebuilding through the constructors (flattening).

    Before building, the result's size is bounded by size(x) + occurrences(q in x) * (size(r) - 1); above SUBST_BUDGET
    nodes the draw raises ExpressionTooLarge instead of building. About one generator call in 40,000 eliminates through
    a chain whose substitutions grow exponentially and never finish (one reached 15 GB). On 40,000 seeded draws no draw
    came near the budget: the largest bound among draws of <= 128 written tokens was 1,738 nodes, among longer ones
    68,102.

    The nesting depth is bounded the same way, before building and without recursion: the result nests at most
    max(depth(x), depth of q's deepest occurrence - 1 + depth(r)) levels, and above SUBST_DEPTH levels the draw raises
    ExpressionTooLarge. The rebuild below and walk() recurse once per level, so under Python's default recursion limit
    (1,000 frames) a substitution called from a shallow stack fails with RecursionError at 993-997 levels of sums,
    products, powers or functions, and at 499 levels of nested cores (two frames per level); measured on Python 3.12
    and 3.13. SUBST_DEPTH is half the lowest of these, which leaves the caller's own stack room. On 32,000 seeded
    catalog entries (38,172 generator calls) the deepest substitution that completed nested 213 levels, apart from one
    call that reached 987 levels and then raised RecursionError; that call raises here instead, from the same generator
    state, so a catalog that redraws on a generator error draws the same entries."""
    r = wrap(r)
    size, depth, occ, deep = _shape(x.n, q)
    if occ:
        rsize, rdepth, _, _ = _shape(r.n)
        depth = max(depth, deep - 1 + rdepth)
    if depth > SUBST_DEPTH:
        raise ExpressionTooLarge(f"substituting q{q} would nest beyond {SUBST_DEPTH} levels")
    if occ and size + occ * (rsize - 1) > SUBST_BUDGET:
        raise ExpressionTooLarge(f"substituting q{q} would exceed {SUBST_BUDGET} nodes")
    return E(_subst(x.n, q, r))


def _subst(n, q, r):
    k = n[0]
    if k == "s":
        return r.n if n[1] == q else n
    if k == "+":
        return add(*[E(_subst(c, q, r)) for c in n[1]]).n
    if k == "*":
        return mul(*[E(_subst(c, q, r)) for c in n[1]]).n
    if k == "^":
        return power(E(_subst(n[1], q, r)), E(_subst(n[2], q, r))).n
    if k == "f":
        return ("f", n[1], _subst(n[2], q, r))
    if k == "core":
        return ("core", n[1], tuple((v, _subst(g, q, r)) for v, g in n[2]))
    return n


# ---------------------------------------------------------------- output: prefix tokens
def numtok(v):
    if v < 0:
        return ["neg"] + numtok(-v)
    if isinstance(v, float):
        return [repr(v)]
    if v.denominator == 1:
        return [str(v.numerator)]
    d = v.denominator
    for f in (2, 5):
        while d % f == 0:
            d //= f
    return [repr(v.numerator / v.denominator)] if d == 1 else ["/", str(v.numerator), str(v.denominator)]


def negative(n):
    return (n[0] == "n" and n[1] < 0) or (n[0] == "*" and n[1][0][0] == "n" and n[1][0][1] < 0)


def prefix(x, names):
    """names: quantity id -> token (None: q<id>)."""
    return _pre(x.n if isinstance(x, E) else x, names)


def _pre(n, names):
    k = n[0]
    if k == "s":
        return [names[n[1]] if names is not None else f"q{n[1]}"]
    if k == "pi":
        return ["np.pi"]
    if k == "n":
        return numtok(n[1])
    if k == "+":
        ts = list(n[1])
        ts.sort(key=negative)                                  # a positive term first where there is one
        acc = _pre(ts[0], names)
        for t in ts[1:]:
            if negative(t):
                acc = ["-"] + acc + _pre(mul(-1, E(t)).n, names)
            else:
                acc = ["+"] + acc + _pre(t, names)
        return acc
    if k == "*":
        if negative(n):
            return ["neg"] + _pre(mul(-1, E(n)).n, names)
        nu, de = [], []
        for f in n[1]:
            if f[0] == "^" and f[2][0] == "n" and f[2][1] < 0:
                de.append(power(E(f[1]), -f[2][1]).n)
            elif f[0] == "n" and isinstance(f[1], Fr) and f[1].denominator != 1:
                if f[1].numerator != 1:
                    nu.append(("n", Fr(f[1].numerator)))
                de.append(("n", Fr(f[1].denominator)))
            else:
                nu.append(f)

        def prod(xs):
            return _pre(xs[0], names) if len(xs) == 1 else ["*"] + _pre(xs[0], names) + prod(xs[1:])
        if not de:
            return prod(nu)
        return (["/"] + prod(nu) + prod(de)) if nu else (["inv"] + prod(de))
    if k == "^":
        b, e = n[1], n[2]
        if e[0] == "n":
            v = e[1]
            if v < 0:
                return ["inv"] + _pre(power(E(b), -v).n, names)
            if v == Fr(1, 3):
                return ["rootn"] + _pre(b, names) + ["3"]
            return ["pow"] + _pre(b, names) + numtok(v)
        return ["pow"] + _pre(b, names) + _pre(e, names)
    if k == "f":
        return [n[1]] + _pre(n[2], names)
    if k == "core":
        m = dict(n[2])
        out = []
        for t in n[1]:
            out += _pre(m[t], names) if t in m else [t]
        return out
    raise ValueError(k)


# ================================================================ isolate, differentiate, exact function rules
INV = {"exp": "log", "log": "exp", "sin": "asin", "asin": "sin", "cos": "acos", "acos": "cos", "tan": "atan",
       "atan": "tan", "sinh": "asinh", "asinh": "sinh", "cosh": "acosh", "acosh": "cosh", "tanh": "atanh",
       "atanh": "tanh"}
# f(f^-1(x)) = x wherever f^-1(x) is defined; f^-1(f(x)) = x only where f is a bijection of the reals
CANCEL = {("exp", "log"), ("sin", "asin"), ("cos", "acos"), ("tan", "atan"), ("sinh", "asinh"), ("cosh", "acosh"),
          ("tanh", "atanh"), ("log", "exp"), ("asinh", "sinh"), ("atanh", "tanh")}


AT0 = {"sin": 0, "tan": 0, "asin": 0, "atan": 0, "sinh": 0, "tanh": 0, "asinh": 0, "atanh": 0, "cos": 1, "cosh": 1,
       "exp": 1, "abs": 0}


def count(x, q):
    n = x.n if isinstance(x, E) else x
    return sum(1 for m in walk(n) if m[0] == "s" and m[1] == q)


def F(name, x):  # noqa: F811 -- replaces the definition above; callers resolve the name at call time
    """Function application with exact rules only: a function of its inverse cancels (CANCEL), and
    exp(c*log(B) + rest) = B^c * exp(rest), so an exp/log inversion never leaves exp(log(...))."""
    x = wrap(x)
    if x.n[0] == "f" and (name, x.n[1]) in CANCEL:
        return E(x.n[2])
    if isnum(x) and x.n[1] == 0 and name in AT0:              # exact values: sin 0 = 0, cos 0 = 1, exp 0 = 1, ...
        return number(AT0[name])
    if isnum(x) and x.n[1] == 1 and name == "log":
        return ZERO
    if name == "exp":
        out, rest = [], []
        for t in args_add(x):
            fs = args_mul(t)
            logs = [f for f in fs if f.n[0] == "f" and f.n[1] == "log"]
            if len(logs) == 1:
                out.append(power(fn_arg(logs[0]), mul(*[f for f in fs if f is not logs[0]])))
            else:
                rest.append(t)
        if out:
            return mul(*out, *([E(("f", "exp", add(*rest).n))] if rest else []))
    return E(("f", name, x.n))


_power_v1 = power


def power(b, e):
    """The power above plus one exact rule: (B^(2k))^v = |B|^(2kv) for a base not known to be positive."""
    b, e = wrap(b), wrap(e)
    if isnum(e) and isnum(b) and b.n[1] == 0 and e.n[1] > 0:  # 0^p = 0 for p > 0
        return ZERO
    if isnum(e) and b.n[0] == "^" and b.n[2][0] == "n":
        k, v = b.n[2][1], e.n[1]
        if (isinstance(k, Fr) and k.denominator == 1 and k.numerator % 2 == 0 and not positive(b.n[1])
                and not (isinstance(v, Fr) and v.denominator == 1)):
            return _power_v1(F("abs", E(b.n[1])), mul(E(b.n[2]), e))
    return _power_v1(b, e)


_positive_v1 = positive


SIGNED = set()          # quantities whose value may be negative: intermediates whose law is not known positive (execute)
ASKED = None            # a set while derive.premises runs: the quantities positive() was asked about and took as positive
ROOTS = None            # a list while derive collects them: each z inverted as b = z^(1/e) with e of even denominator
BRANCHING = {"sin", "cos", "tan", "cosh"}   # not one-to-one: isolation inverts them on one branch (INV, principal)


def positive(n):
    if n[0] == "s":
        if ASKED is not None and n[1] not in SIGNED:
            ASKED.add(n[1])
        return n[1] not in SIGNED
    if n[0] in ("^", "*"):                                     # route the recursion through this version
        return positive(n[1]) if n[0] == "^" else all(positive(f) for f in n[1])
    return (n[0] == "f" and n[1] == "abs") or _positive_v1(n)


def split_power(t, q):
    """t = q^a * S with q only as that one factor: (a, S); otherwise None."""
    fs = args_mul(t)
    hit = [f for f in fs if count(f, q)]
    if len(hit) != 1:
        return None
    h = hit[0]
    if h.n == ("s", q):
        a = Fr(1)
    elif h.n[0] == "^" and h.n[1] == ("s", q) and h.n[2][0] == "n":
        a = h.n[2][1]
    else:
        return None
    return a, mul(*[f for f in fs if f is not h])


class NotIsolable(ValueError):
    pass


def isolate(L, R, q, at=None):
    """Solve L = R for quantity q (PRESS: collection, then isolation by path inversion). Principal branches, except
    where at (q's value at a point of the wanted solution, such as an initial value) is given: an even power or abs is
    then inverted on the branch with the sign its base has at that point (see _even_root)."""
    L, R = wrap(L), wrap(R)
    if L.n[0] == "+":
        terms = args_add(L)
        hit = [t for t in terms if count(t, q)]
        if len(hit) > 1:                                       # collection: q^a (S_1 + S_2 + ...) = R - rest
            parts = [split_power(t, q) for t in hit]
            if any(p is None for p in parts) or len({p[0] for p in parts}) != 1:
                raise NotIsolable("several occurrences that do not collect")
            rest = add(*[t for t in terms if not count(t, q)])
            return _root(Q(q), number(parts[0][0]), (R - rest) / add(*[s for _, s in parts]), q, at)
    if count(L, q) != 1:
        raise NotIsolable(f"{count(L, q)} occurrences")
    return _iso(L, R, q, at)


def _zero(x):
    """x is zero as written: the number 0, or a sum whose terms cancel (equal parts with coefficients summing to 0)."""
    if isnum(x):
        return x.n[1] == 0
    if x.n[0] != "+":
        return False
    parts = collections.Counter()
    for t in x.n[1]:
        c, rest = Fr(1), t
        if t[0] == "*" and t[1][0][0] == "n" and isinstance(t[1][0][1], Fr):
            c, rest = t[1][0][1], (t[1][1] if len(t[1]) == 2 else ("*", t[1][1:]))
        elif t[0] == "n":
            return False
        parts[rest] += c
    return all(v == 0 for v in parts.values())


def _branch(b, root, q, at, carry):
    """root: the non-negative solution for b (an even root, or R from |b| = R). Where at (q's value at a point of the
    wanted solution) is given, the solution takes the sign b has there: root if b is known positive (or zero) at
    q = at, -root if known negative, carry(b0) if unknown, with b0 = b at q = at (a form of b0's sign that is real
    wherever the solution is). A b0 that is zero as written (_zero) takes root: carry(b0) would be 0 * infinity."""
    if at is None:
        return root
    b0 = subst(b, q, at)
    if positive(b0.n) or _zero(b0):
        return root
    if positive((-b0).n):
        return -root
    return carry(b0)


def principal_odd_root(e):
    """Is R^(1/e), for b^e = R with e of odd numerator and odd denominator, written as a principal power, not real for
    R < 0 although b^e = R has a real b there? 1/e = d/n is an integer where |n| = 1, and _pre writes R^(+-1/3) as a
    real root (rootn); every other such inverse (R^(1/5), R^(1/7), R^(3/5), R^(5/3)) is a principal pow."""
    if not isnum(e):
        return False
    f = Fr(e.n[1])
    n, d = abs(f.numerator), f.denominator
    return n % 2 == 1 and d % 2 == 1 and n >= 3 and not (n == 3 and d == 1)


def _root(b, e, R, q, at, branched=False):
    """b from b^e = R: R^(1/e), on the branch through q = at where e has an even numerator. A non-integer e (2/3, say)
    makes b^e real only for b >= 0, so the root is the non-negative one; a start where b is known negative lies outside
    the law's real domain and raises NotIsolable. While derive collects them (ROOTS), an e of even denominator records
    R, whose inverse R^(1/e) is real for R < 0 too, where b^e = R has no real b (derive._root_premises: R > 0 is then a
    premise of the law), unless branched: the isolation took one branch of a function that is not one-to-one on R's
    way from the law (_iso), and R <= 0 may then mark the points where that branch is the wrong one (asin of a
    negative displacement, its square taken), not points where the law makes no claim. Nothing is recorded, and the law
    is checked at every point. An e of odd numerator and odd denominator whose inverse the vocabulary writes as a
    principal power (principal_odd_root: b^5 = R, b^7 = R, b^(3/5) = R) is treated the same way: the written R^(1/e)
    is not real for R < 0, where the law's real (odd) root exists, so R is recorded (R > 0 is the formula's domain as
    written) and a start where b is known negative raises NotIsolable. A float exponent raises: its parity, which
    decides the root, is not read from a float."""
    if isnum(e) and not isinstance(e.n[1], (int, Fr)):
        raise TypeError(f"a root of float exponent {e.n[1]!r}: its parity is not read from a float")
    inv = power(e, -1)
    if not (isnum(e) and Fr(e.n[1]).numerator % 2 == 0):
        principal = principal_odd_root(e)
        if principal and at is not None and positive((-subst(b, q, at)).n):
            raise NotIsolable("the start lies where the written odd root of its base is not real")
        if ROOTS is not None and not branched and isnum(e) and (Fr(e.n[1]).denominator % 2 == 0 or principal):
            ROOTS.append(R)
        return power(R, inv)
    if Fr(e.n[1]).denominator != 1:
        if at is not None and positive((-subst(b, q, at)).n):
            raise NotIsolable("the start lies where a non-integer power of its base is not real")
        return power(R, inv)
    return _branch(b, power(R, inv), q, at,
                   lambda b0: b0 * power(add(*[t / power(b0, e) for t in args_add(R)]), inv))


def _iso(L, R, q, at=None, branched=False):
    """Isolate q from L = R by inverting L's path, outside in. branched: an inversion on the way took one branch of a
    function that is not one-to-one (BRANCHING, abs, an even integer power); a root below it records no premise
    (_root)."""
    k = L.n[0]
    if k == "s":
        return R
    if k == "+":
        ts = args_add(L)
        (T,) = [t for t in ts if count(t, q)]
        return _iso(T, R - add(*[t for t in ts if t is not T]), q, at, branched)
    if k == "*":
        fs = args_mul(L)
        (f,) = [x for x in fs if count(x, q)]
        return _iso(f, R / mul(*[x for x in fs if x is not f]), q, at, branched)
    if k == "^":
        b, e = E(L.n[1]), E(L.n[2])
        if count(b, q):
            even = isnum(e) and Fr(e.n[1]).numerator % 2 == 0 and Fr(e.n[1]).denominator == 1   # b = +- R^(1/e)
            return _iso(b, _root(b, e, R, q, at, branched), q, at, branched or even)
        return _iso(e, F("log", R) / F("log", b), q, at, branched)
    if k == "f":
        name, a = L.n[1], E(L.n[2])
        if name == "abs":                                      # |a| = R: a = R on the branch of a's sign at q = at
            return _iso(a, _branch(a, R, q, at, lambda a0: a0 * R / F("abs", a0)), q, at, True)
        return _iso(a, F(INV[name], R), q, at, branched or name in BRANCHING)
    raise NotIsolable(k)


def moebius(E_, r1, r2):
    """The inverse Moebius map: (q - r1)/(q - r2) = E  =>  q = (r1 - r2 E)/(1 - E)."""
    return (r1 - r2 * E_) / (1 - E_)


DER = {"exp": lambda a: F("exp", a), "log": lambda a: power(a, -1), "sin": lambda a: F("cos", a),
       "cos": lambda a: -F("sin", a), "tan": lambda a: 1 + power(F("tan", a), 2),
       "asin": lambda a: power(1 - power(a, 2), Fr(-1, 2)), "acos": lambda a: -power(1 - power(a, 2), Fr(-1, 2)),
       "atan": lambda a: power(1 + power(a, 2), -1), "sinh": lambda a: F("cosh", a), "cosh": lambda a: F("sinh", a),
       "tanh": lambda a: 1 - power(F("tanh", a), 2), "asinh": lambda a: power(power(a, 2) + 1, Fr(-1, 2)),
       "acosh": lambda a: power(power(a, 2) - 1, Fr(-1, 2)), "atanh": lambda a: power(1 - power(a, 2), -1),
       "abs": lambda a: a / F("abs", a)}


def diff(x, q):
    """d x / d q (q a quantity id), from the vocabulary's derivative table."""
    x = wrap(x)
    n = x.n
    if not count(n, q):
        return ZERO
    k = n[0]
    if k == "s":
        return ONE
    if k == "+":
        return add(*[diff(E(c), q) for c in n[1]])
    if k == "*":
        fs = [E(c) for c in n[1]]
        return add(*[mul(diff(f, q), *[g for j, g in enumerate(fs) if j != i]) for i, f in enumerate(fs)])
    if k == "^":
        b, e = E(n[1]), E(n[2])
        if isnum(e):
            return mul(e, power(b, e.n[1] - 1), diff(b, q))
        return mul(x, add(mul(diff(e, q), F("log", b)), mul(e, diff(b, q), power(b, -1))))
    if k == "f":
        return mul(DER[n[1]](E(n[2])), diff(E(n[2]), q))
    raise ValueError("cannot differentiate " + k)


# the constructors above look up `positive` at call time in this module; after the redefinitions above they use the
# SIGNED-aware version (Python resolves the global name when called)
