"""The approximation step of the derivation prior: a relation is replaced by a simpler one that holds within a stated
error in a stated regime of its inputs.

A step acts on one relation and records:

- the relation it acts on (the parent) and the relation it produces;
- the part it replaces: one function atom f(theta) of a term, by the first terms of its Taylor series at 0;
- the regime: |theta| <= bound, the condition under which the produced relation stands in for its parent (the data of
  a formula with a step are drawn inside it, ``GeneratedEntry.regimes``);
- the error criterion: after composition, the largest |formula - parent| over THETA_GRID evenly spaced values of theta
  on the regime (its edges included) is at most ``rtol`` times the largest |parent| at those values, for each
  admissible setting of the other quantities (``check``). Each realized row of such a formula is held to the same
  criterion over the interval of theta the rows span, with the row's own theta added to the grid (``line_misses``):
  the short formula stands for the data it is shown with.
- what the criterion bounds: the error at the values it evaluates, so at the data rows, not between them. A
  singularity of the parent between two grid values (a pole, or a point past which the parent is not real) is seen
  only when an evaluated theta comes close to it. The criterion is not monotone in its interval: a sub-interval's grid
  evaluates other values of theta, so it can fail where the whole interval passes, or the other way round.

The one family built here is the small-angle expansion of a projection factor (``derive.Gen.project``): sin(theta)
-> theta, tan(theta) -> theta, cos(theta) -> 1 - theta^2/2 at order 1, and one more term of each series at order 2.
The cosine keeps its first correction at order 1, so a balance that holds L and -L cos(theta) composes to
L theta^2 / 2, not to 0. A step whose formula misses the criterion at order 1 is built at order 2; one that misses it
at every order is not taken (the parent stays), and the refusal is counted. The orders are tried in a fixed sequence on
the same check points, so the outcome is a function of the draw: nothing is redrawn.
"""
from fractions import Fraction as Fr

import numpy as np

# Taylor series at 0, by order: [(coefficient, power of theta)]
SERIES = {
    "sin": {1: [(Fr(1), 1)], 2: [(Fr(1), 1), (Fr(-1, 6), 3)]},
    "tan": {1: [(Fr(1), 1)], 2: [(Fr(1), 1), (Fr(1, 3), 3)]},
    "cos": {1: [(Fr(1), 0), (Fr(-1, 2), 2)], 2: [(Fr(1), 0), (Fr(-1, 2), 2), (Fr(1, 24), 4)]},
}
ORDERS = (1, 2)
THETA_GRID = 9          # values of theta per check setting, evenly spaced over [-bound, bound] (edges included)
SETTINGS = 32           # settings of the other quantities per round of the check
ROUNDS = 4              # rounds at most, until MIN_SETTINGS settings are admissible
MIN_SETTINGS = 8        # admissible settings a verdict needs
MIN_THETA = 3           # admissible theta values a setting needs (the parent real and finite there)
LEAF_DECADES = (-3, 3)  # every other quantity's magnitude log-uniform over these decades ...
P_NEGATIVE = 0.25       # ... and negative with this probability (data are drawn with either sign)


class Unsupported(Exception):
    """A node the float evaluator does not handle (an arbitrary core): the step is not taken."""


# ---------------------------------------------------------------- the produced relation
def scale_coef(c, k):
    """Coefficient c (a term's, None for 1) times the positive Fraction k."""
    if k == 1:
        return c
    if c is None:
        return ("c", "exact", k)
    if c[1] == "exact":
        return ("c", "exact", Fr(c[2]) * k)
    if c[1] == "pi":
        return ("c", "pi", (Fr(c[2][0]) * k, c[2][1]))
    return ("c", "fit", float(c[2]) * float(k))


def produce(node):
    """The relation an APPROX node produces: its parent balance with the atom f(theta) of term `term` replaced by the
    series of order `order` (one term per series term, theta^k as a factor)."""
    _, out, role, parent, info = node
    terms = list(parent[3])
    T = terms[info["term"]]
    rest = [(b, a) for b, a in T[3] if not (b[0] == "f" and b[1] == info["fn"] and _is_angle(b[3], info["angle"]))]
    if len(rest) != len(T[3]) - 1:
        raise AssertionError("the approximated term carries its atom exactly once")
    expanded = []
    for c, k in SERIES[info["fn"]][info["order"]]:
        sign = T[1] * (1 if c > 0 else -1)
        facs = rest + ([(info["angle"], Fr(k))] if k else [])
        expanded.append(("T", sign, scale_coef(T[2], abs(c)), facs))
    return ("BAL", out, role, terms[:info["term"]] + expanded + terms[info["term"] + 1:])


def _is_angle(arg, angle):
    return arg[0] == "T" and arg[1] == 1 and arg[2] is None and arg[3] == [(angle, Fr(1))]


# ---------------------------------------------------------------- float evaluation (the check)
FUNCS = {"exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin,
         "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh,
         "acosh": np.arccosh, "atanh": np.arctanh, "abs": np.abs}


def evaluate(n, env):
    """Float value of node n at the points env (quantity -> array). A value that is not real comes out NaN (the power
    of a negative number to a non-integer exponent, a function outside its domain); overflow comes out infinite."""
    k = n[0]
    if k == "n":
        return float(n[1])
    if k == "pi":
        return np.pi
    if k == "s":
        return env[n[1]]
    if k == "+":
        return sum(evaluate(t, env) for t in n[1])
    if k == "*":
        out = 1.0
        for f in n[1]:
            out = out * evaluate(f, env)
        return out
    if k == "^":
        return np.power(evaluate(n[1], env), evaluate(n[2], env))
    if k == "f":
        return FUNCS[n[1]](evaluate(n[2], env))
    raise Unsupported(k)


def _values(v, m):
    """m float64 values from a formula's output (a constant broadcast; a complex or non-numeric output is NaN)."""
    v = np.asarray(v)
    if np.iscomplexobj(v) or not np.issubdtype(v.dtype, np.number):
        return np.full(m, np.nan)
    return np.broadcast_to(v.astype(np.float64).reshape(-1) if v.ndim else v.astype(np.float64), (m,)).copy()


def line_misses(produced, parent, x, column, rtol, interval=None):
    """The rows of x at which the produced formula misses the step's criterion, as a boolean array: the criterion of
    ``check`` with the regime replaced by the interval of theta the rows span (the realized box), and each row's other
    columns as the setting.

    ``produced`` and ``parent`` map an (m, d) array of rows to their m values. For each row, theta takes THETA_GRID
    evenly spaced values over the interval (by default the smallest to the largest theta among the rows) and the row's
    own value; the row misses when the parent is not real and finite at the row itself, or when the largest
    |produced - parent| over the values where the parent is real and finite exceeds rtol times the largest |parent|
    there (a produced value that is not finite where the parent is counts as an infinite difference). Each row is
    bounded at its own theta and at the grid's values, not between them. The replay checks the same definition in exact
    arithmetic at the same rows (``replay.check(..., rows=...)``)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    lo, hi = (float(x[:, column].min()), float(x[:, column].max())) if interval is None else interval
    thetas = np.concatenate([np.repeat(np.linspace(lo, hi, THETA_GRID)[None, :], n, axis=0), x[:, column, None]], 1)
    rows = np.repeat(x[:, None, :], THETA_GRID + 1, axis=1)
    rows[:, :, column] = thetas
    flat = rows.reshape(-1, x.shape[1])
    with np.errstate(all="ignore"):
        f = _values(parent(flat), flat.shape[0]).reshape(n, THETA_GRID + 1)
        g = _values(produced(flat), flat.shape[0]).reshape(n, THETA_GRID + 1)
        ok = np.isfinite(f)
        diff = np.where(ok, np.abs(g - f), 0.0)
        diff = np.where(ok & ~np.isfinite(g), np.inf, diff)
        top = np.where(ok, np.abs(f), 0.0).max(axis=1)
        return ~ok[:, -1] | (diff.max(axis=1) > rtol * top)


def check(produced, parent, angle, bound, rtol, rng):
    """Is the formula `produced` (an expr.E) within rtol of `parent` on the regime |theta| <= bound? Returns "holds",
    "misses" or "unverifiable".

    The error is measured per setting of the other quantities, at fixed values of theta: with the other quantities
    fixed, theta takes THETA_GRID evenly spaced values from -bound to bound, and the largest |produced - parent| over
    the values where the parent is real and finite (admissible) must be at most rtol times the largest |parent| there,
    with the produced formula finite at each of them. This bounds the error at those values only, not between them
    (see the module docstring), and it is not monotone in the interval. Relative to the parent's range
    over the regime, not to its value at each point: where the parent crosses zero inside the regime its relative
    error at the crossing says nothing about the approximation. Settings are drawn SETTINGS at a time (magnitudes
    log-uniform over LEAF_DECADES, each negative with probability P_NEGATIVE) for up to ROUNDS rounds, until
    MIN_SETTINGS are admissible (MIN_THETA admissible values, at least one of them an edge); fewer is "unverifiable".
    It holds when every admissible setting holds."""
    from symbolic_data.derivation import expr as X
    others = sorted((X.symbols(produced) | X.symbols(parent)) - {angle})
    theta = bound * np.linspace(-1.0, 1.0, THETA_GRID)
    edge = np.zeros(THETA_GRID, dtype=bool)
    edge[[0, -1]] = True
    admissible, close = 0, True
    for _ in range(ROUNDS):
        shape = (SETTINGS, THETA_GRID)
        env = {}
        for q in others:
            mag = 10.0 ** rng.uniform(*LEAF_DECADES, SETTINGS)
            sign = np.where(rng.random(SETTINGS) < P_NEGATIVE, -1.0, 1.0)
            env[q] = np.broadcast_to((sign * mag)[:, None], shape)
        env[angle] = np.broadcast_to(theta[None, :], shape)
        with np.errstate(all="ignore"):
            f = np.broadcast_to(np.asarray(evaluate(parent.n, env), dtype=np.float64), shape)
            g = np.broadcast_to(np.asarray(evaluate(produced.n, env), dtype=np.float64), shape)
            ok = np.isfinite(f)
            use = (ok.sum(axis=1) >= MIN_THETA) & (ok & edge).any(axis=1)
            diff = np.where(ok, np.abs(g - f), 0.0)
            diff = np.where(ok & ~np.isfinite(g), np.inf, diff)
            top = np.where(ok, np.abs(f), 0.0).max(axis=1)
            held = diff.max(axis=1) <= rtol * top
        admissible += int(use.sum())
        close = close and bool(held[use].all())
        if admissible >= MIN_SETTINGS:
            break
    if admissible < MIN_SETTINGS:
        return "unverifiable"
    return "holds" if close else "misses"
