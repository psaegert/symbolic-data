"""How much of each release catalog srbf also runs in another benchmark (owner 2026-11-27: every compilation is kept
whole as published and every copy is fitted on its own; the overlap is measured and shown).

Per catalog, over the problems the release runs (count_release.py's rules):

* ``same_law_elsewhere``: problems whose law is also posed by another benchmark: the same function of its inputs, up
  to renaming and reordering the inputs (unused inputs aside), its constants included;
* ``identical_elsewhere``: of those, the problems that are identical there: the same law on the same input
  distributions and number of inputs (formula problems), or the same fitting and test rows (data problems);
* ``identical_within``: problems identical to another problem of the same catalog (copies inside one benchmark).

A law is fingerprinted by its exact values: the formula as SimpliPy reads it (its own tree: aliases, defined functions,
pi and e as names), evaluated in 80-digit arithmetic with its constants as written (mpmath) on a fixed set of points,
over every assignment of the points' coordinates to its inputs (up to 5 inputs; more in their order of first use), the
values compared on 40 significant digits. Two spellings of one law agree there to far more digits; two laws differ
wherever any term of either is visible, which is what float64 at 9 digits cannot promise for laws written with SI
constants as numbers: v/sqrt(1 - v^2/c^2) with c = 2.99792458e8 differs from v by 1e-18 of its value on [0.15, 0.85],
and exp(-E/(kB T)) with kB = 1.380649e-23 underflows to 0 for every E and T, so float64 merged such laws (fixed
2026-12-01). Two cases stay out of the probe points' reach: a term below 1e-40 of the value at every probe point, and a
formula undefined at all of them (sqrt(1 - 1/x^2) on [0.15, 0.85]). So formulas whose keys agree are one law only where
they also agree on each problem's own inputs, the scale at which its benchmark poses it: 8 rows of its declared
distributions at which its formula has a value (the first of 64 drawn), a data problem's fitting rows. There a term the
probe points cannot show (1/(exp(x) + exp(-x)) next to exp(-x) at x = E/(kB T) ~ 1e22) is visible. Where no such row
gives both formulas a value, the probe points decide, and a formula undefined at all of them is a law of its own. A data
problem's law is its stored ground truth (exact or reference); one without a formula has none. Written to
tags/overlap.json, for the site.

    overlap.py [--catalogs build/data-catalogs] [--out tools/catalog_build/tags/overlap.json]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_release  # noqa: E402  the release's catalog rules
import paths  # noqa: E402

K_POINTS = 6
MAX_PERMUTED = 5
_VAR = re.compile(r"\bv(\d+)\b")
_POINTS = np.random.default_rng(20261128).uniform(0.15, 0.85, (K_POINTS, 2048))     # column j: the j-th coordinate


EXACT_DPS = 80        # the working precision of a fingerprint (decimal digits)
KEY_DIGITS = 40       # the significant digits two laws' values are compared on


def _real(z: Any) -> Any:
    """A real value, or NaN where the operation leaves the reals (SimpliPy's real-valued operators give NaN there)."""
    import mpmath
    if isinstance(z, mpmath.mpc):
        return z.real if z.imag == 0 else mpmath.mpf("nan")
    return z


def _operators() -> dict[str, Any]:
    """SimpliPy 0.15's operators and defined functions in mpmath, with SimpliPy's real-valued semantics."""
    import mpmath as m
    nan = m.mpf("nan")

    def w(f):
        return lambda *a: _real(f(*a))

    def rootn(x, n):
        if n != m.floor(n) or n == 0:
            return nan
        k = int(n)
        if k < 0:
            return 1 / rootn(x, -k)
        if x < 0:
            return -m.root(-x, k) if k % 2 else nan
        return m.root(x, k)

    def bounded(f, lo, hi):
        return lambda x: f(x) if lo <= x <= hi else nan

    def either_nan(f):
        return lambda a, b: nan if m.isnan(a) or m.isnan(b) else f(a, b)

    return {
        "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b,
        "neg": lambda a: -a, "inv": lambda a: 1 / a, "abs": abs, "pow": w(m.power), "rootn": rootn,
        "sqrt": lambda x: m.sqrt(x) if x >= 0 else nan,
        "sin": m.sin, "cos": m.cos, "tan": m.tan, "asin": bounded(m.asin, -1, 1), "acos": bounded(m.acos, -1, 1),
        "atan": m.atan, "sinh": m.sinh, "cosh": m.cosh, "tanh": m.tanh, "asinh": m.asinh,
        "acosh": lambda x: m.acosh(x) if x >= 1 else nan, "atanh": lambda x: m.atanh(x) if -1 < x < 1 else nan,
        "exp": m.exp, "log": lambda x: m.log(x) if x > 0 else nan, "floor": m.floor, "ceil": m.ceil,
        "erf": m.erf, "erfc": m.erfc, "harmonic": w(m.harmonic),
        "max": either_nan(max), "min": either_nan(min), "mod": lambda a, b: a - b * m.floor(a / b),
        "atan2": m.atan2, "besselj": w(m.besselj), "bessely": w(m.bessely), "besseli": w(m.besseli),
        "besselk": w(m.besselk),
        "cot": lambda x: 1 / m.tan(x), "acot": lambda x: m.atan(1 / x), "sec": lambda x: 1 / m.cos(x),
        "csc": lambda x: 1 / m.sin(x), "asec": lambda x: _real(m.acos(1 / x)) if abs(x) >= 1 else nan,
        "acsc": lambda x: _real(m.asin(1 / x)) if abs(x) >= 1 else nan,
    }


@lru_cache(maxsize=1)
def _engine():
    from symbolic_data._evaluation import load_engine
    return load_engine(None)


def _exact(prepared: str, used: list[str]):
    """The formula as SimpliPy reads it (its tree, never simplified), as a function of ``used`` in mpmath at the
    working precision; its numbers are read from their decimal text."""
    import mpmath
    from symbolic_data._evaluation import _normalize_prepared
    from symbolic_data.token_ops import spell_square_roots, written_arity
    engine = _engine()
    arity = written_arity(engine)
    prefix = spell_square_roots(engine.read_infix(_normalize_prepared(prepared), mask_numbers=False), arity)
    ops = _operators()
    consts: list[Any] = []
    stack: list[str] = []
    with mpmath.workdps(EXACT_DPS):
        for token in reversed(prefix):
            if token in arity:
                if token not in ops:
                    raise ValueError(f"no exact operator for {token!r}")
                args = [stack.pop() for _ in range(arity[token])]
                stack.append(f"F[{token!r}]({', '.join(args)})")
            elif token in used:
                stack.append(f"a{used.index(token)}")
            elif token in ("np.pi", "np.e"):
                stack.append("PI" if token == "np.pi" else "E")
            else:
                consts.append(mpmath.mpf(token))
                stack.append(f"C[{len(consts) - 1}]")
    if len(stack) != 1:
        raise ValueError(f"not one expression: {prepared[:80]!r}")
    args = ", ".join(f"a{i}" for i in range(len(used)))
    return eval(f"lambda {args}: {stack[0]}", {"F": ops, "C": consts, "PI": mpmath.mp.pi, "E": mpmath.mp.e})  # noqa: S307


def _text(value: Any) -> str:
    import mpmath
    value = _real(value)
    if not mpmath.isfinite(value):
        return "nan"
    return mpmath.nstr(value, KEY_DIGITS, min_fixed=1, max_fixed=0) if value else "0"


@lru_cache(maxsize=1)
def _exact_points() -> list[list[Any]]:
    """The probe points as exact binary values (a double is exact in any precision)."""
    import mpmath
    return [[mpmath.mpf(float(v)) for v in row] for row in _POINTS]


class Fingerprint:
    """A formula's exact values at the probe points, per assignment of the points' coordinates to its inputs."""

    def __init__(self, prepared: str, order: list[str], function: Any, vectors: dict[tuple[int, ...], tuple[str, ...]]):
        self.prepared, self.order, self.function, self.vectors = prepared, order, function, vectors
        self.finite = any(v != "nan" for vec in vectors.values() for v in vec)
        text = ",".join(sorted(v for vec in vectors.values() for v in vec))
        self.key = hashlib.sha256(text.encode()).hexdigest()[:16]

    def value(self, args: list[Any]) -> str:
        import mpmath
        with mpmath.workdps(EXACT_DPS):
            try:
                return _text(self.function(*args))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                return "nan"


def fingerprint(prepared: str) -> Fingerprint | None:
    """The formula's fingerprint (see the module text); None when it cannot be evaluated."""
    order = list(dict.fromkeys(f"v{m}" for m in _VAR.findall(prepared)))
    if not order:
        return None
    try:
        f = _exact(prepared, order)
    except Exception:
        return None
    d = len(order)
    perms = itertools.permutations(range(d)) if d <= MAX_PERMUTED else [tuple(range(d))]
    points = _exact_points()
    out = Fingerprint(prepared, order, f, {})
    out.vectors = {perm: tuple(out.value([points[k][perm[i]] for i in range(d)]) for k in range(K_POINTS))
                   for perm in perms}
    return Fingerprint(prepared, order, f, out.vectors)


def law_key(prepared: str) -> str | None:
    """The fingerprint's key: equal for spellings of one law at the probe points (see the module text)."""
    found = fingerprint(prepared)
    return found.key if found else None


# ---------------------------------------------------------------- the same law where each problem is posed (2026-12-01)
K_RANGE = 8           # the points of each problem's own inputs a merge is checked on
K_DRAW = 64           # drawn to find them: the first K_RANGE at which the problem's own formula has a value


def _assignments(a: Fingerprint, b: Fingerprint) -> list[tuple[int, ...]]:
    """The assignments s of b's inputs under which b's probe values are a's (b's input i takes a's input s[i])."""
    identity = tuple(range(len(a.order)))
    return [perm for perm, vec in b.vectors.items() if vec == a.vectors.get(identity)]


def same_law(a: Fingerprint, b: Fingerprint, rows_a: list[list[Any]] | None, rows_b: list[list[Any]] | None) -> bool | None:
    """Whether a and b (equal keys) are one law where the problems are posed: on each one's own input rows (rows_x[k]
    holds x's inputs in x.order) the two agree under one assignment of the inputs, compared on KEY_DIGITS digits where
    both are finite. None where no row of either gives both a finite value (the probe points then decide)."""
    if len(a.order) != len(b.order):              # keys of several input counts meet only where all values are NaN
        return False
    for perm in _assignments(a, b):
        inverse = [perm.index(j) for j in range(len(perm))]
        checked, agree = 0, True
        for rows, first, second, to_second in ((rows_a, a, b, perm), (rows_b, b, a, inverse)):
            for row in rows or []:
                x, y = first.value(row), second.value([row[j] for j in to_second])
                if x == "nan" or y == "nan":
                    continue
                checked += 1
                if x != y:
                    agree = False
                    break
            if not agree:
                break
        if agree:
            return True if checked else None
    return False


def _rows_of(problem: dict[str, Any], fp: Fingerprint) -> list[list[Any]] | None:
    """K_RANGE rows of the problem's own inputs (its declared distributions; a data problem's fitting rows) at which its
    formula has a value, the first of K_DRAW, each as the exact values of ``fp.order``; None where there are none."""
    import mpmath
    try:
        x, keys = problem["rows"]()
        columns = [keys.index(v) for v in fp.order]
    except Exception:
        return None
    if x is None:
        return None
    rows = []
    for r in x[:K_DRAW]:
        row = [mpmath.mpf(float(r[c])) for c in columns]
        if fp.value(row) != "nan":
            rows.append(row)
            if len(rows) == K_RANGE:
                break
    return rows or None


def _spec(v: dict[str, Any]) -> str:
    keep = {k: v[k] for k in ("sample_range", "sample_type", "dist", "expr") if k in v}
    return json.dumps(keep, sort_keys=True)


def yaml_problems(path: Path, keep: set[str] | None) -> list[dict[str, Any]]:
    doc = paths.load_yaml(path)
    out = []
    for key, e in doc["expressions"].items():
        if keep is not None and str(key) not in keep:
            continue
        prepared = str(e.get("prepared") or "")
        used = list(dict.fromkeys(f"v{m}" for m in _VAR.findall(prepared)))
        inputs = e.get("inputs") or {}
        specs = sorted(_spec((e.get("vars") or {}).get(v) or {}) for v in used)
        tail = json.dumps({"inputs": inputs, "latent": e.get("latent"), "per_run": bool(e.get("per_run")),
                           "test": e.get("test")}, sort_keys=True, default=str)
        out.append({"id": str(key), "prepared": prepared,
                    "inputs": f"{len([k for k in (e.get('vars') or {}) if k != 'v0'])}|" + "|".join(specs) + tail,
                    "rows": _yaml_rows(e, f"{path.stem}:{key}")})
    return out


def _yaml_rows(entry: dict[str, Any], seed: str):
    """How to draw a formula entry's own input rows (its declared distributions, seeded by its identity)."""
    def draw():
        from symbolic_data.inputs import draw_rows
        variables = {k: v for k, v in (entry.get("vars") or {}).items() if k != "v0"}
        keys = sorted(variables, key=lambda k: int(k[1:]))
        rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
        return draw_rows(variables, entry, keys, K_DRAW, rng), keys
    return draw


def npz_problems(path: Path, engine) -> list[dict[str, Any]]:
    z = np.load(path)
    meta = json.loads(str(z["_meta"]))
    out = []
    for i, p in enumerate(meta["problems"]):
        prepared = None
        if p.get("expression") and p.get("gt_kind") in ("exact", "reference"):
            try:                                      # SimpliPy's own infix, which _lambdified reads back
                prepared = engine.prefix_to_infix(list(p["expression"]), realization=False)
            except Exception:
                prepared = None
            if prepared:
                prepared = re.sub(r"\bx(\d+)\b", lambda m: f"v{m.group(1)}", prepared)
        digest = hashlib.sha256()
        for part in ("x_support", "y_support", "x_validation", "y_validation"):     # the fitting and the test rows
            if f"p{i}__{part}" in z.files:
                a = np.round(np.asarray(z[f"p{i}__{part}"], dtype=np.float64), 10)
                digest.update(str(a.shape).encode() + a.tobytes())
        rows = digest.hexdigest()[:16]
        fit = np.asarray(z[f"p{i}__x_support"], dtype=np.float64) if f"p{i}__x_support" in z.files else None
        keys = [f"v{j + 1}" for j in range(fit.shape[1])] if fit is not None and fit.ndim == 2 else []
        out.append({"id": str(p.get("eq_id")), "prepared": prepared, "data": rows,
                    "rows": (lambda fit=fit, keys=keys: (fit if keys else None, keys))})
    return out


def assign_laws(prints: dict[str, Fingerprint | None], first: dict[str, dict[str, Any]]) -> tuple[dict[str, str], Counter]:
    """One law per fingerprint key, split where two formulas of one key differ on their problems' own inputs (``first``:
    each formula text's first problem); the law of every formula text and what the checks found."""
    by_key: dict[str, list[str]] = defaultdict(list)
    for text, fp in prints.items():
        if fp is not None:
            by_key[fp.key].append(text)
    law_of: dict[str, str] = {}
    check = Counter()
    for key, texts in by_key.items():
        reps: list[tuple[Fingerprint, list[list[Any]] | None]] = []
        for text in texts:
            fp = prints[text]
            rows = _rows_of(first[text], fp) if len(texts) > 1 else None
            for k, (rep, rep_rows) in enumerate(reps):
                verdict = same_law(fp, rep, rows, rep_rows)
                if verdict is None and not fp.finite:     # undefined at every probe point: no evidence of one law
                    verdict = False
                check["unverified" if verdict is None else "same" if verdict else "different"] += 1
                if verdict is not False:
                    law_of[text] = f"{key}#{k}"
                    break
            else:
                law_of[text] = f"{key}#{len(reps)}"
                reps.append((fp, rows))
        if len(reps) > 1:
            check["keys_split"] += 1
            check["laws_from_split_keys"] += len(reps)
    return law_of, check


def measure(symbolic_data: Path, data_build: Path) -> dict[str, Any]:
    from symbolic_data._evaluation import load_engine
    engine = load_engine(None)
    benchmark = {c: b["benchmark"] for b in json.loads((Path(__file__).resolve().parent / "tags/benchmarks.json").read_text())
                 for c in b["catalogs"]}
    frozen = {n: set(json.loads(paths.frozen_path(f).read_text())["ids"]) for n, f in count_release.FROZEN.items()}
    problems: dict[str, list[dict[str, Any]]] = {}
    from render_draws import release_catalogs
    prints: dict[str, Fingerprint | None] = {}
    first: dict[str, dict[str, Any]] = {}                  # each formula text's first problem (its rows are drawn once)
    for path in release_catalogs(symbolic_data, data_build):
        name = path.stem.replace(".v2", "")
        problems[name] = yaml_problems(path, frozen.get(name)) if path.suffix == ".yaml" else npz_problems(path, engine)
        for r in problems[name]:
            if r["prepared"] and r["prepared"] not in prints:
                prints[r["prepared"]] = fingerprint(r["prepared"])
                first[r["prepared"]] = r
    law_of, check = assign_laws(prints, first)
    for rows in problems.values():
        for r in rows:
            r["law"] = law_of.get(r["prepared"]) if r["prepared"] else None
            r["identical"] = (f"{r['law']}|{r['inputs']}" if r.get("inputs") is not None and r["law"]
                              else f"data|{r['data']}" if r.get("data") else None)
    by_law: dict[str, set[str]] = defaultdict(set)
    by_identical: dict[str, set[str]] = defaultdict(set)
    for name, rows in problems.items():
        for r in rows:
            if r["law"]:
                by_law[r["law"]].add(benchmark.get(name, name))
            if r["identical"]:
                by_identical[r["identical"]].add(benchmark.get(name, name))
    out = []
    for name, rows in sorted(problems.items()):
        mine = benchmark.get(name, name)
        same = [r for r in rows if r["law"] and by_law[r["law"]] - {mine}]
        ident = [r for r in rows if r["identical"] and by_identical[r["identical"]] - {mine}]
        within = Counter(r["identical"] for r in rows if r["identical"])
        others: Counter[str] = Counter()
        for r in same:
            others.update(by_law[r["law"]] - {mine})
        out.append({"catalog": name, "benchmark": mine, "problems": len(rows),
                    "with_law": sum(1 for r in rows if r["law"]),
                    "same_law_elsewhere": len(same), "identical_elsewhere": len(ident),
                    "identical_within": sum(n for n in within.values() if n > 1),
                    "shares_laws_with": dict(others.most_common())})
    total = sum(r["problems"] for r in out)
    return {"rule": __doc__.split("\n\n")[1].strip(), "merges_checked": dict(check),
            "totals": {"catalogs": len(out), "problems": total,
                       "same_law_elsewhere": sum(r["same_law_elsewhere"] for r in out),
                       "identical_elsewhere": sum(r["identical_elsewhere"] for r in out),
                       "identical_within": sum(r["identical_within"] for r in out)},
            "catalogs": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbolic-data", default=str(paths.REPO))
    ap.add_argument("--catalogs", default=str(paths.DATA_BUILD))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "tags/overlap.json"))
    a = ap.parse_args()
    report = measure(Path(a.symbolic_data), Path(a.catalogs))
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    t = report["totals"]
    print(f"{t['catalogs']} catalogs, {t['problems']:,} problems: same law in another benchmark {t['same_law_elsewhere']:,} "
          f"({t['same_law_elsewhere'] / t['problems']:.1%}), identical there {t['identical_elsewhere']:,} "
          f"({t['identical_elsewhere'] / t['problems']:.1%}), identical within their catalog {t['identical_within']:,} -> {a.out}")


if __name__ == "__main__":
    main()
