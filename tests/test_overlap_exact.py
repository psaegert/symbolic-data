"""The overlap measurement tells laws apart by their expressions, not by float64 values that underflow or saturate
(tools/catalog_build/overlap.py, fixed 2026-12-01): SI constants written as numbers hide whole terms at the probe points
in float64; 80-digit arithmetic shows them, and a merge is checked on each problem's own inputs."""
import importlib.util
import sys
from pathlib import Path

import mpmath
import numpy as np

BUILD = Path(__file__).resolve().parents[1] / "tools" / "catalog_build"


def _module(name):
    sys.path.insert(0, str(BUILD))
    spec = importlib.util.spec_from_file_location(name, BUILD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ov = _module("overlap")
C = "2.99792458e8"
KB = "1.380649e-23"


def _float64_equal(a: str, b: str, names: list[str]) -> bool:
    """Whether the two formulas give the same float64 values at the probe points (the old fingerprint's view)."""
    import formula_gate
    cols = [ov._POINTS[:, j] for j in range(len(names))]
    with np.errstate(all="ignore"):
        ya = np.broadcast_to(formula_gate.simplipy_function(a, names)(*cols), (ov.K_POINTS,))
        yb = np.broadcast_to(formula_gate.simplipy_function(b, names)(*cols), (ov.K_POINTS,))
    return bool(np.array_equal(np.round(ya, 6), np.round(yb, 6)))


def _rows(order, ranges, seed, n=8):
    rng = np.random.default_rng(seed)
    return [[mpmath.mpf(float(rng.uniform(*ranges[v]))) for v in order] for _ in range(n)]


def test_relativistic_momentum_is_not_m_times_v():
    momentum, relativistic = "v1*v2", f"v1*v2/sqrt(1 - v2**2/{C}**2)"
    assert _float64_equal(momentum, relativistic, ["v1", "v2"])           # what merged them before
    assert ov.law_key(momentum) != ov.law_key(relativistic)
    # spellings of one law still meet: the factors' order, the power, c squared written out
    assert ov.law_key(relativistic) == ov.law_key(f"v2*v1*(1 - v2^2/{C}^2)**(-1/2)") \
        == ov.law_key("v2*v1/sqrt(1 - v2**2/89875517873681764)")


def test_boltzmann_factors_are_told_apart():
    one, other = f"v1*exp(-v2*v3/({KB}*v4))", f"v1*exp(-9.80665*v2*v3/({KB}*v4))"
    assert _float64_equal(one, other, ["v1", "v2", "v3", "v4"])           # both underflow to 0 in float64
    assert ov.law_key(one) != ov.law_key(other)


def test_a_merge_is_checked_on_each_problems_own_inputs():
    """n0 exp(-x) and n0/(exp(x) + exp(-x)) at x = mu B/(kB T) differ by exp(-2x): at the probe points x ~ 1e22 and no
    precision shows it, at the inputs the benchmark poses (T ~ 300 K, mu B ~ 1e-23 J) it is plain."""
    a = ov.fingerprint(f"v1*exp(-v2*v3/({KB}*v4))")
    b = ov.fingerprint(f"v1/(exp(v2*v3/({KB}*v4)) + exp(-v2*v3/({KB}*v4)))")
    assert a.key == b.key
    physical = {"v1": (0.1, 2.0), "v2": (1e-23, 5e-23), "v3": (0.1, 2.0), "v4": (100.0, 400.0)}
    assert ov.same_law(a, b, _rows(a.order, physical, 0), _rows(b.order, physical, 1)) is False
    # one law under a renaming of its inputs stays one law on any inputs
    c, d = ov.fingerprint("v1*v2 + sin(v1)"), ov.fingerprint("sin(v2) + v2*v1")
    assert c.key == d.key
    assert ov.same_law(c, d, _rows(c.order, {"v1": (0, 1), "v2": (2, 3)}, 2), _rows(d.order, {"v1": (5, 6), "v2": (0, 1)}, 3))
    # rows where neither formula is finite cannot decide: the probe points do
    e, f = ov.fingerprint("sqrt(v1) + v2"), ov.fingerprint("v2 + v1**(1/2)")
    assert ov.same_law(e, f, _rows(e.order, {"v1": (-2, -1), "v2": (0, 1)}, 4), None) is None


def test_formulas_undefined_at_the_probe_points_meet_only_where_they_agree():
    """sqrt(1 - 1/x^2) has no value on [0.15, 0.85]: such formulas all shared one float64 key. Each is now a law of
    its own unless the two agree on the problems' own inputs."""
    rng = np.random.default_rng(5)
    posed = {"rows": lambda: (rng.uniform(1.5, 3.0, size=(64, 1)), ["v1"])}
    nowhere = {"rows": lambda: (None, [])}
    texts = {"1/sqrt(1 - 1/v1**2)": posed, "(1 - v1**(-2))**(-1/2)": posed,
             "v1**2/sqrt(1 - 1/v1**2)": posed, "sqrt(1 - pi**2/v1**2)": nowhere}
    prints = {t: ov.fingerprint(t) for t in texts}
    assert len({fp.key for fp in prints.values()}) == 1 and not any(fp.finite for fp in prints.values())
    law, _ = ov.assign_laws(prints, texts)
    assert law["1/sqrt(1 - 1/v1**2)"] == law["(1 - v1**(-2))**(-1/2)"]
    assert len({law[t] for t in texts}) == 3
