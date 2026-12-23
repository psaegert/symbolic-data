"""Correctly rounded y (symbolic_data.exact_eval) and its use by the noise step and the source."""
import json
import os
import signal
import subprocess
import sys
import threading
from fractions import Fraction

import numpy as np
import pytest
import yaml

from symbolic_data import exact_eval as E


def _cr(tokens, variables, X, row_seconds=None):
    X = np.asarray(X, dtype=np.float64)
    node = E.parse(tokens, variables)
    return E.correctly_rounded(node, X, np.zeros(X.shape[0]), row_seconds)


def _reference(tokens, variables, X):
    """An independent value: mpmath at 300 bits, rounded once."""
    import mpmath as mp
    node = E.parse(tokens, variables)
    if E._OPS is None:
        E._OPS = E._mp_ops()
    out = []
    with mp.workprec(300):
        for row in np.asarray(X, dtype=np.float64).tolist():
            try:
                out.append(E._to_f64(E._mp_value(node, row)))
            except (E._Undefined, ValueError, ZeroDivisionError):
                out.append(float("nan"))
    return np.array(out)


def test_literals_are_exact_or_their_parsed_double():
    assert E._literal("3") == Fraction(3) and E._literal("3/2") == Fraction(3, 2)
    assert E._literal("pi") == E._literal("np.pi") == "pi" and E._literal("np.e") == "e"
    assert E._literal("0.1") == 0.1 and isinstance(E._literal("0.1"), float)
    with pytest.raises(E.Unsupported):
        E.parse(["+", "x1", "<constant>"], ["x1"])
    with pytest.raises(E.Unsupported):
        E.parse(["+", "x1"], ["x1"])
    assert E.substitute(["*", "<constant>", "x1"], [0.1]) == ["*", "0.1", "x1"]


@pytest.mark.parametrize("token, numerator, denominator", [("1/6.8239", "1", "6.8239"), ("-2.5/3", "-2.5", "3"), ("1.5/1e-05", "1.5", "1e-05")])
def test_a_fraction_with_a_decimal_is_the_quotient_of_its_two_numbers(token, numerator, denominator):
    X = np.random.default_rng(3).uniform(0.5, 2, (2000, 1))
    for law in ("* {} * x1 tanh x1", "sin + {} * x1 tanh x1", "pow * x1 tanh x1 / {} 1e6"):
        y, stats = _cr(law.format(token).split(), ["x1"], X)
        written_out, _ = _cr(law.format(f"/ {numerator} {denominator}").split(), ["x1"], X)
        assert np.array_equal(y, written_out) and np.array_equal(y[:200], _reference(law.format(token).split(), ["x1"], X[:200]))
        assert stats.kept_float == 0
    # rounding the quotient to a double first gives another y at some inputs (2 in 100 for 1/6.8239, whose double is very close)
    rounded, exact = (_cr(["*", literal, "*", "x1", "tanh", "x1"], ["x1"], X)[0] for literal in (repr(float(numerator) / float(denominator)), token))
    assert (rounded != exact).any()


@pytest.mark.parametrize("token", ["1/0", "1.5/0", "1/0.0", "1/x2", "1/2/3.5", "1/", "/2.5"])
def test_other_tokens_with_a_slash_are_refused(token):
    with pytest.raises(E.Unsupported):
        E.parse(["*", "x1", token], ["x1"])


def test_a_cancellation_float64_gets_wrong():
    # (x + 1) - x at x = 1e17: float64 rounds x + 1 to x and returns 0; the real value is 1
    y, stats = _cr(["-", "+", "x1", "1", "x1"], ["x1"], [[1e17], [3.0]])
    assert y.tolist() == [1.0, 1.0] and stats.kept_float == 0
    # 1/3 as a fraction is the real third, not the double 0.333...: 3 * (1/3) is exactly 1
    y, _ = _cr(["*", "x1", "1/3"], ["x1"], [[3.0]])
    assert y.tolist() == [1.0]


def test_a_large_trigonometric_argument():
    y, _ = _cr(["sin", "x1"], ["x1"], [[1e22]])
    assert y[0] == -0.8522008497671888      # sin(1e22) = -0.85220084976718880177...


def test_a_zero_keeps_the_sign_of_the_real_value():
    # exp(-exp(exp(3))) is positive and far below the smallest double: +0.0; its negation -0.0
    y, _ = _cr(["exp", "neg", "exp", "exp", "x1"], ["x1"], [[3.0]])
    assert y[0] == 0.0 and not np.signbit(y[0])
    y, _ = _cr(["neg", "exp", "neg", "exp", "exp", "x1"], ["x1"], [[3.0]])
    assert y[0] == 0.0 and np.signbit(y[0])
    # an exact cancellation has no sign: +0.0, as IEEE round-to-nearest gives
    y, _ = _cr(["-", "x1", "x1"], ["x1"], [[3.0]])
    assert y[0] == 0.0 and not np.signbit(y[0])


def test_a_nested_exponential_keeps_its_float():
    # exp(exp(20)) has a binary exponent near 7e8: any further function of it would need ln 2 (or pi) to that many
    # bits, in integer operations no time limit interrupts. The reference stops at 2**MAG_LIMIT.
    node = E.parse(["exp", "exp", "x1"], ["x1"])
    y, stats = E.correctly_rounded(node, np.array([[20.0], [1.0]]), np.array([np.inf, 7.0]))
    assert y[0] == np.inf and stats.reasons == {"magnitude": 1}
    assert y[1] == 15.154262241479264       # e**e = 15.15426224147926418976...


OPERATOR_LAWS = [
    (["+", "x1", "x2"], (-3, 3)), (["-", "x1", "x2"], (-3, 3)), (["*", "x1", "x2"], (-3, 3)),
    (["/", "x1", "x2"], (0.1, 3)), (["inv", "x1"], (0.1, 3)), (["neg", "x1"], (-3, 3)), (["abs", "x1"], (-3, 3)),
    (["pow", "x1", "3"], (-3, 3)), (["pow", "x1", "-2"], (0.1, 3)), (["pow", "x1", "3/2"], (0.1, 3)),
    (["pow", "x1", "x2"], (0.1, 3)), (["pow", "x1", "0.7"], (0.1, 3)),
    (["rootn", "x1", "2"], (0.1, 3)), (["rootn", "x1", "3"], (-3, 3)), (["rootn", "x1", "5"], (-3, 3)),
    (["rootn", "x1", "-3"], (0.1, 3)),
    (["sin", "x1"], (-20, 20)), (["cos", "x1"], (-20, 20)), (["tan", "x1"], (-1.5, 1.5)),
    (["asin", "x1"], (-0.99, 0.99)), (["acos", "x1"], (-0.99, 0.99)), (["atan", "x1"], (-5, 5)),
    (["sinh", "x1"], (-5, 5)), (["cosh", "x1"], (-5, 5)), (["tanh", "x1"], (-5, 5)),
    (["asinh", "x1"], (-5, 5)), (["acosh", "x1"], (1.01, 5)), (["atanh", "x1"], (-0.99, 0.99)),
    (["exp", "x1"], (-5, 5)), (["log", "x1"], (0.01, 5)),
    (["atan2", "x1", "x2"], (-3, 3)), (["max", "x1", "x2"], (-3, 3)), (["min", "x1", "x2"], (-3, 3)),
    (["floor", "*", "3", "x1"], (-3, 3)), (["ceil", "*", "3", "x1"], (-3, 3)), (["mod", "x1", "x2"], (0.5, 3)),
    (["erf", "x1"], (-2, 2)), (["besselj", "1", "x1"], (0.1, 5)),
    (["*", "pi", "pow", "x1", "2"], (-3, 3)), (["exp", "*", "np.e", "x1"], (-1, 1)),
    (["-", "sin", "x1", "x1"], (-0.01, 0.01)),        # cancellation near 0
]


@pytest.mark.parametrize("tokens,box", OPERATOR_LAWS, ids=[" ".join(t) for t, _ in OPERATOR_LAWS])
def test_every_row_equals_an_independent_reference(tokens, box):
    rng = np.random.default_rng(len(tokens) * 1000 + int(box[1] * 10))
    X = rng.uniform(box[0], box[1], (300, 2))
    y, stats = _cr(tokens, ["x1", "x2"], X)
    ref = _reference(tokens, ["x1", "x2"], X)
    finite = np.isfinite(ref)
    assert np.array_equal(y[finite], ref[finite])
    assert stats.kept_float == int((~finite).sum())


def test_most_rows_are_settled_without_the_reference():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 3.0, (400, 3))
    _, stats = _cr(["+", "*", "x1", "exp", "x2", "/", "sin", "x3", "x1"], ["x1", "x2", "x3"], X)
    assert stats.interval > 300 and stats.interval + stats.reference == 400


def test_a_row_without_a_real_value_keeps_its_float():
    node = E.parse(["log", "x1"], ["x1"])
    X = np.array([[2.0], [-1.0]])
    y, stats = E.correctly_rounded(node, X, np.array([0.5, 7.0]))
    assert y[1] == 7.0 and stats.kept_float == 1 and stats.reasons == {"no_real_value": 1}


def test_the_time_limit_keeps_the_float_value(monkeypatch):
    """A row that runs past its limit keeps its float value, and a row that does not takes the correct one. The clock
    decides which rows run past it, except for one whose evaluation never ends: that one is always kept."""
    assert E._row_limit_available()
    node = E.parse(["erf", "x1"], ["x1"])           # always evaluated by the reference
    X, floats = np.array([[0.3], [0.7], [0.5]]), np.array([5.0, 6.0, 7.0])
    exact, _ = E.correctly_rounded(node, X, floats)
    reference = E.reference

    def evaluate(node, x):
        v = reference(node, x)
        while x == [0.7]:
            reference(node, x)
        return v
    monkeypatch.setattr(E, "reference", evaluate)
    y, stats = E.correctly_rounded(node, X, floats, row_seconds=1e-3)
    kept = y == floats                              # erf is below 1, so a kept value cannot be a correct one
    assert kept[1] and (y[~kept] == exact[~kept]).all()
    assert (stats.kept_float, stats.reference) == (kept.sum(), (~kept).sum())
    assert stats.reasons == {"timeout": kept.sum()}


def test_an_alarm_after_a_rows_end_stops_nothing(monkeypatch):
    """The time limit can run out between the end of a row's evaluation and the call that stops the timer. That alarm
    changes no row: neither one with a value nor one that ended with an error."""
    node = E.parse(["erf", "x1"], ["x1"])
    X, floats = np.array([[0.3], [0.7], [0.5]]), np.array([5.0, 6.0, 7.0])
    exact, _ = E.correctly_rounded(node, X, floats)
    reference, set_timer, late = E.reference, signal.setitimer, []

    def evaluate(node, x):
        if x == [0.7]:
            raise OverflowError
        return reference(node, x)

    def stop_late(which, seconds):
        if seconds == 0.0:
            late.append(which)
            signal.raise_signal(signal.SIGALRM)
        return set_timer(which, seconds)
    monkeypatch.setattr(E, "reference", evaluate)
    monkeypatch.setattr(signal, "setitimer", stop_late)
    y, stats = E.correctly_rounded(node, X, floats, row_seconds=600.0)
    assert len(late) == 3 and y.tolist() == [exact[0], 6.0, exact[2]]
    assert (stats.reference, stats.kept_float, stats.reasons) == (2, 1, {"overflowerror": 1})


def test_outside_the_main_thread_rows_run_without_a_time_limit():
    out = {}

    def run():
        out["y"], out["stats"] = _cr(["erf", "x1"], ["x1"], [[0.5]], row_seconds=1e-6)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert out["stats"].reference == 1 and out["y"][0] == 0.5204998778130465
    assert out["stats"].row_limit_active is False


def test_the_stats_say_whether_the_time_limit_was_in_force():
    assert _cr(["erf", "x1"], ["x1"], [[0.5]], row_seconds=5.0)[1].row_limit_active is True
    assert _cr(["erf", "x1"], ["x1"], [[0.5]], row_seconds=None)[1].row_limit_active is False


@pytest.mark.parametrize("missing", ["setitimer", "getitimer", "ITIMER_REAL", "SIGALRM"])
def test_without_an_interval_timer_rows_run_without_a_time_limit(monkeypatch, missing):
    """Windows has no interval timer (no setitimer, getitimer, ITIMER_REAL or SIGALRM)."""
    monkeypatch.delattr(signal, missing)
    y, stats = _cr(["erf", "x1"], ["x1"], [[0.5]], row_seconds=1e-6)
    assert stats.reference == 1 and y[0] == 0.5204998778130465
    assert stats.row_limit_active is False


def test_under_another_interval_timer_rows_run_without_a_time_limit():
    fired = []
    old = signal.signal(signal.SIGALRM, lambda signum, frame: fired.append(signum))
    signal.setitimer(signal.ITIMER_REAL, 600.0)
    try:
        y, stats = _cr(["erf", "x1"], ["x1"], [[0.5]], row_seconds=1e-6)
        remaining = signal.getitimer(signal.ITIMER_REAL)[0]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)
    assert stats.reference == 1 and y[0] == 0.5204998778130465
    assert stats.row_limit_active is False
    assert 0.0 < remaining <= 600.0 and not fired       # the other timer was left alone


def test_the_spec_parses_and_refuses_unknown_keys():
    assert E.ExactYSpec.parse(True) == E.ExactYSpec()
    assert E.ExactYSpec.parse({"noise_below": 0.0, "row_seconds": None}) == E.ExactYSpec(0.0, None)
    for bad in ({"noise": 1e-12}, {"noise_below": -1.0}, {"row_seconds": 0}, 3):
        with pytest.raises(ValueError):
            E.ExactYSpec.parse(bad)


def test_the_evaluator_records_and_keeps_floats_of_an_unreadable_law():
    exact, record = E.ExactYSpec().evaluator(["*", "<constant>", "x1"], [0.5], ["x1"])
    X = np.array([[1.0], [3.0]])
    assert exact(X, np.array([0.5, 1.5])).tolist() == [0.5, 1.5]
    assert record["calls"] == 1 and record["rows"] == 2
    exact, record = E.ExactYSpec().evaluator(["*", "<other>", "x1"], [], ["x1"])
    assert exact(X, np.array([1.0, 2.0])).tolist() == [1.0, 2.0] and "unsupported" in record


# --------------------------------------------------------------------------------------------- the noise step

OUTLIERS_OFF = {"p_instance": 0.0, "rate": {"name": "beta", "a": 1.0, "b": 9.0},
                "magnitude": {"name": "lognormal", "median": 5.0, "sigma": 1.4}, "scale": "neighbour",
                "sign": {"mixed": 0.5, "up": 0.25, "down": 0.25}, "min_count": 1}


def _spec(p_clean, level):
    from symbolic_data.noise import NoiseSpec
    return NoiseSpec.parse(_raw(p_clean, level))


def _raw(p_clean, level):
    return {
        "p_clean": p_clean, "level": level,
        "structure": {"weights": {"homoscedastic": 1.0}, "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5],
                      "random_log_sd": [0.25, 1.0], "p_composed": 0.0},
        "shape": {"weights": {"gaussian": 1.0}, "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0],
                  "asymmetric_laplace_kappa": [0.3333, 3.0]},
        "outliers": OUTLIERS_OFF,
    }


def _data():
    rng = np.random.default_rng(3)
    xs, xv = rng.uniform(1, 2, (30, 2)), rng.uniform(1, 2, (10, 2))
    law = lambda x: x[:, 0] * 3.0 + x[:, 1]     # noqa: E731
    return xs, xv, law(xs).reshape(-1, 1), law(xv).reshape(-1, 1)


SHIFT = 2.0 ** -20     # a stand-in "exact" value, far enough from float64's to see where it went


def _shifted(x, y):
    return np.asarray(y) + SHIFT


@pytest.mark.parametrize("p_clean,level,expect", [
    (1.0, [1e-2, 1e-2], "clean"), (0.0, [1e-14, 1e-14], "small"), (0.0, [1e-2, 1e-2], "float")])
def test_the_noise_step_uses_the_exact_y_where_it_matters(p_clean, level, expect):
    from symbolic_data.noise import apply_noise_full
    xs, xv, ys, yv = _data()
    spec = _spec(p_clean, level)
    r0, r1 = np.random.default_rng(9), np.random.default_rng(9)
    base = apply_noise_full(spec, ys, yv, r0, x_support=xs, x_validation=xv)
    res = apply_noise_full(spec, ys, yv, r1, x_support=xs, x_validation=xv, exact=_shifted, exact_below=1e-12)
    assert r0.random() == r1.random()                      # no random number consumed or skipped
    assert res.draw["type"] == base.draw["type"]
    if expect == "float":
        assert res.y_true_support is None
        assert np.array_equal(res.y_support_noisy, base.y_support_noisy)
        return
    assert np.array_equal(res.y_true_support, ys + SHIFT) and np.array_equal(res.y_true_validation, yv + SHIFT)
    assert res.x_true_support is None
    if expect == "clean":
        assert np.array_equal(res.y_support_noisy, ys + SHIFT)
    else:   # noise of ~1e-14 drawn around the shifted value, not around float64's
        assert np.allclose(res.y_support_noisy - base.y_support_noisy, SHIFT, rtol=1e-3, atol=0)


def test_without_the_callable_the_noise_step_is_unchanged():
    from symbolic_data.noise import apply_noise_full
    xs, xv, ys, yv = _data()
    spec = _spec(0.5, [1e-14, 1e-2])
    for seed in range(6):
        a = apply_noise_full(spec, ys, yv, np.random.default_rng(seed), x_support=xs, x_validation=xv)
        b = apply_noise_full(spec, ys, yv, np.random.default_rng(seed), x_support=xs, x_validation=xv,
                             exact=None, exact_below=1.0)
        assert np.array_equal(a.y_support_noisy, b.y_support_noisy) and b.y_true_support is None


def test_a_legacy_spec_refuses_the_exact_y():
    from symbolic_data.noise import NoiseSpec, apply_noise_full
    xs, xv, ys, yv = _data()
    legacy = NoiseSpec.parse({"p_clean": 0.5, "types": {"additive": 1.0}, "level": [1e-3, 1e-2],
                              "outliers": OUTLIERS_OFF})
    with pytest.raises(ValueError):
        apply_noise_full(legacy, ys, yv, np.random.default_rng(0), x_support=xs, x_validation=xv, exact=_shifted)


# --------------------------------------------------------------------------------------------- the source

def _source(sampling):
    from symbolic_data import ProblemSource
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml"),
                              encoding="utf-8"))
    cfg["type"] = "lample_charton"
    return ProblemSource({"catalog": cfg, "sampling": {"n_support": 24, "n_validation": 8, **sampling}},
                         rng=np.random.default_rng(11))


def test_the_source_stores_the_correctly_rounded_clean_y():
    noise = _raw(1.0, [1e-3, 1e-2])
    off, on = _source({"noise": noise}), _source({"noise": noise, "exact_y": {"row_seconds": None}})
    checked = 0
    for p, q, _ in zip(off, on, range(12)):
        if p.is_placeholder:
            continue
        assert np.array_equal(p.x_support, q.x_support)
        rec = q.meta["exact_y"]
        assert rec["calls"] == 1 and rec["rows"] == 32 and rec["kept_float"] == 0
        assert rec["row_limit_active"] is False         # row_seconds: null
        tokens = list(q.skeleton)
        if "<constant>" in tokens:
            tokens = E.substitute(tokens, q.constants)
        X = np.concatenate([q.x_support, q.x_validation])
        want, _ = E.correctly_rounded(E.parse(tokens, q.variables), X, np.zeros(X.shape[0]))
        got = np.concatenate([q.y_support, q.y_validation]).reshape(-1)
        assert np.array_equal(got, want) and np.array_equal(q.y_support_noisy, q.y_support)
        # float64's y is close: the change is in the last bits
        old = np.concatenate([p.y_support, p.y_validation]).reshape(-1)
        assert np.allclose(got, old, rtol=1e-9, atol=0)
        checked += 1
    assert checked >= 5


def test_the_record_says_whether_the_time_limit_was_in_force():
    source = _source({"noise": _raw(1.0, [1e-3, 1e-2]), "exact_y": True})     # row_seconds 5.0, main thread
    problem = next(p for p in source if not p.is_placeholder)
    assert problem.meta["exact_y"]["row_limit_active"] is True


def test_the_source_refuses_the_exact_y_without_a_structure_spec():
    with pytest.raises(ValueError):
        _source({"noise": 0.0, "exact_y": True})
    with pytest.raises(ValueError):
        _source({"noise": _raw(1.0, [1e-3, 1e-2]), "exact_y": {"noise": 1e-12}})


def test_mpmath_runs_on_gmpy2():
    # gmpy2 is a dependency: the reference is about 2.5x faster on it (values do not depend on it, see below)
    import mpmath.libmp
    assert mpmath.libmp.BACKEND == "gmpy"


BACKEND_LAWS = OPERATOR_LAWS + [
    (["besselj", "3", "x1"], (0.1, 30)), (["bessely", "1", "x1"], (0.1, 30)), (["besseli", "2", "x1"], (0.1, 30)),
    (["besselk", "1", "x1"], (0.1, 30)), (["besselk", "1/3", "*", "x1", "x2"], (0.1, 20)),
    (["erfc", "x1"], (-3, 9)), (["harmonic", "*", "3", "x1"], (0.1, 9)),
    (["-", "exp", "x1", "+", "1", "x1"], (-1e-4, 1e-4)),     # cancellation: most rows go to the reference
]

_BACKEND_SCRIPT = """
import json, sys
import numpy as np
from symbolic_data import exact_eval as E
import mpmath.libmp
out = {"backend": mpmath.libmp.BACKEND, "laws": []}
for tokens, lo, hi, seed in json.loads(sys.stdin.read()):
    X = np.random.default_rng(seed).uniform(lo, hi, (40, 2))
    y, stats = E.correctly_rounded(E.parse(tokens, ["x1", "x2"]), X, np.zeros(40), None)
    out["laws"].append({"bits": y.view(np.uint64).tolist(), "reference": stats.reference, "kept": stats.kept_float})
print(json.dumps(out))
"""


def _run_backend(laws, nogmpy):
    env = {k: v for k, v in os.environ.items() if k != "MPMATH_NOGMPY"}
    if nogmpy:
        env["MPMATH_NOGMPY"] = "1"
    done = subprocess.run([sys.executable, "-c", _BACKEND_SCRIPT], input=json.dumps(laws), capture_output=True,
                          text=True, env=env, check=True, timeout=600)
    return json.loads(done.stdout)


def test_the_values_do_not_depend_on_the_mpmath_backend():
    laws = [[tokens, box[0], box[1], k] for k, (tokens, box) in enumerate(BACKEND_LAWS)]
    gmp, python = _run_backend(laws, nogmpy=False), _run_backend(laws, nogmpy=True)
    assert gmp["backend"] == "gmpy" and python["backend"] == "python"
    # nine laws are reference-only (Bessel, erf, erfc, harmonic): 360 rows, so the reference itself is exercised
    assert sum(law["reference"] for law in python["laws"]) >= 300
    for (tokens, *_), a, b in zip(laws, gmp["laws"], python["laws"]):
        assert a == b, " ".join(tokens)
