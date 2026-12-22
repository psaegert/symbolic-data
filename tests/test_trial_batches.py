"""Trial batches (``sampling.batch_trials``): drawing a problem's trials in chunks must select exactly what drawing
them one at a time selects, given the same draws.

The random numbers come in another order when trials are batched, so these tests key every draw by its index instead
of by the generator's order: the support size of trial t, the rows of box b (its own generator, seeded by b) and the
literals of box b. Both paths then see identical draws and must deliver identical problems after the same number of
trials. The source's chunk accounting (1, 4, 16, ... trials, never past ``max_trials``, resuming after a rejected
realization) is checked with a scripted catalog.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from simplipy import SimpliPyEngine
from simplipy.utils import codify

from symbolic_data import ProblemSource
from symbolic_data.errors import NoValidSampleFoundError
from symbolic_data.generative import GeneratedEntry, GenerativeCatalog, LampleChartonCatalog
from symbolic_data.recording import RecordingSpec

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "test" / "catalog_train.yaml"
BOXES = 4

# A support-size sequence that crosses the 32-row probe size, so chunks mix probe sizes.
SIZES = (40, 10, 10, 700, 31, 32, 5, 64, 1, 33, 512, 16, 2, 100)

# sha256 (first 16 hex digits) of the inputs and the expressions of 40 problems (8 of them placeholders) drawn by a
# source WITHOUT batch_trials on the test catalog, and the generator's next draw afterwards; captured on 991ee78, before
# trial batches existed, so what the default path draws is pinned through the source's trial loop. The values of y are
# not pinned: the last digits of acosh and asinh depend on the version of the C math library.
GOLDEN_SOURCE = ("dcf44945c17bc455", 0.9201762582872675)


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _catalog(engine: SimpliPyEngine) -> LampleChartonCatalog:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return LampleChartonCatalog(
        simplipy_engine=engine,
        sample_strategy={**cfg["sample_strategy"], "max_tries": BOXES},
        literal_prior=cfg["literal_prior"],
        variables=cfg["variables"],
        support_sampler_config=cfg["support_sampler"],
        typed_slots=cfg["typed_slots"],
        operator_weights=cfg["operator_weights"],
        allow_nan=False,
        simplify=True,
        decontaminate=False,
    )


class Keyed:
    """Draws keyed by index instead of by the generator's order.

    Trial t's support size is ``SIZES[t % len]``; box b's rows come from the sampler's own block drawer with a
    generator seeded by ``(seed, b)``; box b's literals are row b of a fixed table. Trials and boxes are counted in
    the order they are drawn, which is trial-then-box order in both paths as long as nothing drawn is discarded and
    then drawn again (true within one ``realize_trials`` call and for a source without rejections)."""

    def __init__(self, catalog: LampleChartonCatalog, seed: int, sizes=SIZES):
        self.sampler = catalog.support_sampler
        self.real = self.sampler.sample_box_batch
        self.sizes, self.seed = list(sizes), seed
        self.trials = 0
        self.boxes = 0
        self.last: list[int] = []
        self.table = np.random.default_rng([seed, 7]).normal(0.0, 3.0, size=(100_000, 8))

    def install(self, monkeypatch, catalog: LampleChartonCatalog) -> "Keyed":
        monkeypatch.setattr(self.sampler, "sample_n_support", self.n_support)
        monkeypatch.setattr(self.sampler, "sample_n_supports", self.n_supports)
        monkeypatch.setattr(self.sampler, "sample_box_batch", self.box_batch)
        monkeypatch.setattr(catalog, "literal_prior", self.literals)
        return self

    def n_support(self, rng=None) -> int:
        n = self.sizes[self.trials % len(self.sizes)]
        self.trials += 1
        return n

    def n_supports(self, n, rng=None) -> list[int]:
        return [self.n_support() for _ in range(n)]

    def box_batch(self, n_boxes, n_probe, n_total, rng=None, settings=None, law_columns=None):
        totals = np.broadcast_to(np.asarray(n_total, dtype=np.int64).reshape(-1), (n_boxes,))
        parts = [self.real(1, n_probe, int(totals[j]), np.random.default_rng([self.seed, self.boxes + j]),
                           settings=settings, law_columns=law_columns) for j in range(n_boxes)]
        assert all(p is not None for p in parts)
        self.last = list(range(self.boxes, self.boxes + n_boxes))
        self.boxes += n_boxes
        probes = np.concatenate([p[0] for p in parts], axis=0)
        return probes, (lambda j: parts[j][1](0)), (lambda j: parts[j][2](0))

    def literals(self, size=1, rng=None):
        n = int(np.prod(size))
        per_box = n // len(self.last)
        assert per_box * len(self.last) == n
        return np.concatenate([self.table[b, :per_box] for b in self.last])


def _entries(catalog: LampleChartonCatalog, n: int, seed: int):
    return list(catalog.iter_entries(np.random.default_rng(seed), size=n))


def _entry(catalog: LampleChartonCatalog, prefix: tuple[str, ...]) -> GeneratedEntry:
    """An entry for a given prefix skeleton without fitted constants."""
    code = codify(catalog.simplipy_engine.prefix_to_infix(list(prefix), realization=True), catalog.variables)
    return GeneratedEntry(skeleton=prefix, code=code, constants=[], variables=list(catalog.variables))


def _sequential(catalog, entry, n_points, rng, trials, **kwargs):
    for t in range(trials):
        try:
            return catalog.realize(entry, n_points, rng, **kwargs), t + 1
        except NoValidSampleFoundError:
            continue
    return None, trials


def _same(a, b) -> None:
    assert (a is None) == (b is None)
    if a is None:
        return
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.y, b.y)
    assert a.constants == b.constants
    assert a.expression == b.expression


@pytest.mark.parametrize("n_points", [None, 20, 300])
def test_batched_trials_select_the_sequential_box(engine, monkeypatch, n_points) -> None:
    """Same keyed draws -> the same accepted box after the same number of trials, for random entries of the test
    catalog (many domain-restricted), with support sizes from the prior (mixed probe sizes) or fixed."""
    catalog = _catalog(engine)
    accepted = used_more_than_one = 0
    for i, entry in enumerate(_entries(catalog, 60, seed=11)):
        results = []
        for batched in (False, True):
            with monkeypatch.context() as m:
                Keyed(catalog, seed=1000 + i).install(m, catalog)
                rng = np.random.default_rng(5)
                if batched:
                    results.append(catalog.realize_trials(entry, n_points, rng, trials=24))
                else:
                    results.append(_sequential(catalog, entry, n_points, rng, 24))
        (seq, seq_used), (bat, bat_used) = results
        assert seq_used == bat_used, (entry.skeleton, seq_used, bat_used)
        _same(seq, bat)
        accepted += seq is not None
        used_more_than_one += seq_used > 1
    # the comparison is only informative if both outcomes occur, and later trials are reached
    assert 0 < accepted < 60 or used_more_than_one > 0
    assert used_more_than_one > 0


def test_batched_trials_with_recorded_settings_match(engine, monkeypatch) -> None:
    """Recorded settings, including setting columns the law does not read (rounded only in the accepted box)."""
    catalog = _catalog(engine)
    spec = RecordingSpec.parse({"p_rounded": 0.5, "p_significant": 0.6, "digits": [2, 8],
                                "relative_step": [1e-6, 1e-1], "p_setting": 0.9})
    deferred_seen = 0
    for i, entry in enumerate(_entries(catalog, 40, seed=12)):
        plan = spec.draw(len(entry.variables), np.random.default_rng([3, i]))
        settings = plan.settings(range(len(entry.variables)))
        if not settings:
            continue
        in_law = {k for k, name in enumerate(entry.variables) if name in set(entry.skeleton)}
        deferred_seen += any(c not in in_law for c in settings)
        results = []
        for batched in (False, True):
            with monkeypatch.context() as m:
                Keyed(catalog, seed=2000 + i).install(m, catalog)
                rng = np.random.default_rng(6)
                if batched:
                    results.append(catalog.realize_trials(entry, None, rng, trials=24, x_settings=settings))
                else:
                    results.append(_sequential(catalog, entry, None, rng, 24, x_settings=settings))
        (seq, seq_used), (bat, bat_used) = results
        assert seq_used == bat_used
        _same(seq, bat)
    assert deferred_seen > 0


@pytest.mark.parametrize("prefix, valid", [(("sinh", "2"), True), (("acos", "2"), False)])
def test_a_constant_law_is_decided_per_trial_by_its_first_box(engine, monkeypatch, prefix, valid) -> None:
    """A law without x: one value decides; a finite one is accepted in trial 1, a non-finite one uses every trial."""
    catalog = _catalog(engine)
    entry = _entry(catalog, prefix)
    results = []
    for batched in (False, True):
        with monkeypatch.context() as m:
            Keyed(catalog, seed=3).install(m, catalog)
            rng = np.random.default_rng(7)
            results.append(catalog.realize_trials(entry, None, rng, trials=8) if batched
                           else _sequential(catalog, entry, None, rng, 8))
    (seq, seq_used), (bat, bat_used) = results
    assert seq_used == bat_used == (1 if valid else 8)
    assert (seq is not None) == valid
    _same(seq, bat)


def test_a_never_valid_law_uses_every_trial_and_no_more(engine, monkeypatch) -> None:
    """A law that is invalid everywhere: the batched call uses exactly ``trials`` trials and draws no box beyond them;
    the source then consumes exactly ``max_trials`` (1 + 4 + 16 + 64 + 15) and yields a placeholder."""
    catalog = _catalog(engine)
    entry = _entry(catalog, ("acos", "+", "2", "abs", "x1"))       # acos(2 + |x1|): NaN everywhere
    with monkeypatch.context() as m:
        keyed = Keyed(catalog, seed=4).install(m, catalog)
        realized, used = catalog.realize_trials(entry, None, np.random.default_rng(8), trials=37)
        assert realized is None and used == 37
        assert keyed.trials == 37 and keyed.boxes == 37 * BOXES
    with monkeypatch.context() as m:
        keyed = Keyed(catalog, seed=4).install(m, catalog)
        source = ProblemSource({"catalog": catalog, "sampling": {"n_support": "prior", "n_validation": 0,
                                                                 "max_trials": 100, "batch_trials": True}},
                               rng=np.random.default_rng(9))
        problem = source._realize_problem(catalog, entry, None, 0, None, source._get_rng())
        assert problem.is_placeholder and problem.placeholder_reason == "max_trials_exhausted"
        assert keyed.trials == 100 and keyed.boxes == 100 * BOXES


def test_the_source_delivers_the_same_problems_batched_or_not(engine, monkeypatch) -> None:
    """Whole problems through the source (noise and recording on): with keyed draws, the batched source and the
    per-trial source deliver identical problems, placeholders included."""
    catalog = _catalog(engine)
    sampling = {"n_support": "prior", "n_validation": 0, "max_trials": 30,
                "noise": {"p_clean": 0.3, "level": [1.0e-4, 0.3],
                          "structure": {"weights": {"homoscedastic": 0.5, "proportional": 0.5},
                                        "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5],
                                        "random_log_sd": [0.25, 1.0], "p_composed": 0.0},
                          "shape": {"weights": {"gaussian": 1.0}, "student_t_df": [1.5, 30.0],
                                    "skew_normal_alpha": [2.0, 10.0], "asymmetric_laplace_kappa": [0.3333, 3.0]},
                          "outliers": {"p_instance": 0.1, "rate": [0.01, 0.2], "magnitude": [1.0, 10.0]},
                          "addition": "once_rounded"},
                "recording": {"p_rounded": 0.5, "p_significant": 0.6, "digits": [2, 8],
                              "relative_step": [1e-6, 1e-1], "p_setting": 0.5}}
    placeholders = 0
    for i, entry in enumerate(_entries(catalog, 40, seed=15)):
        problems = []
        for batched in (False, True):
            with monkeypatch.context() as m:
                Keyed(catalog, seed=5000 + i).install(m, catalog)
                source = ProblemSource({"catalog": catalog, "sampling": {**sampling, "batch_trials": batched}},
                                       rng=np.random.default_rng([10, i]))
                problems.append(source._realize_problem(catalog, entry, None, 0, None, source._get_rng()))
        a, b = problems
        assert a.is_placeholder == b.is_placeholder
        placeholders += a.is_placeholder
        if not a.is_placeholder:
            for name in ("x_support", "y_support", "y_support_noisy", "x_support_noisy"):
                left, right = getattr(a, name), getattr(b, name)
                assert (left is None) == (right is None)
                if left is not None:
                    np.testing.assert_array_equal(left, right)
            assert a.constants == b.constants
    assert 0 < placeholders < 40


class Scripted(GenerativeCatalog):
    """A catalog whose ``realize_trials`` answers from a script and records the trials asked for."""

    def __init__(self, script):
        self.script = list(script)
        self.asked: list[int] = []

    def sample_skeleton(self, new=False, decontaminate=True, rng=None):
        raise NotImplementedError

    def iter_entries(self, rng=None, *, method=None, size=None):
        raise NotImplementedError

    def realize(self, entry, n_points, rng, *, engine=None, layout="random", **kwargs):
        raise NotImplementedError

    def realize_trials(self, entry, n_points, rng, *, trials, engine=None, layout="random", **kwargs):
        self.asked.append(trials)
        found, used = self.script.pop(0) if self.script else (False, trials)
        assert used <= trials
        return (SimpleNamespace(tag=len(self.asked)) if found else None), used


def _source(max_trials=100) -> ProblemSource:
    return ProblemSource({"catalog": {"name": "placeholder-unused"}, "sampling": {
        "n_support": 8, "n_validation": 0, "max_trials": max_trials, "batch_trials": True}},
        rng=np.random.default_rng(0))


def _realizations(source, catalog):
    return source._realizations(catalog, None, 8, 0, 8, None, source._get_rng(), {}, False)


def test_chunks_grow_by_four_and_stop_at_max_trials() -> None:
    catalog = Scripted([])
    assert list(_realizations(_source(), catalog)) == []
    assert catalog.asked == [1, 4, 16, 64, 15]
    catalog = Scripted([])
    assert list(_realizations(_source(max_trials=3), catalog)) == []
    assert catalog.asked == [1, 2]


def test_a_rejected_realization_resumes_after_its_trial() -> None:
    """Trial 1 fails; trial 3 (the second of the 4-trial chunk) realizes and the caller rejects it. The next chunk
    starts at trial 4 with 97 trials left: 16, 64, then the last 17, so exactly 100 trials are used."""
    catalog = Scripted([(False, 1), (True, 2)])
    gen = _realizations(_source(), catalog)
    realized, test = next(gen)
    assert realized.tag == 2 and test is None
    assert list(gen) == []
    assert catalog.asked == [1, 4, 16, 64, 17]
    assert 1 + 2 + 16 + 64 + 17 == 100


def test_without_batch_trials_the_source_stream_is_unchanged(engine) -> None:
    catalog = _catalog(engine)
    rng = np.random.default_rng(20261215)
    source = ProblemSource({"catalog": catalog, "sampling": {"n_support": "prior", "n_validation": 0,
                                                             "max_trials": 10}}, rng=rng)
    h = hashlib.sha256()
    it = iter(source)
    for _ in range(40):
        p = next(it)
        h.update(b"P" if p.is_placeholder else p.x_support.tobytes() + " ".join(p.expression).encode())
    assert (h.hexdigest()[:16], rng.random()) == GOLDEN_SOURCE
