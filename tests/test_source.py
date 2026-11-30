"""Stage-c tests for the SET/FIXED-mode ProblemSource (catalog -> Problems)."""
from pathlib import Path

import numpy as np

from symbolic_data.numeric import STORAGE_DTYPE
import pytest

from symbolic_data import Problem, ProblemSource

# Curated catalogs are HF artifacts (not bundled); load them by LOCAL PATH from the repo's
# assets/ source-of-truth copies so the suite is hermetic (no network).
NGUYEN = str(Path(__file__).resolve().parent.parent / "assets" / "catalogs" / "nguyen.yaml")


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _source(engine, **sampling):
    return ProblemSource({"catalog": NGUYEN, "sampling": sampling}, simplipy_engine=engine)


def test_set_mode_iterates_catalog_into_problems(engine):
    src = _source(engine, n_support=8, n_validation=4, method="iterate", noise=0.0)
    assert src.mode == "set" and src.size_hint() == 12
    problems = list(src)
    assert len(problems) == 12
    eq_ids = set()
    for p in problems:
        assert isinstance(p, Problem) and not p.is_placeholder
        nv = len(p.variables)
        assert p.x_support.shape == (8, nv) and p.y_support.shape == (8, 1)
        assert p.x_validation.shape == (4, nv) and p.y_validation.shape == (4, 1)
        assert p.is_finite() and p.expression and p.n_variables_used >= 1
        assert p.x_support.dtype == STORAGE_DTYPE
        eq_ids.add(p.eq_id)
    assert len(eq_ids) == 12  # all distinct nguyen equations


def test_problems_per_expression_multiplies(engine):
    src = _source(engine, n_support=6, n_validation=2, problems_per_expression=3)
    assert src.size_hint() == 36
    assert len(list(src)) == 36


def test_noise_zero_means_noisy_equals_clean(engine):
    p = next(iter(_source(engine, n_support=6, n_validation=2, noise=0.0)))
    assert np.array_equal(p.y_support, p.y_support_noisy)


def test_noise_positive_perturbs_targets(engine):
    p = next(iter(_source(engine, n_support=12, n_validation=4, noise=0.1)))
    assert not np.array_equal(p.y_support, p.y_support_noisy)
    assert p.x_support.shape[0] == 12  # X is never noised; just check shape


def test_random_without_replacement_covers_all_once(engine):
    src = _source(engine, n_support=6, n_validation=2, method="random_without_replacement")
    eq_ids = [p.eq_id for p in src]
    assert len(eq_ids) == 12 and len(set(eq_ids)) == 12


def test_filter_max_complexity_drops_complex_problems(engine):
    base = list(_source(engine, n_support=6, n_validation=2))
    src = ProblemSource(
        {"catalog": NGUYEN, "sampling": {"n_support": 6, "n_validation": 2},
         "holdouts": [{"filter": {"max_complexity": 5}}]},
        simplipy_engine=engine,
    )
    kept = list(src)
    assert all(p.complexity is None or p.complexity <= 5 for p in kept)
    assert len(kept) < len(base)  # nguyen has higher-complexity entries that get filtered


def test_exclude_holdout_decontaminates(engine):
    # Self-exclusion: excluding `nguyen` from a nguyen source drops every problem (all the
    # normalized expression prefixes match), proving decontamination is wired through.
    src = ProblemSource(
        {"catalog": NGUYEN, "sampling": {"n_support": 6, "n_validation": 2},
         "holdouts": [{"exclude": NGUYEN}]},
        simplipy_engine=engine,
    )
    assert list(src) == []


def test_to_catalog_frozen_roundtrip(engine, tmp_path):
    from symbolic_data import load_catalog
    src = _source(engine, n_support=6, n_validation=2)
    cat = src.to_catalog(name="nguyen-frozen")
    assert cat.frozen and cat.problems is not None and len(cat.problems) == 12

    path = cat.save(tmp_path / "frozen")          # frozen -> self-contained .npz
    assert path.suffix == ".npz"

    reloaded = load_catalog(str(path))            # local .npz -> from_npz -> frozen catalog
    assert reloaded.frozen and len(reloaded.problems) == 12

    out = list(ProblemSource({"catalog": str(path)}))   # frozen catalog -> iterate realized Problems
    assert len(out) == 12
    for a, b in zip(cat.problems, out):
        assert a.eq_id == b.eq_id and a.expression == b.expression
        assert np.array_equal(a.x_support, b.x_support) and np.array_equal(a.y_support, b.y_support)
        assert np.array_equal(a.y_support_noisy, b.y_support_noisy)


def test_materialize_freezes_a_reproducible_source(engine):
    # materialize() -> a FIXED source that re-iterates byte-identical Problems (the no-seed
    # reproducibility mechanism).
    frozen = _source(engine, n_support=6, n_validation=2).materialize()
    assert frozen.mode == "fixed"
    run1 = list(frozen)
    run2 = list(frozen)
    assert len(run1) == 12 and len(run2) == 12
    for a, b in zip(run1, run2):
        assert a.eq_id == b.eq_id and np.array_equal(a.x_support, b.x_support)
        assert np.array_equal(a.y_support, b.y_support)


def test_fixed_mode_roundtrips_inline_problems(engine):
    problems = list(_source(engine, n_support=6, n_validation=2))[:3]
    fixed = ProblemSource({"problems": [p.to_dict() for p in problems]})
    assert fixed.mode == "fixed" and fixed.size_hint() == 3
    out = list(fixed)
    assert len(out) == 3 and out[0].eq_id == problems[0].eq_id
    assert np.array_equal(out[0].x_support, problems[0].x_support)


def _lample_charton_cfg():
    """The lample_charton generative-catalog config: the test skeleton params + a ``type`` discriminator."""
    import os
    import yaml
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    cfg["type"] = "lample_charton"
    return cfg


def test_generate_mode_produces_problems():
    # A generative catalog (catalog: {type: lample_charton, ...}) drawn `size` times.
    # a seeded Generator: an entropy stream can draw only placeholders now and then
    src = ProblemSource({"catalog": _lample_charton_cfg(), "sampling": {"size": 6, "n_support": 16, "noise": 0.0}},
                        rng=np.random.default_rng(0))
    assert src.mode == "generate" and src.size_hint() == 6
    problems = list(src)
    assert len(problems) == 6  # one problem (or placeholder) per generated skeleton
    real = [p for p in problems if not p.is_placeholder]
    assert real, "expected at least some non-placeholder generated problems"
    for p in real:
        assert p.eq_id is None and p.expression and p.is_finite()
        assert p.x_support.ndim == 2 and p.x_support.shape[0] >= 1


def test_generate_mode_streams_unbounded_without_size():
    # No `size` -> an UNBOUNDED streaming generative source (size_hint None); take a few via islice
    # (the training-time generation mode flash-ansr consumes).
    from itertools import islice
    src = ProblemSource({"catalog": _lample_charton_cfg(), "sampling": {"n_support": 16, "noise": 0.0}},
                        rng=np.random.default_rng(0))
    assert src.mode == "generate" and src.size_hint() is None
    problems = list(islice(iter(src), 4))
    assert len(problems) == 4
    assert any(not p.is_placeholder for p in problems)


def test_generate_is_fully_generator_threaded_no_global_random():
    # COMPLETENESS: the source's injected Generator must fully control generate output. We run twice
    # with the SAME injected Generator but DIFFERENT global np.random state; if ANY code path still
    # touched global np.random, the two runs would diverge. Byte-identical => no leak + reproducible.
    cfg = _lample_charton_cfg()

    def run(global_seed):
        np.random.seed(global_seed)  # perturb global state to prove it's irrelevant
        src = ProblemSource({"catalog": cfg, "sampling": {"size": 5, "n_support": 16, "noise": 0.05}},
                            rng=np.random.default_rng(123))
        return list(src)

    a, b = run(0), run(999)
    assert len(a) == len(b) == 5
    for pa, pb in zip(a, b):
        assert pa.skeleton == pb.skeleton and pa.expression == pb.expression
        assert np.array_equal(pa.x_support, pb.x_support)
        assert np.array_equal(pa.y_support, pb.y_support)
        assert np.array_equal(pa.y_support_noisy, pb.y_support_noisy)


def test_threaded_skeleton_sampler_preserves_operator_weights(engine):
    # DISTRIBUTIONAL sanity: high-weight binary ops (+,-,*,/ weight 10) dominate low-weight ones
    # (mult2/div2 weight 1) -- proves rng.choice(p=weights) still threads the configured weights.
    from collections import Counter
    from symbolic_data.generative import LampleChartonCatalog
    cfg = _lample_charton_cfg()
    cfg.pop("type", None)
    catalog = LampleChartonCatalog.from_config(cfg)
    sampler = catalog.skeleton_sampler
    rng = np.random.default_rng(0)
    counts: Counter = Counter()
    for _ in range(3000):
        for tok in sampler.sample(6, rng=rng):
            if tok in catalog.simplipy_engine.operator_arity:
                counts[tok] += 1
    # "+" (weight 10) should appear many times more than "mult2" (weight 1); generous band for noise.
    assert counts["+"] > 5 * max(1, counts.get("mult2", 0))


def test_generate_n_support_prior_draws_from_catalog_prior(engine):
    # n_support: prior (generative) -> per-sample support size drawn from the catalog's own
    # n_support_prior (test config: uniform 16-512); ALL rows are support, no validation split.
    src = ProblemSource({"catalog": _lample_charton_cfg(),
                         "sampling": {"size": 4, "n_support": "prior", "n_validation": 0, "noise": 0.0}})
    assert src.max_n_support == 512   # configured_max_n_support from the n_support_prior
    problems = [p for p in src if not p.is_placeholder]
    assert problems
    for p in problems:
        n = p.x_support.shape[0]
        assert 16 <= n <= 512
        assert p.x_validation.shape[0] == 0 and p.y_validation.shape[0] == 0   # no validation split
        assert p.y_support.shape[0] == n


def test_n_support_prior_requires_n_validation_zero():
    with pytest.raises(ValueError, match="n_validation"):
        ProblemSource({"catalog": {"type": "lample_charton"}, "sampling": {"n_support": "prior", "n_validation": 4}})


def test_n_support_prior_rejects_declarative_catalog(engine):
    # prior mode needs a generative catalog (it draws from a support prior); a declarative one has none.
    src = ProblemSource({"catalog": NGUYEN, "sampling": {"n_support": "prior", "n_validation": 0}}, simplipy_engine=engine)
    with pytest.raises(ValueError, match="generative catalog"):
        list(src)


def test_problemsource_exposes_its_catalog(engine):
    from symbolic_data import GenerativeCatalog, ProblemCatalog
    dsrc = ProblemSource({"catalog": NGUYEN, "sampling": {"n_support": 6}}, simplipy_engine=engine)
    assert isinstance(dsrc.catalog, ProblemCatalog)
    gsrc = ProblemSource({"catalog": _lample_charton_cfg(), "sampling": {"size": 1}})
    assert isinstance(gsrc.catalog, GenerativeCatalog)
    assert gsrc.catalog is gsrc.catalog   # cached single instance (shareable)


def test_problemsource_accepts_loaded_generative_catalog_instance(engine):
    # A PRE-LOADED generative catalog passed as an INSTANCE (the saved fixed-validation-pool pattern):
    # ProblemSource is in generate mode and an unbounded stream samples ONLY the catalog's existing
    # fixed skeletons (new=False), not freshly generated ones.
    from itertools import islice
    from symbolic_data.generative import LampleChartonCatalog
    cfg = _lample_charton_cfg()
    cfg.pop("type", None)
    cat = LampleChartonCatalog.from_config(cfg)
    cat.create(4, rng=np.random.default_rng(0))
    fixed = set(cat.skeletons)
    src = ProblemSource({"catalog": cat, "sampling": {"n_support": "prior", "n_validation": 0, "noise": 0.0}},
                        rng=np.random.default_rng(1))
    assert src.mode == "generate" and src.catalog is cat
    problems = [p for p in islice(iter(src), 12) if not p.is_placeholder]
    assert problems and all(tuple(p.skeleton) in fixed for p in problems)
