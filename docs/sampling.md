# Sampling data

The core of `symbolic-data` is turning a **catalog** of expressions into concrete `(X, y)`
regression problems, in a way that is independent of any particular model. There are two levels:
a level-1 `Catalog` (what to sample) and a level-2 `ProblemSource` (how to sample it). Both produce
the one central unit, a [`Problem`](#problem).

> **Migration note (0.4.0+).** The old `SkeletonPool` class and the `iter_samples` / `Sample` seam
> were removed. On-the-fly skeleton generation is now `LampleChartonCatalog` (a `GenerativeCatalog`);
> drive it through a `ProblemSource`, which yields `Problem`s.

## Catalog (level 1)

A `Catalog` supplies *expressions* and their *intrinsic* per-variable sampling. It owns no usage
policy (draw counts, noise, holdouts — those are the `ProblemSource`'s job). There are two kinds.

### Declarative: `ProblemCatalog`

A versioned, reusable collection of expression templates, loaded by reference:

```python
from symbolic_data import load_catalog

nguyen = load_catalog("nguyen")        # resolve "nguyen" via the HF manifest (cached after first use)
len(nguyen)                            # 12
list(nguyen)[0]                        # a CatalogEntry: id, raw, prepared, n_variables, variables, meta
"Nguyen-5" in nguyen                   # True
entry = nguyen["Nguyen-5"]
```

A `load_catalog(ref)` reference is a **local path**, a **`name[@version]`** (resolved from the
official Hugging Face manifest), or **`repo_id:name[@version]`** (a third-party manifest). On disk a
declarative catalog is a single yaml with a `metadata` block and an `expressions` block:

```yaml
metadata:
  name: nguyen
  version: 1
  description: Nguyen symbolic-regression suite (Uy et al. 2011), 12 equations.
  sampling_defaults: {n_points: 20, method: random, noise: 0.0}
  conventions: {sampling: "vars use the `fastsrb` distribution (sample_range/sample_type)."}
expressions:
  Nguyen-5:
    raw: sin(x1 ** 2) * cos(x1) - 1
    prepared: sin(v1 ** 2) * cos(v1) - 1     # normalized form the simplipy engine consumes
    n_variables: 1
    vars:
      v1: {name: x1, sample_range: [-1.0, 1.0], sample_type: [uni, pos]}
      v0: {name: y}
```

Each variable's `sample_range` / `sample_type` drive the `fastsrb` distribution (see
[Registries](registries.md)): `sample_type` is `[base, sign]` where `base` is `uni` / `log` / `int`
and `sign` is `pos` / `neg` / `pos_neg`.

### Generative: `LampleChartonCatalog`

An *on-the-fly* catalog that grows random unary-binary operator trees (the Lample-Charton recipe)
rather than holding a fixed set. It is the public counterpart to a declarative catalog: a
`ProblemSource` samples from it identically.

```python
from symbolic_data import LampleChartonCatalog, build_catalog

# Build from a config (a `type: lample_charton` spec): a simplipy engine, a sample strategy, a
# literal prior, the variable names, and a support-sampler config.
catalog = LampleChartonCatalog.from_config("recipe.yaml")

# ...or resolve any catalog ref to a Catalog (declarative OR generative) in one call:
catalog = build_catalog("lample-charton-v24")     # the published open training recipe
```

A `type:` generative spec carrying inline `skeletons:` is **frozen** (a fixed skeleton set — e.g. a
held-out validation set distributed as one self-contained yaml); without it, the catalog is **open**
and generates fresh skeletons indefinitely. The published `lample-charton-v24` catalog is the open
training recipe; `lample-charton-v24-bench` is its unsimplified twin for benchmarking (a benchmark
corpus must not sit at the simplifier's own fixed point).

## ProblemSource (level 2)

A `ProblemSource` applies the *usage policy* a catalog omits, turning it into `Problem`s. The **mode
is inferred** from the config: a `catalog:` ref (a name / path / mapping / `Catalog` instance) ->
`set` or `generate`; inline `problems:` -> `fixed`. An open generative ref streams (`generate`); a
declarative or frozen ref iterates a fixed set (`set`).

```python
from symbolic_data import ProblemSource

source = ProblemSource({
    "catalog": "feynman",
    "sampling": {
        "n_support": 100,        # support points per problem
        "n_validation": 100,     # held-out validation points (default: equal to n_support)
        "noise": 0.0,            # additive Gaussian on y, scaled by noise * std(y); a mapping: see noise.md
        "problems_per_expression": 1,
        "method": "iterate",     # iterate | random_without_replacement | random_with_replacement
                                 #   (generative default: "procedural")
        "layout": "random",      # X-point layout: "random" (i.i.d.) or "grid"
    },
})

for problem in source:
    if problem.is_placeholder:
        continue
    problem.x_support, problem.y_support, problem.expression   # ready to fit / tokenize
```

### Generating fresh expressions

For a generative catalog, `sampling.size` caps how many expressions to draw (omit it for an
unbounded stream), and `n_support: prior` draws the per-sample support size from the catalog's own
support prior (the training-time pattern — variable support sizes). `n_support: prior` requires
`n_validation: 0` (all realized rows are support; there is no validation split).

```python
train = ProblemSource({
    "catalog": "lample-charton-v24",
    "sampling": {"n_support": "prior", "n_validation": 0, "size": 1000},
})
```

### Length

A generative catalog redraws a fresh skeleton whose simplified form has more than `sample_strategy.max_length` tokens.
A consumer that writes skeletons in a format of its own, such as a model with a vocabulary and a longest sequence,
knows better which of them it can use: the length there can be shorter or longer than the stored one. It can give the
catalog a test of its own:

```python
def fits(skeleton: tuple[str, ...]) -> bool:
    return my_encoded_length(skeleton) <= my_longest_sequence

source.catalog.length_test = fits
```

- The function gets the tokens of each fresh, simplified skeleton as a tuple and returns True for one to keep and
  False for one to redraw (numpy's bool counts). Any other answer, such as the `None` of a function without a
  `return`, raises `TypeError`.
- A skeleton it refuses is redrawn as one over `max_length` is, before the holdout check and before any data are
  drawn. A draw of the derivation prior that is to be a network stays one.
- It is asked once, about the skeleton as drawn. A consumer that changes the formula later, by a change of units for
  example, has to check the length of the result itself.
- It must not draw random numbers: its answer has to depend on the skeleton alone, or a seed no longer fixes the
  draws.
- Set it inside each worker process. It is an attribute of the catalog, so it is pickled with it, and a lambda or a
  function defined inside another one cannot be pickled.
- `max_length` is tested first and limits what the function is asked about. Set it well above the longest stored form
  that can still fit, or formulas that would fit are lost unseen. It saves the time of the function and of what
  follows, not the memory of the simplification, which has run by then.
- `catalog.length_redrawn` counts the redraws by cause: `longer than max_length simplified` and `refused by the length
  test`. The derivation prior counts them in `derivation_redrawn` too. A source whose function refuses every skeleton
  draws without end; look at `length_redrawn` first when no problem comes.
- Stored skeletons (a frozen catalog's) are not tested, and a catalog of fixed problems (`ProblemCatalog`) raises
  `TypeError` when it is given a function. The two parts of `LampleChartonCatalog.split` keep the function, as they
  keep `max_length`. It is not part of the config, and `save` leaves it out.
- Without a function (the default) every draw is as before.

### Correctly rounded y (`exact_y`)

In 64-bit arithmetic every operation of a law rounds, so a float64 y carries the pattern of its evaluation in
its last bits: a cancellation can leave it hundreds of units in the last place (ulps) away from the real value,
and which bits are wrong depends on how the law was written. A measured value of a real quantity has no such pattern.
`sampling.exact_y` replaces the clean y by the double nearest to the law's real value at the drawn x:

```yaml
sampling:
  noise: {...}            # a structure x shape noise spec (noise.md); required
  exact_y:
    noise_below: 1.0e-12  # noisy problems whose y levels are all below this also get the correct base
    row_seconds: 5.0      # time limit per row for the high-precision reference (null: none)
```

`exact_y: true` takes these defaults. Absent (the default), y is float64's value and nothing changes.

- **Which problems:** clean draws, and noisy draws whose y noise levels (and noise floor) are all below
  `noise_below`, relative to the scale. There the noise is drawn around the correct value. Above it, float64's
  evaluation error is far below the noise and y stays as it is. No random number is consumed, so x, the noise
  draws and the RNG stream are those of the same source without the key.
- **How:** an interval evaluation in extended precision (`np.longdouble`) bounds each row's real value. A row is
  settled when both ends of the bound round to the same double. Rows it cannot settle, and laws with erf, erfc,
  harmonic or Bessel functions, are evaluated with `mpmath` at rising precision until two consecutive precisions
  round to the same double. That second step is not a proof: a cancellation deeper than both precisions would
  fool it. Integers, fractions (`3/2`), `pi` and `e` are exact. A decimal literal is the double it parses to,
  which is the value the law was drawn and evaluated with. A fraction with a decimal in it (`1/6.8239`) is the
  quotient of its two numbers.
- **What is kept:** a row whose reference does not settle in time, has no real value, overflows, or passes through
  an intermediate of magnitude 2^65536 or more (`magnitude`; a nested exponential, where the next function would
  need its constants to millions of bits) keeps its float64 value. `Problem.meta["exact_y"]` records per problem
  how many rows came from each step (`interval`, `reference`, `kept_float`), how many changed (`changed`), the time
  spent, the reasons for kept rows, and whether the time limit was in force (`row_limit_active`).
- **The time limit** (`row_seconds`) uses an interval timer (`SIGALRM`). It is in force only where
  `signal.setitimer` exists (not on Windows), in the main thread, and when no other interval timer runs. Elsewhere
  (worker threads, under another timer, on Windows), or with `row_seconds: null`, a slow row runs to completion and
  `row_limit_active` is false.
- **Where:** generative catalogs only, without a separate test block, with a structure x shape noise spec. The
  stored `y_support` / `y_validation` are the correct values, and so is the observation of a clean draw.
- **Cost:** most rows are settled by the interval pass (well under a millisecond per problem). The rest go to
  `mpmath`, at roughly a millisecond per row. mpmath runs on `gmpy2` (a dependency), about 2.5x faster than its
  pure-Python arithmetic; the values are the same on both (a test checks this).

### Trials drawn together (`batch_trials`)

A generated problem is realized in up to `max_trials` trials (default 100). Each trial draws a support size and
`max_tries` boxes of x (a sample strategy key) with their literals, and the first box whose rows are all valid is
accepted. A law with a narrow domain can take many trials, and one that is invalid everywhere takes all of them before
it becomes a placeholder. Each trial is a separate round of small draws and evaluations.

```yaml
sampling:
  batch_trials: true      # default false
```

- **What it does:** the trials are drawn in chunks of 1, 4, 16, 64, ... trials, never past `max_trials`
  (`GenerativeCatalog.realize_trials`).
  - Within a chunk, the support sizes come first. Then, for each run of trials with the same probe size, every box
    is drawn in one call, every box's literals in one draw, and every box's first rows are evaluated in one pass.
  - The first valid box in trial-then-box order is accepted, as one trial at a time would accept it. Draws after it
    are discarded.
  - If the source then rejects the realization (an overflow in the noise or the recording), the next chunk starts
    at the trial after the accepted one.
- **What stays the same:** the distribution of the problems. Trials and boxes are drawn independently, and the same
  box is selected from the same draws (a test keys every draw by its index and compares both paths). The random
  numbers come in another order, so a given seed yields other problems than without the key.
- **Absent (the default):** one trial at a time, and the stream of a seed is unchanged.
- **Where:** generative catalogs without a separate test block. A catalog whose x sampler cannot draw boxes in blocks
  (transforms, `require_unique`, a dependent `sampler` prior), `allow_nan`, or support oversampling falls back to one
  trial per call inside the chunk.

### Reproducibility: materialize / freeze

A `ProblemSource` samples with process entropy by default. To pin exact data, sample once and
**freeze** — re-iterating the frozen artifact yields byte-identical `Problem`s:

```python
fixed = source.materialize(n=1000)            # -> a FIXED-mode ProblemSource (re-iterable, identical)
catalog = source.to_catalog(name="my_val")    # -> a FROZEN ProblemCatalog
catalog.save("data/my_val.npz")               # share it; load_catalog reads it back
```

`ProblemCatalog.from_npz(path, indices=[...])` loads only the listed problems of a saved `.npz`, in that order, and
reads only their arrays, so each process can hold its own share of a large file.

`size_hint()` reports the finite problem count when known (`None` for an unbounded stream);
`max_n_support` reports the upper bound on a sampled support size (for buffer pre-allocation).

## Problem

A `Problem` is one model-agnostic symbolic-regression problem. It is produced by *every* source
(curated sets, on-the-fly generation, inline/materialized data); there is no dict-vs-dataclass split.

| field | meaning |
|---|---|
| `skeleton` | the ground-truth skeleton tokens (prefix), constants as placeholders |
| `expression` | GT tokens with constants substituted, variables renamed `x1..`; a catalog formula as written (see below) |
| `constants` | the realized constant literals |
| `variables` / `n_variables_used` | pool variable names (X column order) / count used in the skeleton |
| `complexity` | token length of the substituted expression |
| `x_support`, `y_support` | the support set (`float64`; a frozen `.npz` catalog that records no `storage_dtype` keeps the `float32` it was stored at, see `ProblemCatalog.storage_dtype`) |
| `x_validation`, `y_validation` | the held-out validation set |
| `y_support_noisy`, `y_validation_noisy` | noised targets (identical copies when `noise` is 0) |
| `noise` | the realized noise applied (provenance) |
| `x_support_noisy`, `y_err_support`, `x_err_support`, `outlier_mask_support` (and their `_validation` twins) | observed inputs, error bars and outlier marks under a noise mapping ([Noise model](noise.md)); `None` otherwise |
| `eq_id` | catalog id, when set-sourced (`None` for generated) |
| `meta` | source-specific provenance (units, moniker, source, ...) |
| `is_placeholder`, `placeholder_reason` | set when the source could not fill a slot |

Conventions baked in:

- Noise is on the **target `y`** (measurement noise), and on the inputs only under a noise spec's `x`
  block ([Noise model](noise.md)): then `x_*_noisy` holds the observed inputs and `x_*` the clean
  ones. Both the clean `y_*` (for ground-truth evaluation, e.g. FVU) and `y_*_noisy` (what a model
  fits) are kept; when the noise spec is null/zero, `y_*_noisy` is the same array.
- A catalog formula's **ground truth is kept as written**: `expression` and `constants` are the
  formula as the catalog writes it, read but not simplified. A square root stays `sqrt` when the
  SimpliPy engine's config defines it (its `defined_functions:` section, SimpliPy 0.15), and is
  written `rootn(u, 2)` for an engine that does not define it. The engine evaluates a defined
  function as its definition, so the targets, the `skeleton` (the engine's canonical form) and
  `meta["prepared_normalized"]` are the same with either engine. A written `sqrt` has no root
  index, so `constants` holds no `2` for it and `complexity` counts one token less per root.
  Generation for training (skeleton pools, the training holdout, the SymPy simplification) writes
  the generating vocabulary whatever the engine defines.
- The **placeholder protocol** lets a source yield a marked, empty `Problem` (`is_placeholder=True`,
  with a `placeholder_reason`) instead of silently skipping when it cannot produce a valid problem
  for a slot, so row-accounting / resume / indexing stay aligned and the failure is recorded
  honestly downstream. A placeholder for a generated entry carries that entry's `skeleton`, so a
  consumer can count failures by skeleton or operator; a catalog entry's placeholder carries its
  `eq_id`. Filter them out with `if problem.is_placeholder: continue`.
- `Problem.is_finite()` is the validity gate: `True` iff every non-empty clean `X`/`y` array is
  all-finite.

`mask_unused_variable_columns(...)` is available to zero the `X` columns for variables absent from a
skeleton, when a consumer needs a fixed-width input. The model-coupling parts (tokenization, prompt
serialization, evaluation bookkeeping) stay with the consumer, which wraps each `Problem` in its own
record.
