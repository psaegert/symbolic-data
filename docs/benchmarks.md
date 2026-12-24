# Benchmarks (curated catalogs)

`load_catalog(ref)` resolves a named catalog to a ready-to-sample `ProblemCatalog`. Three curated
benchmark catalogs are registered by name — `fastsrb`, `feynman`, and `nguyen` (the members of
`symbolic_data.CATALOGS`). They are **Hugging Face artifacts**, not bundled in the wheel: a bare name
resolves via the manifest on the `psaegert/symbolic-data-assets` dataset repo (network on first use,
then cached) with the version pinning a git revision and per-file sha256.

```python
from symbolic_data import load_catalog, ProblemSource

feynman = load_catalog("feynman")        # a declarative ProblemCatalog
len(feynman)                             # 100
list(feynman)[:1]                        # CatalogEntry objects (id, raw, prepared, n_variables, ...)
"I.6.2a" in feynman                      # True
entry = feynman["I.9.18"]                # Newton's gravitation, 9 variables
```

A `ProblemCatalog` supplies expressions and their intrinsic per-variable ranges; it does **not**
realize `(X, y)` itself. To turn a catalog into sampled `Problem`s, hand the ref to a
[`ProblemSource`](sampling.md#problemsource-level-2) (mode is inferred — a curated name gives `set`
mode, iterating every expression once):

```python
source = ProblemSource({
    "catalog": "feynman",
    "sampling": {"n_support": 100, "n_validation": 0, "noise": 0.0},
})
for problem in source:                   # one Problem per expression
    if problem.is_placeholder:           # an expression that could not be sampled (see below)
        continue
    problem.eq_id, problem.x_support, problem.y_support, problem.expression
```

To realize a *single* equation, filter the iteration by `problem.eq_id` (there is no per-id
one-liner). The `eq_id` is the catalog key (`"I.9.18"`, `"Nguyen-5"`, `"II.38.3"`).

A problem's ground truth (`problem.expression`) is the formula **as its catalog writes it**. A
`sqrt` stays `sqrt` when the SimpliPy engine's config defines it (`defined_functions:`), and is
written `rootn(u, 2)` otherwise; the targets and the skeleton are the same either way. See
[Problem](sampling.md#problem).

## Resolving references

`load_catalog(ref)` resolves **declarative** catalogs and **`.npz` frozen** catalogs only. `ref`
is a string that points at a declarative-yaml or frozen-`.npz` artifact:

- a curated **name** — `fastsrb`, `feynman`, `nguyen`;
- **`name@version`** — pin a specific version;
- **`repo_id:name[@version]`** — a third-party HF manifest, so anyone can publish + load their own;
- a **local path** — a `.yaml` declarative spec or a `.npz` frozen catalog.

`load_catalog` has no `type:` dispatch and rejects a mapping (it goes through `ProblemCatalog.load`
→ the resolver, which requires a string ref). To use a **generative** catalog — the open
`lample-charton-v24` training recipe (or its unsimplified benchmark twin
`lample-charton-v24-bench`), a local generative `.yaml` (a `type:` spec), or an inline
`{type: lample_charton, ...}` mapping — build it through `build_catalog(ref)` or
`ProblemSource({"catalog": ref})`, which dispatch on the `type:` key:

```python
from symbolic_data import build_catalog, ProblemSource

# generative names, a local generative .yaml, or an inline mapping — via build_catalog / ProblemSource
gen = build_catalog("lample-charton-v24")          # the open training recipe (a GenerativeCatalog)
src = ProblemSource({"catalog": {"type": "lample_charton"}})   # + generative config keys (inline mapping)
```

(The generation-1 `lample-charton-v23` recipe and its frozen `v23-val` set retired with the
hyper-operator vocabulary that `simplipy >= 0.12` no longer serves; their pinned manifest
entries keep resolving for the legacy stack — `symbolic-data < 0.14` with `simplipy < 0.12`.)

`build_catalog` / `ProblemSource` also accept every form `load_catalog` accepts (a curated name, a
`name@version`, a `repo_id:name`, a local declarative-yaml / `.npz` path); for a non-generative ref
they fall through to `ProblemCatalog.load`. Pass an explicit local path for fully offline operation;
a bare name needs network on first use.

## FastSRB

`load_catalog("fastsrb")` returns the **FastSRB** catalog (Viktor Martinek,
[arXiv:2508.14481](https://arxiv.org/abs/2508.14481); ~120 Feynman-family equations with
physically-motivated SRSD ranges). It is sourced from the upstream
[`viktmar/FastSRB`](https://github.com/viktmar/FastSRB) expressions (MIT). Its per-variable ranges
use the `fastsrb` distribution (see [Registries](registries.md)).

```python
source = ProblemSource({"catalog": "fastsrb", "sampling": {"n_support": 100, "n_validation": 0}})
problems = [p for p in source if not p.is_placeholder]
```

A couple of upstream FastSRB equations (e.g. `II.24.17`, `B4`) are mostly-non-finite by construction
under their own ranges (a `sqrt` whose argument is usually negative). The `ProblemSource` yields a
**placeholder** `Problem` for these (`is_placeholder=True`, with a `placeholder_reason`) rather than
crashing, so row-accounting stays aligned and the failure is recorded; filter them out as above.

## Feynman

`load_catalog("feynman")` returns the **100-equation Feynman Symbolic Regression Database**
(Udrescu & Tegmark 2020, [AI Feynman](https://arxiv.org/abs/1905.11481)). Formulas and per-variable
sampling ranges come from the canonical `FeynmanEquations.csv` (uniform FSReD ranges).

```python
feynman = load_catalog("feynman")
[e.id for e in list(feynman)[:3]]        # ['I.6.2a', 'I.6.2', 'I.6.2b']
```

> FastSRB vs Feynman: both draw on the Feynman equation family but are distinct catalogs. `fastsrb`
> is Martinek's curated set (~120 equations) with physically-motivated ranges (SRSD, Matsubara et al.
> 2024); `feynman` is the 100-equation core Feynman Symbolic Regression Database
> (`FeynmanEquations.csv`) with the original uniform FSReD ranges.

For equations with a restricted domain, the sampler rejects out-of-domain draws and resamples, so the
realized input distribution is conditioned on the function's domain rather than uniform over the full
declared box.

## Nguyen

`load_catalog("nguyen")` returns the **12-equation Nguyen suite** (Uy et al. 2011). Formulas and
sampling ranges are derived from the canonical `benchmarks.csv` of the DSO/DSR project (Petersen et
al. 2021, [deep-symbolic-optimization](https://github.com/dso-org/deep-symbolic-optimization)).

```python
nguyen = load_catalog("nguyen")
nguyen["Nguyen-5"].raw                    # 'sin(x1 ** 2) * cos(x1) - 1' on U[-1, 1]
```

## Benchmark, subset, problem: the averaging levels

The release is organized for averaging a method's scores with nested random effects: **benchmark > subset >
problem**. The structure is fixed in advance from the benchmarks' own splits (or other obvious ones), never from
measured variance. Every release catalog says where it sits:

- **benchmark**: the catalog's metadata field `benchmark` (read it without loading the problems with
  `symbolic_data.catalog_metadata(ref)`). Catalogs their authors present under one benchmark name share one slug: the
  parts of ERBench, SOOSE's NC/WC/FC, NSRwH's four sets, the EQL experiments, the SRBench 2022 competition's tracks,
  LLM-SR's problems, SRBench 2.0's and SRBench 2021's tracks, and so on; so do the license parts (`-restricted`,
  `-share-alike`), the pinned points (`-points`) and the formula/data halves of one benchmark. The map is
  `tools/catalog_build/tags/benchmarks.json`.
- **subset**: every problem's `subset` (a yaml entry's `subset`, a frozen problem's `meta["subset"]`). It is
  1. the catalog's part of the benchmark where the benchmark joins sibling catalogs (`parts` in benchmarks.json:
     ERBench's `syneq`, `oeis`, ...; SOOSE's `nc`, `wc`, `fc`; LLM-SR's `bactgrow`, `stress-strain`, `oscillators`);
  2. else the authors' own subset (FastSRB's and SRSD's difficulty tiers, GECCO's levels, LLM-SRBench's domains and
     in- and out-of-domain tests, a compilation's own groups);
  3. else the catalog's own name, one subset.

  Where a part replaces an authors' finer subset (SOOSE's `iid`/`ood`, PhyE2E's difficulty levels), the finer one stays
  as `subset_detail`.
- **problem**: one problem of the catalog.

`tools/catalog_build/catalog_tags.py apply` writes the benchmark and every problem's subset; `count_release.py` counts
benchmarks, subsets, catalogs and problems.

## Overlap between benchmarks

Every compilation is kept whole as published and every copy is fitted on its own, so some laws appear in several
benchmarks. `tools/catalog_build/overlap.py` measures it (`tools/catalog_build/tags/overlap.json`, per catalog): of the
release's 14,261 problems, 1,237 (8.7 %) pose a law another benchmark also poses (the same function of the inputs up to
renaming them, its constants included), 495 (3.5 %) are identical there (the same law on the same input distributions,
or the same rows), and 497 are identical to another problem of their own catalog.

A law is told apart by its exact values: the formula as SimpliPy reads it, evaluated in 80-digit arithmetic with its
constants as written, compared on 40 significant digits at fixed probe points; formulas that agree there are one law
only if they also agree on each problem's own inputs, where the benchmark poses it. Float64 at the probe points could
not tell, e.g., m v from m v/sqrt(1 - v^2/c^2) with c = 2.99792458e8, saw every Boltzmann factor with kB = 1.380649e-23
as 0, and merged all formulas undefined on the probe points; the earlier figures (11.8 %, 3.7 %, 834) counted those
merges.

## Problem types

Every problem of the release has one of four problem types, so that a headline score can weight the types equally:

- **synthetic**: formulas produced by a procedure (e.g. sampled from a generator or grammar, or enumerated). A formula
  written by a language model is typed like any other formula: by its authors' statement, and as scientific where it
  is a known law;
- **scientific**: known laws and formulas from science, engineering or mathematics, including integer sequences,
  densities and special functions used as a known object;
- **handcrafted**: functions designed by hand to test symbolic regression, genetic programming or learning methods;
- **measured**: data without a known closed-form target, whether real measurements or simulator output.

The decision rule:

1. The benchmark authors' own statement decides where one exists (quoted with its location; for a compilation, the
   original creator's statement beats the compiler's label). "Synthetic data" said of a single hand-designed function
   is handcrafted.
2. Otherwise the target decides (two independent evidence-based labelings): if the target is one closed-form
   expression of the inputs, the type follows that formula's origin; only targets without one are measured.
3. Benchmark names and labels such as "real-world" or "black-box" never decide.

Borderline cases: RSRM's Gaussian CDF is scientific; PHYBench is scientific; BMS's Bessel problem is
handcrafted (the authors test recovery on a function outside the operator set, not a law); GECCO's CPU data set is
measured; the EQL double pendulum is scientific (its targets are the forward-kinematics formula of measured angles, and
the catalog holds the exact truths).

| type | problems | benchmarks |
|---|---|---|
| synthetic | 10,164 | 21 |
| scientific | 3,087 | 32 |
| handcrafted | 696 | 50 |
| measured | 314 | 46 |
| all | 14,261 | 112 |

28 benchmarks (12 catalogs) hold problems of more than one type; a benchmark counts in each type by its problems
there. The authors' own statement decides 14,075 problems; 186 have none and take the evidence-based type.
LLM-SRBench's LSR-Synth and PhyE2E's generated formulas are synthetic on their authors' own statements ("novel
synthetic terms"; "synthetic formulas were generated by an LLM"), and they stay entirely synthetic
after a pre-registered check of whether any of their 729 distinct language-model-written formulas (600 PhyE2E, 129
LSR-Synth) is a known scientific law. Matching each against every scientific formula of the release (the same
canonical law, constants masked) found 70 PhyE2E matches and none in LSR-Synth. Two independent reviewers judged the 70
matches mixed with 80 random non-matches, blind to which was which, on whether the formula, with its variables and
units, is a known law (observed agreement 98 %, Cohen's kappa 0.66). The matching's precision was 3 of 70 (4.3 %, 95 %
CI 1.5-11.9 %): most matches have a law's shape with the wrong quantities. Among the non-matches the reviewers found no
law (0 of 80, 95 % upper bound 4.6 %). The three borderline formulas are all PhyE2E's and count as known laws only if
numeric constants may differ: (1 + 2 pi) eps d (phye2e-112, read as a sphere's capacitance), E (1 - cos theta)
(phye2e-241) and -n h/(2 pi) (phye2e-067, read as Bohr's quantisation). They stay synthetic: the authors call the set
synthetic, the reading is lenient, and moving them would change no weight noticeably.

The list is `tools/catalog_build/tags/problem_types.json` (versioned): one row per unit (a benchmark, or a catalog,
subset or problem of it where the type is not uniform over the benchmark) with its type, its basis (`authors` or
`evidence (no author statement)`), the authors' verbatim statement and its source, a one-line rationale and its
problem count. A problem takes its most specific unit: its problem row, else its subset's, else its catalog's, else its
benchmark's. `tools/catalog_build/tags/problem_types_release.json` lists every release problem with its type. Every
catalog carries the types: each problem's `problem_type` (a yaml entry's field next to its `subset`, a frozen
problem's `meta["problem_type"]`, so a drawn `Problem` has it in `problem.meta`), and each catalog's `problem_types`
counts in its metadata (`symbolic_data.catalog_metadata(ref)`). The problem types replace the earlier per-catalog
origin tag (generated formulas, science formula, classic benchmark, synthetic data, measured data), which is gone from
the catalogs' `tags` and the tag files.

## Formulas as written

A curated catalog's `prepared` formula is its authors' formula (`raw`) with 1:1 renames only:

- the inputs become `v1..vN`; a value the authors draw anew for every run keeps a name of its own (the entry's
  `per_run` block), and `prepared` holds one reference draw of it;
- a named constant becomes its number (FastSRB's and SRSD's `c`, `G`, `g` and `alpha`, AI Hilbert's natural units,
  the values PhySO's astrophysics mocks name, HEP LLM-SR's `alpha`, `s` and `(hbar c)^2`); the catalog's
  `srbf_changes` says so and its display name carries the star;
- `pi` and `e` stay names; sympy's `E` is written `e`, and `Symbol('I')` is the input `I`;
- sympy's two-argument `log(u, b)` is SimpliPy's `logn(b, u)`, the same logarithm with the base first as numpy's
  `np.emath.logn(n, x)` (`log(u, E)` stays `log(u)`); ERBench's Eponymous formulas are the ones that use it, and
  writing them this way changes how they are priced, not their values or data;
- a function SimpliPy has no head for is written by its definition: the harmonic sum `Sum(1/i, (i, 1, n))` as
  `harmonic(n)`.

Nothing is reordered, simplified, expanded or folded: `(a + b)/5` stays `(a + b)/5`, Korns' `11*sqrt(7.23*x0*x3*x4)`
keeps both numbers, and E2E's generated trees keep their structure. SimpliPy 0.15 reads the authors' function names
as they write them (aliases such as `Abs`, `ln`, `arcsin`, `pow`, `div`; the defined functions `sqrt`, `cot`, `acot`,
`sec`, `csc`, `logn`), so a ground truth is priced as written. Where the authors fit a transform of the published law (PySR's
EmpiricalBench fits `ln y`, ESR's mock data `H^2`), `prepared` is that target as written and the entry's `target` says
so.

The original formula is used. A formula that renames cannot write (a `Piecewise`, a finite sum, the hypergeometric
function) is never rewritten into something else, and a problem whose formula, as written, yields no usable data
under the release's sampling and its freezing rule is dropped (three SymbolicGPT formulas take the square root of a
negative argument). A small set that needs an operator SimpliPy lacks is dropped whole (AutoRA's models and McDermott's
simulated DyFor series, each with one piecewise formula); a large one loses only the problems that need it. Every
drop is listed with its reason in `tools/catalog_build/tags/dropped.json`, and every problem-level change of the
as-written rebuild (a problem removed or returned, a ground truth that now exists, rows that changed) in
`tools/catalog_build/tags/problem_changes.json`, one row per problem; count_release.py and the release list carry both.

The catalog builders check numerically that every prepared formula, read and evaluated by SimpliPy, computes the raw
formula as sympy reads it on points of the entry's input ranges, and that every pinned-points truth computes its
rows (`tools/catalog_build/formula_gate.py`); a difference stops the build unless
`tools/catalog_build/tags/raw_vs_prepared_allowed.json` lists it with its reason.

## Corrected formulas

Two published catalogs stated a law that differs from the one their authors computed their data with. Each is corrected in a
new version of the catalog. A published version never changes, so the older ones keep their formula. `srsd-dummy@3` and
`srsd-dummy@4` therefore pose different problems under the same name, and results on them cannot be compared for this problem.

| problem (info only) | before (info only) | now (info only) | corrected from (info only) |
|---|---|---|---|
| `FeynmanBonus6` in `scrbenchmark` | `sqrt(1 + 2 * epsilon * E_n * L^2 / (m * (Z_1 * Z_2 * q^2)^2))` | `sqrt(1 + 2 * epsilon^2 * E_n * L^2 / (m * (Z_1 * Z_2 * q^2)^2))` | version 3 |
| `III.9.52` in `srsd-dummy` | `(p_d * Ef * t / h_bar) * s` | `(p_d * Ef * t / h_bar)^2 * s` | version 4 |

Here `h_bar` is `6.626e-34 / (2 * pi)` and `s` is `sin((omega - omega_0) * t / 2)^2 / ((omega - omega_0) * t / 2)^2`.

- **`FeynmanBonus6`.** SCRBenchmark's code and the 100,000 rows it publishes square `epsilon`. The catalog had copied FastSRB's
  problem B6, which follows SRSD, and SRSD does not square it. The old formula has no real value on 49,802 of the published
  rows; the new one gives every row to 2.2e-16. FastSRB's and SRSD's B6 stay as they are, since they match their authors' data.
- **`III.9.52`.** SRSD contradicts itself here. Its table of equations, its code and all 10,000 rows it publishes square the
  factor before the sine; the ground-truth file it publishes beside them does not. Where SRSD's files disagree, srbf follows
  the code and the data. The old formula gives none of the 10,000 rows (it is negative on 4,978 of them, the published
  target never is); the new one gives all of them to the precision of the file. FastSRB keeps the form without the square on
  purpose, so the problem of the same name in the `fastsrb` catalog keeps it too.

`tools/catalog_build/scrbenchmark_rows.py` and `tools/build_srsd_dummy.py --verify` compare the two catalogs with all
published rows, and the test suite with the first five of each problem. Three problems of `srsd-dummy` differ from SRSD's
rows on purpose, and the catalog's notes say so: `I.34.14` and `B13` are the laws of SRSD's table and ground truth, while a
slip in SRSD's code computed the rows with `omega_0` in place of the speed of light, and with the vacuum permittivity in
place of the input `epsilon`. `III.21.20` draws the charge from the range in SRSD's code; in the rows it is 1e20 times larger.

## The authors' limits on y

Two benchmarks' authors draw a point again when its target is too large. The catalogs do the same (`row_constraints`, with
the source in each problem's `y_rule`):

| benchmark (info only) | a point is kept where (info only) | problems with a point beyond the limit among 200,000 from their fitting range (info only) | stated in (info only) |
|---|---|---|---|
| NSRwH, 4 catalogs | \|y\| < 65504, to fit and to test | 121 of 301, 120 of 299, 168 of 301, 161 of 301 | code (`data.py`, `MAX_NUM`) and paper (App. A.1 and C.2) |
| Reproduction-bias | \|y\| < 65504, to fit and to test | 108 of 300 (50 random ranges, 10,000 points each) | code (`data.py`, `MAX_NUM`) |

The four NSRwH catalogs stand in the order `train-nc`, `train-wc`, `only-five-variables-nc`, `only-five-variables-wc`. A set
whose authors draw its points without a limit has none. SymFormer, for example, uses one (`|y| <= 1e7`) only to choose
formulas; the points of its scoring just have to be finite.

- **65504 is the largest number of half precision**, in which NSRwH computes the points to fit and Reproduction-bias all
  points. There a point is also lost, for example, when a value on the way to y exceeds it. srbf computes in double
  precision and keeps such points; each catalog says for how many problems this matters (24 to 32 of about 300 among the
  512 points to fit of srbf's first draw).
- **Where few points are valid, the authors' code does more than draw a point again.** NSRwH's leaves a formula out when none
  of 100 tries gives more than 1,000 valid points among 5,000; srbf keeps these formulas (20 to 23 of about 300).
  Reproduction-bias draws a problem's ranges again under the same condition and leaves the problem out after five tries; srbf
  draws the points to fit and to test together, and the ranges again only where 204,800 points hold fewer than 1,024 valid
  ones. In srbf's first draw 4 of the 300 problems have ranges that the authors would draw again.
- **Five formulas of `nsrwh-only-five-variables-nc`** (004, 062, 142, 157 and 210) are defined and within the limit on fewer
  than 1 in 150 points of the authors' test region [-25, 25]. NSRwH's code draws 5,000 rows per test point, and these five
  problems do so too (`draws_per_point`).

## Provenance

A loaded `ProblemCatalog` carries its `name`, `version`, and `source` (`"local"` or `"huggingface"`)
plus the on-disk `metadata` block on `.meta` (description, sources, conventions, sampling defaults).
A resolved HF artifact pins the dataset revision and per-file sha256, so a downstream artifact can
record exactly which spec (and dataset revision) produced it.

```python
feynman = load_catalog("feynman")
feynman.name, feynman.source     # ('feynman', 'huggingface')
feynman.version                  # the resolved manifest version (an int)
feynman.meta.get("description")
```

## Registering a catalog

Custom **generative** catalog types plug into the `type:` config slot via
`register_generative_catalog(name, cls)`; custom **distributions** plug into the per-variable / prior
config slots via the `DISTRIBUTIONS` registry. See [Registries & extensibility](registries.md). To
publish your own declarative or frozen catalog for resolution by name, host its yaml/npz in an HF
dataset repo with a manifest and load it via `repo_id:name`.
