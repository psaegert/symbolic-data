# Changelog

All notable changes to `symbolic-data` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to semantic versioning.

## [Unreleased]

### Added

- **Holdout key `values`** (`holdout_family: values`, see [docs/holdout.md](docs/holdout.md#comparing-by-value-values)):
  compares everything `nameless` compares, and adds a comparison by value: a draw is held out when it equals a held-out law
  with its own numbers, up to `a*f + b` and the order of its variables, at nine tenths or more of the inputs at which both have
  values. That finds laws that are multiplied out, written with other functions, or extended by a variable that cancels;
  what still passes is listed in the docs with examples. Off unless chosen.
  `LampleChartonCatalog.holdouts_by_form_only` lists the laws that cannot be compared by value, with the reason (the build
  warns with their number, and the holdout cache keeps the list), and `LampleChartonCatalog.holdout_values.refused`
  counts the comparison's refusals by finding. The other keys register the same laws and give the same draws; cache files
  are written anew, as after any change of the package.
- **Holdout key `nameless`** (`holdout_family: nameless`, see [docs/holdout.md](docs/holdout.md)): compares everything
  `precise` compares, and adds two keys that do not depend on the variables' names: the prototype written without them
  (`symbolic_data._generate.labelling`), registered for the orders of a law's variables, and images at points closed
  under exchanging variables. The default stays `precise`; `precise` and `legacy` prototypes and images are unchanged.
- **Derivation prior** (`type: derivation`, `symbolic_data.derivation`): a generative catalog whose fresh skeletons
  are drawn as derivations: a law for the output, then a recursive elimination of its inputs, each law solved exactly
  on a small expression tree (no sympy), with variable names drawn after the shape from the catalog's `variables`. A
  draw is redrawn when the generator raises, when it is longer than `derivation.max_written` tokens as written
  (default 128; `null` turns the check off), when simplification fails or removes every variable, when it is longer
  than `max_length` simplified, or when a literal is non-finite; redraws are counted by cause
  (`DerivationCatalog.derivation_redrawn`): a draw the generator refuses on purpose (`derive.REFUSED`: no solution in
  its table, a number or tree beyond its bounds, units with no completion) as `generator refused <name>`, any other
  exception as `generator error <name>`, so that unexpected errors can be required to be zero. After `derivation.max_redraws` consecutive redraws (default 10,000)
  the draw raises `NoValidSampleFoundError` with the counts. Unknown keys in `derivation` or its `weights` are
  refused. Exact numbers beyond 64 bits and substitutions beyond 100,000 nodes or 250 levels of nesting are
  generator errors, so the rare draw whose exact arithmetic grows without bound is redrawn instead of hanging a
  worker, and the rare one whose elimination nests past Python's recursion limit is refused by name
  (`ExpressionTooLarge`) instead of raising `RecursionError`. An inverse of odd numerator and denominator that the
  vocabulary writes as a principal power (z^(1/5), z^(5/3); not z^3 or z^(1/3)) records z > 0 as a premise of its law,
  and a start where it is not real is refused; a start drawn as a phase that meets a partial-fraction integral is
  refused (`NotIsolable`). The regime (complex, double or two real roots) is read only where the terms' signs leave
  the case open: an order-1 quadratic integrand whose end coefficients differ in sign takes its two real roots
  whatever the draw (it took the drawn case, real nowhere). Where the regime decides, the case's condition (the
  sign of q for order 1; -Uc, Uc, c0 - c1^2/4 or c1^2/4 - c0 for order 2) is recorded as a premise of the law, so a
  draw whose drawn case holds nowhere is refused by the region test. `derivation.weights` overrides the prior's
  weights.
- **Derivation prior: an oscillation solved for its time gives a time from its start on.** y = A sin(w t) or
  A cos(w t + phi) solved for t took the principal value of asin or acos, which can lie before the start t = 0, although
  the oscillation takes the value again after it. Such a law is now kept only where its written time is known
  non-negative, and redrawn otherwise. A law that takes each value once (A sinh(k t), A + B e^(-k t)) has no other
  time and is kept. On 20,000 draws per configuration (default; `bind_units`; `bind_units` with networks at share 0.25,
  `angle` 0.04 and `approx` 0.5), 123 of 161, 145 of 185 and 105 of 151 sin and phase laws solved for t gave a time before
  the start; now none of 187, 217 and 179 oscillations does. 131, 154 and 118 draws change.
- **Derivation prior: an order-2 law's case follows from its collected terms where they fix it.** The discriminant
  c1^2/4 - c0 is multiplied out and collected where the law is drawn; where all its terms then have one sign, that sign is
  the case, and the drawn regime is not read. Before, a law could be drawn with two real roots although its discriminant
  was negative for every positive input, and the draw was refused. 2, 3 and 2 of the same draws change.
- **Derivation prior: an order-2 law whose restoring or damping terms cancel is refused**, as drawn or once the laws of
  its quantities are substituted, as an order-1 law whose terms cancel is. 6, 7 and 7 of the same draws change. The
  other 19,861, 19,837 and 19,873 draws keep their tokens and random stream under the three changes together. 11 draws
  accepted before are refused now, and 20 refused before are accepted. The replay checker passes 223 of the 437 draws that
  differ in anything, a refusal's message included (21 before), leaves 175 undecided (377 before) and fails 2 (2 before);
  on 540 unchanged draws every verdict is the one from before.
- **Binding units in the derivation prior** (`derivation.weights.bind_units`, default off; see
  [docs/derivation.md](docs/derivation.md#binding-units-derivationweightsbind_units)): a draw first fixes the units
  of its setting (1 + Poisson(`setting_kinds`) dimensional units, default 1.5, drawn without replacement by
  `unit_comp`); every fresh quantity, networks
  included, takes one of them; a term's leftover unit is completed only by a quantity that matches, existing or new,
  or by at most `scales` declared scales per relation, else the term is drawn again (`term_tries`, keeping its C1 and
  C2 outcomes so their priced rates hold) and then its rate law or the draw (`NoUnitCompletion`). `Gen.unit_stats`
  counts the accepted tree's terms and completions, `Gen.unit_tries` the discarded attempts; the knobs are validated.
  With the flag off, draws are unchanged.
- **Derivation prior: a law's constants are kept apart from its variable.** A rate law is integrated along its variable,
  and dx/ds is taken, with every other quantity held constant. So no relation drawn below such a constant names the
  law's variable or state: with dy/dt = v and y(0) = c/t^2 the formula c/t^2 + v t would not solve the law. In a law
  solved for one of its constants, the state is not given by the variable, nor the variable by the state. A relation that
  breaks this is drawn again with its slot, order and role kept; after 100 attempts the draw is refused (`TiedConstant`),
  and a rate that would break it stays an input. The rule follows the relations from quantity to quantity; a constant and
  the variable may still be given by the same input. Draws that meet no such relation are unchanged.
- **Derivation prior: sums collect like terms.** `expr.add` combines terms equal but for their numeric coefficient,
  functions included, so +r - r cancels instead of reaching the solver as a zero coefficient (a rate law in y t whose
  terms cancel was solved as y = y0) or the simplified target as 0 r, which is undefined wherever r is. A rate law
  whose whole group of terms of equal exponents cancels is refused. The written formula changes for 8.5 to 19.1 % of
  draws (1,700 seeds per configuration), the simplified target for 2.4 to 6.4 %, almost all the same function respelled
  or renamed; 0.7 to 1.7 % of draws now pass the written-length limit. Pinned draws are re-pinned (18 of 100 by
  default, 22 with `bind_units`, 4 of 100 networks; none moved between accepted and refused).
- **Derivation prior: even roots on the branch through the initial value.** Solving an order-1 rate law through an
  even power or an absolute value (`expr.isolate(..., at=...)`) now takes the root whose sign the base has at the
  initial value; before, the principal root was taken even where the start was negative, so y(t0) = y0 held nowhere
  (about 0.2 % of draws) or only where the start happened to be positive. A start of unknown sign carries it; a zero
  start takes the non-negative root; a non-integer even exponent keeps the non-negative root and redraws a law whose
  start is known negative. 1.0 to 1.6 % of draws change formula (1,700 seeds per configuration; 55 of the 76 in
  value); the pinned draws are re-pinned (one in a hundred changed per set).
- **Derivation prior: a double root holds by construction.** Where the regime takes the double root of an open
  discriminant, an order-2 law's restoring terms are built as -(1/4)(sum of the damping terms)^2, so that
  (A + B t) e^(-c1 t / 2) solves it; before, free coefficients were kept and the law held nowhere. An order-1 law whose
  quadratic integrand would need c0 = c1^2 / (4 c2) is redrawn. One draw in 13,600 seeds changes its law (its
  formula is unchanged); no formula changes on those seeds (see
  [docs/derivation.md](docs/derivation.md)). Like terms whose float coefficients do
  not sum to a finite float stay as written.
- **Replay checker for the derivation prior** (`symbolic_data.derivation.replay`, offline; see
  [docs/derivation.md](docs/derivation.md#replay-checker-symbolic_dataderivationreplay)): `replay.check(tr, e)`
  writes every law's premise out again from its own data and evaluates it with mpmath at the law's solution
  (balances, order-1 and order-2 rate laws with their initial values, also when solved for a coefficient, rates,
  networks at exact states of the network, and the formula against the laws composed), at random positive rational
  points, 16 or more per law and both sides of a reference state whose sign the solver did not know (a side no
  positive input reaches, or where the law is never real, is reported per law); verdicts per law and per draw
  (`pass`, `extinction` for a decay continued past zero by a law whose rate vanishes at its reference state, found
  however soon after the start down to where the solution differs from its start value at the working precision,
  `undecided` where a point is not decided, `unevaluated`, `no real point`, `fail` for any other miss). Every point
  of an order-1 or order-2 law is also checked against the law's solution through its start (`integrated value`):
  order-1 laws integrated as separated integrals between the exactly located obstacles of their rate, with blow-up,
  extinction, the end of the domain and branch points decided from the integrand's local power; order-2 laws
  propagated from y(0), y'(0) by the matrix exponential. A per-law step budget (`replay.check(..., cap=...)`) bounds
  this work deterministically. A point where the formula is not real or too large to evaluate while the law has a
  real solution there is a fail (decided exactly for balances, by the declared case for order-2 laws in the dependent
  role, and by integration from the start for order-1 laws, an even numerator along the formula's own solution; where
  its rate's sign at the start is not read, only a no that holds on both solutions is decided; other roles and kinds are not decided and are counted by
  reason). Solved for a coefficient, a value-check miss is a fail only where some value of the coefficient reaches
  the point (exactly for an order-1 law of a single power, by a scan of the coefficient for order 2), and holds where
  the formula's coefficient is within TOL of such a value (order 1: its backward error); a point no value
  reaches is counted apart (`no coefficient value`), and one not decided is `undecided`. Solved for t, a point
  whose y the solution never reaches from the start on is counted apart (`never reached`), unless an even law's
  solution may turn back at a root of the rate on its way (`branch point`, not decided); a point whose time is
  before its law's start is not checked for that law (`before`), and a time leaf read against a start is drawn from
  that start on (the start plus a positive leaf), so a law's points are not spent before its start. Formulas are evaluated as written (x^(1/3)
  as rootn, real for x < 0); a factor of exponent 0 is 1 at 0 too; a division by exactly zero is counted apart
  (`pole`). A value below 2^-131071 is evaluated once more with a wider bound, and is not decided (`small`) where the
  law has a solution there. A coefficient's value is judged by its backward error where the solution is
  ill-conditioned in it, and on both solutions of an autonomous law with an even rate power, the reflected one only
  where its own residual holds. Derivatives take a step scaled to the variable (fixed up to 1, relative above). A miss is
  evaluated again at more digits, up to as many as the check's own values that enter a sum have, before it counts;
  values beyond the magnitude bound only inside products size nothing, and a miss where they enter a sum is not
  decided (the law is `undecided`). A float floor where every move of the literals
  leaves the domain is measured at smaller moves, scaled back; a floor is measured where the moves are linear in
  the literals (moved in exact arithmetic), and one that reaches the check's own scale leaves the point not decided
  (`float`; the law is `undecided`). A `no real formula` point is not decided where moving a single float literal by
  1e-15 relative leaves it no longer failing (`no real formula: float`), or where a negative base of a fractional power is a
  rounding residue of the working precision (re-evaluated at 2p + 64 bits it changes sign or shrinks by more than
  2^(p/2)) and reading it as 0 makes the formula real (`no real formula: precision edge`). An order-1 value miss that
  a single literal's move by 1e-15 relative takes across an obstacle of the law (an equilibrium, a domain end) is not
  decided (`float`), and a strict value miss is evaluated again with the path integrals at the ladder's digits, which
  replace it only where they decide it (a blow-up within 1e-49 relative of the start), on a step budget of their
  own, so that a deep evaluation that runs out leaves the law's budget and its other points as they were. New
  relation kinds register a rule in `replay.RULES`.
- **Derivation prior: angle premise and small-angle approximation step** (`derivation.weights.angle`, default 0,
  off; see [docs/derivation.md](docs/derivation.md#angle-premise-and-approximation-step-derivationweightsangle)). A
  share `angle` of draws gives one balance term a projection factor sin, cos or tan of a new dimensionless angle;
  with probability `approx` that relation takes the small-angle step: the factor becomes its Taylor series at 0, of
  the lowest order (1, then 2) whose composed formula stays within `approx_rtol` (1 %) of the parent's formula at 9
  evenly spaced values of theta over the regime |theta| <= `angle_bound` (0.1), relative to the parent's largest value
  there; otherwise the parent stays.
  The angle column of such an entry is drawn inside the regime (`GeneratedEntry.regimes`; box endpoints from a
  truncated Cauchy; a box support prior is required). At realization the rows must bear the short formula out: if any
  realized row misses the same criterion (9 values over the interval of the angle the rows span, plus the row's own
  angle), the entry is refused
  (`CatalogEntryError`, a placeholder with the reason, no further trial), counted by cause in
  `DerivationCatalog.realization_refused`; the parent is never a fallback. The check evaluates the formula on the
  data columns alone (a draw writes its fitted coefficients as literals, with no constant slots) and first asserts
  that this gives the rows' y on every row; a mismatch raises `RuntimeError` and is not counted as a cause. `replay.check(..., rows=...)` checks the
  step at the realized rows by the same definition, and `replay.RULES["APPROX"]` checks the produced relation. A
  premise drawn in a derivation without a balance is counted as not placed; the step's laws take its angle as of
  either sign, so a law that needs the angle's sign records it as a premise. Measured with `angle: 1` and `approx: 0.5` on 8,000 entries: 32 % carry a step, 7.6 % of those are refused at
  realization, and the mean time per entry rises from 200 to 225 ms ([docs/derivation.md](docs/derivation.md#measured)).
  With the premise off, draws and their data are unchanged.
- **Power-law noise levels**: `noise.level` and `noise.x.level` accept `{name: power, lo, hi, exponent}`, a level
  density proportional to `level ** exponent` on `[lo, hi]`, and `{name: loguniform, lo, hi}` (see
  [docs/noise.md](docs/noise.md#level-priors)). The `[lo, hi]` pair keeps its meaning and its draws. A composed
  model's floor follows the coordinate's level prior. Each input column's jittered level is accepted as one Metropolis
  step, so it keeps the prior.
- **Trials drawn together** (`sampling.batch_trials`, default false; see [docs/sampling.md](docs/sampling.md)): a
  generated problem's trials are drawn in chunks of 1, 4, 16, 64, ... (`GenerativeCatalog.realize_trials`), with
  every box of a chunk drawn, and its first rows evaluated, in one pass. Same distribution of problems, fewer calls;
  a given seed yields other problems than without the key. `SupportSampler.sample_box_batch` takes one row count per
  box, and `SupportSampler.sample_n_supports(n)` draws `n` support sizes.
- **A length test from the consumer** (`LampleChartonCatalog.length_test`, default none; see
  [docs/sampling.md](docs/sampling.md#length)): a function of a fresh skeleton's tokens that returns True for one to
  keep, so that a model can decide by the length its own encoding gives instead of the stored one. A refused skeleton
  is redrawn by the rule of `sample_strategy.max_length`, which stays the limit on what the function is asked about.
  `length_redrawn` counts the redraws of both kinds by cause, in both generative catalogs; the tree sampler counted
  none before. An answer that is not a bool, and a function set on a `ProblemCatalog`, which draws no skeletons, raise
  `TypeError`; the two parts of `split` keep the function. When the tree sampler finds no skeleton in `max_tries`, its
  `NoValidSampleFoundError` names the redraws of that call by cause. Without a function every draw is unchanged.
- **Networks in the derivation prior** (`derivation.networks`, default off; see [docs/derivation.md](docs/derivation.md)):
  with probability `share`, a draw is a network of typed two-terminal components (series, parallel or bridge, 2 to 5
  components, one driving source, power-law material laws), solved jointly and read out explicitly for a flow, a
  difference or a coefficient in terms of other observed quantities. The linear premises are solved by exact
  elimination with a rank and consistency test at random rational points; readouts of degree above 2 in the target,
  consequences divisible by the target and readouts whose target cancels are refused, each counted by cause in
  `derivation_redrawn`; the branch of a degree-2 readout is recorded. Observed coefficients may be eliminated by laws
  of the generator. Without the key, or with `share: 0`, every draw is unchanged. `derivation.networks` refuses
  unknown keys.
- **Holdout file**: a string `holdout_pools` names a YAML file holding the pool list (`holdout_pools`) and, optionally,
  its cache directory (`holdout_cache`), resolved against the catalog config's directory (see
  [docs/holdout.md](docs/holdout.md)). A missing file stops the build. Before, a string was iterated character by
  character; the constructor now refuses one.
- **`uniform_real` distribution**: a real number uniform on `[low, high)`, rounded once to the nearest float64. Same
  keyword arguments as `uniform`; usable wherever a distribution is named, including a support prior's
  `base_dist_name`. Every bit of a draw is that of the once-rounded real.
- **Recording stage** (`sampling.recording`, see [docs/recording.md](docs/recording.md)): each input column and the
  target are written down to finite resolution, column by column: full precision, `k` significant digits, or fixed
  decimals. A rounded input column is a setting (rounded when drawn, the law evaluated at the recorded value) or a
  reading (rounded after any error in x). The target is rounded last. Every rounded value is the double a correctly
  rounding parser reads from its printed digits. The plan is recorded in `Problem.meta["recording"]`.
- **Berkson errors for settings**: with recording and an `x` noise block, an error on a setting moves the true value
  and the law is evaluated there before the target's noise; the table keeps the set value. Bars of settings bound the
  true value; bars of rounded readings are quoted from the recorded value.
- **`recorded` distribution**: wraps any literal prior and writes a share of its draws down to `k` significant
  digits.
- **`symbolic_data.recording`**: `round_significant`, `round_decimals` and the plan types.
- **`GenerativeCatalog.evaluate(entry, x, constants)`**: the law of a realized entry at given inputs. Implemented by
  `LampleChartonCatalog`; the base class raises `NotImplementedError`.
- **Noise added with one rounding** (`noise.addition: once_rounded`, structure x shape form; see
  [docs/noise.md](docs/noise.md)): a noise draw stands for a real noise and the observed value is the double nearest to
  the value plus that real noise, computed exactly (`symbolic_data.noise_addition.add_once`). Applies to y's noise,
  errors in x and outliers. The default, `float`, draws exactly as before.
- **Correctly rounded y** (`sampling.exact_y`, generative catalogs with a structure x shape noise spec; see
  [docs/sampling.md](docs/sampling.md)): the clean y is the double nearest to the law's real value at the drawn x,
  instead of float64's evaluation (`symbolic_data.exact_eval`: an extended-precision interval pass, then `mpmath` at
  rising precision for unsettled rows). Applies to clean draws and to noisy draws with every y level below
  `noise_below`, where the noise is drawn around the correct value. Consumes no random numbers. A literal like
  `1/6.8239` is the quotient of its two numbers, each an integer or the double its decimal parses to. A row whose reference
  does not settle, or passes through a magnitude of 2^65536 or more, keeps its float64 value. The per-row time limit
  needs an interval timer (`signal.setitimer`: not on Windows), the main thread and no other interval timer; without
  them rows run unlimited, and the record's `row_limit_active` says so. Per-problem record in
  `Problem.meta["exact_y"]`. `mpmath` is now a declared dependency (it was already installed through simplipy),
  and so is `gmpy2`, mpmath's GMP backend: the reference runs about 2.5x faster on it, with the same values.

### Changed

- **Bars under the `input` noise structure are quoted from the input column as shown.** The noise still follows the
  ranks of the true input column; the bar now follows the ranks of the column the table shows (after its errors in
  x and any rounding). Before, the bar widths revealed the true order of that column wherever its errors in x
  reordered it. Only problems with y bars under `input` and an error in x on its input column change; every other
  problem is byte-identical to 0.21.1.

### Fixed

- **`LampleChartonCatalog.split`: both halves keep the catalog's `holdout_family`.** For a catalog with the default, `precise`,
  nothing changes.

## [0.21.1] - 2026-12-13

### Added

- **`ProblemCatalog.from_npz(path, indices=...)`** loads only the listed problems of a frozen `.npz`, in the given
  order, reading only their arrays, so each process can hold its own share of a large file. An index outside the
  file raises `IndexError`. Without `indices`, every problem loads as before.

### Changed

- **A placeholder names the skeleton it could not realize.** When a generated entry (a generative catalog, in
  `generate` or `set` mode) exhausts `max_trials` or raises a `CatalogEntryError`, its placeholder `Problem` now
  carries the entry's `skeleton` (it was `None`), so failures can be counted by skeleton or operator. Placeholders
  for declarative catalog entries are unchanged: they carry the entry's `eq_id` and no skeleton.

## [0.21.0] - 2026-12-12

### Added (structure x shape noise model)

- **A second form of the `noise` spec: structure x shape** (`symbolic_data.noise`): `{p_clean, level, outliers,
  structure, shape}`, plus the optional blocks `x` (errors in the inputs) and `error_bars`. Every key inside a block
  is required, so each prior is stated. A noised coordinate is observed as `v_obs = v + sigma_i * eps_i`, with the
  level relative to the coordinate's robust scale (1.4826 MAD), so a change of units leaves the model unchanged.
  Structures: `homoscedastic`, `proportional`, `power`, `input` (keyed on one input column) and `random` (a latent
  per-point scale); a value-dependent structure may be composed with a constant floor. Shapes, standardized to median
  0 and robust scale 1 so that a level means the same for every family: `gaussian`, `uniform`, `laplace`,
  `student_t`, `cauchy`, `skew_normal`, `asymmetric_laplace` and `lognormal` (multiplicative, only with the plain
  `proportional` structure). The `types` form is unchanged: it goes through the same entry point
  (`apply_noise_full`) and gives byte-identical data and the same random-number stream.
- **`symbolic_data.noise_registry`**: the one list of noise families. The simulator, the check of a hypothesized
  noise model (`check_model`) and the likelihood (`log_density`) all read it.
- **Errors in x.** Each instance draws a rate from a Beta distribution and noises each input column with that
  probability (beta-binomial, at least one column). Noised columns may share one model; their levels share an
  instance level, with a per-column jitter that keeps each column's level log-uniform; realized errors are
  independent across columns and of y. `ProblemSource.observed_columns` restricts errors in x and the `input`
  structure to the columns an observer sees, so the noise is exchangeable between the columns a law uses and the
  ones it ignores; the choice is recorded in `Problem.noise["observed"]`.
- **Exact error bars**: the 68.27 % central interval for the true value given the observation. A reporting style is
  drawn per dataset: none, y only, every noised coordinate, or ragged. A bar for a coordinate whose noise depends on
  its own values is quoted from the reading, as an instrument quotes "5 % of the reading", so a bar never reveals the
  clean value.
- **`Problem` fields for errors in x and error bars**: `x_support_noisy` / `x_validation_noisy` (the observed
  inputs; `x_*` stay the clean inputs the clean y belongs to), `y_err_support` / `y_err_validation` (`(n, 2)`, lower
  and upper bar) and `x_err_support` / `x_err_validation` (`(n, d, 2)`, NaN in columns without bars), all `None` when
  unused. Catalogs, frozen draws and pools save, load and subsample them.

### Added (holdout cache)

- **`holdout_cache`** (optional catalog key, a directory): the holdout manager's two key sets are stored after the
  pools are registered, and a later build with the same key loads them instead of registering every pool again
  (hours on hundreds of pools, paid again by every spawned worker). The key covers the package's source except the
  noise model, SimpliPy's version, the engine's operators, rules and modes, the holdout settings, and each pool by
  content (a local file or directory) or by pinned reference (`name@version`). An unpinned or in-memory pool turns
  the cache off; a different key reads a different file, so a stale cache is never read.

### Added (operator aliases)

- **`Abs`, `logn`, `cot` and `acot` in token lists** (`symbolic_data.token_ops.desugar_sqrt`): rewritten to exact
  identities over the engine's operators when the engine lacks them (`Abs(u)` as `abs(u)`, `logn(b, u)` as
  `log(u) / log(b)`, `cot(u)` as `inv(tan(u))`, `acot(u)` as `atan(inv(u))`), as SymPy-printed pool files write them.
  An alias that is one of the engine's operators is kept as written. No catalog's ground truth changes: with
  `acj-4-llm_0.16` the compile path reads `Abs` as `abs` and keeps `logn`, `cot` and `acot` as defined functions. The
  rewrite applies when a catalog is registered as a holdout pool: a declarative catalog with one of these heads in a
  formula (for example `erbench-syneq`, `erbench-eponymous`, `symtree-benchmark-functions`) now registers, where
  0.20.0 raised `ValueError`. A frozen catalog registers its stored skeleton, which already reads `abs`, so its
  holdout keys do not change.

### Docs

- **docs/noise.md**: the structure x shape noise spec (structures, composed floor, shapes, errors in x, error bars,
  outliers), every key and its default, a worked example that the test suite checks against its own spec, and the
  `Problem` fields the noise fills. docs/sampling.md links it and no longer says that inputs are never noised.
- **docs/sampling.md** gives the support arrays' width as `float64` (`symbolic_data.numeric.STORAGE_DTYPE`) in place
  of `float32`; a frozen `.npz` catalog that records no `storage_dtype` keeps the `float32` it was stored at.

### Changed

- Comments, docstrings and docs state the properties they describe in place of internal development notes, and give
  the release that made a behaviour change in place of its date; the same holds for the catalog builders' comments
  and docstrings in tools/catalog_build (count_release.py's report quotes its reworded docstring in its `rule` field;
  overlap.py's `rule`, and so tags/overlap.json, is unchanged). Past changelog entries and the audit notes are
  reworded the same way, every fact kept. `design/0.4.0-versioned-benchmarks.md`, an unreferenced pre-0.4.0 draft superseded by docs/, is removed. No code
  changes.

## [0.20.0] - 2026-12-11

### Changed (SimpliPy 0.16)

- **Requires SimpliPy 0.16** (`simplipy>=0.16,<0.17`). SimpliPy 0.16 refuses 0.15's rule files, so the default
  engine (`load_engine`, `ProblemSource`), the builders and the test fixtures use `acj-4-llm_0.16`.
- **The default simplify mode is `strict`**, SimpliPy 0.16's name for the mode 0.15 called `f64`
  (`LampleChartonCatalog(simplify_mode=...)` and the `simplify_mode` config key). 0.16 refuses `f64`, so a config that
  names it must say `strict`.
- **Numbers are one token.** Under SimpliPy 0.16 a canonical form writes every number as one token, in both dialects:
  a generated skeleton or tagged canonical keeps `1.4` and `3/2` whole, where 0.15 wrote `<mul> 7 <div> 5 </mul>`.
  The pinned tagged-canonical specimens are re-measured on 0.16; each matches its input numerically.
- **lample-charton-v24 and lample-charton-v24-bench are @3**: SimpliPy 0.16's engine. @2 names `acj-4-llm_0.15`,
  which 0.16 refuses. A bare catalog name resolves to the newest hosted version, so once @3 is hosted, a symbolic-data
  0.19 install (SimpliPy 0.15) that loads `lample-charton-v24` by name gets @3, whose engine SimpliPy 0.15 refuses.
  Such an install names the version it can read: `lample-charton-v24@2` (likewise `lample-charton-v24-bench@2`).
- The holdout fold's first-pass skip still holds on 0.16: of 2,000 lample-charton-v24 draws with permissive target
  canonicalization, none changes on a second simplify at the fold's mode and effort.

## [0.19.0] - 2026-12-03

### Changed

- **Behaviour change: the holdout family key defaults to `precise`** (`holdout_family`,
  `symbolic_data.generative.DEFAULT_HOLDOUT_FAMILY`). A generative catalog whose config names no `holdout_family`, and
  a `LampleChartonCatalog(...)` / `from_dict(...)` call that passes none, now builds the precise holdout instead of the
  legacy one: different draws are resampled, so a training corpus generated from an unchanged config differs. Leaks
  measured on the 29 holdout pools of a training configuration, precise against legacy: canonical laws missed 3 -> 0, members with
  redrawn constants 53 -> 0, affine wraps 1,660 -> 7; ordinary training draws held out 6.42% -> 2.80%; +4.7 ms per
  draw. **To reproduce a model trained before this change from a catalog config that names no key, set
  `holdout_family: legacy` in that config** (legacy stays byte-identical; a config that names its key is unaffected). Any other value, an empty one included, raises `ValueError`. A catalog pickled before
  the key existed still unpickles as `legacy`. docs/holdout.md explains both keys.

### Fixed

- **The overlap measurement merged different laws** (`tools/catalog_build/overlap.py`, `tags/overlap.json`). Its
  fingerprint evaluated each formula in float64 at probe points in [0.15, 0.85] and compared 9 digits, which cannot
  see a term that SI constants written as numbers make tiny (m v and m v/sqrt(1 - v^2/c^2) with c = 2.99792458e8 keyed
  alike), sees every Boltzmann factor with kB = 1.380649e-23 as 0, and gave every formula undefined at the probe
  points one shared key. A law is now decided by its exact values: the formula as SimpliPy reads it, evaluated in
  80-digit arithmetic (mpmath) with its constants as written, compared on 40 significant digits; formulas whose keys
  agree are one law only if they also agree on each problem's own inputs (8 rows of its declared distributions at
  which its formula has a value, a data problem's fitting rows), and a formula undefined at every probe point is a law
  of its own unless they do. Of the old key's law groups, 12 split: 24 pairs of formula texts by their exact values
  (the SI-constant cases, among them all 16 false merges a canonical-skeleton control found, and a Saha-type law
  against its derivative), 43,591 in the one old key of formulas undefined at the probe points; 448 formula texts (556
  problems) change law. Re-measured: same law in another benchmark 1,689 (11.8 %) -> 1,236 (8.7 %), identical there
  527 (3.7 %) -> 497 (3.5 %), identical within their catalog 834 -> 497. tests/test_overlap_exact.py: m v against
  relativistic momentum, two Boltzmann factors, a merge checked on the problems' own inputs, and formulas undefined at
  the probe points.

### Changed (SimpliPy 0.15)

- **Requires SimpliPy 0.15.1** (`simplipy>=0.15.1,<0.16`; 0.15.1 finds the fittable constants of a formula written
  with a defined function such as `sqrt` or `logn`, which 0.15.0 refused). SimpliPy 0.15 refuses every pre-0.15 rule file, so the
  engine names move with it: the default engine (`load_engine`, `ProblemSource`), the test fixtures and the builders
  use `acj-4-llm_0.15`, SimpliPy 0.15's default rule set (the length-4 analog of `acj-4`; the working names
  `acj2-4-llm` / `acj2-5-4-llm` are retired); training catalogs name their own (for example `acj-5-4-llm_0.15`). The
  frozen draws compile their ground truth with `acj-4-llm_0.15` as well (`draws.DEFAULT_ENGINE`, was `acj-5-4-llm`).
- **lample-charton-v24 and lample-charton-v24-bench are @2**: SimpliPy 0.15's engine, and the content changed on
  main after @1 was published (publishing is forward-only).
- **The holdout fold runs at SimpliPy 0.15's default effort** (`HOLDOUT_EFFORT = None`: the search runs until a round
  finds nothing). 0.14's default and the old pin were effort 4; with 0.15's default the holdout canon is a fixpoint
  that equals the generate path's target canonicalization again, so the fold's first-pass skip is free up to the
  residuals SimpliPy documents (docs/formal.md, L6). Measured: 0 of 2,000 draws of a training prior change on a second call at None
  (2 at effort 4), at the same cost as effort 4 within noise.
- **The tagged target contract spells two forms differently under SimpliPy 0.15** (its canonical form, not
  the rules): a negative power is the reciprocal of the positive power inside the product (`<mul> 1 <div> pow ...
  </mul>` instead of `pow` with a negative exponent), and a negation is a `-1` coefficient in the product instead of
  `neg inv`. Training targets built on SimpliPy 0.15 therefore differ from 0.14-built ones.
- `explicit_constant_placeholders(..., convert_numbers_to_constant=False)` lost its keyword in 0.15; 0.15 never
  converts numerals, so the five calls behave as before.
- Two pinned tagged-canonical specimens (measured on 0.14) spell differently in 0.15's canonical form; they are a
  strict xfail until they are re-pinned after SimpliPy's restructuring or at a later release.
- **A ground truth keeps its `sqrt` as written when the engine defines it.** SimpliPy 0.15 configs may declare
  defined functions (`defined_functions:`: `sqrt`, `cot`, `sec`, `csc`, `acot`, `asec`, `acsc`), which the engine
  reads at their own head, prices as written and evaluates as their definition (`sqrt` as `rootn(u, 2)`).
  `compile_expression`, and with it every catalog truth (`ProblemCatalog.realize`, the set-mode `ProblemSource`,
  the catalog builders), now writes `sqrt u` as `rootn u 2` only for an engine that does not define `sqrt`
  (`token_ops.spell_square_roots`, reading the engine's operators and defined functions through
  `token_ops.written_arity`). With a defining engine a sqrt-bearing truth keeps `sqrt` in `expression`, has no
  root-index `2` in `constants` and is one token shorter per root (`complexity`); its targets, `skeleton` and
  `meta["prepared_normalized"]` are unchanged, bit for bit (a defined head evaluates through
  `engine.to_realization`, as its definition). Engines without the section behave as before. Training generation (the skeleton pool, the training holdout, SymPy simplification)
  still writes `rootn(u, 2)`: the generating vocabulary has no defined heads.

- **Formulas as written** (`tools/catalog_build/as_written.py`, docs/benchmarks.md). A
  curated catalog's `prepared` formula is now its authors' formula with 1:1 renames only: the inputs become
  `v1..vN`, a named constant its number (FastSRB's/SRSD's `c`, `G`, `g`, `alpha`; AI Hilbert's natural units; PhySO's
  mock values; HEP LLM-SR's: each catalog says so in `srbf_changes` and carries the star), sympy's `E` and
  `Symbol('I')` what SimpliPy reads, a two-argument `log(u, b)` `(log(u)/log(b))` and the harmonic sum `harmonic(n)`.
  Nothing is reordered, simplified, expanded or folded; `pi` and `e` stay names (708 prepared formulas spelled pi as
  digits, 104 still do: their authors write the digits). The formula builders' SymPy print path is gone, so is the per-run grouping of drawn values (`g1`, ...):
  a drawn value keeps its own name. The data builders write their formulas the same way (Strogatz keeps `cot`), and
  `written_catalogs.py` rewrites the release's hand-curated catalogs (Korns' 0-based family members from their
  records, FastSRB's constants learned from its own prepared formulas). Measured against the previous catalogs, as
  SimpliPy reads them: 4,948 prepared formulas in 67 catalogs change (571 only in how pi or e is spelled), and ERBench
  SynEq and OEIS change only in spacing; every catalog whose prepared formulas changed is one version above the latest
  published or rendered one (`paths.VERSIONS`, `tags/versions_in_use.json`). The pinned-points truths are compiled as written on SimpliPy 0.15 (Keijzer-8/9,
  cp3-bench F8 and four LLM-Lex functions keep `sqrt` and their written constants; harmonic, erf and besselj
  truths that 0.14 could not compile now exist). SymbolicGPT's three formulas with a square root of a negative
  argument (sgpt-gen-d4-026, -157, -172) have no real value as written and are dropped; one SymbolicGPT bivariate
  formula whose drawn constants make it real on some runs returns. Small sets that need an operator SimpliPy lacks
  are dropped whole: AutoRA's pinned points (7 problems, prospect theory is piecewise; its benchmark goes) and
  McDermott's simulated DyFor series (1). Each drop is in `tags/dropped.json` with its reason, and every
  problem-level change of the rebuild (11 removed, 1 returned, 42 ground truths that now exist, 1 problem whose rows
  changed) in the new `tags/problem_changes.json`, one row per problem (also in count_release.py's report). The
  builders skip a dropped `-points` catalog. A two-argument log stays `(log(u)/log(b))` until SimpliPy has a binary
  logarithm (pending; it changes pricing, not data).
- **The formula gate evaluates the prepared formula as SimpliPy reads it** (`formula_gate.py`): sympy reads the raw
  formula (unevaluated, so it keeps its evaluation order), SimpliPy's infix reader and realization the prepared one;
  they must agree to 1e-8 relative, beyond the formula's own float noise (its change under input moves of 1e-12 and
  1e-10, times ten) on at least 99% of the points. Pinned-points truths are gated against their rows.
  `tests/test_as_written.py` checks every catalog: each prepared formula reads as its raw formula's tree with the raw
  names renamed to inputs or numbers, and no catalog is below a published or rendered version.

### Added

- **Problem types** (docs/benchmarks.md "Problem types"): four types, so that a headline score can weight them
  equally: synthetic, scientific, handcrafted, measured. `tools/catalog_build/tags/problem_types.json` (version 1)
  gives every release problem its type, one row per unit (benchmark, catalog, subset or problem) with its basis (the
  authors' own statement, quoted with its source, for 14,075 problems; the evidence-based type for the 186 without
  one), a rationale and its problem count; `tags/problem_types_release.json` lists every release problem with its type
  (synthetic 10,164, scientific 3,087, handcrafted 696, measured 314). `catalog_tags.py apply` writes each problem's
  `problem_type` (next to its `subset`, so a drawn problem has it in `problem.meta`) and each catalog's
  `problem_types` counts (readable with `catalog_metadata`); count_release.py and the release list carry the counts.
  **The type list replaces the earlier origin tags**: `origin`, `origin_source` and `origin_proposal` are gone from
  tags.json, judged.json and every catalog's `tags` (now `{"tags": [...]}`). The catalogs' bytes change (a line per
  problem and two metadata lines); their versions do not (metadata, like the other tags).
- **`catalog_metadata(ref)`**: a catalog's metadata without its problems (a yaml's `metadata` block read up to its
  expressions, a frozen npz's catalog record from its `_meta` member alone): milliseconds where loading a large
  catalog takes seconds. Every release catalog's metadata now carries `benchmark`, the slug scores are averaged by.
- **The benchmark audit, in tools/catalog_build**: what the rules leave out with
  each reason (`tags/dropped.json`: y = f(x) on one data set; formulas as written); three added sets (the LLM-SR
  oscillators, the Bayesian machine scientist's Rössler series, Brum et al.'s dynamical systems); compilations kept
  whole as published (`residues_2026-11.json`) and their overlap measured (`overlap.py`, `tags/overlap.json`); the
  rule for paper-vs-code conflicts with every instance listed (`tags/rule_applications.json`); stars derived from the
  deviations; the tags "fit only" and "generator in-distribution" and per-problem flags; builder gates (a numeric
  raw-vs-prepared check; a reference ground truth only with a stated reason and an FVU bound); and transcription
  fixes (ERBench's two-argument log, HeuristicLab's AircraftLift, three cp3-bench formulas, PhySO's expansion law,
  HEP LLM-SR's target). tools/catalog_build/README.md describes each step.

- **Frozen draws** (`symbolic_data.draws`, `symbolic-data render-draws` / `verify-draws`, docs/draws.md). Every
  problem of a catalog is drawn once and written to `<root>/<catalog>/repeat-<r>.npz` with a `manifest.json` of
  sha256 sums, for every method, budget, shard and machine to read instead of drawing: a formula problem's fitting
  and held-out points, its per-run values with the ground truth written with them, and a standard normal noise
  vector per side (a noise level `s` gives `y + s * std(y) * noise`, the scalar noise of a `ProblemSource`); a data
  problem's rows of one draw from its pools. Seeds derive from (seed root, catalog, problem id, repeat); one draw per
  problem (repeat 1) by default, with the repeat index kept in the format. A second render writes the same bytes.
  `tools/catalog_build/render_draws.py` renders the release's catalogs.
- **Frozen draws: attempts, so that every draw lets its formula be recognized.** A problem's draw is chosen among
  seeded attempts `k = 1, 2, ...` (attempt `k` from `sha256(seed root, catalog, id, repeat, k)`), which differ only in
  what the benchmark leaves to chance. `CatalogDraws.draw(row, repeat, attempt)` is the interface an acceptance check
  draws through, and `render(..., attempts=...)` / `render-draws --attempts` take an attempts document
  (`symbolic-data/draw-attempts`) naming each checked problem's attempt and its `formula_inherent` flag; records carry
  `attempt`, `checked` and `formula_inherent`, the manifest the per-catalog counts and the document's sha256 and rule.
  symbolic-data does not judge (the evaluation harness does); docs/draws.md states the rule as a deviation from
  every benchmark with random values. `render_draws.py --plan` writes the release's catalogs and frozen ids for the
  check.
- **`ProblemSource.draw(index, rng)`**: problem `index` of a finite catalog drawn from `rng` alone (an entry
  realized, a data problem's pools drawn, a realized problem as stored), the unit the renderer seeds.
- **`holdout_family`** (optional catalog key, `legacy` | `precise`; default `precise` since the change above): the
  holdout FAMILY KEY. The legacy key masks every literal and folds every operator with a `<constant>` operand into its
  other operand. Since pow/rootn carry their exponent as a literal (typed slots), that also strips exponents and root
  indices, and it folds `c/X` into `X`: x^2, x^3, sqrt(x), c/(x+a), a*x+b and exp(c*x) all reduce to the core `x`, so
  every 2-3 term univariate polynomial, every partial-fraction sum and every linear model shared a key with some
  benchmark law.
  `precise` keys a draw by the family its pipeline fits:
  - fittable literals are masked by ROLE (simplipy's `mask_fittable`, the policy that prepares training targets);
    exponents and root indices stay structure;
  - the fold removes a constant only where it reparametrizes affinely (`X+c`, `c-X`, `c*X`, `X/c` -> `X`), maps
    `c/X` -> `inv X` and `c^X` -> `exp X`, and treats additive term signs as spelling (a coefficient is free);
  - one canonicalize-relabel-mask-fold pass over the constant-free prototype, so term order and variable labels no
    longer depend on coefficient values (a pass that loses a variable is discarded);
  - images are standardized over their finite entries with the non-finite ones keyed as a marker (the legacy layer
    zeroes them first, which breaks invariance under `a*f + b` wherever an image is partly NaN);
  - each law also registers the prototypes of two generic-coefficient members (an affine wrap and a seeded redraw of
    its fittable literals), because the canonical form decides by value whether a coefficient factors out.

  Measured on the 29 production holdout pools (6,660 law renderings) with three members per law with redrawn constants
  and one random affine wrap: escaped laws in canonical form legacy 3 -> precise 0; redrawn members 53 -> 0; affine
  wraps 1,660 -> 7. On 20,000 raw draws of a production training prior: held out 6.42% -> 2.80%; univariate
  polynomials with >= 3 terms 100% -> 50% (6 draws), polynomials with >= 3 variable terms 30.5% -> 6.3%, sums of >= 3
  terms of one motif 54.5% -> 3.0%. Cost: 11.7 vs 7.0 ms per probed draw, registration 199 vs 145 s for the 29 pools.
  `legacy` is byte-identical to the key before; a catalog pickled before the key existed loads as legacy. A K-term sum
  of one core with distinct inner constants (a/(x+b) + c/(x+d), sums of exponentials) is still held out wherever the
  single core is a benchmark law: its standardized image equals the core's (the family contains the core by tying the
  inner constants).

- **Data catalogs: problems that hold pools of rows** (`symbolic_data.pools`). A frozen problem whose `meta` carries
  a `test_split` rule holds every row available for fitting (support arrays) and, for `"given"`, the authors' test
  rows (validation arrays); `"none"` means no test split (validation stays empty); `{"random": f}` means the
  authors' procedure is a random split with test fraction `f`, cut anew on every pass (`ceil(f * N)` test rows, as
  scikit-learn counts them). The `ProblemSource` draws at most `n_support` fitting and `n_validation` test rows from
  the pools on every pass, without replacement and in pool order; a pool no larger than its cap is used whole.
  `data_problem(...)` builds such a problem; `draw_from_pools(...)` is the draw. Frozen problems without a split
  rule (materialized formula catalogs, frozen evaluation subsets) are used exactly as stored, as before.
- **`family_affinity`** (optional catalog key, requires `nesting_decay`): the COHERENCE prior, a label prior
  on the depth prior's draw. `{concentration: alpha, families: {name: [operator, ...]}, independent:
  [operator, ...]}`: the function nodes of one expression draw their family from a Dirichlet-multinomial
  (Polya urn) -- the k-th takes family f with probability `(alpha * pi_f + n_f) / (alpha + k - 1)`, `pi_f`
  the family's share of the operator weights, `n_f` the nodes already in f -- and the operator weights
  decide inside a family. `independent` operators (pow and rootn, unary here through their literal
  exponent) keep the independent draw. The tree shape is unchanged and the urn is exchangeable, so every
  family keeps its share on average; alpha -> infinity is the independent draw. Motivation, measured
  2026-11-03 on 11,668 real formulas (1,610 Wikidata defining formulas and 10,058 definition lines from
  16,168 Wikipedia science articles; no benchmark sets): two function nodes of one formula share a family
  87 % of the time against 29 % for independent labels with the same shares (Dirichlet-multinomial MLE
  alpha 0.36, 95 % bootstrap 0.26-0.45); the per-node draw gives 17 %. The families exclude each other
  (log odds ratio of co-presence trig|exp -3.8, trig|log -3.7, exp|log -3.1) while powers travel with all
  of them (square|root +0.85, square|trig +0.41, square|exp 0), hence `independent`. Every counted unary operator must
  be in a family or in `independent` (an omission is an error). Absent = legacy (byte-identical).

## [0.18.0] - 2026-09-03

### Added

- **`unary_mass`** (optional catalog key, default 1.0): the SHAPE dial of the skeleton sampler -- the
  unary multiplicity the tree recursion sees against binary = leaf = 1. Orthogonal to the operator
  weights, which decide which function or operator fills a node of the chosen kind. 0.5 halves the
  mass of "apply a function" at every node.
- **`nesting_decay`** / **`nesting_transparent`** (optional): the DEPTH PRIOR. A unary node in F (every
  unary-effective operator except the transparent ones, default `[neg, inv]`) at chain depth c
  (consecutive F-ancestors directly above it, transparent operators looked through, any binary node
  resets to 0) carries weight `unary_mass * nesting_decay^c`. Sampled by a recursive exact-size draw on
  a depth-indexed count table, so the operator count stays exact and p(skeleton) a product of local
  factors. At `nesting_decay: 1` the draw samples the legacy measure (validated against the prefix
  loop on 3,000 delivered skeletons). Exclusive with `operator_families` / `operator_profiles`.
- **`alternation_decay`** (optional, requires `nesting_decay`): the WIDTH PRIOR. A binary node whose
  class (additive `+ -` or multiplicative `* /`) differs from its parent backbone class (the nearest
  binary ancestor, looked through transparent unaries; a counted unary or the root gives no parent
  class) has its weight multiplied by `alternation_decay`, once per switch. A label prior: the tree
  shape is the depth prior's draw, unchanged, and delta only reweights which binary operator fills an
  already-placed binary node, so `alternation_decay: 1` is byte-identical to the plain depth-prior
  draw. Measured (3,000 delivered skeletons per cell, `w1 = 1/2, gamma = 1/4`): delta 1/2 moves the
  alternation profile of the arithmetic backbone from `alt <= 2` 11% to 28% at 8-11 arithmetic
  operators, delta 1/4 to 48%, with function density, failures, chains and the variable count unmoved.

### Fixed

- **Power-bearing holdout laws register canonicalized.** `infix_to_prefix` spells a power as `**`,
  the engine's simplify rejects that token, and `holdout_family_prototype` swallowed the error and
  registered the prototype of the RAW spelling while the sampler delivers the AC-canonical one: 584 of
  the 1,602 power-bearing laws of the 29-catalog pool were not held out in canonical form (fastsrb
  14/120, feynman 10/100, feynman-bonus 14/20, livermore2 63/150). `**` / `^` are now rewritten to
  `pow` before canonicalization, and the registration paths run strictly: a canonicalization failure
  surfaces as the existing "laws failed to register and would silently train" config error. Every law
  of nguyen and keijzer is now asserted held out in canonical form after registration.

## [0.17.0] - 2026-09-02

### Added

- **`operator_profiles`** (optional catalog key): per-EXPRESSION operator-class profiles for the
  skeleton sampler. A profile `{name?, weight, operators}` is drawn once per expression; nodes then
  sample from its operator subset (`operators` is a list under the catalog's `operator_weights`, or a
  `{op: weight}` mapping with profile-local weights), and the unary/binary tree recursion runs on
  the profile's weight mass per arity class instead of the fixed `(1, 1)` multiplicities, so a
  profile without unary operators grows binary-only trees. Motivation, measured on a training
  prior: the per-node draw dilutes every expression -- 89% of delivered skeletons contain a
  transcendental and 0.9% are single-class, against 45% and 19% for the 656 benchmark laws.
  Without the key the sampler is byte-identical (regression fixture
  `tests/fixtures/skeleton_sampler_legacy.json`).
- **`n_unique_variables_prior`** (optional catalog key): a per-expression prior on the number
  of distinct leaf symbols, truncated to `[1, min(leaves, n_variables)]`. The legacy draw is
  uniform up to the leaf count, so long expressions use most available variables (a training prior: 49%
  of delivered skeletons use 6+ distinct variables vs 12% of the benchmark laws). Absent = legacy.
- **`operator_families`** (optional catalog key, mutually exclusive with `operator_profiles`):
  per-expression operator families with one independent coin each --
  `{name?, p, operators}`, where `p = 1` marks the always-present base (arithmetic). Every
  present family carries the same total weight as the base, uniform within the family, so the
  unary/binary balance is derived rather than tuned; the number of families in an expression is
  fixed per expression whatever its length. By design, priors follow elegant,
  accurate ideas and are only minimally shaped by the benchmark distribution -- the coins
  (pow/root 0.30, trig 0.20, exp/log 0.20, hyperbolic 0.10 in a training configuration) are heuristic and
  rounded to 5%. Every operator the catalog weights above zero must belong to a family (an
  omission is an error, never a silent drop). Absent = legacy (no RNG consumed).

### Changed

- **Cancellation artefacts are rejected.** A drawn skeleton whose simplification removes every
  variable it was sampled with (`x - x`, `x / x`) is resampled instead of delivered. Measured on
  a training prior: 5% of simplified skeletons, delivered as constant functions (mostly the bare `0`)
  on 2.7% of training instances. A skeleton drawn without variables (the constant slot alone)
  is a deliberate constant law and still passes.

## [0.16.2] - 2026-08-31

### Changed
- **The holdout fold skips its opening canonicalization when it is provably the identity.**
  On the generate path the target canonicalization at the sampling site is byte-for-byte the
  call the fold opens with (same mode, effort, max_passes), applied moments earlier -- and
  `simplify` is idempotent, so the fold's first pass re-derived its own input.
  `is_held_out`/`holdout_family_prototype` gain an opt-in `assume_canonical` flag that only
  the generate call site sets, and only when `simplify_mode` equals the holdout canon;
  registration and foreign probes are untouched, so the family key cannot drift by
  construction (golden test: same seed -> identical skeletons, constants and prototypes).
  Measured on 300 real draws of a training configuration: **18.52 -> 25.82 problems/s (+39%)**.
- **`tagged_canonical` takes the consumer's target canon** (`mode=`): a corpus whose prefix targets are permissive-canonical is
  permissive-canonical in the tagged dialect too. `None` (default) keeps the engine-default
  call byte-identical, so nothing changes without the consumer asking.

## [0.16.1] - 2026-08-30

### Added
- **`simplipy_engine_modes`** (optional catalog key; needs simplipy >= 0.14.2): the lazy-loading
  profile handed to `SimpliPyEngine.load(modes=...)`. The corpus worker profile is
  `['f64', 'permissive']` -- f64 is the engine's always-eager construction substrate, permissive
  carries both the target canon and the holdout family key -- and a spawned worker inherits the
  lean profile through pickle. A deferred mode still loads additively on first use, so the key
  can never change an output, only memory and startup time. Absent = the full artifact, and the
  loader is called without the kwarg, so older simplipy keeps working without the key.

## [0.16.0] - 2026-08-30

### Added
- **The target canon is a config choice: `simplify_mode`** on the generative catalog. Data is
  generated FROM the simplified skeleton -- target == data by construction -- so every licensed
  rewrite, including the permissive corpus tier, is sound at this site; the mode is a
  corpus-design decision, never a soundness one. The simplipy 0.14 migration had silently
  inherited `Mode.f64` here when `mode` became a per-call argument; the key restores the choice
  (default `'f64'` = current behavior, no silent drift in either direction), and a regression
  test spies the configured mode into the actual `simplify` call.
- **Noise as a mixture, with an outlier channel** (`sampling.noise` accepts a mapping): a
  `p_clean` point mass, additive/multiplicative components with LogUniform level, and an
  orthogonal outlier channel. One definition for training AND evaluation, applied strictly
  post-accept so the expression prior stays rejection-shaped over clean values. `Problem` gains
  `outlier_mask_support`/`outlier_mask_validation` -- the generative contamination labels -- and
  carries the realized per-instance draw; the scalar `noise:` form keeps its legacy semantics
  untouched.
- **The outlier prior is rebuilt on literature-ruled numbers.** `rate` and `magnitude` become
  named distributions (uniform, loguniform, beta, lognormal); the `[lo, hi]` pair forms still
  parse and mean what they always meant -- verified byte-identical against the pre-change module
  over 600 instances. `scale: neighbour` measures magnitude against what the nearest neighbour
  in x fails to predict (the previous residual-sigma ruler put outliers at a median of ~3,000
  sigma; robust statistics places them at 1-25). `sign` becomes a per-problem property drawn
  once, and `min_count` conditions the realized count on being at least one by redrawing, not
  clamping.
- **Domain-aware support oversampling**, opt-in via
  `sample_strategy['support_oversampling_max']` (default 1 = the previous loop, pinned
  byte-identical by golden rng-consumption hashes): a failed try doubles the per-try draw in one
  sampler call and keeps the first n in-domain rows, instead of requiring every row of a draw
  in-domain at once.
- **`token_ops.tagged_canonical(engine, expression)`** -- simplify IN the tagged dialect. 796 of
  3,628 curated-catalog expressions canonicalize differently between dialects, so a tagged
  canonical target cannot be obtained by converting the prefix canonical; the counterexample is
  pinned in the tests.

### Changed
- **simplipy 0.14 migration.** The removed `engine.parse` becomes `read_infix` -- the same raw
  reader renamed, tolerant of unknown vocabulary and spelling-preserving, reproduced
  byte-identically over all 6,780 curated prepared expressions and every frozen SymPy output.
  The `normalize_*` walks move HERE, consumer-side, into `token_ops`: recorded expressions and
  constants are concrete ground truth, and the decontamination key must be stable across engine
  artifacts, so neither may canonicalize through the engine's AC state.
  `masking.mask_values_keep_structure` becomes `mask_fittable`. Engine defaults, v24 catalogs
  and test fixtures pin `acj-4`. simplipy pin: `>=0.14.1,<0.15`.
- **The holdout is ONE family key, used identically by both sides.** An adversarial review
  reproduced seven leak classes -- worst, 64 of fastsrb's 120 laws never registered at all, and
  the literal-affine family of every registered law trained. `holdout_family_prototype`
  (literals masked -> engine AC-canonicalization -> variable relabeling to a fixpoint ->
  constants folded out) is now THE key for registration and probing, so fold-order asymmetry
  cannot exist by construction. Registration desugars `sqrt` before deriving prototypes; a
  declarative pool that drops ANY law raises with the law list instead of warning; holdout
  images are standardized before rounding, with a positive log-scale grid for half-domain
  respellings. fastsrb registers 120/120 laws as 79 canonical families (was 56 laws as 33
  spellings); over-rejection 0.30% at 2.9 ms/probe, all 13 of the review's leak probes rejected.
- **The holdout fold simplifies BEFORE masking, at permissive/effort=4.** Mask-first replaced
  every literal with a symbolic `<constant>`, so the AC core could not do exact rational
  arithmetic: `x + x == 2x`, `x * x == x^2` and `2(x+1) == 2x+2` each split one family into two
  prototypes, and a draw of one spelling escaped a holdout registered under the other. The
  fixpoint loop re-masks on every pass, so literals the simplifier introduces are masked too.
  The `'__unevaluable__'` sentinel is retired: it fingerprinted the grid, not the law -- 2 keys
  caused 137 of 252 rejections (4.57% of ALL draws) for a reason unrelated to any benchmark
  overlap. 0.94 ms per prototype, ~5% of the per-instance generation budget, O(1) in pool size.
- **Generation is 17x faster single-core** (2.2 -> 37.5 delivered instances/s on the v24
  catalog; the 8-worker flash-ansr pipeline reaches 182): the independent-dimensions support
  draw is vectorized, a 32-row probe block decides a draw before the full box is paid for, and
  all max_tries boxes are drawn and probed in one expression pass with first-valid-in-order
  selection. The accepted-sample distribution is unchanged (golden pins; 500-instance
  distribution spot-check within noise) -- only the rng call schedule moves, where stated.
- **Every literal of an expression is drawn independently.** A mixture `literal_prior`
  resolved its component once per CALL, so `literal_prior(size=n)` handed an n-constant
  expression n values from a single component -- an expression could never mix an integer
  from a `choice` component with a float from a `rounded` one, although the skeleton
  sampler's per-leaf contract says each literal is its own draw. `build_iid_prior_callable`
  (also exported) resolves the component per VALUE. `build_prior_callable` keeps the
  per-call semantics for priors that genuinely share one regime across a draw.

  One consequence is speed: with a per-value mixture, one `size=n` call is identical to n
  `size=1` calls, so `_first_valid_box` draws every box's constants in a single call.
  Measured on the v25 prior over 300 problems x 5 reps: **32.24 -> 18.33 ms/problem
  (1.76x)**, with non-overlapping rep ranges. Literal marginals are unchanged (KS p=0.59
  against the previous builder; a same-builder control gives the same p-value spread).

  The rng call schedule changes, so a fixed seed yields a different sequence and the
  default-path golden pin in `tests/test_support_oversampling.py` is re-captured.

- **Realized data is stored and judged at float64** (BREAKING for distribution
  reproducibility). Every realized array -- support X, targets y, noisy targets, sampled
  literals -- now carries `symbolic_data.numeric.STORAGE_DTYPE`, which is `float64`. The
  f32 grid the generator used to snap to existed for one reason: the consumer's boundary,
  flash-ansr's support tensors and its 32-bit `<ieee754>` constants format. That boundary
  is gone -- flash-ansr serializes constants as 8 IEEE-754 bytes at binary64 -- so the snap,
  the f32 validity bar and the f32 overflow rejection go with it.

  Two consequences worth naming, both measured:

  - **The `rounded` literal prior works again.** `rounded_dist` exists for
    description-length control -- an unrounded float64 draw denotes a rational with a
    ~17-digit numerator. The f32 snap silently undid it: a draw of `1.01139` was stored as
    `1.011389970779419`, and `substitute_constants` recorded THAT into the expression.
    Measured on the v24 float branch, **98.31% of literals changed spelling** and the mean
    literal `repr` ran **10.79 -> 18.09 characters**; over the full 50/50 float/integer
    prior that is ~49% of all literals (integers survive the snap exactly).
  - **`tools/audit_finite_fraction.py` and the sampler now agree.** The tool measured
    `finite_fraction` in float64 while `catalog.py` rejected points in float32, so the
    shipped metadata over-estimated the realizable fraction and undersized the oversampling
    budget for exactly the extreme-magnitude entries. Closed for free -- the tool needed no
    change, the bar moved to meet it.

  Acceptance widens: points a partial-domain expression could not realize at f32 are
  realizable now (`exp(60x)` is finite across all of [0, 10] at binary64, where the f32 bar
  kept only the ~15% low-x slice), so the accepted sequence for a given seed diverges. RNG
  CONSUMPTION does not change -- verified against the pre-change tree, byte-identical next
  draw on all three pinned seeds -- so this is a change of which draws are accepted, not of
  the stream. The rejection guard itself stays, at the f64 boundary: a multiplicative noise
  draw and the outlier shove multiply, and can still carry a finite target out of range.

- **Frozen `.npz` catalogs are not rebuilt** and stay float32. Rebuilding
  would move every stored value by up to one f32 ulp and invalidate every number ever
  published against them. Catalogs written from now on record `storage_dtype` in their
  `_meta` blob and expose it as `ProblemCatalog.storage_dtype`; an absent marker reads back
  as `"float32"`, so a mixed corpus is detectable rather than silent.

### Fixed
- **A lambdified bigint no longer kills a worker.** `lambdify` folds pure-integer subtrees into
  arbitrary-precision Python ints, and numpy ufuncs refuse them (three separate streaming-worker
  deaths in one training run: `exp`, `sinh`, `cosh`). `safe_f` catches the refusal and returns
  all-NaN -- the universal reject signal -- the four direct call sites route through the same
  contract, and the holdout key maps an all-NaN image to a sentinel BEFORE its nan->0 fill,
  which would otherwise collide with a genuine zero image.
- **The `dtype != float32` gate made rootn extinct.** Any tree containing an f64-upcasting
  realization was silently rejected on every draw: rootn ran at a 1/149 skeleton realize rate
  and 0.8% of delivered instances for that reason alone, not because of its domain (now 35.4%,
  against a 37.2% canonical-skeleton rate). Retired with the f32 boundary.
- **Priors and catalogs survive a process boundary.** A spawned data worker receives its source
  by pickle, and both compiled `skeleton_codes` and the mixture-prior closures refused. Mixtures
  are now a picklable `_MixturePrior` object (per-call vs per-value is data on the object);
  `skeleton_codes` drops on `__getstate__` and rebuilds on arrival. Measured: pickle 25 ms /
  1.6 MB, unpickle + recompile 48 ms.

## [0.15.0] - 2026-08-11

### Changed
- **Typed slots are now STRUCTURAL** (BREAKING for distribution reproducibility). A
  slot-bearing operator exposes only its growing seats to the tree walk (effective arity =
  arity - 1 -- exactly the retired hyper-operators' semantics: `pow3` was unary because the
  exponent lived in the name), and the slot literal is written in at placement time.
  Previously the walk grew a full subtree in the slot seat and a post-pass tore it out,
  deleting every operator inside: the shipped operator-count distribution was the drawn one
  smeared downward (at the v24 prior: mean 3.2 operators deleted per tree, drawn-17 trees
  kept 17 operators only 37% of the time). The drawn `n_operators` is now realized exactly
  (probe: 27.5% shipped at k=17 vs 27.6% configured), no work is grown to be discarded, and
  pow/rootn density is essentially unchanged (~0.100 vs ~0.099 of operator tokens).
  Skeleton corpora generated with 0.14.0 are not distributionally comparable.

## [0.14.0] - 2026-08-11

Generation-2 release: the generative pipeline moves to the current simplipy engine family
(`acj-*`, binary `pow`/`rootn`) and yields concrete expressions.

### Added
- **Typed argument slots** (`typed_slots` catalog key): a chosen argument of a chosen operator
  (the `pow` exponent, the `rootn` index) is drawn from a configurable literal prior instead of
  the general subtree sampler — which would otherwise fill it with arbitrary subtrees like
  `rootn(x, tanh(y))` that the `rootn` contract rejects. The retired hyper-operator vocabulary
  encoded this constraint in operator names (`pow2`..`pow5` were unary); on the binary
  vocabulary it lives in the generator. Slot specs validate fail-closed (unknown operator,
  arity < 2, bad argument index, missing prior).
- **`choice` and `rounded` literal distributions.** `choice` samples an explicit weighted value
  set (weights validated: finite, non-negative, matching length; float64 out regardless of the
  input dtype). `rounded` draws from a base distribution and rounds each draw to a sampled
  number of decimals — by default uniform over 1..the draw's own shortest-round-trip precision —
  so literal description length spans coarse to full precision instead of pinning at float64's
  ~17 digits. Non-finite draws pass through; `-0.0` normalizes to `0.0`.
- **`lample-charton-v24` / `lample-charton-v24-bench` catalogs**: the generation-2 training
  prior on the 23-operator vocabulary (`acj-4-3`), with typed exponent slots (integers
  ±2..±10 with linearly decreasing weights; `pow` also draws rounded float exponents), a mixed
  integer/rounded-float literal prior over the ±10 numeric vocabulary, and per-class operator
  rates carried over from v23 (`*` / `/` absorb the retired `mult_k`/`div_k` mass). The
  `-bench` twin differs only in `simplify: false`: a benchmark corpus must not sit at the
  simplifier's own fixed point.
- `token_ops.desugar_sqrt`: curated formulas and SymPy's printer spell the square root as
  `sqrt(...)`, which the current vocabulary has no operator for (the engine's parser passes
  unknown names through as bare tokens); both parse paths now rewrite it to `rootn(u, 2)`.

### Changed
- **Generative catalogs yield EXPRESSIONS, not templates** (BREAKING). Constant leaves
  materialize as concrete numeric literals drawn from `literal_prior`; there is no
  `<constant>` placeholder and no masking step in generation. Which literals a model must
  abstract into a fittable parameter depends on that model's numeric vocabulary, so masking is
  the consumer's decision (`simplipy.masking` provides the policies). The retired `mask`
  catalog key is rejected loudly (`ValueError`) rather than silently ignored — silently
  ignoring it would generate an unmasked corpus for a config that declares masking. Holdout
  decontamination is unaffected: skeleton hashing normalizes numerals to `<constant>` on both
  sides, so a concrete corpus still matches placeholder-form held-out structures.
- **Only explicit `<constant>` tokens are fittable.** All `explicit_constant_placeholders`
  call sites now pass `convert_numbers_to_constant=False`. Previously digit-only literals —
  including small integer exponents — were silently re-templated into fittable constants and
  resampled at data time, and the count mismatch against skeleton normalization made
  ground-truth substitution fail intermittently (`IndexError`).
- **The default engine is `acj-4-3`** (`ProblemSource`, `compile_expression`); the `dev_7-3`
  defaults were dead on simplipy >= 0.12. The undocumented `engine:` ProblemSource config key
  is renamed to `simplipy_engine`, matching the catalog schema.
- Engine `simplify` calls request `form='explicit'` (simplipy >= 0.12 defaults to its tagged
  n-ary dialect, which the prefix consumers reject) and drop the removed `inplace` keyword.
- The curated evaluation path masks via
  `simplipy.masking.mask(tokens, engine, mask_values_keep_structure)`: value-position literals
  become `<constant>` while exponent / root-index literals stay visible (structure, not
  fittable constants). `engine.mask()` no longer exists in simplipy >= 0.12.
- Dependency floor: `simplipy>=0.12` (the shipped catalogs only load there; the declared floor
  and the shipped assets are coherent again).

### Fixed
- **A call-signature `TypeError` inside skeleton simplification now propagates** instead of
  being wrapped as a retryable no-valid-sample failure. Twice in this project's history a
  removed simplify keyword produced an infinite full-CPU rejection loop (the 0.13.0
  `max_pattern_length` floor; the simplipy 0.12 `inplace` removal) because a programming
  error was treated as a rejectable sample. That class is now structurally closed, in both
  the SimpliPy and SymPy branches.
- Ground-truth metadata for concrete skeletons: with zero sampled literals the tokens ARE the
  ground truth; the placeholder-substitution path runs only for frozen placeholder-form specs.
- SymPy-mode simplification (`simplify: 'sympy'`) keeps concrete literals, matching the
  SimpliPy branch (it previously re-templated them into placeholders).

### Removed
- The generation-1 catalogs `lample-charton-v23` and `v23-val` (hyper-operator vocabulary,
  which simplipy >= 0.12 no longer serves) leave the repo, together with the test that
  resolved `v23-val`. Their pinned, revision-locked manifest entries keep resolving for the
  legacy stack (`symbolic-data < 0.14` with `simplipy < 0.12`), so no installed pair breaks;
  the publish tool preserves hosted entries it no longer finds locally.

## [0.13.0] - 2026-07-26

### Added
- **Masking is now an explicit, optional step — ON by default.** `LampleChartonCatalog`
  (constructor / `from_dict` / `from_config` key `mask`) masks sampled skeletons after
  simplification (`engine.mask`: numeric literals relabelled to `<constant>` + operand
  sorting), and `compile_expression` gained the same `mask` keyword for the catalog
  evaluation path. This restores the catalog contract (masked, normalized skeletons) that
  silently drifted when simplipy 0.9 carved masking out of `simplify`: under simplipy >= 0.9
  the sampler had been emitting UNMASKED skeletons (folded literals survived as literal
  tokens instead of fittable `<constant>` placeholders). Masked skeletons are terminal and
  never re-fed to `simplify`. Set `mask: false` to reproduce the unmasked 0.12.x-on-simplipy>=0.9
  behavior.

### Changed
- **Skeleton simplification is now unrestricted** (BREAKING for distribution reproducibility,
  in lockstep with simplipy 0.10.0's removal of the `max_pattern_length` knob). The generative
  sampler and the catalog evaluation path previously capped rule application at pattern length
  4; rule application now always considers every pattern in the loaded ruleset, so freshly
  generated skeletons can simplify further (e.g. dev_7-3's length-5..7 rules now fire during
  sampling). To reproduce the historical capped distribution byte-for-byte, install
  `symbolic-data<0.13` with the matching-era simplipy. Calling the removed keyword against
  simplipy >= 0.10 raised `TypeError`, which the sampler's rejection loop retried forever —
  0.13.0 is therefore also the compatibility floor for simplipy >= 0.10.

## [0.12.4] - 2026-07-10

### Fixed
- **Per-point rejection is float32-storage-aware**: validity is now judged after casting to the
  STORAGE dtype (float32), so points whose y is finite in float64 but overflows float32 (e.g.
  fast-growing integer-sequence formulas near their support edge, found via two ERBench OEIS
  entries) are rejected like any invalid point instead of shipping as `inf` in the frozen
  Problem arrays. The accepted sample remains the declared distribution conditioned on the
  (float32-)valid domain; `meta.finite_fraction` discloses the fraction as before.

## [0.12.3] - 2026-07-10

### Fixed
- **Holdout registration hardening** (adversarial review of 0.12.2, three verified findings):
  (1) frozen problems may declare `meta["alternate_renderings"]` (v-infix) and every rendering
  joins the structure layer -- previously the textbook Planck form evaded BOTH holdout layers
  because only the log-stabilized stored rendering was registered (executed probe: 12/13
  standard-form laws held out, naive Planck NOT; now 13/13 + 4 alternates). (2) The
  `register_holdout_pool` tail now binds each prototype's OWN variable width (mirror of the
  `is_held_out` binding), so laws wider than the registering catalog keep their functional-image
  layer instead of a swallowed NameError silently dropping it. (3) Image-registration failures
  and reference problems contributing nothing now WARN instead of passing silently.
- **`Problem.from_data` rejects invalid reference baselines**: non-finite `y_reference_*` values
  (e.g. a float32-range overflow from a non-log-space law rendering) and `y_reference_*` on a
  black-box problem (`gt_kind="none"`) now raise instead of shipping inconsistent records.

### Changed
- **`first-principles` catalog REPUBLISHED (same-day correction of the initial v1 publish, no
  downstream consumers existed):** the initial artifact stored the masked skeleton
  (`<constant>` placeholders) in `Problem.expression` with a misaligned constants list; the
  corrected artifact stores the concrete literal-token expression + parse-order constants (the
  realize-path convention; verified: 13/13 expressions evaluable and reproducing
  `y_reference_support` to <1e-5 rel), plus `meta.prepared_infix` (registry identity in the same
  parse space as yaml catalogs) and `meta.alternate_renderings` (planck textbook, rydberg
  log(1/.), schechter product form, bode base-2 pow form; each numerically verified equivalent
  on its finite domain). An independent BLIND re-derivation from the raw PMLB data confirmed all
  13 law forms, constants, and FVUs before republication.

## [0.12.2] - 2026-07-10

### Fixed
- **Frozen catalogs now register as holdout pools**: `GenerativeCatalog.register_holdout_pool`
  derived prototypes by iterating catalog `entries`, which a FROZEN (materialized `.npz`)
  `ProblemCatalog` does not have -- registering one silently held out NOTHING. Prototypes now come
  from each stored problem's skeleton (falling back to normalizing its expression tokens);
  black-box (`gt_kind="none"`) problems contribute nothing, by definition. Closes the
  decontamination hole for measured-data catalogs ahead of the first frozen import
  (`first-principles`).
- **`Problem.from_data` normalizes reference predictions**: `y_reference_support` /
  `y_reference_validation` are now coerced to float32 column vectors (like their `y`
  counterparts) and shape-checked, instead of surviving to the npz as raw float64 1-d arrays.

### Added
- `first-principles` catalog (published to HF): the SRBench-2.0 phenomenological track -- 13 PMLB
  `first_principles_*` measured/frozen datasets (MIT) with refit reference laws from
  EmpiricalBench (Cranmer 2023), MvSR (Russeil et al. 2024), and Bazin et al. 2009; all entries
  `gt_kind="reference"`, all points support (no validation split), reference predictions in
  `y_reference_support`. Builder: `tools/build_first_principles.py` (deterministic; fitted
  constants recover h/k, 2h/c^2, R_inf, G, R). Vendored inputs under
  `assets/upstream/pmlb_first_principles/` (NOTICE inside).

## [0.12.1] - 2026-07-10

### Changed
- **Adaptive oversampling for per-point rejection**: the first draw oversizes by the entry's
  disclosed `meta.finite_fraction` (when present) and top-up batches oversize by the observed
  valid fraction (25% margin, budget-capped) — partial-domain entries typically collect all
  points in one or two evaluation rounds instead of ~1/f iterations. Distribution unchanged
  (i.i.d. points; only batch sizing differs).

## [0.12.0] - 2026-07-10

### Changed
- **Per-point rejection sampling** in `ProblemCatalog.realize`: invalid (non-finite) points are
  rejected individually and topped up, instead of rejecting the whole n-point draw. The accepted
  sample is DISTRIBUTIONALLY IDENTICAL (points are i.i.d. and validity is per-point, so the
  all-valid conditioning factorizes): the declared per-variable distribution conditioned on the
  expression's valid domain, under both modes. Removes the exponential cost (f^-n vs 1/f) that
  exhausted `max_trials` for partial-domain entries; a 200x draws cap keeps degenerate entries
  (f ~ 0) on the honest placeholder path.

### Added
- `tools/audit_finite_fraction.py`: per-entry MC estimate of the valid-domain fraction f, written
  into entry meta (`finite_fraction`, plus `low_validity: true` below f = 0.05) as the standing
  disclosure that sampling follows the conditional law; report-only for published catalogs.

## [0.11.0] - 2026-07-09

Optional-ground-truth schema (the benchmark-import program's P0): real-world and black-box
problems become first-class citizens alongside synthetic ones.

### Added
- **`Problem.gt_kind`**: `"exact"` (synthetic GT that generated y) | `"reference"` (the
  historically accepted law accompanying real measurements — stored in the SAME
  expression/skeleton fields, so every existing consumer works unchanged) | `"none"`
  (black-box). Inferred from skeleton/expression presence when omitted (0.10-era dicts and
  call sites keep working); validated in `__post_init__`; placeholders exempt. Round-trips
  through `to_dict`/`from_dict` and frozen `.npz` catalogs (legacy blobs load with inference).
- **`Problem.from_data(x, y, ...)`**: measured-data constructor. Convention: the measured `y`
  IS the fitted target (`y_*_noisy` are copies; `noise=None` = unknown); variables default
  `x1..xd`; a given `expression` best-effort derives the skeleton via simplipy so
  decontamination and recovery metrics keep working for reference problems.
- **Reference-law predictions**: optional `y_reference_support` / `y_reference_validation`
  arrays on `Problem` (the catalog owns the reference expression and precomputes its
  predictions; downstream derives reference-relative metrics without re-evaluating
  expressions). Persisted in frozen `.npz` catalogs when present.

### Fixed
- **Holdout mirror fixes** (same two defects as flash-ansr): `is_held_out` now accepts and
  forwards `n_variables` (foreign skeletons no longer NameError into a false "held out");
  holdout hash keys are canonicalized via `simplipy.normalize_skeleton` (variable renames and
  numeric literals no longer defeat — or leak through — the exact-match layer).
- Structural source filters (`n_variables`/`max_variables`) are vacuous for problems without a
  skeleton instead of comparing against a meaningless 0.
- `mask_unused_variable_columns` is a no-op without skeleton tokens (previously it zeroed
  EVERY column — destroying black-box inputs).

### Compatibility
- Reading old artifacts is unchanged. `.npz` catalogs written by 0.11.0 require
  symbolic-data ≥ 0.11.0 to read (the scalar blob gains `gt_kind`). Never re-save a published
  frozen catalog in place (forward-only policy: its sha256 would change).
- Declarative yaml catalogs remain synthetic-only by design; measured-data catalogs are
  frozen artifacts (`Problem.from_data` → `ProblemCatalog.from_problems` → `save(.npz)`).

## [0.10.0] - 2026-07-01

Post-release audit round: one breaking API harmonization plus internal
performance/clarity work. No behavior change to sampling, decontamination, or ground-truth values.

### Changed
- **BREAKING: `LampleChartonCatalog.load(directory)` returns the catalog object only** (was
  `(config_dict, catalog)`), consistent with `ProblemCatalog.load`. Read the config separately via
  `load_config(<dir>/catalog.yaml)` if you need it. Internal callers are updated; there is no
  deprecation alias.

### Performance
- **HF manifest is memoized** per `(repo, filename)` in `resolver.fetch_manifest`: a declarative
  `ProblemSource` resolves 2-3x per build, and the manifest was re-downloaded + re-parsed each time.
  Only successful (non-empty) fetches are cached, so a transient network failure can still recover.
- **`LampleChartonCatalog.split` is O(n)** (was O(n^2)): membership tests use `set`s instead of
  scanning the train/test key lists.
- **`sample_skeleton(new=False)` caches the indexable skeleton tuple** and rebuilds it only when the
  skeleton set size changes, instead of materializing `tuple(self.skeletons)` on every draw (the
  streaming resample path calls this once per sample).

### Internal
- Named the previously-inline sampling defaults (`_DEFAULT_MAX_TRIALS`, `_DEFAULT_GENERATE_N_SUPPORT`,
  `_DEFAULT_SET_N_POINTS`) in `source.py`.

## [0.9.5] - 2026-07-01

### Changed
- **Curated (declarative) `realize` now surfaces the CONCRETE ground truth.** `RealizedExpression`
  for a curated entry carries `expression` = the actual formula (its literal constant values intact)
  and `constants` = those values, matching the generative catalog, instead of leaving `expression` as
  the masked skeleton and `constants` empty. `skeleton` remains the masked structural / recovery form.
  So `Problem.expression` / `constants` (and downstream `ground_truth_infix` / `ground_truth_prefix`)
  are now the exact curated formula, not a `<constant>`-masked skeleton.

### Fixed
- **Decontamination keys off `problem.skeleton`, not `problem.expression`.** Matching the exclusion
  keys (which are built from skeletons) and the method's own docstring; this keeps holdout matching
  structural now that a realized `expression` can be the concrete formula (whose parsed structure
  differs from the simplified skeleton). Behaviour for generative sources is unchanged
  (`normalize_skeleton` of the concrete expression and of the skeleton agree there).

## [0.9.4] - 2026-07-01

### Fixed
- **Excluding a frozen (materialized) `ProblemCatalog` now actually decontaminates.** A frozen catalog
  holds realized Problems in `.problems`, so `iter_expressions()` yields nothing -- `ProblemSource`
  holdout key extraction now keys off `.problems` for a frozen excluded catalog instead of silently
  producing zero exclusion keys (a silent decontamination no-op). `iter_expressions()` on a frozen
  catalog now raises a clear `TypeError` pointing at `.problems` rather than returning empty. Adds the
  first direct test of the declarative realize path.

## [0.9.3] - 2026-07-01

Post-release audit cleanup (mechanical fixes; no public API change).

### Fixed
- `sample_data` accepts a scalar (Python-`float`) evaluation result (float32-coerced) instead of
  silently discarding the sample; `safe_f` guards a 0-d / empty result before indexing.
- `get_distribution` validates its `name` / `base_dist_name` / `param_samplers` keys with a clear
  `ValueError`; `apply_on_nested` (config IO) recurses into dicts/paths nested inside list values.
- Removed a dead, drift-prone duplicate `codify`, two stray debug `print`s (holdout / sample_skeleton
  paths), and reconciled an abstract-vs-concrete `sample_skeleton(new=...)` default; docstring fixes.

## [0.9.2] - 2026-07-01

### Fixed
- **`LampleChartonCatalog.iter_entries` no longer defaults to an unbounded stream.** The default
  `method` is now `"iterate"` (matching `Catalog.iter_entries`), so `list(catalog.iter_entries(rng))`
  is BOUNDED on a catalog with a fixed skeleton set instead of hanging forever, and an OPEN catalog
  with neither a fixed set nor a `size` raises a clear `ValueError` (pass `size=N`, or
  `method="procedural"` for an explicit unbounded training stream). `ProblemSource` is unaffected (it
  passes `method` explicitly per mode).

## [0.9.1] - 2026-07-01

Post-release audit fixes (no API change).

### Fixed
- `ProblemCatalog.realize` now raises `CatalogEntryError` (which the source turns into a placeholder)
  instead of an uncaught `KeyError`/`ValueError` when an entry's per-variable spec is missing or
  malformed, so a single bad entry no longer aborts catalog iteration.
- README quickstart corrected: the curated catalogs are Hugging Face artifacts (network on first use,
  then cached), not bundled package data.

## [0.9.0] - 2026-06-30

Completes the family's by-name catalog transition + a terminology cleanup.

### Added
- **`register_holdout_pool` accepts declarative catalogs + by-name/HF refs.** A training catalog can
  now hold out the canonical (declarative) `fastsrb` benchmark by name, not just a saved skeleton-pool
  directory: a string ref resolves via `build_catalog` (name[@version] → HF, config path, inline), a
  directory still loads as before, and a declarative `ProblemCatalog`'s structural prototypes are
  derived from its expressions in the training catalog's space (variables canonicalized).

### Changed
- **Saved-catalog default filename `skeleton_pool.yaml` → `catalog.yaml`** (`LampleChartonCatalog.save`/
  `.load`). Breaking for loaders of pre-0.9 saved directories by the old name; the family now resolves
  catalogs by name, so nothing depends on the legacy filename.
- Added a package `__version__`; purged the term "skeleton pool" from source + docs (the public API has
  been `LampleChartonCatalog`/`ProblemSource`/`load_catalog` since 0.6; this finishes the prose/CLI/docs
  and drops a legacy `skeleton_pool:` config-key unwrap).

## [0.8.0] - 2026-06-30

Catalogs become **pure Hugging Face artifacts** (not bundled in the wheel), the curated **v23**
catalogs are published, and any catalog — declarative or generative — resolves **by name**.

### Added
- **Resolve generative catalogs by name/path.** `build_catalog(ref)` / `ProblemSource({"catalog": ref})`
  now resolve a string ref (local path or HF `name[@version]`) and dispatch on content: a `type:` spec
  builds a `GenerativeCatalog` — **open** (on-the-fly), or **frozen** if it carries inline `skeletons:`
  — while anything else is a declarative `ProblemCatalog`. `from_config` makes `holdout_pools` optional
  and loads optional inline `skeletons:`.
- **Two v23 catalogs published to the HF assets repo:** `v23-val` (the 1000-skeleton frozen validation
  set, a single self-contained generative spec) and `lample-charton-v23` (the open v23 training recipe).
  Resolve with `ProblemSource({"catalog": "v23-val"})` / `"lample-charton-v23"`.
- **Skeleton-level, variable-canonical decontamination.** `ProblemSource` `holdouts: [{exclude: <ref>}]`
  now drops a problem whose *skeleton* (constants collapsed and variables canonicalized via
  `normalize_skeleton`, e.g. `v1.. -> x1..`) matches the excluded catalog — which may be declarative
  (FastSRB) or generative (v23-val), so cross-namespace decontamination is leak-safe. This replaces the
  internal "skeleton pool" holdout for training generation.

### Changed (breaking)
- **Catalogs are HF-only (pure-HF).** The curated catalogs no longer ship in the wheel; a bare `name`
  resolves only via the HF manifest (network on first use, then cached). The vendored package-data
  offline fallback (`resolver._vendored_path` / `vendored_fallback`) is removed — pass an explicit
  local path for offline use.

### Fixed
- A **frozen** generative catalog in `set` mode now iterates its fixed skeleton set **once** (bounded);
  previously it streamed unbounded, so `list(ProblemSource("v23-val"))` would never terminate despite a
  finite `size_hint`, and a fully-excluded source looped forever.

## [0.7.2] - 2026-06-30

Lets a downstream trainer consume a *saved fixed* generative catalog (a held-out validation pool
loaded from disk) through `ProblemSource`, not just an on-the-fly generator.

### Added
- **`ProblemSource` accepts a pre-built `Catalog` instance** as `config["catalog"]` (a
  `GenerativeCatalog` instance -> generate mode), so a consumer can hand it an already-loaded
  catalog (e.g. `LampleChartonCatalog.load(dir)`) instead of only a config dict / ref.

### Changed
- **`GenerativeCatalog.iter_entries(size=None)`** now streams via `sample_skeleton(new=False)`: an
  EMPTY catalog generates a fresh skeleton each draw (training-time streaming), while a PRE-LOADED
  catalog samples from its existing fixed skeletons (a saved validation pool) -- restoring the old
  worker's `sample_skeleton()` default. (It previously forced `new=True`, which would wrongly
  generate fresh skeletons for a loaded pool.)

## [0.7.1] - 2026-06-30

### Added
- **`ProblemSource.catalog`** -- public accessor for the `Catalog` the source samples from (built
  lazily, cached). Lets a consumer that also needs the catalog directly (e.g. a trainer harvesting
  raw skeletons for prompt features) share the source's single catalog instance -- one simplipy
  engine -- instead of constructing a second one.

## [0.7.0] - 2026-06-30

Adds the training-time generation knobs a downstream trainer needs so it can consume a
`ProblemSource` directly (yielding `Problem`s) instead of reaching past it into the catalog's
low-level samplers. Additive; no breaking change.

### Added
- **`sampling.n_support: prior`** (generative catalogs only) -- draw the per-sample support size
  from the catalog's own `n_support_prior` (variable support sizes, the training pattern) instead of
  a fixed count. Requires `n_validation: 0`: every realized row is support, no validation split. The
  distribution is the catalog's existing `sample_data(n_support=None)` path, unchanged; it errors on
  a declarative catalog (no support prior).
- **`ProblemSource.max_n_support`** -- upper bound on a sampled support size (a generative catalog's
  configured support maximum, else the fixed `n_support`); lets a consumer pre-size buffers.

## [0.6.0] - 2026-06-30

Generalizes the catalog abstraction: a `ProblemSource` now samples from a **`Catalog`**, which is
either a declarative `ProblemCatalog` or an on-the-fly **`GenerativeCatalog`**. The procedural
skeleton engine is no longer a private `SkeletonPool` hidden behind a special `generator:` mode;
it is a first-class, public generative catalog (`LampleChartonCatalog`) that produces fresh
expressions and that flash-ansr (training + prompt features) and srbf (sampling baselines) can
consume directly. (0.5.0 hid the engine entirely; two first-party consumers genuinely need a public
generation API, so 0.6.0 exposes it cleanly as a catalog rather than re-exposing the pool.)

### Added
- **`Catalog` (abstract base)** -- the level-1 thing a `ProblemSource` samples from: supplies
  expressions and realizes each into raw `(X, y)` via its intrinsic sampling (`iter_entries` +
  `realize`). `ProblemCatalog` (declarative) and `GenerativeCatalog` (on-the-fly) both implement it.
- **`GenerativeCatalog` + `LampleChartonCatalog`** -- a public generative catalog that grows random
  unary-binary operator trees (the Lample-Charton recipe). Streams fresh skeletons unbounded
  (`iter_entries(size=None)`) or yields a finite reproducible set (`size=N`); exposes raw
  `sample_skeleton(...)` for structure-only consumers (prompt-term harvesting, sampling baselines).
- **`build_catalog(spec)` + `register_generative_catalog(name, cls)`** -- a string/path resolves to a
  declarative `ProblemCatalog`; a mapping with a `type:` key resolves to the registered generative
  catalog. Third parties can register their own generators.
- **`RealizedExpression`** -- the catalog's intrinsic output (`n_points` of `(X, y)` + ground truth),
  which `ProblemSource` splits/noises into a `Problem`.
- **Unbounded streaming generation.** A generative source without `size` streams `Problem`s forever
  (the training-time mode); `size_hint()` is `None`.

### Changed
- **`ProblemSource` config: `catalog:` replaces `generator:`.** A string/path `catalog:` is a
  declarative set; a mapping `catalog: {type: lample_charton, ...}` is generative. The number of
  expressions to draw moves to `sampling: {size: N}` (usage policy); `generator:` is gone.
- **Shared exceptions** live in `symbolic_data.errors` (`NoValidSampleFoundError` still public; new
  `CatalogEntryError` distinguishes a permanently-unrealizable entry from a transient retry).

### Migration
- `{"generator": {<skeleton-pool cfg>, "size": N}, "sampling": {...}}`
  -> `{"catalog": {<skeleton-pool cfg>, "type": "lample_charton"}, "sampling": {"size": N, ...}}`.
- `from symbolic_data._generate.skeleton_pool import SkeletonPool`
  -> `from symbolic_data import LampleChartonCatalog` (same `from_config`/`load`/`sample_skeleton`/
  `sample_data`/`create`/`clear_holdouts` API; it is now a public `GenerativeCatalog`).

## [0.5.0] - 2026-06-30

Completes the data-layer redesign: `SkeletonPool` (and the whole skeleton machinery) is removed
from the public surface, generate-mode is fully `Generator`-driven, and materialization is
shippable. (0.4.0 was a GitHub milestone; 0.5.0 is the first PyPI release of the new data layer.)

### Added
- **`ProblemSource.materialize()` + `to_catalog()` + frozen catalogs.** `materialize()` returns a
  fixed source that re-iterates byte-identical Problems; `to_catalog()` returns a FROZEN
  `ProblemCatalog` (realized `(X, y)`), persisted as a self-contained `.npz` via `.save()` and
  reloaded with `load_catalog` -- the shareable, exactly-reproducible form. This is the no-seed
  reproducibility mechanism.
- **`materialize` CLI command** -- `symbolic-data materialize -c <source-config> -o <out.npz>`
  samples a ProblemSource once and freezes it to a catalog.

### Changed
- **Generate-mode is fully `numpy.random.Generator`-threaded** -- the skeleton/support/holdout
  sampling no longer touches global `np.random`; the source's Generator controls everything
  (verified by a completeness test: same injected Generator + different global seed -> byte-identical
  output). Generate-mode builds `Problem`s natively.
- **The skeleton engine is now private** (`symbolic_data._generate`): `SkeletonPool`,
  `SkeletonSampler`, `SupportSampler`, `HoldoutManager`, and `structure` are ProblemSource's
  internal generate engine, not public modules/classes.

### Removed (breaking)
- **`Sample` / `sample_from_skeleton` / `iter_samples`** (`samples.py`) -- generate-mode emits
  `Problem` directly.
- **`ParserFactory` / `TestSetParser` (`convert_data.py`)** -- the legacy skeleton-ingest of raw
  benchmark files. Superseded by vendored curated catalogs + decontamination via
  `ProblemSource(holdouts=[{exclude: <catalog>}])`.
- **The `generate-skeleton-pool` / `import-data` / `split-skeleton-pool` CLI commands** -- replaced
  by the single `materialize` command.
- The public `symbolic_data.skeleton_pool` / `.skeleton_sampling` / `.support_sampling` /
  `.holdout` / `.structure` import paths (engine is private under `_generate`).
  `NoValidSampleFoundError` and `token_ops.apply_variable_mapping` remain available.

### Deferred (tracked for a later release)
- Publishing the Hugging Face asset manifest + a frozen `holdout_grid` asset; upgrading holdout
  `exclude` from exact normalized-expression match to functional-equivalence.

## [0.4.0] - 2026-06-29

A ground-up redesign of the data layer around one central unit and a clean, versioned, three-level
stack. **Breaking:** the `load_benchmark` / `SpecBenchmark` / `BENCHMARKS` API and the public
skeleton-sampling classes are removed (see Migration).

### Added
- **`Problem`** -- the one central data unit produced by every source (expression, skeleton,
  constants, X, clean + noisy y for support and validation, complexity, provenance, placeholder
  protocol). Noise is on the target y only; `y_*_noisy is y_*` when noise is zero.
- **`ProblemCatalog` + `load_catalog`** -- the level-1 declarative artifact (`{metadata,
  expressions}`): expressions + their intrinsic per-variable sampling. Curated catalogs `fastsrb`
  (120), `feynman` (100), `nguyen` (12) ship vendored as package data.
- **Versioned, repo-agnostic resolver** (`symbolic_data.resolver`): `load_catalog("name@version")`
  resolves from a Hugging Face dataset manifest with a pinned git revision **and a sha256 integrity
  check**, cached locally; `load_catalog("user/repo:name@version")` loads third-party catalogs;
  vendored package data is the offline fallback. Integrity failures never silently fall back.
- **`ProblemSource`** -- one concrete level-2 class (no ABC/subclasses), mode inferred from config:
  a catalog ref (SET), a `generator` block (on-the-fly GENERATE), or inline `problems` (FIXED). Owns
  the usage policy: draw `method`, `n_support`/`n_validation`, `noise`, `problems_per_expression`,
  `layout`, holdouts/filters, and `materialize()`.
  - Holdouts: a list of `{filter: {finite, max_complexity, n_variables, ...}}` and
    `{exclude: <catalog>}` (decontamination by exact normalized-expression match).
  - `materialize()` -> a FIXED source that re-iterates byte-identical Problems: the no-seed
    reproducibility mechanism (sample once, freeze).
- **Unified distribution framework**: the `fastsrb` distribution interprets the FastSRB
  `sample_range`/`sample_type` recipe as one nestable distribution within the existing
  named/nested/mixture vocabulary. All distributions thread a `numpy.random.Generator`. (Finding:
  log-uniform is base-invariant, so FastSRB's base-10 `log` is value-equivalent to the native
  natural-log `log_uniform`.)

### Changed / Removed (breaking)
- Removed `load_benchmark`, `load_spec`, `BENCHMARKS`, `SpecBenchmark`, `FastSRBBenchmark`, and
  `datasets.py` (replaced by `load_catalog` / `ProblemCatalog` / the resolver).
- The skeleton-sampling machinery (`SkeletonPool`, `SkeletonSampler`, `SupportSampler`,
  `HoldoutManager`, `Sample`, `sample_from_skeleton`, `iter_samples`) is no longer public -- it is an
  internal detail of generate-mode `ProblemSource`. `NoValidSampleFoundError` remains exported.
- Reproducibility is no longer seed-based: sampling threads a `Generator` (entropy by default) and
  exact reproduction comes from `materialize()`.

### Migration
- `load_benchmark("feynman")` -> `load_catalog("feynman")` (returns a `ProblemCatalog`; inspect
  `cat["I.6.2a"].prepared` / `.variables`).
- To get `(X, y)` problems: `ProblemSource({"catalog": "feynman", "sampling": {...}})` then iterate.

### Deferred (tracked for 0.4.x)
- Generate-mode's internal skeleton sampler still uses global `np.random`; threading it onto the
  source's `Generator` and fully folding it into `ProblemSource` internals is a 0.4.1 refinement (it
  is distribution-correct today, behind the clean `ProblemSource` API).
- Publishing the Hugging Face asset manifest + a frozen `holdout_grid` asset; `to_catalog()`
  (persistent frozen catalogs).

## [0.3.0] - 2026-06-28

### Added
- **Curated benchmark loaders `feynman` and `nguyen`** for `load_benchmark`, alongside `fastsrb` --
  all three now vendored as package data from their canonical upstreams (no download) and stamping
  `benchmark.provenance`:
  - `fastsrb` -- the 120-equation FastSRB spec, vendored verbatim from upstream `viktmar/FastSRB`
    `src/expressions.yaml` (MIT).
  - `feynman` -- the 100-equation Feynman Symbolic Regression Database (Udrescu & Tegmark 2020),
    formulas + uniform FSReD ranges (via the `psaegert/ansr-data` `FeynmanEquations.csv` mirror).
  - `nguyen` -- the 12-equation Nguyen suite (Uy et al. 2011), formulas + ranges from the
    `deep-symbolic-optimization` `benchmarks.csv` (Petersen et al. 2021, BSD-3).
- `SpecBenchmark` -- the general spec-driven sampler extracted from `FastSRBBenchmark` (now a thin
  subclass), accepting either a YAML path or an already-parsed mapping. Exported from `symbolic_data`.
- `tools/build_benchmark_specs.py` -- reproducible, self-verifying generator that fetches each
  benchmark from its canonical upstream, converts it, and gates the converted specs on a numerical
  oracle (`simplipy(prepared)` vs `sympy(raw)`, `allclose` on shared inputs) before writing.

### Fixed
- `load_benchmark("fastsrb")` now works out of the box. Previously the default resolved an
  `expressions.yaml` from the `psaegert/ansr-data` HF dataset that was never uploaded there, so the
  default 404'd. The spec is now vendored as package data (HF remains available via `revision=...`).

### Verified
- All 100 Feynman + 12 Nguyen equations pass the numerical oracle at `rtol=1e-9` (the converted
  specs). The same oracle runs offline over the shipped specs in the test suite (sympy-gated), plus a
  finite-sampling integrity guard. `fastsrb` is vendored verbatim, so it is gated on parse +
  finite-sampling integrity instead (118/120 sample finite; `II.24.17` and `B4` are mostly-non-finite
  by construction upstream and are skipped gracefully by `iter_samples`).
- Six known `# variables` count typos in the upstream `FeynmanEquations.csv` are corrected from the
  populated columns (reported by the build script, not silently dropped).

### Licenses
- `THIRD_PARTY_LICENSES` now reproduces the MIT (FastSRB / viktmar) and BSD-3-Clause (DSO) license
  texts and attributes the FSReD source; the curated specs reproduce only mathematical facts
  (formulas, ranges, variable names).

## [0.2.0] - 2026-06-28

### Added
- Data-prep CLI (`symbolic-data generate | import | split-skeleton-pool`) and benchmark ingest
  (`ParserFactory`), with the `[ingest]` extra.

## [0.1.0] - 2026-06-28

### Added
- Initial release: the model-agnostic symbolic-regression data layer carved from flash-ansr --
  skeleton/expression sampling, priors, holdout, `iter_samples`, registries, and `load_benchmark`.
