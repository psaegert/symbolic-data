# Noise model

A `ProblemSource` can noise the problems it draws. `sampling.noise` takes a number or a mapping:

| form | keys | what is noised |
|---|---|---|
| a number `s` (default `0.0`) | none | y: `y + s * std(y) * N(0, 1)`, additive Gaussian |
| the `types` form | `p_clean`, `types`, `level`, `outliers` | y: additive or multiplicative Gaussian, plus outliers |
| the structure x shape form | `p_clean`, `level`, `outliers`, `structure`, `shape`; optional `x`, `error_bars`, `addition` | y, optionally the inputs, with exact error bars, plus outliers |

A mapping is a prior: every problem instance draws its own noise model from it, once, and the same model noises the
support and the validation points. Noise is applied after the problem's points are accepted and does not feed back
into which points are accepted. The one exception: an instance whose noisy values overflow is drawn again. The clean
values stay on the `Problem` next to the noisy ones. This page describes the structure
x shape form.

## The observation model

A noised coordinate `v` (y, or one input column) is observed as

    v_obs_i = v_i + sigma_i * eps_i

- `s` is the coordinate's robust scale: 1.4826 times the median absolute deviation of `v` over the support and
  validation points. Where more than half the values coincide it is the standard deviation, and where all do, the mean
  magnitude. Every level is relative to `s`, so changing the units of a coordinate leaves its noise model unchanged.
  An all-zero coordinate has no scale and stays clean.
- `sigma_i = level * s * profile_i`. The **structure** sets the profile.
- `eps_i` is drawn from the **shape**, standardized to median 0 and robust scale 1, so a level means the same spread
  for every shape (the Cauchy shape has no variance, and the skewed shapes have a mean that differs from the median).
- The level of y is drawn from the level prior `level` (see [Level priors](#level-priors)): log-uniform by default.

### Level priors

`level` and `x.level` take one of three spellings:

| spelling | density of the level on `[lo, hi]` |
|---|---|
| `[lo, hi]` | log-uniform: proportional to `1 / level` |
| `{name: loguniform, lo, hi}` | the same |
| `{name: power, lo, hi, exponent}` | proportional to `level ** exponent` |

- `exponent: -1` is log-uniform, and draws the same data as the pair.
- An exponent above -1 puts more weight on the larger levels. For example, `exponent: -0.913` gives each decade
  about 22 % more weight than the one below it.
- An exponent below -1 puts more weight on the smaller levels.
- A power level is drawn by the inverse CDF, with one uniform per draw.
- With `lo: 1.0e-16`, `hi: 0.3` and `exponent: -0.913`, the median level is 1.7e-4, and 47.5 % of the levels are
  below 1e-4.

### Structures

| structure | `sigma_i` | its parameter, drawn per instance |
|---|---|---|
| `homoscedastic` | `level * s` | none |
| `proportional` | `level * abs(v_i)`: the level is a relative error | none |
| `power` | `level * s * (abs(v_i) / s) ** p` | `p ~ Uniform(power_exponent)` |
| `input` | `level * s * exp(a * z_i) / median`, with `z_i` the standardized rank of one input column | `a ~ Uniform(input_slope)`; the column is drawn among the observed inputs that vary |
| `random` | `level * s * exp(r * u_i) / median`, with a latent `u_i ~ N(0, 1)` per point | `r ~ Uniform(random_log_sd)` |

The `median` in the `input` and `random` rows is the median of the `exp(...)` profile over the coordinate's points,
so the typical point has `sigma_i = level * s`. Only y can take the `input` structure. An input column draws from the
other structures, with their weights renormalized. If no observed input varies, a drawn `input` structure becomes
`homoscedastic`.

**Composed floor.** Every structure except `homoscedastic` depends on the values or the points. Such a draw may carry
a constant floor under its value-dependent term, like read noise under shot noise:

    sigma_i ** 2 = (floor * s) ** 2 + (level * s * profile_i) ** 2

The floor is drawn from the coordinate's level prior (`level` for y, `x.level` for the inputs). `p_composed` is the share of all noised
coordinates that carry a floor, so it may not exceed the total weight of the value-dependent structures.

### Shapes

| shape | its parameter, drawn per instance |
|---|---|
| `gaussian` | none |
| `uniform` | none |
| `laplace` | none |
| `student_t` | degrees of freedom `~ LogUniform(student_t_df)` |
| `cauchy` | none |
| `skew_normal` | `alpha`: its magnitude `~ Uniform(skew_normal_alpha)`, its sign + or - with equal probability |
| `asymmetric_laplace` | `kappa ~ LogUniform(asymmetric_laplace_kappa)` |
| `lognormal` | none; multiplicative, `v_obs_i = v_i * exp(level * u_i)` with `u_i ~ N(0, 1)` |

`lognormal` exists only with the plain `proportional` structure. A draw that pairs it with another structure, or
with a floor, uses `gaussian` instead.

## Errors in x

The optional `x` block noises input columns. It applies only to instances whose y is noised:

1. With probability `x.p_instance`, the instance has errors in x.
2. It draws a rate `r ~ Beta(mean * concentration, (1 - mean) * concentration)` from `x.columns`. Each observed input
   column with a nonzero scale is noised with probability `r`, and at least one is (beta-binomial). This makes "every
   input carries errors" a common outcome, not a product of independent coin flips.
3. The noised columns' levels share an instance level, drawn from the level prior `x.level`.
   - Each column's level is the instance level with a log-normal jitter of standard deviation `x.level_log_sd`,
     reflected at the ends of the range.
   - The jitter is accepted as one Metropolis step for the prior. Where the step is rejected, the column keeps the
     instance level.
   - A log-uniform prior accepts every step.
   - Either way, each column's level follows the prior.
4. With probability `x.p_shared_model`, all noised columns share one structure x shape model (one instrument).
   Otherwise each column draws its own.

The realized errors are independent across columns and independent of y's noise. These errors are classical: the
clean y belongs to the clean inputs, the law is not evaluated again, and only the observations change. The one
exception is a column recorded as a setting (recording.md): there the table keeps the set value, the error moves the
true value, and the law is evaluated at the moved value before y's noise (a Berkson error).

**Observed columns.** `ProblemSource.observed_columns` names the input columns an observer sees: a callable
`(variables, used column indices, rng) -> column indices`, or `None` (the default) for every column. Errors in x and
the `input` structure range over these columns only, and treat them alike. A consumer that shows only some columns
therefore gets noise that does not tell the columns a law uses from the ones it ignores. The draw records the columns
in `Problem.noise["observed"]`.

## Error bars

The optional `error_bars` block draws a reporting style once per dataset, from `styles`:

| style | which noised coordinates carry bars |
|---|---|
| `none` | none |
| `y_only` | y |
| `all` | y and every noised input column |
| `ragged` | each noised coordinate on its own coin, with probability `p_ragged` |

A coordinate's bar is the 68.27 % central interval for its **true** value given its observation:

    [v_obs_i - sigma_i * q84, v_obs_i - sigma_i * q16]

Here `q16` and `q84` are the 15.87 % and 84.13 % quantiles of the standardized shape. A bar is stored as the pair
`(lower, upper)` of distances from the observed value, so the interval is `[v_obs - lower, v_obs + upper]`. For the
`lognormal` shape the interval runs from `v_obs * exp(-level)` to `v_obs * exp(level)`.

For `proportional` and `power`, whose `sigma_i` depends on the value, the bar is computed from the observed value,
as an instrument quotes "5 % of the reading". A bar therefore never reveals the clean value, and its coverage is close
to, not exactly, 68.27 %. Every other bar is exact. Recorded columns (recording.md) follow the same rule with the
recorded value, and a setting's bar bounds its true value around the set one.

For `input`, the noise follows the ranks of the true input column, and the bar is quoted from the ranks of that
column as the table shows it: after its errors in x and any rounding, ties in row order. Where errors in x reorder
the column, the bar is therefore quoted, not exact, and its widths do not reveal the true order.

## Outliers

The `outliers` block is shared with the `types` form. It acts on y only, after the noise above:

| key | meaning |
|---|---|
| `p_instance` | the probability that an instance is contaminated at all |
| `rate` | the contaminated fraction of the instance's points: a family `{name: uniform, lo, hi}`, `{name: loguniform, lo, hi}`, `{name: beta, a, b}`, `{name: lognormal, median, sigma}`, or a pair `[lo, hi]` (uniform) |
| `magnitude` | the displacement `kappa`, in units of the outlier scale: the same families, or a pair `[lo, hi]` (log-uniform) |
| `scale` (optional, default `mad`) | the outlier scale: `mad` is the robust scale of y; `neighbour` is the spread of what the nearest neighbour in x fails to predict, which is close to the noise level when noise dominates |
| `sign` (optional, default all `mixed`) | weights over `mixed` (an independent sign per point), `up` and `down` (one direction for the whole problem) |
| `min_count` (optional, default `0`) | a contaminated instance carries at least this many outliers |

Each outlier adds `sign * kappa * outlier_scale` to its point. `outlier_mask_support` and `outlier_mask_validation`
mark the points the outlier channel touched.

## Adding the noise with one rounding

`v + sigma * eps` in 64-bit arithmetic rounds twice: once when the noise is formed as a double, and once when it is
added. Where that sum is exact (comparable magnitudes, cancellation) or ties, the low bits of the observed value
follow a pattern that a clean value does not have: the last bit is even more often than half the time. A model that
reads the low bits can then tell noised values from clean ones.

`addition: once_rounded` adds a real noise with one rounding. The noise draw `s_d` stands for a real noise `s`,
uniform on `s_d`'s rounding cell, and the observed value is the double nearest to `v + s`, computed exactly
(`symbolic_data.noise_addition.add_once`). This applies to y's noise, to errors in x (Berkson settings included), and
to outliers. A multiplicative draw `v * exp(level * u)` is added as the noise `v * expm1(level * u)`, the same value
in exact arithmetic. Each such value costs one extra uniform draw, taken right after the noise, so the draws that
follow it in the instance shift. The default, `addition: float`, adds the noise as a double and draws exactly as
before. The `types` form has no `addition` key.

## Spec keys

Every key inside a block is required, and an unknown key raises `ValueError`: a prior is always stated in full. The
only optional parts are the `x` and `error_bars` blocks, the `addition` key and the three optional `outliers` keys
above.

| key | value |
|---|---|
| `p_clean` | the probability that an instance stays clean (outliers can still apply) |
| `level` | y's level prior: `[lo, hi]` (log-uniform), or a mapping (see [Level priors](#level-priors)) |
| `structure.weights` | a weight per structure; zero weights drop a structure, and at least one weight is positive |
| `structure.power_exponent`, `structure.input_slope`, `structure.random_log_sd` | `[lo, hi]` ranges of the structures' parameters (`input_slope` may be negative) |
| `structure.p_composed` | the share of noised coordinates with a floor |
| `shape.weights` | a weight per shape |
| `shape.student_t_df`, `shape.skew_normal_alpha`, `shape.asymmetric_laplace_kappa` | `[lo, hi]` ranges of the shapes' parameters |
| `x.p_instance` | the share of y-noised instances with errors in x |
| `x.columns` | `{mean, concentration}` of the Beta distribution of the per-instance column rate |
| `x.level` | the prior of the noised columns' instance level, spelled as `level` |
| `x.level_log_sd` | the per-column jitter of the level, on the log scale (`0` gives every column the instance level) |
| `x.p_shared_model` | the probability that all noised columns share one model |
| `error_bars.styles` | a weight per style |
| `error_bars.p_ragged` | the per-coordinate probability of a bar in the `ragged` style |
| `addition` | `float` or `once_rounded`: how a noise draw is added to its value (above) |

### Defaults

| setting | default |
|---|---|
| `sampling.noise` | `0.0`: no noise |
| the `x` block | absent: the inputs are never noised, and `x_*_noisy` stay `None` |
| the `error_bars` block | absent: no bars are reported, and `y_err_*` and `x_err_*` stay `None` |
| `addition` | `float` |
| `outliers.scale` | `mad` |
| `outliers.sign` | all `mixed` |
| `outliers.min_count` | `0` |
| `ProblemSource.observed_columns` | `None`: every input column is observed |

No other key has a default.

## Worked example

This spec is the full specification the test suite uses (`FULL` in `tests/test_noise_families.py`, which also checks
that the copy here parses and equals it):

```yaml
sampling:
  n_support: 100
  n_validation: 100
  noise:
    p_clean: 0.30
    level: [1.0e-4, 0.3]
    structure:
      weights: {homoscedastic: 0.40, proportional: 0.30, power: 0.10, input: 0.10, random: 0.10}
      power_exponent: [0.25, 0.75]
      input_slope: [-1.5, 1.5]
      random_log_sd: [0.25, 1.0]
      p_composed: 0.25
    shape:
      weights: {gaussian: 0.50, uniform: 0.05, laplace: 0.10, student_t: 0.10, cauchy: 0.05,
                skew_normal: 0.10, asymmetric_laplace: 0.05, lognormal: 0.05}
      student_t_df: [1.5, 30.0]
      skew_normal_alpha: [2.0, 10.0]
      asymmetric_laplace_kappa: [0.3333, 3.0]
    x:
      p_instance: 0.20
      columns: {mean: 0.5, concentration: 1.0}
      level: [1.0e-4, 0.1]
      level_log_sd: 0.5
      p_shared_model: 0.5
    error_bars:
      styles: {none: 0.62, y_only: 0.13, all: 0.20, ragged: 0.05}
      p_ragged: 0.5
    outliers:
      p_instance: 0.10
      rate: {name: beta, a: 1.0, b: 9.0}
      magnitude: {name: lognormal, median: 5.0, sigma: 1.4}
      scale: neighbour
      sign: {mixed: 0.5, up: 0.25, down: 0.25}
      min_count: 1
```

In words:
- 30 % of instances keep a clean y.
- The rest draw y's level log-uniformly between 1e-4 and 0.3 of y's robust scale, with structure and shape drawn by
  the weights. A quarter of the noised coordinates carry a floor.
- A fifth of the noised instances also have errors in x, with about half of the observed columns noised.
- 62 % of the noised datasets report no bars.
- 10 % of all instances carry outliers on y.

The same spec in a `ProblemSource`:

```python
import yaml
from symbolic_data import ProblemSource

config = yaml.safe_load(open("noise.yaml"))      # the YAML above, saved as noise.yaml
source = ProblemSource({"catalog": "feynman", **config})
for problem in source:
    problem.y_support_noisy, problem.y_err_support, problem.x_support_noisy, problem.noise
```

## What a `Problem` holds

| field | holds |
|---|---|
| `x_support`, `x_validation` | the clean inputs, the ones the clean y belongs to |
| `y_support`, `y_validation` | the clean targets |
| `y_support_noisy`, `y_validation_noisy` | the observed targets, outliers included |
| `x_support_noisy`, `x_validation_noisy` | the observed inputs; `None` when no input column was noised |
| `y_err_support`, `y_err_validation` | `(n, 2)`: the `(lower, upper)` bar of each target; `None` when y carries no bars |
| `x_err_support`, `x_err_validation` | `(n, d, 2)`: the `(lower, upper)` bar of each input, NaN in columns without bars; `None` when no column carries bars |
| `outlier_mask_support`, `outlier_mask_validation` | `True` where the outlier channel moved the point |
| `noise` | the realized draw, a dict (below) |

`Problem.noise` records the draw:
- `type`: `clean`, or y's structure;
- `level` and `scale`: y's level and robust scale;
- `structure`, `shape`, `shape_param`, `composed`, `floor_level` and the structure's parameters (`power_exponent`,
  `input_slope` with `input_column`, `random_log_sd`);
- `bars`: the reporting style;
- `x`: each noised column's model, keyed by its column index, with `x_rate` and `x_shared`;
- `observed`: the observed columns;
- `outlier_rate`, `outlier_sign`, `outlier_scale`.

Frozen catalogs, frozen draws and data pools save, load and subsample these fields.

## Checking and scoring a noise model

`symbolic_data.noise_registry` lists the structures and shapes in one place. The simulator above reads it, and so do
two functions for a method that hypothesizes a noise model:
- `check_model(model)` raises `ValueError` unless the model is one the registry can simulate and score;
- `log_density(model, v_obs, v, x)` gives the per-point log density of observations `v_obs` given clean values `v`
  (a candidate's predictions). A `random` structure's latent per-point scale is integrated out.

A model is a dict in the form of `Problem.noise`: `structure`, `shape`, `level`, the parameters of both, and
`composed` with `floor_level`.
