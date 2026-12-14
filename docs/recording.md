# Recording: columns written down to finite resolution

Real tables are written down with finite resolution. A meter shows a fixed number of significant digits, a ruler a
fixed number of decimals, and an experimenter sets a dial to a round value. The optional `sampling.recording` block
of a `ProblemSource` writes each input column and the target down that way, each column on its own.

```yaml
sampling:
  noise: { ... }              # see noise.md; optional
  recording:
    p_rounded: 0.5            # a column is rounded with this probability, else kept at full precision
    p_significant: 0.6        # a rounded column keeps k significant digits with this probability, else fixed decimals
    digits: [2, 8]            # k, uniform on these integers
    relative_step: [1.0e-6, 1.0e-1]   # fixed decimals: the step relative to the column's spread, log-uniform
    p_setting: 0.5            # a rounded input column is a setting with this probability, else a reading
```

Every key is required and unknown keys are refused, as in the noise spec: the prior is pinned, never defaulted. A
source without a `recording` block draws nothing for it and rounds nothing.

## The plan of one dataset

Each dataset draws one plan, every column independently:

1. With probability `1 - p_rounded` the column keeps full precision.
2. Otherwise it gets a resolution. With probability `p_significant`: `k` significant digits, `k` uniform on `digits`.
   Otherwise fixed decimals: a step `10**round(log10(r * spread))`, with `r` log-uniform on `relative_step` and
   `spread` the column's range (largest minus smallest value), so the step is a power of ten.
3. A rounded input column is a **setting** with probability `p_setting`, otherwise a **reading**. The target is
   always a reading.

The plan is recorded in `Problem.meta["recording"]`: one entry per input column (`kind`: `full`, `setting` or
`reading`; `resolution`: `significant` with `digits`, or `decimals` with `relative_step`) and one for `y` (`None`
when the target keeps full precision). A setting also records `evaluated_at_rounded`.

## Settings and readings

A **setting** is a value chosen on a round grid and then set, like a dial position or a prepared concentration. The
support sampler rounds the column when it draws it, so the law is evaluated at the recorded value. A column in
fixed decimals takes its step from the spread of the candidate box it is drawn in, and every row of that box shares
the step. Every setting column of the dataset is rounded this way, whether the law uses it or not, so a column's
resolution does not tell the columns a law uses from the ones it ignores.

A **reading** is a value read off an instrument. The law is evaluated at the true value, and the table records the
reading rounded to the instrument's resolution, after any error in x. The target is rounded last, after its noise and
outliers. A column in fixed decimals takes its step from the spread of the whole column (support and validation
rows).

## Errors in a setting

With a noise spec that has an `x` block (noise.md, *Errors in x*), an error that falls on a setting is a **Berkson**
error: the table keeps the round value `r` that was set, the true value is `r + e`, and the law is evaluated at
`r + e` before the target's own noise is added. A reading's error stays classical: the law sees the true value and the
table shows the reading. If the law is not finite at a moved value, the draw is rejected like a failed support draw.
A dataset whose plan has no settings uses the classical model of noise.md unchanged.

`Problem.x_support` and `Problem.y_support` hold the true values (for a setting with an error, `r + e` and the law
there); `x_support_noisy` and `y_support_noisy` hold what the table shows.

## Error bars

A setting's bar is the 68.27 % central interval of its true value given the recorded one:
`[r + sigma * q16, r + sigma * q84]`, stored like every bar as the distances `(lower, upper)` from the recorded value.
A reading's bar, where its width depends on the value (the `proportional` and `power` structures and the `lognormal`
shape), is quoted from the recorded value, so a bar never carries digits the table does not show.

A bar describes the noise only. It is not widened by the rounding step, so where the step is coarse compared with the
noise the recorded value can lie further from the true one than its bar says.

## Exactness

Every rounded value is exactly the 64-bit number a correctly rounding parser reads from the printed digits. The
rounding picks the integer `m` and the exponent `e` of the printed value `m * 10**e` and forms the double in one
correctly rounded operation (`m * 10**e` or `m / 10**-e`, with `|m| < 2**53` and `|e| <= 22`, where both operands are
exact doubles); other values go through `decimal.Decimal`. So the rounding adds no pattern of its own to the low bits.
The functions are public in `symbolic_data.recording`: `round_significant(x, k)` and `round_decimals(x, d)`.

## Constants

Constants in a law are written down the same way through the `recorded` distribution, which wraps any literal prior:

```yaml
literal_prior:
  name: recorded
  kwargs:
    base: {name: cauchy, kwargs: {loc: 0, scale: 5}}
    p_full: 0.5               # share of draws kept at full precision
    digits_low: 1             # the others: k significant digits, k uniform on digits_low..digits_high
    digits_high: 8
```

One digit gives round values like 2, 0.3 or 5e-4, eight digits a precisely measured constant.
