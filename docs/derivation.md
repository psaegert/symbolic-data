# Derivation prior (`type: derivation`)

A generative catalog whose fresh skeletons are drawn as derivations instead of random operator trees. A draw is a
law for the output, then a recursive elimination of the law's inputs: an input may be replaced by another law for it,
and every law is solved exactly for its quantity on a small expression tree (`symbolic_data.derivation.expr`, no
sympy). Relations are balances (unit-homogeneous sums of terms), order-1 rate laws solved by separation and an
integral table, linear order-2 rate laws, and rates as factors. Variable names are drawn after the shape, from the
catalog's own `variables`.

Where solving an order-1 law inverts an even power or an absolute value, the solution takes the root through the
initial value: for b^e = R with an even numerator of e, b = R^(1/e) if b is known positive at the start, -R^(1/e) if
known negative, and b0 (R / b0^e)^(1/e) with b0 = b at the start if its sign is unknown (real wherever the solution
is, with b0's sign). So y' = -k / (y - r) from y0 = 0 below a positive r gives y = r - sqrt(r^2 - 2 k t), not
r + sqrt(r^2 - 2 k t). A start known negative changes only a sign; a start of unknown sign carries b0 and costs tokens.
A non-integer even exponent (b^(2/3)) is real only for b >= 0, so its root is the non-negative one, and a start where
b is known negative lies outside the law's real domain (the law is redrawn). Measured on 1,700 seeds per
configuration, the same seeds before and after: 27 of 1,700 draws get a different formula by default (1.6 %, 95 %
interval 1.1 to 2.3 %), 27 of 1,698 with `bind_units` (1.6 %), 10 of 1,035 accepted network draws (1.0 %) and 12 of
1,041 with both (1.2 %). Of these 76, 55 differ in value somewhere; 13 are the same function written differently
(laws solved for a parameter, whose inverse does not depend on the branch), 7 are real at none of the points tried and
1 differs only in where it is real. A differing draw adds a median of 12 tokens by default, 16 with `bind_units`, 33
for networks and 39 for both; the length median is unchanged. No draw on these seeds moved between accepted and
refused, but one can: a formula that was real nowhere can come out longer than the size limit, for instance.

Sums collect like terms: terms equal but for their numeric coefficient combine, whatever they hold (q t - q t = 0,
cosh(q1 q2) q3 - cosh(q1 q2) q3 = 0, 2 r + r = 3 r), so a pair that cancels leaves the formula rather than reaching
the solver as a zero coefficient or the written form as r - r. The simplifier's strict mode does not drop such a pair
by itself: it keeps 0 r, which is undefined wherever r is (0 acos(x) for |x| > 1, or r beyond the float range). A rate
law in which a whole group of terms of equal exponents cancels (q2 y t - q2 y t) is refused. Measured on the same
1,700 seeds per configuration before and after: the written formula changes for 16.2 % of draws by default (95 %
interval 14.6 to 18.1 %), 19.1 % with `bind_units`, 9.0 % of accepted network draws and 8.5 % with both, and is shorter
by a mean of 49, 78, 273 and 60 tokens where it changes. The simplified target changes for 6.4, 6.1, 2.7 and 2.4 %. Of
those that are within the written-length limit both before and after (137), 89 are the same function written
differently, 42 the same up to the names of the variables (names are drawn for the quantities the formula keeps), 2
take the same values and are defined at more points (a 0 r term gone), 3 have no point tried where both are finite (all
3 had a 0 r term or an overflowed literal before), and 1 is a different draw (its random stream diverges inside
the generator). No draw moved between accepted and refused in the generator. The refusal of a cancelled group fires
on one seed of the 1,700 by default, one with `bind_units`, none for networks and one for both; each time the
generator retries and the draw is accepted. At the written-length limit (128 tokens), 1.7, 1.5, 0.7 and 0.8 % of the
draws now pass that were refused. Like terms whose float coefficients do not sum to a finite float (1e308 r +
1e308 r) stay as written. Two cases are not collected: factors written in another order are not recognized as like
(q1 q2 - q2 q1 stays), and float coefficients that cancel only up to rounding leave a tiny term (0.1 r + 0.2 r - 0.3 r
gives 5.55e-17 r).

Where the signs of a law's terms leave its discriminant open, the drawn regime decides between complex roots, two real
roots and a double root (weights 0.70, 0.25, 0.05). The signs decide it where they can: an order-1 quadratic
integrand c0 + c1 v + c2 v^2 with c0 c2 < 0 has q = (4 c0 c2 - c1^2) / (4 c2^2) < 0, two real roots, whatever c1 (the
regime is still drawn, so the random stream is the same, but it is not read); with c1 absent, q has the sign of
c0 c2; an order-2 law without damping is an oscillation or a growth by the sign of its restoring terms, and with an
anti-restoring term it has two real roots. Where the regime does decide, the formula is that case's, real only where
the case's condition holds: q > 0 (complex) or q < 0 (two real roots) for order 1; -Uc > 0 (oscillation), Uc > 0
(growth), c0 - c1^2/4 > 0 (damped) or c1^2/4 - c0 > 0 (two real roots), with c0 = -Uc and c1 = -Vc, for order 2.
That condition is recorded as a premise of the law (below), with no flip test (the other case is another formula by
definition), so the checker counts a point where the drawn case fails as outside the premise, and the region test
refuses a draw whose case holds at none of its points. On 2,000 draws at a units-bound configuration with networks
(share 0.25) and the angle premise at 0.04, 20 draws gain such a premise and 2 are refused: a law drawn with two real
roots whose coefficients make it damped for every positive input (c1^2/4 - c0 = -3/(4 q^2) - 7.05 q'), and one whose
restoring terms cancel exactly (1/q^2 - 1/q^2, so -Uc is 0). (Laws like these two no longer reach the test: see the
next paragraph and "Further constructions".) The tokens of the other 1,762 accepted draws are
unchanged. Replayed, the 20 draws keep their verdicts except one: an order-1 law solved for t whose drawn complex
case (atan) holds only where its c0 < 0, which failed "no real formula" where c0 > 0 (there the law has two real
roots) and now counts those points outside its premise. A double root needs c0 = c1^2 / 4 between the coefficients, which
free coefficients meet only by chance, so it is built where it is taken. An order-2 law y'' = Uc (y - r) + Vc y' + S
in the double-root case has its restoring terms replaced by -(1/4) (sum of the damping terms)^2, expanded term by term
with equal bases merged, so that (A + B t) e^(-c1 t / 2) solves it identically; a law solved for a parameter in the
restoring force is redrawn. A fitted damping coefficient k gives the restoring coefficient k^2 / 4 as the decimal
product of k as written (1.6 gives 0.64, not the float product 0.6400000000000001), so the law is critical as written;
where that product has more digits than a float keeps, or multiplies a fitted factor by pi, the law is redrawn. An
order-1 law whose quadratic integrand would need c0 = c1^2 / (4 c2) is redrawn instead (the law is drawn again with
its slot fixed, as for any law the solver refuses). Draws without such a law are unchanged. On two sets of 1,700 seeds per configuration (13,600 draws), one draw has
an order-2 law in the double-root case (default configuration); its formula is unchanged, since the solution depends
on the damping alone, and its law now holds. No order-1 law took the double-root row, no formula changed and no draw
moved between accepted and refused. With the regime forced to the double root (weight 1, 300 draws), 3 draws have such
an order-2 law, which failed their force law before and now hold, and 2 had the order-1 row, which failed their rate
law before and are now redrawn.

The signs of an order-2 law's terms can leave its case open while their sum does not. The discriminant c1^2/4 - c0 is
therefore multiplied out and its like terms are collected before the regime is read: y'' = -y / q^2 - y' / q has
1/(4 q^2) - 1/q^2 = -3/(4 q^2), negative for every positive q, so it is a damped oscillation whatever regime was drawn.
Where every collected term has one sign, that sign is the law's case: two real roots (or a growth) if positive,
complex roots (or an oscillation) if negative, a double root if nothing is left. The regime decides where terms of both
signs are left, or a term whose own sign is open (a log or a sine). A fitted coefficient counts as the decimal it is
written as. The sign is asked once, where the law is drawn, with every quantity positive, and the law keeps the answer
as its `regime`, so that every later execution and the checker read the same case. The laws of the quantities are drawn
later; where they fix the sign against the drawn case, the region test still refuses the draw. So it does where the sum
has one sign that its terms do not show (q^4/4 - q^2/2 - q + 9/4, positive for every q). On 20,000 draws per
configuration (those of the table under "Further constructions"), the written signs leave the case of 232, 293 and 243
drawn laws open. The collected terms fix it for 12, 17 and 12 of them, in 3, 4 and 6 against the drawn regime. This
changes 2, 3 and 2 draws; 6 of these 7 were refused before, since their case held nowhere, and are accepted now.

## Config

A `type: derivation` catalog takes every key of a `lample_charton` catalog (engine, `variables`, `sample_strategy`,
holdout, literal and support priors) plus a `derivation` block:

```yaml
type: derivation
simplipy_engine: 'acj-4-llm_0.16'
variables: [x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12]
sample_strategy:
  max_length: 1024          # simplified length; longer draws are redrawn
  # ... the remaining lample_charton keys
derivation:
  max_written: 128          # longer than this as written -> redraw; null turns the check off
  max_tries: 1000           # accepted draws checked against stored skeletons and the holdout before NoValidSampleFoundError
  max_redraws: 10000        # consecutive redraws before NoValidSampleFoundError
  weights: {}               # overrides of symbolic_data.derivation.derive.W
  networks: {share: 0}      # see Networks below; absent or share 0: no network draws
```

Unknown keys, in `derivation`, in `weights` or in `networks`, are refused with the list of valid keys.

The Lample-Charton parts of the config are unused by the draws; the catalog keeps them so that stored skeletons, the
holdout and data sampling work as for every catalog. Literal values are the prior's own, so `literal_prior` is
unused for skeletons.

Further constructions keep a drawn law true as written where the solver's formula would hold only on part of its
domain:

- Every law is executed after the laws of the intermediates it holds, so a step that needs a quantity positive
  (sqrt(q^2) = q rather than |q|, a merged power) knows whether that quantity's own law is known positive. In
  creation order alone, a law could be built before a quantity it holds was marked possibly negative.
- The termwise row integrates v^-1 to log|v| (log v where v is known positive), which holds on either side of 0, so a
  start below 0 integrates on its own side.
- A rate law whose rate is identically 0 under the draw's own solutions (its terms cancel once the intermediates are
  substituted) states nothing and is refused (`ZeroRate`). A tie of drawn leaves at some points is not refused.
- An order-2 law whose restoring, damping or source terms cancel as drawn (q2 y' - q2 y') is redrawn, as an order-1 law
  is. One whose restoring or damping terms cancel once the intermediates are substituted is refused (`ZeroRate`): its case
  was read from terms that are not there, and y'' = 0 y' was solved as y = A + B e^(0 t), a constant, instead of A + B t.
  So is one with no force left at all. A source that cancels beside other terms leaves the law's case and is kept, as
  for order 1. On the 20,000 draws per configuration of the table below, this changes 6, 7 and 7 draws: 17 redraw the
  law, 3 are refused.
- A law's constants are kept apart from its variable. An order-1 or order-2 law is
  integrated along its variable with its coefficients, reference value and start values constant, and dx/ds is taken
  with everything but s constant in x's relation. So no law drawn below such a constant holds the law's variable (or
  its state, where the law is solved for something else): with dy/dt = v and y(0) = c/t^2 the formula c/t^2 + v t would
  not solve the law. In a law solved for one of its constants, k = ln(y0/y)/t, neither the state is given by the
  variable nor the variable by the state: with y = a t^2 the constant k would depend on t. Each quantity carries what
  it must not depend on (`Gen.apart`) and passes it to the relation drawn for it. A relation that breaks this is drawn
  again with its slot, order and role kept (counted in `Gen.redraws`); after `TIE_TRIES` = 100 attempts the draw is
  refused (`TiedConstant`). A rate that would break it is not eliminated and stays an input. The variable itself may be
  given by any law (t = L / v), and a start value by another place. The rule follows the relations from quantity to
  quantity: a constant and the variable that are given by the same input (k = a / b, t = b) are not kept apart.
- A start is drawn at 0 only where the rate side has no obstacle there (a fractional power, or a lowest power other
  than 0: a pole or a root of the rate), on which the solution through the start is not unique or does not exist.
- A balance q^p = sum of terms, with p of even numerator or denominator, has a real solution only where the sum is not
  negative. One whose terms would all be positive as written on that side is written with both signs (the second
  term's sign flipped), instead of being drawn with no real solution on positive leaves.
- An order-1 law solved for its time t, whose outer function inverts tan, sin or cosh (atan, asin, acosh), takes an
  initial value instead of a phase: t = t0 + (outer(u) - outer(u0)) / k is on the start's own branch, where
  t = (outer(u) - phase) / k inverts on the principal branch only and a phase off it puts the start on another branch.
  The law records its convention (`phase`); asin and acosh starts are not drawn at 0, which can lie outside their
  domain. In the other roles the constant stays a phase. A start drawn as a phase for one integral cannot serve a
  partial-fraction integral (a rate with two distinct roots), whose start is a value: an elimination that meets one
  with a phase is refused (`NotIsolable`).
- An order-2 law solved for a parameter in its restoring force (a frequency, or a growth rate, which the solution holds
  under a square root) is kept only in the cos form: acos or acosh of the point's relative displacement is the angle of
  the first passage from the turning-point start, never negative, so its square gives the rate back. In the sin form
  the inverse is odd (asin, asinh) and its square loses the sign of a negative displacement; in the phase form the
  passage's branch depends on the phase. Both are redrawn.
- An order-2 law solved for its time t is redrawn where the formula can give a time before the law's start, t = 0,
  although the law takes that value again after the start. The formula is then wrong: it is on another branch than the
  passage the law describes. This is one rule for all forms. With x the displacement from the equilibrium divided by the
  amplitude (for A + B e^(-k t), x = (y - A) / B):

  | form (info only) | written time (info only) | before the start where (info only) | is the value taken after the start? (info only) | the law is (info only) |
  |---|---|---|---|---|
  | A cos(w t), A cosh(k t) | acos(x) / w, acosh(x) / k | nowhere | yes, first at the written time | kept |
  | A sin(w t) | asin(x) / w | x < 0 | yes, first at (pi - asin(x)) / w | kept where x is known non-negative, else redrawn |
  | A cos(w t + phi) | (acos(x) - phi) / w | phi > acos(x) | yes, first on a later branch, which depends on phi | redrawn |
  | A sinh(k t) | asinh(x) / k | x < 0 | no | kept |
  | A + B e^(-k t) | -log(x) / k | x > 1 | no | kept |
  | cos + sin, damped, two exponentials | none: t occurs more than once | | | redrawn, as before |

  Only an oscillation takes a value again. Where its written time is not the first one from the start on, no single short
  formula gives that one: the branch depends on the sign of x, or on the phase. A negative phase (a quantity phi whose own
  law is negative) puts no time before the start, but where |phi| > acos(x) the first time is (|phi| - acos(x)) / w, not
  the written one, so the phase form is redrawn whatever the sign of phi. x is known non-negative where its terms
  are, as in y / A or (y + g / w^2) / A. This is asked where the law is drawn, and again once the laws of its quantities
  are substituted: y = q1 - q2 opens the sign of y / A, and the draw is refused (`Unsolvable`). The forms A sinh(k t)
  and A + B e^(-k t) take each value once, so no branch is chosen. A value they never take after the start gives a time
  before it, where the law says nothing: an empty answer, not a wrong one. The order-1 law y' = -k y, solved for t, is
  kept in the same way.

  Measured on 20,000 draws per configuration, the same seeds before and after, each law at up to 24 random points:

  | configuration (info only) | sin and phase laws solved for t, before (info only) | of these, with a time before the start (↓) | oscillations solved for t, after (info only) | of these, with a time before the start (→ 0) | draws the rule changes (info only) |
  |---|---|---|---|---|---|
  | default | 161 | 123 | 187 | 0 | 131 (0.66 %) |
  | `bind_units` | 185 | 145 | 217 | 0 | 154 (0.77 %) |
  | `bind_units`, networks (share 0.25), `angle` 0.04, `approx` 0.5 | 151 | 105 | 179 | 0 | 118 (0.59 %) |

  Of the 583 oscillations after the change, 7 are real at none of the points tried. Of the 403 changed draws, 2 had
  a law that needed no change: its x is never negative, but the written form does not show it. In the same runs, no A sinh(k t) or
  A + B e^(-k t) law takes a value again after the start that its formula puts before it.

**Sign premises.** Some laws are built on a sign the derivation takes rather than knows. A law reads a coefficient's
sign from its terms' written signs (the order-1 integral row, the order-2 case) while a term holds a factor that may
be negative in an odd or non-integer power (a quantity that may be negative, or a function whose sign is open: log,
sin, cos or tan of positive quantities); or it takes its own quantity as positive while solving for it, where that
quantity's law is not known positive. Such a law holds as written only where the sign it took holds. `derive.premises`
records each of these assumptions as a premise of its law, a condition E > 0 on the law's own quantities (the
coefficient times the sign read, or the quantity itself), but only where the assumption matters: executed again with
that one decision reversed, the draw gives another formula or none (the flip test). The flip test resumes the draw's
execution at the law that holds the reversed decision, with every law before it as the draw built it (nothing before
it is reversed), and stops there where that law comes out as the draw built it: every later law is then built from
the same solutions, so the formula is the draw's, and the answer is no. A decision whose reversal changes nothing, or
whose terms hold every factor that may be negative in an even power, records nothing. A sign is also taken
wherever a law inverts a power b^e = z as b = z^(1/e) with 1/e of even numerator (b = z^2, z^-2, z^(2/3)): that inverse
is real for z < 0 too, where b^e = z has no real b, so the formula would continue as if the law still held. Examples
are an order-1 law integrated in z = y^(1 - p) and inverted as y = z^(1/(1 - p)) (p = 1/2, 3/2, 3/4, ...: past an
extinction or a blow-up), the Bernoulli row (rate c1 u + ck u^k, the same in z = u^(1 - k)), and a balance solved for
a subject q^p with p = 1/2, 3/2, .... The derivation took z > 0 there, and that is recorded as a premise of the law,
with no flip test (no other formula exists for z < 0), unless z is known positive (a sum never is). An inverse of odd
numerator and odd denominator has a real value for z < 0 too, but the formula has it only where the vocabulary writes
it as a real root: an odd power (z^3) and z^(1/3), z^(-1/3) (rootn) are real on both sides, keep the sign and record
nothing. Every other one (z^(1/5), z^(3/5), z^(5/3)) is written as a principal power, not real for z < 0, so it records
z > 0 as well: there the formula's domain as written ends, although the law goes on. A law whose start already lies
where such a z is negative is refused (`NotIsolable`). One of even denominator (z^(1/2), z^(3/2)) is not real for
z < 0, a limit of the formula's domain. The replay checker does
not check a law at a point outside its premises (`outside`, below), so points past such a law's extinction are
`outside` it, and the checker's extinction check (below) meets them only where no such premise is recorded. Two
kinds of law record none where the formula serves another solution the checker reads. A law solved for a
coefficient with a rate fixed only up to its sign ((dy/dt)^2 = RHS) and no t on its right-hand side is even in the
root it inverts through that rate, and where that root changes sign when time is reflected about the start, its
negative side is the reflected solution, which the reflected-branch checks (below) read: that root records no
premise, and every other root of the law keeps its own (an amplitude y / sin(phase + sqrt(k) t), which the
reflection leaves positive, marks where no real coefficient fits). A law solved for its dependent quantity with a
rate fixed only up to its sign records no root premise at all: past the zero of the base it inverts, the squared
law's solution is not unique (a branch point), and the checker reads those points by the rate law and leaves the
integrated value undecided there (`branch point`). A draw whose premises are real at
some of 64 test points (positive leaves drawn as the checker draws them, from a fixed seed, with every solved quantity
from its own solution) but hold at none of them is refused (`EmptyPremise`): its law makes no claim where it is
evaluated. A premise that is real at none of those points is not decided by this test; it is made of the law's own
coefficients and quantities, so that part of the law is not real there either. It is left out of its law's premises on
its own: the law's other premises are still tested, so a premise that is real nowhere cannot hide one that is real and
holds nowhere. Premises that are each real at some points but never together leave the law not decided. Sign decisions
taken while a network readout is solved (when the network is drawn) are not covered.

Each of these changes the formula only of draws that have such a law; the measured effect per configuration is in the
pull request that introduced them.

## Redraws

A draw is redrawn, and counted by cause in `DerivationCatalog.derivation_redrawn`, when

- the generator raises: an elimination it cannot solve, an exact number beyond 64 bits (`NumberTooLarge`), a
  substitution that would build more than 100,000 nodes or nest more than 250 levels deep (`ExpressionTooLarge`;
  the depth bound is half the depth at which Python's default recursion limit stops the substitution, so such a draw
  is refused by name instead of raising `RecursionError`), or a law whose sign premises hold nowhere it is evaluated
  (`EmptyPremise`), or a slot for which 100 drawn relations each make a constant depend on its law's variable
  (`TiedConstant`);
- it is longer than `max_written` tokens as written;
- simplification fails or removes every variable;
- it is too long once simplified: more than `sample_strategy.max_length` tokens, or refused by the consumer's length
  test ([Length](sampling.md#length));
- a literal is non-finite;
- it repeats a stored skeleton, its infix form fails, or the holdout rejects it.

The two generator bounds keep a rare draw whose exact arithmetic grows without limit from hanging or exhausting a
data worker; on seeded draws they fire in about one generator call in 5,000.

After `max_redraws` consecutive redraws, the draw raises `NoValidSampleFoundError` with that call's redraws by cause.
This is an error path, not a limit on the prior: it changes no accepted draw. It stops a direct draw
(`draw_skeleton`, `sample_skeleton`) under a config that lets none through, for example an override that makes every
generator call fail. A `ProblemSource` and `create` draw again after the error, as after any failed draw, so there such
a config runs without end: `derivation_redrawn` shows why.

## Binding units (`derivation.weights.bind_units`)

Off by default; with it off every draw is the same as before and no extra random number is drawn. Units are vectors
of exponents over three base dimensions. Without binding, a term whose unit is incomplete is usually completed by
something new: a fresh constant or a fresh input carrying exactly the leftover unit, so almost every input of a law
ends up with a unit of its own. With `bind_units: true`:

- **The setting comes first.** Before any relation, the draw fixes its units: 1 + Poisson(`setting_kinds`) distinct
  dimensional units, plus dimensionless. The units are drawn one by one without replacement, each with its
  `unit_comp` probability renormalized over the dimensional units not yet drawn (the distribution of drawing units by
  `unit_comp` until a new dimensional one comes up, at a cost that does not depend on how rare they are).
  `setting_kinds` defaults to 1.5, a mean of 2.5 dimensional units per draw. It is a modelling premise (a physical setting has a few base dimensions), not a value
  fitted to any benchmark.
- **Fresh quantities take a unit of the setting.** Every site that drew a fresh unit (a fresh input, a rate law's
  quantity and independent variable, a balance's inner quantity, a rate factor, the output, a function's argument, a
  network's across and through units) draws one of the setting's units instead.
- **Derived units stay derived.** Like terms, copies, initial values, amplitudes and coefficients get the unit their
  structure implies. Every input's unit then lies in the span of the setting's units.
- **A term's leftover unit is completed**, in this order: by an existing quantity raised to an exponent in
  ±1, ±2, ±1/2 (with probability `complete_match` when a new quantity could match too); by a new quantity of a
  setting unit raised to such an exponent; or by the relation's declared scale, a fitted coefficient carrying the
  leftover unit, at most `scales` (default 1) per relation (a rate law drawn again starts with its budget full).
  Otherwise the term is drawn again with the generator's state restored, up to `term_tries` (default 30) times; a
  term whose function argument finds no completion is drawn again too. A term that uses all its tries raises
  `NoUnitCompletion`: inside a rate law the rate law is drawn again, elsewhere the draw fails, which the catalog
  counts as `generator refused NoUnitCompletion` and redraws.
- **Deliberate violations keep their rate.** A term drawn again keeps its site's outcomes for C1 (left incomplete,
  at `eps * rel["C1"]`) and C2 (a function factor): each is rolled once per term site, so the retries cannot select
  the relaxed outcome. Binding governs how a term is completed, not whether. Measured on 3,000 seeded draws (shares
  of the accepted trees' sites, standard errors about 0.002 for C1 and 0.001 for C2):

  | Prior (info only) | C1 share of incomplete terms (→ unbound) | C2 share of terms (→ unbound) |
  |---|---|---|
  | unbound | 0.064 | 0.025 |
  | bound, defaults | 0.062 | 0.024 |
  | bound, `scales: 0` | 0.063 | 0.026 |

The knobs are checked when the catalog is configured and when a generator is built: `term_tries` an integer >= 1,
`scales` an integer >= 0, `setting_kinds` a number >= 0, and `unit_comp` must reach at least one dimensional unit;
a setting larger than the units `unit_comp` can reach is capped at that count.

Counters, per draw (the generator of the last draw is `derive.LAST["gen"]`). `Gen.unit_stats` describes the accepted
tree: `terms`, `incomplete terms` (terms whose factors left a unit to complete), the completions `matched an existing
quantity`, `matched a new quantity of a setting kind` and `declared scale` (they sum to the incomplete terms less those
C1 left incomplete, `violations["C1"]`), `rescue` (completions where no existing quantity matched, where an unbound
draw would have invented a quantity or a constant) and `unit check failed` (a completed term whose unit misses its
target; a guard that stays 0). `Gen.unit_tries` counts the discarded attempts: `term redrawn`, `term failed` (a term
used all its tries) and `rate law redrawn` (a rate law drawn again for a failed term). The solver's own conditioning
stays in `Gen.redraws`.

The C1 and C2 shares above are close to the unbound prior's, not equal to it by construction. Three selection paths
remain, each too small to measure at these sample sizes: C4 (a variable exponent) is rolled again when a term is
drawn again; a C1 site whose roll kept the term complete drops out of the count when the term drawn again needs no
completion; and a rate law or draw that fails for want of a completion discards its sites, and only terms C1 did not
relax can fail that way.

Measured on 2,000 seeded generator draws at the defaults (before simplification): completions split 31 % existing
quantity, 39 % new quantity of a setting unit, 30 % declared scale. Term redraws average 0.35 per completion and 0.24
per term (a term's count includes its function argument's); 6.3 % of terms need at least one, the 99th percentile is
5 and the 99.9th is 30, the cap. 16 of 11,963 terms used all 30 tries; each redrew its rate law, and no draw failed.
A heavier tail would show as generator time. Generator time stays at the unbound value (10.9 against 10.9 ms per draw
in this run), and lengths as written stay close: median 35 against 35 tokens, 90th percentile 183 against 177, 99th
1,554 against 1,423. Each draw has about 2.1 dimensional units against 5.9 unbound, and 2.8 distinct units among 7.6
inputs against 6.4 among 8.6. The setting size moves these as follows (same seeds):

| `setting_kinds` (info only) | dimensional units per draw (info only) | completions existing / new / scale, % (info only) | term redraws per completion (↓) | terms out of tries (↓) | draws failed (↓) |
|---|---|---|---|---|---|
| 1 | 1.8 | 34 / 41 / 25 | 0.27 | 13 | 0 |
| 1.5 (default) | 2.1 | 31 / 39 / 30 | 0.35 | 16 | 0 |
| 3 | 2.6 | 25 / 36 / 39 | 0.60 | 31 | 3 |

## Networks (`derivation.networks`)

A network draw replaces the generator's draw with probability `share`. It joins typed two-terminal components at
nodes and reads one of the network's quantities out in terms of others. It is a generic mechanism: any system of
components with an across quantity, a through quantity, node balance, loop compatibility and a material law per
component is an instance of it.

```yaml
derivation:
  networks:
    share: 0.2              # probability that a draw is a network draw (default 0: none)
    topology: {series: 1, parallel: 1, bridge: 1}   # topology weights (default: equal)
    nonlinear: 0.2          # probability that one component of a series or parallel network has a power p != 1
    swap: 0.3               # probability of each further observed coefficient or source value replaced by a flow or difference
```

With `networks` absent or `share: 0`, the catalog uses no extra random number, so every draw is the same as without
the key. With `share` > 0 the choice is made once per skeleton (a random number), and that skeleton's redraws are of
the same kind, so `share` is the share of network skeletons among accepted ones. The `topology` weights are those of
drawn networks: a refused network is redrawn from the start, and series and parallel networks are refused more often
than bridges (more of their readouts are trivial), so bridges are more frequent among accepted draws than their
weight.

**Premises.** Every component k has an across quantity e_k (a difference of the potentials at its terminals) and a
through quantity f_k (its flow). Flows balance at every node, differences sum to zero around every loop, and every
passive component follows its material law f_k = c_k e_k^p_k, with one coefficient c_k and p_k = 1 unless drawn
otherwise (p in {2, 1/2, 3, 1/3}). One component is the driving source: its difference or its flow is given.

**Topologies.** `series` (m components in one loop with the source), `parallel` (m components and the source between
two nodes) and `bridge` (two paths of two components each, joined between their middle nodes by a fifth component,
the source across the ends). m is 2 to 5 for series and parallel, 5 for a bridge. A power p != 1 is drawn only in
series and parallel networks, where every quantity of a state driven by a positive source is positive.

**Units.** Each network draws one across unit and one through unit with the generator's unit machinery
(`Gen.fresh_unit`: a setting unit under binding units), so every across-through product has one shared unit; a
coefficient's unit follows from its law,
unit(f) - p unit(e).

**Direction.** The target is a flow, a difference or a coefficient (equal weights), chosen among the network's
quantities. The observed quantities are the coefficients and the source value, with the target removed and, with
probability `swap` each, a further one replaced by a flow or a difference (a target among them is always replaced,
so m + 1 quantities are observed).

**Joint solve (`solve.solve_linear`).** A coefficient that is not observed drops its component's law. A non-linear law
with its coefficient and one of its quantities observed gives the other as a monomial; with neither observed, its
difference is kept as a parameter, or its flow if the linear premises fix the difference (at most one non-linear
component). The remaining premises are linear in the
unknown flows and differences, with exact polynomial coefficients. Before any readout, the rank of the system and of
its augmented matrix are computed exactly at three random rational points (a Schwartz-Zippel test). A system whose
rows constrain the observed quantities (a dependent observed set) is refused as `network inconsistent`; one that
leaves the unknowns undetermined as `network singular`. Pivots that are nonzero by construction (numbers, monomials
in quantities) are eliminated first; the remaining core of at most 4 unknowns is solved by Cramer's rule with
cofactor determinants (`network too large` above that). Every unknown is N / D with one determinant D, checked
exactly at a point.

**Readout (`solve.readout`).** The consequence for the target t is a polynomial in t: t D - N for a flow or
difference; the component's law with the solved difference and flow for a coefficient; with a parameter, the
resultant of the target's relation (affine in the parameter) and the law raised to an integer power. Its common
monomial factor is divided out. It is refused as

- `consequence zero`: every coefficient vanishes;
- `target cancels`: the target drops out;
- `readout zero`: the only root is t = 0;
- `consequence divisible by target`: t divides the consequence;
- `readout degree > 2`: the degree in t is above 2;
- `readout branch not uniform`: a degree-2 root changes branch between sample states;
- `readout trivial`: the readout has fewer than three observed quantities: it restates one premise (one component's
  law, a node or loop with two terms) or equates two quantities;
- `readout not explicit`: the target occurs other than as a non-negative integer power (not reached by networks);
- `network too large`, `network expression too large`, `expression too large`: a core above 4 unknowns or a polynomial
  above 4,000 terms;
- `network no state`: no positive sample state in 20 tries;
- `readout check failed`, `readout not exact at a sample state`: the readout does not reproduce a sample state
  exactly (a failed self-check; not expected).

Degree 1 gives t = -a0 / a1, degree 2 the root (-a1 + s sqrt(a1^2 - 4 a2 a0)) / (2 a2) whose branch s holds at the
sample states; the branch is recorded in the trajectory. Of the written forms with and without negative powers, the
shorter is kept. Every accepted readout is evaluated exactly at two sample states (random positive rationals for the
coefficients and the source value, the rest solved) and must equal the target's value there.

**Substitution.** An observed coefficient of the readout may then be eliminated by a law of the generator, through
the generator's own substitution step and weights (`p_sub`), so a coefficient may itself be a derived law.

A network draw returns the same `(trajectory, expression, prefix tokens, names)` as `derive.sample`, so max_written,
simplification, the redraw counts and `max_redraws` apply to it unchanged. Refused networks and readouts are counted
in `derivation_redrawn` under the causes above.

## Angle premise and approximation step (`derivation.weights.angle`)

Off by default (`angle: 0`): every draw is the same as before, no extra random number is drawn, and an entry carries
no regime, so its data come from the catalog's own support sampler unchanged.

```yaml
derivation:
  weights:
    angle: 0.04             # share of draws with an angle premise
    angle_fns: {sin: 1, cos: 1, tan: 1}
    approx: 0.5             # share of angle premises whose relation takes the small-angle step
    angle_bound: 0.1        # the step's regime: |theta| <= angle_bound
    approx_rtol: 0.01       # the step's criterion
```

**The premise.** In a draw with an angle premise, one balance term (other than the subject's) carries a projection
factor f(theta), f in `angle_fns`: a component along a direction at a new dimensionless angle theta, an input that is
never eliminated. The premise is drawn once per draw and placed in the first balance the derivation builds (every
balance has its subject and at least one other term); a derivation without a balance, a rate law alone, cannot take
it, and that is counted (`angle premise drawn, not placed` in `Gen.approx_stats`, next to `angle premise` for a placed
one).

**The step.** With probability `approx` that relation takes the small-angle step: f(theta) is replaced by the first
terms of its Taylor series at 0. At order 1, sin theta -> theta, tan theta -> theta and cos theta -> 1 - theta^2/2 (the
cosine keeps its first correction, so a balance of L and -L cos theta composes to L theta^2/2, not to 0); order 2 adds
one more term of each series. The step's laws are built with theta possibly negative (its regime holds both signs),
so where a law needs theta's sign, for instance to invert an even power, it records that sign as a premise rather
than taking theta positive like the other inputs; the parent relation is built the same way. After composition the generator checks the formula against the formula the parent
relation gives (`approx.check`): with the other quantities fixed, theta takes 9 evenly spaced values over the regime
[-angle_bound, angle_bound], and the largest |formula - parent| over the values where the parent is real must be at most
`approx_rtol` times the largest |parent| there. This is the error relative to the parent's range in the regime, not
to its value at each point, since the parent may cross zero there. It is measured at those 9 values only: it bounds
the error there, not between them, and a sub-interval's grid evaluates other values, so the criterion is not monotone
in its interval. The check is made at 8 settings or more, with
magnitudes log-uniform over 10^-3 to 10^3, each negative with probability 0.25. Order 1 is tried first, then order 2,
on the same points. If neither holds, the step is not taken and the parent stays. The generator counts the outcomes
in `Gen.approx_stats`.

**The data.** The angle column of an entry whose formula keeps a step is drawn inside the regime. The box endpoints
for that column come from a Cauchy(0, `angle_bound`) truncated to the regime, through its inverse CDF, so no value
piles up at the bound. Every other column is drawn as the support prior draws it. This needs a box support prior: a
`sampler` over `uniform` or `uniform_real` with `low`/`high` endpoints, independent dimensions and no transforms.
Anything else raises. The endpoints of every column must be drawn in one call, so that the regime column is known: a
box batch or `per_column_params` draw them so; a sampler that draws one parameter set for all columns is refused
(ValueError).

**The realized rows.** The short formula stands for the data it is shown with, so at realization the catalog checks
the formula against its parent on the realized rows (`approx.line_misses`). This is the step's criterion with the
regime replaced by the interval of theta that the rows span. For each row, theta takes 9 evenly spaced values over
that interval plus the row's own value, and every other column keeps the row's value. A row misses when the parent is
not real at the row itself, or when the largest |formula - parent| over the values where the parent is real exceeds
`approx_rtol` times the largest |parent| there (a formula not finite where the parent is counts as a miss). If any row
misses, the whole entry is refused: `CatalogEntryError`, so the source writes a placeholder with the reason and makes
no further trial. Refusals are counted by cause in `DerivationCatalog.realization_refused`. The catalog never falls
back to the parent, because on a box of |theta| <= 0.1 the data cannot tell sin theta from theta. An entry is refused
too when its parent holds a quantity that the formula lost (terms that cancel once the series is in: the data have no
column for it) or when the parent cannot be compiled. The rule is the same for every formula, a formula with a pole
in the box included (q1 / (q3 - q2 sin theta) with sin theta = q3/q2 inside it): a draw is refused when any realized
row misses the criterion, and kept when every row meets it, whether or not the regime holds a pole somewhere.

The realized rows are all the rows of a problem: validation rows are split from the same realization, and a generated
entry draws no rows apart. Later stages transform these rows (rounding, errors in x, changes of units) but draw no
new ones.

Stored skeletons keep their regime and approximation (`create`, `entries`); `save` refuses a pool that holds them,
since `skeletons.pkl` does not store them.

### Measured

On a units-bound catalog with networks, one realization per entry, four processes at once on one machine:

| Setting (info only) | Entries (info only) | Entries carrying a step, 95 % interval (info only) | Refused at realization, share of step entries (info only) | Mean time per entry (↓) |
|---|---|---|---|---|
| `angle: 0` (premise off) | 4,000 | 0 | – | 200 ms (medians of 1,000-entry chunks 44–48 ms) |
| `angle: 1`, `approx: 0.5` | 8,000 | 2,563 = 32.0 % (31.0–33.1 %) | 194 = 7.6 % (6.6–8.7 %) | 225 ms (medians 50–61 ms) |

With `angle: 1`, the generator tried 2,673 steps: 2,558 were taken at order 1 and 55 at order 2, and 58 kept the parent (15 miss the criterion at both orders, 43 cannot be verified). Of the 194 entries refused at realization, 193 have a row that misses the criterion and 1 a parent that cannot be checked on the rows.

## Replay checker (`symbolic_data.derivation.replay`)

An offline check that a draw's formula follows from its premises; it never runs in the data stream.

```python
import numpy as np
from symbolic_data.derivation import derive, replay

tr, e, tokens, names = derive.sample(np.random.default_rng(0))
report = replay.check(tr, e, rng=np.random.default_rng(1))
report["verdict"]        # pass | extinction | unevaluated | no real point | undecided | misses outside a premise | fail
report["laws"]           # one entry per law: kind, role, verdict, points, checks {name: [holds, fails]}, worst residual
report["composition"]    # the formula against the root law's value
```

Each law's premise is written out again from the law's own data (its terms, exponents, coefficients, network layout)
and evaluated with mpmath, apart from the generator's solver:

| law (info only) | what is checked (info only) |
|---|---|
| balance | the sum of its terms vanishes at the law's solution (where the solved quantity enters under an even root, as q^num = (-rest / S)^den) |
| order-1 rate law | (dy/dt)^num = (sum_k c_k (y - r)^a_k t^b_k)^den for p = num/den along the solution, and y(t0) = y0 (t(y0) = t0 when solved for t) where the integration constant is an initial value; solved for a coefficient, the law's solution for y meets y(t0) = y0 and the coefficient's value at the point puts the point on it (or on the solution for t); the point lies on the law's solution through its start (value check, below) |
| order-2 law | y'' = sum c_u (y - r) + sum c_v y' + sum c_s along the solution; the point lies on the solution through y(0), y'(0) (value check, below) |
| rate | the quantity equals the partial derivative of the differentiated law, the law's other quantities held fixed |
| network | the readout equals the target at exact states of the network (potentials falling along every passive component, positive path flows, the coefficients their laws give), points on the solution set of the network's premises |
| composition | the formula at the leaves equals the root law's value computed law by law |
| approximation step | the produced relation (the parent with its atom replaced by the series) holds as a balance; the formula stands for the parent's formula within the step's criterion: given the realized rows (`check(tr, e, rows=...)`, leaf quantity -> values), at each row over the interval of theta the rows span, the realizer's definition; otherwise at the sweep points, over the regime |

Rates and second derivatives come from the solution by numerical differentiation (implicitly where a law is solved for
its independent variable or a coefficient), with the step 2^-(prec + 10) max(|x|, 1): fixed where the variable is
at most 1 and relative to it above. A fixed step rounds away at large values (t + h = t at the working precision),
and a relative step at a tiny value (10^-4000) is too small for a solution that varies on a scale near 1 there; in
both cases the derivative comes out 0. Points are random positive rationals for the leaves (the generator takes
every input quantity to be positive), alternating between p/q with p, q in 1..30 and the same spread over eight
decades, with every intermediate computed from its own law. The checker checks a law where the derivation's own
premises hold: positive leaves, the generator's own constants, and times from the law's start on. A time leaf read
against a start that is a leaf is drawn from that start on: drawn before it, it is drawn again as the start plus a
positive leaf (past the latest start, where laws of different starts share it). A point whose time is still before
a law's start (t < t0; an order-2 law starts at t = 0) is not checked for that law and is counted apart (`before`):
the law makes no claim there. A point where a sign premise of the law (see the generator's sign premises) is real
and not positive is likewise not checked for that law and is counted apart (`outside`); a premise that is not real at
the point leaves the point to the law's own evaluation, which finds the law not real there. At each `outside` point
the law's checks are also run with its premises set aside, on a step budget of their own, and a point where the
formula misses is counted (`outside_misses`, with the checks that miss in `outside_checks`). A miss there is set
apart only where no solution through the start continues to the point: a value check past the solution's end, and a
rate-law miss where the point's value check finds that the solution through the start blows up or leaves its domain
before the point, so the law claims nothing there and the formula's continuation is not its solution. Every other
miss counts. Past a branch point solutions through the start exist (not unique, each bound by the rate law). Past an
extinction one exists too, the rest state at the reference (unique forward for a decay such as dy/dt = -k sqrt(y)),
and a formula that rises again past it misses the rate law: outside a premise that miss counts, named
`rate law past extinction: the solution rests at its reference state, the formula does not`, while inside the
premises it is counted apart as extinction. A miss that counts marks where the law makes no claim (a limit of its
domain, a branch point, a tie), where the system continues in a way the formula does not describe (past an
extinction), or a wrong formula that a premise hides, so a law with any is not `pass` but `misses outside a premise`,
counted apart. A check that is not decided at an `outside` point (the outside budget spent, a miss beyond the
magnitudes the checker evaluates, a value check the path does not decide) is no hold either, as at a point inside: a
law with a counted miss keeps `misses outside a premise`, with such points counted beside it (`outside_undecided`),
and a law with none is `undecided`, for `outside: <reason>` (`outside: cap` where the budget ran out). A law with no
point inside its premises is unevaluated unless an `outside` point misses or is not decided. Every law is evaluated at 16 points or more where it is
real at all: up to 32 sweeps of all laws, then up to 1,000 wide points for each law still short.

An order-1 law whose start-against-reference sign (y0 - r) was unknown when it was solved needs 4 points on each side
as well, since its solution takes a different form on each. Each law reports, per side, the points where it is real
(`sides`) and the points that reached that side (`sides_tried`). A side reached 50 times is given up (the law is real
at fewer than 4 of them there). A side can also stay out of reach in all the sweeps: positive inputs fix the start's
sign although the solver could not tell it (y0 - r = q3 + q4, a sum, is not taken to be positive).

A check holds within a relative 1e-12 of its scale. One that misses is evaluated again at 160 and 640 digits, and,
where the check's own evaluation produces values with more digits than that, once more with as many digits as they
have plus 60 (terms that large can cancel to a small residual). The magnitude bound, 2^131071 (about 10^39456), is the
largest for which that last evaluation stays within 50,000 digits. Beyond it, only values that enter a sum need the
digits: a product, a power or a function value is rounded relative to its own size, and only a sum can cancel. So
values beyond the bound inside products size nothing; the evaluation is sized by the values that enter a sum (an
operand of a sum in a formula, the value of a formula or a term, which the checks add and subtract). A formula w
exp(K s)^2 exp(-K s)^2 is w at any K, and a check that misses with it is decided. Where values beyond the bound enter a
sum, no evaluation has the digits the check needs, and a check that still misses is not decided: the point counts
as a `large` miss, and the law cannot pass (`undecided`, below). Then a check that misses gets a float floor: how far its residual moves, at the digits of
its last evaluation, when every float literal of the solutions moves by 1e-15 (folded float coefficients carry their
rounding, which a steep function such as exp of a large argument can raise above 1e-12; a wrong solution misses by
orders of magnitude more, and a residual without float literals gets no floor). Each literal moves up or down, in four
patterns of directions, and the floor is the largest move of that check over the patterns that evaluate it. Where
every pattern takes a value out of its domain or the check onto another branch (sin of an argument near 10^16, which a move of 1e-15 turns by several radians), the moves
are made 16, 256, then 4,096 times smaller, and the first that evaluates measures the floor. Such a move is smaller
than the literal's own rounding (the unit roundoff 2^-53, about 1e-15 / 9), so it is read against that rounding: a
miss within the move as measured holds; a miss beyond the move scaled back to the rounding (16 / 9, 256 / 9 or
4,096 / 9 times) fails; a miss between the two is not decided (`floor unmeasured: below the literal's rounding`),
since scaling assumes the residual linear in the literal, and a steep bounded term, which a smaller move shifts by
far less than its range, would be scaled to far more than it can move, passing a wrong formula. Where the scaled move
reaches a thousandth of the check's scale, no miss is decided (`floor unmeasured: scaled move saturates`). Only a
point within about 1e-15 (relative) of the edge of a domain needs a smaller move; a formula that evaluates at the
standard move is not scaled. **Limit.** These points cost verdicts: a correct formula whose residual lies between
the two moves is left undecided, not passed, and the scaled-back move can fall short of the literals' rounding: where
the roundings of two literals add while every pattern of moves cancels them, a correct formula can fail there (a
case read from the rule, not constructed). A floor
is measured where the moves are linear in the literals: where, at the standard move, they shift the residual by a
thousandth of the check's scale or
more (cos of a phase near 10^28, which a move of 1e-15 turns by 10^13 radians, moves by anything up to 2, so the
largest move over the patterns can fall short of the residual or exceed it by chance), the moves are made 2^16,
2^32, ..., 2^128 times smaller, at digits that resolve them, until one shifts it by less, and that one is scaled
back, but to no more than the largest shift measured at any of those sizes (1e-15 included): a steep bounded term
(K (sin(L) - sin(fl(L))) with L near 1e18) moves by at most its range under any rounding, while its slope at 2^-16 of
the move, scaled back by 2^16, can exceed the check's scale. The cap has a limit: a float error that is unbounded in a
literal (a term near a pole, t / (c q - K) with c q - K at the rounding of a folded 1/c) can exceed every move
measured, so a correct formula with such an error fails unless a backward route (the coefficient's backward error,
below) explains it; a false fail is listed and read, where a floor that spans the scale would leave a wrong formula
with a bounded steep term undecided. Before a miss counts as failing, its floor is measured once more, literal by
literal: the sum, over the float literals the check reads, of the residual's move when that literal alone moves,
each taken at the first move (1e-15, then 16, 256, ... times smaller) where moves 16 and 256 times smaller shift the
residual 16 and 256 times less, scaled back, and no more than the largest shift that literal's moves made at any of
those sizes (1e-15 included). No two literals cancel there, as a literal and its folded inverse
(1.8122826349084997 and -0.5517903116974295) do in every pattern that moves them in opposite directions. A literal
inside a steep function, in a term too small in the check for its moves to reach a thousandth of the scale (sin of an
argument near 7e19 weighted 10^-6), is measured where it is linear; its slope scaled back to 1e-15 would overstate
what its rounding can do, since no rounding moves the term by more than its range, and the cap keeps it to the shifts
measured. A miss counted apart (past a blow-up, the domain's end or extinction, or at a y the solution never reaches
from the start) is not measured again, nor is a miss of a law that has already failed: it counts against the floor of the
patterns, so a law's count of fails after its first is an upper bound, while its verdict is exact. Every evaluation under moved literals counts against the draw's cap
(`replay.check(..., float_cap=...)`, default 400, `None` for no limit); past it a miss is not decided (`float`). A miss counted apart (past a blow-up, the domain's end
or extinction, or at a y the solution never reaches from the start) is not a check of the law and stays counted
apart, past the cap and under a floor that spans the scale. A miss counted apart past extinction counts toward the
law's extinction, which can start the extra points drawn before the extinction time.
The literals move in exact arithmetic, so a move below 1e-16 is not lost to double
rounding. A floor that reaches the check's own scale decides nothing (every residual the check can have lies within
it): the point is not decided (`float`), and the law cannot pass (`undecided`). Holds within a smaller floor are
counted per law (`float`).

A law solved for a coefficient checks the coefficient's value at the point against the law's solution through the
start: the solution for y must give the point's y, or the solution for t its t. A direction that misses is judged by
the coefficient's backward error instead: one Newton step in the coefficient that puts the point on that solution,
which holds where the step is within 1e-12 of the coefficient. The composition can be ill-conditioned where the
coefficient's formula is not: dt/dy = c k - K with c a float holds k to the rounding of the float 1/c, and the
solution y = y0 + t / (c k - K) multiplies that rounding by K / (c k - K). A rate fixed only up to its sign
((dy/dt)^2 = RHS) has two solutions through the start; the solver's takes the positive root, and a coefficient's
formula found through it serves both. Where the law is autonomous (no t on its right-hand side), the other solution
is the solver's reflected in time about t0, and a point on it is counted as `inverse (other branch)`; it holds only
where the reflected solution's own residual does: the solver's solution at the reflected time must follow the root
form of its own branch, dy/dt = +RHS^(1/k). A point past the reflected solution's zero, where it rises again (a
solution of the squared law only through y = r), misses that residual and fails as `inverse (other branch): own
residual`. Both reflected checks carry their own float floor: the largest move of their residual when the float
literals of the coefficient's formula and of the solution move by 1e-15, or by the smaller moves above, read as
there (the reflected solution subtracts nearly equal terms where the formula holds the coefficient to a
float's rounding, as above).

**Value check.** A rate law and its start can hold at every point of a formula that jumps from one solution of the
law to another between the points (a step w s with s a sign switch, constant wherever the formula is evaluated). So
each point of an order-1 or order-2 law is also checked against the law's solution through its start, found apart
from the generator's integral table and its inversion (`integrated value`).

An order-1 law is separable, y'^p = f(u) g(t) with u = y - r and f, g sums of powers (one of them a single power). A
rate power p of even denominator (p = 1/2: sqrt(y') = f g) is read as y'^num = (f g)^den, the generator's and the
checker's convention alike: sqrt(y') = f g is solved as y' = (f g)^2. Where f g < 0 the written law has no real
reading (a square root is not negative), and the formula is the solution of y' = (f g)^2 there. A right-hand side of
one power on each side whose sign is negative everywhere is refused; one of open sign (an affine f, say) records no
premise f g > 0. It is
integrated as Phi(u) = int f^(-1/p) du from the start's u0 = y0 - r and Gamma(t) = int g^(1/p) dt from t0, and the
point lies on the solution where Phi(u) = Gamma(t), within Phi of the band u -+ 1e-12 (|y| + |r|). Phi is integrated
in pieces between the obstacles of f: its roots (isolated exactly by Sturm sequences, then bisected on P's exact
sign to the working precision relative to the root, however small), 0 and infinity; in closed form on
tails where one power dominates, by quadrature at 50 digits elsewhere. The integrand's local power kappa at an
obstacle decides exactly whether the solution reaches it in finite time (kappa > -1 at a point, kappa < -1 at
infinity). Reached, it ends the solution: an extinction (a root of f where the rate vanishes, as for dy/dt = -k
sqrt(y)), a blow-up (the value or the rate becomes infinite), or the end of the domain (0 under a fractional power).
A point past an extinction counts as extinction, as for the rate law. A point past a blow-up or the end of the
domain, where the formula is real but the law's solution no longer exists (tan continued through its pole), is
counted apart (`past`) and is neither a hold nor a miss. For an even numerator of p (y'^2 = ...) the solution can
turn at a root of f (the sine through its maximum), so a point past such a turn whose value misses is not decided
(`branch point`); and its sign can switch wherever g vanishes, so no point past a root of g is decided (`g root`).
For an odd numerator a root of g only reverses the motion, and Phi(u) = Gamma(t) holds through it. Where one side of
the separated rate is identically 0 at the point's coefficients (f = 0 or g = 0 for every value: every coefficient of
its polynomial is 0, as where two leaves drawn equal cancel a coefficient; its written powers are still read, as where
the coefficients do not cancel, so 0 u^(1/2) at a negative start leaves the start not real), the rate is 0 along the
whole path, since the integration holds the coefficients constant over it: the law's solution stays at its start,
y = y0 at every time, and the value check compares the formula with y0. Where the law gives dt/dy instead (p < 0), dt/dy is 0 for every
y: its solution is t = t0 for every y, so solved for t the formula is compared with t0 (its own dt/dy = 0 there is
the law's rate, not a division by zero), and solved for y no time after the start is on it (a formula real there fails, as where the law has a solution and the formula is not real).
A point where the other side is not real at the start or on the way is not decided by this: it is skipped and
counted per law as `tie`, as a pole is, and a law with no other point is `unevaluated`; a check that misses there
still fails. **Limit.** Where the law gives dt/dy, its domains are read as for the still law, not along its own
solution t = t0: the vanished side's written powers at the start y0 only (not along y), and g along [t0, t] (not at
t0 alone). The two differ only for a negative t0, or a fractional power of y - r with y - r < 0 away from the start;
there a correct formula can fail, and a point can be counted as a tie that the solution does not reach. Drawn leaves
are positive, so the generator's laws do not reach these inputs. The integration does not decide a
point either where Gamma, the
integral of g from t0 to the point's t (or its extreme on the way), is within 10^-15 (relative) of the value Phi takes
at the first obstacle from the start, so that the evaluation cannot tell whether the solution has reached that
obstacle by then (`at the end`); where the quadrature's error estimate exceeds half its digits (`quadrature`); or
where the start itself is not evaluated (`no start`): the start is read from a dependent solution the solver did not
give (a constant that is a phase; an order-2 law's y(0) and y'(0)), or a value on the way to it or along the
propagation (the start, a coefficient, the reference state) is not real or not finite at the point. A start on a root of f that is not Lipschitz (kappa > -1 there) has more than one
solution (y = 0 and y = (k t / 2)^2 from dy/dt = k sqrt(y), y(0) = 0): not decided (`start on a branch point`),
never a pass or a fail; a start on a Lipschitz root is the constant solution. The check runs in every role: the
point's y and t are read from the leaves and the formula, and a coefficient's value from its formula.

Solved for t, the point's y is given and the formula's t is checked, and only times from the start on count. A point
whose y the solution through the start never reaches from the start on (beyond an obstacle it does not pass, as y = r
for dy/dt = -k (y - r)^3, whose t formula is real on both sides of r; or only before the start, as y < y0 for
dy/dt = k) has no time on the law: counted apart (`past`, `never reached`). A point it reaches, given a time past
the solution's end or before the start, fails: the solution is there at another time. For an even numerator the two
solutions leave the start toward the two sides of y0, and a formula follows one, the direction of its dt/dy at the
start: a point on the other side is never reached on it (counted apart), unless that solution reaches a root of f
on its way, where it may turn back (`branch point`, not decided). Where that direction is not read, only a no that
holds on both solutions is decided (the side toward the point has no real rate, as for y'^2 = -k y from y0 > 0); a
point either solution reaches is not decided.

Solved for a coefficient, a point that misses is a fail only where some value of the coefficient puts it on the
solution through the start: the formula then gives the wrong one. Where none does, the law itself has no solution at
the point, and a formula real there is counted apart (`past`, `no coefficient value`), as a value past a blow-up is.
For an order-1 law of a single power, y'^p = C u^a t^b, this is decided exactly: C is affine in the coefficient, so it
takes every real value, and the obstacles of f lie at u = 0 whatever C is; a point beyond one from the start (on
the other side of y = r from dt/dy = k u t, say, where the formula depends on u^2 only) has no coefficient, and
otherwise C^(-1/p) Phi_1(u) = Gamma_1(t) gives every candidate, each checked as above. Each candidate C gives the
coefficient's value k* that reaches the point, and where the formula's k lies within 1e-12 of one, the check holds
by that backward error, as the inverse check does: the solution through the start with the formula's k can miss by
everything where its rate cancels (1.1 k / A + A / B with A / B = 3e27 and the rate -6e5 carries the 1e-17 rounding
of the float 1 / 1.1 at 3e10, under every move of the literals too). A check its float floor leaves undecided is judged
the same way. For an order-2 law the
coefficient is scanned, 8 steps per decade over 12 decades either side of its value and of both signs, outward from
it, in the law's declared case; a sign change of the propagated value minus the point's, narrowed by bisection to a
value that meets the point within 1e-12, shows a coefficient exists and the miss stays a fail. Other points that miss
(several powers, a start that is a phase, nothing found by the scan) are not decided (`coefficient not decided`).
This runs once per point that still misses after more digits and its float floor.

An order-2 law, y'' = Uc (y - r) + Vc y' + S with constant coefficients (every one the generator draws, homogeneous
or with a constant source), is propagated from its start at t = 0, where its constants are set (y(0) and y'(0) from
the solver's solution for y), to the point's t by the matrix exponential of z' = M z, z = (y, y', 1), at as many
digits as the cancellation among its parts needs (more than 50,000: not decided, `large`). A law critically damped
as written, its restoring terms the expansion of -(1/4) (sum of its damping terms)^2 with every fitted coefficient
read as the decimal it is written as (6.556 and 10.745284 = 6.556^2 / 4), is propagated on its exact double root
(Uc = -Vc^2 / 4 at the working precision): in binary those two literals miss the double root by a rounding (3e-17
relative), which tens of thousands of e-folds amplify past the tolerance. A law whose fitted square is not the exact
product of its written damping coefficient (0.6400000000000001 for 1.6, say; the generator does not write one) is not
critical as written, and it is checked as written. Solved for t, a formula
time before the start is not decided (`before the start`): whether the solution reaches the point's y from the start
on is not decided for an order-2 law, so such a time cannot be told from a wrong one.

A value below the magnitude bound in size (exp of an argument below -90,852, a power of a number near 0) raises the
same way as one above it; the formula's value need not be small (r + (y0 - r) e^(-K t) is about r). Such a point is
evaluated once more with a bound 16 times as wide and holds there, or, where the law has a solution at the point
(decided as for a formula too large, below), is not decided (`small`): a formula that fails there (its value times
e^(-K s), with s a sign switch) cannot be told from one that holds (plus e^(-K s)) without those digits.

Each law has a budget of 2,000,000 steps over all its points (an integrand value, a quadrature or bisection step, a
matrix product of a propagation, counted higher at higher precision; `replay.check(..., cap=...)`, `None` for no limit), so its time is bounded by work, not by the clock, and
decides the same way on any machine. Once the budget is spent, its remaining points are not decided (`cap`). So is a
miss whose float floor the budget cuts short (the moved evaluations run out of steps, or leave the check undecided):
its floor is not measured, so it is neither a hold nor a fail. A matrix exponential whose squarings alone would exceed
the steps left is not attempted: that point is not decided, and the law's other points are still checked.

Verdicts per law: `pass` (every check holds at every evaluated point), `fail` (a check misses at an evaluated point),
`extinction` (every miss is the rate law's at a point past the time its solution reaches the reference state, where
y - r changes sign or touches zero between t0 and the point's t: a decay that reaches zero in finite time, as
(sqrt(y0) - k t / 2)^2 from dy/dt = -k sqrt(y), continued past it; the law holds everywhere else, and its rate law holds at some point). Where every point the
sweeps draw lies past the extinction time, points closer to the start are drawn (the start plus a time 10 to 10^30
times smaller); a law whose rate law holds at none of them is `undecided` (no point before extinction). Extinction needs a
law that can stop at its reference state: the rate RHS^(1/p) must vanish at y = r (every exponent a_k / p > 0, so
that y = r is a solution too) and reach it in finite time (its leading power near r below 1). A rate with a term that
does not vanish there (dy/dt = -k) passes through r and follows the law on the other side, so a formula that turns
back at r fails. The extinction time is searched by a scan of [t0, t] spaced evenly and geometrically towards each
end, a decade at a time, down to the working precision: until the point equals the end, or the solution there has
equalled its value at the end within 10^-38 for three decades in a row (a fast decay can reach its reference within
10^-5000 of the interval after t0 = 0). A sign change counts only where it is a zero rather than a pole. `undecided` (no check misses,
but at some point one is not decided: a `large` miss, a `small` value where the law has a solution, the step budget
spent, or a value check the path does not decide, counted per law by reason in `undecided`; a law that is not
decided does not pass). `no real point` (the
law's solution is real at no point where its inputs are), `unevaluated` (its inputs are never real, or its values lie
beyond about 10^39456, far outside any float; such points are skipped and counted per law as `large`).
Formulas are evaluated as they are written: x^(1/3) is written rootn(x, 3), which is real for x < 0 (x^(-1/3) is its
inverse); other fractional powers of a negative number are not real. A factor of exponent 0 is 1, at 0 too. A division
by exactly zero (a pole, or a removable singularity such as (e^(k t) - 1) / k at k = 0) happens at single points of
the inputs and decides nothing about the formula: such a point is skipped and counted per law as `pole`. So is a
point where a rate law's own rate is infinite (dy/dt = -k / (y - r) at y = r) and the formula, solved for t, gives
dt/dy = 0 there.
An order-1 law's value check that still misses after its float floor is read once more where the law has an
obstacle (an equilibrium the solution approaches, the end of its domain). A float floor cannot measure a miss there:
beyond an equilibrium the solution never reaches the formula's value, and the check reports the value as beyond it
(not a residual), whichever move of the literals is made; inside it, the residual in time is flat in the state. So
each float literal is moved alone by 1e-15 relative, up and down, as for `no real formula`; if the unmoved formula's
values all lie on one side of the law's obstacles and any single move puts them on the other side, the point is not
decided (`float`): a saturated tanh solution whose formula folds (c / 2)^2 into a float reaches its equilibrium only
to that float's rounding. What this cannot catch: a formula wrong only within that reach of its literals (about nine
float64 steps) at an obstacle of its law; an equilibrium off by 1e-9 relative is crossed by no move, and that point
fails. Before the floors, a strict check whose order-1 value check misses is evaluated again with the path integrals
(which otherwise run at 50 digits) at each digit count of the ladder in turn, until one decides the point: a
coefficient near 1e49 puts a solution's blow-up within 1e-49 relative of its start, and the point's time, which lies
before the blow-up, compares equal to it at 50 digits. A deeper evaluation replaces the miss only where it holds or
puts the point past the solution's end (counted apart); one that misses again or runs out of the step budget leaves
the miss as it was, so the budget never turns a fail into an undecided point.
A point where the law's formula is not real, or too large to evaluate, while the law itself has a real solution there
is a fail (`no real formula`, `formula too large`). A formula that is not real only by rounding is not failed: a
`no real formula` point is evaluated again with each float literal moved alone by 1e-15 relative (about nine
float64 steps) up and down, and if any single move leaves it no longer failing the point is not decided (`no real
formula: float`).
Then, at the last working precision of p bits, every fractional power whose base is negative is read once more with
that base taken as 0 where the base is a rounding residue: evaluated again at 2p + 64 bits, it changes sign or shrinks
by more than 2^(p/2). If the formula is then real, the point is not decided either (`no real formula: precision
edge`); otherwise it fails. Both leave the law `undecided`, never `pass`. What this cannot catch: a formula wrong by
less than about 1e-15 relative at the edge of its domain, and one whose base is truly negative by less than about
2^(-3p/2) of its terms (below 10^-900 relative at 640 digits). Where that premise is not decided, the point is skipped and
counted per law with the reason (`premise`). A point whose law's own solution lies beyond the magnitude bound too is
skipped as well (`large`): nothing is evaluated there, so a formula wrong only at such points is not caught. The
`premise` and `large` counts report how many points a wrong formula could hide behind; they are not assumed away. A
miss is never skipped: one the checker cannot decide makes the law `undecided`, not `pass`. The premise is decided exactly for a
balance (its quantity enters every term as a power, so with v = q^(1/m) the balance is a polynomial in v whose real
roots in the quantity's domain Sturm's theorem counts; a balance in a root of its quantity is compared with that
quantity's cofactor, each term read without its factor of the quantity, so a solution of 0 is evaluated, not divided
by); for an order-2 law in the dependent role by the condition of its declared case at the point (the regime's sign
of c0 - c1^2/4, of Uc for an oscillation; it is linear, so its declared case has a real solution for every t where
the condition holds) and by its coefficients, source and reference state being real there; and for an order-1 law by
integrating it from its start, as in the value check: solved for y, a real solution exists at t iff the integration
reaches t with real, finite values (a blow-up, an extinction or the end of the domain before t means none; for an
even numerator, whose two solutions y' = +-|f g|^E leave the start, along the formula's own, the one with its rate's
sign at the start; where that sign is not read, because the rate is 0 there (g(t0) = 0) or the formula has no real
rate there, only a no that holds on both solutions is decided (neither direction has a real rate, or both
solutions end before t), and the point is otherwise not decided, since accepting whichever solution passes would
decide for the formula by default); solved
for t, iff the solution reaches the point's y at a real time from the start on with a real rate on the way (for an
even numerator, f g >= 0 on the way, along the formula's own solution). A formula too large to evaluate fails only where every
nonzero real solution of its balance lies within the magnitudes the checker evaluates (2^-131071 to 2^131071: a
solution too small is as far outside as one too large), or where an order-1 solution exists at t with y - r within
them (an odd numerator; its two solutions leave an even one undecided), and only after it is evaluated once more with
a bound 16 times as wide: an intermediate value can overflow where the formula's value does not (x e^K / (y e^K)),
and there it holds or fails by its own checks. Laws solved for a coefficient, order-2 laws in other roles, rates and
network states are not decided, and such points stay skipped (`not decided: ...`). A draw takes the first of fail,
misses outside a premise, undecided, no real point, unevaluated, extinction, pass that any of its laws has. Notes flag a rate
whose held quantities themselves depend on the differentiation variable.

New relation kinds plug in through `replay.RULES`: `rule(ctx, q, node, env) -> [(check name, residual, scale)]`,
raising `replay.Skip` where a point is outside the law's real domain.

Measured in two seed sets (seconds per draw on one core of a machine shared with other jobs). Set 1 draws with seed `[9, i]` and replays with `[10, i]`,
up to the first 1,000 accepted draws per configuration. Set 2 draws with `[41, i]` and replays with `[6, i]` for every
i in 0..2499; a draw the generator refuses is not replayed. The last row draws networks as the catalog prior does at
`derivation.networks.share: 1.0`: one random number for the share, then the network draw (`network.sample` itself does
not read `share`, so passing it there gives the networks row).

| seed set (info only) | configuration (info only) | replayed / refused (info only) | pass (info only) | extinction (info only) | undecided (info only) | no real point (info only) | unevaluated (info only) | fail (→ 0) | timeout (→ 0) | s per draw, median / p99 (↓) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | default | 1,000 / 0 | 898 | 3 | 43 | 48 | 6 | 2 | 0 | 0.073 / 18.0 |
| 1 | `bind_units` | 1,000 / 2 | 897 | 1 | 52 | 40 | 8 | 2 | 0 | 0.078 / 22.0 |
| 1 | networks | 1,000 / 642 | 941 | 1 | 22 | 31 | 3 | 2 | 0 | 0.040 / 9.7 |
| 1 | networks + `bind_units` | 1,000 / 629 | 938 | 2 | 24 | 30 | 5 | 1 | 0 | 0.042 / 11.1 |
| 2 | default | 2,500 / 0 | 2,244 | 6 | 109 | 129 | 10 | 2 | 0 | 0.069 / 20.4 |
| 2 | `bind_units` | 2,499 / 1 | 2,230 | 5 | 133 | 102 | 21 | 8 | 0 | 0.061 / 23.6 |
| 2 | networks | 1,505 / 995 | 1,411 | 3 | 40 | 42 | 6 | 3 | 0 | 0.043 / 12.6 |
| 2 | networks + `bind_units` | 1,484 / 1,016 | 1,393 | 1 | 36 | 45 | 6 | 3 | 0 | 0.046 / 16.4 |
| 2 | networks, as the catalog prior draws them | 1,523 / 977 | 1,442 | 0 | 33 | 42 | 4 | 2 | 0 | 0.035 / 7.6 |

A timeout is a draw stopped after 900 s; the p99 is over the draws that finish. Of the 25 fails, 19 are order-2 laws
solved for their coefficient, where the formula squares a principal inverse (acos or asin) and so loses the sign the
point needs; 3 are order-1 laws solved for t whose formula gives another time than the solution through the start,
and 3 have a formula that is not real where the law has a real solution. Most no-real-point draws have a balance whose terms all have one sign, which has no solution on positive
leaves. These counts were measured before laws carried sign premises, so they have no `outside` points and no
`misses outside a premise` column.
