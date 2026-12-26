# Holdout & leak-safety

A `ProblemSource` applies holdout/filter rules as part of its usage policy, via a `holdouts:` block.
Each rule is one of:

- **`{exclude: <ref>}`** — *decontamination*: drop any problem whose **skeleton** matches one in the
  excluded catalog.
- **`{filter: {...}}`** — drop any problem that fails a structural predicate.

```python
from symbolic_data import ProblemSource

source = ProblemSource({
    "catalog": "lample-charton-v24",        # an open generative training recipe
    "sampling": {"n_support": "prior", "n_validation": 0, "size": 1000},
    "holdouts": [
        {"exclude": "fastsrb"},             # decontaminate against the held-out benchmark set
        {"filter": {"finite": True, "max_complexity": 30, "max_variables": 5}},
    ],
})
```

## Decontamination: `{exclude: <ref>}`

Matching is at the **skeleton level** via `simplipy.normalize_skeleton`, which collapses constants to
`<constant>` *and* canonicalizes variable names (`v3 -> x3`). So decontamination is structural and
constant-agnostic: a generated `x1..` skeleton is dropped if it matches a held-out FastSRB `v1..`
expression's structure, regardless of the constant literals. This is the leak-safe behaviour a
held-out evaluation set needs.

The excluded `<ref>` is resolved by the same mechanism as any catalog ref (a name / path / mapping),
so it may be a **declarative** catalog (skeletons taken from its expressions) **or** a **generative**
one (its skeleton set) — enabling cross-namespace decontamination (e.g. training generation excluding
either the declarative FastSRB benchmark or a frozen generative validation set). The exclusion keys are
cached on first use. Functional-equivalence decontamination (beyond structural skeleton match) is a
later refinement.

This replaces the former internal holdout machinery (a separate `HoldoutManager`) that earlier
versions used for training generation; there is no longer a separate `HoldoutManager` in the public
API — holdout is a `ProblemSource` policy.

## Generative catalogs: `holdout_pools` and the family key

A generative catalog (`LampleChartonCatalog`) excludes benchmark laws at the source: every pool listed under
`holdout_pools` registers its laws, and a drawn skeleton whose FAMILY matches a registered one is resampled. A family
is matched in two layers -- the exact prototype (a hash) and its functional image on fixed probe grids, standardized
so the output-affine family `a*f + b` shares one key. The prototype is chosen by the catalog key `holdout_family`:

| key | literals masked | fold | images |
|---|---|---|---|
| `precise` (default since 0.19.0) | fittable literals only (by role); exponents and root indices are structure | affine reparametrizations only (`X+c`, `c*X`, `X/c` -> `X`; `c/X` -> `inv X`; `c^X` -> `exp X`); additive term signs are spelling; one pass over the constant-free prototype | standardized over the finite entries |
| `legacy` | every literal, exponents and root indices included | every operator with a constant operand collapses to its other operand (`x^2`, `c/(x+a)` and `a*x+b` all become `x`) | non-finite entries zeroed, then standardized |
| `nameless` | as `precise` | as `precise`; the prototype is also compared without its variable names | as `precise`, and also at points closed under exchanging variables, keyed by their sorted values |
| `values` | as `nameless` | as `nameless`; the draw is also compared by what it computes, with its own numbers | as `nameless` |

The canonical form orders operands by variable name, and where a sum factors in two ways it picks one by variable name.
`nameless` registers and compares everything `precise` does, so it holds out everything `precise` holds out, and adds
two keys that do not depend on the names:

* **The spelling.** The prototype is written by its structure alone: variables named, and the operands of `+` and `*`
  ordered, by colour refinement over the expression tree, with `a - b` read as a sum and `a / b` as a product. A held-out
  law registers the spellings it gets when its variables are named in every order (up to five variables; 120 orders
  drawn from a seed that depends on the law only for more), because the factoring it arrives in depends on the names.
* **The image at closed points.** The points are closed under exchanging variables and the values are sorted, so the
  image is one for all namings. With more than five variables, two of them are moved at a time.

With more than five variables the 120 orders are a sample of all orders; a law that factors differently under another
order is compared by its image alone. An expression that would need more than 2,000 orders of look-alike variables is held out;
as a held-out law it stops the registration. Registering a law takes about ten times as long as under `precise` (see the
holdout cache below), checking a draw about as long. `legacy` and `precise` are unaffected; a catalog that names no key gets
`precise`.

Under `precise`, `nameless` and `values` each law additionally registers the prototypes of its sign variants and of two
generic-coefficient members (an affine wrap and a seeded redraw of its constants).

```yaml
type: lample_charton
holdout_pools: [fastsrb, feynman]
holdout_family: precise   # the default; `legacy` reproduces a catalog built before 0.19.0; or `nameless`, `values`
```

Any other value is an error.

### Comparing by value: `values`

The other keys compare canonical forms; `values` holds out everything `nameless` holds out and also compares what a draw
computes with its own numbers. A draw is held out if `draw = a*law + b` for one a, one b and one order of the variables, at
nine tenths or more of the inputs at which both have a value. That finds a law that is multiplied out (`tanh(x)*(y - z)^2`),
written with other functions (`x*(1 - tanh(y)^2)` for `x/cosh(y)^2`), or with a variable that cancels only for its
numbers (`x*tanh(x) - (y + z)/(y/z + 1)` is `x*tanh(x) - z`). Some copies still pass; they are listed below. The key is off
unless a catalog names it.

* **Preparing.** Constants added to or multiplied with the whole formula are dropped. Each variable is moved alone, and
  those that change nothing are left out. With a draw this is done in every range, because one may not show it:
  between 0.3 and 2 moving y takes away nearly all values of `asinh(x) + sqrt(min(0, y - 1.97))`, and between 4 and 40 it
  changes nothing.
* **Looking up.** This step finds the few laws worth a closer look. The formula is evaluated at three neighbouring points at a
  time, a *group*. How much its value changes from the first point to the second, compared with the change to the third, is a
  ratio that a and b do not alter. The ratio is kept as a direction, the angle of the two changes, and a draw and a law with
  the same direction in a third of their groups or more go on to the proof. (Only groups in which both could have a direction
  count, so a point without a value costs one group and not the comparison.) In a group two variables move on their own, and
  all others move together. Each law is stored once for every pair of its variables that can take the two places, so a draw
  finds it whatever its variables are called and whichever of them it mentions first.
* **Proving.** For each law found, one order of the variables, one a and one b must reproduce the draw at 200 other points (up
  to 1,000 if few of them have values) to 1e-9 of the law's size, plus the rounding error measured there. a is a median over
  the pairs of points that show a slope exactly, b one over the more exact half of the points. A tolerance decides, not
  rounded digits, so the last digits, which differ between machines, do not matter. These points can show a part of the law
  only, so each of its variables is also moved alone, 200 times: at more than half of the places where the law changes, the
  draw must change a times as much.

**The usual inputs** are nine ranges, taken in this order: 0.3 to 2, 0.1 to 0.95, 1.5 to 6, 0.02 to 0.35, 4 to 40, -3 to 3,
-20 to 20, 200 to 5,000, and the whole numbers from 1 to 60. Most formulas are compared in the first alone; the others serve
formulas that have few values there. Variables that move together lie a hundred-millionth of the range apart, not at the same
value, because at exactly equal inputs `(x^2 - y^2)/(x - y)` has no value.

**A law is compared where it is at home.** At the usual inputs `x^3/cosh(9000*y/z)` is 0, although it is not at those of its
problem. So the usual inputs count for a law only if it does there what it does at the inputs of its own problem: the same
variables matter, it has values in enough groups, and a constant added to the whole law does not take their digits, as in
`3/2 + sin(1e-16*x)`. If not, it is compared at up to 200 inputs of its problem and at up to 200 points over 24 decades (1e-12
to 1e12), with every draw, in every order of the variables. If its problem gives no inputs, or the comparison does not find
the law there as it stands, the usual inputs count as well, however few values it has at them. If the draw has more
variables than the law, those left over may cancel: they are tried at 1.5 to 5 times the size of each of the law's
variables, and at 1.5 to 5.

Equality at the inputs of its problem is enough. Equality over 24 decades is not: over so many decades one term is mostly so
much larger than the others that both may show nothing else. `acos(8e-17*x)` is a straight line almost everywhere there, but
not in a problem with x around 1e16. So the two must be equal at the inputs of the law's problem too, or, if they have no
values in common there, at the usual ones. Only where there are none either does equality over the decades stand: with this law
`x + sqrt(min(0, 1e13 - x))` is held out, because it has values below 1e13 only. A law that has no values at the inputs of its
problem, nor at the usual ones, is compared over the decades only, without such counter-evidence.

Not every input shows the whole law. In a problem in which w is around 1e-30, `w + x/(cosh(7e-11*y/z) - 1)` is its second term
to the last digit, and so is `w^2 + x/(cosh(7e-11*y/z) - 1)`. If only that were compared, the second formula would count as
equal to the first. So the inputs of a problem count only if every variable of the law has an effect there, as long as there
are others to compare it at. They can still tell a formula from the law: equality over the decades has to hold at them as well.
Whether a variable has an effect is found out from all pools that contain the law. If several of them have inputs that show the
whole law, it is compared at those of the first, even if a later one has more.

A draw can hide a part of the law, too: take `3e-13*sqrt(x) + k*log(y)` in a problem in which k is mostly 0 and sometimes 2.
`x*k + 4*log(y)/k` has no value where k is 0, and where k is 2 both are `2*log(y)` up to a tiny part. That draw is no copy, and
it passes, because it does not follow the law when k or x changes.

What counts as equal:

* **Wherever both have values.** A draw is compared with a law at the points at which both have a value: in the first range
  with 100 such points or more, and in every range before it with 10 or more, where it must be equal too. So
  `tanh(z)*log((x - y)^2)` is held out with `tanh(z)*log(x - y)`, though it has values where the law has none. Fewer than 10
  points in common are no agreement, nor are points at which both are constant.
* **At these inputs only is enough.** `x*tanh(x) - y + z*exp(-1000*w)` is held out as `x*tanh(x) - y`: between 0.3 and 2 the
  last term is below every tolerance. That it matters near w = 0, or at negative w, does not change this. The same holds for a
  law whose problem gives no inputs: `x + 5e-14*log(1 + y)` is then stored as `x`, and holds out every formula that is linear
  in one variable. And it holds for a law with more than 6 variables, which is compared at the usual inputs only:
  `u*tanh(v*w) + x*cosh(y*z) + 1e-13*t` holds out `u*tanh(v*w) + x*cosh(y*z)`, also if t is large in its problem. A law that bends
  only at tiny inputs has lost the bend here: `c*x*tanh(1.4e22*x)`, in a problem with x around 1e-22, is `c*|x|` at the usual
  inputs and holds out `x`, although `x` follows it only where x is positive.
* **With every variable that shows.** Three cases are told apart when a variable of the law is moved alone, in each range that
  is compared. The law changes visibly, and the draw has values there: it must follow in more than half of the cases. The law
  changes, but the draw has no value in any of the cases, or none exact enough: that is no equality. The law never changes
  visibly: the variable is not held against the draw.
* **At nine tenths of the points.** `max(x*tanh(x) - y, -1.5)` gives the data of `x*tanh(x) - y` at almost every input. A draw
  that equals a law at nine tenths of the points or more is held out, if both have values at 100 points at least (`MOST`,
  `MOST_POINTS` in `_generate/holdout_values.py`). One range is enough for that, and further out the draw can be far from the
  law: `x*tanh(x) + max(0, y - 1.7) + 5*max(0, y - 1.84)` is held out with `x*tanh(x) + max(0, y - 1.7)`, which it equals at
  nine tenths of the points between 0.3 and 2, although it is no copy where y is larger. The share is counted at 200 points,
  so for a draw that differs from the law at 7 to 13 % of all inputs chance decides. A variable that matters at a fifth of the
  points or fewer is tried both ways, as one that matters and as one that does not.
* **A division by zero is no value.** The operators that compute the data give infinity for 1/0, of a sign that depends on the
  spelling: 1/(x - y) and -1/(y - x) differ at x = y. In data drawn from continuous ranges two inputs are practically never
  equal, so leaving these points out loses no row for a formula like these. One that divides by zero at many inputs, and by the
  infinity that this gives, is listed below.
* **A free constant of a draw** (`<constant>`) gets a number that depends on the formula only.

`catalog.holdout_values.refused` counts what this comparison held out in the running process by finding: equal at every
point, equal at nine tenths of the points or more, equal in form without the variables that have no effect, order of
the variables not settled, the search for that order would take too many steps, not readable (a draw with a token that the
engine does not know).

**Laws that cannot be compared by value** are held out by their form only, as under `nameless`. The build warns with their
number and the reasons, and `catalog.holdouts_by_form_only` lists them as `(pool: law, reason)`, each pool as it stands in
`catalog.holdout_pools`. An entry is made when its pool is registered, so it may still name a law that a later pool made
comparable. The list is stored in the holdout cache and comes back with it. The reasons:

* *Its constants are free* (`<constant>`, and other values of them, of either sign, do not merely scale and shift the law),
  and its problem does not say with which constants it is used. Where it does, the law with those constants is compared by
  value, and is not on the list. For any other constants, a draw is compared with such a law by its form only, also
  after leaving out the variables that have no effect at any positive inputs.
* *It is constant.*
* *No inputs were found at which it has values*, *its values are larger than 1e+100* (a value beyond that counts as
  overflow), or *its values are lost to rounding* (fewer than seven correct digits).
* *It has values at too few of the inputs tried*: the comparison does not find the law as it stands, mostly because it has
  values, or varies, at too few of these inputs. A law with values everywhere can get this reason, too: if several of its
  variables have an effect in a later range only, and one of them at 20 to 40 % of the points tried there, the law is stored
  without this variable and asked for with it. `x*tanh(y) + max(0, z - 1000) + max(0, w - 3800)` is such a law.
* *The order of its variables is not settled*: the comparison cannot tell in which order the law equals itself, as for a sum of
  many variables with nearly the same weights. Draws like it are then held out as not settled, too.
* *The search for the order of its variables would take too many steps*: more than the limit described below. Draws like it are
  then held out for that reason, too.
* *It has more than 6 variables and no values at the usual inputs.* Every order of the variables is tried for such laws, and
  seven have 5,040.
* *It is not readable*: it contains a token that the engine does not know.

What `values` does not hold out, with an example each:

* **A copy that rounding leaves fewer than seven digits, or fewer than about eight at the inputs of a law's problem.**
  `1e-22*x^2*tanh(y) + (tanh(z) - 1 + 2/(1 + exp(2*z)))`: the bracket is 0 up to its last digit, and that digit is larger than
  the law. Laws with raw physical constants are the ones at risk. The same goes for a copy in which rounding makes a denominator
  exactly 0: it has no value there, and infinity is no match. Logarithms that cancel, as in
  `law + log(w - 1) - log(w^2 - 1) + log(w + 1)`, take digits from small values, and leave no value where w is below 1.
* **A copy with values almost nowhere where the law has some**, that is in fewer than about a quarter of the groups of every
  range: with `log(x - 1) - log(x^2 - 1) + log(x + 1)` added to a law that needs x below 1, such as `asin(x)*tanh(y)`, nothing
  is left to compare. A function left in with its inverse does it too: `sin(asin(5*x + y*(1 - 2/(1 + exp(2*y))) + 3))`, a copy of
  `5*x + y*tanh(y) + 3`, has values only where the law lies between -1 and 1. The same goes for a law with values at whole
  numbers only, such as `y*(2*x + (-1)^x)`, if the copy writes its exponent as `sqrt(x)^2*tanh(y)/(1 - 2/(1 + exp(2*y)))`:
  rounding leaves few of the whole numbers whole.
* **A copy that has values only where some variables of the law do not matter.** `log(y) + tanh(20*x) + sqrt(min(0, x - 2))` has
  values at x >= 2 only. There `tanh(20*x)` is 1 to the last digit, so the draw reads as a formula in y, and is not held out with
  `log(y) + tanh(20*x)`. Likewise `w + tanh(12 + x/(1 - y - z))` is `w + 1` where y + z is below 1. Written with
  `exp(log(x) - log(1 - y - z))`, only that part is left, and the draw reads as w.
* **Some copies of a law with a term as small as the tolerance, if a new variable limits where they have values.** Between 1.5
  and 6 the last term of `cbrt(5*x + cbrt(2*x)) + 3.79e-10*y*tanh(y + y^5*cosh(y))` changes the law by about 1e-9 of its size,
  so moving y shows at some points and not at others. With `sqrt(min(0, w - 1.97))` added the law is not held out any more.
* **Some copies of a law that has values at few of these inputs**, as `sqrt(x - atanh(x))` has at one sixth of those between
  -3 and 3. The lookup needs groups of neighbouring inputs that all have values, and of such a law, or of a copy that loses
  more of them, too few may be left. With `sqrt(min(0, -0.7 - x))` added, which leaves the values where x is -0.7 or less, the
  law is not held out any more. With more than 6 variables a law is not compared over the 24 decades either.
* **Some copies with values in one band of the law's only.** At the inputs of a problem the lookup takes groups of points from
  the whole range of the law's values, and few of them may lie in the band. With `s = acos(8e-17*x)`,
  `s + sqrt(min(0, (s - 1)*(1.1 - s)))` has values only where s is between 1 and 1.1, about a tenth of the inputs if x lies
  between 1.3e15 and 1.1e16 in its problem. It is not held out with `acos(8e-17*x)`. In a test with four laws and bands all over
  the range of their values, a copy with values at a tenth of the problem's inputs was missed in about three of four bands, one
  with values at a fifth of them in about one of three, and one with values at two fifths or at half of them in none.
* **Some copies of a law with a large number in it whose problem gives no inputs.** `x*(exp(4e18*y) - 1)` is then compared at
  the usual inputs, where it is `-x`: it has values at negative y only, and there the exponential is 0. Its copy
  `2*x*exp(2e18*y)*sinh(2e18*y)` is 0 times infinity at these, so it has no value.
* **A draw that equals a law only where a variable of the law has no effect.** `x*tanh(x) + sqrt(min(0, y - 1))` has values at
  y >= 1 only. There it is `x*tanh(x)`, and so is `x*tanh(x) + max(0, 1 - y)`, but the draw is not held out with this law.
* **A copy without a term near the tolerance.** `x*tanh(x) - y` is not held out with `x*tanh(x) - y + 6e-11*z^2`. Between 0.3
  and 2 the two are equal to 1e-9 of the law's size, but between 200 and 5,000 z has an effect, so it counts as one of the
  law's variables.
* **A copy that divides by an infinity.** In the data 1/(1/0) is 0, so `x*y^2 + 1/(1/(x - abs(x)))` gives those of `x*y^2`
  wherever x is positive. Here a division by zero is no value, whatever is done with it, and the copy is not held out by value.
* **A copy that keeps its digits at the inputs of the law's problem only.** At the usual inputs `y*sinh(1e-20*x)` is `1e-20*x*y`
  to the last digit. It has values there, and the same variables matter as in a problem with x between 1e19 and 3e20, so it is
  compared at the usual inputs only. There its copy `y*(exp(2e-20*x) - 1)/(2*exp(1e-20*x))` has no digits left, and passes. So
  does `((1e-30*x + tanh(y))^2 - (1e-30*x - tanh(y))^2)/4` for `1e-30*x*tanh(y)` in a problem with x around 1e30: such
  differences of squares are the kind of copy that is missed most often.
* **Some copies with a wrong value where inputs are equal.** The order of the variables is looked for at groups in which all but
  two of them are equal. Where x is y, `(x - y)/cos(atan2(z, x - y))` is 0 and not `abs(z)`, because the cosine is 6e-17 there
  and not 0. So `tanh(w) + sqrt((x - y)^2 + z^2)` does not hold out
  `1 - 2/(1 + exp(2*w)) + (x - y)/cos(atan2(z, x - y))`, though the two are equal everywhere else.
* **Some copies with a variable that cancels, and with values at hardly any of the inputs tried.** Which variables have an
  effect in a copy without values at the usual inputs is read at inputs put together from those of all laws that are compared at
  inputs of their own. A variable for which it can't be told there counts as one of the law's.
  `log(1e-9*exp(-y)*(exp(1e-20*x) - 1))` is not held out if `log(w - 1) - log(w^2 - 1) + log(w + 1)`, which is 0, is added
  inside the outer logarithm: w counts, and the copy is only compared with laws of three variables.
* **A law with values beyond 1e100**, compared by its form only. `x*(1e150*tanh(y) + 3e149)` does not hold out
  `x*(1.3e150 - 2e150/(1 + exp(2*y)))`.
* **A draw that equals a law only where another one has no value.** A law that equals a stored one wherever it has values, and
  lacks only a few of its values, is not stored again. A draw that equals it, but differs from the stored law where it has no
  value, can then pass; had the two been registered the other way round, it would be held out. So with `f = (y + z)*(v + w*x)`,
  `f + sqrt(min(0, x + 19.2))` is not stored after `f`, and `f + sqrt(min(0, -14 - x)) + 3*max(0, -19.2 - x)` passes. That draw
  has values where x is -14 or less. Between -19.2 and -14 it equals both laws; below -19.2, where of the two only `f` has
  values, it differs from `f`.
* **A draw that equals a law at fewer than nine tenths** of the points at which both have values.
* **A draw that differs from a law with free constants in form**, unless its problem says with which constants it is used.
* **A difference below 1e-9 of the law's size** is not seen at the usual inputs, and a variable whose effect is smaller has none
  there. At the inputs of a law's problem the values can lie many decades apart: if a variable is moved alone there, the draw
  must change like the law to 1e-9 of the value itself.

**Held out without being a copy.** A few formulas are held out though they are not the law's, of two kinds mostly:

* **They equal the law in one range of inputs only.** `x*tanh(y) + 3*exp(-90*z)` is held out with `x*tanh(y)`: between 0.3 and 2
  the last term is below 6e-12. Where z is near 0, or negative, the two differ.
* **They have the form of a law with free constants, once a variable that cancels is left out.** `tanh(2*x) + 3*y*abs(z)/z` is
  `tanh(2*x) + 3*y` wherever z is positive, so it is held out with `tanh(<constant>*x) + <constant>*y`. Where z is negative, the
  second term has the other sign.

**How many copies pass** was counted once, with copies written for this purpose. Of 5,070 simple ones (a law as it stands,
with other names, times a number, plus a number, or with the other sign) none did. Of 19,597 rewritten ones, of about 1,000
laws and in 42 ways, 28 did: 0.14 % (95 % interval over the laws: 0.08 to 0.21 %), and of no law more than a quarter. Most of
the 28 were products written as a difference of two squares, of which 1.4 % passed, or functions left in with their inverse,
of which 1.0 % passed. A copy counts here if it gives the law's data to 0.1 % of their spread, at nine tenths or more of the
inputs, with inputs of sizes between 0.01 and 10,000 or with those of the law's problem. Inputs at which the law's value is
too large for a double don't count, as they give no row, and a value too small for one counts as 0. Copies only at whole
numbers in one column, such as those of a law with `(-1)^x`, were counted apart: 60 of 3,009 passed, 2.0 %.

**The order of the variables.** At the usual inputs the groups tell which variable of the draw stands for which of the law.
Where they leave too many orders open (the search stops after 4,000 steps, or 200 complete orders), as for a law with many
variables that can change places, every order is tried at up to 150 of the law's points; orders that differ only by variables
that can change places in the law count as one there. At the inputs of the laws' problems and over the 24 decades every order
is tried, those too: such variables may have very different sizes, and a draw may keep its digits in one of the orders only.

A few formulas with many variables, of which most have an effect at hardly any inputs or can hardly be told apart, leave
millions of orders open. The search is limited to 100 million operations for one formula, all laws and all ranges together: its
tries times the operators in the formula. A try is one order (times the values tried for variables that may cancel) with one
law, and an order that fits so far that it is compared at more points counts as 100 tries. As every try calculates the whole
formula, a long formula reaches the limit with fewer orders than a short one. What would go beyond the limit is not begun. If
no other law or range settles it, the formula is held out and counted in `refused` with a finding of its own. How many these
are depends on the laws; in one count it was 8 of 200,000 formulas drawn by the derivation prior. Every step of a search is
counted before it begins, and the count is the same on every machine and for any names of the variables, so every machine holds
out the same formulas. The time depends on the machine and on the formula. Over 49 long searches, on one core of an AMD Ryzen 5
2600 while other programs were running, 100 million operations took 49 s in the middle and 182 s at most. A data worker isn't
lost meanwhile, only busy.

The limit bounds this search only. The other steps can take some seconds, too, mostly for formulas with hundreds of tokens: of
the 200,000, 18 took 1 to 12 s mainly there.

No order is tried for a formula that has one and the same value wherever it has any, at the usual inputs and at a selection of the
laws' own, and keeps it when a variable is moved alone, such as `sqrt(min(0, x - y))`, which is 0 where x is y or larger. It is a
constant as far as can be seen, and passes, as none of the laws compared by value is one.

The search for the order can give up in one more place: if the search by the groups reaches its 4,000 steps in a range in which
the law has values at fewer than 10 of 1,000 inputs, so that the orders can't be tried one by one there. If no other range or
law settles it, the formula is held out as not settled.

The other keys register the same laws and give the same draws; cache files are written anew, as after any change of the
package. The laws' values are stored at fixed inputs that numpy draws from fixed seeds. A cache or a pickled catalog whose
inputs differ from those of the running numpy is not used: the cache is written anew, and the pickle raises an error. The same
goes for one written by a version of the package that stored the laws in another way: the error says so, and that the pools
have to be registered again.

### Keeping the pool list in a file

`holdout_pools` may instead be a string naming a holdout file, so a shared catalog config can name its holdout without
listing it. The file is a YAML mapping with the key `holdout_pools` (the list) and, optionally, `holdout_cache` (the
directory that caches the registered pools, so that each new catalog skips registration):

```yaml
# catalog_train.yaml
holdout_pools: ./holdout.local.yaml
```

```yaml
# holdout.local.yaml, beside it
holdout_pools: [fastsrb, feynman, ./pools/extra.yaml]
holdout_cache: ./holdout_cache
```

- **Where paths resolve:** the file name against the catalog config's directory, not the working directory (a
  catalog built from a dictionary resolves it against the working directory). Inside the file, a pool written as
  a relative path (`./`, `../`) and a relative `holdout_cache` resolve against the file's directory.
- **Errors:** a missing file stops the build (a catalog that names a holdout does not build without it). So do a name
  that is not a `.yaml`/`.yml` file, a file without a list under `holdout_pools` or with another key, and a cache named
  both in the file and in the config with different directories. The constructor takes only a list; the string form is
  read by `LampleChartonCatalog.from_config` (or `symbolic_data.generative.read_holdout_file`).

### Why `precise` is the default

The legacy key holds out too little where it matters and too much everywhere else. Its fold strips exponents and
root indices and turns `c/X` into `X`, so `x^2`, `x^3`, `sqrt(x)`, `c/(x+a)` and `a*x+b` all reduce to the core `x`.
Whole structure classes (low-order polynomials, sums of rationals, weighted sums) were rejected whenever some benchmark
law reduced to the same core. Meanwhile, members of a held-out law's own family escaped: the canonical form decides by
value whether a coefficient factors out, and zeroing the non-finite part of an image breaks invariance under `a*f + b`.

Leak audit on the 29 production holdout pools (6,660 law renderings; for each law three members with redrawn
constants and one random affine wrap), counting family members that are NOT held out, and the share of ordinary
training draws each key removes:

| | legacy | precise |
|---|---|---|
| laws in canonical form, not held out | 3 | 0 |
| members with redrawn constants, not held out | 53 | 0 |
| affine wraps `a*f + b`, not held out | 1,660 | 7 |
| ordinary training draws held out | 6.42% | 2.80% |

Cost: about +4.7 ms per draw at generation time (11.7 vs 7.0 ms per probed draw), and registration of the 29 pools
takes 199 s instead of 145 s.

### Reproducing a catalog built before the change

The key is baked into a training corpus: which draws were resampled depends on it. A catalog config that names no
key and was used before 0.19.0 was built with `legacy`. To regenerate such a model's data or audit its holdout,
set `holdout_family: legacy` explicitly in its catalog config; the same config without the key now gets `precise`.
A config that already names its key is unaffected. A catalog pickled before the key existed unpickles as `legacy`.

## Filters: `{filter: {...}}`

A `filter` rule drops problems failing any of its predicates:

| key | predicate |
|---|---|
| `finite: true` | keep only problems whose `(X, y)` arrays are all-finite (`Problem.is_finite()`); applies to realized problems only — placeholders pass through (see below) |
| `max_complexity: N` | keep only problems whose substituted-expression token length is `<= N` |
| `n_variables: N` | keep only problems using exactly `N` distinct pool variables |
| `max_variables: N` | keep only problems using at most `N` distinct pool variables |

Variable counts use `Problem.n_variables_used` (distinct pool variables actually appearing in the
skeleton).

## Placeholders pass through

Holdout/filter rules apply only to *realized* problems: a **placeholder** `Problem`
(`is_placeholder=True`, emitted when the source could not fill a slot) is yielded regardless, so
row-accounting stays aligned. Filter placeholders out downstream with `if problem.is_placeholder:
continue`.

## Reproducibility scope: leak-safety + materialized byte-identity

Two guarantees:

- **Leak-safety** is provided by the structural, variable-canonical `{exclude: <ref>}` matcher above:
  any two consumers excluding the same `<ref>` make the same held-out decisions, so a held-out
  problem stays held out across machines and runs.
- **Byte-identical** regeneration is not a property of live sampling (which uses process entropy);
  it is obtained by *materializing* a source once and freezing it
  (`source.materialize()` / `source.to_catalog(...).save(...)` — see
  [Sampling data](sampling.md#reproducibility-materialize-freeze)). Re-iterating the frozen artifact
  yields byte-identical `Problem`s.

Resolved HF catalogs pin a git revision and per-file sha256, so the *expression set and ranges* a
holdout decision is computed against are themselves versioned and auditable.
