# Derivation prior (`type: derivation`)

A generative catalog whose fresh skeletons are drawn as derivations instead of random operator trees. A draw is a
law for the output, then a recursive elimination of the law's inputs: an input may be replaced by another law for it,
and every law is solved exactly for its quantity on a small expression tree (`symbolic_data.derivation.expr`, no
sympy). Relations are balances (unit-homogeneous sums of terms), order-1 rate laws solved by separation and an
integral table, linear order-2 rate laws, and rates as factors. Variable names are drawn after the shape, from the
catalog's own `variables`.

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
```

Unknown keys, in `derivation` or in `weights`, are refused with the list of valid keys.

The Lample-Charton parts of the config are unused by the draws; the catalog keeps them so that stored skeletons, the
holdout and data sampling work as for every catalog. Literal values are the prior's own, so `literal_prior` is
unused for skeletons.

## Redraws

A draw is redrawn, and counted by cause in `DerivationCatalog.derivation_redrawn`, when

- the generator raises: an elimination it cannot solve, an exact number beyond 64 bits (`NumberTooLarge`), or a
  substitution that would build more than 100,000 nodes (`ExpressionTooLarge`);
- it is longer than `max_written` tokens as written;
- simplification fails, removes every variable, or leaves more than `sample_strategy.max_length` tokens;
- a literal is non-finite;
- it repeats a stored skeleton, its infix form fails, or the holdout rejects it.

The two generator bounds keep a rare draw whose exact arithmetic grows without limit from hanging or exhausting a
data worker; on seeded draws they fire in about one generator call in 5,000.

After `max_redraws` consecutive redraws, the draw raises `NoValidSampleFoundError` with that call's redraws by cause.
This is an error path, not a limit on the prior: it changes no accepted draw. It stops a config that lets no draw
through (for example, an override that makes every generator call fail) instead of looping.
