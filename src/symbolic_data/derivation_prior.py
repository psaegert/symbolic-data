"""The derivation prior (``symbolic_data.derivation``) as a generative catalog, ``type: derivation``.

A fresh skeleton is one draw of ``derive.sample``: a law for the output, then a recursive elimination of its inputs,
solved exactly, with variable names drawn after the shape from the catalog's own variables. A draw is redrawn when
the generator raises (an unsolvable or cyclic elimination, an exact number or a substitution beyond its bound), when it
is longer than ``derivation.max_written`` tokens as written (default 128; ``null`` turns the check off), when
simplification fails or removes every variable, when it is too long simplified (``max_length`` tokens, or the
consumer's ``length_test``: ``LampleChartonCatalog.too_long``), or when a literal is non-finite. Every redraw is
counted by cause in ``derivation_redrawn``. After ``derivation.max_redraws`` consecutive redraws (default 10,000) the
draw raises ``NoValidSampleFoundError`` with the counts. That stops a direct draw (``draw_skeleton``,
``sample_skeleton``) under a config that lets none through; ``create`` and the entries of a source draw again after it.

With ``derivation.networks.share`` > 0, each accepted skeleton is a network draw (``symbolic_data.derivation.network``)
with that probability, decided once per skeleton, and its redraws are network draws too; a refused network or readout
is redrawn and counted under its cause (for example ``network inconsistent`` or ``readout degree > 2``). Without the
key, or with ``share: 0``, no random number is used for the choice, so the draws are those of the generator alone.

A draw that takes an approximation step (``derivation.weights.angle`` > 0) carries a regime: the step's angle column
must be drawn inside ``[-bound, bound]``. The entry passes it to the realizer as ``GeneratedEntry.regimes``, which
draws that column's box endpoints from a Cauchy truncated to the regime (``GenerativeCatalog._support_for``); every
other column, and every entry without a regime, is drawn as before. An angle that simplification removes carries no
regime. Such an entry also carries its approximation (``GeneratedEntry.approximation``: the angle's column, the step's
rtol and the code of the formula the parent relations give). The realized rows must bear the short formula out:
``check_realized`` refuses the entry when a row misses the step's criterion against the parent, over the interval of
the angle the rows span (``approx.line_misses``). The refusal raises ``CatalogEntryError`` (a placeholder, no further
trial), is counted by cause in ``realization_refused``, and never falls back to the parent.

Simplification uses the catalog's own engine and ``simplify_mode``. The Lample-Charton parts of the config (operator
weights, length prior, typed slots) are unused by the draws; the catalog keeps them so that stored skeletons, the
holdout and data sampling work as for every catalog. Literal values are the prior's own, so ``literal_prior`` is
unused for skeletons. The prior's weights can be overridden in the ``derivation.weights`` mapping. Unknown keys,
in ``derivation``, its ``weights`` or its ``networks``, are refused.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any

import numpy as np
from simplipy.utils import codify, explicit_constant_placeholders

from symbolic_data.derivation import derive as D
from symbolic_data.derivation import network as N
from symbolic_data.derivation import solve as S
from symbolic_data.config_io import load_config
from symbolic_data.derivation import approx as A
from symbolic_data.errors import CatalogEntryError, NoValidSampleFoundError
from symbolic_data.generative import LampleChartonCatalog, _call_expression, register_generative_catalog
from symbolic_data.paths import substitute_root_path

MAX_WRITTEN = 128            # default of derivation.max_written: longer than this as written -> redraw
MAX_REDRAWS = 10_000         # default of derivation.max_redraws: consecutive redraws before NoValidSampleFoundError
DERIVATION_KEYS = ("max_written", "max_tries", "max_redraws", "weights", "networks")


def check_derivation_params(params: dict[str, Any]) -> None:
    """Refuse unknown keys in the ``derivation`` block, in its ``weights`` and in its ``networks``, naming the valid
    ones."""
    unknown = sorted(set(params) - set(DERIVATION_KEYS))
    if unknown:
        raise ValueError(f"derivation: unknown keys {unknown}; valid keys are {list(DERIVATION_KEYS)}")
    weights = params.get("weights") or {}
    if not isinstance(weights, dict):
        raise ValueError(f"derivation.weights must be a mapping (got {weights!r})")
    unknown = sorted(set(weights) - set(D.W))
    if unknown:
        raise ValueError(f"derivation.weights: unknown keys {unknown}; valid keys are {sorted(D.W)}")
    if weights.get("bind_units"):
        D.check_binding({**D.W, **weights})
    if set(weights) & {"angle", "angle_fns", "approx", "angle_bound", "approx_rtol"}:
        D.check_angle({**D.W, **weights})
    if params.get("networks") is not None:
        N.check_params(params["networks"])
    max_redraws = params.get("max_redraws", MAX_REDRAWS)
    if isinstance(max_redraws, bool) or not isinstance(max_redraws, int) or max_redraws < 1:
        raise ValueError(f"derivation.max_redraws must be an integer >= 1 (got {max_redraws!r})")


def _assert_reproduces(fn, x, y, entry) -> None:
    """Raise ``RuntimeError`` unless fn on the data columns of x gives y on every row (rtol 1e-9; NaN exactly where y
    is NaN): the approximation check must evaluate the function the data come from."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    with np.errstate(all="ignore"):
        got = np.asarray(_call_expression(fn, *np.asarray(x).T), dtype=np.float64)
    got = np.broadcast_to(got.reshape(-1) if got.size == y.size else got, y.shape)
    nan = np.isnan(y)
    same = np.where(nan, np.isnan(got), np.isclose(got, y, rtol=1e-9, atol=0.0))
    if not same.all():
        raise RuntimeError(f"the approximation check does not evaluate the function the rows come from: "
                           f"{int((~same).sum())} of {y.size} rows differ (skeleton {list(entry.skeleton)}, "
                           f"constants {list(entry.constants)})")


class DerivationCatalog(LampleChartonCatalog):
    """A Lample-Charton catalog whose fresh skeletons come from the derivation prior (``type: derivation``)."""

    derivation_params: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config: dict[str, Any] | str) -> "DerivationCatalog":
        if isinstance(config, str):
            config = os.path.abspath(substitute_root_path(config))
        config_ = dict(load_config(config))
        params = dict(config_.pop("derivation", None) or {})
        check_derivation_params(params)
        if isinstance(config, str):
            # LampleChartonCatalog.from_config resolves these two against the config file's folder only when it is
            # given the path; it is given the parsed dict here (without the `derivation` key), so resolve them first.
            base_dir = os.path.dirname(config)
            engine = config_.get("simplipy_engine")
            if isinstance(engine, str) and engine.startswith("."):
                config_["simplipy_engine"] = os.path.join(base_dir, engine)
            pools = config_.get("holdout_pools")
            if isinstance(pools, str) and not os.path.isabs(pools):
                config_["holdout_pools"] = os.path.join(base_dir, pools)
        catalog = super().from_config(config_)
        catalog.derivation_params = params
        catalog.derivation_redrawn = Counter()
        catalog.realization_refused = Counter()
        return catalog

    def draw_skeleton(self, rng: np.random.Generator) -> list[str]:
        """One accepted draw (see the module docstring for the redraw rules); returns the simplified skeleton."""
        weights = dict(self.derivation_params.get("weights") or {})
        max_written = self.derivation_params.get("max_written", MAX_WRITTEN)
        max_redraws = int(self.derivation_params.get("max_redraws", MAX_REDRAWS))
        networks = self.derivation_params.get("networks") or {}
        share = float(networks.get("share", 0.0))
        network = share > 0 and rng.random() < share   # no random number at share 0: the generator's draws unchanged
        redrawn: Counter = Counter()      # this call's redraws by cause

        def redraw(cause: str) -> None:
            redrawn[cause] += 1
            self.derivation_redrawn[cause] += 1
            if sum(redrawn.values()) >= max_redraws:
                raise NoValidSampleFoundError(f"No derivation-prior draw accepted in {max_redraws} consecutive "
                                              f"draws; redrawn by cause: {dict(redrawn)}")

        self._draw_regimes, self._draw_approximation = {}, None
        while True:
            try:
                if network:
                    _tr, _e, raw, _names = N.sample(rng, networks, n_names=len(self.variables), **weights)
                else:
                    _tr, _e, raw, _names = D.sample(rng, n_names=len(self.variables), **weights)
            except S.Rejected as ex:  # a refused network or readout, by cause
                redraw(ex.cause)
                continue
            except D.REFUSED as ex:   # a draw the generator refuses (no solution in its table, a term too large)
                redraw("generator refused " + type(ex).__name__)
                continue
            except Exception as ex:   # noqa: BLE001 -- an unexpected generator error: a redraw, counted apart
                redraw("generator error " + type(ex).__name__)
                continue
            raw = [str(t) for t in raw]
            if max_written is not None and len(raw) > int(max_written):
                redraw("longer than max_written as written")
                continue
            try:
                simplified = [str(t) for t in self.simplipy_engine.simplify(raw, mode=self.simplify_mode)]
            except Exception as ex:   # noqa: BLE001 -- any engine failure is a redraw
                redraw("simplify " + type(ex).__name__)
                continue
            if not any(t in self.variables for t in simplified):
                redraw("every variable cancelled")
                continue
            cause = self.too_long(simplified)
            if cause is not None:
                redraw(cause)
                continue
            if any("inf" in t or "nan" in t for t in simplified):
                redraw("non-finite literal")
                continue
            self._draw_regimes = {} if network else D.regimes(_tr, _e, _names)
            self._draw_approximation = None if network else D.approximation(_tr, _e, _names)
            return simplified

    def sample_skeleton(self, new: bool = False, decontaminate: bool = True, rng: np.random.Generator | None = None):
        rng = rng if rng is not None else np.random.default_rng()
        if len(self.skeletons) == 0 or new:
            for _ in range(int(self.derivation_params.get("max_tries", 1000))):
                skeleton = self.draw_skeleton(rng)
                if tuple(skeleton) in self.skeletons:
                    self.derivation_redrawn["a stored skeleton"] += 1
                    continue
                executable = self.simplipy_engine.operators_to_realizations(skeleton)
                with_constants, constants = explicit_constant_placeholders(executable, inplace=True)
                try:
                    code_string = self.simplipy_engine.prefix_to_infix(with_constants, realization=True)
                except ValueError:
                    self.derivation_redrawn["infix failed"] += 1
                    continue
                code = codify(code_string, self.variables + constants)
                if decontaminate and self.is_held_out(skeleton, constants,
                                                      assume_canonical=self._skeleton_is_holdout_canonical):
                    self.derivation_redrawn["held out"] += 1
                    continue
                self._last_regimes = (tuple(skeleton), tuple(sorted(
                    (self.variables.index(name), bound) for name, bound in self._draw_regimes.items()
                    if name in skeleton)))
                self._last_approximation = (tuple(skeleton), self._approximation_record(skeleton))
                return tuple(skeleton), code, constants
            raise NoValidSampleFoundError("Failed to sample a non-contaminated derivation-prior skeleton after "
                                          f"{self.derivation_params.get('max_tries', 1000)} tries")
        return super().sample_skeleton(new=new, decontaminate=decontaminate, rng=rng)

    def _approximation_record(self, skeleton) -> tuple | None:
        """(the angle's column, rtol, the parent formula's code or None) for the last draw's approximation step when
        its angle is in the skeleton, else None. The code is None when the parent holds a quantity the formula lost,
        or cannot be compiled."""
        step = self._draw_approximation
        if step is None or step["angle"] not in skeleton:
            return None
        code = None
        if step["parent"] is not None:
            try:
                executable = self.simplipy_engine.operators_to_realizations([str(t) for t in step["parent"]])
                code = codify(self.simplipy_engine.prefix_to_infix(executable, realization=True), self.variables)
            except Exception:   # noqa: BLE001 -- a parent the engine cannot compile is not checkable: refused
                code = None
        return (self.variables.index(step["angle"]), float(step["rtol"]), code)

    def skeleton_approximation(self, skeleton) -> tuple | None:
        """The approximation a skeleton this catalog drew stands for (``_approximation_record``): from the last draw
        or the stored pool; None for any other."""
        key = tuple(skeleton)
        last = getattr(self, "_last_approximation", None)
        if last is not None and last[0] == key:
            return last[1]
        return getattr(self, "stored_approximations", {}).get(key)

    def check_realized(self, entry, x, y) -> None:
        """Refuse the entry when its formula does not stand for its parent on the realized rows: some row misses the
        step's criterion (``approx.line_misses``, over the interval of the angle the rows span), or the parent cannot
        be evaluated there. Raises ``CatalogEntryError`` (the whole entry is refused, not retried), counted by cause
        in ``realization_refused``.

        The formula is evaluated on the data columns alone: a derivation draw writes its fitted coefficients as
        literals (no constant slots), so its code takes the variables only. That the check evaluates the very
        function the rows' y come from is asserted first, on every row; a mismatch (a formula with constant slots, a
        y from another function) raises ``RuntimeError`` and is not counted as a cause."""
        record = getattr(entry, "approximation", None)
        if record is None:
            return
        column, rtol, parent = record
        produced_fn = self.simplipy_engine.code_to_lambda(entry.code)
        _assert_reproduces(produced_fn, x, y, entry)
        if parent is None:
            cause = "approximation: parent not checkable on the rows"
        else:
            parent_fn = self.simplipy_engine.code_to_lambda(parent)
            misses = A.line_misses(lambda rows: _call_expression(produced_fn, *rows.T),
                                   lambda rows: _call_expression(parent_fn, *rows.T), x, column, rtol)
            if not misses.any():
                return
            cause = "approximation misses its parent on the realized rows"
        self.realization_refused[cause] += 1
        raise CatalogEntryError(cause)

    def skeleton_regimes(self, skeleton) -> tuple[tuple[int, float], ...]:
        """The regimes of a skeleton this catalog drew: for each approximation step whose angle stays in the
        simplified skeleton, (its column, the step's bound). A skeleton drawn last answers from that draw, a stored
        one from the stored regimes; any other has none."""
        key = tuple(skeleton)
        last = getattr(self, "_last_regimes", None)
        if last is not None and last[0] == key:
            return last[1]
        return getattr(self, "stored_regimes", {}).get(key, ())


register_generative_catalog("derivation", DerivationCatalog)
