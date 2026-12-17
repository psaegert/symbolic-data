"""The derivation prior (``symbolic_data.derivation``) as a generative catalog, ``type: derivation``.

A fresh skeleton is one draw of ``derive.sample``: a law for the output, then a recursive elimination of its inputs,
solved exactly, with variable names drawn after the shape from the catalog's own variables. A draw is redrawn when
the generator raises (an unsolvable or cyclic elimination, an exact number or a substitution beyond its bound), when it
is longer than ``derivation.max_written`` tokens as written (default 128; ``null`` turns the check off), when
simplification fails or removes every variable, when it is longer than ``max_length`` simplified, or when a literal
is non-finite. Every redraw is counted by cause in ``derivation_redrawn``. After ``derivation.max_redraws``
consecutive redraws (default 10,000) the draw raises ``NoValidSampleFoundError`` with the counts, so a config that
lets no draw through stops instead of looping.

With ``derivation.networks.share`` > 0, each accepted skeleton is a network draw (``symbolic_data.derivation.network``)
with that probability, decided once per skeleton, and its redraws are network draws too; a refused network or readout
is redrawn and counted under its cause (for example ``network inconsistent`` or ``readout degree > 2``). Without the
key, or with ``share: 0``, no random number is used for the choice, so the draws are those of the generator alone.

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
from symbolic_data.errors import NoValidSampleFoundError
from symbolic_data.generative import LampleChartonCatalog, register_generative_catalog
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
    if params.get("networks") is not None:
        N.check_params(params["networks"])
    max_redraws = params.get("max_redraws", MAX_REDRAWS)
    if isinstance(max_redraws, bool) or not isinstance(max_redraws, int) or max_redraws < 1:
        raise ValueError(f"derivation.max_redraws must be an integer >= 1 (got {max_redraws!r})")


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
            if len(simplified) > self.sample_strategy["max_length"]:
                redraw("longer than max_length simplified")
                continue
            if any("inf" in t or "nan" in t for t in simplified):
                redraw("non-finite literal")
                continue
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
                return tuple(skeleton), code, constants
            raise NoValidSampleFoundError("Failed to sample a non-contaminated derivation-prior skeleton after "
                                          f"{self.derivation_params.get('max_tries', 1000)} tries")
        return super().sample_skeleton(new=new, decontaminate=decontaminate, rng=rng)


register_generative_catalog("derivation", DerivationCatalog)
