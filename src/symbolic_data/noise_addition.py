"""Noise added to a value with one rounding.

A noise draw is a real number. In 64-bit arithmetic, ``v + s`` rounds twice: once when the noise ``s`` is formed as a
double ``s_d``, and once when ``s_d`` is added. The second rounding leaves a pattern in the low bits. Where the sum is
exact (comparable magnitudes, cancellation), the last bits are zero more often than in an observation of a real
quantity, and round-half-to-even ties favour even last bits. A classifier that reads the low bits of the observed
value can then tell a noised value from a clean one.

``add_once(v, s_d, rng)`` returns the double nearest to ``v + s``, where ``s`` is the real noise: given ``s_d``, ``s``
is uniform on ``s_d``'s rounding cell (half the gap to each neighbouring double). This is one rounding of a real sum,
as in a measurement written down to full precision. It is computed exactly:

1. ``v + s_d = h + lo`` exactly (TwoSum);
2. ``lo + delta = l2 + e`` exactly (TwoSum), with ``delta = s - s_d`` the drawn real offset (a double, on a grid far
   finer than ``h``'s spacing);
3. ``l2`` is rounded to odd: if ``e != 0`` and ``l2``'s last bit is even, ``l2`` moves one step towards ``l2 + e``.
   The tie points of the final rounding are even on ``l2``'s grid, so an odd ``l2`` lands on the same side of every
   tie as the exact value;
4. ``h + l2`` is rounded to nearest: the correctly rounded ``v + s_d + delta``.

Values where ``v``, ``s_d`` or ``v + s_d`` is not finite come back as ``v + s_d``. A non-finite observation rejects
the draw downstream, as before. A noise of exactly zero stays exactly zero, because the cell of 0.0 rounds to
nothing. In the subnormal range a cell's half-widths are rounded themselves, so the offset is uniform on a cell that
differs from the true one by at most one subnormal step.
"""
from __future__ import annotations

import numpy as np

#: The values ``NoiseSpec.addition`` takes. ``float``: ``v + s_d`` in floating point (two roundings). ``once_rounded``:
#: :func:`add_once`.
ADDITIONS = ("float", "once_rounded")


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a + b = s + err`` exactly, ``s = fl(a + b)`` (Knuth's TwoSum: no ordering of ``|a|``, ``|b|`` needed)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def cell_offset(s_d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A real offset ``s - s_d`` uniform on ``s_d``'s rounding cell, as a double. Draws one uniform per element."""
    s_d = np.asarray(s_d, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        lo = (s_d - np.nextafter(s_d, -np.inf)) / 2
        hi = (np.nextafter(s_d, np.inf) - s_d) / 2
    # at the largest double, the far neighbour is infinity: the cell is taken symmetric
    lo = np.where(np.isfinite(lo), lo, hi)
    hi = np.where(np.isfinite(hi), hi, lo)
    u = rng.random(s_d.shape)
    delta = -lo + (lo + hi) * u
    return np.where(np.isfinite(delta), delta, 0.0)


def add_once(v: np.ndarray, s_d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The double nearest to ``v + s``, with the real noise ``s`` uniform on ``s_d``'s rounding cell (module doc).
    ``v`` and ``s_d`` broadcast; draws one uniform per element of the broadcast shape."""
    v, s_d = np.broadcast_arrays(np.asarray(v, dtype=np.float64), np.asarray(s_d, dtype=np.float64))
    delta = cell_offset(s_d, rng)
    with np.errstate(invalid="ignore", over="ignore"):
        plain = v + s_d
        h, lo = _two_sum(v, s_d)
        l2, e = _two_sum(lo, delta)
        even = (l2.view(np.uint64) & np.uint64(1)) == 0
        towards = np.where(e > 0, np.inf, -np.inf)
        l2 = np.where((e != 0) & even, np.nextafter(l2, towards), l2)
        out = h + l2
    ok = np.isfinite(v) & np.isfinite(s_d) & np.isfinite(plain)
    return np.where(ok, out, plain)
