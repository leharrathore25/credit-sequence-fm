"""Helpers for the interactive demo: risk trajectories and aggregate views.

The demo shows model outputs only (scores, ranks, outcomes, history length),
never raw AmEx feature values, which can't be redistributed.
"""

from __future__ import annotations

import numpy as np

from .sequences import MAX_LEN


def prefix_arrays(arrays: dict, rows: np.ndarray, k: int) -> dict:
    """Sequences for `rows` cut to each customer's first k statements (left-padded again).

    Customers with fewer than k statements keep all of theirs.
    """
    valid = arrays["valid"][rows]
    lengths = valid.sum(1)
    out = {key: np.zeros_like(arrays[key][rows]) for key in ("num", "miss", "cat", "valid")}
    for i, (r, n) in enumerate(zip(rows, lengths)):
        keep = min(int(n), k)
        src = slice(MAX_LEN - n, MAX_LEN - n + keep)   # oldest `keep` real months
        dst = slice(MAX_LEN - keep, MAX_LEN)
        for key in out:
            out[key][i, dst] = arrays[key][r, src]
    out["ids"] = arrays["ids"][rows]
    return out


def percentile_rank(p) -> np.ndarray:
    """Each score's percentile among all scores (0 = safest, 100 = riskiest)."""
    p = np.asarray(p)
    order = p.argsort(kind="stable")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(len(p))
    return 100 * ranks / max(1, len(p) - 1)


def disagreement_grid(y, rank_a, rank_b, bins: int = 10) -> dict:
    """Customers binned by both models' risk percentiles: counts and default rate per cell."""
    y = np.asarray(y)
    ia = np.minimum((np.asarray(rank_a) / 100 * bins).astype(int), bins - 1)
    ib = np.minimum((np.asarray(rank_b) / 100 * bins).astype(int), bins - 1)
    count = np.zeros((bins, bins), dtype=int)
    defaults = np.zeros((bins, bins), dtype=int)
    np.add.at(count, (ia, ib), 1)
    np.add.at(defaults, (ia, ib), y)
    rate = np.where(count > 0, defaults / np.maximum(count, 1), np.nan)
    return {"count": count.tolist(),
            "default_rate": [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in rate]}


def decile_default_rates(y, p, bins: int = 10) -> list[float]:
    """Actual default rate in each tenth of customers, from safest to riskiest score."""
    y = np.asarray(y)
    r = percentile_rank(p)
    idx = np.minimum((r / 100 * bins).astype(int), bins - 1)
    return [round(float(y[idx == b].mean()), 4) for b in range(bins)]
