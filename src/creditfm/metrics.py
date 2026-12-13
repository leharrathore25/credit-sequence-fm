"""Evaluation metrics.

The AmEx competition metric averages two things:
- the normalised Gini coefficient (equivalent to 2 * AUC - 1 with non-defaults
  weighted 20x, reflecting how the data was down-sampled), and
- the share of defaulters caught in the riskiest 4% of customers (by weight).
We also report plain ROC AUC and average precision, which are easier to compare
with other work.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def amex_metric(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    order = np.argsort(-y_pred, kind="stable")
    t = y_true[order]
    w = np.where(t == 0, 20.0, 1.0)
    cutoff = int(0.04 * w.sum())
    top_four = t[np.cumsum(w) <= cutoff].sum() / t.sum()

    def weighted_gini(sort_by):
        o = np.argsort(-sort_by, kind="stable")
        tt = y_true[o]
        ww = np.where(tt == 0, 20.0, 1.0)
        random = np.cumsum(ww / ww.sum())
        lorentz = np.cumsum(tt * ww) / (tt * ww).sum()
        return ((lorentz - random) * ww).sum()

    gini = weighted_gini(y_pred) / weighted_gini(y_true)
    return 0.5 * (gini + top_four)


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "amex": round(float(amex_metric(y_true, y_pred)), 5),
        "auc": round(float(roc_auc_score(y_true, y_pred)), 5),
        "avg_precision": round(float(average_precision_score(y_true, y_pred)), 5),
    }
