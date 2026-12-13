"""Checks on whether, and when, the pretrained embeddings help.

- label scarcity: keep only a fraction of labelled customers (train and validation),
  the test set stays complete;
- an untrained (random-weight) encoder as a control;
- results by history length;
- paired bootstrap confidence intervals for differences between two models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from .baseline import DEFAULT_PARAMS
from .metrics import amex_metric, evaluate
from .model import ModelConfig, StatementEncoder


def subsample_labels(ids: np.ndarray, y: pd.Series, frac: float, seed: int,
                     min_per_class: int = 20) -> np.ndarray:
    """Stratified sample of `ids`, keeping the default rate. Returns sorted ids."""
    if frac >= 1.0:
        return np.sort(ids)
    rng = np.random.default_rng(seed)
    labels = y.loc[ids].values
    keep = []
    for cls in (0, 1):
        cls_ids = ids[labels == cls]
        n = max(min_per_class, int(round(frac * len(cls_ids))))
        keep.append(rng.choice(cls_ids, size=min(n, len(cls_ids)), replace=False))
    return np.sort(np.concatenate(keep))


def scarce_split(split: dict[str, np.ndarray], y: pd.Series, frac: float, seed: int) -> dict:
    """Fewer labels for training and early stopping; the test set is untouched."""
    return {
        "train": subsample_labels(split["train"], y, frac, seed),
        "val": subsample_labels(split["val"], y, frac, seed + 1000),
        "test": split["test"],
    }


def fit_predict(X: pd.DataFrame, y: pd.Series, split: dict, device: str = "cuda",
                seed: int = 42, num_boost_round: int = 5000,
                early_stopping_rounds: int = 200, return_val: bool = False):
    """Same XGBoost recipe as the baseline; returns test predictions and metrics.

    With return_val=True, also returns validation predictions (for choosing blend weights).
    """
    params = {**DEFAULT_PARAMS, "device": device, "seed": seed}
    dtrain = xgb.DMatrix(X.loc[split["train"]], y.loc[split["train"]], enable_categorical=True)
    dval = xgb.DMatrix(X.loc[split["val"]], y.loc[split["val"]], enable_categorical=True)
    dtest = xgb.DMatrix(X.loc[split["test"]], enable_categorical=True)
    model = xgb.train(params, dtrain, num_boost_round=num_boost_round, evals=[(dval, "val")],
                      early_stopping_rounds=early_stopping_rounds, verbose_eval=False)
    pred = model.predict(dtest, iteration_range=(0, model.best_iteration + 1))
    res = evaluate(y.loc[split["test"]].values, pred)
    res.update(best_iteration=int(model.best_iteration), n_train=len(split["train"]),
               n_features=int(X.shape[1]))
    if return_val:
        val_pred = model.predict(dval, iteration_range=(0, model.best_iteration + 1))
        return pred, res, val_pred
    return pred, res


def random_encoder(arrays: dict, model_cfg: ModelConfig = ModelConfig(), seed: int = 42,
                   device: str | None = None) -> StatementEncoder:
    """The same architecture as the pretrained model, with untrained weights."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    cards = arrays.get("cat_cards") or [int(arrays["cat"][..., j].max()) + 1
                                        for j in range(arrays["cat"].shape[-1])]
    return StatementEncoder(arrays["num"].shape[-1], list(cards), model_cfg).to(device)


def paired_bootstrap(y_true, pred_a, pred_b, n_boot: int = 1000, seed: int = 0,
                     metric=amex_metric) -> dict:
    """Difference metric(b) - metric(a) on the same resampled customers, with a 95% interval."""
    y_true = np.asarray(y_true)
    pred_a, pred_b = np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        diffs[i] = metric(y_true[s], pred_b[s]) - metric(y_true[s], pred_a[s])
    point = metric(y_true, pred_b) - metric(y_true, pred_a)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": round(float(point), 5), "ci_low": round(float(lo), 5),
            "ci_high": round(float(hi), 5), "p_b_not_better": round(float((diffs <= 0).mean()), 4)}


def by_history_length(y_true, preds: dict[str, np.ndarray], n_statements,
                      bins=((1, 6), (7, 12), (13, 13))) -> pd.DataFrame:
    """Metrics for each model within groups of customers by number of statements."""
    y_true = np.asarray(y_true)
    n_statements = np.asarray(n_statements)
    rows = []
    for lo, hi in bins:
        m = (n_statements >= lo) & (n_statements <= hi)
        label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        for name, p in preds.items():
            r = evaluate(y_true[m], np.asarray(p)[m])
            rows.append({"months": label, "model": name, "customers": int(m.sum()),
                         "default_rate": round(float(y_true[m].mean()), 4), **r})
    return pd.DataFrame(rows)
