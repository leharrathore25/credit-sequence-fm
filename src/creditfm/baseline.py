"""XGBoost on hand-crafted aggregate features: the baseline every later model is compared to."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .metrics import evaluate

DEFAULT_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "learning_rate": 0.03,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "min_child_weight": 8,
    "tree_method": "hist",
}


def train_xgb(
    X: pd.DataFrame,
    y: pd.Series,
    split: dict[str, np.ndarray],
    device: str = "cuda",
    num_boost_round: int = 5000,
    early_stopping_rounds: int = 200,
    seed: int = 42,
) -> tuple[xgb.Booster, dict]:
    """Train on split['train'], early-stop on split['val'], report on split['test']."""
    params = {**DEFAULT_PARAMS, "device": device, "seed": seed}
    dtrain = xgb.DMatrix(X.loc[split["train"]], y.loc[split["train"]], enable_categorical=True)
    dval = xgb.DMatrix(X.loc[split["val"]], y.loc[split["val"]], enable_categorical=True)
    dtest = xgb.DMatrix(X.loc[split["test"]], enable_categorical=True)

    model = xgb.train(
        params, dtrain, num_boost_round=num_boost_round,
        evals=[(dval, "val")], early_stopping_rounds=early_stopping_rounds,
        verbose_eval=250,
    )
    pred = model.predict(dtest, iteration_range=(0, model.best_iteration + 1))
    results = evaluate(y.loc[split["test"]].values, pred)
    results["best_iteration"] = int(model.best_iteration)
    results["n_features"] = int(X.shape[1])
    return model, results
