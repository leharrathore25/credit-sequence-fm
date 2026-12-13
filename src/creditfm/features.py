"""Hand-crafted per-customer features: the standard baseline for this dataset.

Each customer has a sequence of monthly statements. Gradient-boosted trees cannot
read a sequence directly, so the usual approach is to summarise each feature over
the customer's history (latest value, mean, spread, range). This is exactly the kind
of manual feature engineering a sequence foundation model aims to replace.
"""

from __future__ import annotations

import pandas as pd

from .data import CAT_FEATURES, DATE_COL, ID_COL, TARGET_COL

NUM_AGGS = ["last", "mean", "std", "min", "max"]
CAT_AGGS = ["last", "nunique"]


def aggregate_features(statements: pd.DataFrame) -> pd.DataFrame:
    """Return one row per customer with aggregated statement features."""
    exclude = {ID_COL, DATE_COL, TARGET_COL}
    cat_cols = [c for c in CAT_FEATURES if c in statements.columns]
    num_cols = [c for c in statements.columns if c not in exclude and c not in cat_cols]

    grouped = statements.groupby(ID_COL, sort=True)
    num = grouped[num_cols].agg(NUM_AGGS)
    num.columns = [f"{c}_{a}" for c, a in num.columns]

    cat = grouped[cat_cols].agg(CAT_AGGS)
    cat.columns = [f"{c}_{a}" for c, a in cat.columns]

    # Change over the history: latest value minus average value.
    diff = pd.DataFrame(
        {f"{c}_last_minus_mean": num[f"{c}_last"] - num[f"{c}_mean"] for c in num_cols}
    )
    out = pd.concat([num, cat, diff], axis=1)
    out["n_statements"] = grouped.size()

    for c in cat_cols:
        out[f"{c}_last"] = out[f"{c}_last"].astype("category")
    return out
