"""Loading the AmEx Default Prediction data and building a fixed train/test split.

The raw competition data has one row per monthly credit card statement, with up to
13 statements per customer and 188 anonymised features. The label is whether the
customer defaulted in the 18 months after their latest statement.

We read the compressed parquet version shared on Kaggle by raddar, where float
columns were converted to integers where possible and customer_ID was shortened to
an int64 (the last 16 hex characters of the original ID).
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ID_COL = "customer_ID"
DATE_COL = "S_2"
TARGET_COL = "target"

# The competition page lists these features as categorical.
CAT_FEATURES = [
    "B_30", "B_38", "D_114", "D_116", "D_117",
    "D_120", "D_126", "D_63", "D_64", "D_66", "D_68",
]


def find_file(pattern: str, root: str = "/kaggle/input") -> str:
    """Return the single file under `root` whose path matches `pattern` (glob)."""
    matches = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} under {root}")
    return matches[0]


def hex_id_to_int(ids: pd.Series) -> pd.Series:
    """Convert original hex customer IDs to raddar's int64 form (last 16 hex chars)."""
    as_uint = np.array([int(h, 16) for h in ids.str[-16:]], dtype=np.uint64)
    return pd.Series(as_uint.view(np.int64), index=ids.index, name=ids.name)


def load_statements(path: str) -> pd.DataFrame:
    """Load the statement table and sort it by customer and date."""
    df = pd.read_parquet(path)
    if not pd.api.types.is_integer_dtype(df[ID_COL]):
        df[ID_COL] = hex_id_to_int(df[ID_COL].astype(str))
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    return df.sort_values([ID_COL, DATE_COL], kind="stable").reset_index(drop=True)


def load_labels(path: str) -> pd.DataFrame:
    """Load train_labels.csv and convert its hex IDs to match the parquet data."""
    labels = pd.read_csv(path)
    if not pd.api.types.is_integer_dtype(labels[ID_COL]):
        labels[ID_COL] = hex_id_to_int(labels[ID_COL].astype(str))
    labels[ID_COL] = labels[ID_COL].astype("int64")
    return labels[[ID_COL, TARGET_COL]]


def attach_labels(statements: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    """Return one label per customer, indexed by customer_ID, in sorted ID order."""
    if TARGET_COL in statements.columns:
        y = statements.groupby(ID_COL)[TARGET_COL].last()
    else:
        y = labels.set_index(ID_COL)[TARGET_COL]
        customers = pd.Index(np.sort(statements[ID_COL].unique()))
        missing = (~customers.isin(y.index)).sum()  # hash lookup, fast for any size
        if missing:
            raise ValueError(f"{missing} customers have no label")
        y = y.reindex(customers)
    return y.sort_index().astype(int)


def make_split(
    y: pd.Series, test_size: float = 0.2, val_size: float = 0.1, seed: int = 42
) -> dict[str, np.ndarray]:
    """Split customers into train / val / test, stratified by label.

    The split depends only on the sorted customer IDs, their labels and the seed, so
    every experiment in this project uses exactly the same customers for testing.
    The val set is carved out of train and is only used for early stopping.
    """
    from sklearn.model_selection import train_test_split

    ids = np.sort(y.index.values)
    labels = y.loc[ids].values
    train_ids, test_ids = train_test_split(
        ids, test_size=test_size, stratify=labels, random_state=seed
    )
    train_labels = y.loc[train_ids].values
    train_ids, val_ids = train_test_split(
        train_ids, test_size=val_size / (1 - test_size),
        stratify=train_labels, random_state=seed,
    )
    return {"train": np.sort(train_ids), "val": np.sort(val_ids), "test": np.sort(test_ids)}
