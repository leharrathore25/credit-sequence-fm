"""Turn the statement table into fixed-size sequences a transformer can read.

Each customer becomes a 13-step sequence (one step per monthly statement, oldest
first). Customers with fewer statements are padded at the start, so the latest
statement is always in the last position.

For every step we keep:
- numeric features, clipped to the 1st-99th percentile and standardised,
  with missing values set to 0 and flagged in a separate mask;
- categorical features as integer codes (0 = missing, 1 = reserved for the
  [MASK] token used in pretraining, 2+ = real categories);
- a flag saying whether the step is a real statement or padding.

All statistics are fitted on training customers only, so nothing about the test
customers leaks into preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import CAT_FEATURES, DATE_COL, ID_COL, TARGET_COL

MAX_LEN = 13
MISSING_CODE, MASK_CODE, FIRST_CODE = 0, 1, 2


@dataclass
class SequencePreprocessor:
    num_cols: list[str] = field(default_factory=list)
    cat_cols: list[str] = field(default_factory=list)
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    cat_maps: dict[str, dict] = field(default_factory=dict)

    @property
    def cat_cardinalities(self) -> list[int]:
        """Vocabulary size per categorical feature, including missing and mask codes."""
        return [len(self.cat_maps[c]) + FIRST_CODE for c in self.cat_cols]

    def fit(self, statements: pd.DataFrame, fit_ids: np.ndarray, sample_rows: int = 2_000_000,
            seed: int = 0) -> "SequencePreprocessor":
        exclude = {ID_COL, DATE_COL, TARGET_COL}
        self.cat_cols = [c for c in CAT_FEATURES if c in statements.columns]
        self.num_cols = [c for c in statements.columns
                         if c not in exclude and c not in self.cat_cols]

        rows = statements[statements[ID_COL].isin(fit_ids)]
        if len(rows) > sample_rows:
            rows = rows.sample(sample_rows, random_state=seed)

        vals = rows[self.num_cols].to_numpy(dtype=np.float32)
        self.lo = np.nanpercentile(vals, 1, axis=0)
        self.hi = np.nanpercentile(vals, 99, axis=0)
        clipped = np.clip(vals, self.lo, self.hi)
        self.mean = np.nanmean(clipped, axis=0)
        std = np.nanstd(clipped, axis=0)
        self.std = np.where(std > 1e-6, std, 1.0)
        # Columns that are entirely missing in the sample get neutral statistics.
        for arr, fill in ((self.lo, 0.0), (self.hi, 0.0), (self.mean, 0.0)):
            arr[np.isnan(arr)] = fill
        self.std[np.isnan(self.std)] = 1.0

        for c in self.cat_cols:
            cats = pd.unique(rows[c].dropna())
            self.cat_maps[c] = {v: i + FIRST_CODE for i, v in enumerate(sorted(cats, key=str))}
        return self

    def transform(self, statements: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return arrays indexed by customer in sorted customer_ID order.

        num:   (N, 13, F) float16  standardised values, 0 where missing or padding
        miss:  (N, 13, F) bool     True where the value is missing (not padding)
        cat:   (N, 13, C) int16    category codes
        valid: (N, 13)    bool     True for real statements, False for padding
        ids:   (N,)       int64    customer IDs
        """
        df = statements.sort_values([ID_COL, DATE_COL], kind="stable")
        ids, cust = np.unique(df[ID_COL].to_numpy(), return_inverse=True)
        n = len(ids)
        lengths = np.bincount(cust, minlength=n)
        if lengths.max() > MAX_LEN:
            raise ValueError(f"A customer has {lengths.max()} statements; max is {MAX_LEN}")
        pos_in_cust = df.groupby(ID_COL, sort=True).cumcount().to_numpy()
        pos = MAX_LEN - lengths[cust] + pos_in_cust  # left padding

        valid = np.zeros((n, MAX_LEN), dtype=bool)
        valid[cust, pos] = True

        f = len(self.num_cols)
        num = np.zeros((n, MAX_LEN, f), dtype=np.float16)
        miss = np.zeros((n, MAX_LEN, f), dtype=bool)
        chunk = 32  # process features in chunks to keep memory low
        for start in range(0, f, chunk):
            cols = self.num_cols[start:start + chunk]
            sl = slice(start, start + len(cols))
            v = df[cols].to_numpy(dtype=np.float32)
            isnan = np.isnan(v)
            v = (np.clip(v, self.lo[sl], self.hi[sl]) - self.mean[sl]) / self.std[sl]
            v = np.clip(v, -5, 5)
            v[isnan] = 0.0
            num[cust, pos, sl] = v.astype(np.float16)
            miss[cust, pos, sl] = isnan

        cat = np.zeros((n, MAX_LEN, len(self.cat_cols)), dtype=np.int16)
        for j, c in enumerate(self.cat_cols):
            codes = df[c].map(self.cat_maps[c]).fillna(MISSING_CODE).to_numpy(dtype=np.int16)
            cat[cust, pos, j] = codes

        return {"num": num, "miss": miss, "cat": cat, "valid": valid, "ids": ids}
