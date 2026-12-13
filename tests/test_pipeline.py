"""Tests on a small synthetic dataset shaped like the AmEx statements table."""

import numpy as np
import pandas as pd
import pytest

from creditfm.baseline import train_xgb
from creditfm.data import CAT_FEATURES, attach_labels, hex_id_to_int, make_split
from creditfm.features import aggregate_features
from creditfm.metrics import amex_metric


def synthetic_statements(n_customers=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for cid in range(n_customers):
        n = rng.integers(1, 14)
        risk = rng.normal()
        for m in range(n):
            row = {
                "customer_ID": cid,
                "S_2": pd.Timestamp("2017-03-01") + pd.DateOffset(months=m),
                "P_2": 0.6 - 0.2 * risk + rng.normal(scale=0.1),
                "B_1": rng.normal(),
                "D_39": rng.integers(0, 5),
            }
            for c in ["B_30", "D_63"]:
                row[c] = rng.integers(0, 3)
            rows.append(row)
    df = pd.DataFrame(rows)
    risk_by_cust = df.groupby("customer_ID")["P_2"].mean()
    labels = pd.DataFrame({
        "customer_ID": risk_by_cust.index,
        "target": (risk_by_cust.values < np.quantile(risk_by_cust.values, 0.26)).astype(int),
    })
    return df, labels


def test_hex_id_conversion_matches_raddar():
    ids = pd.Series(["0000099d6bd597052cdcda90ffabf56573fe9d7c79be5fbac11a8ed792feb62a"])
    expected = np.uint64(int("c11a8ed792feb62a", 16)).astype(np.int64)
    assert hex_id_to_int(ids).iloc[0] == expected


def test_amex_metric_perfect_and_random():
    y = np.array([0] * 900 + [1] * 100)
    assert amex_metric(y, y.astype(float)) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(amex_metric(y, rng.random(len(y)))) < 0.15


def test_split_is_deterministic_and_disjoint():
    _, labels = synthetic_statements()
    y = labels.set_index("customer_ID")["target"]
    a, b = make_split(y), make_split(y)
    for k in a:
        assert np.array_equal(a[k], b[k])
    all_ids = np.concatenate(list(a.values()))
    assert len(all_ids) == len(set(all_ids)) == len(y)


def test_features_one_row_per_customer():
    df, labels = synthetic_statements()
    X = aggregate_features(df)
    assert len(X) == df["customer_ID"].nunique()
    assert "P_2_last" in X and "B_30_last" in X and "n_statements" in X
    assert str(X["B_30_last"].dtype) == "category"


def test_baseline_learns_signal():
    df, labels = synthetic_statements()
    y = attach_labels(df, labels)
    X = aggregate_features(df).loc[y.index]
    model, results = train_xgb(X, y, make_split(y), device="cpu", num_boost_round=200)
    assert results["auc"] > 0.8


def test_label_matching_is_fast_at_full_size():
    import time
    n = 460_000
    rng = np.random.default_rng(0)
    ids = rng.integers(-2**62, 2**62, size=n)
    statements = pd.DataFrame({"customer_ID": np.repeat(ids, 2)})
    labels = pd.DataFrame({"customer_ID": ids, "target": rng.integers(0, 2, size=n)})
    t0 = time.time()
    y = attach_labels(statements, labels)
    assert time.time() - t0 < 10
    assert len(y) == n and y.index.is_monotonic_increasing


def test_hex_ids_in_statements_are_converted(tmp_path):
    from creditfm.data import load_statements
    hexes = ["a" * 48 + f"{i:016x}" for i in range(5)]
    df = pd.DataFrame({"customer_ID": hexes, "S_2": "2018-01-01", "P_2": 0.5})
    df.to_parquet(tmp_path / "t.parquet")
    out = load_statements(str(tmp_path / "t.parquet"))
    assert pd.api.types.is_integer_dtype(out["customer_ID"])
    assert out["customer_ID"].tolist() == list(range(5))
