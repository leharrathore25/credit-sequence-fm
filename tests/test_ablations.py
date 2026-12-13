import numpy as np
import pandas as pd

from creditfm.ablations import (by_history_length, fit_predict, paired_bootstrap, random_encoder,
                                scarce_split, subsample_labels)
from creditfm.features import aggregate_features
from creditfm.model import ModelConfig, extract_embeddings
from test_sequences_model import build


def test_subsample_keeps_default_rate_and_is_deterministic():
    rng = np.random.default_rng(0)
    ids = np.arange(10_000)
    y = pd.Series((rng.random(10_000) < 0.26).astype(int), index=ids)
    a = subsample_labels(ids, y, 0.05, seed=1)
    b = subsample_labels(ids, y, 0.05, seed=1)
    assert np.array_equal(a, b) and len(a) == 500
    assert abs(y.loc[a].mean() - y.mean()) < 0.01
    assert np.array_equal(subsample_labels(ids, y, 1.0, seed=1), ids)


def test_scarce_split_leaves_test_untouched():
    df, y, split, prep, arrays = build(n=400)
    s = scarce_split(split, y, 0.25, seed=0)
    assert np.array_equal(s["test"], split["test"])
    assert set(s["train"]) <= set(split["train"]) and set(s["val"]) <= set(split["val"])
    assert len(s["train"]) < len(split["train"])


def test_fit_predict_returns_test_predictions():
    df, y, split, prep, arrays = build(n=400)
    X = aggregate_features(df).loc[y.index]
    pred, res = fit_predict(X, y, split, device="cpu", num_boost_round=200)
    assert pred.shape == (len(split["test"]),)
    assert res["auc"] > 0.6 and res["n_train"] == len(split["train"])


def test_random_encoder_gives_embeddings_of_right_shape():
    df, y, split, prep, arrays = build(n=200)
    enc = random_encoder(arrays, ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64), device="cpu")
    emb = extract_embeddings(enc, arrays, device="cpu")
    assert emb.shape == (len(arrays["ids"]), 64) and np.isfinite(emb).all()


def test_paired_bootstrap_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.25).astype(int)
    good = y + rng.normal(0, 0.6, 4000)
    bad = y + rng.normal(0, 1.5, 4000)
    real = paired_bootstrap(y, bad, good, n_boot=200)
    assert real["diff"] > 0 and real["ci_low"] > 0
    same = paired_bootstrap(y, good, good, n_boot=50)
    assert same["diff"] == 0 and same["ci_low"] == 0 == same["ci_high"]


def test_by_history_length_groups():
    rng = np.random.default_rng(1)
    n = np.r_[np.full(300, 13), rng.integers(1, 13, 300)]
    y = (rng.random(600) < 0.3).astype(int)
    p = y + rng.normal(0, 0.8, 600)
    t = by_history_length(y, {"a": p, "b": p}, n)
    assert set(t["months"]) == {"1-6", "7-12", "13"} and len(t) == 6
    assert t.groupby("model")["customers"].sum().eq(600).all()
