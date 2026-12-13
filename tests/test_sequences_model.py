import numpy as np
import pandas as pd
import torch

from creditfm.data import attach_labels, make_split
from creditfm.model import ModelConfig, PretrainConfig, extract_embeddings, mask_batch, pretrain, to_device
from creditfm.sequences import MASK_CODE, MAX_LEN, SequencePreprocessor
from test_pipeline import synthetic_statements


def build(n=300):
    df, labels = synthetic_statements(n_customers=n, seed=3)
    df.loc[df.sample(frac=0.2, random_state=0).index, "B_1"] = np.nan
    y = attach_labels(df, labels)
    split = make_split(y)
    prep = SequencePreprocessor().fit(df, split["train"])
    arrays = prep.transform(df)
    arrays["cat_cards"] = prep.cat_cardinalities
    return df, y, split, prep, arrays


def test_shapes_and_left_padding():
    df, y, split, prep, arrays = build()
    n = df["customer_ID"].nunique()
    assert arrays["num"].shape == (n, MAX_LEN, len(prep.num_cols))
    assert arrays["cat"].shape == (n, MAX_LEN, len(prep.cat_cols))
    lengths = df.groupby("customer_ID").size().loc[arrays["ids"]].to_numpy()
    assert np.array_equal(arrays["valid"].sum(1), lengths)
    assert arrays["valid"][:, -1].all()  # latest statement always in the last slot
    for i in range(20):  # padding comes before real statements
        v = arrays["valid"][i]
        assert not v[: MAX_LEN - lengths[i]].any() and v[MAX_LEN - lengths[i]:].all()


def test_latest_value_lands_in_last_slot():
    df, y, split, prep, arrays = build()
    j = prep.num_cols.index("P_2")
    last = df.sort_values(["customer_ID", "S_2"]).groupby("customer_ID")["P_2"].last()
    expected = (np.clip(last.loc[arrays["ids"]].to_numpy(), prep.lo[j], prep.hi[j]) - prep.mean[j]) / prep.std[j]
    assert np.allclose(arrays["num"][:, -1, j], np.clip(expected, -5, 5), atol=1e-2)


def test_missing_values_flagged_and_zeroed():
    df, y, split, prep, arrays = build()
    j = prep.num_cols.index("B_1")
    assert arrays["miss"][..., j].sum() == df["B_1"].isna().sum()
    assert (arrays["num"][..., j][arrays["miss"][..., j]] == 0).all()
    assert not arrays["miss"][~arrays["valid"]].any()  # padding is not "missing"


def test_preprocessing_fits_on_train_customers_only():
    df, y, split, prep, arrays = build()
    poisoned = df.copy()
    poisoned.loc[poisoned["customer_ID"].isin(split["test"]), "P_2"] = 1e6
    prep2 = SequencePreprocessor().fit(poisoned, split["train"])
    j = prep.num_cols.index("P_2")
    assert np.isclose(prep.mean[j], prep2.mean[j]) and np.isclose(prep.hi[j], prep2.hi[j])


def test_masking_hides_only_observed_values():
    _, _, _, _, arrays = build()
    b = to_device(arrays, np.arange(64), "cpu")
    gen = torch.Generator().manual_seed(0)
    inputs, targets = mask_batch(b, 0.3, 0.3, gen)
    h = targets["hidden"]
    assert h.any()
    assert not (h & b["miss"]).any() and not (h & ~b["valid"].unsqueeze(-1)).any()
    assert (inputs["num"][h] == 0).all()
    assert (inputs["cat"][targets["cat_hidden"]] == MASK_CODE).all()
    assert (b["valid"] & ~targets["hidden"].all(-1)).any(1).all()


def test_pretraining_reduces_loss_and_gives_embeddings():
    _, y, split, prep, arrays = build()
    idx = {k: np.searchsorted(arrays["ids"], v) for k, v in split.items()}
    model, hist = pretrain(
        arrays, idx["train"], idx["val"],
        ModelConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64),
        PretrainConfig(epochs=4, batch_size=64, warmup_steps=5, lr=3e-3),
        device="cpu", log_every=1000,
    )
    assert hist[-1]["val_loss"] < hist[0]["val_loss"]
    emb = extract_embeddings(model, arrays, device="cpu")
    assert emb.shape == (len(arrays["ids"]), 64) and np.isfinite(emb).all()
