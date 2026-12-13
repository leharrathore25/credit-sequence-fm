import numpy as np
import torch

from creditfm.ablations import fit_predict, random_encoder
from creditfm.features import aggregate_features
from creditfm.finetune import FinetuneConfig, blend, finetune, fit_blend, predict, rank01
from creditfm.metrics import amex_metric
from creditfm.model import ModelConfig
from test_sequences_model import build

SMALL = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)


def test_finetune_learns_and_does_not_touch_the_encoder():
    df, y, split, prep, arrays = build(n=600)
    labels = y.loc[arrays["ids"]].values
    idx = {k: np.searchsorted(arrays["ids"], v) for k, v in split.items()}
    enc = random_encoder(arrays, SMALL, device="cpu")
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    cfg = FinetuneConfig(max_epochs=8, min_steps=0, batch_size=64, lr_encoder=1e-3, lr_head=3e-3)
    model, hist = finetune(enc, arrays, labels, idx["train"], idx["val"], cfg, device="cpu", verbose=False)
    assert all(torch.equal(before[k], v) for k, v in enc.state_dict().items())
    p = predict(model, arrays, idx["test"])
    assert p.shape == (len(idx["test"]),) and ((p >= 0) & (p <= 1)).all()
    assert hist[0]["train_loss"] > hist[-1]["train_loss"]
    assert amex_metric(labels[idx["test"]], p) > 0.2  # synthetic data has a real signal


def test_small_label_sets_get_more_epochs():
    df, y, split, prep, arrays = build(n=300)
    labels = y.loc[arrays["ids"]].values
    idx = {k: np.searchsorted(arrays["ids"], v) for k, v in split.items()}
    enc = random_encoder(arrays, SMALL, device="cpu")
    cfg = FinetuneConfig(max_epochs=2, min_steps=40, max_epochs_small=12, batch_size=128, patience=100)
    _, hist = finetune(enc, arrays, labels, idx["train"], idx["val"], cfg, device="cpu", verbose=False)
    assert len(hist) == 12  # 2 steps/epoch -> needs 20 epochs, capped at 12


def test_blend_weights_and_ranks():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.25).astype(int)
    good = y + rng.normal(0, 0.5, 3000)
    noise = rng.normal(0, 1, 3000)
    assert fit_blend(y, noise, good) >= 0.8      # mostly trust the good model
    assert fit_blend(y, good, noise) <= 0.2
    r = rank01(np.array([5.0, 1.0, 3.0]))
    assert np.allclose(r, [1.0, 0.0, 0.5])
    assert np.allclose(blend(good, noise, 0.0), rank01(good))


def test_fit_predict_can_return_validation_predictions():
    df, y, split, prep, arrays = build(n=400)
    X = aggregate_features(df).loc[y.index]
    pred, res, val_pred = fit_predict(X, y, split, device="cpu", num_boost_round=100, return_val=True)
    assert val_pred.shape == (len(split["val"]),) and pred.shape == (len(split["test"]),)
