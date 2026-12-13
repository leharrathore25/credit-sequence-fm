"""Supervised fine-tuning of the statement encoder, and blending with XGBoost.

Notebooks 02-03 used the pretrained encoder only as a frozen feature extractor.
Here the whole encoder is trained on the default label, with a small
classification head on top of the customer embedding. The same recipe is run
from a pretrained encoder and from random weights, so the effect of pretraining
on the final model can be measured directly.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

from .metrics import amex_metric
from .model import StatementEncoder, to_device


@dataclass
class FinetuneConfig:
    max_epochs: int = 10
    min_steps: int = 600        # small label sets get more epochs, up to max_epochs_small
    max_epochs_small: int = 60
    batch_size: int = 512
    lr_encoder: float = 2e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    patience: int = 3            # epochs without a better validation AmEx score
    seed: int = 42


class DefaultClassifier(nn.Module):
    """Encoder + head: customer embedding (mean of months + latest month) -> default logit."""

    def __init__(self, encoder: StatementEncoder, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        d2 = encoder.norm.normalized_shape[0] * 2
        self.head = nn.Sequential(nn.LayerNorm(d2), nn.Linear(d2, d2 // 2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d2 // 2, 1))

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = torch.zeros_like(b["miss"])
        h = self.encoder(b["num"], b["miss"], hidden, b["cat"], b["valid"])
        return self.head(self.encoder.embed(h.float(), b["valid"])).squeeze(-1)


@torch.no_grad()
def predict(model: DefaultClassifier, arrays: dict, idx: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    out = []
    for s in range(0, len(idx), batch_size):
        b = to_device(arrays, idx[s:s + batch_size], device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=str(device).startswith("cuda")):
            out.append(torch.sigmoid(model(b).float()).cpu().numpy())
    return np.concatenate(out)


def finetune(encoder: StatementEncoder, arrays: dict, labels: np.ndarray,
             train_idx: np.ndarray, val_idx: np.ndarray,
             cfg: FinetuneConfig = FinetuneConfig(), device: str | None = None,
             verbose: bool = True) -> tuple[DefaultClassifier, list[dict]]:
    """Train encoder + head on labels[train_idx]; keep the epoch with the best validation AmEx.

    `labels` is aligned with arrays['ids']; train_idx / val_idx are row positions.
    The encoder passed in is copied, never modified.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = DefaultClassifier(copy.deepcopy(encoder)).to(device)

    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.lr_encoder},
        {"params": model.head.parameters(), "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / cfg.batch_size)
    epochs = cfg.max_epochs
    if steps_per_epoch * epochs < cfg.min_steps:
        epochs = min(cfg.max_epochs_small, math.ceil(cfg.min_steps / steps_per_epoch))
    total = steps_per_epoch * epochs
    warmup = max(1, int(cfg.warmup_frac * total))

    def lr_at(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    y_all = torch.from_numpy(labels.astype(np.float32))
    y_val = labels[val_idx]
    patience = cfg.patience if epochs <= cfg.max_epochs else max(cfg.patience, epochs // 6)

    best, best_state, bad, history, t0 = -np.inf, None, 0, [], time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        losses = []
        for s in range(steps_per_epoch):
            idx = np.sort(order[s * cfg.batch_size:(s + 1) * cfg.batch_size])
            b = to_device(arrays, idx, device)
            y = y_all[idx].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logit = model(b)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val_amex = amex_metric(y_val, predict(model, arrays, val_idx))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                        "val_amex": round(float(val_amex), 5),
                        "minutes": round((time.time() - t0) / 60, 2)})
        if verbose:
            print(f"  epoch {epoch + 1}/{epochs}: loss {history[-1]['train_loss']:.4f} | "
                  f"val AmEx {val_amex:.4f}")
        if val_amex > best:
            best, bad = val_amex, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def rank01(p) -> np.ndarray:
    """Predictions as ranks scaled to [0, 1], so models on different scales can be averaged."""
    return (rankdata(p) - 1) / max(1, len(p) - 1)


def fit_blend(y_val, pred_a_val, pred_b_val, step: float = 0.05) -> float:
    """Weight w for B in (1 - w) * rank(A) + w * rank(B), chosen on validation customers only."""
    ra, rb = rank01(pred_a_val), rank01(pred_b_val)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    scores = [amex_metric(y_val, (1 - w) * ra + w * rb) for w in grid]
    return float(grid[int(np.argmax(scores))])


def blend(pred_a, pred_b, w: float) -> np.ndarray:
    return (1 - w) * rank01(pred_a) + w * rank01(pred_b)
