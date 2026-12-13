"""A small transformer encoder for statement sequences, pretrained without labels.

Pretraining task (masked feature modelling): hide some of a customer's values and
ask the model to reconstruct them from everything else in their history. Two kinds
of hiding are combined:
- random cells: individual feature values in individual months;
- whole months: every value in a statement, so the model must infer a month from
  the months around it.

The model never sees default labels. Afterwards, each customer's history is
summarised as an embedding (average of the step representations plus the latest
step), which is then given to XGBoost alongside the hand-crafted features.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sequences import MASK_CODE, MAX_LEN, MISSING_CODE


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.1


@dataclass
class PretrainConfig:
    epochs: int = 8
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 500
    p_cell: float = 0.15   # chance each observed value is hidden
    p_step: float = 0.15   # chance a whole month is hidden
    cat_loss_weight: float = 0.5
    seed: int = 42


class StatementEncoder(nn.Module):
    def __init__(self, n_num: int, cat_cards: list[int], cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_num = n_num
        # Each numeric value comes with two flags: missing, and hidden for pretraining.
        self.num_proj = nn.Linear(3 * n_num, d)
        self.cat_embs = nn.ModuleList([nn.Embedding(card, d) for card in cat_cards])
        self.pos_emb = nn.Embedding(MAX_LEN, d)
        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.d_ff, cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.num_head = nn.Linear(d, n_num)
        self.cat_heads = nn.ModuleList([nn.Linear(d, card) for card in cat_cards])

    def forward(self, num, miss, hidden, cat, valid):
        x = self.num_proj(torch.cat([num, miss.float(), hidden.float()], dim=-1))
        for j, emb in enumerate(self.cat_embs):
            x = x + emb(cat[..., j])
        x = x + self.pos_emb.weight[None]
        h = self.encoder(x, src_key_padding_mask=~valid)
        return self.norm(h)

    def embed(self, h, valid):
        """Customer embedding: mean over real months, concatenated with the latest month."""
        w = valid.float().unsqueeze(-1)
        mean = (h * w).sum(1) / w.sum(1).clamp(min=1)
        return torch.cat([mean, h[:, -1]], dim=-1)


def to_device(batch: dict[str, np.ndarray], idx: np.ndarray, device) -> dict[str, torch.Tensor]:
    return {
        "num": torch.from_numpy(batch["num"][idx].astype(np.float32)).to(device),
        "miss": torch.from_numpy(batch["miss"][idx]).to(device),
        "cat": torch.from_numpy(batch["cat"][idx].astype(np.int64)).to(device),
        "valid": torch.from_numpy(batch["valid"][idx]).to(device),
    }


def mask_batch(b: dict[str, torch.Tensor], p_cell: float, p_step: float, gen: torch.Generator):
    """Choose which observed values to hide, and build the model inputs."""
    num, miss, cat, valid = b["num"], b["miss"], b["cat"], b["valid"]
    B, T, F_ = num.shape
    dev = num.device
    step_hidden = (torch.rand(B, T, generator=gen, device=dev) < p_step) & valid
    # Never hide every month of a customer: keep the latest month visible if needed.
    all_hidden = (step_hidden | ~valid).all(1)
    step_hidden[all_hidden, -1] = False

    observed = ~miss & valid.unsqueeze(-1)
    hidden = ((torch.rand(B, T, F_, generator=gen, device=dev) < p_cell)
              | step_hidden.unsqueeze(-1)) & observed

    cat_obs = (cat != MISSING_CODE) & valid.unsqueeze(-1)
    cat_hidden = ((torch.rand(cat.shape, generator=gen, device=dev) < p_cell)
                  | step_hidden.unsqueeze(-1)) & cat_obs

    inputs = {
        "num": num.masked_fill(hidden, 0.0),
        "miss": miss,
        "hidden": hidden,
        "cat": cat.masked_fill(cat_hidden, MASK_CODE),
        "valid": valid,
    }
    targets = {"num": num, "hidden": hidden, "cat": cat, "cat_hidden": cat_hidden}
    return inputs, targets


def pretrain_loss(model: StatementEncoder, inputs, targets, cat_loss_weight: float):
    h = model(inputs["num"], inputs["miss"], inputs["hidden"], inputs["cat"], inputs["valid"])
    pred = model.num_head(h)
    m = targets["hidden"]
    num_loss = F.mse_loss(pred[m].float(), targets["num"][m]) if m.any() else h.sum() * 0

    cat_losses = []
    for j, head in enumerate(model.cat_heads):
        cm = targets["cat_hidden"][..., j]
        if cm.any():
            cat_losses.append(F.cross_entropy(head(h[cm]).float(), targets["cat"][..., j][cm]))
    cat_loss = torch.stack(cat_losses).mean() if cat_losses else h.sum() * 0
    return num_loss + cat_loss_weight * cat_loss, num_loss.item(), cat_loss.item()


def pretrain(
    arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    model_cfg: ModelConfig = ModelConfig(),
    cfg: PretrainConfig = PretrainConfig(),
    device: str | None = None,
    log_every: int = 200,
    max_steps: int | None = None,
) -> tuple[StatementEncoder, list[dict]]:
    """Self-supervised pretraining. Uses only the customers in train_idx; no labels."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    cat_cards = [int(arrays["cat"][..., j].max()) + 1 for j in range(arrays["cat"].shape[-1])]
    cat_cards = arrays.get("cat_cards", cat_cards)
    model = StatementEncoder(arrays["num"].shape[-1], list(cat_cards), model_cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs if max_steps is None else max_steps

    def lr_at(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    history, step, t0 = [], 0, time.time()

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} | "
          f"{steps_per_epoch} steps/epoch | device {device}")
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_idx)
        running = []
        for s in range(steps_per_epoch):
            idx = np.sort(order[s * cfg.batch_size:(s + 1) * cfg.batch_size])
            b = to_device(arrays, idx, device)
            inputs, targets = mask_batch(b, cfg.p_cell, cfg.p_step, gen)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss, nl, cl = pretrain_loss(model, inputs, targets, cfg.cat_loss_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running.append(loss.item())
            step += 1
            if step % log_every == 0:
                print(f"  step {step:6d}  loss {np.mean(running[-log_every:]):.4f}  "
                      f"({(time.time() - t0) / 60:.1f} min)")
            if max_steps is not None and step >= max_steps:
                break
        val = evaluate_pretrain(model, arrays, val_idx, cfg, device)
        rec = {"epoch": epoch + 1, "train_loss": float(np.mean(running)), **val,
               "minutes": round((time.time() - t0) / 60, 1)}
        history.append(rec)
        print(f"epoch {epoch + 1}: train {rec['train_loss']:.4f} | val {val['val_loss']:.4f} "
              f"(numeric {val['val_num_loss']:.4f}, categorical {val['val_cat_loss']:.4f})")
        if max_steps is not None and step >= max_steps:
            break
    model.config = {"model": asdict(model_cfg), "pretrain": asdict(cfg), "cat_cards": list(cat_cards)}
    return model, history


@torch.no_grad()
def evaluate_pretrain(model, arrays, idx, cfg: PretrainConfig, device, batch_size=2048):
    """Reconstruction loss on held-out customers, with a fixed masking seed."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(12345)
    tot, nums, cats, n = 0.0, 0.0, 0.0, 0
    for s in range(0, len(idx), batch_size):
        bi = idx[s:s + batch_size]
        b = to_device(arrays, bi, device)
        inputs, targets = mask_batch(b, cfg.p_cell, cfg.p_step, gen)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=str(device).startswith("cuda")):
            loss, nl, cl = pretrain_loss(model, inputs, targets, cfg.cat_loss_weight)
        tot += loss.item() * len(bi); nums += nl * len(bi); cats += cl * len(bi); n += len(bi)
    return {"val_loss": tot / n, "val_num_loss": nums / n, "val_cat_loss": cats / n}


@torch.no_grad()
def extract_embeddings(model, arrays, device=None, batch_size=2048) -> np.ndarray:
    """One embedding per customer (in the same order as arrays['ids']), nothing hidden."""
    device = device or next(model.parameters()).device
    model.eval()
    n = len(arrays["ids"])
    out = []
    for s in range(0, n, batch_size):
        idx = np.arange(s, min(s + batch_size, n))
        b = to_device(arrays, idx, device)
        hidden = torch.zeros_like(b["miss"])
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=str(device).startswith("cuda")):
            h = model(b["num"], b["miss"], hidden, b["cat"], b["valid"])
        out.append(model.embed(h.float(), b["valid"]).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
