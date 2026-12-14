"""Build demo/demo_data.json on Kaggle (GPU): full-label models, scores and risk trajectories.

Same data, split, settings and seeds as notebook 04 at 100% of labels. Output contains
model outputs only (risk percentiles, outcomes, history lengths), no raw feature values.

Run on Kaggle with the two inputs attached:
    python scripts/make_demo_data.py --out /kaggle/working/demo_data.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditfm.ablations import fit_predict  # noqa: E402
from creditfm.data import attach_labels, find_file, load_labels, load_statements, make_split  # noqa: E402
from creditfm.demo import decile_default_rates, disagreement_grid, percentile_rank, prefix_arrays  # noqa: E402
from creditfm.features import aggregate_features  # noqa: E402
from creditfm.finetune import FinetuneConfig, blend, finetune, fit_blend, predict  # noqa: E402
from creditfm.metrics import evaluate  # noqa: E402
from creditfm.model import ModelConfig, PretrainConfig, pretrain  # noqa: E402
from creditfm.sequences import MAX_LEN, SequencePreprocessor  # noqa: E402


def main(out: str, n_customers: int = 400, seed: int = 7) -> None:
    t0 = time.time()
    log = lambda msg: print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    statements = load_statements(find_file("train.parquet"))
    y = attach_labels(statements, load_labels(find_file("train_labels.csv")))
    split = make_split(y)
    X_hand = aggregate_features(statements).loc[y.index]
    prep = SequencePreprocessor().fit(statements, split["train"])
    arrays = prep.transform(statements)
    arrays["cat_cards"] = prep.cat_cardinalities
    del statements
    labels = y.values
    pos = lambda ids: np.searchsorted(arrays["ids"], ids)
    log("data ready")

    model_cfg = ModelConfig(d_model=128, n_layers=4, n_heads=4, d_ff=256, dropout=0.1)
    encoder, _ = pretrain(arrays, pos(split["train"]), pos(split["val"]), model_cfg,
                          PretrainConfig(epochs=10, batch_size=512, lr=1e-3), log_every=10_000)
    log("pretrained")

    p_xgb, r_xgb, v_xgb = fit_predict(X_hand, y, split, device="cuda" if torch.cuda.is_available() else "cpu", return_val=True)
    log(f"xgboost {r_xgb}")
    clf, _ = finetune(encoder.cpu(), arrays, labels, pos(split["train"]), pos(split["val"]),
                      FinetuneConfig(max_epochs=10), verbose=False)
    test_rows = pos(split["test"])
    p_tf, v_tf = predict(clf, arrays, test_rows), predict(clf, arrays, pos(split["val"]))
    w = fit_blend(y.loc[split["val"]].values, v_xgb, v_tf)
    p_bl = blend(p_xgb, p_tf, w)
    y_test = y.loc[split["test"]].values
    log("fine-tuned and blended")

    ranks = {"xgb": percentile_rank(p_xgb), "tf": percentile_rank(p_tf), "blend": percentile_rank(p_bl)}
    n_months = arrays["valid"][test_rows].sum(1)

    # Customers for the explorer: random, with extra short histories and model disagreements.
    rng = np.random.default_rng(seed)
    gap = np.abs(ranks["xgb"] - ranks["tf"])
    pools = [np.arange(len(test_rows)), np.where(n_months < 13)[0], np.where(gap > 30)[0]]
    take = [n_customers // 2, n_customers // 4, n_customers - n_customers // 2 - n_customers // 4]
    chosen = np.unique(np.concatenate([rng.choice(p, size=min(k, len(p)), replace=False)
                                       for p, k in zip(pools, take)]))
    rng.shuffle(chosen)

    # Risk trajectory: the fine-tuned transformer's score using only the first k statements,
    # as a percentile of the full test-set score distribution.
    sorted_tf = np.sort(p_tf)
    traj = np.full((len(chosen), MAX_LEN), -1, dtype=int)
    for k in range(1, MAX_LEN + 1):
        a = prefix_arrays(arrays, test_rows[chosen], k)
        pk = predict(clf, a, np.arange(len(chosen)))
        pct = np.round(100 * np.searchsorted(sorted_tf, pk) / len(sorted_tf)).astype(int)
        traj[:, k - 1] = np.where(n_months[chosen] >= k, np.clip(pct, 0, 100), -1)
    log("trajectories done")

    customers = [{
        "id": i + 1,
        "months": int(n_months[c]),
        "defaulted": int(y_test[c]),
        "xgb": round(float(ranks["xgb"][c]), 1),
        "tf": round(float(ranks["tf"][c]), 1),
        "blend": round(float(ranks["blend"][c]), 1),
        "traj": [int(v) for v in traj[i] if v >= 0],
    } for i, c in enumerate(chosen)]

    groups = {"1-6": (n_months <= 6), "7-12": (n_months >= 7) & (n_months <= 12), "13": n_months == 13}
    data = {
        "generated_minutes": round((time.time() - t0) / 60, 1),
        "n_test": int(len(test_rows)),
        "test_default_rate": round(float(y_test.mean()), 4),
        "blend_weight_transformer": w,
        "metrics": {"xgb": evaluate(y_test, p_xgb), "tf": evaluate(y_test, p_tf), "blend": evaluate(y_test, p_bl)},
        "by_history": {g: {"customers": int(m.sum()), "default_rate": round(float(y_test[m].mean()), 4),
                           **{k: evaluate(y_test[m], p[m])["amex"]
                              for k, p in (("xgb", p_xgb), ("tf", p_tf), ("blend", p_bl))}}
                       for g, m in groups.items()},
        "deciles": {k: decile_default_rates(y_test, p) for k, p in (("xgb", p_xgb), ("tf", p_tf), ("blend", p_bl))},
        "disagreement": disagreement_grid(y_test, ranks["xgb"], ranks["tf"]),
        "customers": customers,
    }
    Path(out).write_text(json.dumps(data, separators=(",", ":")))
    log(f"DEMO_DONE {out} ({Path(out).stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_data.json")
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    main(args.out, args.n)
