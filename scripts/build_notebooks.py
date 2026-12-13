"""Builds the Kaggle notebooks in notebooks/ from the cell lists below."""
import nbformat as nbf

def md(s): return nbf.v4.new_markdown_cell(s.strip())
def code(s): return nbf.v4.new_code_cell(s.strip())

cells = [
md("""
# 01 · Explore the data and train the baseline

**Project:** [credit-sequence-fm](https://github.com/leharrathore25/credit-sequence-fm), a small transformer foundation model for credit default prediction.

This notebook:
1. loads the AmEx monthly statement data,
2. looks at how long each customer's history is and how often customers default,
3. fixes one train / validation / test split that every later experiment reuses,
4. trains the **baseline**: XGBoost on hand-crafted summary features.

Every later model (the transformer embeddings) is judged against the baseline number from this notebook.

**Settings:** Accelerator GPU T4 x2, Internet on. Inputs: *AMEX data - integer dtypes - parquet format* and the *American Express - Default Prediction* competition.
"""),
code("""
# Get the project code from GitHub
!rm -rf credit-sequence-fm && git clone -q https://github.com/leharrathore25/credit-sequence-fm
import sys; sys.path.insert(0, "credit-sequence-fm/src")

import json, os, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from creditfm.data import find_file, load_statements, load_labels, attach_labels, make_split, ID_COL
from creditfm.features import aggregate_features
from creditfm.baseline import train_xgb
os.makedirs("results", exist_ok=True)
"""),
md("## 1. Load the data"),
code("""
t0 = time.time()
statements = load_statements(find_file("train.parquet"))
labels = load_labels(find_file("train_labels.csv"))
y = attach_labels(statements, labels)
print(f"Statements: {len(statements):,} rows x {statements.shape[1]} columns")
print(f"Customers:  {len(y):,}")
print(f"Default rate: {y.mean():.3%}")
print(f"Memory: {statements.memory_usage(deep=True).sum() / 1e9:.2f} GB, loaded in {time.time() - t0:.0f}s")
"""),
md("## 2. How long are customer histories?\nThe transformer reads each customer's statements as a sequence, so the sequence length matters."),
code("""
seq_len = statements.groupby(ID_COL).size()
print(seq_len.describe().round(2))
print(f"Customers with all 13 statements: {(seq_len == 13).mean():.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
seq_len.value_counts().sort_index().plot.bar(ax=axes[0], color="#4C72B0")
axes[0].set(title="Statements per customer", xlabel="number of statements", ylabel="customers")
pd.Series(y.groupby(seq_len.loc[y.index]).mean()).plot.bar(ax=axes[1], color="#DD8452")
axes[1].set(title="Default rate by history length", xlabel="number of statements", ylabel="default rate")
plt.tight_layout(); plt.savefig("results/history_length.png", dpi=120); plt.show()
"""),
md("## 3. Missing values\nMany features are often empty. The transformer will need to handle this, so we note how common it is."),
code("""
missing = statements.drop(columns=[ID_COL, "S_2"]).isna().mean().sort_values(ascending=False)
print(f"Features with >50% missing: {(missing > 0.5).sum()} of {len(missing)}")
print(missing.head(15).round(3).to_string())
"""),
md("## 4. Fixed split\nThe same customers are held out for testing in every experiment, so results are comparable. 70% train, 10% validation (only for early stopping), 20% test."),
code("""
split = make_split(y)
for k, v in split.items():
    print(f"{k:5s}: {len(v):7,} customers, default rate {y.loc[v].mean():.3%}")
"""),
md("## 5. Baseline: XGBoost on summary features\nFor each feature we take the latest value, mean, standard deviation, min, max and the change from the mean, over each customer's history."),
code("""
t0 = time.time()
X = aggregate_features(statements).loc[y.index]
print(f"Feature table: {X.shape[0]:,} customers x {X.shape[1]:,} features ({time.time() - t0:.0f}s)")
del statements  # free memory before training
"""),
code("""
t0 = time.time()
model, results = train_xgb(X, y, split, device="cuda")
results["train_minutes"] = round((time.time() - t0) / 60, 1)
print(json.dumps(results, indent=2))
with open("results/baseline_xgb.json", "w") as f:
    json.dump(results, f, indent=2)
"""),
md("## 6. What the baseline relies on"),
code("""
imp = pd.Series(model.get_score(importance_type="gain")).sort_values(ascending=False).head(20)
imp[::-1].plot.barh(figsize=(7, 6), color="#4C72B0", title="Top 20 features by gain")
plt.tight_layout(); plt.savefig("results/baseline_importance.png", dpi=120); plt.show()
"""),
md("""
## Done
Send these back to Claude:
- the printed numbers from sections 1, 2 and 4,
- the JSON results from section 5,
- any errors.

Next notebook: pretraining the transformer on the statement sequences.
"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/01_explore_and_baseline.ipynb")
print("wrote notebooks/01_explore_and_baseline.ipynb")


# ---------------------------------------------------------------- notebook 02
cells2 = [
md("""
# 02 · Pretrain a transformer on statement sequences, then test its embeddings

**Question:** do customer embeddings learned *without labels* improve default prediction when added to the XGBoost baseline?

Steps:
1. Turn each customer's monthly statements into a 13-step sequence.
2. **Pretrain** a small transformer to reconstruct hidden values (masked feature modelling). It never sees default labels and only sees training customers.
3. Extract one embedding per customer.
4. Compare on the same test customers as notebook 01:
   - XGBoost on hand-crafted features (baseline),
   - XGBoost on embeddings only,
   - XGBoost on hand-crafted features + embeddings.

**Settings:** Accelerator GPU T4 x2, Internet on. Same two inputs as notebook 01. Expected run time: about 35–45 minutes.
"""),
code("""
!rm -rf credit-sequence-fm && git clone -q https://github.com/leharrathore25/credit-sequence-fm
import sys; sys.path.insert(0, "credit-sequence-fm/src")

import json, os, time, gc
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from creditfm.data import find_file, load_statements, load_labels, attach_labels, make_split
from creditfm.features import aggregate_features
from creditfm.sequences import SequencePreprocessor
from creditfm.model import ModelConfig, PretrainConfig, pretrain, extract_embeddings
from creditfm.baseline import train_xgb
os.makedirs("results", exist_ok=True)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
"""),
md("## 1. Data, labels and the fixed split (identical to notebook 01)"),
code("""
statements = load_statements(find_file("train.parquet"))
y = attach_labels(statements, load_labels(find_file("train_labels.csv")))
split = make_split(y)
print({k: len(v) for k, v in split.items()})
"""),
md("## 2. Hand-crafted features for the baseline"),
code("""
t0 = time.time()
X_hand = aggregate_features(statements).loc[y.index]
print(f"{X_hand.shape[1]:,} hand-crafted features ({time.time() - t0:.0f}s)")
"""),
md("## 3. Sequences\n\nPreprocessing statistics (clipping, scaling, category codes) are fitted on **training customers only**."),
code("""
t0 = time.time()
prep = SequencePreprocessor().fit(statements, split["train"])
arrays = prep.transform(statements)
arrays["cat_cards"] = prep.cat_cardinalities
del statements; gc.collect()

assert np.array_equal(arrays["ids"], y.index.values), "customer order mismatch"
idx = {k: np.searchsorted(arrays["ids"], v) for k, v in split.items()}
print(f"num {arrays['num'].shape}, cat {arrays['cat'].shape} ({time.time() - t0:.0f}s)")
print(f"{len(prep.num_cols)} numeric + {len(prep.cat_cols)} categorical features per month")
print(f"Real months: {arrays['valid'].mean():.1%} of slots; missing values: {arrays['miss'][arrays['valid']].mean():.1%}")
"""),
md("## 4. Pretraining (no labels)\n\nThe model hides ~15% of observed values and ~15% of whole months, and learns to reconstruct them."),
code("""
model_cfg = ModelConfig(d_model=128, n_layers=4, n_heads=4, d_ff=256, dropout=0.1)
pre_cfg = PretrainConfig(epochs=10, batch_size=512, lr=1e-3, p_cell=0.15, p_step=0.15)
print(model_cfg); print(pre_cfg)

model, history = pretrain(arrays, idx["train"], idx["val"], model_cfg, pre_cfg)
pd.DataFrame(history).to_csv("results/pretrain_history.csv", index=False)
torch.save({"state_dict": model.state_dict(), "config": model.config}, "results/encoder.pt")
"""),
code("""
h = pd.DataFrame(history)
ax = h.plot(x="epoch", y=["train_loss", "val_loss"], marker="o", figsize=(6, 3.5), title="Pretraining loss")
ax.set_ylabel("reconstruction loss"); plt.tight_layout(); plt.savefig("results/pretrain_loss.png", dpi=120); plt.show()
h
"""),
md("## 5. Customer embeddings\n\nNothing is hidden here: the model reads each full history and returns a 256-number summary."),
code("""
t0 = time.time()
emb = extract_embeddings(model, arrays)
X_emb = pd.DataFrame(emb, index=y.index, columns=[f"emb_{i}" for i in range(emb.shape[1])])
print(f"Embeddings: {X_emb.shape} ({time.time() - t0:.0f}s)")
np.save("results/embeddings.npy", emb.astype(np.float16))
del model, arrays; gc.collect(); torch.cuda.empty_cache()
"""),
md("## 6. The comparison\n\nSame XGBoost settings, same train / validation / test customers. Only the input features change."),
code("""
experiments = {
    "hand-crafted (baseline)": X_hand,
    "embeddings only": X_emb,
    "hand-crafted + embeddings": pd.concat([X_hand, X_emb], axis=1),
}
results = {}
for name, X in experiments.items():
    print(f"\\n=== {name}: {X.shape[1]:,} features ===")
    t0 = time.time()
    _, r = train_xgb(X, y, split, device="cuda")
    r["train_minutes"] = round((time.time() - t0) / 60, 1)
    results[name] = r
    print(r)

table = pd.DataFrame(results).T[["amex", "auc", "avg_precision", "n_features", "best_iteration"]]
table.to_csv("results/comparison.csv")
with open("results/comparison.json", "w") as f:
    json.dump(results, f, indent=2)
table
"""),
code("""
base = table.loc["hand-crafted (baseline)"]
for name in table.index[1:]:
    d = table.loc[name] - base
    print(f"{name:28s} AmEx {d['amex']:+.4f}  AUC {d['auc']:+.4f}  AP {d['avg_precision']:+.4f}  vs baseline")

ax = table["amex"].plot.barh(figsize=(7, 2.8), color=["#999999", "#4C72B0", "#DD8452"])
ax.set_xlim(table["amex"].min() - 0.01, table["amex"].max() + 0.005)
ax.set_xlabel("AmEx metric (higher is better)"); ax.invert_yaxis()
plt.tight_layout(); plt.savefig("results/comparison.png", dpi=120); plt.show()
"""),
md("""
## Done
Send Claude the pretraining table (section 4), the comparison table and the differences printed above.

Next: notebook 03 checks *why*: an untrained transformer as a control, less labelled data, and short vs long histories.
"""),
]
nb2 = nbf.v4.new_notebook(); nb2.cells = cells2; nb2.metadata = nb.metadata
nbf.write(nb2, "notebooks/02_pretrain_and_compare.ipynb")
print("wrote notebooks/02_pretrain_and_compare.ipynb")


# ---------------------------------------------------------------- notebook 03
cells3 = [
md("""
# 03 · When do the pretrained embeddings help?

Notebook 02 found that adding embeddings to the baseline barely changed the score (+0.0002 AmEx) when all labels are available. This notebook tests four things:

1. **Fewer labels.** Keep only 1%, 5% or 25% of labelled customers (for training and early stopping). Pretraining never used labels, so this is where it should matter most. 1% and 5% are repeated with 3 different samples.
2. **Untrained control.** The same transformer with random weights. If the pretrained embeddings beat these, the pretraining itself is doing the work.
3. **Short histories.** Results split by how many months of statements a customer has.
4. **Error ranges.** Paired bootstrap 95% intervals on the test set for the key differences.

The test set (91,783 customers) is always complete and identical to notebooks 01 and 02.

**Settings:** Accelerator GPU T4 x2, Internet on. Same two inputs. Run with **Save Version → Save & Run All** so it finishes on Kaggle's servers. Expected run time: about 60 minutes.
"""),
code("""
!rm -rf credit-sequence-fm && git clone -q https://github.com/leharrathore25/credit-sequence-fm
import sys; sys.path.insert(0, "credit-sequence-fm/src")

import json, os, time, gc
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from creditfm.data import find_file, load_statements, load_labels, attach_labels, make_split
from creditfm.features import aggregate_features
from creditfm.sequences import SequencePreprocessor
from creditfm.model import ModelConfig, PretrainConfig, pretrain, extract_embeddings
from creditfm.ablations import (scarce_split, fit_predict, random_encoder,
                                paired_bootstrap, by_history_length)
os.makedirs("results", exist_ok=True)
T0 = time.time()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
"""),
md("## 1. Data, features and sequences (same as notebook 02)"),
code("""
statements = load_statements(find_file("train.parquet"))
y = attach_labels(statements, load_labels(find_file("train_labels.csv")))
split = make_split(y)
X_hand = aggregate_features(statements).loc[y.index]
n_statements = X_hand["n_statements"]

prep = SequencePreprocessor().fit(statements, split["train"])
arrays = prep.transform(statements)
arrays["cat_cards"] = prep.cat_cardinalities
del statements; gc.collect()
assert np.array_equal(arrays["ids"], y.index.values)
idx = {k: np.searchsorted(arrays["ids"], v) for k, v in split.items()}
print({k: len(v) for k, v in split.items()}, X_hand.shape, f"{(time.time() - T0) / 60:.1f} min")
"""),
md("## 2. Pretrained and untrained embeddings\n\nPretraining uses the same settings and seed as notebook 02. The untrained encoder has the same architecture and random weights."),
code("""
model_cfg = ModelConfig(d_model=128, n_layers=4, n_heads=4, d_ff=256, dropout=0.1)
pre_cfg = PretrainConfig(epochs=10, batch_size=512, lr=1e-3, p_cell=0.15, p_step=0.15)
model, history = pretrain(arrays, idx["train"], idx["val"], model_cfg, pre_cfg, log_every=10_000)
torch.save({"state_dict": model.state_dict(), "config": model.config}, "results/encoder.pt")

cols = [f"emb_{i}" for i in range(2 * model_cfg.d_model)]
X_pre = pd.DataFrame(extract_embeddings(model, arrays), index=y.index, columns=cols)
X_rand = pd.DataFrame(extract_embeddings(random_encoder(arrays, model_cfg), arrays),
                      index=y.index, columns=[c.replace("emb", "rnd") for c in cols])
del model, arrays; gc.collect(); torch.cuda.empty_cache()
print(f"done ({(time.time() - T0) / 60:.1f} min)")
"""),
md("## 3. Label scarcity, with the untrained control\n\nFive feature sets, four label fractions. The same XGBoost recipe as before; only the inputs and the number of labelled customers change."),
code("""
feature_sets = {
    "hand-crafted": X_hand,
    "pretrained emb": X_pre,
    "hand + pretrained": pd.concat([X_hand, X_pre], axis=1),
    "random emb": X_rand,
    "hand + random": pd.concat([X_hand, X_rand], axis=1),
}
plan = [(0.01, [0, 1, 2]), (0.05, [0, 1, 2]), (0.25, [0]), (1.0, [0])]
rows, preds = [], {}
for frac, seeds in plan:
    for seed in seeds:
        s = scarce_split(split, y, frac, seed)
        for name, X in feature_sets.items():
            t0 = time.time()
            p, r = fit_predict(X, y, s, device="cuda")
            preds[(name, frac, seed)] = p
            rows.append({"features": name, "label_frac": frac, "seed": seed, **r,
                         "seconds": round(time.time() - t0)})
            print(f"{frac:>5.0%} seed {seed} | {name:18s} | AmEx {r['amex']:.4f} AUC {r['auc']:.4f} "
                  f"| n_train {r['n_train']:,} | {rows[-1]['seconds']}s")
        pd.DataFrame(rows).to_csv("results/label_scarcity_runs.csv", index=False)
runs = pd.DataFrame(rows)
print(f"done ({(time.time() - T0) / 60:.1f} min)")
"""),
code("""
summary = (runs.groupby(["label_frac", "features"])[["amex", "auc", "avg_precision"]]
               .agg(["mean", "std"]).round(4))
summary.to_csv("results/label_scarcity_summary.csv")
amex = runs.groupby(["label_frac", "features"])["amex"].mean().unstack()[list(feature_sets)]
print(amex.round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 4))
for name in feature_sets:
    ax.plot(amex.index, amex[name], marker="o", label=name)
ax.set_xscale("log"); ax.set_xticks(amex.index); ax.set_xticklabels([f"{f:.0%}" for f in amex.index])
ax.set_xlabel("share of labelled customers used"); ax.set_ylabel("AmEx metric (test)")
ax.set_title("Score vs number of labels"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("results/label_scarcity.png", dpi=120); plt.show()
"""),
md("## 4. Error ranges (paired bootstrap, 1,000 resamples of the test set)\n\nEach line: the change in AmEx score from model A to model B, with a 95% interval. An interval that includes 0 means the difference could be chance."),
code("""
y_test = y.loc[split["test"]].values
comparisons = [("hand-crafted", "hand + pretrained"), ("hand-crafted", "hand + random"),
               ("hand + random", "hand + pretrained"), ("random emb", "pretrained emb")]
boot = []
for frac, seeds in plan:
    for a, b in comparisons:
        seed = seeds[0]
        r = paired_bootstrap(y_test, preds[(a, frac, seed)], preds[(b, frac, seed)], n_boot=1000)
        boot.append({"label_frac": frac, "A": a, "B": b, **r})
        print(f"{frac:>5.0%} | {a:16s} -> {b:18s} | {r['diff']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
boot = pd.DataFrame(boot); boot.to_csv("results/bootstrap.csv", index=False)
print(f"done ({(time.time() - T0) / 60:.1f} min)")
"""),
md("## 5. Short vs long histories\n\nTest customers grouped by number of monthly statements, for all labels and for 5% of labels."),
code("""
n_test = n_statements.loc[split["test"]].values
hist = []
for frac in (1.0, 0.05):
    t = by_history_length(y_test, {k: preds[(k, frac, 0)] for k in
                                   ["hand-crafted", "hand + pretrained", "pretrained emb"]}, n_test)
    t.insert(0, "label_frac", frac); hist.append(t)
hist = pd.concat(hist); hist.to_csv("results/by_history_length.csv", index=False)
print(hist.pivot_table(index=["label_frac", "months", "customers"], columns="model", values="amex").round(4).to_string())
"""),
code("""
out = {
    "label_scarcity_amex_mean": {f"{f:.0%}": amex.loc[f].round(5).to_dict() for f in amex.index},
    "label_scarcity_amex_std": runs.groupby(["label_frac", "features"])["amex"].std().round(5)
                                   .unstack().rename(index=lambda f: f"{f:.0%}").to_dict("index"),
    "bootstrap": boot.to_dict("records"),
    "by_history_length": hist.to_dict("records"),
    "pretrain_final_val_loss": round(history[-1]["val_loss"], 4),
    "total_minutes": round((time.time() - T0) / 60, 1),
}
with open("results/ablations.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
print(json.dumps(out["label_scarcity_amex_mean"], indent=1))
print("total minutes:", out["total_minutes"])
"""),
md("""
## Done
All tables are saved in `results/` (CSV + `ablations.json`) and appear in this version's Output tab.
"""),
]
nb3 = nbf.v4.new_notebook(); nb3.cells = cells3; nb3.metadata = nb.metadata
nbf.write(nb3, "notebooks/03_ablations.ipynb")
print("wrote notebooks/03_ablations.ipynb")


# ---------------------------------------------------------------- notebook 04
cells4 = [
md("""
# 04 · Fine-tuning the transformer on default labels

Notebooks 02–03 used the pretrained transformer only as a frozen feature extractor, and its embeddings added nothing to the hand-crafted XGBoost baseline. Here the **whole transformer is trained on the default label** (fine-tuning), with a small classification head on its customer embedding.

Compared on the same test customers, at 1%, 5% and 100% of labels:
- **XGBoost** on hand-crafted features (baseline),
- **Fine-tuned transformer, pretrained first** (self-supervised, as in notebook 02),
- **Same transformer trained from random weights** (no pretraining), to measure what pretraining adds,
- **Blend**: rank-average of XGBoost and the fine-tuned transformer, weight chosen on validation customers only.

1% and 5% are repeated with 3 label samples. Paired bootstrap 95% intervals for the key differences.

**Settings:** GPU T4 x2, Internet on, same two inputs. Run with **Save Version → Save & Run All**. Expected run time: about 45–60 minutes.
"""),
code("""
!rm -rf credit-sequence-fm && git clone -q https://github.com/leharrathore25/credit-sequence-fm
import sys; sys.path.insert(0, "credit-sequence-fm/src")

import json, os, time, gc, pickle
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from creditfm.data import find_file, load_statements, load_labels, attach_labels, make_split
from creditfm.features import aggregate_features
from creditfm.sequences import SequencePreprocessor
from creditfm.model import ModelConfig, PretrainConfig, pretrain
from creditfm.metrics import evaluate
from creditfm.ablations import scarce_split, fit_predict, random_encoder, paired_bootstrap, by_history_length
from creditfm.finetune import FinetuneConfig, finetune, predict, fit_blend, blend
os.makedirs("results", exist_ok=True)
T0 = time.time()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
"""),
md("## 1. Data, features and sequences (same as notebooks 02–03)"),
code("""
statements = load_statements(find_file("train.parquet"))
y = attach_labels(statements, load_labels(find_file("train_labels.csv")))
split = make_split(y)
X_hand = aggregate_features(statements).loc[y.index]
n_statements = X_hand["n_statements"]

prep = SequencePreprocessor().fit(statements, split["train"])
arrays = prep.transform(statements)
arrays["cat_cards"] = prep.cat_cardinalities
del statements; gc.collect()
assert np.array_equal(arrays["ids"], y.index.values)
labels = y.values
pos = lambda ids: np.searchsorted(arrays["ids"], ids)
with open("results/preprocessor.pkl", "wb") as f:
    pickle.dump(prep, f)
print(X_hand.shape, f"{(time.time() - T0) / 60:.1f} min")
"""),
md("## 2. Self-supervised pretraining (same settings and seed as notebook 02)"),
code("""
model_cfg = ModelConfig(d_model=128, n_layers=4, n_heads=4, d_ff=256, dropout=0.1)
pre_cfg = PretrainConfig(epochs=10, batch_size=512, lr=1e-3, p_cell=0.15, p_step=0.15)
encoder, history = pretrain(arrays, pos(split["train"]), pos(split["val"]), model_cfg, pre_cfg, log_every=10_000)
encoder = encoder.cpu()
scratch = random_encoder(arrays, model_cfg, device="cpu")
torch.save({"state_dict": encoder.state_dict(), "config": encoder.config}, "results/encoder_pretrained.pt")
print(f"done ({(time.time() - T0) / 60:.1f} min)")
"""),
md("## 3. XGBoost vs fine-tuned transformer (pretrained vs from scratch) vs blend"),
code("""
ft_cfg = FinetuneConfig(max_epochs=10, batch_size=512, lr_encoder=2e-4, lr_head=1e-3, patience=3)
plan = [(0.01, [0, 1, 2]), (0.05, [0, 1, 2]), (1.0, [0])]
y_test = y.loc[split["test"]].values
rows, preds, curves = [], {}, {}

def record(name, frac, seed, p, extra=None):
    r = evaluate(y_test, p)
    rows.append({"model": name, "label_frac": frac, "seed": seed, **r, **(extra or {})})
    preds[(name, frac, seed)] = p
    print(f"{frac:>5.0%} seed {seed} | {name:26s} | AmEx {r['amex']:.4f}  AUC {r['auc']:.4f}  AP {r['avg_precision']:.4f}")

for frac, seeds in plan:
    for seed in seeds:
        s = scarce_split(split, y, frac, seed)
        y_val = y.loc[s["val"]].values
        t0 = time.time()
        p_xgb, _, v_xgb = fit_predict(X_hand, y, s, device="cuda", return_val=True)
        record("XGBoost (hand-crafted)", frac, seed, p_xgb, {"seconds": round(time.time() - t0)})

        ft = {}
        for name, enc in [("Transformer, pretrained", encoder), ("Transformer, from scratch", scratch)]:
            t0 = time.time()
            print(f"  fine-tuning: {name} ({len(s['train']):,} labelled customers)")
            m, hist = finetune(enc, arrays, labels, pos(s["train"]), pos(s["val"]),
                               ft_cfg.__class__(**{**ft_cfg.__dict__, "seed": 42 + seed}), verbose=(frac == 1.0))
            curves[(name, frac, seed)] = hist
            p, v = predict(m, arrays, pos(split["test"])), predict(m, arrays, pos(s["val"]))
            ft[name] = (p, v)
            record(name, frac, seed, p, {"epochs": len(hist), "seconds": round(time.time() - t0)})
            if frac == 1.0 and name == "Transformer, pretrained":
                torch.save({"state_dict": m.state_dict(), "config": encoder.config}, "results/classifier_finetuned.pt")
            del m; torch.cuda.empty_cache()

        w = fit_blend(y_val, v_xgb, ft["Transformer, pretrained"][1])
        record("Blend: XGBoost + pretrained", frac, seed, blend(p_xgb, ft["Transformer, pretrained"][0], w),
               {"blend_weight": w})
        pd.DataFrame(rows).to_csv("results/finetune_runs.csv", index=False)

runs = pd.DataFrame(rows)
order = ["XGBoost (hand-crafted)", "Transformer, from scratch", "Transformer, pretrained", "Blend: XGBoost + pretrained"]
table = runs.groupby(["label_frac", "model"])["amex"].mean().unstack()[order]
print(table.round(4).to_string())
print(f"done ({(time.time() - T0) / 60:.1f} min)")
"""),
code("""
fig, ax = plt.subplots(figsize=(7, 4))
for name in order:
    ax.plot(table.index, table[name], marker="o", label=name)
ax.set_xscale("log"); ax.set_xticks(table.index); ax.set_xticklabels([f"{f:.0%}" for f in table.index])
ax.set_xlabel("share of labelled customers used"); ax.set_ylabel("AmEx metric (test)")
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.savefig("results/finetune.png", dpi=120); plt.show()
h = pd.DataFrame(curves[("Transformer, pretrained", 1.0, 0)])
print("Fine-tuning curve, all labels (pretrained):"); print(h.to_string(index=False))
"""),
md("## 4. Error ranges (paired bootstrap, 1,000 resamples of the test set)"),
code("""
comparisons = [("XGBoost (hand-crafted)", "Transformer, pretrained"),
               ("Transformer, from scratch", "Transformer, pretrained"),
               ("XGBoost (hand-crafted)", "Blend: XGBoost + pretrained")]
boot = []
for frac, _ in plan:
    for a, b in comparisons:
        r = paired_bootstrap(y_test, preds[(a, frac, 0)], preds[(b, frac, 0)], n_boot=1000)
        boot.append({"label_frac": frac, "A": a, "B": b, **r})
        print(f"{frac:>5.0%} | {a:26s} -> {b:28s} | {r['diff']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
boot = pd.DataFrame(boot); boot.to_csv("results/finetune_bootstrap.csv", index=False)
print(f"done ({(time.time() - T0) / 60:.1f} min)")
"""),
md("## 5. Short vs long histories (all labels)"),
code("""
n_test = n_statements.loc[split["test"]].values
hist = by_history_length(y_test, {k: preds[(k, 1.0, 0)] for k in order}, n_test)
hist.to_csv("results/finetune_by_history_length.csv", index=False)
print(hist.pivot_table(index=["months", "customers"], columns="model", values="amex")[order].round(4).to_string())

np.savez_compressed("results/test_predictions.npz", customer_ID=np.asarray(split["test"]), y=y_test,
                    **{k.split(" ")[0].lower().strip(",:"): preds[(k, 1.0, 0)] for k in
                       ["XGBoost (hand-crafted)", "Transformer, pretrained", "Blend: XGBoost + pretrained"]})
"""),
code("""
out = {
    "amex_mean": {f"{f:.0%}": table.loc[f].round(5).to_dict() for f in table.index},
    "amex_std": runs.groupby(["label_frac", "model"])["amex"].std().round(5).unstack()
                    .rename(index=lambda f: f"{f:.0%}").to_dict("index"),
    "all_labels": runs[runs.label_frac == 1.0].drop(columns=["label_frac", "seed"]).to_dict("records"),
    "blend_weights": runs.dropna(subset=["blend_weight"])[["label_frac", "seed", "blend_weight"]].to_dict("records"),
    "bootstrap": boot.to_dict("records"),
    "by_history_length": hist.to_dict("records"),
    "finetune_curve_all_labels": curves[("Transformer, pretrained", 1.0, 0)],
    "total_minutes": round((time.time() - T0) / 60, 1),
}
with open("results/finetune.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
print(json.dumps(out["amex_mean"], indent=1)); print("total minutes:", out["total_minutes"])
"""),
md("## Done\nTables, predictions and the fine-tuned model are saved in `results/` (this version's Output tab)."),
]
nb4 = nbf.v4.new_notebook(); nb4.cells = cells4; nb4.metadata = nb.metadata
nbf.write(nb4, "notebooks/04_finetune.ipynb")
print("wrote notebooks/04_finetune.ipynb")
