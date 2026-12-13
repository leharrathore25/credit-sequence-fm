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
