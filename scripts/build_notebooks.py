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
