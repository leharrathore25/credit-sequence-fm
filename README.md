# credit-sequence-fm

**Can a small transformer, pretrained without labels on customers' monthly credit card statements, improve credit default prediction over hand-crafted features?**

Banks are moving from hand-built features to *transaction foundation models*: transformers pretrained with self-supervised learning on customers' financial histories, whose learned embeddings are reused across tasks. Examples include Nubank's [nuFormer](https://arxiv.org/abs/2507.23267) and Revolut's [PRAGMA](https://arxiv.org/abs/2604.08649). Both report that adding learned embeddings to a strong tabular model helps.

This project tests that idea at small scale on public data, and asks where it helps and where it doesn't.

> **Status:** in progress. Step 1 (data exploration and baseline) is done. Results are added here as each step finishes.

## Results so far

Test set: 91,783 customers (20%), the same for every model.

| Model | AmEx metric | ROC AUC | Avg. precision |
|---|---|---|---|
| XGBoost on 1,085 hand-crafted summary features (baseline) | 0.7908 | 0.9615 | 0.8987 |
| XGBoost + transformer embeddings | coming in step 3 | | |

What step 1 showed about the data:
- 458,913 customers and 5,531,451 statements; 25.9% of customers defaulted.
- 84% of customers have the full 13 months of history (mean 12.05).
- Customers with short histories default far more often (roughly 35–45%) than those with 13 months (about 23%), so history length itself carries signal.
- 17 of 188 features are more than half missing, some over 99%, which the sequence model will need to handle.

## Plan

| Step | What | Status |
|---|---|---|
| 1 | Explore the data; train the baseline: XGBoost on hand-crafted summary features | Done |
| 2 | Pretrain a small transformer on statement sequences with masked-feature modelling (no labels) | Running |
| 3 | Extract customer embeddings; compare XGBoost vs. XGBoost + embeddings on the same test customers | Running |
| 4 | Ablations: less labelled data, shorter histories, pretraining vs. none | Planned |
| 5 | Write-up of results and failure cases | Planned |

## Data

[American Express – Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction) (Kaggle): about 459,000 customers, up to 13 monthly statements each, 188 anonymised features covering delinquency, spend, payments, balance and risk. The label is whether the customer defaulted within 18 months of their latest statement.

Experiments read the compressed [parquet version by raddar](https://www.kaggle.com/datasets/raddar/amex-data-integer-dtypes-parquet-format). The data is not included in this repository; accept the competition rules on Kaggle to use it.

## Evaluation

All models are compared on the **same fixed test set** of 20% of customers (`creditfm.data.make_split`, seed 42), using:
- the competition's AmEx metric (average of normalised Gini and default capture in the riskiest 4%),
- ROC AUC,
- average precision.

## Repository layout

```
src/creditfm/
  data.py        loading, label matching, fixed train/val/test split
  features.py    hand-crafted per-customer features (the baseline's input)
  baseline.py    XGBoost training and evaluation
  metrics.py     AmEx metric, AUC, average precision
  sequences.py   statements -> fixed 13-month sequences (scaling fitted on train only)
  model.py       transformer encoder, masked-feature pretraining, embedding extraction
notebooks/       Kaggle notebooks, one per step (built by scripts/build_notebooks.py)
tests/           tests on synthetic data shaped like the real table
```

## Running

The notebooks run on Kaggle (free GPU) with the two datasets above attached. Each one clones this repository and imports `creditfm`.

Locally:

```bash
pip install -e ".[dev]"
pytest
```

## Author

Lehar Rathore, Associate Programmer Analyst at Moody's Analytics (CreditLens credit scorecards).
