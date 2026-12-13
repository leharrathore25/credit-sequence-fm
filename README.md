# credit-sequence-fm

**Can a small transformer, pretrained without labels on customers' monthly credit card statements, improve credit default prediction over hand-crafted features?**

Banks are moving from hand-built features to *transaction foundation models*: transformers pretrained with self-supervised learning on customers' financial histories, whose learned embeddings are reused across tasks. Examples include Nubank's [nuFormer](https://arxiv.org/abs/2507.23267) and Revolut's [PRAGMA](https://arxiv.org/abs/2604.08649). Both report that adding learned embeddings to a strong tabular model helps.

This project tests that idea at small scale on public data, and asks where it helps and where it doesn't.

> **Status:** experiments done (steps 1–4). **Short answer: pretraining works, but on this data it adds nothing to well-built hand-crafted features — not even with 1% of the labels.**

## Results

Test set: 91,783 customers (20%), identical for every model. Metric: the competition's AmEx metric (higher is better).

![Score vs number of labels](reports/label_scarcity.png)

| Labelled customers used | Hand-crafted | Hand-crafted + pretrained emb. | Pretrained emb. only | Random emb. only | Hand-crafted + random emb. |
|---|---|---|---|---|---|
| 1% (3,213) | 0.7545 | 0.7538 | 0.7270 | 0.5771 | 0.7548 |
| 5% (16,062) | 0.7731 | 0.7730 | 0.7507 | 0.6521 | 0.7731 |
| 25% (80,310) | 0.7842 | 0.7839 | 0.7605 | 0.7052 | 0.7832 |
| 100% (321,238) | 0.7908 | 0.7903 | 0.7706 | 0.7232 | 0.7907 |

1% and 5% are averages over 3 different label samples (spread between samples: about ±0.002). Validation labels for early stopping are cut by the same fraction; the test set is always complete. All numbers, including the bootstrap intervals and history-length breakdown, are in [`reports/ablations_runs.json`](reports/ablations_runs.json).

### What the experiments show

**1. The pretraining is real.** Embeddings from the pretrained transformer beat the same transformer with random weights at every label budget, by +0.047 AmEx with all labels and +0.141 with 1% (95% bootstrap intervals [+0.043, +0.052] and [+0.134, +0.148]). The gap grows as labels get scarcer, which is what self-supervised pretraining should do: the model learned useful structure from statements alone, without ever seeing who defaulted. On their own, the pretrained embeddings reach 97% of the baseline's score.

**2. But they add nothing on top of hand-crafted features.** Adding the embeddings to the 1,085 hand-crafted features never improved the score beyond chance at any label budget. Every 95% interval for the change includes zero (for example [-0.0031, +0.0014] with all labels), except at 1% of labels, where adding them made things slightly *worse* (-0.0025, [-0.0053, -0.0002]), likely because 256 extra features overfit when there are only ~3,000 labelled customers. Random embeddings added to the hand-crafted features do no better and no worse, which confirms that XGBoost simply ignores what it doesn't need.

**3. The expected "few labels" advantage did not appear.** The hypothesis was that embeddings would matter most when labels are scarce. The hand-crafted baseline loses 0.036 AmEx going from 100% to 1% of labels; the pretrained embeddings lose 0.044. So the embeddings are not more label-efficient here.

**4. Short histories: no difference either.** Customers with 1–6 months of statements are much harder to score (AmEx about 0.65 vs 0.82 for 13 months), but adding embeddings changes their score by at most ±0.003, in either direction.

### Why, and what it means

The hand-crafted features (last, mean, std, min, max and trend of every variable over the 13 months) already summarise these short, fixed-length, monthly sequences very well, and the AmEx competition's winning solutions were built on exactly this kind of feature. The transformer learns the same information rather than something new. Published transaction foundation models (nuFormer, PRAGMA) work on raw, individual transactions: thousands of events per customer with merchants, amounts and timing, where hand-crafted summaries lose much more. **Pretraining should pay off when the raw sequence holds information that simple summaries can't capture; 13 pre-aggregated monthly statements don't.**

Limits: one model size (643k parameters), one pretraining objective (masked features), embeddings used as frozen features rather than fine-tuned, and the unlabelled Kaggle test customers were not added to pretraining.

### Earlier results

Step 3, all labels, single run: hand-crafted 0.7908 / AUC 0.9615 / AP 0.8987; embeddings only 0.7698; hand-crafted + embeddings 0.7910 (re-running the full pipeline in step 4 gave 0.7903, within GPU run-to-run variation). Pretraining: 4-layer transformer, 643k parameters, 10 epochs over 321k training customers in about 4 minutes on a T4 GPU; held-out reconstruction loss fell from 0.392 to 0.220.

What step 1 showed about the data:
- 458,913 customers and 5,531,451 statements; 25.9% of customers defaulted.
- 84% of customers have the full 13 months of history (mean 12.05).
- Customers with short histories default far more often (roughly 35–45%) than those with 13 months (about 23%), so history length itself carries signal.
- 17 of 188 features are more than half missing, some over 99%.

## Plan

| Step | What | Status |
|---|---|---|
| 1 | Explore the data; train the baseline: XGBoost on hand-crafted summary features | Done |
| 2 | Pretrain a small transformer on statement sequences with masked-feature modelling (no labels) | Done |
| 3 | Extract customer embeddings; compare XGBoost vs. XGBoost + embeddings on the same test customers | Done |
| 4 | Ablations: less labelled data, shorter histories, pretrained vs. random weights, bootstrap intervals | Done |
| 5 | Write-up of results and failure cases | Done (above) |
| Next | Fine-tune the encoder end-to-end; add unlabelled test customers to pretraining | Ideas |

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
  ablations.py   label scarcity, random-weights control, history-length breakdown, paired bootstrap
notebooks/       Kaggle notebooks, one per step (built by scripts/build_notebooks.py)
tests/           tests on synthetic data shaped like the real table
reports/         result numbers and chart from notebook 03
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
