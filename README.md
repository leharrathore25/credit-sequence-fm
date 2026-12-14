# credit-sequence-fm

**Can a small transformer, pretrained without labels on customers' monthly credit card statements, improve credit default prediction over hand-crafted features?**

Banks are moving from hand-built features to *transaction foundation models*: transformers pretrained with self-supervised learning on customers' financial histories, whose learned embeddings are reused across tasks. Examples include Nubank's [nuFormer](https://arxiv.org/abs/2507.23267) and Revolut's [PRAGMA](https://arxiv.org/abs/2604.08649). Both report that adding learned embeddings to a strong tabular model helps.

This project tests that idea at small scale on public data, and asks where it helps and where it doesn't.

**Interactive demo:** [leharrathore25.github.io/credit-sequence-fm](https://leharrathore25.github.io/credit-sequence-fm/): pick a test customer and see each model's risk score and how the transformer's estimate moves month by month.

> **Short answer.** Self-supervised pretraining clearly works: a fine-tuned pretrained transformer beats the same model trained from scratch at every label budget (+0.029 AmEx with 1% of labels, +0.006 with all). On its own it doesn't beat a well-built XGBoost baseline on this data. Combined with XGBoost it gives the best model at 5% of labels (+0.003, consistent across 3 samples) and with all labels (+0.0013, within noise), with the largest gain for customers with short histories.

## Results

### Fine-tuning (step 5, notebook 04)

The transformer is first pretrained without labels, then the whole model is trained on the default label. It's compared with the same transformer trained from scratch, with the XGBoost baseline, and with a blend of XGBoost and the fine-tuned transformer (rank average, weight chosen on validation customers only, never on test).

![Fine-tuning results](reports/finetune.png)

| Labelled customers used | XGBoost (baseline) | Transformer, from scratch | Transformer, pretrained + fine-tuned | Blend: XGBoost + transformer |
|---|---|---|---|---|
| 1% (3,213) | **0.7545** | 0.7053 | 0.7341 | 0.7435 |
| 5% (16,062) | 0.7731 | 0.7565 | 0.7700 | **0.7759** |
| 100% (321,238) | 0.7908 | 0.7805 | 0.7862 | **0.7921** |

AmEx metric on the test set; 1% and 5% are averages over 3 label samples. With all labels: AUC 0.9615 (XGBoost) / 0.9601 (pretrained transformer) / 0.9619 (blend); average precision 0.8987 / 0.8947 / 0.8996.

Paired bootstrap 95% intervals (1,000 resamples of the test set, first label sample):

| Labels | Comparison | Change in AmEx | 95% interval |
|---|---|---|---|
| 1% | from scratch → pretrained | +0.0449 | [+0.0403, +0.0493] |
| 5% | from scratch → pretrained | +0.0151 | [+0.0113, +0.0180] |
| 100% | from scratch → pretrained | +0.0057 | [+0.0029, +0.0083] |
| 5% | XGBoost → blend | +0.0044 | [+0.0022, +0.0062] |
| 100% | XGBoost → blend | +0.0013 | [-0.0009, +0.0032] |
| 1% | XGBoost → blend | -0.0095 | [-0.0135, -0.0058] |

**What this shows**

1. **Pretraining pays off, most when labels are scarce.** Averaged over label samples, pretraining adds +0.029 AmEx over training from scratch with 1% of labels, +0.014 with 5% and +0.006 with all labels. Every bootstrap interval is well above zero. Pretraining also makes training far more stable: from-scratch runs at 1% ranged from 0.689 to 0.728 across label samples, pretrained runs from 0.732 to 0.736.
2. **Fine-tuning beats frozen embeddings.** The fine-tuned transformer reaches 0.786 on its own, against 0.771 for XGBoost on frozen embeddings (notebooks 02–03). But it still trails XGBoost on hand-crafted features by about 0.005.
3. **The blend helps where the two models disagree.** At 5% of labels the blend beats XGBoost in all 3 label samples (+0.0044, +0.0017, +0.0024). With all labels it gives the best score overall (0.7921), but that gain is within noise. At 1% it hurts: with only ~460 validation customers, the blend weight can't be chosen reliably (it picked 0.65–1.0 on the weaker model).
4. **Short histories benefit most.** With all labels, the blend improves customers with 1–6 months of statements by +0.008 AmEx (0.652 → 0.661), against +0.003 for customers with the full 13 months. Where hand-crafted summaries have little to work with, the sequence model adds the most.

### Frozen embeddings (steps 3–4, notebooks 02–03)

Before fine-tuning, the pretrained transformer was used only as a frozen feature extractor: its 256-number customer embeddings were given to XGBoost.

![Score vs number of labels](reports/label_scarcity.png)

| Labelled customers used | Hand-crafted | Hand-crafted + pretrained emb. | Pretrained emb. only | Random emb. only | Hand-crafted + random emb. |
|---|---|---|---|---|---|
| 1% (3,213) | 0.7545 | 0.7538 | 0.7270 | 0.5771 | 0.7548 |
| 5% (16,062) | 0.7731 | 0.7730 | 0.7507 | 0.6521 | 0.7731 |
| 25% (80,310) | 0.7842 | 0.7839 | 0.7605 | 0.7052 | 0.7832 |
| 100% (321,238) | 0.7908 | 0.7903 | 0.7706 | 0.7232 | 0.7907 |

- **The embeddings carry real signal.** Pretrained embeddings beat embeddings from an untrained transformer by +0.047 (all labels) to +0.141 (1% of labels), intervals far from zero.
- **But adding them to the hand-crafted features changes nothing.** Every interval for the change includes zero, except at 1% of labels, where it's slightly worse (-0.0025, [-0.0053, -0.0002]); random embeddings added to the hand-crafted features do no better or worse. Results by history length show the same.

All numbers are in [`reports/ablations_runs.json`](reports/ablations_runs.json) and [`reports/finetune_runs.json`](reports/finetune_runs.json).

### Why, and what it means

The hand-crafted features (last, mean, std, min, max and trend of every variable over the 13 months) already summarise these short, fixed-length monthly sequences very well, and the AmEx competition's top solutions were built on this kind of feature. A frozen transformer learns mostly the same information. Fine-tuning lets the transformer learn what matters for default specifically, and its mistakes differ enough from XGBoost's that combining them helps a little, mostly for customers with short histories, where summaries have least to work with. Published transaction foundation models (nuFormer, PRAGMA) work on raw, individual transactions, thousands of events per customer, where summaries lose much more; **on 13 pre-aggregated monthly statements, pretraining's main benefit is making a neural model data-efficient, not replacing feature engineering.**

Limits: one model size (643k parameters), one pretraining objective, a single run with all labels (bootstrap intervals cover test-set noise, not training randomness), and the unlabelled Kaggle test customers were not added to pretraining.

### Setup details

Pretraining: 4-layer transformer, 643k parameters, 10 epochs over 321k training customers in about 4 minutes on a T4 GPU; held-out reconstruction loss fell from 0.392 to 0.220. Fine-tuning: the same encoder plus a small classification head, encoder learning rate 2e-4, head 1e-3, early stopping on validation AmEx (best epoch 5 of 8 with all labels).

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
| 5 | Fine-tune the encoder on default labels; from-scratch control; blend with XGBoost | Done |
| 6 | Interactive demo: [`docs/index.html`](docs/index.html), built by `scripts/build_demo.py` from `demo/demo_data.json` (model outputs only) | Done |
| Ideas | Add the ~925k unlabelled Kaggle test customers to pretraining; larger encoder | — |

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
  finetune.py    supervised fine-tuning, classification head, validation-chosen blend with XGBoost
notebooks/       Kaggle notebooks, one per step (built by scripts/build_notebooks.py)
tests/           tests on synthetic data shaped like the real table
reports/         result numbers and charts from notebooks 03 and 04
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
