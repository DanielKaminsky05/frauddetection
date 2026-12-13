# Card fraud detection, built the way a bank would

An end-to-end card-fraud model on the IEEE-CIS dataset: a **PySpark** feature pipeline,
a **dbt** modelling layer with data tests, **XGBoost** vs. a logistic-regression baseline on a
**time-based split**, and evaluation in the terms a fraud team cares about: precision and
recall at a fixed review budget, dollars caught, bootstrapped confidence intervals, SHAP
explanations, drift and conformal triage bands. Every modelling decision was made on a
validation period; the test period was scored once.

## Results (test period, never used for any decision)

| Model | PR-AUC [95% CI] | ROC-AUC | Recall @ 1% alerts [95% CI] | Precision @ 1% | Fraud $ caught @ 1% |
|---|---|---|---|---|---|
| Logistic regression | 0.450 [0.432, 0.470] | 0.873 | 23.8% [22.8%, 24.8%] | 84.1% | 14.5% |
| XGBoost (no reweighting) | 0.567 | 0.915 | 24.4% | 86.4% | 15.7% |
| **XGBoost** | **0.578 [0.560, 0.597]** | **0.916** | **24.5% [23.7%, 25.5%]** | **86.8%** | **16.0%** |

XGBoost − LR PR-AUC, paired bootstrap 95% CI: **[0.116, 0.141]**.

| Decision rule (XGBoost, $5 per review) | Alert rate | Recall | Fraud $ caught | Saved vs. no model |
|---|---|---|---|---|
| Single cost-optimal threshold (fit on validation) | 20.0% | 84.6% | 86.8% | $305,081 |
| Flag if *p·amount > (1−p)·$5* | 13.2% | 71.7% | 86.4% | **$328,431** |

The amount-aware rule catches about the same fraud dollars with a third fewer alerts.

**How much to trust these numbers:**

| Check | Result |
|---|---|
| Validation → test | ROC-AUC 0.934 → 0.916, PR-AUC 0.652 → 0.578: the further from training, the more fraud patterns drift |
| Labels arriving 30 days late, as chargebacks do | validation ROC-AUC 0.935 → **0.914**, PR-AUC 0.651 → 0.541. This is the number to expect in production |
| Cards seen in training vs. new cards (validation) | ROC-AUC **0.981** vs. **0.890**: much of the strength is recognising known cards |
| Shuffled-label leakage test, 8 seeds | mean ROC-AUC 0.492 ± 0.030: no leak through features or split |

For reference, the Kaggle winners scored 0.946 ROC-AUC on the private leaderboard, using
transductive features (aggregates over every transaction, including future ones) and
averaging predictions across all of a card's transactions. Everything here is
point-in-time, as a real-time scorer has to be.

![Fraud dollars caught vs alert rate](reports/fraud_dollars_vs_alert_rate.png)

## Problem

Card fraud is rare (about 3.5% of transactions here) and costly in both directions. Missing a
fraud costs the transaction amount; a false alarm costs analyst time and annoys a good
customer. A fraud team can only review so many alerts, so the questions that matter are:

* If we review the **top 1%** of transactions, how much fraud (and how many fraud **dollars**) do we catch?
* Where should the threshold go once we put a price on each kind of mistake?
* Can we explain why a transaction was flagged, and will the model still work next month?

## Data

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Vesta): 590,540
card-not-present transactions over roughly six months, 3.5% fraud, with a transaction table
(amount, product, card, address, email domain, and anonymised C/D/M/V fields) and an identity
table (device, browser, network) for about 24% of transactions. Only Kaggle's labelled
`train_*` files are used; the test split below is carved out by time.

The data is not committed. To fetch it, accept the competition rules and authenticate the Kaggle CLI
(`kaggle auth login`, or a token in `~/.kaggle/`); `scripts/download_data.py` does the rest.

## Pipeline

```
 data/raw/*.csv
      │   spark/ingest.py      join transaction ⟕ identity on TransactionID → Parquet
      ▼
 data/interim/transactions.parquet
      │   spark/features.py    card ID + 74 point-in-time features (windows end 1s before "now")
      ▼
 data/processed/features.parquet
      │   dbt (duckdb)         stg_transactions → int_card_daily → fct_model_input (+ split)
      ▼                        28 data tests incl. "no test row earlier than train"
 warehouse.duckdb :: fct_model_input
      │   model/experiments.py feature-group ablations (validation only)  → model/feature_set.json
      │   model/tuning.py      Optuna, model zoo, leakage/drift checks    → model/xgb_params.json
      │   model/train.py       LR baseline, tuned XGBoost, isotonic calibration
      ▼
 artifacts/                    models + predictions
      │   model/evaluate.py    PR/ROC-AUC + CIs, top-1% budget, $ cost, SHAP, PSI, conformal, weekly
      ▼
 reports/                      charts, metrics.json, results.md      app/ → Streamlit explorer
```

![dbt lineage](docs/dbt_lineage.png)

### Card ID

IEEE-CIS has no card or account ID. Following the 1st-place Kaggle solution, a card is identified by

```
card_id = card1  +  addr1  +  floor(TransactionDT / 86400 − D1)
```

`card1` is a card-number fragment, `addr1` is the billing region, and `D1` is "days since the
card was first seen", so `day − D1` is constant for a given card: its start date. The key isn't
perfect (two cards can collide, and one card can split if `addr1` changes), but it's a much
better entity than `card1` alone, which is shared by thousands of cards.

### Features (Spark window functions, past-only)

Every window ends **one second before** the current transaction, so no feature can see the
transaction itself or anything after it. The Kaggle winners computed several of these over the
whole dataset; here they are rebuilt as expanding or trailing windows.

| Group | Features |
|---|---|
| Velocity | card transaction count and amount over the last 1h / 24h / 7d; device transaction count over 24h |
| Amount vs. own history | card's prior mean / std / max, **z-score** of this amount, ratio to mean, above-max flag, number of prior transactions |
| Recency | seconds since the card's previous transaction |
| Newness | first time this card used this device / purchaser email / recipient email; first time `card1` used this address; distinct devices and emails seen so far |
| Frequency encoding | share of the *previous 7 days'* transactions with the same card1, card_id, addr1, email domains, device. A global `value_counts()` would leak the test period, and an expanding all-history share converges over time into a disguised clock |
| D normalisation *(winners)* | `day − Dn` for 11 of the "days since X" columns, which turns them into fixed dates per card |
| Card aggregates *(winners)* | the card's past mean of C1–14, M-flags, `dist1`, normalised D4/D10/D15 |
| Device graph | cards seen so far on this device fingerprint, new cards on it in 7 days, cards per `card1`, the busiest device this card has touched |
| Time / amount | hour of day, day of week, log amount, cents (non-zero cents often means currency conversion) |

dbt adds per-card daily history (active days, dormancy gap, previous active day's spend).
The 339 anonymised V columns are reduced to 141 the winners' way: group them by missing-value
pattern, then keep one column per cluster of correlated columns (|r| > 0.75), using training data only.

### dbt layer

`dbt-duckdb` runs locally on the Spark Parquet, so no cloud account is needed.

* `stg_transactions` casts types and renames to snake_case (`card4` → `card_network`, M-flags → 0/1).
* `int_card_daily` holds per-card daily spend and fraud counts, plus prior-day history. Fraud counts are for monitoring only and never used as features, because chargeback labels arrive weeks late.
* `fct_model_input` is the training table: features plus card-daily history plus the **time-based split**.

The 28 tests cover `not_null`/`unique` on `transaction_id`, `accepted_values` on `is_fraud` and
`split`, non-negative amounts and velocities, uniqueness of `(card_id, day)`, and singular
tests that **no test row is earlier than any training row**, that validation sits strictly
between train and test, and that every split contains fraud.

## Modelling

**Time-based split:** first 70% of days → train (437,511 rows), next 15% → validation (74,487),
last 15% → test (78,542). A random split would put tomorrow's transactions in the training set.
With card-level features that is a leak: the model learns individual cards and fraud rings
rather than patterns, and the test score comes out inflated in a way no production model
would ever match.

Three levels of data, each with one job:

| Data | Used for |
|---|---|
| Last 10% of training days | early stopping (number of trees) and the Optuna search |
| Validation period | choosing feature groups and models, reweighting vs. not, isotonic calibration, the cost threshold, conformal bands |
| Test period | scored once, at the end |

* **Baseline:** logistic regression (signed-log transform, median imputation plus missing-value indicators, standardisation, `class_weight="balanced"`), with regularisation chosen on validation.
* **Main model:** XGBoost (`hist`, GPU) with Optuna-tuned parameters (`model/xgb_params.json`): depth 12, 27% of features per tree, L2 5.6, and fraud upweighted by √(#legit/#fraud). Trees are early-stopped on ROC-AUC on the last training days, then the model is refit on all of train.
* **Calibration:** isotonic regression fitted on the validation period, so scores can be read as probabilities and used in an expected-cost rule.

### What was tried (validation PR-AUC unless noted)

Each feature group was added to the same baseline with the same fixed XGBoost settings, then
the helpful groups were combined greedily, best first.

| Experiment | Valid PR-AUC | Δ vs. base | Kept |
|---|---|---|---|
| Base: Spark features + raw fields (99) | 0.593 | — | |
| + D normalisation (`day − Dn`) | 0.628 | +0.035 | ✅ |
| + identity fields id_01–11 | 0.606 | +0.013 | ✅ |
| + V columns, reduced 339 → 141 | 0.605 | +0.012 | ✅ |
| + all 339 V columns | 0.607 | +0.014 | (reduced set used) |
| + card aggregates | 0.603 | +0.010 | ✅ |
| + device graph | 0.601 | +0.008 | ✅ |
| **Combined (294 features)** | **0.646** | **+0.053** | ✅ |
| Combined − 41 "time-inconsistent" features (winners' check) | 0.641 | −0.005 | ❌ |
| Combined + 32-dim self-supervised GRU card-sequence embedding | 0.637 | −0.009 | ❌ |
| Combined, no class reweighting | 0.633 | −0.013 | ❌ |

Then, tuning for ROC-AUC on the combined set (`model/tuning.py`):

| Stage | Valid ROC-AUC | Valid PR-AUC | Outcome |
|---|---|---|---|
| XGBoost, hand-set params, early-stopped on ROC-AUC | 0.924 | 0.649 | reference |
| − 8 features that identify the period (adversarial AUC ≥ 0.75) | 0.920 | 0.626 | ❌ drift is real but the features still help |
| **XGBoost, Optuna (27 trials on the training slice)** | **0.935** | **0.651** | ✅ +0.011 ROC-AUC, bootstrap CI [+0.008, +0.013] |
| LightGBM (384 leaves) | 0.935 | 0.641 | matches XGBoost untuned, lower PR-AUC |
| CatBoost (GPU, untuned) | 0.912 | 0.589 | ❌ and made every blend worse |
| Rank-average XGBoost + LightGBM | 0.936 | 0.649 | ❌ +0.0016 ROC-AUC, lower PR-AUC, two models to run |
| Causal per-card score averaging (winners' trick, past-only) | 0.936 at weight 0 | — | ❌ hurt at every weight > 0 |

The single tuned XGBoost goes to production: the blend's gain is within the noise of picking
the best of 11 subsets on validation, it lowers PR-AUC, and SHAP stays exact for one model.

### Disproving it

* **Leakage:** with training labels shuffled, 8 seeds average 0.492 ROC-AUC on validation (± 0.030). A single shuffle can land at 0.39 or 0.56 by chance: a model trained on noise is still some arbitrary function of very predictive features, which is why the check needs several seeds.
* **Drift:** a classifier can tell the first 70% of training days from the last 30% with AUC 1.000. The most time-revealing features are `freq_p_emaildomain` (0.90 on its own) and the normalised D columns (0.75–0.86). Dropping them lowered validation scores, so they stay, and PSI monitoring watches them.
* **Memorisation:** 48% of validation transactions are on cards already in the training data, and the model is much better on those (ROC-AUC 0.981 vs. 0.890). Part of that is fair (the history is genuinely known at scoring time); part comes from Vesta labelling every later transaction of a defrauded card as fraud.
* **Label delay:** retraining without the last 30 days of labels, as at a real deployment, costs 0.02 ROC-AUC and 0.11 PR-AUC on validation.

## Evaluation

* **PR-AUC** is the headline metric. ROC-AUC is reported too, but with 96.5% negatives it mostly rewards ranking easy legitimate transactions: LightGBM had the best ROC-AUC and the worst PR-AUC.
* **Operating point:** precision, recall and fraud dollars caught when the top **1%** of transactions by score are sent for review.
* **Dollar view:** a missed fraud costs its amount and a false alarm costs **$5** of review time.
* **Uncertainty:** 1,000-sample bootstrap 95% CIs on test PR-AUC and recall at 1%, plus a paired bootstrap CI on the XGBoost-minus-LR difference.
* **Explainability:** TreeSHAP for global importance, plus waterfalls for a top-scored fraud, a typical caught fraud and a missed fraud.
* **Drift:** PSI of the top 10 SHAP features between the train and test periods (train-decile bins, missing values as their own bin), with 0.2 flagged.
* **Conformal triage:** split-conformal thresholds (calibrated on validation) give three bands with error guarantees: at most 5% of fraud auto-approved and at most 1% of legitimate transactions auto-declined.
* **Weekly monitoring:** PR-AUC and recall at 1% per week across validation and test.

### Findings

**Triage bands** (test): the guarantees held, at 5.0% of fraud auto-approved and 0.96% of legitimate transactions auto-declined.

| Band | Share of transactions | Fraud rate | Share of all fraud | Share of fraud $ |
|---|---|---|---|---|
| auto-approve | 52.8% | 0.33% | 5.0% | 3.7% |
| review | 44.4% | 3.55% | 44.7% | 49.9% |
| auto-decline | 2.7% | 65.6% | 50.3% | 46.4% |

Half of all transactions can be approved without review, and a 2.7% slice holds half the fraud.

**Weekly performance:** XGBoost stays above logistic regression in every week. PR-AUC is
highest right after training (0.70) and settles around 0.55–0.64 in the test weeks. Recall at
1% drops as the fraud rate rises in the last weeks, because the alert budget is fixed.

![Weekly PR-AUC](reports/weekly_pr_auc.png)

**What drives the score (SHAP):** `c13` (a Vesta count linked to the card), `d10_norm`
(a normalised card date), the amount, how common the billing region and email domain are,
the card-number fragment, and how many customers share it.

![SHAP importance](reports/shap_importance.png)

**Drift:** two of the top 10 features cross PSI 0.2: `freq_p_emaildomain` (2.05) and
`d10_norm` (1.26). Both are the time-revealing features found by the adversarial check. The
7-day window cut the email-domain PSI from 5.3 to 2.05, but domain shares themselves shift over
the six months. These two are what to watch in production.

![PSI drift](reports/psi_drift.png)

## Running it

```bash
# one-off, Windows native (installs JDK 17 if needed, winutils, venv)
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Linux/macOS: python -m venv .venv && .venv/bin/pip install -r requirements.txt (needs Java 17+)

bash run.sh all        # or: make all  (download → spark → dbt → train → evaluate)
bash run.sh app        # Streamlit explorer at http://localhost:8501

# research steps; their outputs (feature_set.json, xgb_params.json, reports/) are committed
bash run.sh experiments
bash run.sh tuning

# or fully containerised
make docker-all        # builds the image and runs the whole pipeline
make docker-app
```

Individual steps: `bash run.sh data | ingest | features | dbt | train | evaluate`.
`dbt docs serve --profiles-dir dbt_project` (from `dbt_project/`) shows the lineage graph.
XGBoost uses an NVIDIA GPU when one is present (`XGB_DEVICE=cpu` to force CPU).

| Step | Measured time (RTX 3070, 16 GB RAM) |
|---|---|
| Spark ingest + join | 108 s |
| Spark features | 430 s |
| train (LR + 2 XGBoost fits) | 23 min |

```
spark/          session.py, ingest.py, features.py
dbt_project/    models/{staging,intermediate,marts}, tests/, macros/
model/          experiments.py, tuning.py, sequence_model.py, train.py, evaluate.py, common.py
                feature_set.json, xgb_params.json  (chosen on validation / training data)
app/            streamlit_app.py
reports/        charts, metrics.json, results.md, experiments.md, tuning.md
scripts/        download_data.py, setup_windows.ps1
```

## Limitations

* **Labels are known immediately in the headline numbers.** With a 30-day chargeback delay, expect roughly 0.914 ROC-AUC rather than 0.935 (measured above).
* **The card ID is a heuristic.** Collisions and splits add noise to every card-level feature.
* **Anonymised fields.** C, D, M and V columns are masked by Vesta, so we can't confirm they are point-in-time; only the Spark features are guaranteed to be.
* **Known cards are easier.** New cards score 0.890 ROC-AUC vs. 0.981 for known ones.
* **One six-month window from one merchant network.** The results may not transfer to other portfolios.
* **The cost model is simplified.** A flat $5 per alert, a missed fraud costs exactly its amount, and there's no customer-friction cost for declines.
* **The validation period is shared** by model selection, calibration and the conformal bands. A separate calibration slice would be cleaner given more data.

## Future work

Real-time scoring (streaming features with Kafka/Flink plus a feature store), a deployed
scoring API, a drift-robust replacement for the email-domain frequency feature, label-delay-aware
retraining with drift-triggered alerts, and models aimed at new cards, where most of the
remaining error is.
