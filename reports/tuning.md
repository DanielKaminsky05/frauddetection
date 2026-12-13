| Stage | Description | Valid ROC-AUC | Valid PR-AUC | Recall @ 1% |
|---|---|---|---|---|
| `xgb_auc_es` | combined, XGB eta 0.03, early-stopped on ROC-AUC | 0.9239 | 0.6491 | 26.9% |
| `drop_drift` | combined minus 8 drifting features (adv. AUC >= 0.75) | 0.9201 | 0.6259 | 26.5% |
| `xgb_tuned` | XGB, Optuna params (27 trials), eta 0.02 | 0.9347 | 0.6506 | 26.8% |
| `catboost` | CatBoost (GPU), depth 8, lr 0.05, early-stopped on ROC-AUC | 0.9120 | 0.5888 | 26.3% |
| `lgb` | LightGBM, 384 leaves, lr 0.02, early-stopped on ROC-AUC | 0.9353 | 0.6411 | 26.4% |
| `blend` | equal-weight rank average: xgb_tuned+lgb | 0.9363 | 0.6487 | 26.7% |
| `card_avg` | blend blended with the card's running mean score (w=0) | 0.9363 | 0.6487 | 26.7% |
| `label_delay` | tuned XGB trained without the last 30 days of labels | 0.9139 | 0.5408 | 25.3% |
