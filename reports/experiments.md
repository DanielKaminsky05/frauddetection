| Experiment | Description | Valid PR-AUC | vs. base | Valid recall @ 1% | Features | Trees |
|---|---|---|---|---|---|---|
| `base` | Spark features + raw fields | 0.5934 | +0.0000 | 25.9% | 99 | 1828 |
| `d_norm_replace` | raw D columns replaced by day - Dn | 0.6251 | +0.0317 | 26.9% | 95 | 1541 |
| `d_norm_add` | + day - Dn alongside raw D | 0.6282 | +0.0349 | 26.8% | 110 | 1730 |
| `uid` | + card-level (UID) aggregates | 0.6028 | +0.0095 | 26.3% | 126 | 2812 |
| `graph` | + device / card1 graph features | 0.6010 | +0.0076 | 26.3% | 104 | 1865 |
| `id` | + numeric identity fields id_01-11 | 0.6060 | +0.0127 | 26.4% | 110 | 1970 |
| `v_all` | + all 339 V columns | 0.6073 | +0.0139 | 26.6% | 438 | 2273 |
| `v_reduced` | + V columns reduced to 141 (NaN-group + correlation) | 0.6054 | +0.0121 | 26.3% | 240 | 1878 |
| `combined` | greedy combination: base + d_norm + id + v + uid + graph | 0.6455 | +0.0521 | 27.3% | 294 | 3579 |
| `time_consistent` | combined - 41 time-inconsistent features | 0.6411 | +0.0477 | 26.8% | 253 | 3782 |
| `seq` | combined + 32-dim card-sequence embedding | 0.6373 | +0.0440 | 26.5% | 326 | 2282 |
| `xgb_no_reweight` | combined, XGBoost without scale_pos_weight | 0.6330 | +0.0397 | 26.7% | 294 | 2699 |
| `lightgbm` | combined, LightGBM | 0.6206 | +0.0272 | 26.5% | 294 | 210 |
