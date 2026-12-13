| Model | PR-AUC [95% CI] | ROC-AUC | Recall @ 1% alerts [95% CI] | Precision @ 1% | Fraud $ caught @ 1% |
|---|---|---|---|---|---|
| Logistic regression | 0.450 [0.432, 0.470] | 0.873 | 23.8% [22.8%, 24.8%] | 84.1% | 14.5% |
| XGBoost (no reweighting) | 0.567 | 0.915 | 24.4% | 86.4% | 15.7% |
| XGBoost | 0.578 [0.560, 0.597] | 0.916 | 24.5% [23.7%, 25.5%] | 86.8% | 16.0% |

XGBoost - LR PR-AUC difference, paired bootstrap 95% CI: [0.116, 0.141]

| Model | Rule | Alert rate | Recall | Fraud $ caught | Legit $ blocked | Total cost | Saved vs. no model |
|---|---|---|---|---|---|---|---|
| Logistic regression | cost-optimal threshold (fit on valid) | 24.08% | 80.1% | 83.9% | $3,398,548 | $152,429 | $276,034 |
| Logistic regression | flag if p * amount > (1 - p) * $5 | 17.36% | 65.4% | 85.5% | $4,830,117 | $121,241 | $307,222 |
| XGBoost | cost-optimal threshold (fit on valid) | 20.03% | 84.6% | 86.8% | $2,559,153 | $123,383 | $305,081 |
| XGBoost | flag if p * amount > (1 - p) * $5 | 13.15% | 71.7% | 86.4% | $3,815,134 | $100,032 | $328,431 |

Conformal triage (calibrated on validation; target: <= 5% of fraud auto-approved, <= 1% of legit auto-declined):

| Band | Share of transactions | Fraud rate in band | Share of all fraud | Share of fraud $ |
|---|---|---|---|---|
| auto-approve | 52.8% | 0.33% | 5.0% | 3.7% |
| review | 44.4% | 3.55% | 44.7% | 49.9% |
| auto-decline | 2.7% | 65.63% | 50.3% | 46.4% |

Realised on test: 5.0% of fraud auto-approved, 0.96% of legit auto-declined.

| Week | Split | Fraud rate | PR-AUC XGBoost | PR-AUC LR | Recall @ 1% XGBoost |
|---|---|---|---|---|---|
| W1 | valid | 3.83% | 0.704 | 0.476 | 24.7% |
| W2 | valid | 3.46% | 0.704 | 0.434 | 27.2% |
| W3 | valid | 3.59% | 0.598 | 0.405 | 24.9% |
| W4 | valid | 3.17% | 0.645 | 0.456 | 29.9% |
| W5 | valid | 2.85% | 0.581 | 0.390 | 31.3% |
| W6 | test | 3.25% | 0.535 | 0.406 | 25.4% |
| W7 | test | 3.67% | 0.580 | 0.469 | 24.0% |
| W8 | test | 4.16% | 0.596 | 0.499 | 20.7% |
| W9 | test | 4.32% | 0.640 | 0.518 | 21.8% |

| Feature | PSI train→test | Drift |
|---|---|---|
| `c13` | 0.020 |  |
| `d10_norm` | 1.256 | **> 0.2** |
| `amount` | 0.004 |  |
| `freq_addr1` | 0.027 |  |
| `card1` | 0.005 |  |
| `freq_p_emaildomain` | 2.046 | **> 0.2** |
| `c14` | 0.005 |  |
| `c1` | 0.011 |  |
| `freq_card1` | 0.121 |  |
| `card2` | 0.012 |  |
