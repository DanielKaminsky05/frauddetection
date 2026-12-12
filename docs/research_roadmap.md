# Research roadmap

What recent fraud-detection research (2025–2026) suggests adding to this project, ranked by
payoff for effort. Paper numbers come from abstracts and summaries; read the papers before
citing them.

## Where the field is moving

1. **Transaction foundation models.** Visa (TREASURE), Wells Fargo, Sardine and PRAGMA pretrain
   transformers on card transaction sequences with self-supervised objectives (masked fields,
   next-transaction prediction), then fine-tune for fraud. Sardine reports catching 24–35% more
   fraud at the same alert rate.
2. **Temporal graph methods.** Cards, devices and emails are modelled as an evolving graph,
   often benchmarked on IEEE-CIS.
3. **Operational realism.** Label delay, concept drift, and calibrated or uncertainty-aware
   decisions such as conformal prediction.

Probably skip: quantum, neuromorphic, hippocampus-inspired and LLM-as-classifier approaches.
Interesting research, but they don't reflect how banks actually ship fraud models.

## Candidate additions

| # | Addition | Effort | Why it stands out |
|---|---|---|---|
| 1 | **Label-delay simulation**: train only on transactions whose label would be known by the cutoff (e.g. older than 30 days), and compare against the "labels are instant" setup | ~2–3 h | Most portfolio projects ignore it, but every fraud team deals with it. It turns the first limitation in the README into a measured result. |
| 2 | **Conformal triage bands**: calibrate on validation, then split transactions into auto-approve / send to review / auto-decline, each with a guaranteed error rate | ~3–4 h | Maps onto how fraud operations actually work, and builds on the existing calibration. |
| 3 | **Walk-forward drift monitoring**: weekly PR-AUC and PSI across the test period, plus a simulated "retrain when PSI > 0.2" policy | ~3 h | Turns a one-off drift check into a retraining story. |
| 4 | **Point-in-time graph features**: link cards that share a device, email or address, then compute ring size, degree and how many of the linked cards are new | ~half day | The main research theme, as cheap tabular features with no GNN. Each feature must only use past transactions. |
| 5 | **Small transaction-sequence model**: a GRU or transformer pretrained on each card's last N transactions (predict the masked amount or the next transaction), with its embedding fed into XGBoost as features | ~1 day | A miniature version of the foundation-model trend, and the strongest differentiator. It goes beyond the original "no deep learning" scope. |
| 6 | **Glass-box comparison**: an Explainable Boosting Machine (`interpretml`) against XGBoost | ~1–2 h | Banks face model-risk regulation (SR 11-7), so the accuracy cost of interpretability matters to them. |
| 7 | **LLM case notes** in Streamlit: turn the top SHAP drivers into a short narrative for an analyst | ~1–2 h | Framed as analyst productivity, not as the classifier. |

Suggested order: 1, 2 and 3 first (about a day together), then 4 or 5 for a modelling gain.

## Sources

- [Foundation Models Cut Card Issuer Fraud by Up to 35% (Sardine)](https://www.sardine.ai/blog/foundation-model-issuer-fraud-detection)
- [Wells Fargo Foundation Model: Application to Fraud Detection at Scale](https://ai.engineer/nyc/2026/talks/wells-fargo)
- [Foundation Modeling for Payment Intelligence (arXiv 2612.06555)](https://arxiv.org/html/2612.06555v1)
- [TAPES: Task-Aligned Joint Predictive Pretraining for Transaction Event Sequences](https://arxiv.org/pdf/2611.04747)
- [Antom 3-in-1 Transformer: A Payment Foundation Model](https://arxiv.org/pdf/2611.25403)
- [Farfire/transaction-foundation-models (GitHub)](https://github.com/Farfire/transaction-foundation-models)
- [TMR-GGNN: Time-Aware Multi-Relational Guided GNN](https://arxiv.org/pdf/2606.18444)
- [Temporal Heterogeneous Graph Transformer for Credit Card Fraud Detection](https://arxiv.org/pdf/2609.07100)
- [Temporal Graph Prototype-conditioned Conformal Prediction for Fraud Detection](https://arxiv.org/pdf/2608.15768)
- [Adaptive Temporal GNNs for Fraud Detection under Concept Drift](https://www.researchgate.net/publication/414197783_Adaptive_Temporal_Graph_Neural_Networks_for_Real-Time_Financial_Fraud_Detection_under_Concept_Drift)
- [Cost-Sensitive Conformal Training (AAAI)](https://ojs.aaai.org/index.php/AAAI/article/view/39384)
- [Improving Credit Card Fraud Detection with an Optimized Explainable Boosting Machine](https://arxiv.org/html/2602.06955v1)
- [FAA Framework: LLM-Based Credit Card Fraud Investigations](https://arxiv.org/pdf/2506.11635)
- [Development of New Methods for Detection and Control of Credit Card Fraud Attacks](https://arxiv.org/abs/2503.20477)
