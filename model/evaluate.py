"""Evaluate on the held-out test period: ranking metrics, operating point, dollars,
bootstrapped CIs, SHAP explanations and PSI drift. Writes reports/*.png, metrics.json
and results.md."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from model.common import (
    ALERT_RATE, ARTIFACTS, INK, INK_2, MUTED, REPORTS, REVIEW_COST, SERIES, STATUS_CRITICAL,
    feature_frame, load_model_input, new_figure, save, style_axes,
)

N_BOOT = 1000
PSI_ALERT = 0.2
LABELS = {"xgb": "XGBoost", "lr": "Logistic regression", "xgb_unweighted": "XGBoost (no reweighting)"}
rng = np.random.default_rng(7)


# --- metrics -------------------------------------------------------------------------------

def top_k_mask(scores: np.ndarray, rate: float) -> np.ndarray:
    k = max(1, int(round(rate * len(scores))))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def operating_point(flag: np.ndarray, y: np.ndarray, amount: np.ndarray) -> dict:
    tp, fp = flag & (y == 1), flag & (y == 0)
    fraud_dollars = amount[y == 1].sum()
    missed = fraud_dollars - amount[tp].sum()
    return {
        "alerts": int(flag.sum()),
        "alert_rate": float(flag.mean()),
        "precision": float(tp.sum() / max(flag.sum(), 1)),
        "recall": float(tp.sum() / max((y == 1).sum(), 1)),
        "fraud_dollars_caught": float(amount[tp].sum()),
        "fraud_dollars_caught_pct": float(amount[tp].sum() / fraud_dollars),
        "legit_dollars_blocked": float(amount[fp].sum()),
        "false_positives": int(fp.sum()),
        "cost": float(missed + REVIEW_COST * fp.sum()),
        "cost_no_model": float(fraud_dollars),
    }


def cost_threshold(prob: np.ndarray, y: np.ndarray, amount: np.ndarray) -> float:
    """Probability threshold minimising missed-fraud $ + $5 x false alarms (fit on validation)."""
    order = np.argsort(-prob, kind="stable")
    p, yy, amt = prob[order], y[order], amount[order]
    # flagging the top-i transactions: cost = fraud $ not in top-i + 5 * legit in top-i
    caught = np.concatenate([[0], np.cumsum(amt * yy)])
    fps = np.concatenate([[0], np.cumsum(1 - yy)])
    cost = (amt * yy).sum() - caught + REVIEW_COST * fps
    # only cut where the probability changes, so the threshold is well defined
    valid_cut = np.concatenate([[True], p[:-1] != p[1:], [True]])
    best = np.argmin(np.where(valid_cut, cost, np.inf))
    return float(p[best - 1]) if best > 0 else 1.0 + 1e-9


def bootstrap(y, scores: dict, n=N_BOOT) -> dict:
    out = {m: {"pr_auc": [], "recall_at_1pct": []} for m in scores}
    out["diff"] = {"pr_auc": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yb = y[i]
        if yb.sum() == 0:
            continue
        ap = {}
        for m, s in scores.items():
            sb = s[i]
            ap[m] = average_precision_score(yb, sb)
            out[m]["pr_auc"].append(ap[m])
            out[m]["recall_at_1pct"].append((top_k_mask(sb, ALERT_RATE) & (yb == 1)).sum() / yb.sum())
        out["diff"]["pr_auc"].append(ap["xgb"] - ap["lr"])
    return {m: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}
            for m, d in out.items()}


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with train-decile bins; missing values get their own bin."""
    e_nan, a_nan = np.isnan(expected), np.isnan(actual)
    edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1))) if (~e_nan).any() else np.array([])
    edges = np.concatenate([[-np.inf], edges[1:-1], [np.inf]]) if len(edges) > 2 else np.array([-np.inf, np.inf])

    def dist(x, nan):
        counts = np.histogram(x[~nan], bins=edges)[0]
        return np.append(counts, nan.sum()) / len(x)

    e, a = dist(expected, e_nan) + 1e-6, dist(actual, a_nan) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


# --- charts --------------------------------------------------------------------------------

def plot_pr(y, scores, ops):
    fig, ax = new_figure()
    for m in ("xgb", "lr"):
        p, r, _ = precision_recall_curve(y, scores[m])
        ax.plot(r, p, color=SERIES[m], linewidth=2, label=f"{LABELS[m]}  (PR-AUC {average_precision_score(y, scores[m]):.3f})")
        op = ops[m]
        ax.plot(op["recall"], op["precision"], "o", ms=8, color=SERIES[m], mec="white", mew=2, zorder=5)
    ax.axhline(y.mean(), color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.99, y.mean() + 0.015, f"random ({y.mean():.1%} fraud)", color=MUTED, ha="right", fontsize=8)
    ax.annotate("top 1% alert budget", (ops["xgb"]["recall"], ops["xgb"]["precision"]),
                xytext=(12, 8), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    style_axes(ax, "Precision-recall on the test period", "Recall", "Precision")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    save(fig, "pr_curve.png")


def plot_dollars(y, prob, amount):
    rates = np.linspace(0.001, 0.05, 50)
    fig, ax = new_figure()
    for m in ("xgb", "lr"):
        caught = [operating_point(top_k_mask(prob[m], r), y, amount)["fraud_dollars_caught_pct"] for r in rates]
        ax.plot(rates * 100, np.array(caught) * 100, color=SERIES[m], linewidth=2, label=LABELS[m])
    ax.axvline(ALERT_RATE * 100, color=MUTED, linewidth=1, linestyle="--")
    ax.text(ALERT_RATE * 100 + 0.1, 3, "1% review budget", color=MUTED, fontsize=8)
    ax.set_xlim(0, 5), ax.set_ylim(0, 100)
    style_axes(ax, "Share of fraud dollars caught vs. alert rate (test)", "Transactions flagged (%)",
               "Fraud dollars caught (%)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    save(fig, "fraud_dollars_vs_alert_rate.png")


def plot_psi(psi_vals: dict):
    names = list(psi_vals)[::-1]
    vals = [psi_vals[n] for n in names]
    fig, ax = new_figure(7, 4.5)
    colors = [STATUS_CRITICAL if v > PSI_ALERT else SERIES["xgb"] for v in vals]
    ax.barh(names, vals, color=colors, height=0.6)
    ax.axvline(PSI_ALERT, color=INK_2, linewidth=1, linestyle="--")
    ax.text(PSI_ALERT, len(names) - 0.4, f" PSI {PSI_ALERT} alert", color=INK_2, fontsize=8, va="bottom")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}" + ("  ▲ drift" if v > PSI_ALERT else ""), va="center", fontsize=8,
                color=INK if v > PSI_ALERT else INK_2)
    ax.set_xlim(0, max(max(vals) * 1.35, PSI_ALERT * 1.5))
    style_axes(ax, "Feature drift, train → test (top 10 SHAP features)", "PSI", "")
    ax.grid(axis="y", visible=False)
    save(fig, "psi_drift.png")


# --- main ----------------------------------------------------------------------------------

def main() -> None:
    preds = pd.read_parquet(ARTIFACTS / "predictions.parquet")
    meta = joblib.load(ARTIFACTS / "meta.joblib")
    train_log = json.loads((REPORTS / "train_log.json").read_text(encoding="utf-8"))
    models = ["xgb", "lr", "xgb_unweighted"]

    test, valid = preds[preds["split"] == "test"], preds[preds["split"] == "valid"]
    y, amount = test["is_fraud"].to_numpy(), test["amount"].to_numpy()
    scores = {m: test[f"score_{m}"].to_numpy() for m in models}
    probs = {m: test[f"prob_{m}"].to_numpy() for m in models}

    results = {}
    for m in models:
        # Ranking metrics on the raw score (isotonic calibration is monotone but adds ties).
        top1 = operating_point(top_k_mask(scores[m], ALERT_RATE), y, amount)
        t = cost_threshold(valid[f"prob_{m}"].to_numpy(), valid["is_fraud"].to_numpy(), valid["amount"].to_numpy())
        cost_op = operating_point(probs[m] >= t, y, amount)
        # Amount-aware rule: flag when expected fraud loss p*amount exceeds expected review cost.
        ev_op = operating_point(probs[m] * amount > (1 - probs[m]) * REVIEW_COST, y, amount)
        results[m] = {
            "pr_auc": float(average_precision_score(y, scores[m])),
            "roc_auc": float(roc_auc_score(y, scores[m])),
            "top_1pct": top1,
            "cost_threshold": {"threshold": t, **cost_op},
            "expected_value_rule": ev_op,
        }
        print(f"{LABELS[m]:<26} PR-AUC={results[m]['pr_auc']:.4f} ROC-AUC={results[m]['roc_auc']:.4f} "
              f"recall@1%={top1['recall']:.3f} prec@1%={top1['precision']:.3f} "
              f"$caught@1%={top1['fraud_dollars_caught_pct']:.1%} | cost-thr $caught="
              f"{cost_op['fraud_dollars_caught_pct']:.1%} alerts={cost_op['alert_rate']:.2%}")

    print(f"bootstrapping {N_BOOT} resamples ...")
    ci = bootstrap(y, {m: scores[m] for m in ("xgb", "lr")})
    for m in ("xgb", "lr"):
        results[m]["ci95"] = ci[m]
    results["xgb_minus_lr_pr_auc_ci95"] = ci["diff"]["pr_auc"]

    plot_pr(y, scores, {m: results[m]["top_1pct"] for m in ("xgb", "lr")})
    plot_dollars(y, probs, amount)

    # --- SHAP (exact TreeSHAP from XGBoost, in log-odds space) ---------------------------
    df = load_model_input()
    X, _ = feature_frame(df, meta["categories"])
    X_train, X_test = X[(df["split"] == "train").to_numpy()], X[(df["split"] == "test").to_numpy()]
    booster = xgb.Booster()
    booster.load_model(ARTIFACTS / "xgb.json")

    sample = X_test.sample(n=min(5000, len(X_test)), random_state=0)
    contribs = booster.predict(xgb.DMatrix(sample), pred_contribs=True)
    expl = shap.Explanation(contribs[:, :-1], base_values=contribs[:, -1], data=sample.to_numpy(),
                            feature_names=list(X.columns))
    mean_abs = pd.Series(np.abs(contribs[:, :-1]).mean(0), index=X.columns).sort_values(ascending=False)

    shap.plots.bar(expl, max_display=15, show=False)
    plt.title("Mean |SHAP| (test sample)", loc="left", color=INK)
    save(plt.gcf(), "shap_importance.png")
    shap.plots.beeswarm(expl, max_display=15, show=False)
    plt.title("SHAP value by feature (test sample)", loc="left", color=INK)
    save(plt.gcf(), "shap_beeswarm.png")

    # Waterfalls: the highest-scored fraud, a typical caught fraud, and a fraud we missed.
    fraud = test[test["is_fraud"] == 1].sort_values("score_xgb", ascending=False)
    flagged = top_k_mask(scores["xgb"], ALERT_RATE)
    caught_ids = set(test.loc[flagged & (y == 1), "transaction_id"])
    caught = fraud[fraud["transaction_id"].isin(caught_ids)]
    missed = fraud[~fraud["transaction_id"].isin(caught_ids)]
    examples = {"top_scored_fraud": fraud.iloc[0], "typical_caught_fraud": caught.iloc[len(caught) // 2],
                "missed_fraud": missed.iloc[len(missed) // 4]}
    id_to_row = pd.Series(np.arange(len(df)), index=df["transaction_id"])
    results["shap_examples"] = {}
    for name, row in examples.items():
        x = X.iloc[[id_to_row[row["transaction_id"]]]]
        c = booster.predict(xgb.DMatrix(x), pred_contribs=True)[0]
        e = shap.Explanation(c[:-1], base_values=c[-1], data=x.to_numpy()[0], feature_names=list(X.columns))
        shap.plots.waterfall(e, max_display=10, show=False)
        plt.title(f"{name.replace('_', ' ')}: txn {int(row['transaction_id'])}, ${row['amount']:,.2f}, "
                  f"p(fraud)={row['prob_xgb']:.2f}", loc="left", color=INK, fontsize=10)
        save(plt.gcf(), f"shap_waterfall_{name}.png")
        top = pd.Series(c[:-1], index=X.columns).sort_values(key=np.abs, ascending=False).head(5)
        results["shap_examples"][name] = {"transaction_id": int(row["transaction_id"]),
                                          "amount": float(row["amount"]), "prob": float(row["prob_xgb"]),
                                          "top_contributions": top.round(3).to_dict()}
    results["shap_top_features"] = mean_abs.head(15).round(4).to_dict()

    # --- PSI drift on the top 10 SHAP features --------------------------------------------
    psi_vals = {f: psi(X_train[f].to_numpy(), X_test[f].to_numpy()) for f in mean_abs.index[:10]}
    results["psi"] = psi_vals
    results["psi_flagged"] = [f for f, v in psi_vals.items() if v > PSI_ALERT]
    plot_psi(psi_vals)

    results["train_log"] = train_log
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (REPORTS / "results.md").write_text(results_markdown(results), encoding="utf-8")
    print((REPORTS / "results.md").read_text(encoding="utf-8"))


def results_markdown(r: dict) -> str:
    def row(m):
        x = r[m]
        ci = x.get("ci95")
        pr = f"{x['pr_auc']:.3f}" + (f" [{ci['pr_auc'][0]:.3f}, {ci['pr_auc'][1]:.3f}]" if ci else "")
        rec = f"{x['top_1pct']['recall']:.1%}" + (
            f" [{ci['recall_at_1pct'][0]:.1%}, {ci['recall_at_1pct'][1]:.1%}]" if ci else "")
        return (f"| {LABELS[m]} | {pr} | {x['roc_auc']:.3f} | {rec} | {x['top_1pct']['precision']:.1%} | "
                f"{x['top_1pct']['fraud_dollars_caught_pct']:.1%} |")

    def cost_row(m, key, label):
        x = r[m][key]
        return (f"| {LABELS[m]} | {label} | {x['alert_rate']:.2%} | {x['recall']:.1%} | "
                f"{x['fraud_dollars_caught_pct']:.1%} | ${x['legit_dollars_blocked']:,.0f} | "
                f"${x['cost']:,.0f} | ${x['cost_no_model'] - x['cost']:,.0f} |")

    lines = [
        "| Model | PR-AUC [95% CI] | ROC-AUC | Recall @ 1% alerts [95% CI] | Precision @ 1% | Fraud $ caught @ 1% |",
        "|---|---|---|---|---|---|",
        row("lr"), row("xgb_unweighted"), row("xgb"),
        "",
        f"XGBoost - LR PR-AUC difference, paired bootstrap 95% CI: "
        f"[{r['xgb_minus_lr_pr_auc_ci95'][0]:.3f}, {r['xgb_minus_lr_pr_auc_ci95'][1]:.3f}]",
        "",
        "| Model | Rule | Alert rate | Recall | Fraud $ caught | Legit $ blocked | Total cost | Saved vs. no model |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in ("lr", "xgb"):
        lines.append(cost_row(m, "cost_threshold", "cost-optimal threshold (fit on valid)"))
        lines.append(cost_row(m, "expected_value_rule", "flag if p * amount > (1 - p) * $5"))
    lines += ["", "| Feature | PSI train→test | Drift |", "|---|---|---|"]
    lines += [f"| `{f}` | {v:.3f} | {'**> 0.2**' if v > PSI_ALERT else ''} |" for f, v in r["psi"].items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
