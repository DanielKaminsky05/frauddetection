"""Train the baseline (logistic regression) and main model (XGBoost) on the time-based split.

- Hyperparameters and the class-imbalance strategy are chosen on the validation period only.
- XGBoost's number of trees is found by early stopping on the last 10% of *training* days, then
  the model is refit on all training data, so validation stays a clean tuning/calibration set.
- Probabilities are calibrated with isotonic regression fitted on the validation period.
- The test period is not touched here except to write out predictions for evaluate.py.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from model.common import (
    ARTIFACTS, REPORTS, XGB_DEVICE, feature_frame, load_model_input, production_columns, signed_log1p,
)

SEED = 42
XGB_GRID = [
    {"max_depth": 6, "min_child_weight": 1},
    {"max_depth": 8, "min_child_weight": 3},
    {"max_depth": 10, "min_child_weight": 5},
]
XGB_BASE = dict(
    learning_rate=0.08, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
    device=XGB_DEVICE, eval_metric="aucpr", n_jobs=-1, random_state=SEED,
)
MIN_TREES = 300


def fit_xgb(X_tr, y_tr, es_mask, X_va, y_va, params, reweight):
    """Early-stop on the last 10% of training days, refit on all of train, score validation."""
    def spw(y):
        return float((y == 0).sum() / (y == 1).sum()) if reweight else 1.0

    probe = xgb.XGBClassifier(**XGB_BASE, **params, n_estimators=4000, early_stopping_rounds=400,
                              scale_pos_weight=spw(y_tr[~es_mask]))
    probe.fit(X_tr[~es_mask], y_tr[~es_mask], eval_set=[(X_tr[es_mask], y_tr[es_mask])], verbose=False)
    n_trees = max(probe.best_iteration + 1, MIN_TREES)
    model = xgb.XGBClassifier(**XGB_BASE, **params, n_estimators=n_trees, scale_pos_weight=spw(y_tr))
    model.fit(X_tr, y_tr, verbose=False)
    return model, average_precision_score(y_va, model.predict_proba(X_va)[:, 1]), n_trees


def main() -> None:
    t0 = time.time()
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = load_model_input()
    X, categories = feature_frame(df)
    X = X[production_columns(X.columns)]
    y = df["is_fraud"].to_numpy()
    idx = {s: (df["split"] == s).to_numpy() for s in ("train", "valid", "test")}
    X_tr, y_tr = X[idx["train"]], y[idx["train"]]
    train_days = df.loc[idx["train"], "transaction_day"].to_numpy()
    es_mask = train_days >= np.unique(train_days)[int(len(np.unique(train_days)) * 0.9)]
    X_va, y_va = X[idx["valid"]], y[idx["valid"]]
    print(f"features={X.shape[1]} " + " ".join(
        f"{s}={m.sum():,} ({y[m].mean():.2%} fraud)" for s, m in idx.items()))

    log = {"n_features": X.shape[1], "splits": {
        s: {"rows": int(m.sum()), "fraud_rate": float(y[m].mean()),
            "first_day": int(df.loc[m, "transaction_day"].min()),
            "last_day": int(df.loc[m, "transaction_day"].max())}
        for s, m in idx.items()}}

    # --- Baseline: logistic regression -------------------------------------------------
    lr_results = {}
    # alpha = 1/C (inverse regularisation strength in older sklearn).
    for alpha in (100.0, 10.0, 1.0):
        lr = make_pipeline(
            FunctionTransformer(signed_log1p),
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000),
        )
        lr.fit(X_tr, y_tr)
        lr_results[alpha] = (lr, average_precision_score(y_va, lr.predict_proba(X_va)[:, 1]))
        print(f"  LR alpha={alpha}: valid PR-AUC={lr_results[alpha][1]:.4f}")
    best_alpha = max(lr_results, key=lambda a: lr_results[a][1])
    lr = lr_results[best_alpha][0]
    log["lr"] = {"alpha": best_alpha, "valid_pr_auc": {str(a): v for a, (_, v) in lr_results.items()}}

    # --- XGBoost: tune depth with reweighting, then compare against no reweighting -------
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    grid = []
    for params in XGB_GRID:
        model, ap, n_trees = fit_xgb(X_tr, y_tr, es_mask, X_va, y_va, params, reweight=True)
        grid.append((params, model, ap, n_trees))
        print(f"  XGB {params} spw={spw:.1f}: valid PR-AUC={ap:.4f} trees={n_trees}", flush=True)
    best_params, xgb_weighted, ap_weighted, _ = max(grid, key=lambda g: g[2])
    xgb_unweighted, ap_unweighted, _ = fit_xgb(X_tr, y_tr, es_mask, X_va, y_va, best_params, reweight=False)
    print(f"  XGB {best_params} spw=1: valid PR-AUC={ap_unweighted:.4f}", flush=True)

    use_weighted = ap_weighted >= ap_unweighted
    xgb_main = xgb_weighted if use_weighted else xgb_unweighted
    log["xgb"] = {
        "grid": [{**p, "valid_pr_auc": ap, "n_trees": n} for p, _, ap, n in grid],
        "best_params": best_params,
        "scale_pos_weight": spw,
        "valid_pr_auc_weighted": ap_weighted,
        "valid_pr_auc_unweighted": ap_unweighted,
        "selected": "scale_pos_weight" if use_weighted else "unweighted",
    }

    # --- Calibrate on validation, score every split --------------------------------------
    models = {"lr": lr, "xgb": xgb_main, "xgb_unweighted": xgb_unweighted}
    preds = df[["transaction_id", "split", "is_fraud", "amount", "transaction_dt"]].copy()
    calibrators = {}
    for name, m in models.items():
        raw = m.predict_proba(X)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(raw[idx["valid"]], y_va)
        calibrators[name] = iso
        preds[f"score_{name}"] = raw
        preds[f"prob_{name}"] = iso.predict(raw)

    preds.to_parquet(ARTIFACTS / "predictions.parquet", index=False)
    joblib.dump(lr, ARTIFACTS / "lr.joblib")
    xgb_main.save_model(ARTIFACTS / "xgb.json")
    joblib.dump({"calibrators": calibrators, "categories": categories,
                 "feature_names": list(X.columns)}, ARTIFACTS / "meta.joblib")

    log["train_seconds"] = round(time.time() - t0, 1)
    (REPORTS / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"selected XGB: {log['xgb']['selected']} {best_params}; LR alpha={best_alpha}; "
          f"elapsed={log['train_seconds']}s")


if __name__ == "__main__":
    main()
