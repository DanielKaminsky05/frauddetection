"""Train the baseline (logistic regression) and main model (XGBoost) on the time-based split.

- XGBoost hyperparameters come from model/xgb_params.json, found by model/tuning.py with Optuna
  on the last 10% of *training* days only. The same slice picks the number of trees (early stopping
  on ROC-AUC); the model is then refit on all training data.
- The logistic-regression regularisation and the reweighting comparison use the validation period.
- Probabilities are calibrated with isotonic regression fitted on the validation period.
- The test period is not touched here except to write out predictions for evaluate.py.
"""

import json
import time

import joblib
import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from model.common import (
    ARTIFACTS, REPO_ROOT, REPORTS, XGB_DEVICE, feature_frame, load_model_input, production_columns,
    signed_log1p,
)

SEED = 42
MAX_BIN = 256
MIN_TREES = 300
XGB_PARAMS = REPO_ROOT / "model" / "xgb_params.json"


def xgb_params(params, y, reweight):
    p = dict(params)
    mode = p.pop("spw_mode", "full")
    mode = mode if reweight else "none"
    ratio = float((y == 0).sum() / (y == 1).sum())
    spw = {"none": 1.0, "sqrt": ratio ** 0.5, "full": ratio}[mode]
    return {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
            "device": XGB_DEVICE, "max_bin": MAX_BIN, "seed": SEED, "scale_pos_weight": spw, **p}


def fit_xgb(X_tr, y_tr, es_mask, params, reweight):
    """Early-stop on the last 10% of training days, then refit on all of train."""
    inner = xgb.QuantileDMatrix(X_tr[~es_mask], label=y_tr[~es_mask], max_bin=MAX_BIN)
    es = xgb.QuantileDMatrix(X_tr[es_mask], label=y_tr[es_mask], ref=inner, max_bin=MAX_BIN)
    probe = xgb.train(xgb_params(params, y_tr[~es_mask], reweight), inner, num_boost_round=20000,
                      evals=[(es, "es")], early_stopping_rounds=500, verbose_eval=False)
    n_trees = max(int((probe.best_iteration + 1) * 1.1), MIN_TREES)  # 10% more rows in the refit
    del inner, es, probe
    full = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=MAX_BIN)
    return xgb.train(xgb_params(params, y_tr, reweight), full, num_boost_round=n_trees), n_trees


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

    # --- XGBoost: tuned params, with vs. without class reweighting ---------------------
    cfg = json.loads(XGB_PARAMS.read_text(encoding="utf-8"))
    params = cfg["params"]
    fits = {}
    for reweight in (True, False):
        booster, n_trees = fit_xgb(X_tr, y_tr, es_mask, params, reweight)
        s_va = booster.inplace_predict(X_va)
        fits[reweight] = (booster, average_precision_score(y_va, s_va), roc_auc_score(y_va, s_va), n_trees)
        print(f"  XGB reweight={reweight}: valid PR-AUC={fits[reweight][1]:.4f} "
              f"ROC-AUC={fits[reweight][2]:.4f} trees={n_trees}", flush=True)
    use_weighted = fits[True][1] >= fits[False][1]
    xgb_main, xgb_unweighted = fits[use_weighted][0], fits[False][0]
    log["xgb"] = {
        "params": params, "params_source": cfg["chosen_by"],
        "weighted": {"valid_pr_auc": fits[True][1], "valid_roc_auc": fits[True][2], "n_trees": fits[True][3]},
        "unweighted": {"valid_pr_auc": fits[False][1], "valid_roc_auc": fits[False][2], "n_trees": fits[False][3]},
        "selected": "reweighted" if use_weighted else "unweighted",
    }

    # --- Calibrate on validation, score every split --------------------------------------
    models = {"lr": lr, "xgb": xgb_main, "xgb_unweighted": xgb_unweighted}
    preds = df[["transaction_id", "split", "is_fraud", "amount", "transaction_dt"]].copy()
    calibrators = {}
    for name, m in models.items():
        raw = m.inplace_predict(X) if isinstance(m, xgb.Booster) else m.predict_proba(X)[:, 1]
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
    print(f"selected XGB: {log['xgb']['selected']}; LR alpha={best_alpha}; "
          f"elapsed={log['train_seconds']}s")


if __name__ == "__main__":
    main()
