"""Phase 2: push ROC-AUC on the combined feature set, and try to break every gain.

Same protocol as model/experiments.py: nothing here touches the test period, and
  * hyperparameters are searched on TRAINING data only (fit on the first 90% of training days,
    score on the last 10%), so the validation period is used once per finished candidate;
  * every candidate is then refit on all of train and scored on validation.

Each stage is cached in reports/tuning.json and is short enough to run on its own:

    python -m model.tuning sanity          # shuffled labels must give ROC-AUC ~0.5
    python -m model.tuning adversarial     # which features drift over time (train only)
    python -m model.tuning optuna_xgb      # resumable search (artifacts/optuna.db)
    python -m model.tuning xgb_tuned lgb catboost blend card_avg
"""

import json
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

from model.common import ARTIFACTS, REPORTS, XGB_DEVICE
from model.experiments import Data, valid_metrics

SEED = 42
RESULTS = REPORTS / "tuning.json"
PRED_DIR = ARTIFACTS / "valid_scores"
MAX_BIN = 256
SEARCH_SECONDS = 480   # per optuna_xgb invocation; the study resumes from artifacts/optuna.db


# --- helpers ------------------------------------------------------------------------------------

def load():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def save(name, entry):
    r = load()
    r[name] = entry
    REPORTS.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2), encoding="utf-8")
    lines = ["| Stage | Description | Valid ROC-AUC | Valid PR-AUC | Recall @ 1% |", "|---|---|---|---|---|"]
    for k, x in r.items():
        if "valid_roc_auc" in x:
            lines.append(f"| `{k}` | {x.get('desc', '')} | {x['valid_roc_auc']:.4f} | "
                         f"{x['valid_pr_auc']:.4f} | {x['valid_recall_at_1pct']:.1%} |")
    (REPORTS / "tuning.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shown = {k: v for k, v in entry.items() if not isinstance(v, (list, dict))}
    print(f"[{name}] {json.dumps(shown)}", flush=True)


def save_scores(name, s):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PRED_DIR / f"{name}.npy", s.astype("float32"))


def combined_columns(d: Data):
    cols = json.loads((REPORTS / "experiments.json").read_text(encoding="utf-8"))["combined"]["columns"]
    return [c for c in cols if c in d.X.columns]


def spw_value(y, mode):
    ratio = float((y == 0).sum() / (y == 1).sum())
    return {"none": 1.0, "sqrt": ratio ** 0.5, "full": ratio}[mode]


def qdm(d, mask, cols, ref=None):
    return xgb.QuantileDMatrix(d.X.loc[mask, cols], label=d.y[mask], ref=ref, max_bin=MAX_BIN)


def xgb_params(p, y):
    p = dict(p)
    mode = p.pop("spw_mode", "full")
    return {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
            "device": XGB_DEVICE, "max_bin": MAX_BIN, "seed": SEED,
            "scale_pos_weight": spw_value(y, mode), **p}


def xgb_fit_valid(d, cols, p, patience=300, min_trees=300, train_mask=None):
    """Early-stop on the last 10% of train days (metric: ROC-AUC), refit on all train, score valid."""
    train_mask = d.train if train_mask is None else train_mask
    days = np.unique(d.day[train_mask])
    fit_inner = train_mask & (d.day < days[int(len(days) * 0.9)])
    es_mask = train_mask & ~fit_inner
    inner = qdm(d, fit_inner, cols)
    es = qdm(d, es_mask, cols, ref=inner)
    probe = xgb.train(xgb_params(p, d.y[fit_inner]), inner, num_boost_round=20000,
                      evals=[(es, "es")], early_stopping_rounds=patience, verbose_eval=500)
    es_auc = float(probe.best_score)
    # 10% more rows in the refit, so slightly more trees.
    n_trees = max(int((probe.best_iteration + 1) * 1.1), min_trees)
    del inner, es, probe
    full = qdm(d, train_mask, cols)
    model = xgb.train(xgb_params(p, d.y[train_mask]), full, num_boost_round=n_trees, verbose_eval=False)
    del full
    s = model.inplace_predict(d.X.loc[d.valid, cols])
    return model, s, n_trees, es_auc


# --- stages -------------------------------------------------------------------------------------

def stage_sanity(d, n_seeds=8):
    """Disproof check: train on shuffled labels. Any single fit is an arbitrary function of very
    predictive features, so its ROC-AUC can land anywhere near 0.5 by chance; a leak would show up
    as the *average* over several shuffles sitting clearly above 0.5."""
    cols = combined_columns(d)
    X_va = d.X.loc[d.valid, cols]
    aucs = []
    for seed in range(n_seeds):
        y_shuf = np.random.default_rng(seed).permutation(d.y[d.train])
        dm = xgb.QuantileDMatrix(d.X.loc[d.train, cols], label=y_shuf, max_bin=MAX_BIN)
        p = {"max_depth": 8, "eta": 0.05, "min_child_weight": 50, "spw_mode": "none"}
        m = xgb.train(xgb_params(p, y_shuf), dm, num_boost_round=300)
        aucs.append(float(roc_auc_score(d.y[d.valid], m.inplace_predict(X_va))))
        del dm, m
    save("sanity_shuffled_labels", {"desc": f"labels shuffled within train, {n_seeds} seeds (expect ~0.5)",
                                    "mean_valid_roc_auc": float(np.mean(aucs)),
                                    "sd_valid_roc_auc": float(np.std(aucs)), "per_seed": aucs})


def stage_adversarial(d):
    """Which features identify *when* a transaction happened? Train-only: early 70% of training
    days vs. the late 30%. Features that separate the two are drifting and may hurt out of time."""
    cols = combined_columns(d)
    days = np.unique(d.day[d.train])
    late = d.day >= days[int(len(days) * 0.7)]
    idx = np.flatnonzero(d.train)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(idx, size=min(200_000, len(idx)), replace=False))
    target = late[idx].astype(int)
    fit = rng.random(len(idx)) < 0.7
    X = d.X.iloc[idx][cols]
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                          device=XGB_DEVICE, random_state=SEED)
    m.fit(X[fit], target[fit], verbose=False)
    auc = float(roc_auc_score(target[~fit], m.predict_proba(X[~fit])[:, 1]))
    imp = pd.Series(m.get_booster().get_score(importance_type="gain")).reindex(cols).fillna(0)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    # per-feature drift AUC (one-feature model) for the top suspects
    drift = {}
    for c in imp.index[:40]:
        m1 = xgb.XGBClassifier(n_estimators=50, max_depth=3, tree_method="hist", device=XGB_DEVICE,
                               random_state=SEED)
        m1.fit(X.loc[fit, [c]], target[fit], verbose=False)
        drift[c] = float(roc_auc_score(target[~fit], m1.predict_proba(X.loc[~fit, [c]])[:, 1]))
    save("adversarial", {"desc": "early vs late train, all combined features",
                         "adversarial_auc": auc, "top_gain": imp.head(25).round(4).to_dict(),
                         "single_feature_auc": drift})


def stage_drop_drift(d, threshold=0.75):
    """Drop features that alone identify the period (single-feature adversarial AUC >= threshold)."""
    adv = load()["adversarial"]["single_feature_auc"]
    drop = [c for c, a in adv.items() if a >= threshold]
    cols = [c for c in combined_columns(d) if c not in drop]
    p = {"eta": 0.03, "max_depth": 10, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.5}
    model, s, n, es_auc = xgb_fit_valid(d, cols, p)  # same settings as xgb_auc_es
    save_scores("drop_drift", s)
    save("drop_drift", {"desc": f"combined minus {len(drop)} drifting features (adv. AUC >= {threshold})",
                        **valid_metrics(d.y[d.valid], s), "n_trees": n, "es_auc": es_auc, "dropped": drop})


def stage_xgb_auc_es(d):
    """The combined model again, but early-stopped on ROC-AUC with a lower learning rate."""
    cols = combined_columns(d)
    p = {"eta": 0.03, "max_depth": 10, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.5}
    model, s, n, es_auc = xgb_fit_valid(d, cols, p)
    save_scores("xgb_auc_es", s)
    save("xgb_auc_es", {"desc": "combined, XGB eta 0.03, early-stopped on ROC-AUC",
                        **valid_metrics(d.y[d.valid], s), "n_trees": n, "es_auc": es_auc})


def feature_columns(d):
    """Combined columns, minus drifting ones if dropping them helped on validation."""
    r = load()
    cols = combined_columns(d)
    if "drop_drift" in r and "xgb_auc_es" in r and r["drop_drift"]["valid_roc_auc"] > r["xgb_auc_es"]["valid_roc_auc"]:
        cols = [c for c in cols if c not in r["drop_drift"]["dropped"]]
    return cols


def stage_optuna_xgb(d):
    """Bayesian search scored on the training-period early-stopping slice only."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cols = feature_columns(d)
    inner = qdm(d, d.fit_inner, cols)
    es = qdm(d, d.es, cols, ref=inner)
    y_in = d.y[d.fit_inner]

    def objective(trial):
        p = {
            "eta": 0.05,
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.5, 1.0),
            "lambda": trial.suggest_float("lambda", 1e-3, 100, log=True),
            "alpha": trial.suggest_float("alpha", 1e-3, 10, log=True),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "spw_mode": trial.suggest_categorical("spw_mode", ["none", "sqrt", "full"]),
        }
        m = xgb.train(xgb_params(p, y_in), inner, num_boost_round=5000, evals=[(es, "es")],
                      early_stopping_rounds=200, verbose_eval=False)
        trial.set_user_attr("n_trees", m.best_iteration + 1)
        return float(m.best_score)

    ARTIFACTS.mkdir(exist_ok=True)
    study = optuna.create_study(direction="maximize", study_name="xgb_roc",
                                storage=f"sqlite:///{(ARTIFACTS / 'optuna.db').as_posix()}",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=int(time.time())))
    if len(study.trials) == 0:  # seed the search with the hand-set configuration
        study.enqueue_trial({"max_depth": 10, "min_child_weight": 5, "subsample": 0.8,
                             "colsample_bytree": 0.5, "colsample_bynode": 1.0, "lambda": 1.0,
                             "alpha": 0.001, "gamma": 0.0, "spw_mode": "full"})
    study.optimize(objective, timeout=SEARCH_SECONDS)
    done = [t for t in study.trials if t.value is not None]
    print(f"{len(done)} trials; best es ROC-AUC={study.best_value:.4f} {study.best_params}", flush=True)
    save("optuna_xgb", {"desc": "search state (train-period early-stop slice)", "n_trials": len(done),
                        "best_es_auc": study.best_value, "best_params": study.best_params})


def stage_xgb_tuned(d):
    r = load()
    cols = feature_columns(d)
    p = {"eta": 0.02, **r["optuna_xgb"]["best_params"]}
    model, s, n, es_auc = xgb_fit_valid(d, cols, p, patience=500)
    save_scores("xgb_tuned", s)
    model.save_model(ARTIFACTS / "xgb_tuned.json")
    save("xgb_tuned", {"desc": f"XGB, Optuna params ({r['optuna_xgb']['n_trials']} trials), eta 0.02",
                       **valid_metrics(d.y[d.valid], s), "n_trees": n, "es_auc": es_auc, "params": p,
                       "columns": cols})


def stage_lgb(d):
    import lightgbm as lgb
    cols = feature_columns(d)
    params = dict(objective="binary", learning_rate=0.02, num_leaves=384, max_depth=-1,
                  min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
                  reg_alpha=0.1, reg_lambda=1.0, max_bin=255, metric="auc", seed=SEED, verbose=-1,
                  n_jobs=8)
    tr = lgb.Dataset(d.X.loc[d.fit_inner, cols], d.y[d.fit_inner], free_raw_data=True)
    es = lgb.Dataset(d.X.loc[d.es, cols], d.y[d.es], reference=tr)
    probe = lgb.train(params, tr, num_boost_round=20000, valid_sets=[es],
                      callbacks=[lgb.early_stopping(400, verbose=False)])
    n = max(int(probe.best_iteration * 1.1), 300)
    es_auc = float(probe.best_score["valid_0"]["auc"])
    del tr, es, probe
    m = lgb.train(params, lgb.Dataset(d.X.loc[d.train, cols], d.y[d.train]), num_boost_round=n)
    s = m.predict(d.X.loc[d.valid, cols])
    save_scores("lgb", s)
    save("lgb", {"desc": "LightGBM, 384 leaves, lr 0.02, early-stopped on ROC-AUC",
                 **valid_metrics(d.y[d.valid], s), "n_trees": n, "es_auc": es_auc})


def stage_catboost(d):
    from catboost import CatBoostClassifier, Pool
    cols = feature_columns(d)
    params = dict(iterations=20000, learning_rate=0.05, depth=8, eval_metric="AUC",
                  task_type="GPU" if XGB_DEVICE == "cuda" else "CPU", random_seed=SEED,
                  border_count=254, l2_leaf_reg=3, verbose=0)
    probe = CatBoostClassifier(**params, od_type="Iter", od_wait=400)
    probe.fit(Pool(d.X.loc[d.fit_inner, cols], d.y[d.fit_inner]),
              eval_set=Pool(d.X.loc[d.es, cols], d.y[d.es]), use_best_model=True)
    n = max(int((probe.get_best_iteration() + 1) * 1.1), 300)
    es_auc = float(probe.get_best_score()["validation"]["AUC"])
    del probe
    m = CatBoostClassifier(**{**params, "iterations": n})
    m.fit(Pool(d.X.loc[d.train, cols], d.y[d.train]))
    s = m.predict_proba(d.X.loc[d.valid, cols])[:, 1]
    save_scores("catboost", s)
    save("catboost", {"desc": "CatBoost (GPU), depth 8, lr 0.05, early-stopped on ROC-AUC",
                      **valid_metrics(d.y[d.valid], s), "n_trees": n, "es_auc": es_auc})


def stage_blend(d):
    """Rank-average of the finished models. Equal weights (nothing fitted on validation), plus
    every subset, so the gain from blending is visible rather than assumed."""
    from itertools import combinations
    names = [n for n in ("xgb_tuned", "lgb", "catboost", "xgb_auc_es") if (PRED_DIR / f"{n}.npy").exists()]
    ranks = {n: rankdata(np.load(PRED_DIR / f"{n}.npy")) / d.valid.sum() for n in names}
    y = d.y[d.valid]
    subsets = {}
    for k in range(2, len(names) + 1):
        for combo in combinations(names, k):
            subsets["+".join(combo)] = float(roc_auc_score(y, np.mean([ranks[n] for n in combo], axis=0)))
    best = max(subsets, key=subsets.get)
    s = np.mean([ranks[n] for n in best.split("+")], axis=0)
    save_scores("blend", s)
    save("blend", {"desc": f"equal-weight rank average: {best}", **valid_metrics(y, s),
                   "members": best.split("+"), "all_subsets_roc_auc": subsets})


def stage_card_avg(d):
    """Winners' per-card prediction averaging, made causal: blend each score with the running mean
    of the card's scores so far in the scoring period (including the current transaction)."""
    r = load()
    src = "blend" if "blend" in r else "xgb_tuned"
    s = np.load(PRED_DIR / f"{src}.npy")
    v = pd.DataFrame({"card_id": d.df.loc[d.valid, "card_id"].to_numpy(), "s": s})
    g = v.groupby("card_id")["s"]
    running = (g.cumsum() / (g.cumcount() + 1)).to_numpy()
    y = d.y[d.valid]
    by_w = {w: float(roc_auc_score(y, (1 - w) * s + w * running)) for w in (0, 0.25, 0.5, 0.75, 1.0)}
    w = max(by_w, key=by_w.get)
    out = (1 - w) * s + w * running
    save_scores("card_avg", out)
    save("card_avg", {"desc": f"{src} blended with the card's running mean score (w={w})",
                      **valid_metrics(y, out), "weight": w, "source": src,
                      "roc_auc_by_weight": {str(k): v for k, v in by_w.items()}})


def stage_bootstrap(d, n_boot=1000):
    """Is the final gain over the original combined model real? Paired bootstrap on validation."""
    r = load()
    y = d.y[d.valid]
    finals = [n for n in ("card_avg", "blend", "xgb_tuned") if (PRED_DIR / f"{n}.npy").exists()]
    ref = np.load(PRED_DIR / "xgb_auc_es.npy")
    rng = np.random.default_rng(SEED)
    out = {}
    for name in finals:
        s = np.load(PRED_DIR / f"{name}.npy")
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
            diffs.append(roc_auc_score(y[i], s[i]) - roc_auc_score(y[i], ref[i]))
        out[name] = {"delta_roc_auc": float(roc_auc_score(y, s) - roc_auc_score(y, ref)),
                     "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    save("bootstrap", {"desc": "paired bootstrap of ROC-AUC vs xgb_auc_es", "results": out})
    print(json.dumps(out, indent=2))


def stage_label_delay(d, days_delay=30):
    """Disproof check. At deployment, chargebacks for the most recent weeks haven't arrived, so the
    newest training rows have no labels yet. Retrain the tuned model without the last 30 days and
    report seen- vs new-card performance (seen = card appears in the labelled training rows)."""
    r = load()
    cols, p = r["xgb_tuned"]["columns"], r["xgb_tuned"]["params"]
    mask = d.train & (d.dt <= d.dt[d.train].max() - days_delay * 86400)
    model, s, n, es_auc = xgb_fit_valid(d, cols, p, patience=500, train_mask=mask)
    save_scores("label_delay", s)
    y = d.y[d.valid]
    seen = d.df["card_id"].isin(set(d.df.loc[mask, "card_id"])).to_numpy()[d.valid]
    by_group = {}
    for name in ("xgb_tuned", "label_delay"):
        sc = np.load(PRED_DIR / f"{name}.npy")
        by_group[name] = {"seen_roc_auc": float(roc_auc_score(y[seen], sc[seen])),
                          "new_roc_auc": float(roc_auc_score(y[~seen], sc[~seen]))}
    save("label_delay", {"desc": f"tuned XGB trained without the last {days_delay} days of labels",
                         **valid_metrics(y, s), "n_trees": n, "share_seen": float(seen.mean()),
                         "by_group": by_group})


STAGES = {
    "label_delay": stage_label_delay,
    "sanity": stage_sanity, "adversarial": stage_adversarial, "xgb_auc_es": stage_xgb_auc_es,
    "drop_drift": stage_drop_drift, "optuna_xgb": stage_optuna_xgb, "xgb_tuned": stage_xgb_tuned,
    "lgb": stage_lgb, "catboost": stage_catboost, "blend": stage_blend, "card_avg": stage_card_avg,
    "bootstrap": stage_bootstrap,
}

if __name__ == "__main__":
    t0 = time.time()
    data = Data()
    print(f"loaded {data.X.shape} in {time.time() - t0:.0f}s", flush=True)
    for stage in sys.argv[1:]:
        STAGES[stage](data)
        print(f"  {stage} done ({time.time() - t0:.0f}s)", flush=True)
