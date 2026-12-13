"""Feature and model experiments, all scored on the VALIDATION period only.

The test period is never scored here. Protocol for every tree model:
  1. hold out the last 10% of training days as an early-stopping slice,
  2. fit on the rest of train, early-stop on that slice to find the number of trees,
  3. refit on all of train with that many trees, score the validation period.

Results are cached in reports/experiments.json so the script can be resumed, and summarised in
reports/experiments.md.

    python -m model.experiments              # run everything not yet cached
    python -m model.experiments --rerun X Y  # force some experiments to rerun
    python -m model.experiments --only X     # run just these
"""

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from model.common import (
    ALERT_RATE, ARTIFACTS, FEATURE_GROUPS as GROUPS, FEATURE_SET, REPORTS, XGB_DEVICE, feature_frame,
    load_model_input, production_columns, select_columns,
)

SEED = 42
MIN_TREES = 300
RESULTS = REPORTS / "experiments.json"
XGB_PARAMS = dict(
    max_depth=10, min_child_weight=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.5,
    tree_method="hist", device=XGB_DEVICE, eval_metric="aucpr", random_state=SEED,
)
# --- data -----------------------------------------------------------------------------------

class Data:
    def __init__(self):
        df = load_model_input()
        self.X, _ = feature_frame(df)
        # keep only the bookkeeping columns; the wide frame is no longer needed
        self.df = df[["transaction_id", "card_id", "split", "is_fraud", "transaction_day", "transaction_dt"]].copy()
        del df
        df = self.df
        self.y = df["is_fraud"].to_numpy()
        self.day = df["transaction_day"].to_numpy()
        self.dt = df["transaction_dt"].to_numpy()
        self.train = (df["split"] == "train").to_numpy()
        self.valid = (df["split"] == "valid").to_numpy()
        train_days = np.unique(self.day[self.train])
        es_start = train_days[int(len(train_days) * 0.9)]
        self.es = self.train & (self.day >= es_start)
        self.fit_inner = self.train & (self.day < es_start)

    def cols(self, include=(), drop=()):
        return select_columns(self.X.columns, include, drop)


# --- scoring --------------------------------------------------------------------------------

def valid_metrics(y, s):
    k = max(1, int(round(ALERT_RATE * len(s))))
    top = np.argsort(-s, kind="stable")[:k]
    return {"valid_pr_auc": float(average_precision_score(y, s)),
            "valid_roc_auc": float(roc_auc_score(y, s)),
            "valid_recall_at_1pct": float(y[top].sum() / y.sum())}


def fit_xgb(d: Data, cols, train_mask=None, spw=True, params=None):
    """Early-stop on the last 10% of the training days, then refit on all training rows."""
    train_mask = d.train if train_mask is None else train_mask
    inner = train_mask & d.fit_inner
    es = train_mask & d.es
    if es.sum() == 0:  # e.g. label-delay runs drop the end of train: use the last 10% that remain
        days = np.unique(d.day[train_mask])
        cut = days[int(len(days) * 0.9)]
        inner, es = train_mask & (d.day < cut), train_mask & (d.day >= cut)
    p = {**XGB_PARAMS, **(params or {})}
    y_in = d.y[inner]
    weight = float((y_in == 0).sum() / (y_in == 1).sum()) if spw else 1.0
    # Generous patience: PR-AUC on a two-week slice is noisy and can plateau early, which would
    # leave some configurations badly under-trained and make the comparisons unfair.
    m = xgb.XGBClassifier(**p, n_estimators=4000, early_stopping_rounds=400, scale_pos_weight=weight)
    m.fit(d.X.loc[inner, cols], y_in, eval_set=[(d.X.loc[es, cols], d.y[es])], verbose=False)
    n_trees = max(m.best_iteration + 1, MIN_TREES)
    y_tr = d.y[train_mask]
    weight = float((y_tr == 0).sum() / (y_tr == 1).sum()) if spw else 1.0
    final = xgb.XGBClassifier(**p, n_estimators=n_trees, scale_pos_weight=weight)
    final.fit(d.X.loc[train_mask, cols], y_tr, verbose=False)
    return final, n_trees


def run_xgb(d: Data, cols, **kw):
    model, n_trees = fit_xgb(d, cols, **kw)
    s = model.predict_proba(d.X.loc[d.valid, cols])[:, 1]
    return {**valid_metrics(d.y[d.valid], s), "n_features": len(cols), "n_trees": n_trees}, model, s


# --- feature selection helpers (fit on TRAIN only) -------------------------------------------

def reduce_v_columns(d: Data, threshold=0.75):
    """Winners' V-column reduction: group V columns by their missing-value pattern, and inside
    each group keep one column per cluster of highly correlated columns."""
    v_cols = [c for c in d.X.columns if re.match(GROUPS["v"], c)]
    Xv = d.X.loc[d.train, v_cols]
    nan_counts = Xv.isna().sum()
    sample = Xv.sample(n=min(100_000, len(Xv)), random_state=SEED)
    keep = []
    for _, group in nan_counts.groupby(nan_counts):
        cols = list(group.index)
        if len(cols) == 1:
            keep += cols
            continue
        corr = sample[cols].corr().abs().fillna(0)
        remaining = cols[:]
        while remaining:
            c = remaining.pop(0)
            cluster = [o for o in remaining if corr.loc[c, o] > threshold]
            # keep the member with the most distinct values (most information)
            keep.append(max([c] + cluster, key=lambda x: sample[x].nunique()))
            remaining = [o for o in remaining if o not in cluster]
    return keep


def time_consistency(d: Data, cols):
    """Winners' time-consistency check: train a one-feature model on the first month of train and
    score it on the last month of train. A feature whose AUC is below 0.5 out of time is learning
    something that doesn't persist, so it is dropped. Uses train data only."""
    days = np.unique(d.day[d.train])
    first = d.train & (d.day < days[0] + 30)
    last = d.train & (d.day > days[-1] - 30)
    scores = {}
    for c in cols:
        m = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method="hist",
                              device=XGB_DEVICE, random_state=SEED)
        m.fit(d.X.loc[first, [c]], d.y[first], verbose=False)
        try:
            scores[c] = float(roc_auc_score(d.y[last], m.predict_proba(d.X.loc[last, [c]])[:, 1]))
        except ValueError:
            scores[c] = 0.5
    return scores


# --- results ---------------------------------------------------------------------------------

def load_results():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def save_results(r):
    REPORTS.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2), encoding="utf-8")
    lines = ["| Experiment | Description | Valid PR-AUC | vs. base | Valid recall @ 1% | Features | Trees |",
             "|---|---|---|---|---|---|---|"]
    base = r.get("base", {}).get("valid_pr_auc")
    for name, x in r.items():
        if "valid_pr_auc" not in x:
            continue
        delta = f"{x['valid_pr_auc'] - base:+.4f}" if base is not None else ""
        lines.append(f"| `{name}` | {x.get('desc', '')} | {x['valid_pr_auc']:.4f} | {delta} | "
                     f"{x['valid_recall_at_1pct']:.1%} | {x.get('n_features', '')} | {x.get('n_trees', '')} |")
    (REPORTS / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    results = load_results()
    t0 = time.time()
    d = Data()
    print(f"loaded {d.X.shape} in {time.time() - t0:.0f}s; train={d.train.sum():,} "
          f"(inner {d.fit_inner.sum():,} + early-stop {d.es.sum():,}) valid={d.valid.sum():,}")

    def todo(name):
        if args.only is not None and name not in args.only:
            return False
        return name not in results or name in args.rerun

    def record(name, desc, res, **extra):
        results[name] = {"desc": desc, **res, **extra}
        save_results(results)
        print(f"[{name}] {desc}: valid PR-AUC={res['valid_pr_auc']:.4f} "
              f"recall@1%={res['valid_recall_at_1pct']:.3f} n_feat={res.get('n_features')} "
              f"({time.time() - t0:.0f}s)", flush=True)

    # 1. Feature groups, one at a time on top of the baseline (XGBoost, fixed params).
    feature_sets = {
        "base": ("Spark features + raw fields", d.cols()),
        "d_norm_replace": ("raw D columns replaced by day - Dn", d.cols(include=["d_norm"], drop=["d_raw"])),
        "d_norm_add": ("+ day - Dn alongside raw D", d.cols(include=["d_norm"])),
        "uid": ("+ card-level (UID) aggregates", d.cols(include=["uid"])),
        "graph": ("+ device / card1 graph features", d.cols(include=["graph"])),
        "id": ("+ numeric identity fields id_01-11", d.cols(include=["id"])),
        "v_all": ("+ all 339 V columns", d.cols(include=["v"])),
    }
    for name, (desc, cols) in feature_sets.items():
        if todo(name):
            res, _, _ = run_xgb(d, cols)
            record(name, desc, res)

    if todo("v_reduced"):
        v_keep = reduce_v_columns(d)
        res, _, _ = run_xgb(d, d.cols() + v_keep)
        record("v_reduced", f"+ V columns reduced to {len(v_keep)} (NaN-group + correlation)", res,
               v_keep=v_keep)

    # 2. Greedy forward combination of the groups that helped on their own, best first.
    base_cols, base = d.cols(), results["base"]["valid_pr_auc"]
    candidates = {
        "d_norm": ("d_norm_add", lambda: [c for c in d.cols(include=["d_norm"]) if c not in base_cols]),
        "uid": ("uid", lambda: [c for c in d.cols(include=["uid"]) if c not in base_cols]),
        "graph": ("graph", lambda: [c for c in d.cols(include=["graph"]) if c not in base_cols]),
        "id": ("id", lambda: [c for c in d.cols(include=["id"]) if c not in base_cols]),
        "v": ("v_reduced", lambda: results["v_reduced"]["v_keep"]),
    }
    if todo("combined"):
        helpful = sorted([g for g, (exp, _) in candidates.items() if results[exp]["valid_pr_auc"] > base],
                         key=lambda g: -results[candidates[g][0]]["valid_pr_auc"])
        cols, best, kept, best_res = base_cols, base, [], results["base"]
        for g in helpful:
            trial = cols + candidates[g][1]()
            res, _, _ = run_xgb(d, trial)
            print(f"  greedy +{g}: {res['valid_pr_auc']:.4f} (best so far {best:.4f})", flush=True)
            if res["valid_pr_auc"] > best:
                cols, best, kept, best_res = trial, res["valid_pr_auc"], kept + [g], res
        record("combined", "greedy combination: base + " + (" + ".join(kept) or "nothing"),
               {k: best_res[k] for k in ("valid_pr_auc", "valid_roc_auc", "valid_recall_at_1pct",
                                         "n_features", "n_trees")},
               groups=kept, columns=cols)

    best_cols = results["combined"]["columns"]

    # 3. Time-consistency feature selection on the combined set.
    if todo("time_consistent"):
        tc = time_consistency(d, best_cols)
        dropped = [c for c, auc in tc.items() if auc < 0.5]
        res, _, _ = run_xgb(d, [c for c in best_cols if c not in dropped])
        record("time_consistent", f"combined - {len(dropped)} time-inconsistent features", res,
               dropped=dropped, auc_out_of_time=tc)

    # 4. Card-sequence embeddings (from model/sequence_model.py) on top of the combined set.
    seq_cols = [c for c in d.X.columns if re.match(GROUPS["seq"], c)]
    if seq_cols and todo("seq"):
        res, _, _ = run_xgb(d, best_cols + seq_cols)
        record("seq", f"combined + {len(seq_cols)}-dim card-sequence embedding", res)

    # 5. Model alternatives on the combined set.
    if todo("xgb_no_reweight"):
        res, _, _ = run_xgb(d, best_cols, spw=False)
        record("xgb_no_reweight", "combined, XGBoost without scale_pos_weight", res)

    if todo("lightgbm"):
        import lightgbm as lgb
        params = dict(n_estimators=4000, learning_rate=0.05, num_leaves=255, min_child_samples=50,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                      random_state=SEED, verbose=-1)
        inner, es = d.fit_inner, d.es
        m = lgb.LGBMClassifier(**params)
        m.fit(d.X.loc[inner, best_cols], d.y[inner], eval_set=[(d.X.loc[es, best_cols], d.y[es])],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(150, verbose=False)])
        n = int(m.best_iteration_)
        m = lgb.LGBMClassifier(**{**params, "n_estimators": n}).fit(d.X.loc[d.train, best_cols], d.y[d.train])
        s = m.predict_proba(d.X.loc[d.valid, best_cols])[:, 1]
        record("lightgbm", "combined, LightGBM", {**valid_metrics(d.y[d.valid], s),
                                                  "n_features": len(best_cols), "n_trees": n})

    if todo("ebm"):
        from interpret.glassbox import ExplainableBoostingClassifier
        # Glass-box model on the 40 most important features (EBMs scale poorly with width).
        model, _ = fit_xgb(d, best_cols)
        imp = pd.Series(model.feature_importances_, index=best_cols).sort_values(ascending=False)
        top = list(imp.index[:40])
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(np.flatnonzero(d.train), size=min(250_000, d.train.sum()), replace=False))
        ebm = ExplainableBoostingClassifier(interactions=10, outer_bags=4, random_state=SEED, n_jobs=-1)
        ebm.fit(d.X.iloc[idx][top], d.y[idx])
        s = ebm.predict_proba(d.X.loc[d.valid, top])[:, 1]
        record("ebm", "Explainable Boosting Machine, top-40 features, 250K-row sample",
               {**valid_metrics(d.y[d.valid], s), "n_features": len(top), "n_trees": ""})

    # 5b. Where does the gain come from? Cards already seen in training vs. cards new in validation.
    if todo("analysis_seen_cards"):
        seen = d.df["card_id"].isin(set(d.df.loc[d.train, "card_id"])).to_numpy()[d.valid]
        y_val = d.y[d.valid]
        out = {"share_valid_rows_seen": float(seen.mean()),
               "fraud_rate_seen": float(y_val[seen].mean()), "fraud_rate_new": float(y_val[~seen].mean())}
        for name, cols in (("base", d.cols()), ("combined", best_cols)):
            _, _, s_val = run_xgb(d, cols)
            out[name] = {"seen_cards_pr_auc": float(average_precision_score(y_val[seen], s_val[seen])),
                         "new_cards_pr_auc": float(average_precision_score(y_val[~seen], s_val[~seen]))}
        results["analysis_seen_cards"] = out
        save_results(results)
        print(f"[analysis_seen_cards] {json.dumps(out)}", flush=True)

    # 6. Label delay: at deployment (start of validation) chargebacks for the last 30 days of
    #    training are not in yet, so those rows can't be used. Measures the realistic cost.
    if todo("label_delay_30d"):
        cutoff = d.dt[d.train].max() - 30 * 86400
        res, _, _ = run_xgb(d, best_cols, train_mask=d.train & (d.dt <= cutoff))
        record("label_delay_30d", "combined, trained without the last 30 days (labels not yet known)", res)

    # 7. Write the winning feature configuration for model/train.py (chosen on validation only).
    options = {k: results[k]["valid_pr_auc"] for k in ("combined", "time_consistent", "seq") if k in results}
    winner = max(options, key=options.get)
    groups = [g for g in results["combined"]["groups"] if g != "v"]
    cfg = {
        "chosen_by": f"model/experiments.py: '{winner}' had the best validation PR-AUC "
                     f"({options[winner]:.4f}) among {sorted(options)}",
        "groups": groups + (["seq"] if winner == "seq" else []),
        "drop_groups": [],
        "extra_columns": results["v_reduced"]["v_keep"] if "v" in results["combined"]["groups"] else [],
        "exclude_columns": results["time_consistent"]["dropped"] if winner == "time_consistent" else [],
    }
    FEATURE_SET.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {FEATURE_SET}: {cfg['chosen_by']}")

    # 8. Winners' per-card prediction averaging, made causal. The 1st-place solution averaged
    #    predictions over every transaction of a UID (including future ones); here each validation
    #    score is blended with the mean score of that card's transactions so far in the scoring
    #    period, including the current one. Train-period scores are in-sample, so they're not used.
    if todo("card_score_avg"):
        cols = production_columns(d.X.columns)
        res, _, s = run_xgb(d, cols)
        v = pd.DataFrame({"card_id": d.df.loc[d.valid, "card_id"].to_numpy(), "s": s})  # time order
        g = v.groupby("card_id")["s"]
        running = (g.cumsum() / (g.cumcount() + 1)).to_numpy()
        y_val = d.y[d.valid]
        by_w = {w: valid_metrics(y_val, (1 - w) * s + w * running) for w in (0.0, 0.25, 0.5, 0.75, 1.0)}
        best_w = max(by_w, key=lambda w: by_w[w]["valid_pr_auc"])
        record("card_score_avg", f"final feature set, score blended with the card's running mean "
               f"score (weight {best_w})", {**by_w[best_w], "n_features": len(cols), "n_trees": res["n_trees"]},
               weight=best_w, by_weight={str(w): m["valid_pr_auc"] for w, m in by_w.items()})

    print((REPORTS / "experiments.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
