"""Pick a test-period transaction and see its fraud score and SHAP explanation.

    bash run.sh app      (after `bash run.sh all`)
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.common import ALERT_RATE, ARTIFACTS, REVIEW_COST, feature_frame, load_model_input  # noqa: E402

st.set_page_config(page_title="Fraud score explorer", layout="wide")


@st.cache_resource
def load():
    meta = joblib.load(ARTIFACTS / "meta.joblib")
    booster = xgb.Booster()
    booster.load_model(ARTIFACTS / "xgb.json")
    df = load_model_input()
    df = df[df["split"] == "test"].reset_index(drop=True)
    X, _ = feature_frame(df, meta["categories"])
    X = X[meta["feature_names"]]
    preds = pd.read_parquet(ARTIFACTS / "predictions.parquet")
    df = df.merge(preds[["transaction_id", "score_xgb", "prob_xgb"]], on="transaction_id")
    alert_cutoff = np.quantile(df["score_xgb"], 1 - ALERT_RATE)
    return booster, X, df, alert_cutoff


booster, X, df, alert_cutoff = load()

st.title("Fraud score explorer")
st.caption(f"Test period only ({len(df):,} transactions). The model has never seen these days. "
           f"Alert budget: top {ALERT_RATE:.0%} of transactions by score.")

subsets = {
    "Highest-scored transactions": df.sort_values("score_xgb", ascending=False).head(200),
    "Fraud the model caught": df[(df["is_fraud"] == 1) & (df["score_xgb"] >= alert_cutoff)],
    "Fraud the model missed": df[(df["is_fraud"] == 1) & (df["score_xgb"] < alert_cutoff)],
    "False alarms": df[(df["is_fraud"] == 0) & (df["score_xgb"] >= alert_cutoff)],
    "Random legitimate": df[df["is_fraud"] == 0].sample(200, random_state=0),
}
left, right = st.columns([1, 2])
with left:
    subset = st.selectbox("Show", list(subsets))
    pool = subsets[subset]
    typed = st.text_input("…or enter a TransactionID")
    if typed.strip().isdigit() and int(typed) in set(df["transaction_id"]):
        txn_id = int(typed)
    else:
        txn_id = st.selectbox(
            f"Transaction ({len(pool):,} in this group)", pool["transaction_id"].head(500).tolist(),
            format_func=lambda t: f"{t}  ·  ${df.loc[df.transaction_id == t, 'amount'].iat[0]:,.2f}",
        )

row_idx = df.index[df["transaction_id"] == txn_id][0]
row = df.loc[row_idx]
x = X.iloc[[row_idx]]
flagged = row["score_xgb"] >= alert_cutoff
pct = (df["score_xgb"] < row["score_xgb"]).mean()

with left:
    st.metric("Calibrated fraud probability", f"{row['prob_xgb']:.1%}")
    st.metric("Score percentile in test period", f"{pct:.2%}")
    st.metric("Amount", f"${row['amount']:,.2f}")
    st.write(f"**Top-1% alert:** {'🚩 flagged for review' if flagged else 'not flagged'}")
    ev = "flag" if row["prob_xgb"] * row["amount"] > (1 - row["prob_xgb"]) * REVIEW_COST else "pass"
    st.write(f"**Expected-cost rule** (p·amount vs (1−p)·${REVIEW_COST:.0f}): {ev}")
    st.write(f"**Actual label:** {'fraud' if row['is_fraud'] else 'legitimate'}")

with right:
    contribs = booster.predict(xgb.DMatrix(x), pred_contribs=True)[0]
    expl = shap.Explanation(contribs[:-1], base_values=contribs[-1], data=x.to_numpy()[0],
                            feature_names=list(X.columns))
    st.subheader("Why this score (SHAP, log-odds)")
    shap.plots.waterfall(expl, max_display=12, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

    top = pd.DataFrame({"feature": X.columns, "value": x.to_numpy()[0], "shap": contribs[:-1]})
    top = top.reindex(top["shap"].abs().sort_values(ascending=False).index).head(15)
    st.dataframe(top, hide_index=True, width="stretch")
