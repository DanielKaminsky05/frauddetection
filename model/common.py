"""Shared paths, data loading, feature preparation and chart styling."""

import os
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()
WAREHOUSE = DATA_DIR / "warehouse.duckdb"
ARTIFACTS = REPO_ROOT / "artifacts"
REPORTS = REPO_ROOT / "reports"

# Never fed to the model: keys, label, split, raw timestamps, and high-cardinality strings
# (those are represented by their point-in-time frequency encodings instead).
NON_FEATURES = {
    "transaction_id", "is_fraud", "split", "card_id", "transaction_dt", "transaction_day",
    "transaction_ts", "p_emaildomain", "r_emaildomain", "device_info",
}
CATEGORICAL = ["product_cd", "card_network", "card_type", "device_type"]

# Business assumptions for the dollar view.
REVIEW_COST = 5.0       # analyst time per alert, $
ALERT_RATE = 0.01       # review budget: top 1% of transactions

# Chart styling (validated reference palette; see README for the colour roles).
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SERIES = {"xgb": "#2a78d6", "lr": "#eb6834", "xgb_unweighted": "#1baf7a"}
STATUS_CRITICAL, STATUS_GOOD = "#d03b3b", "#0ca30c"


def load_model_input() -> pd.DataFrame:
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        return con.execute("select * from fct_model_input order by transaction_dt, transaction_id").df()


def feature_frame(df: pd.DataFrame, categories: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Numeric feature matrix. Low-cardinality categoricals are one-hot encoded with the
    category list learned on train, so valid/test never introduce new columns."""
    if categories is None:
        train = df[df["split"] == "train"]
        categories = {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORICAL}
    X = df[[c for c in df.columns if c not in NON_FEATURES and c not in CATEGORICAL]].astype("float32")
    for col, cats in categories.items():
        for cat in cats:
            X[f"{col}={cat}"] = (df[col] == cat).astype("float32")
    return X, categories


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")


def new_figure(w: float = 7, h: float = 4.5):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def save(fig, name: str) -> None:
    REPORTS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(REPORTS / name, facecolor=fig.get_facecolor())
    plt.close(fig)


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))
