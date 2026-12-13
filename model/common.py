"""Shared paths, data loading, feature preparation and chart styling."""

import json
import os
import re
import shutil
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
CATEGORICAL = ["product_cd", "card_network", "card_type", "device_type", "m4"]

# Optional feature groups (matched on column name). Everything else is the baseline feature set.
# model/feature_set.json lists the groups the production model uses; model/experiments.py picks them.
FEATURE_GROUPS = {
    "d_raw": r"^d\d+$",
    "d_norm": r"^d\d+_norm$",
    "uid": r"^uid_",
    "v": r"^v\d+$",
    "id": r"^id_\d+$",
    "graph": r"^(fp_|card1_n_cards|card_max_fp)",
    "seq": r"^seq_",
}
FEATURE_SET = REPO_ROOT / "model" / "feature_set.json"


def group_of(col: str) -> str | None:
    return next((g for g, pat in FEATURE_GROUPS.items() if re.search(pat, col)), None)


def select_columns(columns, include=(), drop=(), extra=(), exclude=()) -> list[str]:
    """Baseline columns (outside FEATURE_GROUPS, plus raw D columns unless dropped), the included
    groups, and any extra individual columns (e.g. a reduced subset of V columns)."""
    groups = set(include) | ({"d_raw"} - set(drop))
    extra, exclude = set(extra), set(exclude)
    return [c for c in columns
            if (group_of(c) is None or group_of(c) in groups or c in extra) and c not in exclude]


def production_columns(columns) -> list[str]:
    cfg = json.loads(FEATURE_SET.read_text(encoding="utf-8")) if FEATURE_SET.exists() else {}
    return select_columns(columns, cfg.get("groups", []), cfg.get("drop_groups", []),
                          cfg.get("extra_columns", []), cfg.get("exclude_columns", []))

# XGBoost device: set XGB_DEVICE=cpu|cuda, otherwise use the GPU when an NVIDIA driver is present.
XGB_DEVICE = os.environ.get("XGB_DEVICE") or ("cuda" if shutil.which("nvidia-smi") else "cpu")

# Business assumptions for the dollar view.
REVIEW_COST = 5.0       # analyst time per alert, $
ALERT_RATE = 0.01       # review budget: top 1% of transactions

# Chart styling (validated reference palette; see README for the colour roles).
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SERIES = {"xgb": "#2a78d6", "lr": "#eb6834", "xgb_unweighted": "#1baf7a"}
STATUS_CRITICAL, STATUS_GOOD = "#d03b3b", "#0ca30c"


def load_model_input() -> pd.DataFrame:
    """fct_model_input from the dbt warehouse, plus card-sequence embeddings if they've been built
    (model/sequence_model.py writes them; they are only used if model/feature_set.json asks)."""
    # Cast doubles to float in DuckDB so the ~500-column table never exists in float64 in pandas
    # (halves peak memory); no feature here needs double precision.
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        cols = con.execute("describe fct_model_input").fetchall()
        select = ", ".join(
            f'cast("{name}" as float) as "{name}"'
            if dtype == "DOUBLE" and name not in ("amount", "transaction_dt") else f'"{name}"'
            for name, dtype, *_ in cols)
        df = con.execute(f"select {select} from fct_model_input "
                         "order by transaction_dt, transaction_id").df()
    seq_path = ARTIFACTS / "seq_embeddings.parquet"
    if seq_path.exists():
        df = df.merge(pd.read_parquet(seq_path), on="transaction_id", how="left")
    return df


def feature_frame(df: pd.DataFrame, categories: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Numeric feature matrix. Low-cardinality categoricals are one-hot encoded with the
    category list learned on train, so valid/test never introduce new columns."""
    if categories is None:
        train = df[df["split"] == "train"]
        categories = {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORICAL}
    X = df[[c for c in df.columns if c not in NON_FEATURES and c not in CATEGORICAL]].astype("float32")
    for col, cats in categories.items():
        for cat in cats:
            X[f"{col}={cat}".lower()] = (df[col] == cat).astype("float32")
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
