"""Download the IEEE-CIS Fraud Detection training tables from Kaggle into data/raw/.

Prerequisites:
  1. Accept the competition rules at https://www.kaggle.com/c/ieee-fraud-detection/rules
  2. Authenticate with any of: `kaggle auth login`, a token in ~/.kaggle/access_token or
     KAGGLE_API_TOKEN, or a legacy ~/.kaggle/kaggle.json.

Only the labelled training tables are used (train_transaction, train_identity);
Kaggle's test set has no labels, so we carve our own time-based test split.
"""

import os
import sys
import zipfile
from pathlib import Path

COMPETITION = "ieee-fraud-detection"
FILES = ["train_transaction.csv", "train_identity.csv"]
RAW_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "data")) / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in FILES if not (RAW_DIR / f).exists()]
    if not missing:
        print(f"Raw data already present in {RAW_DIR}")
        return

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("kaggle package not installed: pip install -r requirements.txt")

    api = KaggleApi()
    api.authenticate()
    for name in missing:
        print(f"Downloading {name} ...")
        api.competition_download_file(COMPETITION, name, path=str(RAW_DIR), quiet=False)
        zipped = RAW_DIR / f"{name}.zip"
        if zipped.exists():
            with zipfile.ZipFile(zipped) as zf:
                zf.extractall(RAW_DIR)
            zipped.unlink()
    print(f"Done: {sorted(p.name for p in RAW_DIR.glob('*.csv'))}")


if __name__ == "__main__":
    main()
