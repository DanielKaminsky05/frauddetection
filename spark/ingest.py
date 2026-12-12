"""Load the raw IEEE-CIS CSVs, join transaction + identity on TransactionID, write Parquet.

Output: data/interim/transactions.parquet (one row per transaction, ~590K rows).
"""

import time

from pyspark.sql import functions as F

from spark.session import DATA_DIR, get_spark

RAW = DATA_DIR / "raw"
OUT = DATA_DIR / "interim" / "transactions.parquet"


def main() -> None:
    t0 = time.time()
    spark = get_spark("fraud-ingest")

    read = spark.read.option("header", True).option("inferSchema", True)
    txn = read.csv(str(RAW / "train_transaction.csv"))
    ident = read.csv(str(RAW / "train_identity.csv"))

    # Identity column names differ between Kaggle's train (id_01) and test (id-01) files.
    ident = ident.toDF(*[c.replace("-", "_") for c in ident.columns])

    df = (
        txn.join(ident, on="TransactionID", how="left")
        .withColumn("has_identity", F.col("DeviceType").isNotNull() | F.col("id_01").isNotNull())
    )

    df.repartition(8).write.mode("overwrite").parquet(str(OUT))

    n_txn, n_ident = txn.count(), ident.count()
    written = spark.read.parquet(str(OUT))
    n_out = written.count()
    fraud_rate = written.agg(F.mean("isFraud")).first()[0]
    assert n_out == n_txn, f"join changed row count: {n_txn} -> {n_out}"

    print(f"transactions={n_txn:,} identity={n_ident:,} joined={n_out:,} "
          f"cols={len(written.columns)} fraud_rate={fraud_rate:.4f} "
          f"elapsed={time.time() - t0:.1f}s -> {OUT}")
    spark.stop()


if __name__ == "__main__":
    main()
