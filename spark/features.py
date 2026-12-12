"""Point-in-time feature engineering with Spark window functions.

Every engineered feature for a transaction at time t only uses transactions strictly
before t (windows end at -1), so nothing here peeks into the future. The one exception
is "number of distinct devices/emails seen so far", which includes the current row;
that's information available at authorisation time.

Card ID
-------
IEEE-CIS doesn't ship a card/account ID. Following the standard Kaggle approach we
build one from:
    card1                       (card number fragment / issuer)
    addr1                       (billing region)
    floor(day - D1)             (D1 = "days since the card was first seen", so
                                 day - D1 is the card's constant start day)
Transactions sharing all three are treated as the same card. It isn't perfect
(collisions and splits both happen) but it's a far better entity than card1 alone.

Output: data/processed/features.parquet, one row per transaction.
"""

import time

from pyspark.sql import Window
from pyspark.sql import functions as F

from spark.session import DATA_DIR, get_spark

IN = DATA_DIR / "interim" / "transactions.parquet"
OUT = DATA_DIR / "processed" / "features.parquet"

HOUR, DAY = 3600, 86400
VELOCITY_WINDOWS = {"1h": HOUR, "24h": DAY, "7d": 7 * DAY}
FREQ_ENCODE = ["card1", "card_id", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo"]

# Raw columns carried through to the modelling layer as-is.
PASSTHROUGH = (
    ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
     "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "dist1",
     "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo", "has_identity"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"M{i}" for i in range(1, 10)]
)


def add_card_id(df):
    day = F.floor(F.col("TransactionDT") / DAY)
    start_day = F.floor(F.col("TransactionDT") / DAY - F.col("D1"))
    return df.withColumn(
        "card_id",
        F.concat_ws(
            "_",
            F.col("card1").cast("string"),
            F.coalesce(F.col("addr1").cast("int").cast("string"), F.lit("na")),
            F.coalesce(start_day.cast("string"), F.lit("na")),
        ),
    ).withColumn("transaction_day", day)


def add_velocity(df):
    """Count and amount per card over trailing 1h / 24h / 7d windows (excluding now)."""
    by_card = Window.partitionBy("card_id").orderBy("TransactionDT")
    for name, secs in VELOCITY_WINDOWS.items():
        w = by_card.rangeBetween(-secs, -1)
        df = (
            df.withColumn(f"card_txn_count_{name}", F.count("*").over(w))
            .withColumn(f"card_amt_sum_{name}", F.coalesce(F.sum("TransactionAmt").over(w), F.lit(0.0)))
        )
    # Device velocity: many cards hitting one device in a day is a classic fraud-ring signal.
    by_device = Window.partitionBy("DeviceInfo").orderBy("TransactionDT").rangeBetween(-DAY, -1)
    df = df.withColumn(
        "device_txn_count_24h",
        F.when(F.col("DeviceInfo").isNotNull(), F.count("*").over(by_device)),
    )
    return df


def add_amount_history(df):
    """Compare this amount to the card's own past behaviour."""
    past = Window.partitionBy("card_id").orderBy("TransactionDT").rowsBetween(Window.unboundedPreceding, -1)
    df = (
        df.withColumn("card_txn_count_prior", F.count("*").over(past))
        .withColumn("card_amt_mean_prior", F.avg("TransactionAmt").over(past))
        .withColumn("card_amt_std_prior", F.stddev_samp("TransactionAmt").over(past))
        .withColumn("card_amt_max_prior", F.max("TransactionAmt").over(past))
    )
    return (
        df.withColumn(
            "amt_zscore_card",
            F.when(
                (F.col("card_txn_count_prior") >= 2) & (F.col("card_amt_std_prior") > 0),
                (F.col("TransactionAmt") - F.col("card_amt_mean_prior")) / F.col("card_amt_std_prior"),
            ),
        )
        .withColumn("amt_to_card_mean", F.col("TransactionAmt") / F.col("card_amt_mean_prior"))
        .withColumn("amt_above_card_max", (F.col("TransactionAmt") > F.col("card_amt_max_prior")).cast("int"))
    )


def add_recency(df):
    w = Window.partitionBy("card_id").orderBy("TransactionDT")
    return df.withColumn("secs_since_last_card_txn", F.col("TransactionDT") - F.lag("TransactionDT").over(w))


def add_newness(df):
    """First time this card has been seen with a given device / email / address."""
    pairs = {
        "is_new_device_for_card": ("card_id", "DeviceInfo"),
        "is_new_p_email_for_card": ("card_id", "P_emaildomain"),
        "is_new_r_email_for_card": ("card_id", "R_emaildomain"),
        # addr1 is part of card_id, so measure address newness against the raw card1.
        "is_new_addr_for_card1": ("card1", "addr1"),
    }
    for name, (entity, attr) in pairs.items():
        w = Window.partitionBy(entity, attr).orderBy("TransactionDT", "TransactionID")
        df = df.withColumn(name, F.when(F.col(attr).isNotNull(), (F.row_number().over(w) == 1).cast("int")))

    so_far = Window.partitionBy("card_id").orderBy("TransactionDT").rowsBetween(Window.unboundedPreceding, 0)
    return (
        df.withColumn("card_n_devices_so_far", F.size(F.collect_set("DeviceInfo").over(so_far)))
        .withColumn("card_n_p_emails_so_far", F.size(F.collect_set("P_emaildomain").over(so_far)))
    )


def add_frequency_encoding(df):
    """Point-in-time frequency encoding: share of all prior transactions with this value.

    A plain global value_counts() would leak the future (it counts rows from the test
    period), so we use an expanding count instead.
    """
    df = df.withColumn("_global_prior", F.row_number().over(Window.orderBy("TransactionDT", "TransactionID")) - 1)
    for col in FREQ_ENCODE:
        w = Window.partitionBy(col).orderBy("TransactionDT", "TransactionID").rowsBetween(Window.unboundedPreceding, -1)
        df = df.withColumn(
            f"freq_{col.lower()}",
            F.when(F.col(col).isNotNull() & (F.col("_global_prior") > 0),
                   F.count("*").over(w) / F.col("_global_prior")),
        )
    return df.drop("_global_prior")


def add_time_and_amount(df):
    return (
        df.withColumn("hour_of_day", (F.floor(F.col("TransactionDT") / HOUR) % 24).cast("int"))
        .withColumn("day_of_week", (F.col("transaction_day") % 7).cast("int"))
        # Non-zero cents often means a currency conversion, i.e. a foreign purchase.
        .withColumn("amt_cents", F.round(F.col("TransactionAmt") - F.floor("TransactionAmt"), 3))
        .withColumn("log_amt", F.log1p("TransactionAmt"))
    )


def main() -> None:
    t0 = time.time()
    spark = get_spark("fraud-features")
    raw = spark.read.parquet(str(IN))

    df = raw.select(*PASSTHROUGH)
    df = add_card_id(df)
    df = add_velocity(df)
    df = add_amount_history(df)
    df = add_recency(df)
    df = add_newness(df)
    df = add_frequency_encoding(df)
    df = add_time_and_amount(df)

    df.orderBy("TransactionDT", "TransactionID").coalesce(4).write.mode("overwrite").parquet(str(OUT))

    out = spark.read.parquet(str(OUT))
    engineered = [c for c in out.columns if c not in PASSTHROUGH + ["card_id", "transaction_day"]]
    n = out.count()
    assert n == raw.count(), "feature step changed the row count"
    assert out.select("TransactionID").distinct().count() == n, "duplicate TransactionID"
    print(f"rows={n:,} engineered_features={len(engineered)} total_cols={len(out.columns)} "
          f"elapsed={time.time() - t0:.1f}s -> {OUT}")
    print("engineered:", ", ".join(engineered))
    spark.stop()


if __name__ == "__main__":
    main()
