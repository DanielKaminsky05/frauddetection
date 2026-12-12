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
    + [f"V{i}" for i in range(1, 340)]
    + [f"id_{i:02d}" for i in range(1, 12)]
)
# Identity fields combined into a device fingerprint for the graph features (not passed through).
FINGERPRINT = ["DeviceInfo", "id_30", "id_31", "id_33", "id_19", "id_20"]
# D-columns that are "days since X"; day - Dn turns them into a fixed start date (IEEE-CIS 1st place).
D_NORMALIZE = [1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15]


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
    device_key = F.coalesce(F.col("DeviceInfo"), F.concat(F.lit("none_"), F.col("TransactionID").cast("string")))
    by_device = Window.partitionBy(device_key).orderBy("TransactionDT").rangeBetween(-DAY, -1)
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
    """Point-in-time frequency encoding: share of the previous 7 days' transactions with this value.

    A global value_counts() would leak the test period. An expanding (all-history) share avoids
    the leak but converges over time, so it turns into a disguised clock the model can split on.
    A trailing window is stationary and also picks up sudden bursts (e.g. a new email domain).
    """
    # Counted per (value, day) and summed over the previous 7 *full* days. A row-level sliding
    # range window would re-scan every row in the frame (Spark can't retract), which is quadratic.
    prev_7_days = Window.orderBy("transaction_day").rangeBetween(-7, -1)
    daily_total = (
        df.groupBy("transaction_day").count()
        .withColumn("_total_7d", F.sum("count").over(prev_7_days))
        .select("transaction_day", "_total_7d")
    )
    df = df.join(F.broadcast(daily_total), "transaction_day", "left")
    for col in FREQ_ENCODE:
        w = Window.partitionBy(col).orderBy("transaction_day").rangeBetween(-7, -1)
        daily = (
            df.where(F.col(col).isNotNull()).groupBy(col, "transaction_day").count()
            .withColumn("_value_7d", F.sum("count").over(w))
            .select(col, "transaction_day", "_value_7d")
        )
        df = (
            df.join(daily, [col, "transaction_day"], "left")
            .withColumn(
                f"freq_{col.lower()}",
                F.when(F.col(col).isNotNull() & (F.col("_total_7d") > 0),
                       F.coalesce(F.col("_value_7d"), F.lit(0)) / F.col("_total_7d")),
            )
            .drop("_value_7d")
        )
    return df.drop("_total_7d")


def add_d_normalized(df):
    """Raw D-columns grow with time ("days since first seen"), so a model trained on early months
    sees different ranges than it will in production. day - Dn is constant per card instead."""
    for n in D_NORMALIZE:
        df = df.withColumn(f"d{n}_norm", F.col("transaction_day") - F.col(f"D{n}"))
    return df


def add_uid_aggregations(df):
    """Card-level means of the anonymised C/M/D fields, as in the IEEE-CIS winning solution.

    The winners aggregated over the full train+test data (transductive). Here every aggregate is
    an expanding mean over the card's *previous* transactions only, so it is usable in production.
    """
    past = Window.partitionBy("card_id").orderBy("TransactionDT", "TransactionID").rowsBetween(
        Window.unboundedPreceding, -1)
    aggs = {f"uid_c{i}_mean": F.avg(f"C{i}") for i in range(1, 15)}
    for i in (1, 2, 3, 5, 6, 7, 8, 9):
        aggs[f"uid_m{i}_mean"] = F.avg(F.when(F.col(f"M{i}") == "T", 1.0).when(F.col(f"M{i}") == "F", 0.0))
    aggs["uid_dist1_mean"] = F.avg("dist1")
    for n in (4, 10, 15):
        aggs[f"uid_d{n}_norm_mean"] = F.avg(f"d{n}_norm")
    aggs["uid_d15_norm_std"] = F.stddev_samp("d15_norm")
    for name, expr in aggs.items():
        df = df.withColumn(name, expr.over(past))
    return df


def add_graph_features(df):
    """Point-in-time entity-graph features: how many distinct cards share a device fingerprint or a
    card1 value, and how fast new cards are appearing on a device (a classic fraud-ring signal).

    Distinct counts use a "first time this (entity, card) pair appears" flag summed over the entity's
    history, which is linear-time (collect_set over large partitions would be quadratic).
    """
    fp = F.when(F.col("DeviceInfo").isNotNull() | F.col("id_19").isNotNull(),
                F.concat_ws("|", *[F.coalesce(F.col(c).cast("string"), F.lit("")) for c in FINGERPRINT]))
    # Rows without a fingerprint get a unique key so they don't form one huge window partition.
    df = df.withColumn("_fp", F.coalesce(fp, F.concat(F.lit("none_"), F.col("TransactionID").cast("string"))))
    df = df.withColumn("_has_fp", fp.isNotNull())
    order = ["TransactionDT", "TransactionID"]

    def first_pair(entity):
        w = Window.partitionBy(entity, "card_id").orderBy(*order)
        return (F.row_number().over(w) == 1).cast("int")

    df = df.withColumn("_fp_first", first_pair("_fp")).withColumn("_c1_first", first_pair("card1"))
    fp_hist = Window.partitionBy("_fp").orderBy(*order).rowsBetween(Window.unboundedPreceding, 0)
    fp_7d = Window.partitionBy("_fp").orderBy("TransactionDT").rangeBetween(-7 * DAY, -1)
    c1_hist = Window.partitionBy("card1").orderBy(*order).rowsBetween(Window.unboundedPreceding, 0)
    has_fp = F.col("_has_fp")
    df = (
        df.withColumn("fp_n_cards_so_far", F.when(has_fp, F.sum("_fp_first").over(fp_hist)))
        .withColumn("fp_txn_count_7d", F.when(has_fp, F.count("*").over(fp_7d)))
        .withColumn("fp_new_cards_7d", F.when(has_fp, F.coalesce(F.sum("_fp_first").over(fp_7d), F.lit(0))))
        .withColumn("card1_n_cards_so_far", F.sum("_c1_first").over(c1_hist))
    )
    card_hist = Window.partitionBy("card_id").orderBy(*order).rowsBetween(Window.unboundedPreceding, 0)
    df = df.withColumn("card_max_fp_cards_so_far", F.max("fp_n_cards_so_far").over(card_hist))
    return df.drop("_fp", "_has_fp", "_fp_first", "_c1_first")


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

    df = raw.select(*PASSTHROUGH, *[c for c in FINGERPRINT if c not in PASSTHROUGH])
    df = add_card_id(df)
    df = add_velocity(df)
    df = add_amount_history(df)
    df = add_recency(df)
    df = add_newness(df)
    df = add_frequency_encoding(df)
    df = add_time_and_amount(df)
    df = add_d_normalized(df)
    df = add_uid_aggregations(df)
    df = add_graph_features(df)
    df = df.drop(*[c for c in FINGERPRINT if c not in PASSTHROUGH])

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
