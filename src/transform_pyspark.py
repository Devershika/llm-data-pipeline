from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

IN_PATH = "data/processed/orders.parquet"
OUT_PATH = "data/processed/orders_clean.parquet"


def get_spark():
    return (
        SparkSession.builder
        .appName("LLMDataPipeline")
        .master("local[*]")
        .getOrCreate()
    )


def transform():
    spark = get_spark()
    df = spark.read.parquet(IN_PATH)

    df.printSchema()
    print(f"Row count before cleaning: {df.count():,}")

    # TODO 1: drop exact duplicate rows
    # dropDuplicates() with no arguments compares ALL columns — a row is only
    # dropped if every single value matches another row exactly.
    df = df.dropDuplicates()

    # TODO 2: cast "Order Date" to a proper date type
    # Parquet preserved the datetime64 type from pandas, but we cast explicitly
    # here anyway so the script doesn't silently break if the input format
    # ever changes (e.g. if someone re-ingests from a raw CSV directly into Spark).
    df = df.withColumn("Order Date", F.to_date(F.col("Order Date")))

    # TODO 3: create a "year_week" column combining year + week number
    # Capital "YYYY" = ISO week-based year (not calendar year) — this matters
    # at year boundaries where the last days of Dec can belong to week 1 of
    # the *next* year's ISO calendar. Using this avoids the bug we discussed:
    # week "3" from 2023 and week "3" from 2024 no longer collide.
    df = df.withColumn(
    "year_week",
    F.concat(F.year("Order Date"), F.lit("-W"), F.lpad(F.weekofyear("Order Date"), 2, "0")))

    # TODO 4: create a "year_month" column too (useful for a monthly view later)
    df = df.withColumn("year_month", F.date_format("Order Date", "yyyy-MM"))

    # TODO 5: create "profit_margin" = Profit / Sales, rounded to 3 decimals
    # Cast to DoubleType first in case Sales/Profit came through as something
    # else — safe guard against a division type error.
    df = df.withColumn("Sales", F.col("Sales").cast(DoubleType()))
    df = df.withColumn("Profit", F.col("Profit").cast(DoubleType()))
    df = df.withColumn("profit_margin", F.round(F.col("Profit") / F.col("Sales"), 3))

    # TODO 6: filter out the incomplete final month (2025-10)
    # We know from Day 1 exploration this month only has 18 rows (data cuts
    # off early) — including it would make "current period" metrics look
    # like a fake collapse in revenue that isn't real.
    # Exclude the most recent week — it's still "in progress" relative to the
    # data's cutoff date, so any comparison against it would be misleading.
    max_week = df.select(F.max("year_week")).first()[0]
    df = df.filter(F.col("year_week") != max_week)

    print(f"Clean row count after filtering: {df.count():,}")
    df.show(5, truncate=False)

    df.write.mode("overwrite").parquet(OUT_PATH)
    print(f"Saved transformed data to {OUT_PATH}")

    spark.stop()
    return OUT_PATH


if __name__ == "__main__":
    transform()