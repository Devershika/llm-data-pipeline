import json
import sys
from pyspark.sql import SparkSession

IN_PATH = "data/processed/orders_clean.parquet"
OUT_PATH = "data/processed/weekly_metrics.json"


def get_spark():
    return (
        SparkSession.builder
        .appName("LLMDataPipelineAgg")
        .master("local[*]")
        .getOrCreate()
    )


def aggregate(target_week: str = None):
    spark = get_spark()
    df = spark.read.parquet(IN_PATH)

    df.createOrReplaceTempView("orders")

    # If target_week is given, find that week + the one immediately before
    # it (for backfilling history). Otherwise default to the latest two
    # weeks in the data (normal "current run" behavior).
    if target_week:
        weeks_df = spark.sql(f"""
            SELECT DISTINCT year_week
            FROM orders
            WHERE year_week <= '{target_week}'
            ORDER BY year_week DESC
            LIMIT 2
        """)
    else:
        weeks_df = spark.sql("""
            SELECT DISTINCT year_week
            FROM orders
            ORDER BY year_week DESC
            LIMIT 2
        """)

    weeks = [row["year_week"] for row in weeks_df.collect()]

    if len(weeks) < 2:
        raise ValueError("Not enough distinct weeks in data to compare.")

    current_week, prior_week = weeks[0], weeks[1]
    print(f"Comparing current week: {current_week}  vs  prior week: {prior_week}")

    weekly_sql = f"""
        SELECT
            year_week,
            ROUND(SUM(Sales), 2)   AS total_revenue,
            ROUND(SUM(Profit), 2)  AS total_profit,
            COUNT(*)               AS order_count,
            COUNT(DISTINCT `Customer Name`) AS unique_customers
        FROM orders
        WHERE year_week IN ('{current_week}', '{prior_week}')
        GROUP BY year_week
    """
    weekly_rows = {row["year_week"]: row.asDict() for row in spark.sql(weekly_sql).collect()}

    current = weekly_rows[current_week]
    prior = weekly_rows[prior_week]

    region_sql = f"""
        SELECT Region, ROUND(SUM(Sales), 2) AS revenue
        FROM orders
        WHERE year_week = '{current_week}'
        GROUP BY Region
        ORDER BY revenue DESC
    """
    by_region = [row.asDict() for row in spark.sql(region_sql).collect()]

    category_sql = f"""
        SELECT Category, ROUND(SUM(Sales), 2) AS revenue
        FROM orders
        WHERE year_week = '{current_week}'
        GROUP BY Category
        ORDER BY revenue DESC
        LIMIT 5
    """
    top_categories = [row.asDict() for row in spark.sql(category_sql).collect()]

    if prior["total_revenue"] and prior["total_revenue"] != 0:
        revenue_change_pct = round(
            (current["total_revenue"] - prior["total_revenue"]) / prior["total_revenue"] * 100, 2
        )
    else:
        revenue_change_pct = None

    payload = {
        "current_week": current_week,
        "prior_week": prior_week,
        "current_week_metrics": current,
        "prior_week_metrics": prior,
        "revenue_change_pct": revenue_change_pct,
        "by_region": by_region,
        "top_categories": top_categories,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print(json.dumps(payload, indent=2, default=str))
    print(f"\nSaved metrics to {OUT_PATH}")

    spark.stop()
    return payload


if __name__ == "__main__":
    # Usage:
    #   python3 src/aggregate_sql.py           -> latest two weeks
    #   python3 src/aggregate_sql.py 2025-W30  -> backfill: 2025-W30 vs the week before it
    target = sys.argv[1] if len(sys.argv) > 1 else None
    aggregate(target)