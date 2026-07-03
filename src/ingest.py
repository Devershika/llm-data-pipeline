import os
import pandas as pd

# File paths
RAW_PATH = "data/raw/Ecommerce_Sales_Data_2024_2025.csv"
OUT_PATH = "data/processed/orders.parquet"


def ingest() -> pd.DataFrame:
    """
    Ingest raw ecommerce sales data.

    Steps:
    1. Check if input file exists.
    2. Load CSV.
    3. Convert Order Date to datetime.
    4. Print dataset sanity checks.
    5. Create processed directory if needed.
    6. Save cleaned data as Parquet.
    """

    # -----------------------------
    # Check if input file exists
    # -----------------------------
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"Raw data file not found: {RAW_PATH}"
        )

    # -----------------------------
    # Load CSV
    # -----------------------------
    df = pd.read_csv(RAW_PATH)

    # -----------------------------
    # Convert date column
    # -----------------------------
    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        format="%Y-%m-%d"
    )

    # -----------------------------
    # Sanity checks
    # -----------------------------
    print("\n========== DATA SUMMARY ==========")
    print(f"Rows    : {len(df)}")
    print(f"Columns : {len(df.columns)}")

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nNull Values:")
    print(df.isnull().sum())

    print("\nDate Range:")
    print(f"Start : {df['Order Date'].min().date()}")
    print(f"End   : {df['Order Date'].max().date()}")

    # -----------------------------
    # Create output directory
    # -----------------------------
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    # -----------------------------
    # Save as Parquet
    # -----------------------------
    df.to_parquet(OUT_PATH, index=False)

    print(f"\nProcessed data saved to:\n{OUT_PATH}")

    return df


if __name__ == "__main__":
    ingest()



