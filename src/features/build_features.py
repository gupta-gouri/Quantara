from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "nifty50_raw.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_PATH = OUTPUT_DIR / "nifty50_features.csv"

TRADING_DAYS = 252


# --------------------------------------------------
# 2. DATA LOADING
# --------------------------------------------------

def load_data(path=RAW_DATA_PATH):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    # Standardize column names
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
    )

    # Handle unnamed date index column
    if "date" not in df.columns:
        first_column = df.columns[0]
        parsed = pd.to_datetime(
            df[first_column],
            errors="coerce"
        )

        if parsed.notna().mean() > 0.95:
            df = df.rename(
                columns={first_column: "date"}
            )

    if "date" not in df.columns:
        raise ValueError("Date column not found.")

    # Parse dates and sort chronologically
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.sort_values("date").reset_index(drop=True)

    required_columns = [
        "open", "high", "low", "close", "volume"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def build_features(df):

    data = df.copy()

    # Validate closing prices
    if (data["close"].dropna() <= 0).any():
        raise ValueError(
            "Closing prices must be positive."
        )

    # A. Returns
    data["simple_return"] = (
        data["close"].pct_change()
    )

    data["log_return"] = np.log(
        data["close"] / data["close"].shift(1)
    )

    # B. Lagged returns
    data["return_lag_1"] = (
        data["log_return"].shift(1)
    )

    data["return_lag_5"] = (
        data["log_return"].shift(5)
    )

    # C. Rolling mean of log returns
    data["rolling_mean_5"] = (
        data["log_return"]
        .rolling(window=5)
        .mean()
    )

    # D. Rolling standard deviation
    data["rolling_std_5"] = (
        data["log_return"]
        .rolling(window=5)
        .std()
    )

    data["rolling_std_20"] = (
        data["log_return"]
        .rolling(window=20)
        .std()
    )

    # E. Five-observation price momentum
    data["momentum_5"] = (
        data["close"] / data["close"].shift(5) - 1
    )

    # F. Annualized 20-observation volatility
    data["volatility_20"] = (
        data["rolling_std_20"]
        * np.sqrt(TRADING_DAYS)
    )

    return data


# --------------------------------------------------
# 4. PIPELINE EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("QUANTARA | FEATURE ENGINEERING")
    print("=" * 55)

    # Load raw dataset
    df = load_data()

    print("\nRaw dataset loaded.")
    print("Original shape:", df.shape)

    # Generate features
    feature_df = build_features(df)

    print("\nFeature engineering completed.")

    # Create output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export feature dataset
    feature_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nProcessed dataset saved.")
    print("Location:", OUTPUT_PATH)

    print("\nFinal dataset shape:", feature_df.shape)

    print("\nGenerated features:")

    feature_columns = [
        "simple_return",
        "log_return",
        "return_lag_1",
        "return_lag_5",
        "rolling_mean_5",
        "rolling_std_5",
        "rolling_std_20",
        "momentum_5",
        "volatility_20"
    ]

    print(feature_columns)

    print("\nMissing values in generated features:")

    print(
        feature_df[feature_columns]
        .isnull()
        .sum()
    )

    print("\nFirst 10 observations:")

    print(
        feature_df[
            ["date", "close"] + feature_columns
        ].head(10)
    )

    print("\nQUANTARA feature pipeline completed.")


if __name__ == "__main__":
    main()
