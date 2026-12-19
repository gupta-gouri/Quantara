import yfinance as yf
import pandas as pd
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Instrument configuration
TICKER = "^NSEI"
START_DATE = "2015-01-01"


def download_market_data():
    print("Downloading NIFTY 50 historical data...")
    data = yf.download(
        TICKER,
        start=START_DATE,
        auto_adjust=True,
        progress=False,
        multi_level_index=False  # Prevents MultiIndex columns altogether
    )

    # Guard against None as well as an empty DataFrame
    if data is None or data.empty:
        raise ValueError("No market data downloaded. Check your internet connection or upgrade yfinance.")

    # Fallback MultiIndex handling (for older yfinance versions)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.index.name = "Date"

    # Basic validation
    required_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]
    missing = set(required_columns) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Save original downloaded data
    output_path = RAW_DATA_DIR / "nifty50_raw.csv"
    data.to_csv(output_path)

    print(f"Data saved to: {output_path}")
    print(f"Dataset shape: {data.shape}")
    return data


if __name__ == "__main__":
    df = download_market_data()
    print("\nFirst five records:")
    print(df.head())
    print("\nDataset information:")
    print(df.info())
