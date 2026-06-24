"""
Data acquisition module for gold and Bitcoin daily closing prices.
Downloads from Yahoo Finance and stores locally as CSV files.
"""
import os
import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
GOLD_CSV = os.path.join(DATA_DIR, "gold_prices.csv")
BTC_CSV = os.path.join(DATA_DIR, "btc_prices.csv")

START_DATE = "2016-01-01"
END_DATE = "2021-09-11"  # yfinance exclusive upper bound -> up to 2021-09-10


def download_prices(ticker: str, start: str, end: str) -> pd.Series:
    """Download daily closing prices from Yahoo Finance.

    Parameters
    ----------
    ticker : str  Yahoo Finance ticker symbol.
    start  : str  Start date (YYYY-MM-DD), inclusive.
    end    : str  End date (YYYY-MM-DD), exclusive upper bound for yfinance.

    Returns
    -------
    pd.Series  Closing prices indexed by date.
    """
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    series = df["Close"].sort_index()

    # Forward-fill missing values and document gaps
    n_missing = series.isna().sum()
    if n_missing > 0:
        print(f"[{ticker}] Forward-filling {n_missing} missing value(s).")
        series = series.ffill()

    # Validate: no zero or negative prices
    assert (series > 0).all(), f"[{ticker}] Non-positive prices detected!"
    assert series.isna().sum() == 0, f"[{ticker}] NaN values remain after ffill!"

    return series


def load_or_download(ticker: str, csv_path: str, start: str = START_DATE,
                     end: str = END_DATE) -> pd.Series:
    """Load from CSV cache or download and cache.

    Parameters
    ----------
    ticker   : str  Yahoo Finance ticker.
    csv_path : str  Path to local CSV cache file.
    start    : str  Start date.
    end      : str  End date (exclusive for yfinance).

    Returns
    -------
    pd.Series  Closing prices indexed by date (DatetimeIndex).
    """
    if os.path.exists(csv_path):
        print(f"Loading {ticker} prices from cache: {csv_path}")
        series = pd.read_csv(csv_path, index_col=0, parse_dates=True)["Close"]
    else:
        print(f"Downloading {ticker} prices from Yahoo Finance …")
        series = download_prices(ticker, start, end)
        series.to_frame(name="Close").to_csv(csv_path)
        print(f"Saved to {csv_path}")

    series.index = pd.to_datetime(series.index)
    if hasattr(series.index, 'tz') and series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series


def get_gold_prices(start: str = START_DATE, end: str = END_DATE) -> pd.Series:
    """Return gold daily closing prices (GC=F, USD per troy ounce)."""
    return load_or_download("GC=F", GOLD_CSV, start, end)


def get_btc_prices(start: str = START_DATE, end: str = END_DATE) -> pd.Series:
    """Return Bitcoin daily closing prices (BTC-USD, USD)."""
    return load_or_download("BTC-USD", BTC_CSV, start, end)


def get_both_prices(start: str = START_DATE, end: str = END_DATE
                    ) -> dict[str, pd.Series]:
    """Return a dict with 'gold' and 'btc' price series."""
    return {"gold": get_gold_prices(start, end), "btc": get_btc_prices(start, end)}


if __name__ == "__main__":
    prices = get_both_prices()
    for name, s in prices.items():
        print(f"\n{name.upper()} — {len(s)} trading days "
              f"({s.index[0].date()} to {s.index[-1].date()})")
        print(s.describe().to_string())
