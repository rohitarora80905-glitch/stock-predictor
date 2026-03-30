# ============================================================
#  data_loader.py  –  Download, clean & enrich stock data
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import config


# ------------------------------------------------------------------
# Technical Indicators
# ------------------------------------------------------------------

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series,
          fast: int = 12, slow: int = 26, signal: int = 9
          ) -> tuple[pd.Series, pd.Series]:
    ema_fast   = series.ewm(span=fast, adjust=False).mean()
    ema_slow   = series.ewm(span=slow, adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _bollinger(series: pd.Series,
               period: int = 20, std: float = 2.0
               ) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid   = series.rolling(period).mean()
    sigma = series.rolling(period).std()
    upper = mid + std * sigma
    lower = mid - std * sigma
    return upper, mid, lower


# ------------------------------------------------------------------
# Main loader
# ------------------------------------------------------------------

def load_data(ticker: str = config.TICKER,
              start:  str = config.START_DATE,
              end:    str = config.END_DATE) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance, add technical indicators,
    drop NaN rows, and return a clean DataFrame.
    """
    print(f"[Data] Downloading {ticker} from {start} to {end} …")
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. "
                         "Check the symbol and date range.")

    # yfinance ≥ 0.2.18 returns a MultiIndex like ('Open','AAPL') for a
    # single ticker.  Flatten to plain column names so the rest of the code
    # can use simple string keys ('Open', 'Close', …).
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()

    # ------ derived price features ------
    df["Return"]       = df["Close"].pct_change()
    df["HL_Spread"]    = (df["High"] - df["Low"]) / df["Close"]
    df["OC_Spread"]    = (df["Close"] - df["Open"]) / df["Open"]
    df["Vol_MA10"]     = df["Volume"].rolling(10).mean()
    df["Vol_MA10"]    /= df["Vol_MA10"].max()          # normalise volume feature

    if config.USE_TECHNICAL:
        # RSI
        df["RSI"] = _rsi(df["Close"])

        # MACD
        df["MACD"], df["MACD_Signal"] = _macd(df["Close"])

        # Bollinger Bands — keep only %B (position within bands)
        bb_upper, bb_mid, bb_lower = _bollinger(df["Close"])
        df["BB_pct"] = (df["Close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)

        # SMA crossover features
        df["SMA_20"]  = df["Close"].rolling(20).mean()
        df["SMA_50"]  = df["Close"].rolling(50).mean()
        df["SMA_cross"] = df["SMA_20"] / (df["SMA_50"] + 1e-9) - 1

    # Drop any rows with NaN (from rolling windows)
    df.dropna(inplace=True)
    df.sort_index(inplace=True)

    print(f"[Data] Clean dataset shape: {df.shape}")
    return df
