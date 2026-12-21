"""Price download (yfinance) with ticker validation and a CSV path for offline use."""
from __future__ import annotations

import re

import pandas as pd

TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,15}$")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    need = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[need].apply(pd.to_numeric, errors="coerce").dropna()
    df = df[df["Close"] > 0]
    df.index = pd.to_datetime(df.index)
    return df[~df.index.duplicated()].sort_index()


def fetch(ticker: str, years: int = 5) -> pd.DataFrame:
    if not TICKER_RE.match(ticker or ""):
        raise ValueError("invalid ticker")
    import yfinance as yf
    df = yf.download(ticker, period=f"{int(years)}y", progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"no data for {ticker}")
    return clean(df)


def from_csv(path: str) -> pd.DataFrame:
    return clean(pd.read_csv(path, index_col=0, parse_dates=True))
