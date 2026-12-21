"""Scale-free features computed ONLY from data available at the close of day t. Target: next-day log return."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["ret1", "ret5", "ret20", "vol20", "rsi14", "macd_hist", "bb_pos", "vol_z", "range_pct", "gap"]


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build(df: pd.DataFrame) -> pd.DataFrame:
    """df needs Open, High, Low, Close, Volume with a sorted DatetimeIndex. Returns features + `target` (next-day log return)."""
    c = df["Close"].astype(float)
    lr = np.log(c).diff()
    ema_f, ema_s = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema_f - ema_s
    sd = c.rolling(20).std()
    out = pd.DataFrame(index=df.index)
    out["ret1"], out["ret5"], out["ret20"] = lr, lr.rolling(5).sum(), lr.rolling(20).sum()
    out["vol20"] = lr.rolling(20).std()
    out["rsi14"] = rsi(c)
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c            # relative to price level
    out["bb_pos"] = (c - c.rolling(20).mean()) / (2 * sd.replace(0, np.nan))
    v = df["Volume"].astype(float)
    out["vol_z"] = (v - v.rolling(20).mean()) / v.rolling(20).std().replace(0, np.nan)
    out["range_pct"] = (df["High"] - df["Low"]) / c
    out["gap"] = np.log(df["Open"] / c.shift(1))
    out["target"] = lr.shift(-1)                                                      # the future: never a feature
    return out.replace([np.inf, -np.inf], np.nan)
