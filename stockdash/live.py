"""Live price access: cache with a TTL, stale copy on provider outage, and freshness metadata.

Every request used to re-download years of history from Yahoo, which is slow and invites rate limiting. Now a
(ticker, years) pair is fetched at most once per TTL; if Yahoo fails, the last good copy is served and flagged.
"""
from __future__ import annotations

import os
import threading
import time

import pandas as pd

TTL_S = float(os.environ.get("PRICE_TTL_S", "900"))
MAX_ENTRIES = 64

_cache: dict[tuple, tuple[float, pd.DataFrame]] = {}
_lock = threading.Lock()


def freshness(df: pd.DataFrame, today: pd.Timestamp | None = None) -> dict:
    """Last bar date and how many business days old it is (a long weekend is normal; more is suspicious)."""
    today = (today or pd.Timestamp.now("UTC").tz_localize(None)).normalize()
    last = df.index[-1].normalize()
    lag = int(len(pd.bdate_range(last, today)) - 1) if today > last else 0
    return {"last_bar": str(last.date()), "business_days_old": lag, "stale_data": lag > 4}


def get(ticker: str, years: int, fetch, now: float | None = None) -> tuple[pd.DataFrame, dict]:
    key = (ticker.upper(), int(years))
    t = time.time() if now is None else now
    with _lock:
        hit = _cache.get(key)
    if hit and t - hit[0] < TTL_S:
        return hit[1], {"cache": "hit", "age_s": round(t - hit[0]), **freshness(hit[1])}
    try:
        df = fetch(ticker, years)
    except ValueError:
        raise                                   # bad ticker / no data: do not mask with an old copy
    except Exception as exc:
        if hit:
            return hit[1], {"cache": "stale", "age_s": round(t - hit[0]), "error": type(exc).__name__, **freshness(hit[1])}
        raise
    with _lock:
        if len(_cache) >= MAX_ENTRIES:
            _cache.pop(min(_cache, key=lambda k: _cache[k][0]))
        _cache[key] = (t, df)
    return df, {"cache": "miss", "age_s": 0, **freshness(df)}
