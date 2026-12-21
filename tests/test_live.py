import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stockdash import api, live
from tests.test_stockdash import prices


@pytest.fixture(autouse=True)
def clear():
    live._cache.clear()
    yield
    live._cache.clear()


def test_ttl_hit_then_refetch():
    calls = []
    f = lambda t, y: calls.append(1) or prices(300)
    _, m1 = live.get("aapl", 5, f, now=1000.0)
    _, m2 = live.get("AAPL", 5, f, now=1000.0 + live.TTL_S - 1)
    _, m3 = live.get("AAPL", 5, f, now=1000.0 + live.TTL_S + 1)
    assert (m1["cache"], m2["cache"], m3["cache"]) == ("miss", "hit", "miss") and len(calls) == 2


def test_stale_copy_on_outage_but_not_on_bad_ticker():
    live.get("AAPL", 5, lambda t, y: prices(300), now=0.0)

    def down(t, y):
        raise ConnectionError("down")

    df, m = live.get("AAPL", 5, down, now=live.TTL_S + 5)
    assert m["cache"] == "stale" and m["error"] == "ConnectionError" and len(df) == 300

    def bad(t, y):
        raise ValueError("no data")

    with pytest.raises(ValueError):
        live.get("AAPL", 5, bad, now=live.TTL_S + 5)
    with pytest.raises(ConnectionError):
        live.get("NEW", 5, down, now=1.0)


def test_freshness_counts_business_days():
    idx = pd.to_datetime(["2026-06-04", "2026-06-05"])       # Thu, Fri
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=idx)
    assert live.freshness(df, pd.Timestamp("2026-06-05"))["business_days_old"] == 0
    assert live.freshness(df, pd.Timestamp("2026-06-08"))["business_days_old"] == 1   # Monday, normal
    f = live.freshness(df, pd.Timestamp("2026-06-17"))
    assert f["stale_data"] and f["business_days_old"] == 8


def test_cache_is_bounded():
    for i in range(live.MAX_ENTRIES + 5):
        live.get(f"T{i}", 5, lambda t, y: prices(300), now=float(i))
    assert len(live._cache) == live.MAX_ENTRIES


def test_api_reports_data_meta(monkeypatch):
    n = []
    monkeypatch.setattr(api, "fetch", lambda t, y: n.append(1) or prices(900))
    c = TestClient(api.app)
    a = c.get("/forecast", params={"ticker": "AAPL"}).json()
    b = c.get("/forecast", params={"ticker": "AAPL"}).json()
    assert a["data"]["cache"] == "miss" and b["data"]["cache"] == "hit" and len(n) == 1
    assert "last_bar" in b["data"] and "stale_data" in b["data"]
