import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stockdash import data, evaluate as ev, features
from stockdash.llm import LLMConfig
from stockdash.report import Reporter


def prices(n=1500, seed=0, phi=0.0):
    """Synthetic OHLCV. phi > 0 gives returns with real day-to-day momentum (a genuine, learnable edge)."""
    r = np.random.default_rng(seed)
    ret = np.zeros(n)
    for t in range(1, n):
        ret[t] = phi * ret[t - 1] + r.normal(0, 0.01)
    close = 100 * np.exp(np.cumsum(ret))
    idx = pd.bdate_range("2018-01-01", periods=n)
    op = np.concatenate([[100], close[:-1]]) * (1 + r.normal(0, 0.002, n))
    hi, lo = np.maximum(op, close) * 1.004, np.minimum(op, close) * 0.996
    return pd.DataFrame({"Open": op, "High": hi, "Low": lo, "Close": close, "Volume": r.integers(1e6, 5e6, n)}, index=idx)


def test_no_lookahead_in_features():
    """Features at day t must not change if later rows are altered or removed."""
    df = prices(400)
    full = features.build(df)
    cut = 300
    trunc = features.build(df.iloc[:cut + 1])
    tampered = df.copy()
    tampered.iloc[cut + 1:, tampered.columns.get_loc("Close")] *= 5
    alt = features.build(tampered)
    cols = features.FEATURES
    pd.testing.assert_series_equal(full.iloc[cut][cols], trunc.iloc[cut][cols])
    pd.testing.assert_series_equal(full.iloc[cut][cols], alt.iloc[cut][cols])


def test_target_is_next_day_log_return():
    df = prices(60)
    f = features.build(df)
    assert f["target"].iloc[10] == pytest.approx(np.log(df["Close"].iloc[11] / df["Close"].iloc[10]))
    assert np.isnan(f["target"].iloc[-1])


def test_random_walk_shows_no_edge():
    res = ev.evaluate(prices(1500, seed=3))
    assert all(v["verdict"]["edge"] != "evidence of edge" for v in res.values())


def test_real_momentum_is_detected():
    s = ev.score(ev.walk_forward(features.build(prices(2200, seed=1, phi=0.35)), "ridge"))
    assert s["direction_p_value"] < 0.01 and s["beats_naive_mae"]
    assert ev.verdict(s)["edge"] in {"evidence of edge", "weak or unconfirmed"}


def test_walk_forward_only_predicts_the_future():
    f = features.build(prices(800))
    wf = ev.walk_forward(f, "ridge", min_train=250, step=21)
    assert wf.index.min() == f.dropna(subset=features.FEATURES + ["target"]).index[250]


def test_binomial_exact():
    assert ev.binom_p_two_sided(50, 100) == pytest.approx(1.0)
    assert ev.binom_p_two_sided(60, 100) == pytest.approx(0.0569, abs=0.001)
    assert ev.binom_p_two_sided(0, 0) == 1.0


def test_too_little_data():
    assert ev.score(pd.DataFrame({"pred": [0.1] * 5, "actual": [0.1] * 5}))["valid"] is False


def test_clean_and_ticker_validation():
    df = prices(50)
    df.columns = pd.MultiIndex.from_product([df.columns, ["AAPL"]])
    assert list(data.clean(df).columns) == ["Open", "High", "Low", "Close", "Volume"]
    with pytest.raises(ValueError):
        data.fetch("../etc/passwd")
    with pytest.raises(ValueError):
        data.clean(pd.DataFrame({"Close": [1.0]}))


def test_forecast_is_small_with_wide_interval():
    out = ev.latest_forecast(prices(900))
    lo, hi = out["interval_80pct"]
    assert abs(out["expected_log_return"]) < out["typical_daily_move"] and lo < 0 < hi


def test_reporter_rejects_llm_that_drops_verdict_or_gives_advice():
    res = ev.evaluate(prices(900, seed=2))
    bad = Reporter(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "Great model, you should buy now!"}'}).write("AAPL", res)
    assert bad["mode"] == "rules" and "not financial advice" in bad["disclaimer"].lower()
    verdict = next(iter(res.values()))["verdict"]["edge"]
    ok = Reporter(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "Result: %s overall."}' % verdict}).write("AAPL", res)
    assert ok["mode"] == "llm:m"


def test_api(monkeypatch):
    from stockdash import api
    monkeypatch.setattr(api, "fetch", lambda t, y: prices(900))
    c = TestClient(api.app)
    r = c.get("/evaluate", params={"ticker": "aapl"}).json()
    assert r["ticker"] == "AAPL" and set(r["models"]) == {"ridge", "gbm"} and r["report"]["disclaimer"]
    assert "interval_80pct" in c.get("/forecast", params={"ticker": "AAPL"}).json()
    assert c.get("/evaluate", params={"ticker": "AAPL", "years": 1}).status_code == 422

    def bad(t, y):
        raise ValueError("invalid ticker")
    monkeypatch.setattr(api, "fetch", bad)
    assert c.get("/evaluate", params={"ticker": "x"}).status_code == 400
    monkeypatch.setattr(api, "fetch", lambda t, y: (_ for _ in ()).throw(ConnectionError("down")))
    assert c.get("/evaluate", params={"ticker": "x"}).status_code == 502
