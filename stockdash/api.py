"""FastAPI: GET /evaluate?ticker=AAPL&years=5 and GET /forecast?ticker=AAPL."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query

from . import data, live
from .evaluate import evaluate, latest_forecast
from .report import DISCLAIMER, Reporter

app = FastAPI(title="Honest Stock Forecast API", version="2.0.0")
reporter = Reporter()
fetch = data.fetch   # replaceable in tests


def _prices(ticker: str, years: int):
    return _prices_meta(ticker, years)[0]


def _prices_meta(ticker: str, years: int):
    try:
        return live.get(ticker, years, fetch)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"price source unavailable ({type(exc).__name__})") from exc


@app.get("/health")
def health():
    return {"status": "ok", "llm": reporter.llm.model if reporter.llm else None}


@app.get("/evaluate")
def evaluate_ep(ticker: str = Query(min_length=1, max_length=15), years: int = Query(5, ge=2, le=20)):
    df, meta = _prices_meta(ticker, years)
    res = evaluate(df)
    return {"ticker": ticker.upper(), "models": res, "report": reporter.write(ticker, res), "data": meta}


@app.get("/forecast")
def forecast_ep(ticker: str = Query(min_length=1, max_length=15), years: int = Query(5, ge=2, le=20)):
    df, meta = _prices_meta(ticker, years)
    return {"ticker": ticker.upper(), **latest_forecast(df), "data": meta, "disclaimer": DISCLAIMER}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("stockdash.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
