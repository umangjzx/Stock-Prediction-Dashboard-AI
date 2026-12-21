"""Walk-forward evaluation against the naive baseline, with a significance test and a cost-aware strategy check."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, build

COST_BPS = 5.0   # per position change, one way


def make_model(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=120, l2_regularization=5.0, random_state=0)


def binom_p_two_sided(k: int, n: int) -> float:
    """P(|X - n/2| >= |k - n/2|) for X ~ Binomial(n, .5), exact."""
    if n == 0:
        return 1.0
    mu = n / 2
    return min(1.0, sum(math.comb(n, i) for i in range(n + 1) if abs(i - mu) >= abs(k - mu)) / 2 ** n)


def walk_forward(feat: pd.DataFrame, kind: str = "ridge", min_train: int = 250, step: int = 21) -> pd.DataFrame:
    """Expanding window: fit on the past, predict the next `step` days, move forward. Returns per-day predictions."""
    d = feat.dropna(subset=FEATURES + ["target"])
    preds = []
    for start in range(min_train, len(d), step):
        tr, te = d.iloc[:start], d.iloc[start:start + step]
        m = make_model(kind).fit(tr[FEATURES], tr["target"])
        preds.append(pd.DataFrame({"pred": m.predict(te[FEATURES]), "actual": te["target"]}, index=te.index))
    return pd.concat(preds) if preds else pd.DataFrame(columns=["pred", "actual"])


def score(wf: pd.DataFrame) -> dict:
    if len(wf) < 30:
        return {"valid": False, "reason": "not enough out-of-sample days"}
    y, p = wf["actual"].to_numpy(), wf["pred"].to_numpy()
    hits = int(np.sum(np.sign(p) == np.sign(y)))
    n = len(y)
    pos = np.sign(p)                                         # long / short the sign of the forecast
    gross = pos * y
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = gross - turn * COST_BPS / 1e4
    sd = net.std(ddof=1)
    return {
        "valid": True, "n_days": n,
        "mae_model": float(np.mean(np.abs(y - p))), "mae_naive_zero": float(np.mean(np.abs(y))),
        "beats_naive_mae": bool(np.mean(np.abs(y - p)) < np.mean(np.abs(y))),
        "direction_accuracy": hits / n, "always_up_accuracy": float(np.mean(y > 0)),
        "direction_p_value": binom_p_two_sided(hits, n),
        "strategy_sharpe_net": float(net.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0,
        "buy_hold_sharpe": float(y.mean() / y.std(ddof=1) * math.sqrt(252)) if y.std() > 0 else 0.0,
        "cost_bps": COST_BPS,
    }


def verdict(s: dict) -> dict:
    """Rules, not opinion. Edge needs: significant direction accuracy, a better-than-naive MAE, and a positive net Sharpe."""
    if not s.get("valid"):
        return {"edge": "unknown", "reason": s.get("reason", "")}
    sig = s["direction_p_value"] < 0.05
    ok = sig and s["beats_naive_mae"] and s["strategy_sharpe_net"] > 0 and s["direction_accuracy"] > s["always_up_accuracy"]
    weak = sig or (s["beats_naive_mae"] and s["strategy_sharpe_net"] > 0)
    edge = "evidence of edge" if ok else "weak or unconfirmed" if weak else "no edge"
    return {"edge": edge, "reason": f"direction accuracy {s['direction_accuracy']:.1%} (p={s['direction_p_value']:.2f}, always-up {s['always_up_accuracy']:.1%}); "
                                    f"MAE {'beats' if s['beats_naive_mae'] else 'does not beat'} the naive forecast; net Sharpe {s['strategy_sharpe_net']:.2f} "
                                    f"vs buy-and-hold {s['buy_hold_sharpe']:.2f} after {s['cost_bps']:.0f} bps costs."}


def evaluate(df: pd.DataFrame) -> dict:
    feat = build(df)
    res = {}
    for kind in ("ridge", "gbm"):
        s = score(walk_forward(feat, kind))
        res[kind] = {"metrics": s, "verdict": verdict(s)}
    return res


def latest_forecast(df: pd.DataFrame, kind: str = "ridge") -> dict:
    """Next-day expected log return from the model fit on all history. Expect it to be tiny and uncertain."""
    feat = build(df)
    d = feat.dropna(subset=FEATURES + ["target"])
    m = make_model(kind).fit(d[FEATURES], d["target"])
    last = feat.iloc[[-1]][FEATURES]
    resid = d["target"] - m.predict(d[FEATURES])
    pred = float(m.predict(last.fillna(0))[0])
    sd = float(resid.std())
    return {"as_of": str(feat.index[-1].date()), "expected_log_return": pred, "typical_daily_move": sd,
            "interval_80pct": [pred - 1.2816 * sd, pred + 1.2816 * sd],
            "note": "The expected return is almost always far smaller than the typical daily move: the interval is the honest part."}
