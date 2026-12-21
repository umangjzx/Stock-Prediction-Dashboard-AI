"""Plain-language report. The verdict comes from rules; an optional LLM may reword it but must keep the verdict."""
from __future__ import annotations

import json
from typing import Callable

from .llm import LLMConfig, chat as http_chat

SYSTEM = ("Rewrite this model-evaluation summary for a retail investor in 3 short sentences. Keep the verdict words and the "
          "numbers exactly. Give no buy/sell advice and no price targets. This is not financial advice. "
          'Reply with JSON {"text": str}.')
DISCLAIMER = "Research only, not financial advice. Past results do not predict future returns."


def rule_text(ticker: str, res: dict) -> str:
    best = min(res.values(), key=lambda r: ["evidence of edge", "weak or unconfirmed", "no edge", "unknown"].index(r["verdict"]["edge"]) * -1)
    names = {"ridge": "linear", "gbm": "gradient-boosting"}
    parts = [f"{names[k]} model: {v['verdict']['edge']}. {v['verdict']['reason']}" for k, v in res.items()]
    return f"{ticker.upper()} next-day return, walk-forward test. " + " ".join(parts)


class Reporter:
    def __init__(self, llm: LLMConfig | None = None, chat_fn: Callable = http_chat):
        self.llm = llm if llm is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn

    def write(self, ticker: str, res: dict) -> dict:
        text, mode = rule_text(ticker, res), "rules"
        if self.llm:
            try:
                msg = self.chat_fn(self.llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], None)
                raw = (msg.get("content") or "").strip()
                if raw.startswith("```"):
                    raw = raw.strip("`").removeprefix("json").strip()
                cand = str(json.loads(raw)["text"]).strip()[:900]
                verdicts = {v["verdict"]["edge"] for v in res.values()}
                if any(v in cand.lower() for v in verdicts) and not any(w in cand.lower() for w in ("you should buy", "you should sell", "price target")):
                    text, mode = cand, f"llm:{self.llm.model}"
            except Exception:
                pass
        return {"text": text, "mode": mode, "disclaimer": DISCLAIMER}
