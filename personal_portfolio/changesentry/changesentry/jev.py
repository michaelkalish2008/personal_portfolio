"""Jev adapter: structured decisions over unstructured customer messages.

Jev (TypeSafe AI) takes a *state* plus typed *questions* and returns structured
answers (choice + probabilities, score, yes/no probability). This module keeps
one function, `classify_change`, so the live API can be swapped in without
touching the graph. With no JEV_BASE_URL set, it uses a local mock that returns
the same JSON shape.
"""
from __future__ import annotations

import math
import re
import time
import os

import requests
from langsmith import traceable

CAUSES = {
    "demand_change": "Demand change: customer needs more or less than ordered",
    "pricing_terms": "Pricing or terms dispute: price, discount or payment terms",
    "entry_error": "Order-entry error: wrong quantity or material keyed in",
    "supply_delivery": "Supply or delivery issue: stockout, plant change or date",
}

# TypeSafe System One schema: questions is a map keyed by question id.
QUESTIONS = {
    "cause": {
        "type": "choice",
        "instructions": "What most likely caused this order change?",
        "criteria": CAUSES,
    },
    "payment_at_risk": {
        "type": "noul",
        "instructions": "The customer may refuse or short-pay the invoice for this order.",
    },
}

_KEYWORDS = {
    "demand_change": ["only need", "pushed", "delayed", "reduce", "increase", "more units", "fewer", "later in the year", "forecast", "project", "need"],
    "pricing_terms": ["price", "discount", "invoice", "payment", "terms", "framework", "rebate", "approve payment", "cost"],
    "entry_error": ["typo", "wrong", "keyed", "incorrect", "mistake", "should be", "we ordered", "confirmation shows", "correct"],
    "supply_delivery": ["out of stock", "stock", "plant", "delivery", "date", "schedule", "late", "arrive", "shipment", "warehouse"],
}
_RISK_WORDS = ["will not approve", "won't pay", "not pay", "cancel", "dispute", "refuse", "assume", "still applies", "withhold"]


_EMAIL = re.compile(r"\b([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?:\+\d|\(\d)[\d ()-]{7,}\d")
_ROLES = {"ap": "accounts payable", "ar": "accounts receivable", "ops": "operations", "purchasing": "purchasing",
          "procurement": "procurement", "logistics": "logistics", "finance": "finance", "sales": "sales"}


def redact(text: str, order: dict) -> str:
    """Privacy: Jev needs what was said, not who said it. Strip email addresses, phone numbers and staff names."""
    text = _EMAIL.sub(lambda m: f"[customer {_ROLES.get(m.group(1).lower(), 'contact')}]", text)
    text = _PHONE.sub("[phone]", text)
    for name in (order.get("sales_rep") or "").split():
        if len(name) > 2:
            text = re.sub(rf"\b{re.escape(name)}\b", "[sales rep]", text)
    return text.replace("[sales rep] [sales rep]", "[sales rep]")


def _state_text(order: dict, messages: list[dict], redacted: bool = True) -> str:
    lines = [
        f"Order {order.get('item_id')} for {order.get('customer_name')}.",
        f"ERP change: {order.get('change_summary')}",
        "Customer messages:",
    ]
    lines += [f"- From {m['from']}: {m['text']}" for m in messages]
    text = "\n".join(lines)
    return redact(text, order) if redacted else text


def _mock(state: str) -> dict:
    text = state.lower()
    scores = {k: 0.2 + sum(text.count(w) for w in words) for k, words in _KEYWORDS.items()}
    z = sum(math.exp(0.55 * v) for v in scores.values())
    probs = {k: round(math.exp(0.55 * v) / z, 3) for k, v in scores.items()}
    top = max(probs, key=probs.get)
    risk_hits = sum(text.count(w) for w in _RISK_WORDS)
    p_risk = round(1 - math.exp(-0.9 * risk_hits) * 0.85, 3)
    return {
        "source": "mock",
        "cause": {"choice": top, "label": CAUSES[top], "probabilities": probs, "confidence": probs[top]},
        "payment_at_risk": {"probability": p_risk},
    }


def _parse_live(data: dict) -> dict:
    """Parse a System One response: {"model", "answers": {id: {...}}, "usage"}."""
    answers = data.get("answers") or data
    if isinstance(answers, list):
        answers = {a.get("id") or a.get("name"): a for a in answers}
    c = answers["cause"]
    probs = {k: float(v) for k, v in (c.get("probabilities") or {}).items()}
    choice = c.get("choice") or max(probs, key=probs.get)
    r = answers.get("payment_at_risk", {})
    p_risk = float(r.get("noul", r.get("probability", 0.0)))
    return {
        "source": "jev",
        "cause": {
            "choice": choice,
            "label": CAUSES.get(choice, choice),
            "probabilities": probs,
            "confidence": float(c.get("confidence", probs.get(choice, 0.0))),
        },
        "payment_at_risk": {"probability": p_risk},
    }


_GOOD: tuple[str, str] | None = None  # (url, model) that worked last time
_LAST_ERR = ""
_PAUSE_UNTIL = 0.0  # after every endpoint fails, use the mock for 5 minutes instead of retrying each call


def _candidates() -> list[tuple[str, str]]:
    url = os.getenv("JEV_BASE_URL", "").strip()
    model = os.getenv("JEV_MODEL", "").strip()
    if url:
        url = url if url.rstrip("/").endswith("systemone") else url.rstrip("/") + "/systemone"
        return [(url, model or "jev-1.14.0")]
    urls = ["https://api.typesafe.ai/v1/systemone"]
    models = [m for m in [model, "jev-1.14.0"] if m]
    return [(u, m) for u in urls for m in dict.fromkeys(models)]


def _trace_inputs(inp: dict) -> dict:
    # Show exactly what Jev receives. (A raw arg named "messages" makes LangSmith render empty chat turns.)
    return {
        "model": os.getenv("JEV_MODEL", "jev-1.14.0"),
        "state": _state_text(inp.get("order") or {}, inp.get("customer_emails") or []),
        "questions": QUESTIONS,
    }


@traceable(run_type="tool", name="Jev · classify cause", process_inputs=_trace_inputs)
def classify_change(order: dict, customer_emails: list[dict]) -> dict:
    global _GOOD, _LAST_ERR, _PAUSE_UNTIL
    state = _state_text(order, customer_emails)
    key = os.getenv("JEV_API_KEY", "").strip()
    if key and time.time() < _PAUSE_UNTIL:
        out = _mock(state)
        out["source"] = f"mock (live Jev failed: {_LAST_ERR})"
        out["state"] = state
        return out
    if key:
        tries = [_GOOD] if _GOOD else _candidates()
        errs = []
        for url, model in tries:
            try:
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model, "state": state, "questions": QUESTIONS},
                    timeout=12,
                )
                if resp.status_code in (400, 401, 403, 404, 405, 422) and len(tries) > 1:
                    errs.append(f"{resp.status_code} {url.split('/', 3)[2]}/{url.split('/', 3)[3]} [{model}]")
                    _LAST_ERR = "; ".join(dict.fromkeys(errs))
                    continue
                resp.raise_for_status()
                out = _parse_live(resp.json())
                _GOOD = (url, model)
                out["state"] = state
                out["model"] = resp.json().get("model", model)
                out["endpoint"] = url
                return out
            except Exception as exc:
                _LAST_ERR = f"{type(exc).__name__}"
                if _GOOD:  # a known-good endpoint failed: fall back this time, retry next time
                    break
        if not _GOOD:
            _PAUSE_UNTIL = time.time() + 300
        out = _mock(state)
        out["source"] = f"mock (live Jev failed: {_LAST_ERR})"
        out["state"] = state
        return out
    out = _mock(state)
    out["state"] = state
    return out


def cause_from_text(text: str) -> str:
    """Used by the evals: classify a single message."""
    return classify_change({"item_id": "-", "customer_name": "-", "change_summary": "-"}, [{"from": "customer", "text": text}])["cause"]["choice"]


