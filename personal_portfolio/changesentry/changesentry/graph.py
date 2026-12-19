"""ChangeSentry as a LangGraph: trigger -> enrich -> score -> route -> learn.

Conditional edge after `score` on the risk band:
  low    -> auto_approve -> learn
  medium -> jev_classify -> draft_confirm -> learn
  high   -> jev_classify -> hold_and_escalate -> learn
"""
from __future__ import annotations

import json
import operator
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import drafter, jev, pii
from .model import get_model

FEEDBACK = Path(__file__).resolve().parent.parent / "data" / "feedback.jsonl"


class GuardState(TypedDict, total=False):
    order: dict
    customer_emails: list[dict]  # not 'messages': LangSmith would render it as chat turns
    features: dict
    risk: dict
    band: str
    jev: dict
    decision: str
    draft: dict
    path: Annotated[list[str], operator.add]  # each node appends only its own step,
    timeline: Annotated[list[dict], operator.add]  # so each span in LangSmith shows just that step


def _step(state: GuardState, node: str, detail: str, t0: float) -> dict:
    return {"timeline": [{"node": node, "detail": detail, "ms": round((time.perf_counter() - t0) * 1000)}], "path": [node]}


def trigger(state: GuardState) -> dict:
    t0 = time.perf_counter()
    o = state["order"]
    return _step(state, "trigger", f"ERP change event on {o['item_id']}: {o.get('change_summary', '')}", t0)


def enrich(state: GuardState) -> dict:
    t0 = time.perf_counter()
    o = state["order"]
    feats = {
        "quantity": o["quantity"],
        "unit_price": o["unit_price"],
        "order_value": o["order_value"],
        "material_group": o["material_group"],
        "region": o["region"],
        "cust_change_rate": o["cust_change_rate"],
        "cust_writeoff_rate": o["cust_writeoff_rate"],
        "high_change_customer": o["high_change_customer"],
        "change_type": o["change_type"],
        "change_size_pct": o["change_size_pct"],
        "days_before_ship": o["days_before_ship"],
        "customer_messages": len(state.get("customer_emails", [])),
    }
    out = _step(state, "enrich", f"{len(feats)} features joined from order, customer history and change log", t0)
    out["features"] = feats
    return out


def score(state: GuardState) -> dict:
    t0 = time.perf_counter()
    risk = get_model().explain(state["order"])
    out = _step(state, "score", f"P(write-off) = {risk['probability']:.1%} → {risk['band']} risk", t0)
    out.update({"risk": risk, "band": risk["band"]})
    return out


def route_by_band(state: GuardState) -> str:
    return "auto_approve" if state["band"] == "low" else "jev_classify"


def auto_approve(state: GuardState) -> dict:
    t0 = time.perf_counter()
    out = _step(state, "auto_approve", "Low risk: change auto-approved in the ERP, no reviewer needed", t0)
    out["decision"] = "auto_approved"
    return out


def jev_classify(state: GuardState) -> dict:
    t0 = time.perf_counter()
    result = jev.classify_change(state["order"], state.get("customer_emails", []))
    c = result["cause"]
    out = _step(state, "jev_classify", f"Jev ({result['source']}): {c['label'].split(':')[0]} ({c['confidence']:.0%})", t0)
    out["jev"] = result
    return out


def route_by_severity(state: GuardState) -> str:
    return "hold_and_escalate" if state["band"] == "high" else "draft_confirm"


def draft_confirm(state: GuardState) -> dict:
    t0 = time.perf_counter()
    d = drafter.draft(state["order"], state["risk"], state["jev"], "medium")
    out = _step(state, "draft_confirm", f"Reviewer note drafted ({d['source']})", t0)
    out.update({"draft": d, "decision": "pending_review"})
    return out


def hold_and_escalate(state: GuardState) -> dict:
    t0 = time.perf_counter()
    d = drafter.draft(state["order"], state["risk"], state["jev"], "high")
    out = _step(state, "hold_and_escalate", f"Shipment held; escalation drafted ({d['source']})", t0)
    out.update({"draft": d, "decision": "held_pending_review"})
    return out


def learn(state: GuardState) -> dict:
    t0 = time.perf_counter()
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "item_id": state["order"]["item_id"],
        "p_writeoff": state["risk"]["probability"],
        "band": state["band"],
        "decision": state.get("decision"),
        "jev_cause": (state.get("jev") or {}).get("cause", {}).get("choice"),
        "outcome_label": None,  # filled when the order ends paid / disputed / written off
    }
    with FEEDBACK.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return _step(state, "learn", "Decision logged; outcome label (paid / disputed / written off) feeds retraining", t0)


def build_graph():
    g = StateGraph(GuardState)
    for name, fn in [
        ("trigger", trigger),
        ("enrich", enrich),
        ("score", score),
        ("auto_approve", auto_approve),
        ("jev_classify", jev_classify),
        ("draft_confirm", draft_confirm),
        ("hold_and_escalate", hold_and_escalate),
        ("learn", learn),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "trigger")
    g.add_edge("trigger", "enrich")
    g.add_edge("enrich", "score")
    g.add_conditional_edges("score", route_by_band, {"auto_approve": "auto_approve", "jev_classify": "jev_classify"})
    g.add_conditional_edges(
        "jev_classify", route_by_severity, {"draft_confirm": "draft_confirm", "hold_and_escalate": "hold_and_escalate"}
    )
    for n in ["auto_approve", "draft_confirm", "hold_and_escalate"]:
        g.add_edge(n, "learn")
    g.add_edge("learn", END)
    return g.compile()


GRAPH = build_graph()


def run(order: dict, messages: list[dict]) -> dict[str, Any]:
    run_id = uuid.uuid4()
    # Personal details are swapped for placeholders before the graph (and LangSmith) sees anything,
    # then filled back in here, on our side, for the reviewer.
    safe_order, safe_emails, vault = pii.tokenize(order, messages)
    out = GRAPH.invoke(
        {"order": safe_order, "customer_emails": safe_emails, "path": [], "timeline": []},
        config={
            "run_name": f"changesentry:{order['item_id']}",
            "run_id": run_id,
            "tags": ["changesentry", "demo"],
            "metadata": {"item_id": order["item_id"], "change_type": order.get("change_type")},
        },
    )
    out = pii.hydrate(out, vault)
    out["customer_emails"] = messages  # reviewer sees the originals
    out["model_view"] = {"order_summary": safe_order.get("change_summary"), "emails": safe_emails}
    out["run_id"] = str(run_id)
    return out
