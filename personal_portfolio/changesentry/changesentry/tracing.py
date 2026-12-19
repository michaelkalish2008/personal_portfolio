"""LangSmith helpers: trace links, human feedback, and a CSV log of every run.

Tracing itself is automatic: with LANGSMITH_API_KEY and LANGSMITH_TRACING=true, every
graph run (and the Jev and draft calls inside it) is sent to LANGSMITH_PROJECT.
"""
from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "runs.csv"
CSV_FIELDS = ["timestamp", "run_id", "item_id", "customer", "change", "order_value", "risk_pct", "band",
              "cause", "cause_conf_pct", "action", "draft_subject", "draft_body", "decision"]


def enabled() -> bool:
    return bool(os.getenv("LANGSMITH_API_KEY")) and os.getenv("LANGSMITH_TRACING", "").lower() == "true"


def project() -> str:
    return os.getenv("LANGSMITH_PROJECT", "default")


@lru_cache(maxsize=1)
def client():
    from langsmith import Client

    return Client()


def flush() -> None:
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:
        pass
    try:
        client().flush()
    except Exception:
        pass


def trace_url(run_id: str) -> str | None:
    """URL of the run in LangSmith, or None if it hasn't been ingested yet."""
    if not enabled():
        return None
    flush()
    try:
        run = client().read_run(run_id)
        return client().get_run_url(run=run, project_name=project())
    except Exception:
        return None


def feedback(run_id: str, decision: str) -> bool:
    """Record the reviewer's Approve / Edit / Hold on the trace, so quality can be judged in LangSmith."""
    if not enabled():
        return False
    score = {"Approved": 1.0, "Held": 1.0, "Editing": 0.5}.get(decision, None)
    try:
        client().create_feedback(run_id, key="reviewer_decision", value=decision, score=score,
                                 comment="Approved = draft sent as-is; Editing = draft needed changes; Held = hold kept")
        return True
    except Exception:
        return False


def log_csv(row: dict) -> None:
    CSV_PATH.parent.mkdir(exist_ok=True)
    new = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **row})


def set_decision_csv(run_id: str, decision: str) -> None:
    if not CSV_PATH.exists():
        return
    rows = list(csv.DictReader(CSV_PATH.open()))
    for r in rows:
        if r["run_id"] == run_id:
            r["decision"] = decision
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def push_csv_to_dataset(name: str = "changesentry-live-decisions") -> dict:
    """Upload data/runs.csv as a LangSmith dataset (one example per run; re-runs add only new run_ids)."""
    if not os.getenv("LANGSMITH_API_KEY"):
        return {"ok": False, "error": "LANGSMITH_API_KEY not set"}
    if not CSV_PATH.exists():
        return {"ok": False, "error": "no runs logged yet"}
    rows = list(csv.DictReader(CSV_PATH.open()))
    c = client()
    ds = c.read_dataset(dataset_name=name) if c.has_dataset(dataset_name=name) else c.create_dataset(
        dataset_name=name, description="ChangeSentry decisions from the live demo (inputs: order; outputs: routing, cause, draft, reviewer decision)")
    seen = {(e.metadata or {}).get("run_id") for e in c.list_examples(dataset_id=ds.id)}
    new = [r for r in rows if r["run_id"] not in seen]
    if new:
        c.create_examples(dataset_id=ds.id, examples=[{
            "inputs": {k: r[k] for k in ["item_id", "customer", "change", "order_value"]},
            "outputs": {k: r[k] for k in ["risk_pct", "band", "cause", "action", "draft_subject", "draft_body", "decision"]},
            "metadata": {"run_id": r["run_id"]},
        } for r in new])
    return {"ok": True, "dataset": name, "added": len(new), "total": len(rows),
            "url": f"{c._host_url}/datasets/{ds.id}" if hasattr(c, "_host_url") else None}


def score_run_async(run_id: str, probability: float, band: str, cause: str | None) -> None:
    """Attach the model's outputs as feedback so traces can be sorted and filtered by risk in LangSmith."""
    if not enabled():
        return
    import threading

    def _go():
        flush()
        try:
            c = client()
            c.create_feedback(run_id, key="write_off_risk", score=float(probability), comment=f"{band} risk")
            c.create_feedback(run_id, key="risk_band", value=band, score={"low": 0, "medium": 0.5, "high": 1}[band])
            if cause:
                c.create_feedback(run_id, key="jev_cause", value=cause)
        except Exception:
            pass

    threading.Thread(target=_go, daemon=True).start()
