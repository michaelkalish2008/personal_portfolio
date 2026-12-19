"""ChangeSentry demo app. Run: python app.py"""
from __future__ import annotations

import json
import os

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, jsonify, render_template, request  # noqa: E402

from changesentry import drafter, tracing  # noqa: E402
from changesentry.graph import run  # noqa: E402
from changesentry.model import HIGH_MIN, LOW_MAX, get_model  # noqa: E402
from changesentry.presets import PRESETS, PRESETS_BY_ID  # noqa: E402

app = Flask(__name__)
MODEL = get_model()  # trains on startup (~2s)


def _status() -> dict:
    return {
        "jev": "live" if os.getenv("JEV_API_KEY") else "mock",
        "drafts": drafter.provider(),
        "langsmith": "tracing" if os.getenv("LANGSMITH_API_KEY") and os.getenv("LANGSMITH_TRACING", "").lower() == "true" else "off",
        "project": os.getenv("LANGSMITH_PROJECT", ""),
    }


@app.get("/")
def index():
    return render_template("index.html")


# Headline figures for Keel & Co. (fictional), computed from the synthetic data at startup.
# Ship times are invented context the synthetic data doesn't model.
def _company_figures() -> dict:
    from changesentry.data import PERIOD_DAYS, generate

    df = generate()
    wo = float((df["order_value"] * df["written_off"]).sum())
    return {"company": "Keel & Co. Manufacturing", "period_days": PERIOD_DAYS, "period_label": "12 months",
            "writeoff_value": round(wo), "items": int(len(df)), "change_rate": round(float((df["change_type"] != "none").mean()), 3),
            "order_to_ship_days": 7.4, "changed_days": 12.4, "unchanged_days": 6.8,
            "order_value": round(float(df["order_value"].sum())), "paid_value": round(float(df["order_value"].sum()) * 0.83)}


COMPANY = _company_figures()


def _evals() -> dict | None:
    try:
        with open(os.path.join(os.path.dirname(__file__), "data", "eval_summary.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _redaction_example() -> dict:
    from changesentry.drafter import template
    from changesentry.graph import GRAPH  # noqa: F401  (model warm)
    from changesentry.jev import _mock, _state_text
    from changesentry.pii import hydrate, tokenize

    p = PRESETS_BY_ID["quantity_demand"]
    so, se, vault = tokenize(p["order"], p["messages"])
    risk = MODEL.explain(so)
    j = _mock(_state_text(so, se))
    d = template(so, risk, j, risk["band"])
    return {"before": _state_text(p["order"], p["messages"], redacted=False), "after": _state_text(so, se),
            "draft_model": d["body"], "draft_hydrated": hydrate(d["body"], vault)}


def _prompts() -> dict:
    """Exactly what each AI model is sent, for the Ridgeline order (placeholders, as sent)."""
    from evals.run_evals import RUBRIC
    from changesentry import drafter
    from changesentry.jev import QUESTIONS, _mock, _state_text
    from changesentry.pii import tokenize

    p = PRESETS_BY_ID["quantity_demand"]
    so, se, _ = tokenize(p["order"], p["messages"])
    risk = MODEL.explain(so)
    j = _mock(_state_text(so, se))
    prov = drafter.provider()
    return {
        "jev": {"endpoint": "POST https://api.typesafe.ai/v1/systemone", "model": os.getenv("JEV_MODEL", "jev-1.14.0"),
                "body": {"model": os.getenv("JEV_MODEL", "jev-1.14.0"), "state": _state_text(so, se), "questions": QUESTIONS}},
        "drafter": {"provider": prov,
                    "model": {"claude": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), "openai": os.getenv("OPENAI_MODEL", "gpt-4.1-mini")}.get(prov, "template (no AI key)"),
                    "system": drafter.SYSTEM, "user": json.dumps(drafter._brief(so, risk, j, risk["band"]), ensure_ascii=False, indent=2)},
        "judge": {"system": RUBRIC},
    }


@app.get("/api/meta")
def meta():
    return jsonify(
        {
            "company": COMPANY,
            "redaction": _redaction_example(),
            "prompts": _prompts(),
            "evals": _evals(),
            "presets": [{k: p[k] for k in ["id", "title", "tagline"]} | {"messages": p["messages"]} for p in PRESETS],
            "metrics": MODEL.metrics,
            "bands": {"low_max": LOW_MAX, "high_min": HIGH_MIN},
            "status": _status(),
        }
    )


@app.post("/api/run")
def run_order():
    pid = (request.get_json(silent=True) or {}).get("preset", "quantity_demand")
    p = PRESETS_BY_ID.get(pid)
    if p is None:
        return jsonify({"error": f"unknown preset {pid}"}), 400
    s = run(p["order"], p["messages"])
    o, j, d = s["order"], s.get("jev") or {}, s.get("draft") or {}
    tracing.log_csv({
        "run_id": s["run_id"], "item_id": o["item_id"], "customer": o.get("customer_name"), "change": o.get("change_summary"),
        "order_value": o.get("order_value"), "risk_pct": round(s["risk"]["probability"] * 100, 1), "band": s["band"],
        "cause": (j.get("cause") or {}).get("choice", ""), "cause_conf_pct": round(100 * (j.get("cause") or {}).get("confidence", 0)) if j else "",
        "action": next((n for n in s["path"] if n in ("auto_approve", "draft_confirm", "hold_and_escalate")), ""),
        "draft_subject": d.get("subject", ""), "draft_body": d.get("body", ""),
    })
    tracing.score_run_async(s["run_id"], s["risk"]["probability"], s["band"], (j.get("cause") or {}).get("choice"))
    return jsonify(
        {
            "run_id": s["run_id"],
            "tracing": tracing.enabled(),
            "preset": pid,
            "order": s["order"],
            "messages": s.get("customer_emails", []),
            "risk": s["risk"],
            "band": s["band"],
            "jev": {k: v for k, v in (s.get("jev") or {}).items() if k != "state"} or None,
            "draft": s.get("draft"),
            "decision": s.get("decision"),
            "path": s["path"],
            "timeline": s["timeline"],
        }
    )


@app.get("/api/trace/<run_id>")
def trace(run_id: str):
    url = tracing.trace_url(run_id)
    return jsonify({"url": url, "enabled": tracing.enabled()})


@app.post("/api/feedback")
def feedback():
    q = request.get_json(silent=True) or {}
    rid, dec = q.get("run_id", ""), q.get("decision", "")
    tracing.set_decision_csv(rid, dec)
    return jsonify({"logged": tracing.feedback(rid, dec)})


@app.post("/api/push_dataset")
def push_dataset():
    try:
        return jsonify(tracing.push_csv_to_dataset())
    except Exception as exc:  # surface the reason in the UI
        return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


EVAL_JOB = {"state": "idle", "error": ""}


@app.post("/api/evals/run")
def run_evals_bg():
    """Run the eval suite in the background (live Jev + drafting model if keys are set). Takes a few minutes."""
    import threading

    if EVAL_JOB["state"] == "running":
        return jsonify(EVAL_JOB)

    def _go():
        try:
            from evals.run_evals import offline

            offline()
            EVAL_JOB.update(state="done", error="")
        except Exception as exc:
            EVAL_JOB.update(state="error", error=f"{type(exc).__name__}: {exc}")

    EVAL_JOB.update(state="running", error="")
    threading.Thread(target=_go, daemon=True).start()
    return jsonify(EVAL_JOB)


@app.get("/api/evals")
def evals_status():
    return jsonify({**EVAL_JOB, "summary": _evals()})


@app.post("/api/pilot")
def pilot():
    from changesentry.pilot import simulate, sweep

    q = request.get_json(silent=True) or {}
    args = {
        "catch_rate": min(0.99, max(0.05, float(q.get("catch_rate", 0.80)))),
        "min_manual": max(1.0, float(q.get("min_manual", 12))),
        "min_review": max(0.5, float(q.get("min_review", 5))),
    }
    thr = min(0.5, max(0.005, float(q.get("threshold", 0.05))))
    sims = int(min(5000, max(200, q.get("sims", 2000))))
    return jsonify({"run": simulate(thr, sims=sims, **args), "sweep": sweep(**args)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
