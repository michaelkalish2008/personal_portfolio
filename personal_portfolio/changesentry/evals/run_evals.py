"""LangSmith evals for ChangeSentry.

  python -m evals.run_evals            # push datasets + run 3 experiments in LangSmith
  python -m evals.run_evals --offline  # same checks locally, no LangSmith needed

Experiments:
  1. jev-cause-accuracy   40 labelled customer messages -> Jev cause (exact match)
  2. routing-correctness  20 labelled orders -> risk band + terminal graph node
  3. draft-quality        reviewer drafts judged by Claude Haiku on a 4-point rubric
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from evals.datasets import JEV_CASES, ROUTING_CASES  # noqa: E402
from changesentry.graph import run  # noqa: E402
from changesentry.jev import cause_from_text  # noqa: E402

DS_JEV = "changesentry-jev-causes"
DS_ROUTE = "changesentry-routing"
DS_DRAFT = "changesentry-drafts"
TERMINALS = {"auto_approve", "draft_confirm", "hold_and_escalate"}

RUBRIC = """You grade a Slack message an order-desk assistant wrote about a risky order change.
Score each criterion 1 (met) or 0 (not met):
- names_risk: states the order and a write-off risk level or percentage
- names_cause: states the likely cause of the change
- clear_ask: gives one specific action for a named person before shipping
- concise: under ~120 words and free of filler
Return JSON only: {"names_risk":0|1,"names_cause":0|1,"clear_ask":0|1,"concise":0|1,"comment":"..."}"""


# ---------- targets ----------
def jev_target(inputs: dict) -> dict:
    return {"cause": cause_from_text(inputs["text"])}


def route_target(inputs: dict) -> dict:
    s = run(inputs["order"], inputs["customer_emails"])
    terminal = next((n for n in s["path"] if n in TERMINALS), None)
    return {"band": s["band"], "terminal": terminal, "p": s["risk"]["probability"]}


def draft_target(inputs: dict) -> dict:
    s = run(inputs["order"], inputs["customer_emails"])
    d = s.get("draft") or {}
    return {"subject": d.get("subject", ""), "body": d.get("body", ""), "source": d.get("source", "none")}


# ---------- evaluators ----------
def cause_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "cause_correct", "score": int(outputs["cause"] == reference_outputs["cause"])}


def band_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "band_correct", "score": int(outputs["band"] == reference_outputs["band"])}


def branch_correct(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "branch_correct", "score": int(outputs["terminal"] == reference_outputs["terminal"])}


def _judge(text: str) -> dict:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key and os.getenv("OPENAI_API_KEY", "").strip():
        from openai import OpenAI

        r = OpenAI().chat.completions.create(
            model=os.getenv("OPENAI_JUDGE_MODEL", os.getenv("OPENAI_MODEL", "gpt-4.1-mini")),
            messages=[{"role": "system", "content": RUBRIC}, {"role": "user", "content": text}],
            response_format={"type": "json_object"},
        )
        t = r.choices[0].message.content
        return json.loads(t[t.find("{") : t.rfind("}") + 1])
    if not key:
        words = len(text.split())
        low = text.lower()
        return {
            "names_risk": int("risk" in low and "%" in text),
            "names_cause": int("cause" in low),
            "clear_ask": int("confirm" in low or "hold" in low),
            "concise": int(words <= 120),
            "comment": "heuristic (no ANTHROPIC_API_KEY)",
        }
    from anthropic import Anthropic

    msg = Anthropic(api_key=key).messages.create(
        model=os.getenv("ANTHROPIC_JUDGE_MODEL", "claude-haiku-5-5"),
        max_tokens=300,
        system=RUBRIC,
        messages=[{"role": "user", "content": text}],
    )
    t = msg.content[0].text
    return json.loads(t[t.find("{") : t.rfind("}") + 1])


def draft_judge(outputs: dict) -> dict:
    g = _judge(f"{outputs['subject']}\n{outputs['body']}")
    crit = ["names_risk", "names_cause", "clear_ask", "concise"]
    res = [{"key": c, "score": int(g.get(c, 0))} for c in crit]
    res.append({"key": "draft_quality", "score": sum(int(g.get(c, 0)) for c in crit) / 4, "comment": g.get("comment", "")})
    return {"results": res}


# ---------- data ----------
def jev_examples():
    return [({"text": t}, {"cause": y}) for t, y in JEV_CASES]


def route_examples():
    return [({"order": p["order"], "customer_emails": p["messages"]}, {"band": b, "terminal": n}) for p, b, n in ROUTING_CASES]


def draft_examples():
    return [(i, {}) for i, o in route_examples() if o["band"] != "low"]


def ensure_dataset(client, name: str, examples: list[tuple[dict, dict]], description: str):
    if client.has_dataset(dataset_name=name):
        return
    ds = client.create_dataset(dataset_name=name, description=description)
    client.create_examples(
        dataset_id=ds.id,
        examples=[{"inputs": i, "outputs": o} for i, o in examples],
    )


def offline() -> dict:
    ex = jev_examples()
    acc = sum(cause_correct(jev_target(i), o)["score"] for i, o in ex) / len(ex)
    print(f"jev-cause-accuracy: {acc:.1%} on {len(ex)} messages")
    n_jev = len(ex)
    ex = route_examples()
    outs = [(route_target(i), o) for i, o in ex]
    band = sum(band_correct(a, b)["score"] for a, b in outs) / len(outs)
    branch = sum(branch_correct(a, b)["score"] for a, b in outs) / len(outs)
    print(f"routing band:   {band:.1%} on {len(outs)} orders")
    print(f"routing branch: {branch:.1%}")
    ex = draft_examples()
    scores = [draft_judge(draft_target(i))["results"][-1]["score"] for i, _ in ex]
    dq = sum(scores) / len(scores)
    print(f"draft-quality:  {dq:.2f} avg on {len(ex)} drafts")
    summary = {
        "jev_cause_accuracy": round(acc, 3), "jev_n": n_jev,
        "routing_band": round(band, 3), "routing_branch": round(branch, 3), "routing_n": len(outs),
        "draft_quality": round(dq, 2), "draft_n": len(ex),
        "jev_source": "live" if os.getenv("JEV_API_KEY") else "mock",
        "judge": "claude" if os.getenv("ANTHROPIC_API_KEY") else "openai" if os.getenv("OPENAI_API_KEY") else "heuristic",
    }
    os.makedirs("data", exist_ok=True)
    with open("data/eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def online() -> None:
    from langsmith import Client, evaluate

    client = Client()
    ensure_dataset(client, DS_JEV, jev_examples(), "Customer messages labelled by change cause")
    ensure_dataset(client, DS_ROUTE, route_examples(), "Orders labelled with expected risk band and branch")
    ensure_dataset(client, DS_DRAFT, draft_examples(), "Medium/high-risk orders whose drafts get judged")
    evaluate(jev_target, data=DS_JEV, evaluators=[cause_correct], experiment_prefix="jev-cause-accuracy", client=client)
    evaluate(route_target, data=DS_ROUTE, evaluators=[band_correct, branch_correct], experiment_prefix="routing-correctness", client=client)
    evaluate(draft_target, data=DS_DRAFT, evaluators=[draft_judge], experiment_prefix="draft-quality", client=client)
    print("Done. Open LangSmith → Datasets & Experiments to compare runs.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.offline or not os.getenv("LANGSMITH_API_KEY"):
        if not args.offline:
            print("LANGSMITH_API_KEY not set; running offline.", file=sys.stderr)
        offline()
    else:
        offline()  # local summary for the app's Model & Evals tab
        online()
