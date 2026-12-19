"""Find which endpoint your Jev key works with. Prints status codes only (key is masked).

    uv run python jevtest.py
"""
import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv(sys.argv[1] if len(sys.argv) > 1 else ".env")
key = os.getenv("JEV_API_KEY", "").strip()
oai = os.getenv("OPENAI_API_KEY", "").strip()
print("Jev key present:", bool(key), "| prefix:", key[:3] + "…")
H = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
state = "Customer email: the invoice ignores our agreed 12% discount; we will not pay until it is corrected."
S1 = {"state": state, "questions": {
    "cause": {"type": "choice", "instructions": "What caused this order change?",
              "criteria": {"pricing_terms": "price or discount dispute", "demand_change": "customer needs a different quantity"}},
    "risk": {"type": "noul", "instructions": "The customer may refuse to pay."}}}


def show(label, r):
    body = r.text[:260].replace(key, "<KEY>").replace("\n", " ")
    print(f"{r.status_code}  {label}\n     {body}\n")


def tryit(label, method, url, **kw):
    try:
        show(label, requests.request(method, url, timeout=25, **kw))
    except Exception as e:
        print(f"ERR  {label}: {type(e).__name__} {str(e)[:120]}\n")


for model in [os.getenv("JEV_MODEL", "jev-1.14.0"), "jev-1.14.0"]:
    tryit(f"POST https://api.typesafe.ai/v1/systemone  model={model}", "POST", "https://api.typesafe.ai/v1/systemone", headers=H, json={**S1, "model": model})

# 4) OpenAI models available to your key (for the draft writer)
if oai:
    try:
        r = requests.get("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {oai}"}, timeout=25)
        ids = sorted(m["id"] for m in r.json().get("data", []) if m["id"].startswith(("gpt-5", "gpt-4.1", "gpt-4o")))
        print(r.status_code, " OpenAI models:", ids[:25])
    except Exception as e:
        print("ERR openai models:", e)
