"""Claude drafts the human-in-the-loop message. Falls back to a template with no key."""
from __future__ import annotations

import json
import os

from langsmith import traceable

SYSTEM = (
    "You are the ChangeSentry assistant on Keel & Co.'s order desk. Write a Slack alert for the people who must act "
    "on a risky order change, in Smart Brevity style.\n"
    "Format the body exactly like this, one item per line:\n"
    "**TL;DR:** <emoji> <one sentence: the action, the order, the risk %, the money at stake>\n"
    "• 🔎 **What changed:** <few words>\n"
    "• ⚠️ **Why it's risky:** <top two drivers, few words>\n"
    "• 💬 **Likely cause:** <cause> (<confidence>%) · payment at risk <pct>%\n"
    "• 💰 **At stake:** <expected loss and order value>\n"
    "• ✅ **Ask:** <copy the brief's ask exactly>\n"
    "• ⏱️ **By:** <copy the brief's deadline exactly>\n"
    "Names arrive as placeholders such as [REP_NAME] and [CUSTOMER_NAME]; copy them exactly, never invent names. "
    "Write the rep as <@[REP_NAME]> (it renders as a mention chip) and the customer as **[CUSTOMER_NAME]**. "
    "Use the brief's recipients and channel unchanged. Use 🛑 in the TL;DR for a hold, ⚠️ for a confirmation. Punchy first words, no filler, no greeting, under 90 words. "
    "Subject: '<emoji> HOLD|CONFIRM <item_id> · <risk>% write-off risk'. Return JSON only: "
    '{"channel": "...", "recipients": ["..."], "subject": "...", "body": "..."}'
)


def _client():
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    from anthropic import Anthropic

    client = Anthropic(api_key=key)
    if os.getenv("LANGSMITH_API_KEY"):
        try:
            from langsmith.wrappers import wrap_anthropic

            client = wrap_anthropic(client)
        except Exception:
            pass
    return client


def _brief(order: dict, risk: dict, jev: dict, band: str) -> dict:
    return {
        "band": band,
        "action": "HOLD shipment and escalate" if band == "high" else "confirm with customer before shipping",
        "sales_rep": order.get("sales_rep"),
        "order": {k: order.get(k) for k in ["item_id", "customer_name", "sales_rep", "change_summary", "order_value", "days_before_ship"]},
        "risk_probability_pct": round(risk["probability"] * 100, 1),
        "top_drivers": [_driver(d) for d in risk["drivers"] if d["contribution"] > 0][:2],
        "likely_cause": jev["cause"]["label"].split(":")[0],
        "cause_confidence_pct": round(jev["cause"]["confidence"] * 100),
        "payment_at_risk_pct": round(jev["payment_at_risk"]["probability"] * 100),
        "expected_loss": round(risk["probability"] * float(order.get("order_value", 0))),
        **_plan(order, band),
    }


def _plan(order: dict, band: str) -> dict:
    """Decided by the app, not the model: who gets it, what they must do, by when."""
    rep = order.get("sales_rep", "the account owner")
    cust = order.get("customer_name", "the customer")
    days = int(order.get("days_before_ship", 0) or 0)
    when = "today" if days <= 0 else "tomorrow" if days == 1 else f"in {days} days"
    if band == "high":
        return {"recipients": [rep, "Finance – Credit & Collections"],
                "ask": f"<@{rep}> confirm the new quantity and price with **{cust}** in writing before release",
                "deadline": f"Before release. Goods issue was due {when}.", "channel": "#order-desk-alerts"}
    return {"recipients": [rep], "ask": f"<@{rep}> confirm the change with **{cust}** in writing",
            "deadline": f"Before goods issue ({when}).", "channel": "#order-desk-alerts"}


def _k(v: float) -> str:
    return f"${v / 1000:,.1f}K" if v >= 1000 else f"${v:,.0f}"


def _driver(d: dict) -> str:
    if d["feature"].startswith("change_type") or d["label"].lower().startswith("change type"):
        return f"{d['value']} change"
    return f"{d['label'].lower()} {d['value']}".strip()


def template(order: dict, risk: dict, jev: dict, band: str) -> dict:
    b = _brief(order, risk, jev, band)
    rep = order.get("sales_rep", "the account owner")
    first = rep.split()[0]
    cust = order.get("customer_name", "the customer")
    short = cust.split()[0]
    ups = [d for d in risk["drivers"] if d["contribution"] > 0][:2]
    drivers = "; ".join(_driver(d) for d in ups) or "unusual change pattern"
    cause = b["likely_cause"].split(":")[0]
    days = int(order.get("days_before_ship", 0) or 0)
    when = "today" if days <= 0 else "tomorrow" if days == 1 else f"in {days} days"
    stake = f"{_k(b['expected_loss'])} expected loss on {_k(float(order.get('order_value', 0)))}"
    risk_pct = f"{b['risk_probability_pct']:.0f}%"
    if band == "high":
        recipients = [rep, "Finance – Credit & Collections"]
        tldr = f"🛑 **Shipment on hold.** {order['item_id']}: {risk_pct} write-off risk, {stake}."
        ask = f"<@{rep}> confirm the new quantity and price with **{cust}** in writing."
        by = f"Before release. Goods issue was due {when}."
        subject = f"🛑 HOLD {order['item_id']} · {risk_pct} write-off risk"
    else:
        recipients = [rep]
        tldr = f"⚠️ **Confirm before it ships.** {order['item_id']}: {risk_pct} write-off risk, {stake}."
        ask = f"<@{rep}> confirm the change with **{cust}** in writing."
        by = f"Before goods issue ({when})."
        subject = f"⚠️ CONFIRM {order['item_id']} · {risk_pct} write-off risk"
    body = "\n".join([
        f"**TL;DR:** {tldr}",
        f"• 🔎 **What changed:** {order.get('change_summary', '')}",
        f"• ⚠️ **Why it's risky:** {drivers}",
        f"• 💬 **Likely cause:** {cause} ({b['cause_confidence_pct']}%) · payment at risk {b['payment_at_risk_pct']}%",
        f"• ✅ **Ask:** {ask}",
        f"• ⏱️ **By:** {by}",
    ])
    return {"channel": "#order-desk-alerts", "recipients": recipients, "subject": subject, "body": body, "source": "template"}


def _openai():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    from openai import OpenAI

    client = OpenAI(api_key=key)
    if os.getenv("LANGSMITH_API_KEY"):
        try:
            from langsmith.wrappers import wrap_openai

            client = wrap_openai(client)
        except Exception:
            pass
    return client


def provider() -> str:
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "claude"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return "template"


def _parse(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


@traceable(run_type="chain", name="Draft alert")
def draft(order: dict, risk: dict, jev: dict, band: str) -> dict:
    brief = json.dumps(_brief(order, risk, jev, band))
    which = provider()
    try:
        if which == "claude":
            msg = _client().messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), max_tokens=600, system=SYSTEM,
                messages=[{"role": "user", "content": brief}],
            )
            out = _parse(msg.content[0].text)
        elif which == "openai":
            r = _openai().chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief}],
                response_format={"type": "json_object"},
            )
            out = _parse(r.choices[0].message.content)
        else:
            return template(order, risk, jev, band)
        plan = _plan(order, band)
        out["recipients"], out["channel"] = plan["recipients"], plan["channel"]  # never left to the model
        out["source"] = which
        return out
    except Exception as exc:
        out = template(order, risk, jev, band)
        out["source"] = f"template ({which} failed: {type(exc).__name__})"
        return out
