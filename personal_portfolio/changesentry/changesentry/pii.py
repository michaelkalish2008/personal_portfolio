"""Tokenize personal details before any model sees them; fill them back in locally afterwards.

    safe_order, safe_emails, vault = tokenize(order, emails)
    ... every model call and every LangSmith trace sees only [REP_NAME], [CUSTOMER_NAME], [customer operations] ...
    result = hydrate(result, vault)   # on the company's side, just before a person sees it

The vault never enters graph state, so it is never traced or sent anywhere.
"""
from __future__ import annotations

import re
from typing import Any

EMAIL = re.compile(r"\b([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?:\+\d|\(\d)[\d ()-]{7,}\d")
ROLES = {"ap": "accounts payable", "ar": "accounts receivable", "ops": "operations", "purchasing": "purchasing",
         "procurement": "procurement", "logistics": "logistics", "finance": "finance", "sales": "sales"}
REP, CUSTOMER = "[REP_NAME]", "[CUSTOMER_NAME]"


def _scrub(text: str, vault: dict[str, str], rep: str, customer: str) -> str:
    def email(m):
        token = f"[customer {ROLES.get(m.group(1).lower(), 'contact')}]"
        vault.setdefault(token, m.group(0))
        return token

    text = EMAIL.sub(email, text)
    text = PHONE.sub("[phone]", text)
    if customer:
        text = text.replace(customer, CUSTOMER)
        short = customer.split()[0]
        if len(short) > 3:
            text = re.sub(rf"\b{re.escape(short)}\b", CUSTOMER, text)
    if rep:
        text = text.replace(rep, REP)
        for part in rep.split():
            if len(part) > 2:
                text = re.sub(rf"\b{re.escape(part)}\b", REP, text)
    return text


def tokenize(order: dict, emails: list[dict]) -> tuple[dict, list[dict], dict[str, str]]:
    rep, customer = order.get("sales_rep") or "", order.get("customer_name") or ""
    vault: dict[str, str] = {}
    if rep:
        vault[REP] = rep
    if customer:
        vault[CUSTOMER] = customer
    safe_order = dict(order)
    if rep:
        safe_order["sales_rep"] = REP
    if customer:
        safe_order["customer_name"] = CUSTOMER
    for k in ("change_summary",):
        if isinstance(safe_order.get(k), str):
            safe_order[k] = _scrub(safe_order[k], vault, rep, customer)
    safe_emails = [{"from": _scrub(m.get("from", ""), vault, rep, customer), "text": _scrub(m.get("text", ""), vault, rep, customer)}
                   for m in emails]
    return safe_order, safe_emails, vault


def hydrate(obj: Any, vault: dict[str, str]) -> Any:
    """Put the real names back (strings inside dicts/lists, recursively). Email roles are left as roles."""
    if isinstance(obj, str):
        for token in (REP, CUSTOMER):
            if token in vault:
                obj = obj.replace(token, vault[token])
        return obj
    if isinstance(obj, list):
        return [hydrate(x, vault) for x in obj]
    if isinstance(obj, dict):
        return {k: hydrate(v, vault) for k, v in obj.items()}
    return obj
