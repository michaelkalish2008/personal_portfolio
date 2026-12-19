"""Synthetic order-item data for Keel & Co. Manufacturing (a fictional company).

Twelve months of order lines: about 41K items, 14% changed after entry, with
write-off rates that differ sharply by the first change type (quantity and
material changes are risky; Incoterms and shipping-condition changes are not),
and a dozen customers behind 1 in 4 quantity changes. Every number is invented.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 11
PERIOD_DAYS = 365
PERIOD_START = "2025-01-01"

# First change type -> (items, write-off rate). Invented for the demo.
CHANGE_TYPES = {
    "none": (35480, 0.009),
    "price": (1950, 0.046),
    "shipping_condition": (820, 0.002),
    "incoterms": (650, 0.000),
    "quantity": (760, 0.290),
    "route": (520, 0.010),
    "delivery_date": (410, 0.120),
    "material": (360, 0.140),
    "plant": (300, 0.025),
}

MATERIAL_GROUPS = {"Brackets": 14.0, "Gearboxes": 260.0, "Fasteners": 4.5, "Motors": 120.0, "Bearings": 9.0}
REGIONS = ["US West", "US East", "Canada", "Mexico", "UK"]
N_CUSTOMERS = 520
N_HIGH_CHANGE = 12
TOP_SHARE_OF_QTY = 4  # 1 in 4 quantity changes come from the high-change customers


def make_customers(rng: np.random.Generator) -> pd.DataFrame:
    ids = [f"C{i:03d}" for i in range(1, N_CUSTOMERS + 1)]
    high = np.zeros(N_CUSTOMERS, dtype=bool)
    high[:N_HIGH_CHANGE] = True
    change_rate = np.where(high, rng.beta(9, 11, N_CUSTOMERS), rng.beta(3, 17, N_CUSTOMERS))
    wo_rate = np.where(high, rng.beta(3, 40, N_CUSTOMERS), rng.beta(1.2, 70, N_CUSTOMERS))
    return pd.DataFrame(
        {
            "customer_id": ids,
            "high_change_customer": high.astype(int),
            "cust_change_rate": change_rate.round(3),
            "cust_writeoff_rate": wo_rate.round(4),
            "region": rng.choice(REGIONS, N_CUSTOMERS),
        }
    )


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cust = make_customers(rng)
    w_changed = cust["cust_change_rate"].to_numpy()
    w_unchanged = 1 - w_changed
    rows = []
    for ctype, (n, base) in CHANGE_TYPES.items():
        if ctype == "none":
            idx = rng.choice(N_CUSTOMERS, n, p=w_unchanged / w_unchanged.sum())
        elif ctype == "quantity":
            n_top = n // TOP_SHARE_OF_QTY
            top = rng.integers(0, N_HIGH_CHANGE, n_top)
            rest_w = w_changed.copy()
            rest_w[:N_HIGH_CHANGE] = 0
            rest = rng.choice(N_CUSTOMERS, n - n_top, p=rest_w / rest_w.sum())
            idx = np.concatenate([top, rest])
        else:
            idx = rng.choice(N_CUSTOMERS, n, p=w_changed / w_changed.sum())
        sub = cust.iloc[idx].reset_index(drop=True).copy()
        sub["change_type"] = ctype
        rows.append(sub)
    df = pd.concat(rows, ignore_index=True)
    n = len(df)

    groups = list(MATERIAL_GROUPS)
    df["material_group"] = rng.choice(groups, n, p=[0.25, 0.1, 0.35, 0.12, 0.18])
    base_price = df["material_group"].map(MATERIAL_GROUPS).to_numpy()
    df["unit_price"] = (base_price * rng.lognormal(0, 0.25, n)).round(2)
    df["quantity"] = np.maximum(1, rng.lognormal(1.85, 0.9, n)).round().astype(int)
    df["order_value"] = (df["unit_price"] * df["quantity"]).round(2)

    changed = df["change_type"] != "none"
    sized = df["change_type"].isin(["quantity", "price"])
    df["change_size_pct"] = np.where(sized, np.clip(rng.lognormal(np.log(0.2), 0.7, n), 0.02, 2.0), 0.0).round(3)
    df["days_before_ship"] = np.where(changed, rng.integers(0, 15, n), 30)

    # Latent risk modifiers, then normalise so each change type keeps its target rate.
    z = (
        1.1 * (df["cust_writeoff_rate"] - df["cust_writeoff_rate"].mean()) / df["cust_writeoff_rate"].std()
        + 0.9 * df["high_change_customer"]
        + 0.7 * np.where(sized, (df["change_size_pct"] - 0.25) / 0.25, 0)
        + 0.6 * ((df["days_before_ship"] <= 2) & changed)
        + 0.15 * rng.normal(0, 1, n)
    )
    mult = np.exp(0.55 * z.to_numpy())
    p = np.zeros(n)
    for ctype, (_, base) in CHANGE_TYPES.items():
        m = (df["change_type"] == ctype).to_numpy()
        if base == 0:
            continue
        pm = base * mult[m] / mult[m].mean()
        for _ in range(20):  # rescale so clipping keeps the target mean
            pm = np.clip(pm, 0, 0.9)
            pm = pm * base / pm.mean()
        p[m] = np.clip(pm, 0, 0.9)
    df["written_off"] = (rng.random(n) < p).astype(int)

    # Spread items over the 12-month window.
    start = np.datetime64(PERIOD_START)
    df["order_date"] = start + rng.integers(0, PERIOD_DAYS, n).astype("timedelta64[D]")
    df.insert(0, "item_id", [f"SO-{100000 + i}" for i in range(n)])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    d = generate()
    print(len(d), "items; changed share", round((d.change_type != "none").mean(), 3))
    print(d.groupby("change_type").written_off.mean().round(3))
    print("order value $M", round(d.order_value.sum() / 1e6, 2))
    print("written off $K", round((d.order_value * d.written_off).sum() / 1e3, 1), "items", int(d.written_off.sum()))
