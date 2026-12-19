"""Write-off risk model: logistic regression with per-order feature contributions."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data import CHANGE_TYPES, MATERIAL_GROUPS, REGIONS, generate

# Band cut-offs on P(write-off). Base rate is ~1.8%.
LOW_MAX = 0.05
HIGH_MIN = 0.20

NUMERIC = [
    "log_quantity",
    "log_unit_price",
    "log_order_value",
    "cust_change_rate",
    "cust_writeoff_rate",
    "high_change_customer",
    "change_size_pct",
    "late_change",
]
CATEGORICAL = {
    "change_type": [c for c in CHANGE_TYPES if c != "none"],
    "material_group": list(MATERIAL_GROUPS)[1:],
    "region": REGIONS[1:],
}

LABELS = {
    "log_quantity": "Order quantity",
    "log_unit_price": "Unit price",
    "log_order_value": "Order value",
    "cust_change_rate": "Customer's past change rate",
    "cust_writeoff_rate": "Customer's past write-off rate",
    "high_change_customer": "High-change customer",
    "change_size_pct": "Size of change",
    "late_change": "Changed within 2 days of shipping",
    "change_type": "Change type",
    "material_group": "Material group",
    "region": "Region",
}


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["log_quantity"] = np.log1p(df["quantity"].astype(float))
    x["log_unit_price"] = np.log1p(df["unit_price"].astype(float))
    x["log_order_value"] = np.log1p(df["order_value"].astype(float))
    x["cust_change_rate"] = df["cust_change_rate"].astype(float)
    x["cust_writeoff_rate"] = df["cust_writeoff_rate"].astype(float)
    x["high_change_customer"] = df["high_change_customer"].astype(float)
    x["change_size_pct"] = df["change_size_pct"].astype(float)
    changed = df["change_type"] != "none"
    x["late_change"] = ((df["days_before_ship"].astype(float) <= 2) & changed).astype(float)
    for col, levels in CATEGORICAL.items():
        for lv in levels:
            x[f"{col}={lv}"] = (df[col] == lv).astype(float)
    return x


def band(p: float) -> str:
    if p < LOW_MAX:
        return "low"
    if p < HIGH_MIN:
        return "medium"
    return "high"


@dataclass
class RiskModel:
    scaler: StandardScaler
    clf: LogisticRegression
    columns: list[str]
    metrics: dict
    ref_z: np.ndarray  # typical unchanged order, the baseline drivers are measured against

    @classmethod
    def train(cls, df: pd.DataFrame | None = None) -> "RiskModel":
        df = generate() if df is None else df
        X = featurize(df)
        y = df["written_off"].to_numpy()
        Xtr, Xte, ytr, yte, dtr, dte = train_test_split(X, y, df, test_size=0.25, random_state=0, stratify=y)
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=0.5, max_iter=2000).fit(scaler.transform(Xtr), ytr)
        p = clf.predict_proba(scaler.transform(Xte))[:, 1]
        bands = pd.Series([band(v) for v in p])
        metrics = {
            "items": int(len(df)),
            "changed_share": round(float((df["change_type"] != "none").mean()), 3),
            "base_rate": round(float(y.mean()), 4),
            "auc": round(float(roc_auc_score(yte, p)), 3),
            "band_share": {b: round(float((bands == b).mean()), 3) for b in ["low", "medium", "high"]},
            "band_writeoff_rate": {
                b: round(float(yte[(bands == b).to_numpy()].mean()), 3) if (bands == b).any() else None
                for b in ["low", "medium", "high"]
            },
            "writeoff_rate_by_change": dte.assign(y=yte).groupby("change_type")["y"].mean().round(3).to_dict(),
            "test_items": int(len(yte)),
            "reviewed_share": round(float((bands != "low").mean()), 3),
            "writeoffs_caught": round(float(yte[(bands != "low").to_numpy()].sum() / max(1, yte.sum())), 3),
        }
        # Value view: what the Guard would have caught on held-out orders, by value.
        val = dte["order_value"].to_numpy()
        flag = (bands != "low").to_numpy()
        chg = (dte["change_type"] != "none").to_numpy()
        wo_val = (val * yte)
        metrics["writeoff_value_caught"] = round(float(wo_val[flag].sum() / max(1.0, wo_val.sum())), 3)
        metrics["changed_band_share"] = {
            b: round(float(((bands == b).to_numpy() & chg).sum() / max(1, chg.sum())), 3) for b in ["low", "medium", "high"]
        }
        metrics["flagged_from_changes"] = round(float((flag & chg).sum() / max(1, flag.sum())), 3)
        full = df.assign(wo_value=df["order_value"] * df["written_off"])
        g = full.groupby("change_type").agg(count=("written_off", "size"), writeoffs=("written_off", "sum"), wo_value=("wo_value", "sum"))
        metrics["by_change"] = {k: {kk: round(float(vv), 2) for kk, vv in row.items()} for k, row in g.to_dict("index").items()}
        metrics["writeoffs_total"] = int(full["written_off"].sum())
        ref_z = scaler.transform(Xtr[(dtr["change_type"] == "none").to_numpy()]).mean(axis=0)
        # Global feature importance: mean |contribution| per (grouped) feature on held-out orders.
        coef = clf.coef_[0]
        C = (scaler.transform(Xte) - ref_z) * coef
        groups: dict[str, np.ndarray] = {}
        for j, col in enumerate(X.columns):
            k = col.split("=")[0]
            groups[k] = groups.get(k, 0) + C[:, j]
        imp = {k: float(np.abs(v).mean()) for k, v in groups.items()}
        tot = sum(imp.values()) or 1.0
        # Diverging view: average push up (risk-raising) and push down (risk-lowering) per feature, same scale.
        metrics["importance"] = sorted(
            ({"feature": k, "label": LABELS.get(k, k), "share": round(imp[k] / tot, 4),
              "up": round(float(np.clip(groups[k], 0, None).mean()) / tot, 4),
              "down": round(float(np.clip(groups[k], None, 0).mean()) / tot, 4)} for k in imp),
            key=lambda d: -d["share"])
        metrics["change_type_effect"] = sorted(
            ({"level": col.split("=")[1], "odds_x": round(float(np.exp(coef[j] / scaler.scale_[j])), 2)}
             for j, col in enumerate(X.columns) if col.startswith("change_type=")), key=lambda d: -d["odds_x"])
        return cls(scaler, clf, list(X.columns), metrics, ref_z)

    def explain(self, order: dict) -> dict:
        row = featurize(pd.DataFrame([order]))[self.columns]
        z = self.scaler.transform(row)[0]
        coef = self.clf.coef_[0]
        contrib = (z - self.ref_z) * coef
        base_logit = float(self.clf.intercept_[0] + (self.ref_z * coef).sum())
        logit = base_logit + float(contrib.sum())
        p = 1 / (1 + math.exp(-logit))

        # Group one-hot columns into one readable driver each.
        grouped: dict[str, float] = {}
        shown: dict[str, str] = {}
        for col, c in zip(self.columns, contrib):
            key = col.split("=")[0]
            grouped[key] = grouped.get(key, 0.0) + float(c)
        for key in grouped:
            if key in CATEGORICAL:
                shown[key] = str(order.get(key, ""))
            elif key in ("log_quantity",):
                shown[key] = f"{order['quantity']:,}"
            elif key == "log_unit_price":
                shown[key] = f"${order['unit_price']:,.2f}"
            elif key == "log_order_value":
                shown[key] = f"${order['order_value']:,.0f}"
            elif key in ("cust_change_rate", "cust_writeoff_rate", "change_size_pct"):
                shown[key] = f"{float(order[key]) * 100:.1f}%"
            elif key == "high_change_customer":
                shown[key] = "yes" if order.get(key) else "no"
            elif key == "late_change":
                d = int(order.get('days_before_ship', 0))
                shown[key] = f"{d} day{'s' if d != 1 else ''} before ship"
        drivers = sorted(
            (
                {"feature": k, "label": LABELS.get(k, k), "value": shown.get(k, ""), "contribution": round(v, 3)}
                for k, v in grouped.items()
            ),
            key=lambda d: abs(d["contribution"]),
            reverse=True,
        )
        return {
            "probability": round(p, 4),
            "band": band(p),
            "baseline_probability": round(1 / (1 + math.exp(-base_logit)), 4),
            "drivers": drivers,
        }


_MODEL: RiskModel | None = None


def get_model() -> RiskModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = RiskModel.train()
    return _MODEL


if __name__ == "__main__":
    m = get_model()
    import json

    print(json.dumps(m.metrics, indent=2))
