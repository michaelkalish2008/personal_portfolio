"""Monte Carlo simulation of a 90-day ChangeSentry pilot.

Each simulated pilot draws ~90 days of orders (bootstrap from held-out orders the
model never trained on), scores them, sends orders above the review threshold to a
person, and lets reviewers stop a written-off order with an uncertain catch rate.

Uncertain inputs, drawn fresh in every simulated pilot:
  - order volume: Poisson around the 12-month run rate
  - reviewer catch rate: Beta with the chosen mean (concentration 25)
  - minutes per manual re-check today, and per guided review: triangular around the chosen value

No MCMC needed here: the only learned quantity during a pilot is the catch rate,
and a Beta prior with binomial outcomes updates in closed form (see `update_catch_rate`).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.model_selection import train_test_split

from .data import generate
from .model import featurize, get_model

from .data import PERIOD_DAYS as DAYS_IN_DATA
TARGET_REDUCTION = 0.50


@lru_cache(maxsize=1)
def _pool():
    df = generate()
    X = featurize(df)
    y = df["written_off"].to_numpy()
    _, Xte, _, yte, _, dte = train_test_split(X, y, df, test_size=0.25, random_state=0, stratify=y)
    m = get_model()
    p = m.clf.predict_proba(m.scaler.transform(Xte))[:, 1]
    scale = 1.0  # values are already in dollars for the synthetic company
    return {
        "p": p,
        "y": yte.astype(bool),
        "value": dte["order_value"].to_numpy() * scale,
        "changed": (dte["change_type"] != "none").to_numpy(),
        "rate_per_day": len(df) / DAYS_IN_DATA,
    }


def _tri(rng, mode, n):
    return rng.triangular(0.7 * mode, mode, 1.6 * mode, n)


def simulate(threshold=0.05, catch_rate=0.80, min_manual=12.0, min_review=5.0, sims=2000, days=90, seed=7):
    P = _pool()
    rng = np.random.default_rng(seed)
    N = len(P["p"])
    a = catch_rate * 25
    catch = rng.beta(a, 25 - a, sims)
    t_man, t_rev = _tri(rng, min_manual, sims), _tri(rng, min_review, sims)
    n_orders = rng.poisson(P["rate_per_day"] * days, sims)
    red, saved, wo_asis, hrs_asis, hrs_new, reviews = (np.empty(sims) for _ in range(6))
    for i in range(sims):
        idx = rng.integers(0, N, n_orders[i])
        p, y, v, ch = P["p"][idx], P["y"][idx], P["value"][idx], P["changed"][idx]
        flag = p >= threshold
        wo = v[y]
        hit = flag[y] & (rng.random(wo.size) < catch[i])
        wo_asis[i] = wo.sum()
        saved[i] = wo[hit].sum()
        red[i] = saved[i] / max(1.0, wo_asis[i])
        reviews[i] = flag.sum()
        hrs_asis[i] = ch.sum() * t_man[i] / 60  # today: every changed order is re-checked by hand
        hrs_new[i] = flag.sum() * t_rev[i] / 60  # with the Guard: only flagged orders, with cause + draft ready
    q = lambda x: [float(np.percentile(x, k)) for k in (10, 50, 90)]
    labor_red = 1 - hrs_new / hrs_asis
    hist, edges = np.histogram(red, bins=30, range=(0, 1))
    lhist, ledges = np.histogram(labor_red, bins=30, range=(0, 1))
    shist, sedges = np.histogram(saved, bins=30, range=(0, float(np.percentile(saved, 99.5))))
    return {
        "inputs": {"threshold": threshold, "catch_rate": catch_rate, "min_manual": min_manual,
                   "min_review": min_review, "sims": sims, "days": days},
        "target": TARGET_REDUCTION,
        "p_hit_target": float((red >= TARGET_REDUCTION).mean()),
        "reduction": q(red),
        "saved": q(saved),
        "writeoff_asis": q(wo_asis),
        "hours_asis": q(hrs_asis),
        "hours_new": q(hrs_new),
        "labor_reduction": q(labor_red),
        "reviews": q(reviews),
        "orders": q(n_orders),
        "hist": {"counts": hist.tolist(), "edges": edges.tolist()},
        "labor_hist": {"counts": lhist.tolist(), "edges": ledges.tolist()},
        "saved_hist": {"counts": shist.tolist(), "edges": sedges.tolist()},
    }


def sweep(catch_rate=0.80, min_manual=12.0, min_review=5.0, sims=2000):
    """Trade-off curve: review threshold vs. chance of hitting the target and labor saved."""
    out = []
    for t in (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20):
        r = simulate(t, catch_rate, min_manual, min_review, sims=sims, seed=7)
        out.append({"threshold": t, "p_hit": r["p_hit_target"], "reduction": r["reduction"][1],
                    "labor_reduction": r["labor_reduction"][1], "reviews_per_day": r["reviews"][1] / 90,
                    "saved": r["saved"][1], "hours_new": r["hours_new"][1], "hours_asis": r["hours_asis"][1]})
    return out


def update_catch_rate(prior_mean: float, caught: int, missed: int, k: float = 25.0) -> dict:
    """Closed-form Beta-binomial update once pilot reviews start coming back."""
    a, b = prior_mean * k + caught, (1 - prior_mean) * k + missed
    from scipy.stats import beta  # scipy ships with scikit-learn

    return {"mean": a / (a + b), "p10": float(beta.ppf(0.1, a, b)), "p90": float(beta.ppf(0.9, a, b))}


if __name__ == "__main__":
    import json, time

    t = time.time()
    r = simulate()
    print(json.dumps({k: v for k, v in r.items() if "hist" not in k}, indent=1))
    print("secs", round(time.time() - t, 2))
    t = time.time()
    for s in sweep():
        print(s)
    print("secs", round(time.time() - t, 2))
