"""Synthetic telecom-style churn data.

Customers are simulated from a known logit model so the true drivers of
churn are known. This is synthetic data, not a real customer base.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "tenure_months", "monthly_charges", "total_charges", "support_calls",
    "late_payments", "data_usage_gb", "contract_month_to_month",
    "contract_two_year", "paperless_billing", "has_streaming",
    "senior_citizen", "dependents",
]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def generate_customers(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Simulate customers; churn probability follows a known logit."""
    if n < 200:
        raise ValueError("n must be at least 200")
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(shape=1.7, scale=18.0, size=n).clip(0, 96)
    contract = rng.choice(["m2m", "one_year", "two_year"], size=n,
                          p=[0.55, 0.25, 0.20])
    # Longer-tenured customers are likelier to be on long contracts.
    monthly = rng.normal(72, 24, n).clip(18, 160)
    monthly += np.where(contract == "m2m", 6, -4)
    support_calls = rng.poisson(lam=1.1, size=n).clip(0, 9).astype(float)
    late = rng.poisson(lam=0.55, size=n).clip(0, 6).astype(float)
    usage = rng.gamma(shape=2.4, scale=16.0, size=n).clip(0, 220)
    paperless = (rng.random(n) < 0.62).astype(float)
    streaming = (rng.random(n) < 0.48).astype(float)
    senior = (rng.random(n) < 0.16).astype(float)
    dependents = (rng.random(n) < 0.31).astype(float)
    total = monthly * np.maximum(tenure, 1) * rng.uniform(0.92, 1.05, n)

    logit = (
        -1.55
        - 0.045 * tenure
        + 0.016 * monthly
        + 0.42 * support_calls
        + 0.55 * late
        - 0.006 * usage
        + np.where(contract == "m2m", 0.95, 0.0)
        + np.where(contract == "two_year", -0.85, 0.0)
        + 0.28 * paperless
        - 0.34 * streaming
        + 0.22 * senior
        - 0.38 * dependents
        + rng.normal(0, 0.35, n)  # unobserved heterogeneity
    )
    churn = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({
        "tenure_months": tenure.round(1), "monthly_charges": monthly.round(2),
        "total_charges": total.round(2), "support_calls": support_calls,
        "late_payments": late, "data_usage_gb": usage.round(1),
        "contract_month_to_month": (contract == "m2m").astype(float),
        "contract_two_year": (contract == "two_year").astype(float),
        "paperless_billing": paperless, "has_streaming": streaming,
        "senior_citizen": senior, "dependents": dependents, "churn": churn,
    })


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derived features: engagement and friction ratios."""
    out = frame[FEATURES].copy().astype(float)
    out["charges_per_gb"] = out["monthly_charges"] / (out["data_usage_gb"] + 1.0)
    out["support_per_year"] = out["support_calls"] / (out["tenure_months"] / 12 + 0.25)
    out["is_new_customer"] = (out["tenure_months"] <= 6).astype(float)
    out["high_charges_new"] = out["is_new_customer"] * out["monthly_charges"] / 100.0
    out["log_total_charges"] = np.log1p(out["total_charges"])
    return out


def stratified_split(frame, label="churn", test_frac=0.25, seed=7):
    """Split preserving the churn rate in both parts."""
    rng = np.random.default_rng(seed)
    parts_train, parts_test = [], []
    for _, group in frame.groupby(label):
        idx = rng.permutation(group.index.to_numpy())
        cut = int(len(idx) * test_frac)
        parts_test.append(frame.loc[idx[:cut]])
        parts_train.append(frame.loc[idx[cut:]])
    train = pd.concat(parts_train).sample(frac=1, random_state=seed).reset_index(drop=True)
    test = pd.concat(parts_test).sample(frac=1, random_state=seed).reset_index(drop=True)
    return train, test
