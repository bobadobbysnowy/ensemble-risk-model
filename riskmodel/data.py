"""Synthetic loan data with a known default process. No real borrowers.

Each loan has borrower features, loan features and the economy at the month it
was made. Default within 12 months follows a logistic model with deliberate
non-linear parts (a debt-to-income cliff, an interaction between debt load and
credit card use, a hump in loan size), so that methods able to learn such
shapes have something to find. A recession in 2020 and 2021 raises defaults.
"""

import numpy as np
import pandas as pd

NUMERIC = ["income", "loan_amount", "debt_to_income", "credit_utilization", "delinquencies_2y",
           "employment_years", "credit_history_years", "unemployment_rate", "rate_change_12m", "market_volatility"]
CATEGORICAL = ["home_ownership", "purpose"]
TARGET = "default_12m"


def macro_path(start="2015-01-01", months=120, seed=0) -> pd.DataFrame:
    """A made-up monthly economy: unemployment, the 12-month change in policy rates, and a volatility index."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=months, freq="MS")
    t = np.arange(months)
    recession = np.asarray((idx >= "2020-03-01") & (idx <= "2021-06-01"), dtype=float)
    since_start = np.asarray((idx.year - 2020) * 12 + idx.month - 4, dtype=float).clip(0)
    unemployment = 5.0 - 0.012 * t + 4.5 * recession * np.exp(-since_start / 9) + rng.normal(0, 0.15, months)
    rate_change = 0.8 * np.sin(t / 14) - 1.5 * recession + rng.normal(0, 0.1, months)
    volatility = 15 + 3 * np.sin(t / 7) + 18 * recession + rng.normal(0, 1.5, months)
    return pd.DataFrame({"month": idx, "unemployment_rate": unemployment.clip(3, 15),
                         "rate_change_12m": rate_change, "market_volatility": volatility.clip(9, 60)})


def true_default_logit(df: pd.DataFrame) -> np.ndarray:
    """The planted default process, in log-odds."""
    dti, util = df["debt_to_income"].to_numpy(), df["credit_utilization"].to_numpy()
    size = np.log(df["loan_amount"].to_numpy() / 15000)
    return (-3.1
            + 2.2 * (dti > 0.43)                       # cliff: lenders' usual DTI limit
            + 3.0 * dti * util                         # debt load and card use together
            + 0.55 * df["delinquencies_2y"].clip(upper=4).to_numpy()
            - 0.45 * np.log1p(df["income"].to_numpy() / 1e4)
            + 0.35 * size ** 2                         # very small and very large loans are riskier
            - 0.06 * df["employment_years"].clip(upper=10).to_numpy()
            - 0.03 * df["credit_history_years"].clip(upper=25).to_numpy()
            + 0.30 * (df["unemployment_rate"].to_numpy() - 5.0)
            + 0.02 * (df["market_volatility"].to_numpy() - 15)
            + np.where(df["home_ownership"].to_numpy() == "rent", 0.35, 0.0)
            + np.where(df["purpose"].to_numpy() == "small_business", 0.6, 0.0)
            + np.where(df["purpose"].to_numpy() == "debt_consolidation", 0.15, 0.0)) + 0.9


def generate(n: int = 20000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    macro = macro_path(seed=seed + 1)
    month = rng.integers(0, len(macro), n)
    income = np.exp(rng.normal(np.log(62000), 0.5, n)).round(-2)
    df = pd.DataFrame({
        "origination_month": macro["month"].to_numpy()[month],
        "income": income,
        "loan_amount": np.exp(rng.normal(np.log(14000), 0.7, n)).clip(1000, 80000).round(-2),
        "debt_to_income": rng.beta(2.2, 5.0, n).round(3),
        "credit_utilization": rng.beta(1.8, 2.6, n).round(3),
        "delinquencies_2y": rng.poisson(0.35, n),
        "employment_years": rng.gamma(2.0, 3.0, n).clip(0, 40).round(1),
        "credit_history_years": rng.gamma(3.0, 4.0, n).clip(0.5, 50).round(1),
        "home_ownership": rng.choice(["mortgage", "own", "rent"], n, p=[0.45, 0.12, 0.43]),
        "purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "car", "small_business", "other"],
                              n, p=[0.45, 0.2, 0.1, 0.1, 0.05, 0.1]),
    })
    for c in ("unemployment_rate", "rate_change_12m", "market_volatility"):
        df[c] = macro[c].to_numpy()[month].round(3)
    p = 1 / (1 + np.exp(-true_default_logit(df)))
    df[TARGET] = (rng.random(n) < p).astype(int)
    df["true_pd"] = p
    return df.sort_values("origination_month").reset_index(drop=True)
