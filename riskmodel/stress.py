"""Macroeconomic stress scenarios and partial dependence, both checked against the known truth.

Because the synthetic data comes from a known default process, the true effect of
a recession or of a borrower's debt-to-income ratio can be computed exactly, and
each model's answer can be compared with it.
"""

import numpy as np
import pandas as pd

from .capital import portfolio_capital
from .data import true_default_logit

SCENARIOS = {
    "Baseline": {"unemployment_rate": 0.0, "market_volatility": 0.0},
    "Adverse": {"unemployment_rate": 3.0, "market_volatility": 10.0},
    "Severe": {"unemployment_rate": 6.0, "market_volatility": 25.0},
}


def apply_scenario(df: pd.DataFrame, shocks: dict) -> pd.DataFrame:
    out = df.copy()
    for col, add in shocks.items():
        out[col] = out[col] + add
    return out


def true_pd(df: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + np.exp(-true_default_logit(df)))


def stress_table(df: pd.DataFrame, models: dict, features, lgd: float = 0.45, scenarios=SCENARIOS) -> pd.DataFrame:
    """Expected loss rate (EL / exposure) of the book under each scenario: the truth and each model.

    Also reports the IRB capital rate implied by the truth and by each model.
    """
    rows = []
    for sname, shocks in scenarios.items():
        s = apply_scenario(df, shocks)
        preds = {"True process": true_pd(s)}
        for mname, m in models.items():
            preds[mname] = m.predict_proba(s[features])[:, 1]
        for who, p in preds.items():
            cap = portfolio_capital(p, lgd, s["loan_amount"]).loc["All loans"]
            rows.append({"scenario": sname, "source": who, "mean_pd": float(np.mean(p)),
                         "el_rate": float(cap["el_rate"]), "capital_rate": float(cap["capital"] / cap["exposure"])})
    return pd.DataFrame(rows).set_index(["scenario", "source"])


def partial_dependence(df: pd.DataFrame, feature: str, grid, predict) -> np.ndarray:
    """Average predicted PD when `feature` is set to each grid value for every loan."""
    out = np.empty(len(grid))
    for i, v in enumerate(grid):
        out[i] = float(np.mean(predict(df.assign(**{feature: v}))))
    return out


def dti_effect(df: pd.DataFrame, models: dict, features, grid=None) -> pd.DataFrame:
    """Partial dependence on debt-to-income for the truth and each model.

    The true process has a cliff at 0.43, the usual lender limit; a model that has
    learned it shows a jump there.
    """
    grid = np.round(np.arange(0.05, 0.801, 0.01), 2) if grid is None else np.asarray(grid)
    out = {"True process": partial_dependence(df, "debt_to_income", grid, true_pd)}
    for name, m in models.items():
        out[name] = partial_dependence(df, "debt_to_income", grid, lambda d, m=m: m.predict_proba(d[features])[:, 1])
    return pd.DataFrame(out, index=pd.Index(grid, name="debt_to_income"))


def jump(curve: pd.Series, below: float = 0.40, above: float = 0.45) -> float:
    """Change in average PD across a debt-to-income interval."""
    idx = curve.index.to_numpy()
    return float(curve.iloc[np.argmin(np.abs(idx - above))] - curve.iloc[np.argmin(np.abs(idx - below))])
