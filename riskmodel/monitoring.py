"""Monitoring a model after it goes live: population stability and performance by quarter.

The population stability index compares the distribution of a variable now with
its distribution when the model was built:

    PSI = sum over bins of (a_i - e_i) * ln(a_i / e_i)

where e_i and a_i are the shares of the reference and current populations in bin
i, with bins set by the reference deciles. A common rule of thumb: below 0.10 is
stable, 0.10 to 0.25 is a moderate shift worth watching, above 0.25 is a major
shift that calls for review.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FLOOR = 1e-4   # share given to an empty bin so the logarithm stays finite


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of `actual` against the reference sample `expected`."""
    e, a = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e_share = np.histogram(e, edges)[0] / len(e)
    a_share = np.histogram(a, edges)[0] / len(a)
    e_share, a_share = np.maximum(e_share, FLOOR), np.maximum(a_share, FLOOR)
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def psi_label(value: float) -> str:
    return "stable" if value < 0.10 else ("moderate shift" if value < 0.25 else "major shift")


def quarterly_report(df: pd.DataFrame, score, reference_mask, target: str = "default_12m",
                     features=("unemployment_rate", "debt_to_income", "income")) -> pd.DataFrame:
    """One row per origination quarter after the reference period.

    Columns: loans, actual default rate, mean predicted PD, AUC, and the PSI of the
    score and of selected features against the reference period.
    """
    df = df.assign(_score=np.asarray(score, dtype=float))
    ref = df[np.asarray(reference_mask)]
    rest = df[~np.asarray(reference_mask)]
    rows = []
    for q, g in rest.groupby(rest["origination_month"].dt.to_period("Q")):
        row = {"quarter": str(q), "loans": len(g), "default_rate": g[target].mean(), "mean_predicted_pd": g["_score"].mean(),
               "auc": roc_auc_score(g[target], g["_score"]) if g[target].nunique() == 2 else np.nan,
               "psi_score": psi(ref["_score"], g["_score"])}
        for f in features:
            row["psi_" + f] = psi(ref[f], g[f])
        rows.append(row)
    return pd.DataFrame(rows).set_index("quarter")
