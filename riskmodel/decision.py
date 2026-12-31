"""Choosing the approval cut-off by profit rather than by accuracy.

A simple one-year view of a loan of amount A: if the borrower repays, the lender
earns a net margin m x A; if the borrower defaults, it loses LGD x A. Approving a
loan with default probability PD is worth (1 - PD) m A - PD x LGD x A, which is
positive when

    PD < m / (m + LGD).

So with calibrated probabilities the best cut-off is known in advance: 10% for a
5% margin and 45% LGD. With miscalibrated probabilities it moves, which is one
reason calibration matters.
"""

import numpy as np
import pandas as pd

MARGIN = 0.05   # net interest margin earned on a loan that is repaid, after funding and servicing costs


def break_even_pd(margin: float = MARGIN, lgd: float = 0.45) -> float:
    return margin / (margin + lgd)


def loan_profit(y, amount, margin: float = MARGIN, lgd: float = 0.45) -> np.ndarray:
    """Realized profit of each loan if it were approved."""
    y, amount = np.asarray(y), np.asarray(amount, dtype=float)
    return np.where(y == 1, -lgd * amount, margin * amount)


def profit_curve(y, p, amount, margin: float = MARGIN, lgd: float = 0.45, cutoffs=None) -> pd.DataFrame:
    """Realized profit, approval rate and default rate among approved loans for each cut-off.

    A loan is approved when its predicted PD is below the cut-off.
    """
    cutoffs = np.round(np.arange(0.01, 0.601, 0.005), 3) if cutoffs is None else np.asarray(cutoffs)
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    gain = loan_profit(y, amount, margin, lgd)
    order = np.argsort(p)
    ps, gs, ys = p[order], np.cumsum(gain[order]), np.cumsum(y[order])
    k = np.searchsorted(ps, cutoffs, side="left")          # number approved at each cut-off
    profit = np.where(k > 0, gs[np.maximum(k - 1, 0)], 0.0)
    bad = np.where(k > 0, ys[np.maximum(k - 1, 0)], 0)
    return pd.DataFrame({"approved": k / len(p), "default_rate_approved": np.where(k > 0, bad / np.maximum(k, 1), np.nan),
                         "profit": profit}, index=pd.Index(cutoffs, name="cutoff"))


def best_cutoff(curve: pd.DataFrame) -> dict:
    i = curve["profit"].idxmax()
    return {"cutoff": float(i), "profit": float(curve.loc[i, "profit"]), "approved": float(curve.loc[i, "approved"])}


def decision_table(y, amount, scores: dict, margin: float = MARGIN, lgd: float = 0.45) -> pd.DataFrame:
    """For each set of scores: profit at the break-even cut-off, the best realized cut-off and its profit.

    `scores` maps a name to predicted PDs. Profit is in the same units as `amount`.
    """
    be = break_even_pd(margin, lgd)
    total = loan_profit(y, amount, margin, lgd)
    rows = []
    for name, p in scores.items():
        curve = profit_curve(y, p, amount, margin, lgd)
        best = best_cutoff(curve)
        approve = np.asarray(p) < be
        rows.append({"scores": name, "profit_at_break_even": float(total[approve].sum()),
                     "approved_at_break_even": float(approve.mean()), "best_cutoff": best["cutoff"],
                     "profit_at_best_cutoff": best["profit"]})
    out = pd.DataFrame(rows).set_index("scores")
    out.attrs["approve_all"] = float(total.sum())
    out.attrs["break_even_pd"] = be
    return out
