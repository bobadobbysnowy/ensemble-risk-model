"""Probability calibration: Platt scaling, isotonic regression and the measures that judge them.

A model can rank borrowers well (high AUC) and still give the wrong default
probabilities. Pricing, expected loss and capital all use the probability itself,
so it has to be calibrated: among loans given a 10% PD, about 10% should default.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def logistic_fit(x, y, iters: int = 50) -> tuple[float, float]:
    """Unpenalized logistic regression of y on one variable x by Newton-Raphson. Returns (a, b)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([np.log(y.mean() / (1 - y.mean())), 0.0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        w = p * (1 - p)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-10 * np.eye(2), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


class Calibrator:
    """Maps raw scores to calibrated probabilities. Fit on a calibration set the model never saw.

    method="platt": logistic regression of the outcome on the logit of the score,
    p = 1 / (1 + exp(-(a + b * logit(score)))). Two parameters, smooth, monotone.
    method="isotonic": the best non-decreasing step function (pool adjacent violators).
    More flexible, needs more data.
    """

    def __init__(self, method: str = "platt"):
        if method not in ("platt", "isotonic"):
            raise ValueError("method must be 'platt' or 'isotonic'")
        self.method = method

    def fit(self, score, y):
        score, y = np.asarray(score, dtype=float), np.asarray(y, dtype=int)
        if self.method == "platt":
            self.a_, self.b_ = logistic_fit(_logit(score), y)
        else:
            self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(score, y)
        return self

    def predict(self, score):
        score = np.asarray(score, dtype=float)
        if self.method == "platt":
            return 1 / (1 + np.exp(-(self.a_ + self.b_ * _logit(score))))
        return np.clip(self.iso_.predict(score), EPS, 1 - EPS)


def reliability(y, p, bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Reliability curve: mean predicted against observed default rate per bin."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if strategy == "quantile":
        b = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False).to_numpy()
    else:
        b = np.minimum((p * bins).astype(int), bins - 1)
    df = pd.DataFrame({"bin": b, "y": y, "p": p})
    out = df.groupby("bin").agg(loans=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    return out


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Loan-weighted mean of |predicted - actual| over equal-size bins."""
    r = reliability(y, p, bins)
    return float(np.sum(r["loans"] * np.abs(r["predicted"] - r["actual"])) / r["loans"].sum())


def brier_decomposition(y, p, bins: int = 10) -> dict:
    """Murphy (1973) decomposition: Brier = reliability - resolution + uncertainty.

    Reliability (lower is better) measures miscalibration, resolution (higher is
    better) how far the bins' default rates spread from the overall rate, and
    uncertainty = base rate * (1 - base rate) depends on the data only. The identity
    is exact when the forecast is constant within each bin; otherwise a small
    within-bin term is left over, reported as `within_bin`.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    r = reliability(y, p, bins)
    w = r["loans"].to_numpy() / len(y)
    base = y.mean()
    rel = float(np.sum(w * (r["predicted"] - r["actual"]) ** 2))
    res = float(np.sum(w * (r["actual"] - base) ** 2))
    unc = float(base * (1 - base))
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "reliability": rel, "resolution": res, "uncertainty": unc,
            "within_bin": brier - (rel - res + unc)}


def calibration_slope(y, p) -> dict:
    """Logistic regression of the outcome on logit(p). A calibrated model has intercept 0 and slope 1.

    A slope below 1 means the predictions are too extreme; above 1, too timid.
    """
    a, b = logistic_fit(_logit(p), y)
    return {"intercept": a, "slope": b}


def summary(y, p, bins: int = 10) -> dict:
    """Every calibration measure for one set of predictions."""
    d = brier_decomposition(y, p, bins)
    s = calibration_slope(y, p)
    return {"mean_predicted": float(np.mean(p)), "default_rate": float(np.mean(y)), "brier": d["brier"],
            "reliability": d["reliability"], "resolution": d["resolution"],
            "ece": expected_calibration_error(y, p, bins), "slope": s["slope"], "intercept": s["intercept"]}
