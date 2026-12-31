"""Expected loss and Basel IRB capital.

Expected loss of a loan is EL = PD x LGD x EAD. Capital covers the unexpected
loss: the Basel internal ratings-based (IRB) approach uses the one-factor Vasicek
model (the asymptotic single risk factor model). If a loan's credit quality
depends on one systematic factor with asset correlation R, then in a bad year
that occurs once in 1,000 the default rate rises from PD to

    N[(G(PD) + sqrt(R) G(0.999)) / sqrt(1 - R)]

where N is the standard normal distribution and G its inverse. The capital
requirement per unit of exposure is K = LGD x (that rate) - PD x LGD, and the
risk-weighted asset amount is RWA = 12.5 x K x EAD. The formulas follow the Basel
framework; the 1.06 scaling factor of Basel II, removed in the 2017 reforms, is
not applied.
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

PD_FLOOR = 0.0003   # the 0.03% PD floor of the Basel II IRB approach
CONFIDENCE = 0.999


def _pd(pd_):
    return np.clip(np.asarray(pd_, dtype=float), PD_FLOOR, 1 - 1e-9)


def retail_correlation(pd_) -> np.ndarray:
    """Asset correlation for other retail exposures: 3% for risky loans up to 16% for safe ones."""
    w = (1 - np.exp(-35 * _pd(pd_))) / (1 - math.exp(-35))
    return 0.03 * w + 0.16 * (1 - w)


def corporate_correlation(pd_) -> np.ndarray:
    """Asset correlation for corporate exposures: 12% to 24%."""
    w = (1 - np.exp(-50 * _pd(pd_))) / (1 - math.exp(-50))
    return 0.12 * w + 0.24 * (1 - w)


def stressed_pd(pd_, r) -> np.ndarray:
    """Default rate in the 1-in-1,000 year of the one-factor model."""
    return norm.cdf((norm.ppf(_pd(pd_)) + np.sqrt(r) * norm.ppf(CONFIDENCE)) / np.sqrt(1 - r))


def capital_k(pd_, lgd, asset_class: str = "retail", maturity: float = 2.5) -> np.ndarray:
    """Capital per unit of exposure, K. Retail has no maturity adjustment; corporate does."""
    p = _pd(pd_)
    if asset_class == "retail":
        r = retail_correlation(p)
        return np.asarray(lgd) * stressed_pd(p, r) - p * np.asarray(lgd)
    if asset_class == "corporate":
        r = corporate_correlation(p)
        b = (0.11852 - 0.05478 * np.log(p)) ** 2
        adj = (1 + (maturity - 2.5) * b) / (1 - 1.5 * b)
        return (np.asarray(lgd) * stressed_pd(p, r) - p * np.asarray(lgd)) * adj
    raise ValueError("asset_class must be 'retail' or 'corporate'")


def risk_weight(pd_, lgd, asset_class: str = "retail", maturity: float = 2.5) -> np.ndarray:
    """Risk weight as a fraction of exposure: 12.5 x K."""
    return 12.5 * capital_k(pd_, lgd, asset_class, maturity)


def portfolio_capital(pd_, lgd, ead, groups=None) -> pd.DataFrame:
    """EL, RWA and capital (8% of RWA, equal to K x EAD) for a retail book, in total and by group."""
    df = pd.DataFrame({"pd": np.asarray(pd_, dtype=float), "lgd": np.broadcast_to(lgd, len(ead)).astype(float),
                       "ead": np.asarray(ead, dtype=float)})
    df["el"] = df["pd"] * df["lgd"] * df["ead"]
    df["rwa"] = risk_weight(df["pd"], df["lgd"]) * df["ead"]
    df["group"] = "All loans" if groups is None else np.asarray(groups).astype(str)
    parts = [df.assign(group="All loans")] if groups is not None else []
    allrows = pd.concat([df] + parts)
    g = allrows.groupby("group", sort=True)
    out = pd.DataFrame({"loans": g.size(), "exposure": g["ead"].sum(), "mean_pd": g["pd"].mean(),
                        "expected_loss": g["el"].sum(), "rwa": g["rwa"].sum()})
    out["el_rate"] = out["expected_loss"] / out["exposure"]
    out["risk_weight"] = out["rwa"] / out["exposure"]
    out["capital"] = 0.08 * out["rwa"]
    return out


def simulate_losses(pd_, lgd, ead, sims: int = 20000, seed: int = 0, r=None) -> np.ndarray:
    """Portfolio loss distribution of the one-factor model for a large, fine-grained book.

    Draws the systematic factor Z; given Z, each loan defaults with probability
    N[(G(PD) - sqrt(R) Z) / sqrt(1 - R)], and in a book of many small loans the
    loss equals its expectation given Z. Returns one total loss per simulated year.
    """
    p = _pd(pd_)
    r = retail_correlation(p) if r is None else np.broadcast_to(r, p.shape)
    exposure = np.asarray(lgd, dtype=float) * np.asarray(ead, dtype=float)
    z = np.random.default_rng(seed).standard_normal(sims)
    g, sr, s1 = norm.ppf(p), np.sqrt(r), np.sqrt(1 - r)
    losses = np.empty(sims)
    for i in range(0, sims, 500):
        zc = z[i:i + 500, None]
        losses[i:i + 500] = (norm.cdf((g[None, :] - sr[None, :] * zc) / s1[None, :]) * exposure[None, :]).sum(axis=1)
    return losses
