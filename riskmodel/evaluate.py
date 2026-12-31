"""Training, scoring and the checks that make a risk model believable."""

import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from .data import CATEGORICAL, NUMERIC, TARGET
from .models import SVM_MAX_ROWS, build_models

FEATURES = NUMERIC + CATEGORICAL
LGD = 0.45   # share of the loan lost when a borrower defaults, a common regulatory assumption


def ks_statistic(y_true, score) -> float:
    """Largest gap between the score distributions of defaulters and non-defaulters."""
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.max(tpr - fpr))


def metrics(y_true, p) -> dict:
    return {"auc": float(roc_auc_score(y_true, p)), "pr_auc": float(average_precision_score(y_true, p)),
            "ks": ks_statistic(y_true, p), "brier": float(brier_score_loss(y_true, p)),
            "log_loss": float(log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6)))}


def split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 0):
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)


def out_of_time_split(df: pd.DataFrame, cutoff="2020-03-01", end="2021-07-01"):
    """Train on loans made before the recession, test on loans made during it."""
    m = df["origination_month"]
    return df[m < cutoff], df[(m >= cutoff) & (m < end)]


def _fit(name, model, train, seed):
    if name.startswith("SVM") and len(train) > SVM_MAX_ROWS:
        train, _ = train_test_split(train, train_size=SVM_MAX_ROWS, stratify=train[TARGET], random_state=seed)
    model.fit(train[FEATURES], train[TARGET])
    return model


def compare(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0, fast: bool = False, only=None):
    """Fit every model on `train`, score on `test`. Returns (table, fitted models, test probabilities)."""
    rows, fitted, probs = [], {}, {}
    for name, model in build_models(seed, fast).items():
        if only and name not in only:
            continue
        t0 = time.time()
        _fit(name, model, train, seed)
        p = model.predict_proba(test[FEATURES])[:, 1]
        rows.append(dict(model=name, **metrics(test[TARGET], p), seconds=round(time.time() - t0, 1)))
        fitted[name], probs[name] = model, p
    table = pd.DataFrame(rows).set_index("model").sort_values("auc", ascending=False)
    return table, fitted, probs


def calibration_table(y_true, p, bins: int = 10) -> pd.DataFrame:
    """Predicted against actual default rate in equal-size score groups."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    out = df.groupby("bin").agg(loans=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    return out


def risk_bands(y_true, p, loan_amount) -> pd.DataFrame:
    """Grades A to E by predicted probability of default, with actual default rate and expected loss."""
    cuts = [0, 0.04, 0.08, 0.15, 0.30, 1.0]
    labels = ["A", "B", "C", "D", "E"]
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p), "amt": np.asarray(loan_amount)})
    df["grade"] = pd.cut(df["p"], cuts, labels=labels, include_lowest=True)
    df["el"] = df["p"] * LGD * df["amt"]
    g = df.groupby("grade", observed=False)
    lent = g["amt"].sum()
    return pd.DataFrame({"loans": g.size(), "predicted_pd": g["p"].mean(), "actual_default_rate": g["y"].mean(),
                         "expected_loss_per_100": (g["el"].sum() / lent.where(lent > 0)) * 100})


def importance(model, test: pd.DataFrame, seed: int = 0, repeats: int = 5) -> pd.Series:
    """Permutation importance: how much the AUC drops when a feature is shuffled."""
    r = permutation_importance(model, test[FEATURES], test[TARGET], scoring="roc_auc", n_repeats=repeats,
                               random_state=seed, n_jobs=-1)
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
