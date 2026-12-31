"""Tests for the December 2026 extension: calibration, capital, profit cut-off, monitoring, stress."""
import math

import numpy as np
import pandas as pd
import pytest

from riskmodel import calibration, capital, data, decision, monitoring, stress


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


@pytest.fixture(scope="module")
def planted():
    """True PDs, outcomes drawn from them, and an overconfident distortion of the PDs."""
    rng = np.random.default_rng(0)
    p = sigmoid(rng.normal(-2.0, 1.0, 60000))
    y = (rng.random(p.size) < p).astype(int)
    distorted = sigmoid(2 * logit(p) + 0.5)        # so logit(p) = -0.25 + 0.5 * logit(distorted)
    return p, y, distorted


# ---------- calibration
def test_platt_recovers_the_planted_distortion(planted):
    p, y, q = planted
    c = calibration.Calibrator("platt").fit(q, y)
    assert c.a_ == pytest.approx(-0.25, abs=0.05) and c.b_ == pytest.approx(0.5, abs=0.03)
    assert np.mean(np.abs(c.predict(q) - p)) < 0.005
    assert calibration.calibration_slope(y, q)["slope"] == pytest.approx(0.5, abs=0.03)
    assert calibration.calibration_slope(y, p)["slope"] == pytest.approx(1.0, abs=0.05)


def test_isotonic_is_monotone_and_fixes_calibration(planted):
    p, y, q = planted
    half = len(y) // 2
    iso = calibration.Calibrator("isotonic").fit(q[:half], y[:half])
    out = iso.predict(q[half:])
    order = np.argsort(q[half:])
    assert np.all(np.diff(out[order]) >= -1e-12) and out.min() > 0 and out.max() < 1
    before = calibration.expected_calibration_error(y[half:], q[half:])
    after = calibration.expected_calibration_error(y[half:], out)
    assert before > 0.03 and after < 0.01
    with pytest.raises(ValueError):
        calibration.Calibrator("beta")


def test_brier_decomposition_is_exact_for_binned_forecasts():
    rng = np.random.default_rng(1)
    levels = np.linspace(0.05, 0.5, 10)
    p = np.repeat(levels, 1000)                     # constant within each decile bin
    y = (rng.random(p.size) < p).astype(int)
    d = calibration.brier_decomposition(y, p)
    assert d["within_bin"] == pytest.approx(0.0, abs=1e-12)
    assert d["brier"] == pytest.approx(d["reliability"] - d["resolution"] + d["uncertainty"])
    assert d["uncertainty"] == pytest.approx(y.mean() * (1 - y.mean()))
    assert d["reliability"] < 0.001


# ---------- Basel IRB capital
def test_corporate_risk_weights_match_the_basel_illustrative_table():
    # Basel II framework (2006), Annex 5: corporate, LGD 45%, maturity 2.5 years
    rw = capital.risk_weight([0.0003, 0.001, 0.01], 0.45, "corporate")
    assert rw == pytest.approx([0.1444, 0.2965, 0.9232], abs=5e-5)
    short = capital.risk_weight(0.01, 0.45, "corporate", maturity=1.0)
    assert short < rw[2]
    with pytest.raises(ValueError):
        capital.capital_k(0.01, 0.45, "sovereign")


def test_retail_correlation_floor_and_linearity_in_lgd():
    assert 0.158 < capital.retail_correlation(1e-6) < 0.16      # 16% for the safest loans, at the PD floor
    assert capital.retail_correlation(0.5) == pytest.approx(0.03, abs=1e-6)
    assert capital.capital_k(0.0001, 0.45) == pytest.approx(capital.capital_k(capital.PD_FLOOR, 0.45))
    assert capital.capital_k(0.02, 0.9) == pytest.approx(2 * capital.capital_k(0.02, 0.45))
    # K is the 99.9% conditional loss minus EL
    r = capital.retail_correlation(0.02)
    assert capital.capital_k(0.02, 0.45) == pytest.approx(0.45 * capital.stressed_pd(0.02, r) - 0.02 * 0.45)


def test_simulated_99_9_loss_equals_el_plus_irb_capital():
    rng = np.random.default_rng(2)
    pd_ = sigmoid(rng.normal(-2.5, 1.0, 400))
    ead = rng.uniform(1000, 30000, 400)
    losses = capital.simulate_losses(pd_, 0.45, ead, sims=200000, seed=3)
    book = capital.portfolio_capital(pd_, 0.45, ead).loc["All loans"]
    assert losses.mean() == pytest.approx(book["expected_loss"], rel=0.01)
    assert np.quantile(losses, 0.999) == pytest.approx(book["expected_loss"] + book["capital"], rel=0.02)


def test_portfolio_capital_groups_add_up():
    pd_ = np.array([0.01, 0.02, 0.1, 0.3])
    ead = np.array([100.0, 200.0, 300.0, 400.0])
    t = capital.portfolio_capital(pd_, 0.45, ead, ["A", "A", "B", "B"])
    assert t.loc["All loans", "expected_loss"] == pytest.approx(float(np.sum(pd_ * 0.45 * ead)))
    assert t.loc[["A", "B"], ["loans", "exposure", "expected_loss", "rwa"]].sum().to_numpy() == pytest.approx(
        t.loc["All loans", ["loans", "exposure", "expected_loss", "rwa"]].to_numpy().astype(float))
    assert t["capital"].to_numpy() == pytest.approx(0.08 * t["rwa"].to_numpy())


# ---------- profit cut-off
def test_profit_curve_hand_case_and_break_even():
    assert decision.break_even_pd(0.05, 0.45) == pytest.approx(0.10)
    y, p, amt = np.array([0, 1, 0, 1]), np.array([0.02, 0.05, 0.2, 0.5]), np.array([100.0, 100.0, 100.0, 100.0])
    c = decision.profit_curve(y, p, amt, cutoffs=[0.01, 0.03, 0.1, 0.3, 0.6])
    assert c["profit"].tolist() == pytest.approx([0.0, 5.0, -40.0, -35.0, -80.0])
    assert c["approved"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_best_realized_cutoff_is_the_break_even_pd_when_calibrated():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.0, 0.4, 400000)
    y = (rng.random(p.size) < p).astype(int)
    best = decision.best_cutoff(decision.profit_curve(y, p, np.ones(p.size)))
    assert best["cutoff"] == pytest.approx(0.10, abs=0.01)
    # overconfident scores move the best cut-off away from the break-even PD
    over = sigmoid(2 * logit(np.clip(p, 1e-4, None)) + 1.0)
    t = decision.decision_table(y, np.ones(p.size), {"calibrated": p, "overconfident": over})
    assert t.loc["calibrated", "profit_at_break_even"] > t.loc["overconfident", "profit_at_break_even"]
    assert abs(t.loc["overconfident", "best_cutoff"] - 0.10) > 0.05


# ---------- monitoring
def test_psi_hand_value_and_basic_properties():
    assert monitoring.psi([1, 2, 3, 4], [1, 1, 1, 4], bins=2) == pytest.approx(0.25 * math.log(1.5) + 0.25 * math.log(2))
    rng = np.random.default_rng(5)
    ref = rng.normal(0, 1, 20000)
    assert monitoring.psi(ref, rng.normal(0, 1, 20000)) < 0.01
    small, big = monitoring.psi(ref, rng.normal(0.3, 1, 20000)), monitoring.psi(ref, rng.normal(1.0, 1, 20000))
    assert 0.05 < small < big and monitoring.psi_label(small) != "major shift" and monitoring.psi_label(big) == "major shift"


def test_quarterly_report_covers_only_the_monitored_period():
    df = data.generate(6000, seed=5)
    ref = (df["origination_month"] < "2020-01-01").to_numpy()
    rep = monitoring.quarterly_report(df, df["true_pd"], ref)
    assert rep.index[0] == "2020Q1" and rep["loans"].sum() == int((~ref).sum())
    assert rep.loc["2020Q2", "psi_unemployment_rate"] > 0.25 > rep["psi_debt_to_income"].max()
    assert rep["mean_predicted_pd"].corr(rep["default_rate"]) > 0.8


# ---------- stress and partial dependence against the truth
class Oracle:
    """A 'model' that returns the true default probability, to check the plumbing."""

    def predict_proba(self, X):
        p = stress.true_pd(X)
        return np.column_stack([1 - p, p])


class NoCliff:
    """The true process with the debt-to-income cliff removed."""

    def predict_proba(self, X):
        p = sigmoid(data.true_default_logit(X) - 2.2 * (X["debt_to_income"].to_numpy() > 0.43))
        return np.column_stack([1 - p, p])


def test_stress_table_against_the_true_process():
    df = data.generate(2000, seed=6)
    assert stress.true_pd(df) == pytest.approx(df["true_pd"].to_numpy())
    feats = list(df.columns)
    t = stress.stress_table(df, {"oracle": Oracle()}, feats)
    for s in stress.SCENARIOS:
        assert t.loc[(s, "oracle"), "el_rate"] == pytest.approx(t.loc[(s, "True process"), "el_rate"])
    el = t.xs("True process", level="source")["el_rate"]
    assert el["Baseline"] < el["Adverse"] < el["Severe"]


def test_partial_dependence_finds_the_planted_cliff():
    df = data.generate(1500, seed=7)
    feats = list(df.columns)
    pdp = stress.dti_effect(df, {"oracle": Oracle(), "no cliff": NoCliff()}, feats,
                            grid=np.round(np.arange(0.3, 0.6, 0.05), 2))
    assert pdp["oracle"].to_numpy() == pytest.approx(pdp["True process"].to_numpy())
    assert stress.jump(pdp["True process"]) > 0.2 > 0.05 > stress.jump(pdp["no cliff"])
