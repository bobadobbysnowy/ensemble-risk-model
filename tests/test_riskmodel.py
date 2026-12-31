import json

import numpy as np
import pandas as pd
import pytest

from riskmodel import data, evaluate
from riskmodel.cli import run
from riskmodel.models import build_models


@pytest.fixture(scope="module")
def df():
    return data.generate(6000, seed=11)


def test_generator_is_repeatable_and_plausible(df):
    again = data.generate(6000, seed=11)
    pd.testing.assert_frame_equal(df, again)
    assert 0.05 < df[data.TARGET].mean() < 0.25
    assert set(data.NUMERIC + data.CATEGORICAL + [data.TARGET]) <= set(df.columns)
    assert df["debt_to_income"].between(0, 1).all() and (df["income"] > 0).all()


def test_recession_raises_defaults(df):
    m = df["origination_month"]
    during = df[(m >= "2020-03-01") & (m < "2021-07-01")][data.TARGET].mean()
    before = df[m < "2019-01-01"][data.TARGET].mean()
    assert during > before


def test_ks_statistic():
    assert evaluate.ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert evaluate.ks_statistic([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.5)


def test_metrics_reward_the_true_probabilities(df):
    rng = np.random.default_rng(0)
    good = evaluate.metrics(df[data.TARGET], df["true_pd"])
    noise = evaluate.metrics(df[data.TARGET], rng.random(len(df)))
    assert good["auc"] > noise["auc"] + 0.2 and good["brier"] < noise["brier"]


def test_every_model_fits_and_returns_probabilities(df):
    train, test = evaluate.split(df.iloc[:2500], seed=1)
    for name, model in build_models(seed=0, fast=True).items():
        model.fit(train[evaluate.FEATURES], train[data.TARGET])
        p = model.predict_proba(test[evaluate.FEATURES])[:, 1]
        assert p.shape == (len(test),) and np.all((p >= 0) & (p <= 1)), name


def test_ensembles_beat_the_linear_baseline_on_nonlinear_risk(df):
    train, test = evaluate.split(df, seed=2)
    table, _, _ = evaluate.compare(train, test, seed=0, fast=True,
                                   only={"Logistic regression", "Random forest", "Gradient boosting"})
    assert table.loc["Gradient boosting", "auc"] > table.loc["Logistic regression", "auc"]
    assert table.loc["Gradient boosting", "brier"] < table.loc["Logistic regression", "brier"]


def test_out_of_time_split_never_mixes_periods(df):
    pre, during = evaluate.out_of_time_split(df)
    assert pre["origination_month"].max() < during["origination_month"].min()
    assert len(pre) > len(during) > 0


def test_calibration_and_risk_bands(df):
    y, p = df[data.TARGET], df["true_pd"]
    cal = evaluate.calibration_table(y, p)
    assert cal["loans"].sum() == len(df) and cal["predicted"].is_monotonic_increasing
    assert np.abs(cal["predicted"] - cal["actual"]).max() < 0.06      # true probabilities are calibrated
    bands = evaluate.risk_bands(y, p, df["loan_amount"])
    assert list(bands.index) == list("ABCDE") and bands["loans"].sum() == len(df)
    filled = bands[bands["loans"] > 50]
    assert filled["actual_default_rate"].is_monotonic_increasing


def test_cli_writes_dashboard_and_results(tmp_path):
    res = run(n=2500, seed=3, out=str(tmp_path), fast=True, quiet=True)
    page = (tmp_path / "dashboard.html").read_text()
    assert "window.DATA=" in page and "Stress test" in page and "<svg" in page
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["best"] == res["best"] and len(saved["test"]) == 7
    for section in ("Calibration repair", "Basel IRB capital", "Monitoring", "Macro stress test", "Debt-to-income"):
        assert section in page
    ext = saved["extension"]
    assert len(ext["calibration"]) == 12 and len(ext["stress"]) == 15
    assert ext["decision"]["break_even_pd"] == 0.1
