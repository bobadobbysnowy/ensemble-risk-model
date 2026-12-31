"""`riskmodel run`: generate data, compare the models, run the checks, write the dashboard."""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import calibration, capital, dashboard, data, decision, evaluate, monitoring, stress
from .models import build_models

CALIBRATE = ("Gradient boosting", "Random forest", "Neural network (MLP)", "Logistic regression")
STRESS_MODELS = ("Logistic regression", "Gradient boosting", "Random forest", "Stacked ensemble")
MONITOR_FROM = "2020-01-01"   # the monitored model is built on loans made before this date


def calibration_study(train, test, seed=7, fast=False):
    """Refit models on 80% of the training set, calibrate on the other 20%, score on the test set.

    Returns (summary table, test probabilities by (model, method), reliability curves).
    """
    F, T = evaluate.FEATURES, data.TARGET
    fit, cal = train_test_split(train, test_size=0.2, stratify=train[T], random_state=seed)
    models = build_models(seed, fast)
    y = test[T].to_numpy()
    rows, probs = [], {}
    for name in CALIBRATE:
        m = models[name].fit(fit[F], fit[T])
        raw_cal, raw_test = m.predict_proba(cal[F])[:, 1], m.predict_proba(test[F])[:, 1]
        for method in ("raw", "platt", "isotonic"):
            p = raw_test if method == "raw" else calibration.Calibrator(method).fit(raw_cal, cal[T]).predict(raw_test)
            probs[(name, method)] = p
            rows.append({"model": name, "method": method, **calibration.summary(y, p)})
    table = pd.DataFrame(rows).set_index(["model", "method"])
    return table, probs


def run(n=20000, seed=7, out="out", fast=False, quiet=False):
    df = data.generate(n, seed)
    train, test = evaluate.split(df, seed=seed)
    table, fitted, probs = evaluate.compare(train, test, seed=seed, fast=fast)
    best = table.index[0]
    pre, during = evaluate.out_of_time_split(df)
    oot, _, _ = evaluate.compare(pre, during, seed=seed, fast=fast)
    truth = {"auc_of_true_probabilities": evaluate.metrics(test[data.TARGET], test["true_pd"])["auc"]}
    bands = evaluate.risk_bands(test[data.TARGET], probs[best], test["loan_amount"])
    calib = evaluate.calibration_table(test[data.TARGET], probs[best])
    imp = evaluate.importance(fitted[best], test, seed=seed, repeats=3 if fast else 5)
    ext = extension(df, train, test, fitted, seed, fast)
    os.makedirs(out, exist_ok=True)
    page = dashboard.build(table, oot, probs, test[data.TARGET].to_numpy(), test["loan_amount"].to_numpy(),
                           bands, calib, imp, best, len(df), ext)
    with open(os.path.join(out, "dashboard.html"), "w", encoding="utf-8") as f:
        f.write(page)
    results = {"n": n, "seed": seed, "default_rate": float(df[data.TARGET].mean()), "best": best, **truth,
               "test": table.round(4).reset_index().to_dict("records"),
               "out_of_time": oot.round(4).reset_index().to_dict("records"),
               "risk_bands": bands.round(4).reset_index().astype({"grade": str}).to_dict("records"),
               "importance": imp.round(4).to_dict(), "extension": ext_json(ext)}
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    if not quiet:
        print("Loans: %d, default rate %.1f%%" % (n, 100 * results["default_rate"]))
        print("\nRandom test set:\n%s" % table.round(3).to_string())
        print("\nStress test (pre-recession training, recession test):\n%s" % oot.round(3).to_string())
        print("\nAUC if the true default probabilities were known: %.3f" % truth["auc_of_true_probabilities"])
        print_extension(ext)
        print("\nWrote %s/dashboard.html and %s/results.json" % (out, out))
    return results


def extension(df, train, test, fitted, seed=7, fast=False) -> dict:
    """The December 2026 additions: calibration, profit cut-off, EL and capital, monitoring, stress, PD."""
    F, T = evaluate.FEATURES, data.TARGET
    y, amount = test[T].to_numpy(), test["loan_amount"].to_numpy()
    ext = {}
    # 1. calibration
    cal_table, cal_probs = calibration_study(train, test, seed, fast)
    ext["calibration"] = cal_table
    ext["reliability"] = {m: calibration.reliability(y, cal_probs[("Gradient boosting", m)])
                          for m in ("raw", "platt", "isotonic")}
    ext["reliability"]["true"] = calibration.reliability(y, test["true_pd"])
    ext["calibration_truth"] = calibration.summary(y, test["true_pd"])
    # 2. profit-based cut-off
    scores = {"True PD": test["true_pd"].to_numpy()}
    scores.update({"%s, %s" % (m, k): p for (m, k), p in cal_probs.items()})
    ext["decision"] = decision.decision_table(y, amount, scores)
    ext["profit_curves"] = {k: decision.profit_curve(y, scores[k], amount)
                            for k in ("True PD", "Gradient boosting, raw", "Gradient boosting, platt",
                                      "Random forest, raw", "Random forest, isotonic")}
    # 3. expected loss and IRB capital, from the Platt-calibrated gradient boosting PDs
    pd_cal = cal_probs[("Gradient boosting", "platt")]
    grades = pd.cut(pd_cal, [0, 0.04, 0.08, 0.15, 0.30, 1.0], labels=list("ABCDE"), include_lowest=True)
    ext["capital"] = capital.portfolio_capital(pd_cal, evaluate.LGD, amount, grades)
    losses = capital.simulate_losses(pd_cal, evaluate.LGD, amount, sims=2000 if fast else 10000, seed=seed)
    tot = ext["capital"].loc["All loans"]
    ext["loss_simulation"] = {"simulated_mean_loss": float(losses.mean()), "expected_loss": float(tot["expected_loss"]),
                              "simulated_99_9_quantile": float(np.quantile(losses, 0.999)),
                              "irb_el_plus_capital": float(tot["expected_loss"] + tot["capital"])}
    # 4. monitoring: a model built on loans before 2020, followed quarter by quarter
    ref = (df["origination_month"] < MONITOR_FROM).to_numpy()
    mon_models = build_models(seed, fast)
    reports = {}
    for name in ("Gradient boosting", "Logistic regression"):
        m = mon_models[name].fit(df[ref][F], df[ref][T])
        reports[name] = monitoring.quarterly_report(df, m.predict_proba(df[F])[:, 1], ref)
    mon = reports["Gradient boosting"].copy()
    mon.insert(3, "logistic_mean_pd", reports["Logistic regression"]["mean_predicted_pd"])
    ext["monitoring"] = mon
    # 5. macro stress and 6. the debt-to-income effect, against the true process
    models = {k: fitted[k] for k in STRESS_MODELS if k in fitted}
    ext["stress"] = stress.stress_table(test, models, F, evaluate.LGD)
    top = float(train["unemployment_rate"].max())
    ext["stress_range"] = {"max_training_unemployment": top, "share_of_test_loans_above_it": {
        k: float(np.mean(test["unemployment_rate"] + v["unemployment_rate"] > top)) for k, v in stress.SCENARIOS.items()}}
    sample = test.sample(min(len(test), 1000), random_state=seed)
    ext["dti_effect"] = stress.dti_effect(sample, models, F, grid=np.round(np.arange(0.05, 0.801, 0.025), 3))
    ext["dti_jump"] = {k: stress.jump(ext["dti_effect"][k]) for k in ext["dti_effect"]}
    return ext


def _frame_records(df: pd.DataFrame) -> list:
    return df.round(4).reset_index().to_dict("records")


def ext_json(ext: dict) -> dict:
    d = ext["decision"]
    return {"calibration": _frame_records(ext["calibration"]),
            "calibration_true_pd": {k: round(v, 4) for k, v in ext["calibration_truth"].items()},
            "decision": {"approve_all_profit": d.attrs["approve_all"], "break_even_pd": d.attrs["break_even_pd"],
                         "margin": decision.MARGIN, "lgd": evaluate.LGD, "table": _frame_records(d)},
            "capital": _frame_records(ext["capital"]),
            "loss_simulation": {k: round(v, 2) for k, v in ext["loss_simulation"].items()},
            "monitoring": _frame_records(ext["monitoring"]),
            "stress": _frame_records(ext["stress"]),
            "stress_range": ext["stress_range"],
            "dti_effect": _frame_records(ext["dti_effect"]),
            "dti_jump_0_40_to_0_45": {k: round(v, 4) for k, v in ext["dti_jump"].items()}}


def print_extension(ext: dict):
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nCalibration on the test set (models refit on 80%% of training, calibrated on 20%%):\n%s"
              % ext["calibration"].round(4).to_string())
        d = ext["decision"]
        print("\nProfit by cut-off (margin %.0f%%, LGD %.0f%%, break-even PD %.1f%%; approving every loan: %s):\n%s"
              % (100 * decision.MARGIN, 100 * evaluate.LGD, 100 * d.attrs["break_even_pd"],
                 f"{d.attrs['approve_all']:,.0f}", d.round(3).to_string()))
        print("\nExpected loss and IRB capital (Platt-calibrated gradient boosting):\n%s" % ext["capital"].round(4).to_string())
        print("Loss simulation: %s" % {k: round(v) for k, v in ext["loss_simulation"].items()})
        print("\nMonitoring by quarter (model built on loans before 2020):\n%s" % ext["monitoring"].round(3).to_string())
        print("\nMacro stress test (test-set loans):\n%s" % ext["stress"].round(4).to_string())
        r = ext["stress_range"]
        print("Highest unemployment in training: %.2f; share of test loans above it: %s"
              % (r["max_training_unemployment"], {k: round(v, 3) for k, v in r["share_of_test_loans_above_it"].items()}))
        print("\nPartial dependence on debt-to-income (average predicted PD):\n%s" % ext["dti_effect"].iloc[::2].round(3).to_string())
        print("\nRise in average PD from DTI 0.40 to 0.45: %s" % {k: round(v, 3) for k, v in ext["dti_jump"].items()})


def main(argv=None):
    p = argparse.ArgumentParser(prog="riskmodel", description="Ensemble methods for credit risk, on synthetic loans.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=20000, help="number of synthetic loans")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--out", default="out")
    r.add_argument("--fast", action="store_true", help="smaller ensembles, for a quick look")
    a = p.parse_args(argv)
    run(a.n, a.seed, a.out, a.fast)
    return 0


if __name__ == "__main__":
    sys.exit(main())
