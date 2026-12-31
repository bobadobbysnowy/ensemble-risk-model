"""`riskmodel run`: generate data, compare the models, run the checks, write the dashboard."""

import argparse
import json
import os
import sys

from . import dashboard, data, evaluate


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
    os.makedirs(out, exist_ok=True)
    page = dashboard.build(table, oot, probs, test[data.TARGET].to_numpy(), test["loan_amount"].to_numpy(),
                           bands, calib, imp, best, len(df))
    with open(os.path.join(out, "dashboard.html"), "w", encoding="utf-8") as f:
        f.write(page)
    results = {"n": n, "seed": seed, "default_rate": float(df[data.TARGET].mean()), "best": best, **truth,
               "test": table.round(4).reset_index().to_dict("records"),
               "out_of_time": oot.round(4).reset_index().to_dict("records"),
               "risk_bands": bands.round(4).reset_index().astype({"grade": str}).to_dict("records"),
               "importance": imp.round(4).to_dict()}
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    if not quiet:
        print("Loans: %d, default rate %.1f%%" % (n, 100 * results["default_rate"]))
        print("\nRandom test set:\n%s" % table.round(3).to_string())
        print("\nStress test (pre-recession training, recession test):\n%s" % oot.round(3).to_string())
        print("\nAUC if the true default probabilities were known: %.3f" % truth["auc_of_true_probabilities"])
        print("\nWrote %s/dashboard.html and %s/results.json" % (out, out))
    return results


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
