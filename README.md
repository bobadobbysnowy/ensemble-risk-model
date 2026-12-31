# Ensemble learning for credit risk

Compares ensemble methods (bagging, random forest, gradient boosting and a stacked ensemble) with a logistic baseline, an SVM and a neural network on a credit-default problem, then checks the winner the way a risk team would: calibration, risk grades, a recession stress test and the features that drive it. Results land in an interactive HTML dashboard.

![Top of the dashboard](docs/dashboard.png)

## About this rebuild

I built the first version of this project as a machine-learning risk assessment system. The original source code was not saved, so this repository is a rebuild, written in December 2026 from my original project write-up. Screenshots of the original notebook work (gradient boosting and SVM experiments) are in my project portfolio.

What the original did, per that write-up:

- Used bagging, boosting and SVMs, including a gradient boosting machine and a random forest, to classify risk.
- Took financial inputs such as debt-to-income, market trends and macroeconomic variables.
- Compared those methods with neural networks (MLPs).
- Showed risk levels in an interactive Python dashboard.

Added in this rebuild:

- A synthetic loan generator with a known default process, so every model can be compared with the best possible score.
- A stacked ensemble, and Brier score, log loss and KS next to AUC.
- A stress test that trains on loans made before a recession and tests on loans made during it.
- Calibration by score decile, risk grades A to E with expected loss, permutation importance, 9 tests and CI.

The original applied the models to real historical data. This rebuild uses synthetic data only, so its numbers describe the method, not any real lender.

## Install and run

Python 3.10 or newer.

```
pip install .
riskmodel run --out out          # 20,000 synthetic loans, about 40 seconds
open out/dashboard.html          # or double-click it
```

`--fast` uses smaller ensembles for a quick look. `out/results.json` holds every number in the dashboard.

## Results on the synthetic data

20,000 loans, 14.1% default rate, 5,000 loans held out at random (run with Python 3.13 and scikit-learn 1.10; other versions can differ in the last digit). If the true default probabilities were known, the AUC would be 0.834; no model can beat that on this data.

| Model | Test AUC | Recession stress test AUC |
|---|--:|--:|
| Gradient boosting | 0.827 | 0.750 |
| Random forest | 0.826 | 0.757 |
| Stacked ensemble | 0.826 | 0.778 |
| Bagging (trees) | 0.822 | 0.755 |
| Logistic regression | 0.801 | 0.770 |
| Neural network (MLP) | 0.794 | 0.687 |
| SVM (RBF) | 0.738 | 0.601 |

What this shows:

- On data like the training data, the best tree ensembles come within 0.01 of the best possible AUC and beat the logistic baseline by 0.02 to 0.03, because the planted risk has a debt-to-income cliff and interactions a linear model cannot draw.
- In the recession test the ranking changes. Trees cannot extrapolate to unemployment levels they never saw, so logistic regression overtakes them; the stacked ensemble, which blends both, holds up best.
- The SVM is trained on a 5,000-loan sample because its cost grows faster than the data, which explains part of its gap.

Risk grades from the gradient boosting model track the actual default rate on the test set: grade A predicts 3.1% and sees 2.6%, grade E predicts 47.5% and sees 47.6%.

## Tests

```
pip install ".[test]"
python -m pytest -q
```

The 9 tests check that the generator is repeatable and that its recession raises defaults, the KS statistic against hand-worked cases, that every model returns valid probabilities, that gradient boosting beats the linear baseline on AUC and Brier score, that the stress-test split never mixes periods, that calibration and risk grades behave, and that the command writes the dashboard and results. CI also checks the dashboard's JavaScript.

## Limits

- Synthetic data cannot show how the models do on real borrowers.
- The default horizon is fixed at 12 months; there is no survival or time-to-default model.
- For education only. Not a credit decision system.

## License

MIT. Made by Boba Dobby Snowy. All data in this repository is synthetic.
