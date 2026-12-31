# Ensemble learning for credit risk

Compares ensemble methods (bagging, random forest, gradient boosting and a stacked ensemble) with a logistic baseline, an SVM and a neural network on a credit-default problem, then checks the models the way a risk team would: probability calibration, expected loss and Basel IRB capital, a profit-based approval cut-off, quarterly drift monitoring, macroeconomic stress scenarios and the shape of what each model learned. Because the loans come from a known default process, every model can be compared with the truth. Results land in an interactive HTML dashboard.

![Partial dependence on debt-to-income: the tree ensembles find the planted cliff at 0.43, logistic regression smooths it away](docs/dti-effect.png)

## About this rebuild

I built the first version of this project as a machine-learning risk assessment system. The original source code was not saved, so this repository is a rebuild, written in December 2026 from my original project write-up. Screenshots of the original notebook work (gradient boosting and SVM experiments) are in my project portfolio.

What the original did, per that write-up:

- Used bagging, boosting and SVMs, including a gradient boosting machine and a random forest, to classify risk.
- Took financial inputs such as debt-to-income, market trends and macroeconomic variables.
- Compared those methods with neural networks (MLPs).
- Showed risk levels in an interactive Python dashboard.

Added when rebuilding (version 1):

- A synthetic loan generator with a known default process, so every model can be compared with the best possible score.
- A stacked ensemble, and Brier score, log loss and KS next to AUC.
- A stress test that trains on loans made before a recession and tests on loans made during it.
- Calibration by score decile, risk grades A to E with expected loss, permutation importance, tests and CI.

Added in the December 2026 extension (version 2):

- Probability calibration with Platt scaling and isotonic regression on a held-out calibration set, judged by reliability curves, the Brier score decomposition, expected calibration error and the calibration slope.
- Expected loss (PD x LGD x EAD) and Basel IRB risk weights and capital, checked against a Monte Carlo simulation of the one-factor model behind the formula.
- A profit-based approval cut-off, with the break-even PD derived from the loan margin and LGD.
- Out-of-time monitoring: a model built on loans made before 2020, followed quarter by quarter with AUC, predicted against actual default rates and the population stability index (PSI).
- Macroeconomic stress scenarios and partial dependence plots, both compared with the true process.
- 13 new tests.

The original applied the models to real historical data. This rebuild uses synthetic data only, so its numbers describe the method, not any real lender. A public credit dataset (German credit, OpenML 31) was tried for the extension, but the build environment's network blocked the download, so the data stayed synthetic.

## Install and run

Python 3.10 or newer.

```
pip install .
riskmodel run --out out          # 20,000 synthetic loans, about a minute
open out/dashboard.html          # or double-click it
```

`--fast` uses smaller ensembles for a quick look. `out/results.json` holds every number in the dashboard, and the command prints the same tables.

## Results on the synthetic data

All numbers below come from `riskmodel run --out out` (seed 7) with Python 3.13 and scikit-learn 1.10; other versions can differ in the last digit. 20,000 loans, 14.1% default rate, 5,000 held out at random. If the true default probabilities were known, the AUC would be 0.834.

| Model | Test AUC | Recession stress test AUC |
|---|--:|--:|
| Gradient boosting | 0.827 | 0.750 |
| Random forest | 0.826 | 0.757 |
| Stacked ensemble | 0.826 | 0.778 |
| Bagging (trees) | 0.822 | 0.755 |
| Logistic regression | 0.801 | 0.770 |
| Neural network (MLP) | 0.794 | 0.687 |
| SVM (RBF) | 0.738 | 0.600 |

On data like the training data, the best tree ensembles come within 0.01 of the best possible AUC. In the recession test, trees cannot extrapolate to unemployment levels they never saw, so logistic regression overtakes them and the stacked ensemble, which blends both, holds up best.

Results of the extension:

| Check | Result |
|---|---|
| Calibration (expected calibration error on the test set) | random forest 0.0151 raw, 0.0108 after Platt scaling (calibration slope 1.14 to 1.01); gradient boosting 0.0072 raw, 0.0054 after Platt; the true probabilities themselves score 0.0101, so gaps below about 0.01 are within sampling noise |
| Profit at the break-even cut-off (PD below 10%) | true PDs $1.62M; random forest $1.45M raw, $1.50M after Platt scaling; gradient boosting $1.46M raw, $1.48M after Platt; approving every loan loses $1.98M |
| Expected loss and capital (5,000 test loans, $89.0M lent) | EL $5.69M (6.4%); average IRB risk weight 78.7%; capital $5.60M |
| IRB formula check | simulated 99.9% annual loss $11,286,343 against IRB EL plus capital $11,295,789 (0.08% apart) |
| Monitoring, 2020 Q2 (recession) | actual default rate 39.4%; gradient boosting predicts 16.1%, logistic regression 39.8%; score PSI 0.24 (moderate shift) |
| Severe macro scenario (unemployment +6 points) | true EL rate 21.1%; logistic regression 23.0%, stacked ensemble 14.1%, random forest 13.0%, gradient boosting 9.8% |
| Debt-to-income cliff (rise in average PD from 0.40 to 0.45) | truth 0.313; gradient boosting 0.303, random forest 0.285, stacked 0.268, logistic regression 0.049 |

The pattern is consistent: tree ensembles learn the shape of risk inside the range of the training data (the cliff, the interactions) but stay flat outside it, so they understate losses in a recession worse than any they were trained on; logistic regression misses the shape but extrapolates. Calibration and the profit cut-off show that a good AUC is not enough: the random forest ranks loans as well as gradient boosting, but its raw probabilities are too timid, and recalibrating them adds about $44,000 of profit on the test loans.

Full tables, formulas and the reasoning behind each check are in [docs/technical-report.md](docs/technical-report.md).

![Top of the dashboard](docs/dashboard.png)

## Methods

| Part | Method |
|---|---|
| Models | Logistic regression, bagged trees, random forest, histogram gradient boosting, RBF SVM, MLP, stacking (scikit-learn) |
| Ranking | AUC, PR AUC, KS |
| Calibration | Platt scaling and isotonic regression; reliability curve, Brier decomposition (reliability, resolution, uncertainty), ECE, calibration slope and intercept |
| Loss and capital | EL = PD x LGD x EAD with LGD 45%; Basel IRB other-retail risk weights; one-factor Vasicek loss simulation |
| Decision | Profit per loan of margin x amount if repaid, -LGD x amount if not; break-even PD = margin / (margin + LGD) |
| Monitoring | Out-of-time AUC and calibration by quarter; PSI of the score and of key features |
| Stress and explanation | Macro scenarios on unemployment and market volatility; partial dependence; permutation importance |

## Tests

```
pip install ".[test]"
python -m pytest -q
```

The 22 tests check results against hand-computed values or effects planted in simulated data. Examples: Platt scaling recovers a planted distortion (intercept -0.25, slope 0.5); the Brier decomposition is exact when forecasts are constant within bins; corporate IRB risk weights match the illustrative values in Annex 5 of the Basel II framework (14.44%, 29.65% and 92.32% at PDs of 0.03%, 0.1% and 1%); the simulated 99.9% loss equals EL plus IRB capital; the best realized cut-off for calibrated scores is the break-even PD; the PSI matches a hand calculation; and an oracle model reproduces the true stress losses and the debt-to-income cliff. CI also checks the dashboard's JavaScript.

## Limits

- Synthetic data cannot show how the models do on real borrowers. The checks against a known truth are only possible because the data is simulated.
- The default horizon is fixed at 12 months; there is no survival or time-to-default model.
- LGD is a fixed 45% and EAD equals the loan amount. Capital is computed from the model's point-in-time PDs (and, in the stress table, from stressed PDs), not from the through-the-cycle PDs a bank would use.
- The PSI of unemployment saturates (values above 5) because, after 2020, whole quarters fall outside the range of the reference period; it signals a real shift but its size is set by the empty-bin floor.
- Realized profit on 5,000 loans is noisy near the optimum: the best cut-off found on the test set moves by a few points between models without changing profit much.
- For education only. Not a credit decision system.

## License

MIT. Made by Boba Dobby Snowy. All data in this repository is synthetic.
