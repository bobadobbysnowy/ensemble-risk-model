# Technical report

This report describes the methods added in version 2 of the credit risk project (the December 2026 extension) and gives the full results. Every number comes from `riskmodel run --out out` (20,000 loans, seed 7) with Python 3.13, scikit-learn 1.10, NumPy 2.6 and pandas 3.1; the same tables are printed by the command and saved in `out/results.json` (the partial dependence curve and the unemployment range of section 6 included). The version 1 model comparison and recession test are summarized in the README.

## 1. Data and its known truth

All loans are synthetic. Each loan's 12-month default probability comes from a logistic model with planted non-linear parts: a jump of 2.2 in log-odds when debt-to-income exceeds 0.43, a debt-to-income times card-utilization interaction, a U shape in loan size, and macro terms (unemployment and a market volatility index) that rise in a 2020 to 2021 recession. The function `true_default_logit` in `riskmodel/data.py` holds the process, so the true PD of any loan, real or modified, can be computed exactly. That makes three checks possible that real data does not allow: comparing model PDs with true PDs, computing the true effect of a stress scenario, and computing the true partial dependence on a feature.

A public dataset (German credit, OpenML id 31) was tried; the download was blocked by the build environment's network, so the data stayed synthetic.

The random split is 15,000 training and 5,000 test loans, stratified on default. Default rate: 14.1%.

## 2. Calibration

Method. Each of four models is refit on 80% of the training loans (12,000). Two calibrators are fitted on the other 20% (3,000 loans) and every version is scored on the 5,000 test loans.

- Platt scaling: p = 1 / (1 + exp(-(a + b logit(s)))), fitted by maximum likelihood (Newton-Raphson).
- Isotonic regression: the non-decreasing step function closest to the outcomes (pool adjacent violators).

Measures, on test-set deciles of the predicted PD:

- Brier score and its Murphy decomposition: Brier = reliability - resolution + uncertainty. Reliability is the weighted squared gap between predicted and actual default rates by bin; resolution is how far the bins' default rates spread around the overall rate; uncertainty is base rate x (1 - base rate).
- Expected calibration error (ECE): loan-weighted mean of |predicted - actual| over the deciles.
- Calibration slope and intercept: a logistic regression of the outcome on logit(p). A calibrated model has slope 1 and intercept 0; a slope above 1 means the predictions are too timid, below 1 too extreme.

| Model, method | Mean PD | Brier | Reliability | Resolution | ECE | Slope | Intercept |
|---|--:|--:|--:|--:|--:|--:|--:|
| Gradient boosting, raw | 13.8% | 0.0931 | 0.0001 | 0.0258 | 0.0072 | 0.976 | -0.004 |
| Gradient boosting, Platt | 14.0% | 0.0930 | 0.0000 | 0.0258 | 0.0054 | 1.022 | 0.039 |
| Gradient boosting, isotonic | 14.0% | 0.0933 | 0.0003 | 0.0262 | 0.0142 | 0.979 | -0.017 |
| Random forest, raw | 14.0% | 0.0935 | 0.0007 | 0.0272 | 0.0151 | 1.137 | 0.199 |
| Random forest, Platt | 14.0% | 0.0931 | 0.0003 | 0.0272 | 0.0108 | 1.013 | 0.020 |
| Random forest, isotonic | 14.0% | 0.0934 | 0.0005 | 0.0271 | 0.0162 | 0.977 | -0.026 |
| Neural network (MLP), raw | 14.5% | 0.1015 | 0.0010 | 0.0203 | 0.0267 | 1.090 | 0.089 |
| Neural network (MLP), Platt | 14.0% | 0.1012 | 0.0006 | 0.0203 | 0.0216 | 0.981 | -0.025 |
| Neural network (MLP), isotonic | 14.0% | 0.1013 | 0.0005 | 0.0200 | 0.0203 | 0.924 | -0.102 |
| Logistic regression, raw | 14.1% | 0.0975 | 0.0004 | 0.0230 | 0.0160 | 0.959 | -0.058 |
| Logistic regression, Platt | 14.1% | 0.0975 | 0.0004 | 0.0230 | 0.0161 | 0.971 | -0.047 |
| Logistic regression, isotonic | 14.0% | 0.0975 | 0.0004 | 0.0228 | 0.0156 | 0.880 | -0.160 |

The test-set default rate is 14.1%. For reference, the true probabilities score Brier 0.0907 and ECE 0.0101 on the same loans: with 500 loans per decile, an ECE near 0.01 is what sampling noise alone produces.

Reading the table. Gradient boosting and logistic regression are trained on log loss and are already close to calibrated. The random forest ranks as well as gradient boosting (resolution 0.0272 against 0.0258) but its probabilities are too timid (slope 1.14, intercept 0.20); Platt scaling moves the slope to 1.01 and cuts ECE from 0.0151 to 0.0108. The MLP overstates the average PD (14.5% against 14.1%); Platt scaling fixes the level. With 3,000 calibration loans, isotonic regression is noisier than the two-parameter Platt fit and does not help here. Calibration changes resolution very little, as expected: it relabels scores without reordering them.

## 3. Profit-based approval cut-off

A one-year view of a loan of amount A: if repaid, the lender earns a net margin m x A; if it defaults, the lender loses LGD x A. Approving a loan with default probability PD has expected value (1 - PD) m A - PD LGD A, which is positive when PD < m / (m + LGD). With m = 5% and LGD = 45%, the break-even PD is 10%. If the probabilities are calibrated, this is the right cut-off without looking at outcomes; a test confirms that the best realized cut-off for calibrated scores on 400,000 simulated loans is within one point of 10%.

| Scores | Profit at 10% cut-off | Approved | Best realized cut-off | Profit at best cut-off |
|---|--:|--:|--:|--:|
| True PD | $1,616,655 | 67.5% | 9.5% | $1,645,450 |
| Gradient boosting, raw | $1,460,090 | 67.7% | 7.5% | $1,491,700 |
| Gradient boosting, Platt | $1,484,875 | 66.5% | 7.0% | $1,490,810 |
| Gradient boosting, isotonic | $1,446,820 | 63.4% | 11.5% | $1,482,625 |
| Random forest, raw | $1,454,115 | 64.0% | 13.0% | $1,553,770 |
| Random forest, Platt | $1,497,725 | 66.6% | 12.5% | $1,557,510 |
| Random forest, isotonic | $1,498,460 | 66.6% | 11.5% | $1,553,770 |
| Neural network (MLP), raw | $989,780 | 48.4% | 13.5% | $1,115,545 |
| Neural network (MLP), Platt | $1,050,205 | 52.6% | 12.0% | $1,121,700 |
| Neural network (MLP), isotonic | $1,043,810 | 54.7% | 15.5% | $1,111,740 |
| Logistic regression, raw | $1,293,705 | 56.9% | 15.5% | $1,383,465 |
| Logistic regression, Platt | $1,313,205 | 56.4% | 15.5% | $1,391,545 |
| Logistic regression, isotonic | $1,241,310 | 59.6% | 11.0% | $1,328,760 |

Approving all 5,000 test loans would lose $1,982,815. Profit on the test loans is in dollars of loan amount ($89.0M lent in total).

Reading the table. Using the break-even cut-off, Platt scaling adds $43,610 for the random forest (3.0%), $60,425 for the MLP (6.1%) and $24,785 for gradient boosting (1.7%). The "best realized cut-off" column is chosen on the test outcomes, so it is optimistic and noisy: the profit curve is flat near its peak, which is why the best cut-off moves between 7% and 13% for models with similar profit. The gap between true PDs ($1.62M) and the best model at the fixed cut-off ($1.50M) is the value of the information the models cannot recover from 15,000 loans.

## 4. Expected loss and Basel IRB capital

Expected loss of loan i: EL_i = PD_i x LGD x EAD_i, with LGD 45% and EAD equal to the loan amount. Capital follows the Basel internal ratings-based formula for other retail exposures. With asset correlation

    R = 0.03 w + 0.16 (1 - w),   w = (1 - exp(-35 PD)) / (1 - exp(-35))

the capital per unit of exposure is

    K = LGD x N[(G(PD) + sqrt(R) G(0.999)) / sqrt(1 - R)] - PD x LGD

and RWA = 12.5 K EAD, capital = 8% of RWA = K EAD. N is the standard normal distribution and G its inverse. PDs are floored at 0.03%. The 1.06 scaling factor of Basel II, removed in the 2017 reforms, is not applied. The corporate formula (correlation 12% to 24% and a maturity adjustment) is also implemented; the tests check it against the illustrative risk weights in Annex 5 of the Basel II framework.

PDs come from the Platt-calibrated gradient boosting model. Grades use the same PD bands as version 1.

| Grade | Loans | Exposure | Mean PD | Expected loss | EL rate | Risk weight | Capital |
|---|--:|--:|--:|--:|--:|--:|--:|
| A (PD up to 4%) | 1,241 | $20,883,300 | 3.0% | $285,928 | 1.4% | 62.4% | $1,042,529 |
| B (4% to 8%) | 1,729 | $30,516,100 | 5.6% | $772,090 | 2.5% | 67.3% | $1,643,142 |
| C (8% to 15%) | 750 | $14,290,000 | 10.6% | $683,769 | 4.8% | 77.3% | $883,931 |
| D (15% to 30%) | 495 | $8,970,300 | 22.1% | $884,509 | 9.9% | 102.8% | $737,886 |
| E (above 30%) | 785 | $14,312,000 | 47.9% | $3,066,492 | 21.4% | 113.1% | $1,295,514 |
| All loans | 5,000 | $88,971,700 | 14.0% | $5,692,788 | 6.4% | 78.7% | $5,603,001 |

Check of the formula. The IRB formula is the 99.9% quantile of the loss in a one-factor model with an infinitely fine-grained book, minus EL. `capital.simulate_losses` draws 10,000 years of the systematic factor Z and, given Z, computes each loan's conditional default probability N[(G(PD) - sqrt(R) Z) / sqrt(1 - R)] and the book's loss. Results: simulated mean loss $5,707,853 against EL $5,692,788; simulated 99.9% loss $11,286,343 against IRB EL plus capital $11,295,789, a difference of 0.08%.

Risk weights rise with PD but capital as a share of EL falls: grade E holds 54% of expected loss but 23% of capital, because the formula's correlation falls from 16% to 3% as PD rises and because EL is already deducted.

## 5. Monitoring after deployment

A gradient boosting model and a logistic regression are trained on the loans made from 2015 to 2019 (the reference period) and then scored on every later quarter. For each quarter the table shows the actual default rate, the mean predicted PD of both models, the gradient boosting AUC, and the population stability index

    PSI = sum over bins of (a_i - e_i) ln(a_i / e_i)

of the score and of three inputs, with bins at the reference deciles and empty bins floored at a share of 0.0001. Rule of thumb: below 0.10 stable, 0.10 to 0.25 a moderate shift, above 0.25 a major shift.

| Quarter | Loans | Default rate | Boosting mean PD | Logistic mean PD | AUC | PSI score | PSI unemployment | PSI DTI | PSI income |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2020Q1 | 498 | 14.7% | 12.3% | 22.4% | 0.801 | 0.058 | 5.710 | 0.023 | 0.038 |
| 2020Q2 | 459 | 39.4% | 16.1% | 39.8% | 0.734 | 0.239 | 8.277 | 0.013 | 0.017 |
| 2020Q3 | 499 | 24.2% | 15.4% | 28.3% | 0.791 | 0.173 | 8.277 | 0.014 | 0.025 |
| 2020Q4 | 508 | 21.3% | 16.9% | 24.6% | 0.720 | 0.213 | 8.277 | 0.027 | 0.010 |
| 2021Q1 | 477 | 18.9% | 15.9% | 20.9% | 0.772 | 0.235 | 8.277 | 0.013 | 0.015 |
| 2021Q2 | 491 | 16.1% | 15.1% | 17.5% | 0.779 | 0.234 | 8.277 | 0.018 | 0.022 |
| 2021Q3 | 536 | 11.9% | 12.6% | 10.8% | 0.850 | 0.013 | 7.178 | 0.015 | 0.039 |
| 2021Q4 | 514 | 12.6% | 12.8% | 11.6% | 0.855 | 0.020 | 8.623 | 0.012 | 0.019 |
| 2022Q1 | 499 | 11.0% | 11.3% | 10.4% | 0.852 | 0.034 | 8.623 | 0.013 | 0.018 |
| 2022Q2 | 481 | 11.4% | 12.6% | 10.2% | 0.810 | 0.030 | 8.623 | 0.020 | 0.012 |
| 2022Q3 | 528 | 11.2% | 12.7% | 10.0% | 0.754 | 0.025 | 8.623 | 0.031 | 0.018 |
| 2022Q4 | 448 | 9.6% | 12.1% | 9.3% | 0.807 | 0.034 | 8.623 | 0.012 | 0.012 |
| 2023Q1 | 493 | 11.4% | 13.2% | 10.4% | 0.827 | 0.041 | 8.623 | 0.015 | 0.023 |
| 2023Q2 | 503 | 10.3% | 11.5% | 9.2% | 0.857 | 0.046 | 8.623 | 0.026 | 0.031 |
| 2023Q3 | 524 | 11.5% | 13.4% | 10.7% | 0.876 | 0.020 | 8.623 | 0.013 | 0.008 |
| 2023Q4 | 529 | 12.7% | 13.3% | 10.8% | 0.809 | 0.030 | 8.623 | 0.037 | 0.020 |
| 2024Q1 | 508 | 11.0% | 13.0% | 9.5% | 0.790 | 0.019 | 8.623 | 0.022 | 0.023 |
| 2024Q2 | 510 | 12.5% | 11.9% | 9.5% | 0.808 | 0.025 | 8.623 | 0.025 | 0.025 |
| 2024Q3 | 497 | 10.7% | 12.5% | 9.2% | 0.815 | 0.028 | 8.623 | 0.037 | 0.020 |
| 2024Q4 | 485 | 11.8% | 13.5% | 10.1% | 0.801 | 0.015 | 8.623 | 0.018 | 0.012 |

Reading the table. Ranking holds up throughout (AUC 0.72 to 0.88), but calibration does not. In the recession the gradient boosting model predicts 15% to 17% while actual default rates reach 39%, because its trees stop at the highest unemployment seen in training; the logistic model, which extrapolates linearly in log-odds, tracks the level (39.8% against 39.4% in 2020 Q2). The score PSI flags the problem as a moderate shift (0.17 to 0.24) from 2020 Q2 to 2021 Q2 and returns below 0.05 afterwards. After the recession the order reverses: gradient boosting is within 2.5 points of the actual rate, while logistic regression runs up to 3 points low. Borrower features (debt-to-income, income) stay stable (PSI at most 0.039). Unemployment trends down over the decade, so after 2019 whole quarters fall below the reference range and its PSI saturates at the empty-bin floor; the value says "outside the reference range", not how far outside.

## 6. Macroeconomic stress scenarios

Scenarios are applied to the 5,000 test loans: adverse adds 3 points to unemployment and 10 to the volatility index; severe adds 6 points and 25. The true PD under each scenario comes from the known process. Models are the version 1 fits on the full training set.

| Scenario | True process | Logistic regression | Gradient boosting | Random forest | Stacked ensemble |
|---|--:|--:|--:|--:|--:|
| Expected loss rate, baseline | 6.4% | 6.5% | 6.4% | 6.3% | 6.4% |
| Expected loss rate, adverse | 12.1% | 13.2% | 8.5% | 9.7% | 9.9% |
| Expected loss rate, severe | 21.1% | 23.0% | 9.8% | 13.0% | 14.1% |
| Mean PD, severe | 46.4% | 50.4% | 21.4% | 29.0% | 31.0% |
| IRB capital rate, severe | 7.7% | 7.5% | 7.0% | 8.5% | 7.4% |

The highest unemployment rate in the training data is 8.92%. Under the severe scenario every test loan sits above it (7.5% of loans do under the adverse scenario), and above it tree models predict the same as at the edge of the data. Under the severe scenario gradient boosting captures less than a quarter of the true rise in expected loss (3.4 of 14.7 points); logistic regression overshoots by about 2 points, probably because its unemployment coefficient absorbs some of the non-linear risk it cannot model. Capital rates move much less than expected loss, since the IRB formula's correlation falls as PD rises; the capital rate here uses stressed PDs as inputs, which is a sensitivity measure, not a regulatory number.

## 7. What the models learned about debt-to-income

Partial dependence: 1,000 test loans are each given the same debt-to-income ratio, from 0.05 to 0.80 in steps of 0.025, and their predicted PDs are averaged. The same is done with the true process.

| Source | Rise in average PD from DTI 0.40 to 0.45 |
|---|--:|
| True process | 0.313 |
| Gradient boosting | 0.303 |
| Random forest | 0.285 |
| Stacked ensemble | 0.268 |
| Logistic regression | 0.049 |

The tree models recover the cliff at 0.43 almost exactly; logistic regression replaces it with a smooth curve that is too high below the cliff (0.17 at 0.40 against a true 0.07) and too steep above it (0.71 at 0.80 against a true 0.48). Above about 0.6 the random forest flattens (0.41 at 0.80) and the stacked ensemble rises above the truth (0.57 at 0.80). This is the README's preview image.

## 8. Tests

`python -m pytest -q` runs 22 tests: 9 from version 1 and 13 for the extension.

- Calibration: Platt scaling recovers a planted distortion (intercept -0.25, slope 0.5) on 60,000 simulated loans; isotonic output is monotone and cuts ECE from above 0.03 to below 0.01; the Brier decomposition is exact for forecasts constant within bins.
- Capital: corporate risk weights equal 14.44%, 29.65% and 92.32% at PDs of 0.03%, 0.1% and 1% (Basel II, Annex 5; LGD 45%, maturity 2.5 years); shorter maturity lowers capital; the PD floor applies; K is linear in LGD; the simulated 99.9% loss of a 400-loan book over 200,000 years matches EL plus capital within 2%; group totals add up.
- Decision: a four-loan hand case; the best realized cut-off for calibrated scores is within one point of the break-even PD, and overconfident scores move it by more than five points.
- Monitoring: PSI equals 0.25 ln 1.5 + 0.25 ln 2 for a hand case, is near zero for identical distributions and grows with the shift; the quarterly report covers only the monitored period and flags the recession.
- Stress and partial dependence: an oracle model that returns the true PD reproduces the true stress losses and the true partial dependence; removing the cliff from the oracle removes the jump.

## 9. Limits

- Synthetic data only; the comparisons with a known truth are possible only because of that.
- LGD is fixed at 45% and EAD equals the loan amount; there is no LGD or EAD model.
- The profit model ignores interest received before default, funding cost differences between loans and the time value of money.
- The default horizon is fixed at 12 months; there is no survival model.
- For education only. Not a credit decision system.
