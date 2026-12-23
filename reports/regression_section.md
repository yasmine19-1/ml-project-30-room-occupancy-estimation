# Regression: estimating indoor CO2 from the other sensors

*Draft section for the final report. Owner: Boulouaret Yasmine. Source: `notebooks/01_regression.ipynb`; figures `results/fig13`–`fig19`.*

## Question and hypotheses

Can the CO2 concentration of the room (`S5_CO2`, ppm) be estimated from the other sensor families (temperature, light, sound, motion) without using the CO2 sensor itself? We tested three hypotheses:

- **H1.** These sensors beat a constant predictor by a wide margin on unseen days.
- **H2.** Non-linear models beat linear ones, because CO2 builds up and decays slowly while light, sound and motion switch on and off.
- **H3.** Temperature carries most of the signal.

## Method

**Predictors.** The predictors are the 14 non-CO2 sensors (`REG_BASE`), plus four row-wise summaries in `REG_ENG`: mean temperature, mean light, maximum sound and "any motion". We excluded three things:

- `S5_CO2_Slope`, because it is computed from the target series;
- clock features, because occupancy only happens between 10:49 and 19:51, so the hour is a shortcut;
- the occupancy count.

**Validation.** We used the group's three folds, each of which holds out whole dates (outer loop). Hyper-parameters were tuned by nested cross-validation: inside each outer training set, one date is held out at a time. Scaling, PCA and polynomial expansion sit inside scikit-learn pipelines, so they are fitted on the training dates only.

**Metrics.** We report RMSE (primary), MAE and R² on the pooled out-of-fold predictions, plus per-fold scores. The seed is 42.

**Baselines.** The training mean, the training median, and a simple linear regression on `S1_Temp`.

**Models.**

- linear: OLS, Ridge, Lasso, ElasticNet;
- degree-2 polynomial + Ridge;
- PCA + Ridge (principal-component regression), with the number of components tuned;
- k-NN;
- random forest;
- histogram gradient boosting.

Each model is also tested with a log(CO2) target.

**From scratch.** Ridge regression in NumPy, solved two ways: the closed-form normal equations and gradient descent with step 1/L. Standardisation is also written in NumPy.

## Results

| Model (REG_ENG unless noted) | RMSE (ppm) | MAE (ppm) | R² | R² per fold (0 / 1 / 2) |
|---|---|---|---|---|
| Mean baseline | 209.6 | 157.2 | −0.10 | −0.09 / −0.04 / −0.87 |
| Linear fit on `S1_Temp` only | 108.8 | 82.3 | 0.70 | 0.75 / 0.62 / 0.55 |
| OLS | 125.1 | 94.8 | 0.61 | 0.76 / 0.62 / −0.26 |
| Ridge (= NumPy Ridge) | 113.1 | 85.2 | 0.68 | 0.80 / 0.63 / 0.14 |
| PCA + Ridge | 111.3 | 83.1 | 0.69 | 0.78 / 0.68 / 0.20 |
| Poly2 + Ridge | 75.4 | 46.0 | 0.86 | 0.87 / 0.83 / 0.79 |
| k-NN | 87.7 | 42.7 | 0.81 | 0.83 / 0.73 / 0.79 |
| Random forest (reference) | 67.7 | 34.1 | 0.885 | 0.92 / 0.83 / 0.80 |
| Random forest, REG_BASE | 63.9 | 31.0 | 0.898 | 0.91 / 0.89 / 0.83 |
| Gradient boosting, log target | **64.2** | **32.4** | **0.897** | 0.93 / 0.80 / 0.92 |

*Figures: fig13 (model comparison), fig16 (predicted vs observed, residuals by number of people), fig17 (timeline).*

**H1 is supported.** On dates never seen in training, the best models cut the error from 210 ppm to about 64–68 ppm (R² ≈ 0.89–0.90). The mean baseline has a negative R² because it is learned on other days: fold 2 is mostly empty and averages 393 ppm, against about 500 ppm in its training days.

**H2 is supported.** Every non-linear model beats every linear model. A degree-2 polynomial closes most of the gap, so what the linear models lack is mainly curvature and interactions between sensors.

The plain multivariate linear models even lose to the one-sensor line (Ridge 113 ppm vs 109 ppm). The temperature sensors are strongly collinear (variance inflation factor up to 29.5), so Ridge puts large weights of opposite sign on neighbouring sensors (`S3_Temp` +214, `S4_Temp` −133 per standard deviation). That pattern does not carry over to other days: on the empty days of fold 2, Ridge over-predicts by +60 to +110 ppm. PCA + Ridge and a log target reduce this effect (fold-2 R² rises from 0.14 to 0.20 and 0.54) but do not remove it. Tree models predict within the observed range, so they avoid this extrapolation.

**PCA.** Eight components keep 94 % of the input variance. Even so, principal-component regression is only slightly better than Ridge (111 vs 113 ppm). The components are ordered by the variance of the inputs, not by how much they relate to CO2: the first one is mostly the light/sound "someone is present" direction and, on its own, gives 140 ppm (fig14).

**NumPy implementation.** The closed form matches scikit-learn to 3 × 10⁻¹¹ on coefficients. Gradient descent matches it to 10⁻⁶ after about 15,000 iterations; it is slow because the collinear inputs make the problem ill-conditioned. Inside the full nested protocol, the NumPy model selects the same α in every fold and its out-of-fold predictions are identical, so it scores the same as scikit-learn (fig15).

**H3 is supported.** With the random forest:

| Inputs | R² | RMSE (ppm) |
|---|---|---|
| Temperature only | 0.77 | 96 |
| Without temperature | 0.40 | 155 |
| Temperature + light | 0.889 | 66.6 |
| All sensors | 0.885 | 67.7 |

Permutation importance on held-out dates gives the same ranking (fig18). Shuffling the temperature family raises RMSE by 212 ppm and shuffling light by 46 ppm; shuffling sound or motion changes nothing.

The physical interpretation is that temperature and CO2 both accumulate with human presence (body heat and exhaled CO2), while light acts as an on/off signal that tells the model when a warm room is occupied. The partial-dependence plots (fig19) show the model has learned a threshold at about 25.5–25.8 °C rather than a smooth physical law.

**Validation matters.** The same random forest scores R² 0.997 (RMSE 10.7 ppm) with shuffled 5-fold cross-validation, against 0.886 (67.5 ppm) on whole unseen days. Shuffling rows is about 6× too optimistic, because neighbouring 30-second samples end up on both sides of the split.

**Extension: recent sensor history.** Averages of the last 5 and 20 minutes of the other sensors, computed only within a recording session and never using past CO2, give only a small gain (random forest 67.7 → 65.9 ppm). Temperature already acts as a memory of recent occupancy.

## Error analysis and limitations

**Where the errors are.** Almost all the error is during occupied periods.

- Empty room (81 % of rows): RMSE 34 ppm.
- Occupied rows: RMSE 123–153 ppm.

**Lag at arrival.** When people arrive, the lights switch on and the model predicts about 650–700 ppm immediately, but the measured CO2 takes 30–90 minutes to build up. This is the main source of over-prediction (one person: +61 ppm on average). The decay after people leave is tracked well.

**Ceiling.** The 22 December peak (1,270 ppm) is above anything in its training days (1,065 ppm), and the forest saturates near 1,000 ppm.

**Limitations.**

- The data cover one room, 7 dates and only 3 occupied days. Per-fold RMSE for the same model ranges from 52 to 86 ppm, so the order of the top three models is not statistically meaningful.
- The temperature–CO2 relationship reflects this room's winter heating and ventilation. The model should not be used in another room or season without recalibration.
- Gradient boosting on log(CO2) has the lowest pooled RMSE. We nevertheless kept the random forest as the reference model for interpretation, because choosing the winner from the outer scores would bias the estimate and the gap is smaller than the variation between folds.
