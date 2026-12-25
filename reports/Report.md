<div class="cover">
<p class="small">Machine Learning Mini-Project 30 · M1 Data Science · 2026</p>
<h1>Room Occupancy and Indoor CO2 Prediction</h1>
<p>Boulouaret Yasmine · Chioukh Shahrazed · Dali Hiba · Ferrah Hala Rofaida</p>
<p><b>Division of work.</b> Regression: Boulouaret Yasmine. Classification: Chioukh Shahrazed. Clustering: Dali Hiba. NumPy implementations and validation: Ferrah Hala Rofaida. Preprocessing, interpretation and report: all members.</p>
</div>
## 1. Introduction

**Research question.** How much can simple indoor sensors tell us about a room on days the models have never seen: its CO2 level, the number of people in it, and its environmental states?

**Hypotheses.** (1) The non-CO2 sensors estimate CO2 much better than a constant prediction. (2) The sensors identify the number of occupants better than a majority-class baseline. (3) Without labels, the readings separate into states related to occupancy.

**Dataset.** The UCI *Room Occupancy Estimation* dataset [1, 2] has 10,129 samples from one room over 7 dates (December 2017 to January 2018), taken about every 30 seconds: 4 temperature, 4 light, 4 sound, 1 CO2 sensor with its slope, and 2 PIR motion sensors. The label is the number of occupants, 0 to 3; 81% of samples are empty.

**Common protocol.** All tasks use the same three folds, each holding out whole dates, with seed 42. Scaling, PCA and resampling are fitted on training dates only. No sensor rows are removed. Four row-wise summaries (mean temperature, mean light, maximum sound, any motion) form the engineered feature sets.

## 2. Regression: indoor CO2

### Question and hypotheses

Can the CO2 concentration of the room (`S5_CO2`, ppm) be estimated from the other sensor families (temperature, light, sound, motion) without using the CO2 sensor itself? We tested three hypotheses:

- **H1.** These sensors beat a constant predictor by a wide margin on unseen days.
- **H2.** Non-linear models beat linear ones, because CO2 builds up and decays slowly while light, sound and motion switch on and off.
- **H3.** Temperature carries most of the signal.

### Method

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

**From scratch.** The NumPy ridge regression and its comparison with scikit-learn are presented in Section 5.

### Results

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


**H1 is supported.** On dates never seen in training, the best models cut the error from 210 ppm to about 64–68 ppm (R² ≈ 0.89–0.90). The mean baseline has a negative R² because it is learned on other days: fold 2 is mostly empty and averages 393 ppm, against about 500 ppm in its training days.

**H2 is supported.** Every non-linear model beats every linear model. A degree-2 polynomial closes most of the gap, so what the linear models lack is mainly curvature and interactions between sensors.

The plain multivariate linear models even lose to the one-sensor line (Ridge 113 ppm vs 109 ppm). The temperature sensors are strongly collinear (variance inflation factor up to 29.5), so Ridge puts large weights of opposite sign on neighbouring sensors (`S3_Temp` +214, `S4_Temp` −133 per standard deviation). That pattern does not carry over to other days: on the empty days of fold 2, Ridge over-predicts by +60 to +110 ppm. PCA + Ridge and a log target reduce this effect (fold-2 R² rises from 0.14 to 0.20 and 0.54) but do not remove it. Tree models predict within the observed range, so they avoid this extrapolation.

**PCA.** Eight components keep 94 % of the input variance. Even so, principal-component regression is only slightly better than Ridge (111 vs 113 ppm). The components are ordered by the variance of the inputs, not by how much they relate to CO2: the first one is mostly the light/sound "someone is present" direction and, on its own, gives 140 ppm.

**H3 is supported.** With the random forest:

| Inputs | R² | RMSE (ppm) |
|---|---|---|
| Temperature only | 0.77 | 96 |
| Without temperature | 0.40 | 155 |
| Temperature + light | 0.889 | 66.6 |
| All sensors | 0.885 | 67.7 |

Permutation importance on held-out dates gives the same ranking. Shuffling the temperature family raises RMSE by 212 ppm and shuffling light by 46 ppm; shuffling sound or motion changes nothing.

The physical interpretation is that temperature and CO2 both accumulate with human presence (body heat and exhaled CO2), while light acts as an on/off signal that tells the model when a warm room is occupied. The partial-dependence plots show the model has learned a threshold at about 25.5–25.8 °C rather than a smooth physical law.

**Validation matters.** A shuffled split is far too optimistic on this data; the audit is in Section 5.

**Extension: recent sensor history.** Averages of the last 5 and 20 minutes of the other sensors, computed only within a recording session and never using past CO2, give only a small gain (random forest 67.7 → 65.9 ppm). Temperature already acts as a memory of recent occupancy.

![Figure 1. Regression model comparison.](../results/fig13_reg_model_comparison.png)

*Figure 1. Regression model comparison.*

### Error analysis and limitations

**Where the errors are.** Almost all the error is during occupied periods.

- Empty room (81 % of rows): RMSE 34 ppm.
- Occupied rows: RMSE 123–153 ppm.

**Lag at arrival.** When people arrive, the lights switch on and the model predicts about 650–700 ppm immediately, but the measured CO2 takes 30–90 minutes to build up. This is the main source of over-prediction (one person: +61 ppm on average). The decay after people leave is tracked well.

**Ceiling.** The 22 December peak (1,270 ppm) is above anything in its training days (1,065 ppm), and the forest saturates near 1,000 ppm.

**Limitations.**

- The data cover one room, 7 dates and only 3 occupied days. Per-fold RMSE for the same model ranges from 52 to 86 ppm, so the order of the top three models is not statistically meaningful.
- The temperature–CO2 relationship reflects this room's winter heating and ventilation. The model should not be used in another room or season without recalibration.
- Gradient boosting on log(CO2) has the lowest pooled RMSE. We nevertheless kept the random forest as the reference model for interpretation, because choosing the winner from the outer scores would bias the estimate and the gap is smaller than the variation between folds.

## 3. Classification: number of occupants

### Method

The target is `Room_Occupancy_Count` (0 to 3). The data is imbalanced: 81% of the 10,129 samples are class 0. We used 3-fold cross-validation that holds out whole days, with scaling and resampling fitted on training data only.

We compared a majority-class baseline (Dummy), logistic regression and Random Forest, each plain, with balanced class weights, and (except Dummy) with SMOTE. Three feature sets were tested: base (16 sensor features), engineered (20, adding mean temperature, mean light, maximum sound and any PIR) and base without CO2 and its slope (14). Because of the imbalance, we focus on balanced accuracy and macro-F1.

### Results

| Model (engineered features) | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Dummy | 0.812 | 0.250 | 0.224 |
| Logistic regression | 0.955 | 0.846 | 0.861 |
| Logistic regression, balanced | **0.958** | **0.862** | **0.875** |
| Random Forest | 0.949 | 0.820 | 0.840 |
| Random Forest, balanced | 0.949 | 0.810 | 0.839 |
| Random Forest, SMOTE | 0.952 | 0.824 | 0.860 |

Balanced logistic regression performed best, although by a small margin. Balanced weights helped logistic regression slightly but not Random Forest.

Classes 0 and 1 were recognised almost perfectly (F1 0.99), and class 2 well (F1 0.87). Class 3 was the hardest (recall 0.55): it was confused with 2 people and, mostly on one day group, with an empty room.

Removing CO2 changed little: balanced logistic regression reached 0.860 balanced accuracy with base features and 0.853 without CO2. Light features were the most important in the Random Forest.

![Figure 2. Balanced logistic regression, confusion matrix.](../results/fig2_logreg_report_cm.png)

*Figure 2. Balanced logistic regression, confusion matrix.*

### Limitations

The data comes from one room over 7 days, and only 3 folds were used. One fold has no sample with 1 person. The best model was selected on the same scores that we report, so they are slightly optimistic. Reliance on light may not transfer to other rooms or habits.

## 4. Clustering: environmental states

### Question

Without using the occupancy label, do the sensor readings form groups that correspond to the number of people in the room?

### Method

**Inputs.** The 15 measured channels (4 temperature, 4 light, 4 sound, CO2, 2 PIR), standardised. The label, timestamp, date, fold, `S5_CO2_Slope` and the row-wise summaries are excluded.

**Validation.** On the three day-group folds, the scaler and clustering model are fitted on the training days only; held-out days are then assigned to the learned clusters. We report mean ± std of ARI and NMI across folds. Both are corrected or normalised for chance agreement, unlike purity, which predicting "empty" alone already pushes to about 0.80.

**Choice of k.** Internal criteria only (inertia, silhouette, Calinski–Harabasz, Davies–Bouldin, GMM BIC). Four of the five favour k = 2 (silhouette 0.623). The inertia knee is weak (k = 4) and BIC keeps decreasing up to k = 7. We keep k = 2 as the main solution and report k = 4 to compare with the four occupancy levels.

**Algorithms.** K-means, Gaussian mixtures (full and diagonal covariance) and Ward hierarchical clustering. Ward cannot label new rows, so they go to the nearest training centroid.

### Results

| Method | ARI, k = 2 | NMI, k = 2 | ARI, k = 4 | NMI, k = 4 |
|---|---|---|---|---|
| K-means | **0.752 ± 0.047** | **0.616** | **0.537 ± 0.037** | **0.495** |
| GMM, diagonal | 0.737 ± 0.103 | 0.597 | 0.379 ± 0.172 | 0.489 |
| Ward | 0.716 ± 0.032 | 0.604 | 0.472 ± 0.110 | 0.456 |
| GMM, full | 0.614 ± 0.152 | 0.503 | 0.373 ± 0.159 | 0.477 |

*Table: held-out agreement with the occupancy count (0–3).*

![Figure 3](../results/fig9_method_comparison.png)

**Cluster meaning.** With k = 2 (descriptive fit on all rows), one cluster is an "empty-like" state (84.7 % of rows, CO2 about 405 ppm, almost no light) and the other an "occupied-like" state (15.3 %, about 772 ppm, more light, sound and motion). With k = 4 the clusters describe states (quiet, transition, occupied, active) rather than head-counts.

![Contingency of K-means clusters](../results/fig8_contingency_kmeans.png)

**Errors.** With k = 2, only 0.6 % of empty rows fall in the occupied cluster, but 21.4 % of occupied rows fall in the empty one, mostly single-person samples (308 of 407). The false "occupied" rows mostly follow departures, while CO2 is still high.

**Stability.** The k = 2 partition is identical across 30 seeds and fairly stable between models trained on different days (mean pairwise ARI 0.82). The k = 4 partition is reproducible across seeds with `n_init = 10`, but not across days (0.60).

**Sensitivity.** Removing CO2 barely changes k = 2 (ARI 0.77). RobustScaler breaks it (0.24). The other preprocessing variants keep ARI between 0.68 and 0.79 at k = 2.

### Conclusion

The sensors reveal a clear empty/occupied structure, but not the exact number of people: one person leaves a weak trace and CO2 lags behind changes in occupancy.

### Limitations

The data cover one room, 7 dates and only 3 occupied days, so fold-to-fold spread is itself uncertain and transfer to other rooms is untested. Cluster numbers are not comparable across folds.

## 5. NumPy implementations and validation

### Goal

The project must contain at least one model implemented from scratch with NumPy and compared with scikit-learn. We implemented **one model per task** so that every component is checked: ridge regression (regression), softmax regression (classification) and k-means (clustering). In addition, role D audits the validation of the whole project for leakage.

### Method

**Models** (`src/numpy_models.py`, NumPy only):

- `RidgeNP`: closed form w = (XᵀX + αI)⁻¹Xᵀy, solved with `np.linalg.solve`; the intercept is not penalised.
- `SoftmaxNP`: multinomial logistic regression, weighted cross-entropy + (λ/2)‖W‖², with optional balanced class weights. Optimised with damped Newton's method (exact Hessian and a backtracking line search). With λ = 1/(C·n) it minimises the same function as `LogisticRegression(C)`.
- `KMeansNP`: Lloyd's algorithm with k-means++ seeding and 10 restarts (best inertia kept). `fit(X)` never receives a label.

**Protocol.** Same folds, feature sets and seed (42) as roles A, B and C: three folds holding out whole dates, scaler and model fitted on the training dates only. For ridge, `alpha` is chosen on a grid `logspace(-3, 5, 9)` by leave-one-date-out RMSE inside the training dates (role A's protocol). Classification uses `class_weight="balanced"`, `C = 1`; clustering is scored on the held-out dates (ARI, NMI against the occupancy count) after fitting on the training dates. scikit-learn is used for the comparison, the scalers and the metrics only.

**Leakage audit.** Executable checks in the notebook: the target (`S5_CO2`), its proxy (`S5_CO2_Slope`), the label and the metadata (`date`, `fold`, `timestamp`) are never predictors; train and test rows are disjoint and no date is split between them; every scaler is fitted on the training dates; clustering takes no label. Three sanity tests complete the audit: a permuted target or label, a comparison with a random shuffled split, and a forward time-block CV with a purge gap (`time_block_splits`, 120 rows ≈ 1 h).

### Results

| Task | NumPy | scikit-learn | Saved result of the other role |
|---|---|---|---|
| Regression, ridge, REG_ENG (pooled RMSE / R²) | 113.06 ppm / 0.680 | 113.06 ppm / 0.680 | 113.06 ppm / 0.680 (`reg_results.csv`) |
| Classification, CLF_ENG (macro-F1 / balanced acc.) | 0.873 / 0.861 | 0.873 / 0.860 | 0.875 / 0.862 (`clf_results.csv`) |
| Classification, CLF_BASE (macro-F1) | 0.872 | 0.872 | 0.872 |
| Clustering, k = 2 (held-out ARI) | 0.750 | 0.752 | 0.752 (`clustering_results.csv`) |
| Clustering, k = 3 (held-out ARI) | 0.593 | 0.594 | — |
| Clustering, k = 4 (held-out ARI) | 0.597 | 0.537 | 0.537 |

**The implementations are correct.** Ridge predictions differ from scikit-learn by at most 1.2 × 10⁻⁹ ppm and the nested search chooses the same `alpha` in every fold (1000, 10, 100). Softmax predicts the same class as `LogisticRegression` on 99.9 % of rows. K-means gives the same partition as scikit-learn at k = 2 and k = 3 (ARI between the two partitions 0.998 and 0.999).

**Two points that need an explanation.**

- *Optimiser.* Plain gradient descent for the softmax model was still far from the optimum after 50,000 iterations, because the four temperature sensors and the engineered means are strongly collinear (a long narrow loss valley; it also slows ridge gradient descent). Newton's method converges in 13 iterations. The coefficients still differ slightly from scikit-learn's (0.27 on centred logits) because collinearity makes them not uniquely identifiable, while the predicted probabilities agree within 0.06.
- *k = 4.* On fold 0 the NumPy and scikit-learn runs end in different local optima (ARI between them 0.69). The NumPy solution has the lower inertia (45,544 vs 46,021), so it is the better optimum of the objective, yet it is a different partition. This is the instability role C reports for k = 4; it is not a bug of either implementation.

**Class weights matter more than the optimiser.** Without balanced weights the softmax model drops from macro-F1 0.873 to 0.862 and from balanced accuracy 0.861 to 0.846: the rare classes (1–3 people) are sacrificed for the empty-room class.

### Validation audit

| Protocol | Ridge R² (REG_ENG, α = 10) | Softmax macro-F1 (CLF_ENG) |
|---|---|---|
| Random shuffled 3-fold (leaky) | 0.835 | 0.981 |
| Day-group 3-fold (used) | 0.405 | 0.799 |

These audit figures are means over the three folds with a fixed α, so they differ from the pooled, tuned scores above. Shuffling rows inflates R² by 0.43 and macro-F1 by 0.18, because neighbouring 30-second samples are nearly identical and end up on both sides of the split. Role A measures the same effect for the random forest (R² 0.997 vs 0.886). This is the reason why all folds hold out whole dates.

A forward time-block CV with a purge gap of 120 rows gives a mean ridge MAE of 94.6 ppm (92.8 ppm without gap), consistent with the day-group MAE of 85 ppm. R² cannot be read in this check: in one block CO₂ is almost constant and R² reaches about −1,300. A permuted target gives R² ≤ 0 on every fold (−0.11, −0.04, −0.83), permuted labels give macro-F1 0.08–0.31 (chance level about 0.25), and two runs with seed 42 are identical.

### Limitations

- One room, 7 recorded dates, three unequal folds (fold 2 contains no one-person rows and is mostly empty days), so fold-level standard deviations are wide and the differences between close models are not statistically meaningful.
- The from-scratch ridge is a linear model: it is a correctness check, not the best regressor of the project (random forest and boosting reach RMSE 64–68 ppm in Section 2).
- The comparison is with scikit-learn on identical folds; agreement shows correct implementation, not that the model suits the problem.



![Figure 4. Random split against whole-day validation.](../results/fig21_validation_audit.png)

*Figure 4. Random split against whole-day validation.*

### Reproducibility

Seed 42 everywhere; dependencies are pinned in `requirements.txt` (the NumPy models import only NumPy).

## 6. Conclusion

On unseen days the non-CO2 sensors estimate CO2 with an RMSE of about 64 to 68 ppm, against 210 ppm for the mean baseline. Balanced logistic regression reaches a macro-F1 of 0.875 (baseline 0.224), although three people remain hard to recognise. Clustering recovers an empty/occupied structure (ARI 0.75) but not the exact count. The three hypotheses are supported for this room.

The NumPy models agree with scikit-learn, apart from a different local optimum for k-means at k = 4, and the audit shows that whole-day validation is essential. The main limits are a single room, only 7 dates and few occupied days; new rooms and seasons would be needed before any practical use.

## References

1. Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., Garg, V. (2018). Machine learning-based occupancy estimation using multivariate sensor nodes. *IEEE Globecom Workshops*.
2. UCI Machine Learning Repository. Room Occupancy Estimation. https://doi.org/10.24432/C5P605
3. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12, 2825–2830.
4. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature* 585, 357–362.
5. Lemaître, G., Nogueira, F., Aridas, C. (2017). Imbalanced-learn. *JMLR* 18(17), 1–5.
