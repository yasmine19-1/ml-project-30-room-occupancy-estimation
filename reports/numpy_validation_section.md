# From-scratch models and validation audit

*Draft section for the final report. Owner: Role D. Source: `notebooks/04_numpy_from_scratch.ipynb`, `src/numpy_models.py`, `src/cv.py`; figures `results/fig20`–`fig21`.*

## Goal

The project must contain at least one model implemented from scratch with NumPy and compared with scikit-learn. We implemented **one model per task** so that every component is checked: ridge regression (regression), softmax regression (classification) and k-means (clustering). In addition, role D audits the validation of the whole project for leakage.

## Method

**Models** (`src/numpy_models.py`, NumPy only):

- `RidgeNP`: closed form w = (XᵀX + αI)⁻¹Xᵀy, solved with `np.linalg.solve`; the intercept is not penalised.
- `SoftmaxNP`: multinomial logistic regression, weighted cross-entropy + (λ/2)‖W‖², with optional balanced class weights. Optimised with damped Newton's method (exact Hessian and a backtracking line search). With λ = 1/(C·n) it minimises the same function as `LogisticRegression(C)`.
- `KMeansNP`: Lloyd's algorithm with k-means++ seeding and 10 restarts (best inertia kept). `fit(X)` never receives a label.

**Protocol.** Same folds, feature sets and seed (42) as roles A, B and C: three folds holding out whole dates, scaler and model fitted on the training dates only. For ridge, `alpha` is chosen on a grid `logspace(-3, 5, 9)` by leave-one-date-out RMSE inside the training dates (role A's protocol). Classification uses `class_weight="balanced"`, `C = 1`; clustering is scored on the held-out dates (ARI, NMI against the occupancy count) after fitting on the training dates. scikit-learn is used for the comparison, the scalers and the metrics only.

**Leakage audit.** Executable checks in the notebook: the target (`S5_CO2`), its proxy (`S5_CO2_Slope`), the label and the metadata (`date`, `fold`, `timestamp`) are never predictors; train and test rows are disjoint and no date is split between them; every scaler is fitted on the training dates; clustering takes no label. Three sanity tests complete the audit: a permuted target or label, a comparison with a random shuffled split, and a forward time-block CV with a purge gap (`time_block_splits`, 120 rows ≈ 1 h).

## Results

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

- *Optimiser.* Plain gradient descent for the softmax model was still far from the optimum after 50,000 iterations, because the four temperature sensors and the engineered means are strongly collinear (a long narrow loss valley; the same problem as for ridge gradient descent in role A's notebook). Newton's method converges in 13 iterations. The coefficients still differ slightly from scikit-learn's (0.27 on centred logits) because collinearity makes them not uniquely identifiable, while the predicted probabilities agree within 0.06.
- *k = 4.* On fold 0 the NumPy and scikit-learn runs end in different local optima (ARI between them 0.69). The NumPy solution has the lower inertia (45,544 vs 46,021), so it is the better optimum of the objective, yet it is a different partition. This is the instability role C reports for k = 4; it is not a bug of either implementation.

**Class weights matter more than the optimiser.** Without balanced weights the softmax model drops from macro-F1 0.873 to 0.862 and from balanced accuracy 0.861 to 0.846: the rare classes (1–3 people) are sacrificed for the empty-room class.

## Validation audit

| Protocol | Ridge R² (REG_ENG, α = 10) | Softmax macro-F1 (CLF_ENG) |
|---|---|---|
| Random shuffled 3-fold (leaky) | 0.835 | 0.981 |
| Day-group 3-fold (used) | 0.405 | 0.799 |

These audit figures are means over the three folds with a fixed α, so they differ from the pooled, tuned scores above. Shuffling rows inflates R² by 0.43 and macro-F1 by 0.18, because neighbouring 30-second samples are nearly identical and end up on both sides of the split. Role A measures the same effect for the random forest (R² 0.997 vs 0.886). This is the reason why all folds hold out whole dates.

A forward time-block CV with a purge gap of 120 rows gives a mean ridge MAE of 94.6 ppm (92.8 ppm without gap), consistent with the day-group MAE of 85 ppm. R² cannot be read in this check: in one block CO₂ is almost constant and R² reaches about −1,300. A permuted target gives R² ≤ 0 on every fold (−0.11, −0.04, −0.83), permuted labels give macro-F1 0.08–0.31 (chance level about 0.25), and two runs with seed 42 are identical.

## Limitations

- One room, 7 recorded dates, three unequal folds (fold 2 contains no one-person rows and is mostly empty days), so fold-level standard deviations are wide and the differences between close models are not statistically meaningful.
- The from-scratch ridge is a linear model: it is a correctness check, not the best regressor of the project (random forest and boosting reach RMSE 64–68 ppm in role A's notebook).
- The comparison is with scikit-learn on identical folds; agreement shows correct implementation, not that the model suits the problem.

## Reproducibility

Seed 42 everywhere (`src.config.SEED`); all dependencies are pinned in `requirements.txt` (the NumPy models import only NumPy). The notebook was run from a fresh kernel with the pinned versions and gives identical numbers. Outputs: `results/numpy_scratch_results.csv`, `results/numpy_kmeans_folds.csv`, `results/validation_leaky_vs_grouped.csv`, `results/fig20_numpy_vs_sklearn.png`, `results/fig21_validation_audit.png`.
