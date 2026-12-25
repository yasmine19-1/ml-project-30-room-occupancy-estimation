# Clustering: do environmental states match occupancy?

*Draft section for the final report. Owner: Role C. Source: `notebooks/03_clustering.ipynb`; figures `results/fig7`–`fig12`.*

## Question

Without using the occupancy label, do the sensor readings form groups that correspond to the number of people in the room?

## Method

**Inputs.** The 15 measured channels (4 temperature, 4 light, 4 sound, CO2, 2 PIR), standardised. The label, timestamp, date, fold, `S5_CO2_Slope` and the row-wise summaries are excluded.

**Validation.** On the three day-group folds, the scaler and clustering model are fitted on the training days only; held-out days are then assigned to the learned clusters. We report mean ± std of ARI and NMI across folds. Both are corrected or normalised for chance agreement, unlike purity, which predicting "empty" alone already pushes to about 0.80.

**Choice of k.** Internal criteria only (inertia, silhouette, Calinski–Harabasz, Davies–Bouldin, GMM BIC). Four of the five favour k = 2 (silhouette 0.623). The inertia knee is weak (k = 4) and BIC keeps decreasing up to k = 7. We keep k = 2 as the main solution and report k = 4 to compare with the four occupancy levels.

**Algorithms.** K-means, Gaussian mixtures (full and diagonal covariance) and Ward hierarchical clustering. Ward cannot label new rows, so they go to the nearest training centroid.

## Results

| Method | ARI, k = 2 | NMI, k = 2 | ARI, k = 4 | NMI, k = 4 |
|---|---|---|---|---|
| K-means | **0.752 ± 0.047** | **0.616** | **0.537 ± 0.037** | **0.495** |
| GMM, diagonal | 0.737 ± 0.103 | 0.597 | 0.379 ± 0.172 | 0.489 |
| Ward | 0.716 ± 0.032 | 0.604 | 0.472 ± 0.110 | 0.456 |
| GMM, full | 0.614 ± 0.152 | 0.503 | 0.373 ± 0.159 | 0.477 |

*Held-out agreement with the occupancy count (0–3).*

![Method comparison](../results/fig9_method_comparison.png)

**Cluster meaning.** With k = 2 (descriptive fit on all rows), one cluster is an "empty-like" state (84.7 % of rows, CO2 about 405 ppm, almost no light) and the other an "occupied-like" state (15.3 %, about 772 ppm, more light, sound and motion). With k = 4 the clusters describe states (quiet, transition, occupied, active) rather than head-counts.

![Contingency of K-means clusters](../results/fig8_contingency_kmeans.png)

**Errors.** With k = 2, only 0.6 % of empty rows fall in the occupied cluster, but 21.4 % of occupied rows fall in the empty one, mostly single-person samples (308 of 407). The false "occupied" rows mostly follow departures, while CO2 is still high.

**Stability.** The k = 2 partition is identical across 30 seeds and fairly stable between models trained on different days (mean pairwise ARI 0.82). The k = 4 partition is reproducible across seeds with `n_init = 10`, but not across days (0.60).

**Sensitivity.** Removing CO2 barely changes k = 2 (ARI 0.77). RobustScaler breaks it (0.24). The other preprocessing variants keep ARI between 0.68 and 0.79 at k = 2.

## Conclusion

The sensors reveal a clear empty/occupied structure, but not the exact number of people: one person leaves a weak trace and CO2 lags behind changes in occupancy.

## Limitations

The data cover one room, 7 dates and only 3 occupied days, so fold-to-fold spread is itself uncertain and transfer to other rooms is untested. Cluster numbers are not comparable across folds.
