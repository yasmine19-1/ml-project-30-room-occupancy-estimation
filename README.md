# Room Occupancy and Indoor CO2 Prediction — ML Mini-Project 30

M1 Data Science machine-learning mini-project on the UCI *Room Occupancy Estimation* dataset (10,129 samples, one room, 7 days):
regression of the CO2 level (`S5_CO2`), classification of the number of occupants (`Room_Occupancy_Count`, 0–3),
and clustering of environmental states, all on the same dataset with whole-day (leakage-free) cross-validation.

## Division of work

| Role | Member |
|---|---|
| A: Regression (`S5_CO2`) | Boulouaret Yasmine |
| B: Classification (`Room_Occupancy_Count`) | Chioukh Shahrazed |
| C: Clustering (environmental-state clusters) | Dali Hiba |
| D: NumPy implementations and validation | Ferrah Hala Rofaida |

Preprocessing, feature engineering, PCA, cross-validation, interpretation and the final report are shared by all members.

## Run

Requires Python 3.12 or newer. On Windows, activate with `.venv\Scripts\activate`.

From the project root, create the environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Then run each notebook top to bottom from a fresh kernel, in this order. All randomness uses seed **42** (`src/config.py`).

| Order | Notebook | What it does | Main outputs |
|---|---|---|---|
| 1 | `notebooks/00_eda.ipynb` | Data audit, EDA, leakage analysis, data preparation | `data/occupancy_prepared.csv`, `data_dictionary.md` |
| 2 | `notebooks/01_regression.ipynb` | CO2 regression (nested whole-day CV, baselines, linear/PCA/tree models, NumPy ridge, interpretation) | `results/reg_*.csv`, `results/fig13`–`fig19` |
| 3 | `notebooks/02_classification.ipynb` | Occupancy-count classification | `results/clf_*.csv`, `results/fig1`–`fig6` |
| 4 | `notebooks/03_clustering.ipynb` | Environmental-state clustering vs occupancy | `results/clustering_*.csv`, `results/fig7`–`fig12` |
| 5 | `notebooks/04_numpy_from_scratch.ipynb` | NumPy implementations vs scikit-learn, validation audit | `results/numpy_*.csv`, `results/fig20`–`fig21` |

The raw input is `data/Occupancy_Estimation.csv`. Notebooks 01–04 read `data/occupancy_prepared.csv`, which `00_eda` writes (its section 14); the prepared file is also committed, so they can be run on their own. The final report is `reports/Report.pdf`; the section drafts are next to it.

## Preparation decisions

- Retain the original sensor readings and all rows; do not scale, apply PCA, or resample in the prepared CSV.
- Keep `timestamp`, `date`, and `fold` as metadata, never predictors.
- Define `REG_BASE` without `S5_CO2` or `S5_CO2_Slope`; define `CLF_BASE` from the supplied sensor channels.
- Define `REG_ENG` and `CLF_ENG` by adding row-wise mean temperature, mean light, maximum sound, and any-PIR-active features.
- Assign folds from the existing whole-day group splits and store their ids as 0, 1, and 2.
- Fit scaling, PCA, imputation, and any resampling inside training folds in later model work. Past-window features are not included in the flat v1 CSV because their session-start warm-up values need fold-scoped handling.

## Role D: NumPy from scratch and validation

- `src/numpy_models.py`: `RidgeNP`, `SoftmaxNP`, `KMeansNP` (NumPy only). `src/cv.py`: `group_fold_splits` (leave-one-date-group-out, used by all notebooks) and `time_block_splits` (forward blocks with a purge gap).
- `notebooks/04_numpy_from_scratch.ipynb`: NumPy vs scikit-learn for the three tasks, leakage audit, leaky-vs-grouped comparison. Report draft: `reports/numpy_validation_section.md`.
- Run order: `00_eda` (creates `data/occupancy_prepared.csv`), then `01`–`04`, each from a fresh kernel; seed 42 (`src/config.py`); versions pinned in `requirements.txt`.
