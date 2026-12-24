# Room Occupancy and Indoor CO2 — Data Preparation v1

## Run

From the project root, install the pinned environment and run every notebook cell from a fresh kernel:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook notebooks/Occupancy_EDA_and_ML_Project.ipynb
```

The raw input is `data/Occupancy_Estimation.csv`. Run the notebook top to bottom with seed **42**. Section 14 writes `data/occupancy_prepared.csv` and `data_dictionary.md`.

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
