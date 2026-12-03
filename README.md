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
