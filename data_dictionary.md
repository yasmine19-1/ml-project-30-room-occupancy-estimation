# Prepared dataset dictionary

Source: UCI Room Occupancy Estimation dataset. Prepared file: `data/occupancy_prepared.csv`.

Feature sets are unscaled and contain no PCA components or resampled rows. `REG_ENG` is `REG_BASE` plus the four same-row summaries; `CLF_ENG` is `CLF_BASE` plus the same summaries. Timestamp, date, fold, and targets are not predictors. Regression excludes both `S5_CO2` and `S5_CO2_Slope`.

| Column | Meaning | Feature-set membership | Role |
|---|---|---|---|
| `timestamp` | Parsed date and time of the sensor sample; metadata only, not a predictor. | — | metadata only |
| `date` | Calendar date derived from timestamp; metadata only, not a predictor. | — | metadata only |
| `S1_Temp` | degrees Celsius | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S2_Temp` | degrees Celsius | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S3_Temp` | degrees Celsius | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S4_Temp` | degrees Celsius | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S1_Light` | lux | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S2_Light` | lux | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S3_Light` | lux | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S4_Light` | lux | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S1_Sound` | sound level (raw sensor output; unit not documented) | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S2_Sound` | sound level (raw sensor output; unit not documented) | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S3_Sound` | sound level (raw sensor output; unit not documented) | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S4_Sound` | sound level (raw sensor output; unit not documented) | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S5_CO2` | ppm (regression target) | CLF_BASE, CLF_ENG | regression target; also a classification sensor predictor |
| `S5_CO2_Slope` | derived CO2 change-rate sensor feature | CLF_BASE, CLF_ENG | sensor predictor |
| `S6_PIR` | binary motion detected (0/1) | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `S7_PIR` | binary motion detected (0/1) | REG_BASE, REG_ENG, CLF_BASE, CLF_ENG | sensor predictor |
| `mean_temp` | Mean of S1_Temp through S4_Temp for this row (degrees Celsius). | REG_ENG, CLF_ENG | sensor predictor |
| `mean_light` | Mean of S1_Light through S4_Light for this row (lux). | REG_ENG, CLF_ENG | sensor predictor |
| `max_sound` | Maximum of S1_Sound through S4_Sound for this row (raw sensor units undocumented). | REG_ENG, CLF_ENG | sensor predictor |
| `pir_any` | 1 if either PIR sensor is active in this row, otherwise 0. | REG_ENG, CLF_ENG | sensor predictor |
| `Room_Occupancy_Count` | Observed number of people in the room (0-3); classification target and not a predictor. | — | classification target / clustering evaluation label |
| `fold` | Existing day-group validation fold, remapped to 0, 1, or 2; metadata only, not a predictor. | — | metadata only |
