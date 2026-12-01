# ML Mini-Project 30: Room Occupancy and Indoor CO2 (M1 Data Science)

Group: <number>  |  Members: <Name1>, <Name2>, <Name3>, <Name4>

## Research question
TODO (e.g. Can low-cost room sensors estimate occupancy, and which sensors matter most?)

## Hypothesis
TODO

## Division of work (document here; required for a 4-student group)
| Member | Primary component | Extra responsibility |
|---|---|---|
| <Name1> | Regression (S5_CO2) | |
| <Name2> | Classification (Room_Occupancy_Count) | |
| <Name3> | Clustering | |
| <Name4> | TODO (agreed with instructor) | |

Shared by all: preprocessing, feature engineering, PCA, cross-validation, interpretation, final report.

## Setup
    pip install -r requirements.txt
Put the dataset CSV in `data/` (download from the UCI link in the project sheet). Fixed seed: `src/config.py`.

## Structure
- `data/` raw data (not committed)
- `src/` shared code
- `notebooks/` one per component
- `reports/` report drafts
- `results/` figures and tables
