# Classification: how many people are in the room?

## Method

The target is `Room_Occupancy_Count` (0 to 3). The data is imbalanced: 81% of the 10,129 samples are class 0. We used 3-fold cross-validation that holds out whole days, with scaling and resampling fitted on training data only.

We compared a majority-class baseline (Dummy), logistic regression and Random Forest, each plain, with balanced class weights, and (except Dummy) with SMOTE. Three feature sets were tested: base (16 sensor features), engineered (20, adding mean temperature, mean light, maximum sound and any PIR) and base without CO2 and its slope (14). Because of the imbalance, we focus on balanced accuracy and macro-F1.

## Results

| Model (engineered features) | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Dummy | 0.812 | 0.250 | 0.224 |
| Logistic regression | 0.955 | 0.846 | 0.861 |
| Logistic regression, balanced | **0.958** | **0.862** | **0.876** |
| Random Forest | 0.949 | 0.820 | 0.840 |
| Random Forest, balanced | 0.944 | 0.789 | 0.823 |
| Random Forest, SMOTE | 0.952 | 0.824 | 0.860 |

Balanced logistic regression performed best, although by a small margin. Balanced weights helped logistic regression slightly but not Random Forest.

Classes 0 and 1 were recognised almost perfectly (F1 0.99), and class 2 well (F1 0.87). Class 3 was the hardest (recall 0.55): it was confused with 2 people and, mostly on one day group, with an empty room.

Removing CO2 changed little: balanced logistic regression reached 0.860 balanced accuracy with base features and 0.853 without CO2. Light features were the most important in the Random Forest.

## Limitations

The data comes from one room over 7 days, and only 3 folds were used. One fold has no sample with 1 person. The best model was selected on the same scores that we report, so they are slightly optimistic. Reliance on light may not transfer to other rooms or habits.
