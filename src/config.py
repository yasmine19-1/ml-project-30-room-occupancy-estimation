SEED = 42
DATA_PATH = "data/Occupancy_Estimation.csv"  # TODO: check the real file name
TARGET_REG = "S5_CO2"
TARGET_CLF = "Room_Occupancy_Count"
# Columns derived from the regression target: must NOT be used as features for it.
LEAKY_FOR_REG = ["S5_CO2_Slope"]  # TODO: verify against the data
