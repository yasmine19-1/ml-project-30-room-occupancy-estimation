import pandas as pd
from .config import DATA_PATH

def load_data(path=DATA_PATH):
    """Load the CSV and build a sorted timestamp. Check column names first."""
    df = pd.read_csv(path)
    if {"Date", "Time"} <= set(df.columns):
        df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df
