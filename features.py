"""Feature engineering shared by train_model.py and app.py (same as Week 2/3)."""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["absences_log"] = np.log1p(df["absences"])
    df["alc_total"] = df["Dalc"] + df["Walc"]
    df["parent_edu"] = df["Medu"] + df["Fedu"]
    # Same binary coding as Week 2/3: LE3 -> 0, GT3 -> 1
    df["famsize"] = df["famsize"].map({"LE3": 0, "GT3": 1})
    return df
