"""Loading and cleaning for the three datasets.

Each `clean_*` function returns the cleaned table and a small log of what it removed
or changed, so the notebooks can print the counts instead of me typing them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

HEART_SITES = ["cleveland", "hungarian", "switzerland", "va"]
UCI_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# readable names, same style as the Kaggle "heart.csv" version of this data
HEART_RENAME = {"age": "Age", "sex": "Sex", "cp": "ChestPainType", "trestbps": "RestingBP",
                "chol": "Cholesterol", "fbs": "FastingBS", "restecg": "RestingECG", "thalach": "MaxHR",
                "exang": "ExerciseAngina", "oldpeak": "Oldpeak", "slope": "ST_Slope", "ca": "MajorVessels",
                "thal": "Thal", "num": "num"}
HEART_CODES = {
    "Sex": {0: "F", 1: "M"},
    "ChestPainType": {1: "TA", 2: "ATA", 3: "NAP", 4: "ASY"},
    "RestingECG": {0: "Normal", 1: "ST", 2: "LVH"},
    "ExerciseAngina": {0: "N", 1: "Y"},
    "ST_Slope": {1: "Up", 2: "Flat", 3: "Down"},
}

# cardio cleaning rules (mmHg, cm, kg)
CARDIO_RULES = {"ap_hi": (70, 250), "ap_lo": (40, 200), "height": (130, 210), "weight": (35, 200)}


def read_heart_raw(raw_dir=RAW / "heart"):
    """The 4 UCI processed files stacked, original column names, `site` added."""
    parts = []
    for site in HEART_SITES:
        d = pd.read_csv(Path(raw_dir) / f"processed.{site}.data", header=None,
                        names=UCI_COLS, na_values="?")
        d["site"] = site
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def clean_heart(raw):
    log = {"rows_in": len(raw)}
    df = raw.rename(columns=HEART_RENAME).copy()
    log["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 0 mg/dl cholesterol or 0 mmHg blood pressure can't be measured on a living patient,
    # it's how some hospitals wrote "not measured"
    log["chol_zero"] = int((df["Cholesterol"] == 0).sum())
    log["bp_zero"] = int((df["RestingBP"] == 0).sum())
    df["Cholesterol"] = df["Cholesterol"].replace(0, np.nan)
    df["RestingBP"] = df["RestingBP"].replace(0, np.nan)

    for col, codes in HEART_CODES.items():
        df[col] = df[col].map(codes)  # NaN stays NaN
    df["FastingBS"] = df["FastingBS"].astype("Float64").astype(float)
    df["HeartDisease"] = (df["num"] > 0).astype(int)
    log["rows_out"] = len(df)
    return df, log


def read_stroke_raw(path=RAW / "stroke" / "healthcare-dataset-stroke-data.csv"):
    return pd.read_csv(path, na_values=["N/A"])


def clean_stroke(raw):
    log = {"rows_in": len(raw), "duplicates": int(raw.drop(columns="id").duplicated().sum())}
    df = raw.drop(columns="id").drop_duplicates()
    # 1 person with gender "Other": one row can't be learned from or checked for fairness
    log["gender_other"] = int((df["gender"] == "Other").sum())
    df = df[df["gender"] != "Other"].reset_index(drop=True)
    log["bmi_missing"] = int(df["bmi"].isna().sum())
    log["rows_out"] = len(df)
    return df, log


def read_cardio_raw(path=RAW / "cardio" / "cardio_train.csv"):
    return pd.read_csv(path, sep=";")


def cardio_rule_flags(df):
    """One boolean column per cleaning rule (True = row breaks the rule)."""
    flags = pd.DataFrame(index=df.index)
    for col, (lo, hi) in CARDIO_RULES.items():
        flags[f"{col} outside {lo}-{hi}"] = ~df[col].between(lo, hi)
    flags["ap_lo >= ap_hi"] = df["ap_lo"] >= df["ap_hi"]
    return flags


def clean_cardio(raw):
    log = {"rows_in": len(raw)}
    df = raw.drop(columns="id")
    # every id is unique, so duplicates only show up without it
    log["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    flags = cardio_rule_flags(df)
    bad = flags.any(axis=1)
    log["rule_counts"] = {k: int(v) for k, v in flags.sum().items()}
    log["removed_rules"] = int(bad.sum())
    log["removed_cardio_rate"] = float(df.loc[bad, "cardio"].mean())
    log["kept_cardio_rate"] = float(df.loc[~bad, "cardio"].mean())
    df = df[~bad].reset_index(drop=True)

    df["age_years"] = df["age"] / 365.25
    # gender: 1 = women, 2 = men (not on the Kaggle page, checked with height in notebook 01)
    df["sex"] = df["gender"].map({1: "F", 2: "M"})
    df = df.drop(columns=["age", "gender"])
    log["rows_out"] = len(df)
    return df, log


def load(name):
    """Cleaned table for one dataset (what the models are trained on)."""
    if name == "heart":
        return clean_heart(read_heart_raw())[0]
    if name == "stroke":
        return clean_stroke(read_stroke_raw())[0]
    if name == "cardio":
        return clean_cardio(read_cardio_raw())[0]
    raise ValueError(name)


TARGET = {"heart": "HeartDisease", "stroke": "stroke", "cardio": "cardio"}
