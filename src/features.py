"""Clinical feature engineering and the model input lists.

Everything in `add_features` is row by row (no statistics from other rows), so it can run
before the train/test split without leaking anything. Imputation and scaling, which DO
learn from data, live inside the sklearn pipeline (models.py).
"""
import numpy as np
import pandas as pd

# final model inputs, decided in notebooks 02-04 (Steps 3-8)
SPECS = {
    "heart": {
        "num": ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "hr_pct_max", "FastingBS"],
        "cat": ["Sex", "ChestPainType", "ExerciseAngina", "ST_Slope"],
    },
    "stroke": {
        "num": ["age", "avg_glucose_level", "hypertension", "heart_disease"],
        "cat": ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"],
    },
    "cardio": {
        "num": ["age_years", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "map",
                "cholesterol", "gluc", "smoke", "alco", "active"],
        "cat": ["sex"],
    },
}

LABELS = {
    "Age": "Age", "age": "Age", "age_years": "Age", "Sex": "Sex", "sex": "Sex", "gender": "Sex",
    "ChestPainType": "Chest pain type", "RestingBP": "Resting BP", "Cholesterol": "Cholesterol",
    "FastingBS": "Fasting sugar > 120", "RestingECG": "Resting ECG", "MaxHR": "Max heart rate",
    "ExerciseAngina": "Exercise angina", "Oldpeak": "ST depression", "ST_Slope": "ST slope",
    "hr_pct_max": "Max HR % of 220-age", "avg_glucose_level": "Avg glucose", "bmi": "BMI",
    "hypertension": "Hypertension", "heart_disease": "Heart disease", "ever_married": "Ever married",
    "work_type": "Work type", "Residence_type": "Residence", "smoking_status": "Smoking status",
    "height": "Height", "weight": "Weight", "ap_hi": "Systolic BP", "ap_lo": "Diastolic BP",
    "pulse_pressure": "Pulse pressure", "map": "Mean arterial pressure", "cholesterol": "Cholesterol level",
    "gluc": "Glucose level", "smoke": "Smokes", "alco": "Alcohol", "active": "Physically active",
}

AGE_BINS = {"stroke": ([0, 40, 60, 200], ["<40", "40-59", "60+"]),
            "heart": ([0, 50, 60, 200], ["<50", "50-59", "60+"]),
            "cardio": ([0, 50, 60, 200], ["<50", "50-59", "60+"])}

BMI_ORDER = ["Underweight", "Normal", "Overweight", "Obese"]
BP_ORDER = ["Normal", "Elevated", "Stage 1", "Stage 2"]


def bmi_category(bmi, age=None):
    """WHO adult BMI classes. Children get their own label - adult cut-offs don't apply to them."""
    cat = pd.cut(bmi, [0, 18.5, 25, 30, np.inf], right=False, labels=BMI_ORDER).astype(object)
    cat = cat.where(bmi.notna(), "Missing")
    if age is not None:
        cat = cat.where(age >= 18, "Child (<18)")
    return cat


def bp_category(sys_bp, dia_bp=None):
    """ACC/AHA 2017 blood pressure classes. With only systolic, use the systolic cut-offs."""
    if dia_bp is None:
        dia_bp = pd.Series(0, index=sys_bp.index)
    cat = np.select(
        [(sys_bp >= 140) | (dia_bp >= 90),
         (sys_bp >= 130) | (dia_bp >= 80),
         (sys_bp >= 120) & (dia_bp < 80)],
        ["Stage 2", "Stage 1", "Elevated"], default="Normal")
    return pd.Series(cat, index=sys_bp.index).where(sys_bp.notna(), "Missing")


def age_group(age, name):
    bins, labels = AGE_BINS[name]
    return pd.cut(age, bins=bins, labels=labels, right=False).astype(str)


def add_features(df, name):
    df = df.copy()
    if name == "heart":
        df["hr_pct_max"] = df["MaxHR"] / (220 - df["Age"]) * 100
        df["age_group"] = age_group(df["Age"], name)
        df["bp_category"] = bp_category(df["RestingBP"])
        df["chol_category"] = pd.cut(df["Cholesterol"], [0, 200, 240, np.inf], right=False,
                                     labels=["Desirable", "Borderline", "High"]).astype(object).where(
            df["Cholesterol"].notna(), "Missing")
    elif name == "stroke":
        df["age_group"] = age_group(df["age"], name)
        if "bmi" in df:  # not a model input, the app doesn't ask for it
            df["bmi_category"] = bmi_category(df["bmi"], df["age"])
        df["glucose_category"] = pd.cut(df["avg_glucose_level"], [0, 140, 200, np.inf], right=False,
                                        labels=["<140", "140-199", "200+"]).astype(str)
    elif name == "cardio":
        df["bmi"] = df["weight"] / (df["height"] / 100) ** 2
        df["bmi_category"] = bmi_category(df["bmi"])
        df["bp_category"] = bp_category(df["ap_hi"], df["ap_lo"])
        df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
        df["map"] = (df["ap_hi"] + 2 * df["ap_lo"]) / 3
        df["age_group"] = age_group(df["age_years"], name)
    return df


def model_columns(name):
    s = SPECS[name]
    return s["num"] + s["cat"]


def sex_and_age(df, name):
    """Group labels for the fairness section."""
    df = add_features(df, name)
    sex_col = {"heart": "Sex", "stroke": "gender", "cardio": "sex"}[name]
    sex = df[sex_col].map({"M": "male", "F": "female", "Male": "male", "Female": "female"})
    return pd.DataFrame({"sex": sex, "age_group": df["age_group"]}, index=df.index)
