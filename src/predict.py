"""Risk for one patient from the saved final models.

    python src/predict.py cardio '{"age_years": 55, "sex": "M", "height": 175, "weight": 90, "ap_hi": 150,
                                   "ap_lo": 95, "cholesterol": 2, "gluc": 1, "smoke": 0, "alco": 0, "active": 1}'
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features
import models
import shap_utils

MODELS = Path(__file__).resolve().parents[1] / "models"

# raw fields the user gives (engineered columns like BMI are computed from them)
FIELDS = {
    "heart": ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "ExerciseAngina",
              "Oldpeak", "ST_Slope"],
    "stroke": ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type",
               "avg_glucose_level", "smoking_status"],
    "cardio": ["age_years", "sex", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"],
}

_cache = {}


def load(name):
    if name not in _cache:
        _cache[name] = joblib.load(MODELS / f"{name}_final.joblib")
    return _cache[name]


def risk_category(risk, thresholds):
    if risk >= thresholds["rule-in"]:
        return "high"
    if risk >= thresholds["screening"]:
        return "medium"
    return "low"


def predict(name, patient, top=3):
    """Calibrated risk, risk category and the top SHAP reasons for one patient (dict of raw fields)."""
    missing = [f for f in FIELDS[name] if f not in patient]
    if missing:
        raise ValueError(f"missing fields for {name}: {missing}")
    b = load(name)
    row = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in patient.items()}])
    X = features.add_features(row, name)[b["features"]]
    risk = float(b["pipeline"].predict_proba(X)[0, 1])
    phi, _ = shap_utils.explain(models.inner_pipeline(b["pipeline"]), X, mean=b["bg_mean"])
    phi = shap_utils.group_by_feature(phi, name).iloc[0]
    phi = phi.reindex(phi.abs().sort_values(ascending=False).index)[:top]
    return {
        "model": name,
        "risk": round(risk, 4),
        "category": risk_category(risk, b["thresholds"]),
        "thresholds": {k: round(v, 4) for k, v in b["thresholds"].items()},
        "top_factors": [{"feature": features.LABELS.get(k, k), "effect": round(float(v), 3),
                         "direction": "raises risk" if v > 0 else "lowers risk"} for k, v in phi.items()],
    }


if __name__ == "__main__":
    print(json.dumps(predict(sys.argv[1], json.loads(sys.argv[2])), indent=2))
