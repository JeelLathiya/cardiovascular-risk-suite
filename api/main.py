"""Small REST API around src/predict.py (not run in the build environment - FastAPI wasn't installed there).

    uvicorn api.main:app --reload
    curl -X POST localhost:8000/predict/cardio -H "Content-Type: application/json" -d @api/example_cardio.json
"""
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import predict  # noqa: E402

app = FastAPI(title="Cardiovascular Risk Suite", version="2.0", description="Learning project - not medical advice.")


class Heart(BaseModel):
    Age: float = Field(ge=18, le=100)
    Sex: Literal["M", "F"]
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"]
    RestingBP: float | None = Field(default=None, gt=0, lt=300)
    Cholesterol: float | None = Field(default=None, gt=0, lt=1000)
    FastingBS: Literal[0, 1] | None = None
    MaxHR: float | None = Field(default=None, gt=30, lt=250)
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float | None = None
    ST_Slope: Literal["Up", "Flat", "Down"] | None = None


class Stroke(BaseModel):
    gender: Literal["Male", "Female"]
    age: float = Field(ge=0, le=110)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(gt=0, lt=400)
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]


class Cardio(BaseModel):
    age_years: float = Field(ge=18, le=100)
    sex: Literal["M", "F"]
    height: float = Field(ge=130, le=210)
    weight: float = Field(ge=35, le=200)
    ap_hi: float = Field(ge=70, le=250)
    ap_lo: float = Field(ge=40, le=200)
    cholesterol: Literal[1, 2, 3]
    gluc: Literal[1, 2, 3]
    smoke: Literal[0, 1]
    alco: Literal[0, 1]
    active: Literal[0, 1]


def _run(name, body):
    try:
        return predict.predict(name, body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/heart")
def predict_heart(body: Heart):
    return _run("heart", body)


@app.post("/predict/stroke")
def predict_stroke(body: Stroke):
    return _run("stroke", body)


@app.post("/predict/cardio")
def predict_cardio(body: Cardio):
    if body.ap_lo >= body.ap_hi:
        raise HTTPException(status_code=422, detail="ap_lo must be lower than ap_hi")
    return _run("cardio", body)
