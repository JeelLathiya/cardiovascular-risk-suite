"""Rebuild the final models from models/final_config.json (written by notebook 05).

    python src/train.py            # all three
    python src/train.py stroke     # one

Notebooks 02-04 are where the choices are made (model, tuned parameters, calibration, thresholds);
this script only repeats the final fit with the same split and seed, so the app can be rebuilt
without running the notebooks.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data
import features
import models
import shap_utils
import stats_utils

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def split(name):
    df = features.add_features(data.load(name), name)
    t = data.TARGET[name]
    strat = df[t].astype(str) + ("_" + df["site"] if name == "heart" else "")
    return train_test_split(df, test_size=0.2, stratify=strat, random_state=models.SEED)


def build_pipeline(name, cfg):
    pipe = models.get_pipelines(name)[cfg["model"]]
    pipe.set_params(**{f"model__{k}": v for k, v in cfg["params"].items()})
    return pipe


def fit_final(name, cfg):
    """Fit the calibrated pipeline on the training split and recompute the thresholds."""
    tr, _ = split(name)
    X, y = tr[features.model_columns(name)], tr[data.TARGET[name]]
    pipe = build_pipeline(name, cfg)
    final = models.calibrated(pipe, cfg["calibration"]).fit(X, y)
    oof = models.oof_calibration_compare(pipe, X, y)[cfg["calibration"]]
    thresholds = {"screening": stats_utils.threshold_for_recall(y.values, oof, cfg["recall_target"]),
                  "balanced": stats_utils.youden_threshold(y.values, oof),
                  "rule-in": stats_utils.threshold_for_specificity(y.values, oof, cfg["rule_in_specificity"])}
    return {"pipeline": final, "model": cfg["model"], "calibration": cfg["calibration"], "thresholds": thresholds,
            "features": features.model_columns(name), "target": data.TARGET[name],
            "bg_mean": shap_utils.background_mean(models.inner_pipeline(final), X)}


def main(names):
    cfg_all = json.loads((MODELS / "final_config.json").read_text())
    for name in names:
        bundle = fit_final(name, cfg_all[name])
        for k, v in bundle["thresholds"].items():
            # same data, same seed -> must match what the notebooks found
            assert np.isclose(v, cfg_all[name]["thresholds"][k]), (name, k)
        joblib.dump(bundle, MODELS / f"{name}_final.joblib")
        print(f"{name}: {bundle['model']} + {bundle['calibration']}, thresholds {bundle['thresholds']}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["heart", "stroke", "cardio"])
