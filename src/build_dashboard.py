"""Export the final pipelines to JSON and fill dashboard/template.html -> docs/index.html.

The page scores patients in the browser (no server): imputation, scaling, one-hot, the model
(logistic regression coefficients or trees), the calibrator and TreeSHAP are all re-done in plain
JavaScript. tests/test_basic.py runs that JavaScript in node and compares it with sklearn.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data
import features
import models
import shap_utils
import train

ROOT = Path(__file__).resolve().parents[1]


def export_prep(prep):
    num_pipe, num_cols = prep.named_transformers_["num"], prep.transformers_[0][2]
    cat_pipe, cat_cols = prep.named_transformers_["cat"], prep.transformers_[1][2]
    imp, sc = num_pipe.steps[0][1], num_pipe.steps[1][1]
    cimp, ohe = cat_pipe.steps[0][1], cat_pipe.steps[1][1]
    cats = []
    for i, c in enumerate(cat_cols):
        levels = [str(v) for v in ohe.categories_[i]]
        drop = None if ohe.drop_idx_ is None or ohe.drop_idx_[i] is None else int(ohe.drop_idx_[i])
        cats.append({"name": c, "fill": str(cimp.statistics_[i]), "levels": levels, "drop": drop})
    return {"num": list(num_cols), "median": imp.statistics_.tolist(), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "cat": cats, "out_names": list(prep.get_feature_names_out())}


def export_model(name):
    b = joblib.load(ROOT / "models" / f"{name}_final.joblib")
    pipe = models.inner_pipeline(b["pipeline"])
    prep, est = shap_utils.split_pipeline(pipe)
    out = {"name": name, "inputs": features.model_columns(name), "prep": export_prep(prep),
           "thresholds": b["thresholds"], "labels": {c: features.LABELS.get(c, c) for c in features.model_columns(name)}}
    if isinstance(est, LogisticRegression):
        out["kind"] = "logreg"
        out["coef"] = est.coef_[0].tolist()
        out["intercept"] = float(est.intercept_[0])
        out["bg_mean"] = list(map(float, b["bg_mean"]))
    else:
        trees, const, scale = shap_utils.model_trees(est)
        out["kind"] = "trees"
        out["const"], out["scale"] = const, scale
        # sklearn's own trees compare in float32, the histogram model in float64
        out["f32"] = not isinstance(est, HistGradientBoostingClassifier)
        # the RandomForest outputs a probability, the boosted models log-odds
        out["output"] = "proba" if scale != 1.0 else "logit"
        out["trees"] = [{"f": t["feature"].tolist(), "t": t["threshold"].tolist(), "l": t["left"].tolist(),
                         "r": t["right"].tolist(), "m": t["missing_left"].astype(int).tolist(),
                         "leaf": t["leaf"].astype(int).tolist(), "v": [round(float(v), 10) for v in t["value"]],
                         "c": t["count"].tolist()} for t in trees]
    fitted = b["pipeline"]
    if isinstance(fitted, CalibratedClassifierCV):
        cal = fitted.calibrated_classifiers_[0].calibrators[0]
        if hasattr(cal, "a_"):
            out["calibration"] = {"method": "sigmoid", "a": float(cal.a_), "b": float(cal.b_)}
        else:
            out["calibration"] = {"method": "isotonic", "x": cal.X_thresholds_.tolist(), "y": cal.y_thresholds_.tolist()}
    else:
        out["calibration"] = {"method": "none"}
    return out


def export_crowd(name):
    """Every test patient's risk and outcome (no measurements), for the frame 3 chart.

    The page counts flagged / caught / missed patients for any threshold from these, so they are
    the whole test set. 7 decimals: with 4, CVD patients right at the threshold were counted wrong.
    """
    b = joblib.load(ROOT / "models" / f"{name}_final.joblib")
    _, te = train.split(name)
    p = b["pipeline"].predict_proba(te[features.model_columns(name)])[:, 1]
    y = te[data.TARGET[name]].to_numpy().astype(int)
    return {"p": [round(float(v), 7) for v in p], "y": y.tolist()}


def export_eda(name):
    """Row counts and missing values per column after cleaning (placeholder zeros are already NaN here)."""
    raw = getattr(data, f"read_{name}_raw")()
    df, _ = getattr(data, f"clean_{name}")(raw)
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    return {"rows_raw": int(len(raw)), "rows": int(len(df)), "cols": int(df.shape[1]),
            "missing": [[col, int(v)] for col, v in miss.items()],
            "cases": int(df[data.TARGET[name]].sum()), "prevalence": round(float(df[data.TARGET[name]].mean()), 4)}


def export_rates(name):
    t = pd.read_csv(ROOT / "powerbi" / "data" / "disease_rates.csv")
    t = t[t["dataset"] == name].sort_values(["feature_order", "group"])
    return [{"feature": r.feature, "group": str(r.group), "patients": int(r.patients), "rate": float(r.disease_rate),
             "lo": float(r.ci_low), "hi": float(r.ci_high)} for r in t.itertuples()]


def export_cv(name):
    t = pd.read_csv(ROOT / "powerbi" / "data" / "cv_results.csv")
    t = t[t["dataset"] == name].sort_values("brier_mean")
    return [{"model": r.model, "roc_auc": float(r.roc_auc_mean), "pr_auc": float(r.pr_auc_mean),
             "brier": float(r.brier_mean)} for r in t.itertuples()]


def export_shap(name):
    t = pd.read_csv(ROOT / "powerbi" / "data" / "shap_importance.csv")
    t = t[t["dataset"] == name].sort_values("mean_abs_shap", ascending=False)
    return [[r.feature, float(r.mean_abs_shap)] for r in t.itertuples()]


def count_tests():
    # test count shown on the page; falls back to counting test functions if pytest is missing
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")],
                             capture_output=True, text=True, timeout=120, cwd=ROOT).stdout
        n = sum(1 for line in out.splitlines() if "::" in line)
        if n:
            return n
    except (OSError, subprocess.SubprocessError):
        pass
    return (ROOT / "tests" / "test_basic.py").read_text(encoding="utf-8").count("\ndef test_")


def build():
    perf = json.loads((ROOT / "reports" / "dashboard_results.json").read_text())
    payload = {n: {"model": export_model(n), "perf": perf[n], "crowd": export_crowd(n), "eda": export_eda(n),
                   "rates": export_rates(n), "cv": export_cv(n),
                   "shap": export_shap(n)} for n in ["heart", "stroke", "cardio"]}
    blob = json.dumps(payload, separators=(",", ":"))
    meta = json.dumps({"tests": count_tests()})
    html = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    html = html.replace("/*__META__*/null", meta)
    (ROOT / "docs").mkdir(exist_ok=True)
    # the page shows the Power BI overview; GitHub Pages only serves docs/, so it gets a copy
    shot = ROOT / "powerbi" / "screenshots" / "01_overview.jpg"
    if shot.exists():
        shutil.copyfile(shot, ROOT / "docs" / "powerbi_overview.jpg")
    (ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
    print(f"docs/index.html written ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    build()
