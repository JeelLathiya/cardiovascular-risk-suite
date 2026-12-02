"""Flat CSV tables for the Power BI report (powerbi/data/), from the saved final models.

    python src/export_powerbi.py

Everything is recomputed with the same functions, split and seed as the notebooks, so the
numbers match it. powerbi/check_values.md lists values the DAX measures should reproduce.

Privacy / licence: the patient table holds only the model's risk, the outcome, sex, age group
and the top SHAP reasons - no raw measurements from the Kaggle files.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data
import features
import models
import shap_utils
import stats_utils
import train

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "powerbi" / "data"
NAMES = {"heart": "Heart disease", "stroke": "Stroke", "cardio": "CVD"}
PREFIX = {"heart": "H", "stroke": "S", "cardio": "C"}
CAT_FEATURES = {
    "heart": ["Sex", "ChestPainType", "FastingBS", "ExerciseAngina", "ST_Slope", "age_group", "bp_category", "chol_category"],
    "stroke": ["gender", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", "smoking_status",
               "age_group", "glucose_category"],
    "cardio": ["sex", "cholesterol", "gluc", "smoke", "alco", "active", "age_group", "bp_category", "bmi_category"],
}


def category(p, thr):
    return np.where(p >= thr["rule-in"], "high", np.where(p >= thr["screening"], "medium", "low"))


def export(name):
    t0 = time.time()
    b = joblib.load(ROOT / "models" / f"{name}_final.joblib")
    tr, te = train.split(name)
    cols = features.model_columns(name)
    X_tr, y_tr = tr[cols], tr[data.TARGET[name]]
    X_te, y_te = te[cols], te[data.TARGET[name]].values
    p = b["pipeline"].predict_proba(X_te)[:, 1]
    thr = b["thresholds"]
    g = features.sex_and_age(te, name)
    ids = [f"{PREFIX[name]}{i:05d}" for i in range(1, len(te) + 1)]

    patients = pd.DataFrame({"dataset": name, "patient_id": ids, "risk": p.round(5), "had_disease": y_te,
                             "sex": g["sex"].values, "age_group": g["age_group"].values, "category": category(p, thr)})

    phi, _ = shap_utils.explain(models.inner_pipeline(b["pipeline"]), X_te, mean=b["bg_mean"])
    phi = shap_utils.group_by_feature(phi, name)
    phi.index = ids
    reasons = []
    for pid, row in phi.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index)[:5]
        for k, (f, v) in enumerate(top.items(), start=1):
            reasons.append({"patient_id": pid, "rank": k, "feature": features.LABELS.get(f, f), "shap": round(float(v), 4)})
    shap_imp = pd.DataFrame({"dataset": name, "feature": [features.LABELS.get(c, c) for c in phi.columns],
                             "mean_abs_shap": phi.abs().mean().round(4).values})

    metrics = []
    for m, f in [("ROC-AUC", roc_auc_score), ("PR-AUC", average_precision_score), ("Brier score", brier_score_loss)]:
        lo, hi = stats_utils.bootstrap_ci(y_te, p, f)
        metrics.append({"dataset": name, "metric": m, "value": round(f(y_te, p), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    s = stats_utils.scores(y_te, p)
    metrics.append({"dataset": name, "metric": "Calibration slope", "value": round(s["calib_slope"], 3), "ci_low": None, "ci_high": None})
    metrics.append({"dataset": name, "metric": "ECE", "value": round(s["ece"], 4), "ci_low": None, "ci_high": None})

    rel = stats_utils.reliability_table(y_te, p, 8 if name == "heart" else 10)
    calib = pd.DataFrame({"dataset": name, "bin": range(1, len(rel) + 1), "predicted": rel["mean_pred"].round(4),
                          "observed": rel["observed"].round(4), "ci_low": rel["lo"].round(4), "ci_high": rel["hi"].round(4),
                          "patients": rel["n"]})

    ts = np.round(np.arange(0.01, 0.81, 0.01), 2)
    dca = pd.DataFrame({"dataset": name, "threshold_pct": (ts * 100).round().astype(int),
                        "model": stats_utils.net_benefit(y_te, p, ts).round(5),
                        "treat_all": stats_utils.net_benefit_all(y_te, ts).round(5)})

    folds = models.cross_validate(models.get_pipelines(name), X_tr, y_tr, models.cv_splitter(name))
    cv = folds.groupby("model")[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"])
    cv.columns = [f"{a}_{b}" for a, b in cv.columns]
    cv = cv.round(4).reset_index()
    cv["model"] = cv["model"].map(models.MODEL_NAMES)
    cv.insert(0, "dataset", name)

    full = features.add_features(data.load(name), name)
    rates = []
    for k, c in enumerate(CAT_FEATURES[name], start=1):
        rt = stats_utils.rate_table(full, c, data.TARGET[name])
        for grp, r in rt.iterrows():
            rates.append({"dataset": name, "feature": features.LABELS.get(c, c), "feature_order": k,
                          "group": f"{grp:g}" if isinstance(grp, (float, np.floating)) else str(grp),
                          "patients": int(r["n"]), "disease_rate": round(r["rate"], 4),
                          "ci_low": round(r["ci_low"], 4), "ci_high": round(r["ci_high"], 4)})

    perf = json.loads((ROOT / "reports" / "dashboard_results.json").read_text())[name]
    fair = []
    for by, rows in perf["fairness"].items():
        for r in rows:
            fair.append({"dataset": name, "by": "Sex" if by == "sex" else "Age group", "group": r["group"], "patients": r["n"],
                         "cases": r["cases"], "observed_rate": round(r["observed_rate"], 4),
                         "mean_predicted": round(r["mean_predicted"], 4), "roc_auc": round(r["roc_auc"], 4) if r["roc_auc"] else None,
                         "recall": round(r["recall"], 4), "precision": round(r["precision"], 4) if r["precision"] is not None else None,
                         "false_positive_rate": round(r["fpr"], 4), "source": perf["fairness_source"]})

    ds = {"dataset": name, "name": NAMES[name], "model": models.MODEL_NAMES[b["model"]],
          "calibration": {"none": "not needed", "sigmoid": "Platt (sigmoid)", "isotonic": "isotonic"}[b["calibration"]],
          "train_patients": len(tr), "test_patients": len(te), "prevalence": round(full[data.TARGET[name]].mean(), 4),
          "screening_threshold": round(thr["screening"], 4), "rule_in_threshold": round(thr["rule-in"], 4),
          "order": list(NAMES).index(name) + 1}
    print(f"{name}: {len(patients):,} patients, {len(reasons):,} reasons in {time.time() - t0:.0f}s")
    return {"datasets": [ds], "patients": patients, "reasons": pd.DataFrame(reasons), "shap_importance": shap_imp,
            "test_metrics": pd.DataFrame(metrics), "calibration": calib, "decision_curve": dca, "cv_results": cv,
            "disease_rates": pd.DataFrame(rates), "fairness": pd.DataFrame(fair)}


def check_values(tables):
    """Numbers the report must show - computed here in Python, to compare with the DAX."""
    p = tables["patients"]
    ds = tables["datasets"].set_index("dataset")
    lines = ["# Values the Power BI report should show", "",
             "Computed in Python by `src/export_powerbi.py` from the same CSV files. Use them to check the DAX measures.", "",
             "| Dataset | Test patients | Prevalence (test) | Screening threshold | Flagged | Recall | Specificity | Precision | Missed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, g in p.groupby("dataset", sort=False):
        t = ds.loc[name, "screening_threshold"]
        flag = g["risk"] >= t
        y = g["had_disease"] == 1
        lines.append(f"| {NAMES[name]} | {len(g):,} | {y.mean():.1%} | {t:.1%} | {flag.mean():.1%} | {(flag & y).sum() / y.sum():.1%} | "
                     f"{(~flag & ~y).sum() / (~y).sum():.1%} | {(flag & y).sum() / flag.sum():.1%} | {(~flag & y).sum():,} |")
    lines += ["", "Risk categories (test patients):", "", "| Dataset | low | medium | high |", "|---|---|---|---|"]
    for name, g in p.groupby("dataset", sort=False):
        c = g["category"].value_counts()
        lines.append(f"| {NAMES[name]} | {c.get('low', 0):,} | {c.get('medium', 0):,} | {c.get('high', 0):,} |")
    (ROOT / "powerbi" / "check_values.md").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [export(n) for n in NAMES]
    tables = {}
    for key in parts[0]:
        tables[key] = pd.concat([pd.DataFrame(pt[key]) for pt in parts], ignore_index=True)
        tables[key].to_csv(OUT / f"{key}.csv", index=False)
    check_values(tables)
    print("wrote", ", ".join(f"{k} ({len(v):,})" for k, v in tables.items()))


if __name__ == "__main__":
    main()
