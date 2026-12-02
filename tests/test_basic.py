import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data
import features
import models
import shap_utils
import stats_utils

HAS_STROKE = (data.RAW / "stroke" / "healthcare-dataset-stroke-data.csv").exists()
HAS_CARDIO = (data.RAW / "cardio" / "cardio_train.csv").exists()
HAS_MODELS = all((ROOT / "models" / f"{n}_final.joblib").exists() for n in ["heart", "stroke", "cardio"])


# ---------- data ----------

def test_heart_cleaning():
    raw = data.read_heart_raw()
    df, log = data.clean_heart(raw)
    assert len(raw) == 920 and len(df) == 918 and log["duplicates"] == 2
    assert log["chol_zero"] == 172
    assert (df["Cholesterol"].dropna() > 0).all() and (df["RestingBP"].dropna() > 0).all()
    assert df.loc[df["site"] == "switzerland", "Cholesterol"].isna().all()
    assert set(df["Sex"]) == {"M", "F"} and set(df["HeartDisease"]) == {0, 1}


@pytest.mark.skipif(not HAS_STROKE, reason="stroke csv not downloaded")
def test_stroke_cleaning():
    df, log = data.clean_stroke(data.read_stroke_raw())
    assert len(df) == 5109 and log["gender_other"] == 1 and log["bmi_missing"] == 201
    assert "Other" not in set(df["gender"])


@pytest.mark.skipif(not HAS_CARDIO, reason="cardio csv not downloaded")
def test_cardio_cleaning():
    df, log = data.clean_cardio(data.read_cardio_raw())
    assert log["duplicates"] == 24 and log["removed_rules"] == 1434 and len(df) == 68542
    assert df["ap_hi"].between(70, 250).all() and (df["ap_lo"] < df["ap_hi"]).all()
    assert df["age_years"].between(29, 66).all() and set(df["sex"]) == {"M", "F"}


# ---------- features ----------

def test_bp_categories_follow_acc_aha():
    sys_bp = pd.Series([119, 120, 129, 130, 125, 140, 110, np.nan])
    dia_bp = pd.Series([79, 79, 79, 79, 85, 70, 95, 80])
    got = features.bp_category(sys_bp, dia_bp).tolist()
    assert got == ["Normal", "Elevated", "Elevated", "Stage 1", "Stage 1", "Stage 2", "Stage 2", "Missing"]


def test_bmi_categories():
    bmi = pd.Series([18.4, 18.5, 24.9, 25.0, 30.0, np.nan, 22.0])
    age = pd.Series([30, 30, 30, 30, 30, 30, 10])
    assert features.bmi_category(bmi, age).tolist() == ["Underweight", "Normal", "Normal", "Overweight", "Obese",
                                                        "Missing", "Child (<18)"]


def test_engineered_cardio_formulas():
    row = pd.DataFrame([{"age_years": 50, "sex": "M", "height": 180, "weight": 81, "ap_hi": 140, "ap_lo": 90,
                         "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1}])
    f = features.add_features(row, "cardio").iloc[0]
    assert f["bmi"] == pytest.approx(25.0)
    assert f["pulse_pressure"] == 50 and f["map"] == pytest.approx(320 / 3)
    assert f["bp_category"] == "Stage 2"


def test_model_columns_have_no_target_or_site():
    for n in ["heart", "stroke", "cardio"]:
        cols = features.model_columns(n)
        assert data.TARGET[n] not in cols and "site" not in cols and "bmi_category" not in cols
    assert "bmi" not in features.model_columns("stroke")
    assert "RestingECG" not in features.model_columns("heart")


# ---------- statistics ----------

def test_wilson_ci_known_value():
    lo, hi = stats_utils.wilson_ci(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-3) and hi == pytest.approx(0.1744, abs=1e-3)


def test_cramers_v_extremes():
    t = pd.crosstab(pd.Series([0, 0, 1, 1] * 25), pd.Series([0, 0, 1, 1] * 25))
    assert stats_utils.cramers_v(t) == pytest.approx(1.0)


def test_bh_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    adj = stats_utils.bh(p)
    # by hand: sorted p * m / rank, then cumulative min from the top
    order = np.argsort(p)
    raw = p[order] * len(p) / np.arange(1, len(p) + 1)
    expected = np.minimum.accumulate(raw[::-1])[::-1]
    np.testing.assert_allclose(adj[order], np.minimum(expected, 1))


def test_thresholds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.3 * y + 0.7 * rng.random(2000), 0, 1)
    t = stats_utils.threshold_for_recall(y, p, 0.8)
    assert ((p >= t)[y == 1]).mean() >= 0.8
    t2 = stats_utils.threshold_for_specificity(y, p, 0.9)
    assert ((p < t2)[y == 0]).mean() >= 0.9


def test_net_benefit_formula():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    # at t = 0.5: TP = 1, FP = 1 -> 1/5 - 1/5 * 1 = 0
    assert stats_utils.net_benefit(y, p, [0.5])[0] == pytest.approx(0.0)
    assert stats_utils.net_benefit_all(y, [0.5])[0] == pytest.approx(0.4 - 0.6)


def test_odds_ratios_recover_true_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 2))
    p = 1 / (1 + np.exp(-(0.5 + 0.8 * X[:, 0] - 0.4 * X[:, 1])))
    y = (rng.random(20000) < p).astype(int)
    o = stats_utils.odds_ratios(X, y, names=["a", "b"])
    assert o.loc["a", "coef"] == pytest.approx(0.8, abs=0.05) and o.loc["b", "coef"] == pytest.approx(-0.4, abs=0.05)
    # true value within 3 standard errors (a 95% CI misses 1 time in 20 by design)
    assert abs(o.loc["a", "coef"] - 0.8) < 3 * o.loc["a", "se"]
    assert o.loc["a", "ci_low"] < o.loc["a", "odds_ratio"] < o.loc["a", "ci_high"]


def test_calibration_slope_of_true_probs():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    slope, inter = stats_utils.calib_slope_intercept(y, p)
    assert slope == pytest.approx(1, abs=0.08) and inter == pytest.approx(0, abs=0.08)


def test_corrected_ttest_is_more_conservative():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0.80, 0.02, 15), rng.normal(0.79, 0.02, 15)
    _, _, p_corr = models.corrected_ttest(a, b, 800, 200, 15)
    p_plain = stats.ttest_rel(a, b).pvalue
    assert p_corr > p_plain


# ---------- SMOTE ----------

def test_smote_balances_and_stays_inside_minority_range():
    rng = np.random.default_rng(4)
    X = np.r_[rng.normal(0, 1, (200, 3)), rng.normal(3, 0.5, (20, 3))]
    y = np.r_[np.zeros(200), np.ones(20)].astype(int)
    Xs, ys = models.smote(X, y)
    assert (ys == 1).sum() == (ys == 0).sum() == 200
    new = Xs[len(X):]
    mino = X[y == 1]
    assert (new >= mino.min(axis=0) - 1e-9).all() and (new <= mino.max(axis=0) + 1e-9).all()


def test_smote_pipeline_only_resamples_training_data():
    df = features.add_features(data.load("heart"), "heart")
    X, y = df[features.model_columns("heart")], df["HeartDisease"]
    sp = models.SmotePipeline(models.make_preprocessor("heart"), models.base_estimators("heart")["logreg"]).fit(X, y)
    # the preprocessor is fitted on the real rows (same medians as without SMOTE)
    plain = models.make_preprocessor("heart").fit(X)
    np.testing.assert_allclose(sp.prep_.named_transformers_["num"].steps[0][1].statistics_,
                               plain.named_transformers_["num"].steps[0][1].statistics_)
    assert sp.predict_proba(X).shape == (len(X), 2)


# ---------- calibration helper ----------

def test_fast_calibration_compare_equals_sklearn():
    df = features.add_features(data.load("heart"), "heart")
    X, y = df[features.model_columns("heart")], df["HeartDisease"]
    pipe = models.get_pipelines("heart")["logreg"]
    fast = models.oof_calibration_compare(pipe, X, y)
    for meth in ["sigmoid", "isotonic"]:
        ref = models.oof_predictions(models.calibrated(pipe, meth), X, y)
        np.testing.assert_allclose(fast[meth], ref, atol=1e-12)


# ---------- SHAP ----------

def _brute_force(trees, x, M):
    def ev(t, S, j=0):
        if t["leaf"][j]:
            return t["value"][j]
        f = t["feature"][j]
        if f in S:
            v = x[f]
            left = t["missing_left"][j] if np.isnan(v) else v <= t["threshold"][j]
            return ev(t, S, t["left"][j] if left else t["right"][j])
        l, r = t["left"][j], t["right"][j]
        return (t["count"][l] * ev(t, S, l) + t["count"][r] * ev(t, S, r)) / t["count"][j]

    phi = np.zeros(M)
    for i in range(M):
        others = [k for k in range(M) if k != i]
        for s in range(M):
            for S in itertools.combinations(others, s):
                w = math.factorial(s) * math.factorial(M - s - 1) / math.factorial(M)
                phi[i] += w * sum(ev(t, set(S) | {i}) - ev(t, set(S)) for t in trees)
    return phi


def test_treeshap_matches_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    X[rng.random((300, 4)) < 0.1] = np.nan
    y = ((np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2])) > 0).astype(int)
    m = HistGradientBoostingClassifier(max_iter=15, max_leaf_nodes=6, random_state=0).fit(X, y)
    phi, base = shap_utils.tree_shap(m, X[:3])
    trees = shap_utils.model_trees(m)[0]
    for r in range(3):
        np.testing.assert_allclose(phi[r], _brute_force(trees, X[r], 4), atol=1e-9)
    np.testing.assert_allclose(base + phi.sum(axis=1), m.decision_function(X[:3]), atol=1e-9)


@pytest.mark.parametrize("key", ["logreg", "random_forest", "gradient_boosting", "hist_gb"])
def test_shap_adds_up_for_every_model(key):
    df = features.add_features(data.load("heart"), "heart")
    X, y = df[features.model_columns("heart")], df["HeartDisease"]
    pipe = models.get_pipelines("heart")[key]
    if key == "random_forest":
        pipe.set_params(model__n_estimators=20)
    pipe.fit(X, y)
    phi, base = shap_utils.explain(pipe, X.iloc[:30], background=X)
    prep, est = shap_utils.split_pipeline(pipe)
    Xt = prep.transform(X.iloc[:30])
    raw = est.predict_proba(Xt)[:, 1] if key == "random_forest" else est.decision_function(Xt)
    np.testing.assert_allclose(base + phi.sum(axis=1).values, raw, atol=1e-6)
    grouped = shap_utils.group_by_feature(phi, "heart")
    np.testing.assert_allclose(grouped.sum(axis=1).values, phi.sum(axis=1).values)


# ---------- saved models, app ----------

@pytest.mark.skipif(not HAS_MODELS, reason="run the notebook or src/train.py first")
def test_predict_gives_risk_category_and_top3():
    import predict
    out = predict.predict("heart", {"Age": 63, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 145, "Cholesterol": 233,
                                    "FastingBS": 1, "MaxHR": 120, "ExerciseAngina": "Y", "Oldpeak": 2.3, "ST_Slope": "Flat"})
    assert 0 < out["risk"] < 1 and out["category"] in {"low", "medium", "high"}
    assert len(out["top_factors"]) == 3
    with pytest.raises(ValueError):
        predict.predict("heart", {"Age": 63})


@pytest.mark.skipif(not HAS_MODELS, reason="run the notebook first")
def test_train_script_reproduces_heart_model():
    import joblib
    import train
    cfg = json.loads((ROOT / "models" / "final_config.json").read_text())["heart"]
    bundle = train.fit_final("heart", cfg)
    saved = joblib.load(ROOT / "models" / "heart_final.joblib")
    X = features.add_features(data.load("heart"), "heart")[features.model_columns("heart")]
    np.testing.assert_allclose(bundle["pipeline"].predict_proba(X), saved["pipeline"].predict_proba(X), atol=1e-10)
    for k in cfg["thresholds"]:
        assert bundle["thresholds"][k] == pytest.approx(cfg["thresholds"][k])
    np.testing.assert_allclose(bundle["bg_mean"], saved["bg_mean"])
    # no patient rows inside the saved bundle
    assert not any(isinstance(v, pd.DataFrame) for v in saved.values())


@pytest.mark.skipif(not (HAS_MODELS and HAS_STROKE and HAS_CARDIO and shutil.which("node")
                         and (ROOT / "docs" / "index.html").exists()), reason="needs node, data and docs/index.html")
def test_web_page_matches_sklearn(tmp_path):
    """Run the page's own JavaScript in node on real rows and compare risks and SHAP sums with sklearn."""
    import joblib
    rows = {}
    for name in ["heart", "stroke", "cardio"]:
        df = features.add_features(data.load(name), name)
        X = df[features.model_columns(name)].sample(25, random_state=0)
        b = joblib.load(ROOT / "models" / f"{name}_final.joblib")
        p = b["pipeline"].predict_proba(X)[:, 1]
        phi, _ = shap_utils.explain(models.inner_pipeline(b["pipeline"]), X, mean=b["bg_mean"])
        recs = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
                for r in X.astype(object).to_dict("records")]
        rows[name] = {"X": recs, "p": p.tolist(), "phi_sum": phi.sum(axis=1).tolist()}
    (tmp_path / "rows.json").write_text(json.dumps(rows, default=float))
    js = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const code = html.split('<script>')[1].split('</script>')[0].replace(/\ninit\(\);\s*$/, '');
eval(code + '\nglobalThis.score = score;');
const rows = JSON.parse(fs.readFileSync(process.argv[3]));
const out = {};
for (const n in rows) {
  let dp = 0, ds = 0;
  rows[n].X.forEach((x, i) => {
    const s = score(n, x);
    dp = Math.max(dp, Math.abs(s.risk - rows[n].p[i]));
    ds = Math.max(ds, Math.abs(s.reasons.reduce((a, r) => a + r.v, 0) - rows[n].phi_sum[i]));
  });
  out[n] = [dp, ds];
}
console.log(JSON.stringify(out));
"""
    (tmp_path / "check.js").write_text(js)
    res = subprocess.run(["node", str(tmp_path / "check.js"), str(ROOT / "docs" / "index.html"), str(tmp_path / "rows.json")],
                         capture_output=True, text=True, check=True)
    for name, (dp, ds) in json.loads(res.stdout).items():
        assert dp < 1e-6, (name, "risk", dp)
        assert ds < 1e-6, (name, "shap", ds)


# ---------- project layout ----------

def test_config_seed_and_paths():
    import config
    assert config.SEED == 42 and models.SEED == 42
    assert config.DATA_DIR == config.ROOT / "data"
    assert config.MODELS_DIR == config.ROOT / "models"


NOTEBOOKS = ["01_data_collection", "02_heart_disease", "03_stroke", "04_cardiovascular_disease", "05_comparison"]


def test_notebook_steps():
    for name in NOTEBOOKS:
        nb_path = ROOT / "notebooks" / f"{name}.ipynb"
        assert nb_path.exists(), name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        md = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
        steps = [m.split("\n")[0] for m in md if m.startswith("## Step ")]
        # steps are numbered 1, 2, 3 ... without gaps
        assert [h.split(" - ")[0] for h in steps] == [f"## Step {i}" for i in range(1, len(steps) + 1)], name
        assert len(steps) >= 6, name
        text = " ".join(md).lower()
        assert not re.search(r"^#+ *level \d|beginner|lesson", text, re.M), name
        # every code cell was run and none of them failed
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert all(c.get("execution_count") for c in code), name
        assert not any(o.get("output_type") == "error" for c in code for o in c.get("outputs", [])), name
    assert not (ROOT / "notebooks" / "01_cardio_risk_analysis.ipynb").exists()


@pytest.mark.skipif(not (HAS_MODELS and HAS_STROKE and HAS_CARDIO), reason="needs data and models")
def test_page_data_extra():
    import build_dashboard
    build_dashboard.build()
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    d = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    assert [d[n]["eda"]["rows"] for n in ["heart", "stroke", "cardio"]] == [918, 5109, 68542]
    assert d["heart"]["eda"]["rows_raw"] == 920 and dict(d["heart"]["eda"]["missing"])["Cholesterol"] == 201
    asy = [r for r in d["heart"]["rates"] if r["feature"] == "Chest pain type" and r["group"] == "ASY"][0]
    assert asy["patients"] == 496 and asy["rate"] == 0.7903
    cv = {r["model"]: r for r in d["heart"]["cv"]}
    assert len(cv) == 5 and cv["Logistic regression"]["brier"] == 0.1382
    assert d["heart"]["eda"]["cases"] == 508 and d["stroke"]["eda"]["cases"] == 249
    assert dict(d["heart"]["shap"])["Age"] == 0.2929
    assert (ROOT / "docs" / "powerbi_overview.jpg").exists()
    meta = json.loads(re.search(r"const DATA_META = (\{.*?\});\n", html, re.S).group(1))
    assert meta["tests"] >= 28
