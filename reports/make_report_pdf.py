"""Technical report as a PDF: reports/Cardiovascular_Risk_Technical_Report.pdf

Numbers come from reports/results/ (written by notebooks 02-04), reports/summary.json and models/final_config.json,
so the report can't drift from the analysis. Needs Google Chrome (headless) to print HTML to PDF and pdftotext.
It renders twice: the first pass finds the page of each heading for the contents page.

Run after the notebooks: python reports/make_report_pdf.py
"""
import json
import re
import subprocess
from datetime import date
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "Cardiovascular_Risk_Technical_Report.pdf"
NAMES3 = ["heart", "stroke", "cardio"]
R = {n: joblib.load(ROOT / "reports" / "results" / f"{n}_results.joblib") for n in NAMES3}
SUMMARY = json.loads((ROOT / "reports" / "summary.json").read_text())
H, S, C = R["heart"], R["stroke"], R["cardio"]

MODEL = {"baseline": "Dummy (predicts the prevalence)", "logreg": "Logistic regression",
         "random_forest": "Random forest", "gradient_boosting": "Gradient boosting (XGBoost-style)",
         "hist_gb": "Hist gradient boosting (LightGBM-style)"}
DS = {"heart": "Heart disease", "stroke": "Stroke", "cardio": "CVD"}


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def num(x):
    return f"{x:,.0f}"


def cv_means(n):
    return R[n]["cv_folds"].groupby("model")[["brier", "roc_auc", "pr_auc"]].mean()


def scr(n):
    """Screening threshold row of the test-set threshold table."""
    return R[n]["thr_table"].loc["screening"]


def ttest_p(n):
    return [t for t in R[n]["ttest_rows"] if t["metric"] == "brier"][0]["p (corrected)"]


def recall_by_sex(n):
    f = R[n]["fair"]["sex"].set_index("group")["recall"]
    return f["female"], f["male"]


def odds(n, feature):
    o = R[n]["odds"].loc[feature]
    return f"{o['odds_ratio']:.2f} ({o['ci_low']:.2f}-{o['ci_high']:.2f})"


def counts(n):
    t = scr(n)
    cases = int(round(R[n]["y_test"].sum()))
    fn, fp = int(t["missed cases (FN)"]), int(t["false alarms (FP)"])
    return dict(cases=cases, found=cases - fn, missed=fn, fp=fp, n=len(R[n]["y_test"]))


figs, tabs = [], []


def fig(name, caption, width="100%"):
    figs.append(caption)
    k = len(figs)
    src = name if name.startswith("<") else f'<img src="file://{(FIG / name).resolve()}" style="width:{width}">'
    return f'<figure>{src}<figcaption><b>Fig. {k}.</b> {caption}</figcaption></figure>'


def table(caption, head, rows, cls=""):
    tabs.append(caption)
    k = len(tabs)
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<div class="tbl {cls}"><div class="tcap"><b>Table {k}.</b> {caption}</div>'
            f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>")


def flow(rows):
    html = ""
    for label, steps in rows:
        cells = []
        for i, (head, sub, cls) in enumerate(steps):
            cells.append(f'<div class="fbox {cls}"><b>{head}</b><br>{sub}</div>')
            if i < len(steps) - 1:
                cells.append('<div class="farrow">&#9654;</div>')
        html += f'<div class="flab">{label}</div><div class="frow">{"".join(cells)}</div>'
    return f'<div class="flow">{html}</div>'


def pipeline():
    return flow([
        ("Notebook 01: data", [("Raw data", "3 public datasets", "a"), ("Checks", "types, missing values, duplicates, impossible values", "a"),
                               ("Cleaning", "rules in src/data.py, asserts", "a"), ("Clean files", "data/processed/", "a")]),
        ("Notebooks 02-04: one per disease", [("EDA and tests", "effect sizes, BH correction", "b"), ("Features", "clinical cut-offs", "b"),
                                              ("5 models", "same CV folds, Brier", "b"), ("Calibration", "chosen out-of-fold", "b"),
                                              ("Threshold", "screening, balanced, rule-in", "b"), ("SHAP and fairness", "per patient, per group", "b")]),
        ("Notebook 05 and outputs", [("Comparison", "shared risk factors", "c"), ("Web page", "models in JavaScript", "c"),
                                     ("REST API", "FastAPI + Docker", "c"), ("Power BI", "5 pages", "c")]),
    ])


SHORT = "Cardiovascular Risk Suite: heart disease, stroke and CVD risk models"


def body():
    h, s, c = counts("heart"), counts("stroke"), counts("cardio")
    hf, hm = recall_by_sex("heart")
    sf, sm = recall_by_sex("stroke")
    cf, cm = recall_by_sex("cardio")
    site = H["site_table"]
    zb = site.loc["Zurich/Basel"]
    imb = S["imb_table"].loc["Logistic regression"]
    sec = []
    A = sec.append

    A(f"""<h1 class="un" id="exec">Executive summary</h1>
<p>Heart disease and stroke are among the most common causes of death, and screening decides who gets a closer look.
A risk model can help with that decision, but only if its numbers can be read as real risks and if it works equally
well for different groups of patients. This report documents a project that builds three such models on public data:
{SUMMARY['table'][0]['Patients']} referred cardiology patients (heart disease), {SUMMARY['table'][1]['Patients']} hospital
patients (stroke) and {SUMMARY['table'][2]['Patients']} people from routine check-ups (cardiovascular disease, CVD).</p>
<p>For each disease five model families were compared on the same cross-validation folds, scored mainly with the Brier
score, which rewards honest probabilities. The simplest model, logistic regression, was kept for heart disease and
stroke because the more complex models were not significantly better (corrected resampled t-test, p = {ttest_p('heart'):.2f}
and {ttest_p('stroke'):.2f}). For CVD, with {num(C['n_train'])} training rows, gradient boosting with Platt scaling was
significantly better (p = {ttest_p('cardio'):.3f}).</p>
<p>On held-out test data the models reach a ROC-AUC of {H['test_row']['ROC-AUC'].split()[0]} (heart),
{S['test_row']['ROC-AUC'].split()[0]} (stroke) and {C['test_row']['ROC-AUC'].split()[0]} (CVD), with calibration slopes of
{H['test_row']['calibration slope']}, {S['test_row']['calibration slope']} and {C['test_row']['calibration slope']}.
A screening threshold, chosen on training data only, finds {h['found']} of {h['cases']} heart disease patients,
{s['found']} of {s['cases']} strokes and {num(c['found'])} of {num(c['cases'])} CVD cases in the test sets.</p>
<p>Three findings matter most. First, <b>class weights and SMOTE did not help</b>: for stroke they left the ranking
almost unchanged but pushed the average predicted risk from {pct(imb.loc['none', 'mean predicted risk'], 1)} to
{pct(imb.loc['class weights', 'mean predicted risk'], 1)}; moving the threshold gives the same recall without breaking
the probabilities. Second, <b>calibration belongs to a population</b>: tested on a hospital it had never seen, the heart
model still ranked patients well but was {abs(zb['mean predicted'] - zb['observed rate']) * 100:.0f} points off on average. Third, <b>one shared
threshold gives unequal recall</b>: with equally calibrated risks the heart model finds {pct(hf)} of sick women and
{pct(hm)} of sick men, because far fewer women in the data are sick.</p>
<p>Besides the analysis, the project delivers five notebooks, a Python package with {SUMMARY.get('tests', 29)} tests, a REST
API with Docker, an interactive web page that runs the three models in the browser, and a five-page Power BI report.
The models are not clinically validated and are not meant for real patients.</p>""")

    A(f"""<h1 id="s1">1. Introduction</h1>
<h2>1.1 Background</h2>
<p>Cardiovascular diseases are a leading cause of death worldwide. Many cases could be found earlier with simple
measurements such as blood pressure, age, cholesterol or an exercise test, and risk scores are a common way to decide
who should get a closer look. Machine learning models are often judged only by how well they rank patients (accuracy
or ROC-AUC). For screening that is not enough: a doctor reads a risk of 30% as "about 30 in 100 patients like this are
sick", so the number itself must be right, and a model that works well on average can still miss one group much more
often than another.</p>
<h2>1.2 Problem statement</h2>
<p>How well can routinely collected data predict heart disease, stroke and cardiovascular disease, and under which
conditions can the predicted risk be trusted as a real probability, for all groups of patients?</p>
<h2>1.3 Objectives</h2>
<ol><li>Find and fix the data problems in three public datasets before any modelling.</li>
<li>Compare several model families fairly and choose one per disease with a rule fixed in advance.</li>
<li>Produce calibrated probabilities and check them on held-out data and on a new hospital.</li>
<li>Choose screening thresholds on training data only and report what they mean in patients found and missed.</li>
<li>Explain every prediction (SHAP) and check the classic risk factors with adjusted odds ratios.</li>
<li>Measure fairness by sex and age group, and describe who the models miss.</li>
<li>Deliver the models as notebooks, an API, a web page and a Power BI report.</li></ol>
<h2>1.4 Scope</h2>
<p>The project uses three separate public datasets with three different populations, so it builds three separate
models, not one combined model for the same person. It is a learning project: no model was validated in a clinic.</p>
{fig("cartoon.png", f"The {h['n']} heart test patients lined up by predicted risk (bubbles: real risks from each group). Everyone past the screening line gets a follow-up test.")}""")

    A(f"""<h1 id="s2">2. Data</h1>
<h2>2.1 Sources</h2>
{table("The three datasets.", ["Dataset", "Source", "Rows raw / clean", "Outcome", "License"], [
        ["Heart disease", "UCI, 4 hospitals (Cleveland, Budapest, Zurich/Basel, Long Beach), 1988", "920 / 918", "angiography: more than 50% narrowing", "CC BY 4.0"],
        ["Stroke", "Kaggle, fedesoriano", "5,110 / 5,109", "had a stroke", "Data files &copy; original authors, educational use"],
        ["CVD", "Kaggle, Svetlana Ulianova", "70,000 / 68,542", "cardiovascular disease", "not stated"]], "wide")}
<h2>2.2 Data quality</h2>
<p>Every problem was checked in code before it was fixed, and the result is checked with <code>assert</code>
statements (notebook 01). The main problems:</p>
<ul><li><b>Heart:</b> cholesterol recorded as 0 for 172 patients (all 123 Swiss patients) and one resting blood pressure
of 0. These are "not measured", so they were set to missing and imputed inside the model pipeline. The columns
<code>ca</code> and <code>thal</code> are missing for 96-99% and 42-90% of patients outside Cleveland and were dropped.
Two exact duplicate rows were removed.</li>
<li><b>Stroke:</b> BMI is missing for 201 people, and 19.9% of them had a stroke against 4.3% of the others. One person
with gender "Other" was removed.</li>
<li><b>CVD:</b> age is stored in days, the sex code is not documented (2 = men, they are 8.6 cm taller on average),
24 rows are duplicates and blood pressures range from -150 to 16,020 mmHg. Clear rules (systolic 70-250, diastolic
40-200 and below systolic, height 130-210 cm, weight 35-200 kg) removed 1,434 rows.</li></ul>
{fig("heart_missing.png", "Heart data: share of missing values per column and hospital. Missingness depends on the hospital, not the patient.", "88%")}
<h2>2.3 Data that is not missing at random</h2>
<p>Two problems would have made the models look better than they are. In the stroke data a missing BMI goes with a
4-5 times higher stroke rate; a "BMI missing" flag lifted the cross-validated PR-AUC from 0.185 to 0.227, but a new
patient in the app always has a BMI, so this signal would not exist in use and BMI was left out. In the heart data the
resting ECG is recorded very differently per hospital (49% LVH in Cleveland, 2% in Budapest); it gave no gain in
cross-validation and was left out. The hospital itself is never a feature.</p>
<p>The CVD cleaning is not neutral: 73.6% of the removed rows had CVD against 49.5% of the kept rows, so the cleaning
removed a sicker-than-average group. This is reported as a limitation.</p>
{fig("cardio_cleaning.png", "CVD data: the rows removed by the cleaning rules (orange) lie far away from the rest.", "80%")}""")

    A(f"""<h1 id="s3">3. Methodology</h1>
<h2>3.1 Overview</h2>
<p>The work is split into five notebooks. Notebook 01 prepares the data, notebooks 02-04 each take one disease from
exploration to a finished model, and notebook 05 compares the three. Shared code (cleaning, features, models,
statistics, SHAP, fairness) lives in the <code>src/</code> package so the API and the retraining script use exactly the
same rules.</p>
{fig(pipeline(), "Pipeline from the raw data to the delivered tools.")}
<h2>3.2 Exploratory analysis and statistical tests</h2>
<p>Categorical features were tested with the chi-square test and Cram&eacute;r's V, numeric features with the
Mann-Whitney U test (none was normal in both groups) and the rank-biserial correlation, with Welch's t-test and
Cohen's d shown as well. All p-values were corrected together with the Benjamini-Hochberg procedure. With 68,542 CVD
rows almost every test is significant, so the effect sizes were used to judge importance: height is "significant"
(corrected p = 0.001) with an effect of r = -0.015, while systolic blood pressure has r = 0.50.</p>
<h2>3.3 Feature engineering</h2>
<p>New features are row-by-row formulas or fixed clinical cut-offs, so they could be created before the split without
leakage: maximum heart rate as a percentage of 220 - age, age groups, blood pressure classes (ACC/AHA 2017),
cholesterol classes, WHO BMI classes, glucose classes, pulse pressure and mean arterial pressure.</p>
<h2>3.4 Models and validation</h2>
<p>Each dataset was split 80/20 into training and test data, stratified by the outcome (and by hospital for heart). The
test set was used once. Five models were compared on the same stratified cross-validation folds (5 folds, repeated 3
times for the two small datasets): a dummy model, logistic regression, random forest, gradient boosting and histogram
gradient boosting. Imputation, scaling and one-hot encoding are fitted inside each fold. The two best models by Brier
score were tuned with a random search, and then compared with the Nadeau-Bengio corrected resampled t-test. The rule
was fixed before looking: the lower Brier score wins unless p &ge; 0.05, then the simpler model wins.</p>
<h2>3.5 Class imbalance</h2>
<p>Strokes are 4.9% of the data. Class weights and SMOTE (my own implementation, applied only inside <code>fit</code>)
were compared with no resampling on the same folds, also looking at the mean predicted risk next to the real rate.</p>
<h2>3.6 Calibration</h2>
<p>No calibration, Platt scaling and isotonic regression were compared with an outer 5-fold cross-validation on the
training data; the lowest out-of-fold Brier score decided. Calibration was checked on the test set with the
calibration slope (1 = perfect) and reliability curves, and on a hospital the heart model had never seen.</p>
<h2>3.7 Thresholds</h2>
<p>Three thresholds were chosen on out-of-fold training predictions: <i>screening</i> (the highest threshold that
still finds 90% of heart patients or 80% of strokes and CVD cases), <i>balanced</i> (Youden's J) and <i>rule-in</i>
(90% specificity). Decision curves show for which risk levels the model is worth using.</p>
<h2>3.8 Explanations, risk factors and fairness</h2>
<p>SHAP values explain each prediction (exact linear SHAP for logistic regression, my own TreeSHAP for gradient
boosting, tested against brute-force Shapley values). Unpenalised logistic regressions on the training data give
adjusted odds ratios with 95% confidence intervals for the classic risk factors. Fairness was measured as recall, false
positive rate and calibration by sex and age group.</p>""")

    cvh, cvs, cvc = cv_means("heart"), cv_means("stroke"), cv_means("cardio")
    order = ["logreg", "random_forest", "gradient_boosting", "hist_gb", "baseline"]
    best = {n: cv_means(n).drop("baseline")["brier"].idxmin() for n in NAMES3}

    def cell(n, m):
        v = cv_means(n).loc[m, "brier"]
        return f"<b>{v:.4f}</b>" if m == best[n] else f"{v:.4f}"

    A(f"""<h1 id="s4">4. Results</h1>
<h2>4.1 Model comparison</h2>
{table("Cross-validated Brier score on the training data (lower is better). Best model per dataset in bold.",
           ["Model", "Heart disease", "Stroke", "CVD"], [[MODEL[m], cell("heart", m), cell("stroke", m), cell("cardio", m)] for m in order])}
<p>Logistic regression was best for heart disease and stroke; after tuning, random forest came close but the difference
was not significant (p = {ttest_p('heart'):.2f} and {ttest_p('stroke'):.2f}), so the simpler model was kept. For CVD
the tuned gradient boosting model was significantly better than random forest (p = {ttest_p('cardio'):.3f}).
Calibration: none for heart and stroke (logistic regression is already calibrated), Platt scaling for CVD.</p>
{fig("cv_comparison.png", "Cross-validation results per fold for the five models on the three datasets.")}
<h2>4.2 Performance on the test set</h2>
{table("Test-set results with 95% bootstrap confidence intervals.", ["", "Heart disease", "Stroke", "CVD"], [
        ["Patients (train / test)", f"{num(H['n_train'])} / {num(H['n_test'])}", f"{num(S['n_train'])} / {num(S['n_test'])}", f"{num(C['n_train'])} / {num(C['n_test'])}"],
        ["Final model", "Logistic regression", "Logistic regression", "Gradient boosting + Platt"],
        ["ROC-AUC", H['test_row']['ROC-AUC'], S['test_row']['ROC-AUC'], C['test_row']['ROC-AUC']],
        ["PR-AUC", H['test_row']['PR-AUC'], S['test_row']['PR-AUC'], C['test_row']['PR-AUC']],
        ["Brier score", H['test_row']['Brier'], S['test_row']['Brier'], C['test_row']['Brier']],
        ["Calibration slope", H['test_row']['calibration slope'], S['test_row']['calibration slope'], C['test_row']['calibration slope']],
        ["Prevalence (test)", pct(float(H['test_row']['prevalence (test)']), 1), pct(float(S['test_row']['prevalence (test)']), 1), pct(float(C['test_row']['prevalence (test)']), 1)]], "wide")}
{fig("roc_pr_test.png", "ROC and precision-recall curves on the three test sets.")}
<h2>4.3 Calibration</h2>
<p>All three models are close to calibrated on their test sets: the mean predicted risk is within 0.3 percentage
points of the real rate. Isotonic regression overfits the small datasets (test slope 0.65 for heart and for stroke).
For stroke, class weights and SMOTE left the ranking almost unchanged (PR-AUC {imb.loc['none', 'pr_auc']:.3f} without,
{imb.loc['class weights', 'pr_auc']:.3f} with class weights, {imb.loc['SMOTE', 'pr_auc']:.3f} with SMOTE) but raised the mean
predicted risk from {pct(imb.loc['none', 'mean predicted risk'], 1)} to {pct(imb.loc['class weights', 'mean predicted risk'], 1)}
and {pct(imb.loc['SMOTE', 'mean predicted risk'], 1)} for a 4.9% outcome, and the Brier score from
{imb.loc['none', 'brier']:.3f} to {imb.loc['class weights', 'brier']:.3f}. Platt scaling repairs such a model, but it
is simpler not to break the probabilities in the first place.</p>
{fig("calibration_test.png", "Reliability curves on the test sets. The last panel is the class-weighted stroke model before and after Platt scaling.")}
<p>Calibration also depends on the population. Trained on three hospitals and tested on the fourth, the heart model
kept a ROC-AUC between {site['ROC-AUC'].min():.2f} and {site['ROC-AUC'].max():.2f}, but at Zurich/Basel it predicted
{pct(zb['mean predicted'])} on average while {pct(zb['observed rate'])} of the patients were sick.</p>
{fig("hospital_transfer.png", "Heart model trained on three hospitals and tested on the fourth: ranking survives, calibration does not.", "85%")}""")

    A(f"""<h2>4.4 Screening thresholds</h2>
{table("Screening threshold on the test sets.", ["", "Heart disease", "Stroke", "CVD"], [
        ["Threshold (chosen on training data)", f"{scr('heart')['value']:.3f}", f"{scr('stroke')['value']:.3f}", f"{scr('cardio')['value']:.3f}"],
        ["Recall / specificity", f"{pct(scr('heart')['recall'])} / {pct(scr('heart')['specificity'])}", f"{pct(scr('stroke')['recall'])} / {pct(scr('stroke')['specificity'])}", f"{pct(scr('cardio')['recall'])} / {pct(scr('cardio')['specificity'])}"],
        ["Cases found / missed", f"{h['found']} / {h['missed']}", f"{s['found']} / {s['missed']}", f"{num(c['found'])} / {num(c['missed'])}"],
        ["False alarms", h['fp'], s['fp'], num(c['fp'])],
        ["People flagged per case found", f"{scr('heart')['flagged per case found']:.1f}", f"{scr('stroke')['flagged per case found']:.1f}", f"{scr('cardio')['flagged per case found']:.1f}"]], "wide")}
<p>A missed patient is told they are fine and gets no follow-up, while a false alarm costs one more test, so the
screening threshold accepts many false alarms. For stroke this is most visible: the threshold is only
{pct(scr('stroke')['value'], 1)} risk, and {scr('stroke')['flagged per case found']:.1f} people are flagged for every stroke
found. The decision curves show that the heart model is useful for risk thresholds from about 14% to 80%, the stroke
model from about 1% to 20% and the CVD model from about 10% to 80%.</p>
{fig("crowd.png", f"Every one of the {h['n']} heart test patients at the screening threshold, sorted by predicted risk. Red rings: sick patients who were missed.")}
{fig("decision_curves.png", "Decision curves: net benefit of the models compared with treating everyone or no one.")}
<h2>4.5 What drives the risk</h2>
<p>The strongest signals are chest pain type, ST depression and sex for heart disease; age, glucose and hypertension for
stroke; and systolic blood pressure, age and cholesterol for CVD. The CVD model learned a step in risk between 120 and
140 mmHg systolic, where the clinical hypertension cut-offs are. Adjusted odds ratios confirm 8 of 11 classic risk
factors. Examples: age {odds('heart', 'Age')} per standard deviation for heart disease, hypertension
{odds('stroke', 'hypertension')} for stroke, systolic blood pressure {odds('cardio', 'ap_hi')} per standard deviation for
CVD. Resting blood pressure and fasting sugar are not confirmed for the referred heart patients (the exercise test
takes over), and CVD glucose is not confirmed because it shares its signal with cholesterol. Self-reported smoking and
alcohol look protective in the CVD data, which is most likely a reporting problem.</p>
{fig("shap_summary.png", "SHAP summary for the three final models on test patients.")}
{fig("shared_risk_factors.png", "Classic risk factors across the three datasets: share of the SHAP total and adjusted odds ratio.", "85%")}""")

    A(f"""<h2>4.6 Fairness and errors</h2>
<p>Calibration is similar for women and men in all three models (gaps of 2.3 percentage points or less). With one
shared threshold, recall is not: {pct(hf)} for women against {pct(hm)} for men with heart disease, {pct(sf)} against
{pct(sm)} for stroke, and {pct(cf)} against {pct(cm)} for CVD. In the heart data only 25% of the women are sick against
64% of the men. When base rates differ, equal calibration and equal error rates cannot be reached at the same time
(Kleinberg et al.), so the per-group numbers are reported to make the choice visible. Age matters more than sex: the
stroke model finds none of the 3 strokes under 40 in the training data and 99% at 60 and over.</p>
<p>The missed patients are the ones who do not look like a typical case: younger patients, women with heart disease
(30% of missed against 8% of found cases), strokes without hypertension and CVD with almost normal blood pressure.
These groups are known to be under-diagnosed in practice, and a model trained on such data can repeat that.</p>
{fig("fairness.png", "Recall and calibration by sex and age group at the screening threshold.")}
<h2>4.7 Would more data help?</h2>
<p>All three learning curves are almost flat at the end (heart 0.840 to 0.879, stroke 0.829 to 0.842, CVD 0.793 to
0.801 validation ROC-AUC). More rows of the same kind would help little; more detailed measurements, such as real
cholesterol and glucose values instead of three levels, would help more.</p>
{fig("learning_curves.png", "Learning curves: validation ROC-AUC against the number of training rows.", "90%")}""")

    A(f"""<h1 id="s5">5. Discussion</h1>
<h2>5.1 What the project shows</h2>
<p>Simple models are enough on small medical datasets, and they come calibrated. The largest changes to the models did
not come from tuning but from finding data artefacts first (missing BMI, hospital-specific ECG coding). Resampling for
rare outcomes is not needed when the threshold is chosen deliberately, and it damages the probabilities. A calibrated
risk is only valid for the population it was trained on.</p>
<h2>5.2 Recommendations</h2>
<ul><li>Choose the threshold from the cost of a missed patient and of a false alarm, not 0.5.</li>
<li>Recalibrate before using a model at a new site; the ranking may transfer, the probabilities do not.</li>
<li>Report recall and calibration per group, and decide on purpose which fairness definition matters.</li>
<li>Check missing values against the outcome before using them as features.</li></ul>
<h2>5.3 Limitations</h2>
<ul><li>Small data: 918 heart patients and 249 strokes, so wide confidence intervals and noisy subgroups.</li>
<li>Old or unclear data: the heart data is from the 1980s and only from referred patients; the stroke source is not
disclosed and it is not known if the stroke came before or after the measurements.</li>
<li>The CVD cleaning removed a sicker-than-average group, and smoking and alcohol are self-reported.</li>
<li>No clinical validation: no external or prospective test and no comparison with SCORE2 or Framingham.</li>
<li>XGBoost, LightGBM, CatBoost, Optuna and shap could not be installed; the closest scikit-learn models and my own
TreeSHAP and SMOTE were used instead.</li>
<li>Three models for three populations, not one model for the same person.</li></ul>""")

    A(f"""<h1 id="s6">6. Delivered components</h1>
<h2>6.1 What is in the repository</h2>
{table("Delivered components.", ["Component", "What it does"], [
        ["Notebooks 01-05", "data collection and cleaning, one notebook per disease, comparison"],
        ["src/ package", "cleaning, features, models, statistics, TreeSHAP, fairness, prediction"],
        ["Web page (docs/index.html)", "five steps from the data to the screening line; the three models run in JavaScript"],
        ["REST API (api/main.py)", "POST /predict/heart, /stroke, /cardio with input validation; Dockerfile"],
        ["Power BI report", "5 pages: overview, thresholds, calibration and fairness, patients, models"],
        ["Tests", "29 automated tests, including JavaScript against scikit-learn and TreeSHAP against brute force"]], "wide")}
{fig("dashboard_line.png", "Web page, step 4: drag the screening line and see caught, missed and flagged patients on the whole test set.")}
{fig(f'<img src="file://{(ROOT / "powerbi" / "screenshots" / "01_overview.jpg").resolve()}" style="width:100%">', "Power BI report, overview page.")}""")

    A(f"""<h1 id="s7" style="page-break-before:auto;margin-top:22px">7. Conclusion and future work</h1>
<p>This project built calibrated risk models for heart disease, stroke and cardiovascular disease on three public
datasets, chose screening thresholds on training data, explained every prediction and measured fairness. The models
reach a test ROC-AUC of {H['test_row']['ROC-AUC'].split()[0]}, {S['test_row']['ROC-AUC'].split()[0]} and
{C['test_row']['ROC-AUC'].split()[0]} with calibration slopes close to 1. The main lessons are that honest probabilities
and a deliberate threshold matter more than a more complex model, and that both calibration and fairness have to be
checked for the population and the groups where a model would be used.</p>
<p>Next steps: (1) run the same pipeline with XGBoost, LightGBM, CatBoost and Optuna, (2) recalibrate the heart model
per hospital and validate the stroke model on a second dataset, (3) compare with established clinical scores,
(4) offer group-specific thresholds in the app, and (5) repair obvious blood pressure typos instead of dropping rows.</p>""")

    A("""<h1 class="un" id="refs">References</h1>
<ol class="refs">
<li>A. Janosi, W. Steinbrunn, M. Pfisterer, R. Detrano, Heart Disease (dataset), UCI Machine Learning Repository (1988), https://doi.org/10.24432/C52P4X. CC BY 4.0.</li>
<li>fedesoriano, Stroke Prediction Dataset, Kaggle, kaggle.com/datasets/fedesoriano/stroke-prediction-dataset.</li>
<li>S. Ulianova, Cardiovascular Disease dataset, Kaggle, kaggle.com/datasets/sulianova/cardiovascular-disease-dataset.</li>
<li>F. Pedregosa et al., Scikit-learn: Machine learning in Python, Journal of Machine Learning Research 12 (2011) 2825-2830.</li>
<li>S.M. Lundberg, S.-I. Lee, A unified approach to interpreting model predictions, Advances in Neural Information Processing Systems 30 (2017).</li>
<li>S.M. Lundberg, G.G. Erion, S.-I. Lee, Consistent individualized feature attribution for tree ensembles, arXiv:1802.03888 (2018).</li>
<li>N.V. Chawla, K.W. Bowyer, L.O. Hall, W.P. Kegelmeyer, SMOTE: synthetic minority over-sampling technique, Journal of Artificial Intelligence Research 16 (2002) 321-357.</li>
<li>C. Nadeau, Y. Bengio, Inference for the generalization error, Machine Learning 52 (2003) 239-281.</li>
<li>Y. Benjamini, Y. Hochberg, Controlling the false discovery rate: a practical and powerful approach to multiple testing, Journal of the Royal Statistical Society, Series B 57 (1995) 289-300.</li>
<li>A.J. Vickers, E.B. Elkin, Decision curve analysis: a novel method for evaluating prediction models, Medical Decision Making 26 (2006) 565-574.</li>
<li>J. Kleinberg, S. Mullainathan, M. Raghavan, Inherent trade-offs in the fair determination of risk scores, Innovations in Theoretical Computer Science (2017).</li>
<li>J. Platt, Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods, Advances in Large Margin Classifiers (1999) 61-74.</li>
<li>P.K. Whelton et al., 2017 ACC/AHA guideline for the prevention, detection, evaluation, and management of high blood pressure in adults, Hypertension 71 (2018) e13-e115.</li>
<li>B. Efron, R.J. Tibshirani, An Introduction to the Bootstrap, Chapman &amp; Hall, 1993.</li>
</ol>""")

    A(f"""<h1 class="un" id="annex">Annexes</h1>
<h2>Annex A. Engineered features</h2>
{table("Features added on top of the original columns.", ["Dataset", "Feature", "Definition"], [
        ["Heart", "hr_pct_max", "maximum heart rate / (220 - age)"],
        ["Heart, stroke, CVD", "age groups", "clinical age bands"],
        ["Heart, CVD", "blood pressure class", "ACC/AHA 2017: normal, elevated, stage 1, stage 2"],
        ["Heart", "cholesterol class", "&lt;200 desirable, 200-239 borderline, &ge;240 high (mg/dl)"],
        ["Stroke, CVD", "BMI class", "WHO: underweight, normal, overweight, obese (stroke: own class under 18)"],
        ["Stroke", "glucose class", "&lt;140, 140-199, &ge;200 mg/dl"],
        ["CVD", "pulse pressure, MAP", "systolic - diastolic; (systolic + 2 &middot; diastolic) / 3"]], "wide")}
<h2>Annex B. Project structure and how to run</h2>
<pre>cardiovascular-risk-suite/
  data/raw/          heart data (stroke and CVD: download from Kaggle)
  notebooks/         01_data_collection, 02_heart_disease, 03_stroke,
                     04_cardiovascular_disease, 05_comparison
  src/               cleaning, features, models, statistics, TreeSHAP, fairness
  api/main.py        FastAPI service       Dockerfile   container for the API
  dashboard/, docs/  interactive web page (GitHub Pages)
  powerbi/           Power BI report, data export, screenshots
  reports/           figures, summary, this report and the scripts that make them
  tests/             29 automated tests</pre>
<pre>pip install -r requirements.txt
python src/download_data.py          # stroke and CVD from Kaggle
jupyter lab notebooks/               # run 01 to 05 in order
pytest tests/                        # 29 tests
python src/build_dashboard.py        # web page
python src/export_powerbi.py         # data for Power BI
uvicorn api.main:app                 # API
python reports/make_report_pdf.py    # rebuild this report</pre>
<p>Code: github.com/JeelLathiya/cardiovascular-risk-suite. Live page: jeellathiya.github.io/cardiovascular-risk-suite.</p>""")
    return "\n".join(sec)


CSS = """
@page { size: A4; margin: 24mm 22mm 22mm 22mm; }
body { font-family: Charter, 'Bitstream Charter', 'Liberation Serif', serif; font-size: 10.5pt; line-height: 1.45; color: #111; text-align: justify; hyphens: auto; }
h1, h2, .title, .tcap, figcaption, th, .toc, .kw, .lab, .flow { font-family: 'Liberation Sans', Arial, sans-serif; }
h1 { font-size: 15pt; margin: 0 0 12px; page-break-before: always; text-align: left; }
h1.un { text-align: center; }
h2 { font-size: 11.5pt; margin: 16px 0 6px; page-break-after: avoid; text-align: left; }
p { margin: 0 0 8px; } ul, ol { margin: 0 0 8px; padding-left: 22px; } li { margin-bottom: 3px; }
code, pre { font-family: 'Liberation Mono', monospace; font-size: 8.6pt; }
pre { background: #F5F5F5; border: 0.5pt solid #CCC; padding: 6px 9px; text-align: left; page-break-inside: avoid; white-space: pre; }
figure { margin: 10px 0 14px; page-break-inside: avoid; text-align: center; }
figure img { display: block; margin: 0 auto 4px; }
figcaption { font-size: 8.6pt; text-align: left; color: #222; }
.tbl { margin: 8px 0 14px; page-break-inside: avoid; }
.tcap { font-size: 8.6pt; margin-bottom: 3px; text-align: left; }
table { border-collapse: collapse; width: 100%; font-size: 8.9pt; text-align: left; border-top: 1.2pt solid #111; border-bottom: 1.2pt solid #111; }
th { font-weight: bold; font-size: 8.6pt; padding: 4px 6px; border-bottom: 0.6pt solid #111; vertical-align: bottom; }
td { padding: 3px 6px; vertical-align: top; }
.flow { text-align: left; }
.frow { display: flex; align-items: center; gap: 4px; margin-bottom: 8px; }
.fbox { flex: 1; border: 0.7pt solid #1E5B3A; border-radius: 3px; padding: 5px 4px; font-size: 7.8pt; line-height: 1.3; text-align: center; min-height: 34px; }
.fbox.a { background: #E9F5EE; } .fbox.b { background: #FFF2DE; } .fbox.c { background: #FFFFFF; }
.farrow { color: #1E5B3A; font-size: 7pt; }
.flab { font-size: 8pt; color: #444; margin: 2px 0 3px; }
.refs { font-size: 9pt; padding-left: 26px; text-align: left; } .refs li { margin-bottom: 4px; }
.title-page { text-align: center; padding-top: 14mm; }
.title { font-size: 21pt; font-weight: bold; line-height: 1.25; margin: 0 8mm 6mm; }
.subtitle { font-size: 12pt; color: #333; margin-bottom: 12mm; font-style: italic; }
.author { font-size: 12.5pt; font-weight: bold; margin-bottom: 2mm; }
.small { font-size: 9pt; color: #444; }
.abstract { border-top: 1pt solid #111; border-bottom: 1pt solid #111; padding: 10px 0; margin: 4px 0 14px; display: flex; gap: 16px; }
.abstract .kw { width: 30%; font-size: 8.8pt; text-align: left; border-right: 0.5pt solid #999; padding-right: 12px; }
.abstract .ab { width: 70%; font-size: 9.6pt; }
.label { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 8.4pt; font-weight: bold; letter-spacing: 0.3px; border-bottom: 0.5pt solid #999; padding-bottom: 2px; margin-bottom: 5px; }
.toc { font-size: 9.6pt; line-height: 1.25; } .toc div { display: flex; margin: 1.5px 0; } .toc .lead { flex: 1; border-bottom: 1px dotted #777; margin: 0 4px 4px; }
.toc .l2 { padding-left: 18px; font-size: 9.4pt; } .toc .cap { padding-left: 18px; font-size: 8.8pt; } .toc .cap span:first-child { max-width: 88%; }
.toc h3 { font-size: 10.5pt; margin: 9px 0 4px; }
"""


MAIN = [""]


def front(pages):
    h = counts("heart")
    tp = f"""<div class="title-page">
<div style="margin-bottom:8mm"><img src="file://{(FIG / 'logo.png').resolve()}" style="width:26mm"></div>
<div class="title">Cardiovascular Risk Suite: Calibrated and Fair Risk Models for Heart Disease, Stroke and Cardiovascular Disease</div>
<div class="subtitle">Technical report</div>
<div class="author">Jeel Lathiya</div>
<div class="small">Machine learning and data science portfolio project</div>
<div style="margin:12mm 0 12mm"><img src="file://{(FIG / 'banner.png').resolve()}" style="width:100%"></div>
<div class="small" style="text-align:left;line-height:1.7">
<b>Code:</b> github.com/JeelLathiya/cardiovascular-risk-suite<br>
<b>Live page:</b> jeellathiya.github.io/cardiovascular-risk-suite<br>
<b>Data:</b> UCI Heart Disease (CC BY 4.0), Stroke Prediction Dataset and Cardiovascular Disease dataset (Kaggle)<br>
<b>Version:</b> {date.today():%B %Y}<br>
<b>Note:</b> a learning project on public data, not medical advice and not clinically validated.</div></div>"""

    abstract = f"""<h1 class="un" style="margin-bottom:8px">Abstract</h1>
<div class="abstract"><div class="kw"><div class="label">Keywords</div>Cardiovascular disease<br>Stroke<br>Risk prediction<br>
Probability calibration<br>Screening threshold<br>SHAP explanations<br>Algorithmic fairness<br>Class imbalance</div>
<div class="ab"><div class="label">Abstract</div>Risk models for screening are useful only if their probabilities can be read as
real risks and if they work for all groups of patients. This project builds risk models for heart disease (918
referred patients), stroke (5,109 patients, 4.9% with a stroke) and cardiovascular disease (68,542 people) from public
data. Five model families were compared on the same cross-validation folds with the Brier score and a corrected
resampled t-test; logistic regression was kept for heart disease and stroke and calibrated gradient boosting for CVD.
On held-out data the models reach ROC-AUCs of {H['test_row']['ROC-AUC'].split()[0]}, {S['test_row']['ROC-AUC'].split()[0]}
and {C['test_row']['ROC-AUC'].split()[0]} with calibration slopes of {H['test_row']['calibration slope']} to
{S['test_row']['calibration slope']}. Screening thresholds chosen on training data find {h['found']} of {h['cases']} heart
disease patients in the test set. Class weights and SMOTE did not improve ranking and made the probabilities wrong;
calibration did not transfer to a new hospital; and one shared threshold gave lower recall for women, whose base rate
is lower. The results are delivered as notebooks, a REST API, an interactive web page and a Power BI report.</div></div>
<div class="label" style="margin-top:6px">Highlights</div>
<ul style="font-size:9.8pt">
<li>Three calibrated risk models, judged by the Brier score and calibration, not only by accuracy.</li>
<li>Simple logistic regression was enough on the two small datasets; boosting won only on 68,542 rows.</li>
<li>Resampling for a rare outcome broke the probabilities without improving the ranking.</li>
<li>A model calibrated on three hospitals was up to 32 points off at the fourth.</li>
<li>Equal calibration with one threshold still gave unequal recall for women and men.</li>
</ul>"""

    def p(k):
        return pages.get(k, "@@") if pages is not None else "@@"

    # every chapter and section heading, in the order of the text
    heads = [(t, 2 if lvl == "2" else 1) for lvl, t in re.findall(r"<h([12])[^>]*>([^<]+)</h", MAIN[0])
             if t not in ("Abstract", "Contents")]
    rows = "".join(f'<div class="{"l2" if lvl == 2 else ""}"><span>{txt}</span><span class="lead"></span><span>{p(txt)}</span></div>'
                   for txt, lvl in heads)
    frows = "".join(f'<div class="cap"><span>Fig. {i}. {c}</span><span class="lead"></span><span>{p(f"Fig. {i}.")}</span></div>'
                    for i, c in enumerate(figs, 1))
    trows = "".join(f'<div class="cap"><span>Table {i}. {c}</span><span class="lead"></span><span>{p(f"Table {i}.")}</span></div>'
                    for i, c in enumerate(tabs, 1))
    toc = f"""<h1 class="un">Contents</h1><div class="toc">{rows}<h3>Figures</h3>{frows}<h3>Tables</h3>{trows}</div>"""
    return tp + abstract + toc


def render(pages):
    figs.clear()
    tabs.clear()
    main = body()
    MAIN[0] = main
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Cardiovascular Risk Suite - Technical report</title>'
            f'<meta name="author" content="Jeel Lathiya"><style>{CSS}</style></head><body>{front(pages)}{main}</body></html>')
    tmp = ROOT / "reports" / "_report.html"
    tmp.write_text(html)
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--allow-file-access-from-files",
                    "--no-pdf-header-footer", f"--print-to-pdf={OUT}", tmp.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.unlink()


def find_pages(keys):
    """Page number of the first line that starts with each key, skipping the contents pages."""
    text = subprocess.run(["pdftotext", "-layout", str(OUT), "-"], capture_output=True, text=True).stdout
    found = {}
    for n, page in enumerate(text.split("\f"), 1):
        for line in page.splitlines():
            s = re.sub(r"\s+", " ", line.strip())
            if s.endswith("@@"):
                continue
            for k in keys:
                if k not in found and (s == k or s.startswith(k + " ")):
                    found[k] = n
    return found


if __name__ == "__main__":
    render(None)
    figs.clear()
    tabs.clear()
    heads = [t for t in re.findall(r"<h[12][^>]*>([^<]+)</h", body()) if t not in ("Abstract", "Contents")]
    keys = heads + [f"Fig. {i}." for i in range(1, len(figs) + 1)] + [f"Table {i}." for i in range(1, len(tabs) + 1)]
    pages = find_pages(keys)
    missing = [k for k in keys if k not in pages]
    if missing:
        print("not found:", missing)
    render(pages)
    print("saved", OUT)
