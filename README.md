![Cardiovascular Risk Suite: 184 heart test patients, 102 with heart disease](reports/figures/banner.png)

# <img src="reports/figures/logo.png" width="42" align="top" alt="logo"> Cardiovascular Risk Suite

I wanted to see how far normal health data can go in predicting heart disease, stroke and cardiovascular disease
(CVD), and when a risk number from a model can actually be trusted as a risk. So I built three models step by step in
five notebooks. I spent a lot of time on two things that matter in medicine but often get skipped: calibration (does
"30% risk" really mean 30 out of 100?) and fairness (does it work the same for women and men, young and old?).

Live dashboard: https://jeellathiya.github.io/cardiovascular-risk-suite/ (switch between Heart / Stroke / CVD, go through it step by step, type in a patient, drag the screening line)

Technical report (PDF, 21 pages): [reports/Cardiovascular_Risk_Technical_Report.pdf](reports/Cardiovascular_Risk_Technical_Report.pdf)

![Who gets a follow-up test: 184 heart test patients in hospital gowns lined up by risk along a heartbeat line. 14 sick patients missed, 57 healthy sent home, 25 healthy get an extra test, 88 sick patients found and seen by the cardiologist](reports/figures/cartoon.png)

Not medical advice. These are old public datasets with known problems and nothing here was tested in a clinic.

## How I built it

Five notebooks, meant to be read in order. The first one gets the data ready, the next three each take one disease
from EDA to a finished model, and the last one compares them.

| Notebook | What it does | Main result |
|---|---|---|
| [`01_data_collection`](notebooks/01_data_collection.ipynb) | load the raw files, find the problems (cholesterol = 0, blood pressure 16,020 mmHg, missing BMI that isn't random), clean, save | 920 / 5,110 / 70,000 raw rows -> 918 / 5,109 / 68,542 clean, every fix checked with `assert` |
| [`02_heart_disease`](notebooks/02_heart_disease.ipynb) | EDA, new features, 5 models, test, threshold, SHAP, odds ratios, fairness, a hospital the model has never seen | logistic regression, test ROC-AUC 0.865, recall 71% for women vs 92% for men at the same threshold |
| [`03_stroke`](notebooks/03_stroke.ipynb) | the same path for a rare outcome (4.9%), plus class weights vs SMOTE vs nothing | logistic regression, test ROC-AUC 0.839; SMOTE pushed the mean predicted risk from 4.9% to 31.3% |
| [`04_cardiovascular_disease`](notebooks/04_cardiovascular_disease.ipynb) | the same path on 68,542 people | gradient boosting + Platt scaling, test ROC-AUC 0.803, calibration slope 1.01 |
| [`05_comparison`](notebooks/05_comparison.ipynb) | the three models side by side, shared risk factors, fairness, conclusions | 8 of 11 classic risk factors confirmed; age and blood pressure are the shared core |

Notebooks 02-04 all go through the same steps, from loading the data and EDA to models, threshold, SHAP and
fairness. They save their results to `reports/results/`, and notebook 05 uses those to make the combined charts and
the files for the page and Power BI.

## Dashboard

`docs/index.html` is an interactive page that opens in any browser without a server. It's plain HTML, CSS and
JavaScript, no libraries. It starts with a heartbeat, and every click, key press or scroll zooms into the beat and
goes to the next step:

1. The data: rows before and after cleaning, missing values, class balance
2. Patterns: disease rate by group for any feature, with confidence intervals
3. The models: the five models compared, and a patient form where all three models give a risk and their top 3 reasons (SHAP)
4. The line: predicted risk for people who had the disease (amber) and who didn't (green), with a screening line you can drag. It counts caught, missed and flagged patients on the whole test set. Also tabs for calibration, fairness and SHAP
5. How it's built: from the notebooks to the API and Power BI, and the credits

Every step shows a bit of the real notebook code and the real result. On phones the steps are stacked and you just
scroll. The models run in JavaScript, and a test checks that the risks and SHAP values are the same as in scikit-learn.

![Dashboard demo: the heartbeat start, the data, the models answering a patient as the blood pressure goes up, dragging the screening line, switching to stroke](reports/figures/dashboard_demo.gif)

The GIF is recorded from the real page with `node reports/record_demo.mjs` (headless Chrome), the commands are at the top of that file.

## Power BI report

[`powerbi/cardio_dashboard.pbix`](powerbi/) has 5 pages about the test patients: thresholds you can change,
calibration, fairness and the top 5 reasons for every patient. `python src/export_powerbi.py` makes the tables, more
in [powerbi/README.md](powerbi/README.md).

![Power BI overview](powerbi/screenshots/01_overview.jpg)

## Results

On the test sets (20% of each dataset, put aside before I fitted anything), with 95% bootstrap CIs.

| | Heart disease | Stroke | CVD |
|---|---|---|---|
| Patients (train / test) | 734 / 184 | 4,087 / 1,022 | 54,833 / 13,709 |
| Prevalence | 55.3% | 4.9% | 49.5% |
| Final model | logistic regression | logistic regression | gradient boosting + Platt |
| ROC-AUC | 0.865 (0.813-0.916) | 0.839 (0.780-0.895) | 0.803 (0.796-0.810) |
| PR-AUC | 0.887 (0.819-0.937) | 0.257 (0.173-0.369) | 0.783 (0.771-0.794) |
| Brier score | 0.147 | 0.041 | 0.180 |
| Calibration slope (1 = perfect) | 0.92 | 1.12 | 1.01 |
| Screening threshold | 0.403 | 0.056 | 0.375 |
| Recall / specificity at screening | 86% / 70% | 80% / 74% | 80% / 64% |
| People flagged per case found | 1.3 | 7.3 | 1.5 |

Here is what the heart screening line means for every single test patient. Each icon is one person, sorted by the
risk the model gave them. The red rings are the 14 sick patients it sent home.

![All 184 heart test patients as person icons sorted by risk: 14 sick missed, 57 healthy sent home, 25 healthy get one extra test, 88 sick found](reports/figures/crowd.png)

Model comparison (cross-validation on the training data, Brier score, lower is better):

| | Logistic regression | Random forest | Gradient boosting | Hist gradient boosting |
|---|---|---|---|---|
| Heart | **0.1382** | 0.1412 | 0.1496 | 0.1430 |
| Stroke | **0.0430** | 0.0434 | 0.0468 | 0.0442 |
| CVD | 0.1873 | 0.1813 | **0.1808** | 0.1813 |

Only for CVD was the tuned winner significantly better than the second one (gradient boosting vs random forest,
corrected p = 0.039). For heart (p = 0.41) and stroke (p = 0.61) I kept the simpler logistic regression.

![Model comparison](reports/figures/cv_comparison.png)

## What I found

### Calibration

![Calibration](reports/figures/calibration_test.png)

- All three final models are close to calibrated on the test sets. The mean predicted risk is within 0.3 points of
  the real rate for each one. Heart and stroke didn't need an extra calibration step, logistic regression without
  reweighting is already calibrated.
- Isotonic calibration overfits on small data. Test slope 0.65 for heart and 0.65 for stroke, but it was fine on the
  55k rows of CVD.
- Class weights and SMOTE broke the calibration. For stroke they didn't help ranking (PR-AUC 0.185 none / 0.189
  weights / 0.188 SMOTE), but the average predicted risk went from 4.9% to 32.5% / 31.3%. The right panel shows that
  model, and Platt scaling bringing it back to 5.0%. So I kept the probabilities right and used the threshold for recall.
- Calibration only holds for the people the model was trained on. Trained on 3 hospitals and tested on the 4th, the
  heart model still ranked patients ok (ROC-AUC 0.75-0.89), but in Zurich/Basel it predicted 61% on average while 93%
  were sick.

![Hospital transfer](reports/figures/hospital_transfer.png)

### Fairness

![Fairness](reports/figures/fairness.png)

- Calibration is about the same for women and men in all three models (gaps of 2.3 points or less).
- But with one threshold for everyone, recall is not equal. For heart disease it's 71% for women and 92% for men,
  because a lot fewer women in this data have heart disease (25% vs 64%). When the base rates are different you can't
  have equal calibration and equal error rates at the same time. I put the numbers per group in the model cards, so
  whoever uses it can choose on purpose.
- Age: the stroke model flags nobody under 40 and 90% of the healthy people over 60. Inside one age group its ROC-AUC is
  only 0.64-0.73, so it's mostly an age model.
- Who gets missed: younger patients, women with heart disease (30% of the missed vs 8% of the found cases), strokes
  without hypertension, and CVD with almost normal blood pressure. These groups already get under-diagnosed in real
  life, and a model trained on this data can repeat that.

### What drives the risk

![SHAP](reports/figures/shap_summary.png)

Top factors: chest pain type, ST depression and sex for heart; age, glucose and hypertension for stroke; systolic BP,
age and cholesterol for CVD. The adjusted odds ratios confirm 8 of 11 classic risk factors. The other three make sense
to me: resting BP and fasting sugar don't add much for patients who were already sent to cardiology (the exercise test
takes over), and in the CVD data glucose goes together with cholesterol. Self-reported smoking and alcohol look
"protective" in the CVD data (OR 0.86 and 0.85), which I don't believe.

## Data sources

| Dataset | Used for | Rows | Link | License |
|---|---|---|---|---|
| UCI Heart Disease (Cleveland, Hungary, Switzerland, VA Long Beach) | heart disease | 920 (918 after removing 2 duplicates) | https://archive.ics.uci.edu/dataset/45/heart+disease | CC BY 4.0 |
| Stroke Prediction Dataset (fedesoriano) | stroke | 5,110 | https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset | "Data files © Original Authors"; the page says the source is confidential and the data is for educational use only |
| Cardiovascular Disease dataset (Svetlana Ulianova) | CVD | 70,000 (68,542 after cleaning) | https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset | Unknown (not stated on Kaggle) |

Heart disease credits: the UCI donors ask that users name the doctors who collected the data:
Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest), William Steinbrunn, M.D. (University Hospital, Zurich),
Matthias Pfisterer, M.D. (University Hospital, Basel) and Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach and
Cleveland Clinic Foundation). Donated by David W. Aha, 1988. DOI: https://doi.org/10.24432/C52P4X

I used the four `processed.*.data` files. The Kaggle `heart.csv` ("Heart Failure Prediction") is just these four
hospitals put together, so I took the original source instead. The UCI `WARNING` file says the raw `cleveland.data` is
corrupted, so I don't use that one.

What's in this repo: the UCI files are in `data/raw/heart/` (CC BY 4.0 allows sharing). The stroke and CVD files are
not, because they don't have an open license. Download them and put them here:

```
data/raw/stroke/healthcare-dataset-stroke-data.csv
data/raw/cardio/cardio_train.csv
```

or run `python src/download_data.py` if you have the Kaggle CLI. The saved models don't have any patient rows in them
either, only the column means that SHAP needs.

### Data cleaning decisions

I checked every problem in code before fixing it, and `assert`s check the result (notebook 01).

| Dataset | Problem found | What I did |
|---|---|---|
| Heart | cholesterol = 0 for 172 patients (all 123 Swiss patients), resting BP = 0 once | set to missing (0 can't be measured on a living person), imputed inside the pipeline |
| Heart | 2 exact duplicate rows | removed |
| Heart | `ca` and `thal` 96-99% / 42-90% missing outside Cleveland | dropped |
| Heart | `RestingECG` recorded very differently per hospital (49% LVH in Cleveland, 2% in Budapest) | left out, no CV gain and partly a "which hospital" signal |
| Stroke | BMI missing for 201 people, and 19.9% of them had a stroke vs 4.3% | left out. With a missing flag PR-AUC jumps from 0.185 to 0.227, but a new patient wouldn't have that signal |
| Stroke | 1 person with gender "Other" | removed (can't learn from or check fairness on one row) |
| CVD | age in days, gender coded 1/2 without labels | converted to years; 2 = men (8.6 cm taller on average) |
| CVD | 24 duplicate rows (same age to the day) | removed |
| CVD | impossible values: systolic -150 to 16,020, diastolic >= systolic, height 55 cm | 1,434 rows removed with clear rules. But 73.6% of them had CVD vs 49.5% of the kept rows |

## How to run

```bash
pip install -r requirements.txt
python src/download_data.py                       # or download the two Kaggle files by hand
jupyter lab notebooks/                           # run 01, 02, 03, 04, 05 in order
pytest tests/                                     # 29 tests
```

Without the notebooks:

```bash
python src/train.py                 # refit the final models from models/final_config.json
python src/build_dashboard.py       # docs/index.html
python src/export_powerbi.py        # CSV files for the Power BI report
python reports/make_banner.py       # the banner at the top of this page
python reports/make_social_preview.py   # the GitHub social preview image
python reports/make_cartoon.py      # the "who gets a follow-up test" picture
python reports/make_crowd.py        # all heart test patients as person icons
python reports/make_logo.py         # the logo
python reports/make_report_pdf.py   # the technical report (needs Chrome)
python src/predict.py cardio '{"age_years": 55, "sex": "M", "height": 175, "weight": 90, "ap_hi": 150, "ap_lo": 95, "cholesterol": 2, "gluc": 1, "smoke": 0, "alco": 0, "active": 1}'
```

API: `pip install -r requirements-api.txt`, then `uvicorn api.main:app` (POST `/predict/heart`, `/predict/stroke`,
`/predict/cardio`), or `docker build -t cv-risk . && docker run -p 8000:8000 cv-risk`.

## Project structure

```
├── api/main.py               small REST API (+ Dockerfile)
├── dashboard/template.html   page layout, motion and charts (HTML, CSS, JavaScript)
├── docs/index.html           the built dashboard (GitHub Pages)
├── powerbi/                  report (.pbix and generated .pbip), CSV tables, screenshots
├── data/raw/                 the datasets (heart included; stroke and CVD downloaded by you)
├── data/processed/           clean copies written by notebook 01
├── models/                   final pipelines (joblib) + final_config.json, made by the notebooks
├── notebooks/
│   ├── 01_data_collection.ipynb           load, check and clean the three datasets
│   ├── 02_heart_disease.ipynb             EDA -> model -> threshold -> SHAP -> fairness
│   ├── 03_stroke.ipynb                    the same for stroke (rare outcome)
│   ├── 04_cardiovascular_disease.ipynb    the same for CVD
│   └── 05_comparison.ipynb                the three models side by side, conclusions
├── reports/
│   ├── figures/              charts from the notebooks, banner, social preview, dashboard GIF
│   ├── summary.json          key results (written by notebook 05)
│   ├── Cardiovascular_Risk_Technical_Report.pdf
│   ├── make_banner.py, make_cartoon.py, make_crowd.py, make_logo.py, make_social_preview.py
│   ├── make_report_pdf.py    builds the technical report
│   └── record_demo.mjs       records the dashboard GIF
├── src/
│   ├── config.py             paths, seed, datasets
│   ├── data.py               loading + cleaning, with a log of every removed row
│   ├── features.py           clinical features, model input lists, sex / age groups
│   ├── stats_utils.py        Wilson CIs, tests + effect sizes, BH, VIF, calibration, decision curves, odds ratios
│   ├── models.py             pipelines, models, SMOTE, CV, corrected t-test, calibration helpers
│   ├── shap_utils.py         TreeSHAP + linear SHAP (own code, tested against brute force)
│   ├── fairness.py           per-group recall / precision / FPR / calibration
│   ├── plots.py              shared chart style
│   ├── train.py              refit the final models
│   ├── predict.py            risk, category and top 3 factors for one patient
│   ├── build_dashboard.py    fills the dashboard with the models and results
│   ├── export_powerbi.py     tables for Power BI
│   └── download_data.py      Kaggle download
├── tests/test_basic.py
└── LICENSE
```

## Notes on the tools

I couldn't install XGBoost, LightGBM, CatBoost, Optuna, imbalanced-learn, shap and statsmodels on the machine I built
this on, so:
- `GradientBoostingClassifier` stands in for XGBoost and `HistGradientBoostingClassifier` for LightGBM. CatBoost has no
  sklearn equivalent; categories are one-hot encoded for every model.
- `RandomizedSearchCV` instead of Optuna. I wrote SMOTE myself (`models.smote`, only runs inside `fit`).
- I wrote TreeSHAP myself too, and a test compares it with brute-force Shapley values (same to 1e-9).
- The odds-ratio CIs come from the inverse Fisher information, and a test checks they get known coefficients back.
- The web page has the pipelines again in JavaScript. A test runs it in Node and compares the risks and SHAP values
  with scikit-learn (difference < 1e-6).
- The FastAPI app and Dockerfile are written but I couldn't run them (no FastAPI there either).

## Limitations

- Small data: 918 heart patients and only 249 strokes, so wide confidence intervals and noisy subgroups.
- Old or unknown data. The heart data is from the 1980s and only referred patients, nobody knows where the stroke data
  comes from, and it doesn't say if the stroke happened before or after the measurements.
- The CVD cleaning removed a group that was sicker than average, and smoking/alcohol are self-reported.
- Not tested in a clinic. No external or prospective validation, no comparison with SCORE2 or Framingham.
- The three risks come from three different groups of people, it's not one model for the same person.

## What I learned

- Probabilities from a model only work for the kind of people it was trained on. The same heart model was fine on its
  own test set and 32 points off at another hospital.
- Class weights and SMOTE make the risks wrong. Moving the threshold gives the same recall without that problem.
- The biggest "improvements" I found were actually data problems (missing BMI, ECG coded differently per hospital).
  Checking for those first changed the models more than tuning.
- With a lot of rows everything is significant. Effect sizes (Cramér's V, rank-biserial r) told me much more than p-values.
- When base rates differ you have to pick one fairness definition, and I think you should say which one you picked.

## Next steps

- Run it again with XGBoost, LightGBM, CatBoost and Optuna when I can install them.
- Recalibrate the heart model per hospital and see how much that fixes.
- Compare with real clinical scores on the same patients.
- Group-specific thresholds as an option in the app.
- Fix obvious blood pressure typos (1400 -> 140) instead of dropping those rows.

## Credits and licences

My code is under the MIT license (`LICENSE`). The MIT license is only for the code. The data keeps the license of
its authors, and I don't claim any of it as mine.

Data
- Heart disease: UCI Machine Learning Repository, collected by Andras Janosi, William Steinbrunn, Matthias Pfisterer
  and Robert Detrano, donated by David W. Aha (1988). CC BY 4.0, https://doi.org/10.24432/C52P4X.
  I changed the data: zeros turned into missing values, 2 duplicate rows removed, `ca` and `thal` dropped, columns
  renamed (notebook 01). The cleaned file `data/processed/heart_clean.csv` is shared under the same CC BY 4.0.
- Stroke: "Stroke Prediction Dataset" by fedesoriano on Kaggle. The page says "Data files © Original Authors" and
  that it is for educational use, so the file is not in this repo.
- CVD: "Cardiovascular Disease dataset" by Svetlana Ulianova on Kaggle. No license is stated, so the file is not in
  this repo either.
- For stroke and CVD the repo only has model outputs for the test patients (predicted risk, had the disease or not,
  sex and age group, with made-up ids) in the page and the Power BI tables. No measurements, no original rows. The
  notebooks show a few rows with `head()` while exploring, like any analysis of a public dataset.

Methods I implemented myself, from these papers
- TreeSHAP: Lundberg, Erion and Lee, "Consistent Individualized Feature Attribution for Tree Ensembles" (2018), and
  Lundberg and Lee, "A Unified Approach to Interpreting Model Predictions" (NeurIPS 2017).
- SMOTE: Chawla, Bowyer, Hall and Kegelmeyer, Journal of Artificial Intelligence Research 16 (2002).
- Corrected resampled t-test: Nadeau and Bengio, "Inference for the Generalization Error", Machine Learning 52 (2003).
- False discovery rate: Benjamini and Hochberg, Journal of the Royal Statistical Society B 57 (1995).
- Decision curves: Vickers and Elkin, Medical Decision Making 26 (2006).
- Fairness trade-off: Kleinberg, Mullainathan and Raghavan, "Inherent Trade-Offs in the Fair Determination of Risk
  Scores" (2017).
- Clinical cut-offs: 2017 ACC/AHA blood pressure guideline (Whelton et al.) and the WHO BMI classes.

Tools
- scikit-learn, pandas, NumPy, SciPy, matplotlib and joblib (BSD-style licenses), Power BI Desktop for the report.
- The web page loads Inter (Rasmus Andersson), Space Grotesk (Florian Karsten) and JetBrains Mono (JetBrains) from
  Google Fonts, all under the SIL Open Font License 1.1. No other outside code, images or icons are used. The charts,
  logo, banner, people picture, background and icons are drawn by my own code (`reports/make_*.py`).
