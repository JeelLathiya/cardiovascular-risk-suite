# Power BI dashboard

A 5-page report on the test patients of all three models (heart disease, stroke, CVD). The numbers come from
the same final models as the notebooks; `src/export_powerbi.py` writes them to small CSV files and the report reads
those.

Open `cardio_dashboard.pbix` in Power BI Desktop (free). If it can't find the data, see "Data folder" below.

## Pages

| Page | What it shows |
|---|---|
| Overview | test KPIs (ROC-AUC, Brier, calibration slope, recall at the screening threshold), what drives the risk (mean SHAP), risk categories, disease rate by group |
| Thresholds and decisions | pick any threshold and see flagged %, recall, specificity, precision and missed patients; recall/specificity/precision curves; decision curve |
| Calibration and fairness | predicted vs observed risk, test metrics with bootstrap CIs, recall and false positive rate by sex and age group |
| Patients | every test patient, riskiest first, with the result (caught / missed / false alarm) and main reason; the chart shows the top 5 SHAP reasons of the riskiest patient, or of any row you click |
| Models | cross-validated ROC-AUC, PR-AUC and Brier for all 5 models, and how the final one was picked |

The dataset buttons at the top right are synced across all pages.

![Overview](screenshots/01_overview.jpg)
![Thresholds and decisions](screenshots/02_thresholds.jpg)
![Calibration and fairness](screenshots/03_calibration_fairness.jpg)
![Patients](screenshots/04_patients.jpg)
![Models](screenshots/05_models.jpg)

## Data model

```
datasets (1 row per dataset) ──< patients ──< reasons
         └──< shap_importance, test_metrics, calibration, decision_curve,
              cv_results, disease_rates, fairness
Threshold, Threshold Axis   disconnected what-if tables (1-99%)
```

- `patients`: 14,915 test patients (dataset, made-up ID, predicted risk, had disease, sex, age group, category).
  No raw measurements are stored.
- `reasons`: top 5 SHAP values per patient (grouped by original feature, log-odds).
- There are two threshold tables on purpose. The slicer uses `Threshold`; the curves use `Threshold Axis`.
  If both used the same table, picking a threshold would cut the curves down to one point.

## Measures worth knowing

- `Threshold Used` - the slicer value if exactly one is picked, otherwise the screening threshold from training.
- `Flagged`, `Caught`, `Missed`, `False Alarms`, `Recall`, `Specificity`, `Precision` - all follow `Threshold Used`.
- `Recall At`, `Specificity At`, `Precision At` - the same, but for every point of the threshold axis.
- `Reason Patient` - the clicked patient, or the riskiest one when nothing is clicked. `Reason Impact` and
  `Reason Title` follow it, so the chart always shows exactly one patient and never adds up SHAP values of
  different patients.
- `Driver Colour`, `Rate Colour`, `Result Colour` - conditional colours (fx > field value).

57 measures in total, all in the `Key Measures` table.

## Checking the numbers

`check_values.md` has the values computed in Python. With no threshold picked, the Thresholds page must show
exactly these, for example heart disease: threshold 40.3%, flagged 61.4%, recall 86.3%, specificity 69.5%,
precision 77.9%, 14 missed. I checked all three datasets and they match.

## Data folder

The report reads the CSV files from one folder, set in the `DataFolder` parameter. If you clone the repo to a
different place: Home > Transform data > Edit parameters > set `DataFolder` to the full path of `powerbi\data\`
(with the `\` at the end), then Refresh.

## Rebuilding from scratch

```bash
python src/export_powerbi.py                               # powerbi/data/*.csv + check_values.md
python powerbi/build_report.py "D:\path\to\repo\powerbi\data\\"   # powerbi/pbip/ (Power BI project)
```

Then open `powerbi/pbip/cardio_report.pbip` in Power BI Desktop, click Refresh, and File > Save as > `.pbix`.
`build_report.py` writes the semantic model as TMDL and the report layout as JSON, so the whole report is
in plain text and easy to diff.

## Colours

The report uses only shades of green on a dark forest background. The rule is simple: the brighter the green,
the higher the risk or the more important the value. The web page keeps its own black monitor look.

| Use | Colour |
|---|---|
| Page / cards / borders | `#07130E` / `#0D1F17` / `#1D3A2C` |
| Page background | dark forest with one faint heartbeat line at the bottom (`ecg_background.png`, drawn by `build_report.py`) |
| Titles / body text / secondary text | `#ECFDF5` / `#C9E4D3` / `#86A894` |
| Brightest mint: the dot before the title, one key number per page, high risk, raises risk, top 3 drivers | `#86EFAC` |
| Bright green: had the disease, caught (dim `#1E4D33` = missed) | `#4ADE80` |
| Medium green: medium risk, predicted | `#22C55E` |
| Dark green: low risk, lowers risk | `#2F855A` |
| Deep green: did not have the disease, false alarms (dim `#163828` = cleared) | `#2F6E4E` |
| Lime: neutral series (model, observed, recall, CV scores) | `#A3E635` |

The colours live in `theme.json` and at the top of `build_report.py`.
