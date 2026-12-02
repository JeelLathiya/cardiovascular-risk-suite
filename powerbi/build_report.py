"""Write the Power BI report as a Power BI Project (PBIP): data model, DAX measures and 5 pages.

    python src/export_powerbi.py          # the CSV tables in powerbi/data/
    python powerbi/build_report.py  [path to powerbi/data on the PC that opens the report]

Open powerbi/pbip/cardio_report.pbip in Power BI Desktop, click Refresh, then File > Save as > .pbix
if you want one file. The generator idea (and the helper code) comes from my churn project.
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "pbip"
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else str((HERE / "data").resolve()) + os.sep

# dark green: forest page, only shades of green. Brighter green = more risk / more important.
BG, SURFACE, SURFACE2, LINE = "#07130E", "#0D1F17", "#12291F", "#1D3A2C"
INK, TEXT, SOFT_INK, FAINT = "#ECFDF5", "#C9E4D3", "#86A894", "#5F7F6C"
HIGH, MED, LOW, ACCENT = "#86EFAC", "#22C55E", "#2F855A", "#A3E635"
# bright green = had the disease, dark green = did not (dim versions for missed / cleared)
SICK, WELL, SICK_DIM, WELL_DIM = "#4ADE80", "#2F6E4E", "#1E4D33", "#163828"
GRID, LIGHT = LINE, FAINT
KM = "Key Measures"
NAME = "cardio_report"

# ---------------------------------------------------------------- semantic model (TMDL)

# table -> [(column name in the model, csv column, type)]
TABLES = {
    "datasets": [("dataset", "dataset", "string"), ("name", "name", "string"), ("model", "model", "string"),
                 ("calibration", "calibration", "string"), ("train_patients", "train_patients", "int64"),
                 ("test_patients", "test_patients", "int64"), ("prevalence", "prevalence", "double"),
                 ("screening_threshold", "screening_threshold", "double"), ("rule_in_threshold", "rule_in_threshold", "double"),
                 ("order", "order", "int64")],
    "patients": [("dataset", "dataset", "string"), ("Patient", "patient_id", "string"), ("Risk", "risk", "double"),
                 ("had_disease", "had_disease", "int64"), ("Sex", "sex", "string"), ("Age group", "age_group", "string"),
                 ("Category", "category", "string")],
    "reasons": [("Patient", "patient_id", "string"), ("rank", "rank", "int64"), ("Feature", "feature", "string"),
                ("shap", "shap", "double")],
    "shap_importance": [("dataset", "dataset", "string"), ("Feature", "feature", "string"),
                        ("mean_abs_shap", "mean_abs_shap", "double")],
    "test_metrics": [("dataset", "dataset", "string"), ("Metric", "metric", "string"), ("Test value", "value", "double"),
                     ("95% CI low", "ci_low", "double"), ("95% CI high", "ci_high", "double")],
    "calibration": [("dataset", "dataset", "string"), ("Risk group", "bin", "int64"), ("predicted", "predicted", "double"),
                    ("observed", "observed", "double"), ("ci_low", "ci_low", "double"), ("ci_high", "ci_high", "double"),
                    ("patients", "patients", "int64")],
    "decision_curve": [("dataset", "dataset", "string"), ("Threshold %", "threshold_pct", "int64"),
                       ("model", "model", "double"), ("treat_all", "treat_all", "double")],
    "cv_results": [("dataset", "dataset", "string"), ("Model", "model", "string"), ("roc_auc_mean", "roc_auc_mean", "double"),
                   ("roc_auc_std", "roc_auc_std", "double"), ("pr_auc_mean", "pr_auc_mean", "double"),
                   ("pr_auc_std", "pr_auc_std", "double"), ("brier_mean", "brier_mean", "double"),
                   ("brier_std", "brier_std", "double")],
    "disease_rates": [("dataset", "dataset", "string"), ("Feature", "feature", "string"), ("feature_order", "feature_order", "int64"),
                      ("Group", "group", "string"), ("Patients", "patients", "int64"), ("Disease rate", "disease_rate", "double"),
                      ("CI low", "ci_low", "double"), ("CI high", "ci_high", "double")],
    "fairness": [("dataset", "dataset", "string"), ("By", "by", "string"), ("Group", "group", "string"),
                 ("Patients", "patients", "int64"), ("Cases", "cases", "int64"), ("Observed rate", "observed_rate", "double"),
                 ("Mean predicted", "mean_predicted", "double"), ("ROC-AUC", "roc_auc", "double"), ("Recall", "recall", "double"),
                 ("Precision", "precision", "double"), ("False positive rate", "false_positive_rate", "double"),
                 ("Source", "source", "string")],
}
FORMATS = {"Risk": "0.0%", "Disease rate": "0.0%", "CI low": "0.0%", "CI high": "0.0%", "Test value": "0.000",
           "95% CI low": "0.000", "95% CI high": "0.000", "Observed rate": "0.0%", "Mean predicted": "0.0%",
           "ROC-AUC": "0.00", "Recall": "0%", "Precision": "0%", "False positive rate": "0%", "prevalence": "0.0%",
           "screening_threshold": "0.0%", "rule_in_threshold": "0.0%"}
M_TYPES = {"string": "type text", "int64": "Int64.Type", "double": "type number"}

# what-if tables: one for the slicer, one for the x-axis of the curves (if both were the same
# table, picking a threshold in the slicer would cut the curves down to one point)
PARAMS = {
    "Threshold": ("Threshold %", "GENERATESERIES ( 1, 99, 1 )"),
    "Threshold Axis": ("Threshold axis %", "GENERATESERIES ( 1, 99, 1 )"),
}


# name -> (DAX, format string)
MEASURES = {
    "Threshold Used": ("""
IF (
    HASONEVALUE ( 'Threshold'[Threshold %] ),
    SELECTEDVALUE ( 'Threshold'[Threshold %] ) / 100,
    MAX ( datasets[screening_threshold] )
)""", "0.0%"),
    "Threshold Source": ("""IF ( HASONEVALUE ( 'Threshold'[Threshold %] ), "your threshold", "screening threshold (from training data)" )""", None),
    "Patients": ("COUNTROWS ( patients )", "#,0"),
    "Cases": ("CALCULATE ( COUNTROWS ( patients ), patients[had_disease] = 1 ) + 0", "#,0"),
    "Healthy": ("[Patients] - [Cases]", "#,0"),
    "Prevalence": ("DIVIDE ( [Cases], [Patients] )", "0.0%"),
    "Flagged": ("""
VAR t = [Threshold Used]
RETURN COUNTROWS ( FILTER ( patients, patients[Risk] >= t ) ) + 0""", "#,0"),
    "Caught": ("""
VAR t = [Threshold Used]
RETURN COUNTROWS ( FILTER ( patients, patients[Risk] >= t && patients[had_disease] = 1 ) ) + 0""", "#,0"),
    "Missed": ("[Cases] - [Caught]", "#,0"),
    "False Alarms": ("[Flagged] - [Caught]", "#,0"),
    "Correctly Cleared": ("[Healthy] - [False Alarms]", "#,0"),
    "Recall": ("DIVIDE ( [Caught], [Cases] )", "0.0%"),
    "Specificity": ("DIVIDE ( [Correctly Cleared], [Healthy] )", "0.0%"),
    "Precision": ("DIVIDE ( [Caught], [Flagged] )", "0.0%"),
    "Flagged %": ("DIVIDE ( [Flagged], [Patients] )", "0.0%"),
    "Flagged per Case Found": ("DIVIDE ( [Flagged], [Caught] )", "0.0"),
    "Recall At": ("""
VAR t = SELECTEDVALUE ( 'Threshold Axis'[Threshold axis %] ) / 100
VAR caught = COUNTROWS ( FILTER ( patients, patients[Risk] >= t && patients[had_disease] = 1 ) ) + 0
RETURN DIVIDE ( caught, [Cases] )""", "0%"),
    "Specificity At": ("""
VAR t = SELECTEDVALUE ( 'Threshold Axis'[Threshold axis %] ) / 100
VAR alarms = COUNTROWS ( FILTER ( patients, patients[Risk] >= t && patients[had_disease] = 0 ) ) + 0
RETURN DIVIDE ( [Healthy] - alarms, [Healthy] )""", "0%"),
    "Precision At": ("""
VAR t = SELECTEDVALUE ( 'Threshold Axis'[Threshold axis %] ) / 100
VAR flagged = COUNTROWS ( FILTER ( patients, patients[Risk] >= t ) ) + 0
VAR caught = COUNTROWS ( FILTER ( patients, patients[Risk] >= t && patients[had_disease] = 1 ) ) + 0
RETURN DIVIDE ( caught, flagged )""", "0%"),
    "Recall At Screening": ("""
VAR t = MAX ( datasets[screening_threshold] )
RETURN DIVIDE ( COUNTROWS ( FILTER ( patients, patients[Risk] >= t && patients[had_disease] = 1 ) ) + 0, [Cases] )""", "0.0%"),
    "Low Risk": ("""CALCULATE ( COUNTROWS ( patients ), patients[Category] = "low" ) + 0""", "#,0"),
    "Medium Risk": ("""CALCULATE ( COUNTROWS ( patients ), patients[Category] = "medium" ) + 0""", "#,0"),
    "High Risk": ("""CALCULATE ( COUNTROWS ( patients ), patients[Category] = "high" ) + 0""", "#,0"),
    "Disease In High": ("""DIVIDE ( CALCULATE ( [Cases], patients[Category] = "high" ), [High Risk] )""", "0%"),
    "Disease In Low": ("""DIVIDE ( CALCULATE ( [Cases], patients[Category] = "low" ), [Low Risk] )""", "0%"),
    "Result": ("""
VAR t = [Threshold Used]
VAR p = MAX ( patients[Risk] )
VAR y = MAX ( patients[had_disease] )
RETURN
    IF (
        HASONEVALUE ( patients[Patient] ),
        SWITCH ( TRUE (), p >= t && y = 1, "Caught", p >= t, "False alarm", y = 1, "Missed", "Correctly cleared" )
    )""", None),
    "Result Colour": ("""SWITCH ( [Result], "Caught", "#173B27", "Missed", "#2B2E1C", "False alarm", "#12302A", "#0F2219" )""", None),
    "Main Reason": ("""
VAR f = CALCULATE ( MAX ( reasons[Feature] ), reasons[rank] = 1 )
VAR v = CALCULATE ( MAX ( reasons[shap] ), reasons[rank] = 1 )
RETURN IF ( NOT ISBLANK ( f ), f & IF ( v > 0, " (raises risk)", " (lowers risk)" ) )""", None),
    # the clicked patient, or the riskiest one when nothing is clicked (so the chart is never empty)
    "Reason Patient": ("""
IF (
    HASONEVALUE ( patients[Patient] ),
    VALUES ( patients[Patient] ),
    MAXX ( TOPN ( 1, patients, patients[Risk], DESC, patients[Patient], ASC ), patients[Patient] )
)""", None),
    "Reason Impact": ("""
VAR pid = [Reason Patient]
RETURN CALCULATE ( SUM ( reasons[shap] ), reasons[Patient] = pid )""", "+0.00;-0.00"),
    "Reason Title": ("""
VAR pid = [Reason Patient]
RETURN IF (
    HASONEVALUE ( patients[Patient] ),
    "Why " & pid & " got this risk (top 5 SHAP reasons)",
    "Why " & pid & ", the riskiest patient, got this risk (top 5 SHAP reasons)"
)""", None),
    "Reason Colour": (f"""IF ( [Reason Impact] > 0, "{HIGH}", "{LOW}" )""", None),
    "Mean |SHAP|": ("SUM ( shap_importance[mean_abs_shap] )", "0.00"),
    "Driver Colour": (f"""
VAR r = RANKX ( ALL ( shap_importance[Feature] ), [Mean |SHAP|], , DESC )
RETURN IF ( r <= 3, "{HIGH}", "{ACCENT}" )""", None),
    "Group Disease Rate": ("AVERAGE ( disease_rates[Disease rate] )", "0%"),
    "Average Rate": ("MAX ( datasets[prevalence] )", "0.0%"),
    "Rate Colour": (f"""
VAR r = [Group Disease Rate]
VAR baseline = [Average Rate]
RETURN SWITCH ( TRUE (), r >= baseline * 1.25, "{HIGH}", r <= baseline * 0.75, "{LOW}", "{MED}" )""", None),
    "Feature Title": ("""SELECTEDVALUE ( disease_rates[Feature] ) & ": disease rate by group (all patients)\"""", None),
    "Test ROC-AUC": ("""CALCULATE ( MAX ( test_metrics[Test value] ), test_metrics[Metric] = "ROC-AUC" )""", "0.000"),
    "Test Brier": ("""CALCULATE ( MAX ( test_metrics[Test value] ), test_metrics[Metric] = "Brier score" )""", "0.000"),
    "Calibration Slope": ("""CALCULATE ( MAX ( test_metrics[Test value] ), test_metrics[Metric] = "Calibration slope" )""", "0.00"),
    "Model Info": ("""MAX ( datasets[model] ) & "  ·  calibration: " & MAX ( datasets[calibration] )""", None),
    "Predicted": ("AVERAGE ( calibration[predicted] )", "0%"),
    "Observed": ("AVERAGE ( calibration[observed] )", "0%"),
    "Net Benefit Model": ("AVERAGE ( decision_curve[model] )", "0.000"),
    "Net Benefit Treat All": ("AVERAGE ( decision_curve[treat_all] )", "0.000"),
    "Net Benefit Treat None": ("IF ( NOT ISEMPTY ( decision_curve ), 0 )", "0.000"),
    "CV Brier": ("AVERAGE ( cv_results[brier_mean] )", "0.0000"),
    "CV ROC-AUC": ("AVERAGE ( cv_results[roc_auc_mean] )", "0.000"),
    "CV PR-AUC": ("AVERAGE ( cv_results[pr_auc_mean] )", "0.000"),
    "Group Recall": ("AVERAGE ( fairness[Recall] )", "0%"),
    "Group False Positive Rate": ("AVERAGE ( fairness[False positive rate] )", "0%"),
    "Group Observed": ("AVERAGE ( fairness[Observed rate] )", "0.0%"),
    "Group Predicted": ("AVERAGE ( fairness[Mean predicted] )", "0.0%"),
    "Fairness Source": (""""Groups from: " & MAX ( fairness[Source] ) & ", screening threshold\"""", None),
    "Zero": ("0", "0%"),
    "One": ("1", "0%"),
}


def tmdl_table(name, cols):
    q = f"'{name}'" if " " in name else name
    lines = [f"table {q}", ""]
    for col, src, typ in cols:
        cq = f"'{col}'" if any(ch in col for ch in " %|.-") else col
        lines += [f"\tcolumn {cq}", f"\t\tdataType: {typ}"]
        if col in FORMATS:
            lines.append(f"\t\tformatString: {FORMATS[col]}")
        if name == "datasets" and col == "name":
            lines.append("\t\tsortByColumn: order")
        lines += ["\t\tsummarizeBy: none", f"\t\tsourceColumn: {src}", ""]
    if name == "patients":
        # 0.05-wide risk bands for the histogram
        lines += ["\tcolumn 'Risk band' = FLOOR ( patients[Risk], 0.05 )", "\t\tdataType: double",
                  "\t\tformatString: 0%", "\t\tsummarizeBy: none", "",
                  "\tcolumn 'Had disease' = IF ( patients[had_disease] = 1, \"Yes\", \"No\" )", "\t\tdataType: string",
                  "\t\tsummarizeBy: none", ""]
    types = ", ".join(f'{{"{src}", {M_TYPES[typ]}}}' for _, src, typ in cols)
    renames = ", ".join(f'{{"{src}", "{col}"}}' for col, src, _ in cols if col != src)
    lines += [f"\tpartition {q} = m", "\t\tmode: import", "\t\tsource =", "\t\t\t\tlet",
              f'\t\t\t\t    Source = Csv.Document(File.Contents(DataFolder & "{name}.csv"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
              "\t\t\t\t    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),",
              # en-US so 0.385 stays 0.385 on PCs that use a comma for decimals
              f'\t\t\t\t    Typed = Table.TransformColumnTypes(Headers, {{{types}}}, "en-US"),',
              f"\t\t\t\t    Renamed = Table.RenameColumns(Typed, {{{renames}}})" if renames else "\t\t\t\t    Renamed = Typed",
              "\t\t\t\tin", "\t\t\t\t    Renamed", ""]
    return "\n".join(lines)


def tmdl_param(name, col, series):
    return "\n".join([f"table '{name}'", "", f"\tcolumn '{col}'", "\t\tdataType: int64", "\t\tformatString: 0",
                      "\t\tsummarizeBy: none", "\t\tisNameInferred", f"\t\tsourceColumn: [{col}]", "",
                      f"\tpartition '{name}' = calculated", "\t\tmode: import",
                      f'\t\tsource = SELECTCOLUMNS ( {series}, "{col}", [Value] )', ""])


def tmdl_measures():
    lines = [f"table '{KM}'", ""]
    for name, (dax, fmt) in MEASURES.items():
        q = f"'{name}'" if any(ch in name for ch in " %|.-,") else name
        if "\n" in dax:
            lines.append(f"\tmeasure {q} =")
            lines += ["\t\t\t" + ln for ln in dax.strip().splitlines()]
        else:
            lines.append(f"\tmeasure {q} = {dax}")
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines.append("")
    lines += ["\tcolumn x", "\t\tdataType: string", "\t\tisHidden", "\t\tsummarizeBy: none", "\t\tsourceColumn: x", "",
              f"\tpartition '{KM}' = m", "\t\tmode: import", "\t\tsource = #table(type table [x = text], {})", ""]
    return "\n".join(lines)






def write_model(root):
    d = root / f"{NAME}.SemanticModel"
    (d / "definition" / "tables").mkdir(parents=True, exist_ok=True)
    (d / "definition.pbism").write_text(json.dumps({"version": "4.0", "settings": {}}, indent=2))
    (d / "definition" / "database.tmdl").write_text("database\n\tcompatibilityLevel: 1567\n")
    names = list(TABLES) + list(PARAMS) + [KM]
    refs = "\n".join(f"ref table '{n}'" if " " in n else f"ref table {n}" for n in names)
    (d / "definition" / "model.tmdl").write_text(
        "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: en-US\n"
        "\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n" + refs + "\n")
    path = DATA_DIR.replace('"', "")
    (d / "definition" / "expressions.tmdl").write_text(
        f'expression DataFolder = "{path}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n')
    for name, cols in TABLES.items():
        (d / "definition" / "tables" / f"{name}.tmdl").write_text(tmdl_table(name, cols))
    for name, (col, series) in PARAMS.items():
        (d / "definition" / "tables" / f"{name}.tmdl").write_text(tmdl_param(name, col, series))
    (d / "definition" / "tables" / f"{KM}.tmdl").write_text(tmdl_measures())
    rel = []
    for i, t in enumerate(["patients", "shap_importance", "test_metrics", "calibration", "decision_curve", "cv_results",
                           "disease_rates", "fairness"], start=1):
        rel += [f"relationship r{i}", f"\tfromColumn: {t}.dataset", "\ttoColumn: datasets.dataset", ""]
    rel += ["relationship r_reasons", "\tfromColumn: reasons.Patient", "\ttoColumn: patients.Patient", ""]
    (d / "definition" / "relationships.tmdl").write_text("\n".join(rel))


# ---------------------------------------------------------------- layout (1920 x 1080 pages)

SLICER = (1376, 22, 520, 66)
HEADER = (24, 8, 1300, 104)


def kpi_row(x0, width, n, y=124, h=128, gap=20):
    w = (width - gap * (n - 1)) / n
    return [(round(x0 + i * (w + gap)), y, round(w), h) for i in range(n)]


_ov, _th = kpi_row(24, 1872, 6), kpi_row(494, 1402, 6)
PAGES = {
    "overview": {"header": HEADER, **{f"kpi{i + 1}": r for i, r in enumerate(_ov)},
                 "drivers": (24, 272, 620, 788), "donut": (664, 272, 600, 400), "info": (664, 692, 600, 110),
                 "in_high": (664, 822, 290, 238), "in_low": (974, 822, 290, 238),
                 "feature": (1284, 272, 612, 92), "rates": (1284, 384, 612, 676)},
    "thresholds": {"header": HEADER, "threshold": (24, 124, 450, 120), "howto": (24, 264, 450, 796),
                   **{f"t{i + 1}": r for i, r in enumerate(_th)},
                   "curve": (494, 272, 920, 388), "outcomes": (1434, 272, 462, 388), "dca": (494, 680, 1402, 380)},
    "calibration": {"header": HEADER, "calib": (24, 124, 700, 460), "metrics": (744, 124, 560, 460),
                    "source": (1324, 124, 572, 100), "notes": (1324, 244, 572, 340),
                    "by_sex": (24, 604, 560, 456), "by_age": (604, 604, 560, 456), "fair_table": (1184, 604, 712, 456)},
    "patients": {"header": HEADER, "table": (24, 124, 700, 936), "reasons": (744, 124, 1152, 456),
                 "histogram": (744, 600, 1152, 460)},
    "models": {"header": HEADER, "cv": (24, 124, 920, 460), "brier": (964, 124, 932, 460),
               "notes": (24, 604, 920, 456), "data": (964, 604, 932, 456)},
}
TITLES = {"overview": "Overview", "thresholds": "Thresholds and decisions", "calibration": "Calibration and fairness",
          "patients": "Patients", "models": "Models"}

# ---------------------------------------------------------------- report (report.json)

def lit(v):
    if isinstance(v, bool):
        s = "true" if v else "false"
    elif isinstance(v, int):
        s = f"{v}L"
    elif isinstance(v, float):
        s = f"{v}D"
    else:
        s = "'" + str(v).replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": s}}}


def solid(c):
    return {"solid": {"color": lit(c)}}


def measure_expr(name):
    return {"expr": {"Measure": {"Expression": {"SourceRef": {"Entity": KM}}, "Property": name}}}


def C(table, col):
    return ("col", table, col)


def M(name):
    return ("measure", KM, name)


class Query:
    """Builds the prototypeQuery and the projections for one visual."""

    def __init__(self):
        self.alias, self.select = {}, []

    def src(self, table):
        if table not in self.alias:
            self.alias[table] = f"t{len(self.alias)}"
        return self.alias[table]

    def expr(self, f):
        kind, table, name = f
        key = "Measure" if kind == "measure" else "Column"
        return {key: {"Expression": {"SourceRef": {"Source": self.src(table)}}, "Property": name}}

    def ref(self, f):
        kind, table, name = f
        qr = f"{table}.{name}"
        if qr not in [s["Name"] for s in self.select]:
            self.select.append({**self.expr(f), "Name": qr})
        return qr

    def build(self, roles, order=None):
        proj = {role: [{"queryRef": self.ref(f)} for f in fields] for role, fields in roles.items()}
        q = {"Version": 2, "From": [{"Name": a, "Entity": t, "Type": 0} for t, a in self.alias.items()],
             "Select": self.select}
        if order:
            f, desc = order
            q["OrderBy"] = [{"Direction": 2 if desc else 1, "Expression": self.expr(f)}]
        q["From"] = [{"Name": a, "Entity": t, "Type": 0} for t, a in self.alias.items()]
        return proj, q


class Page:
    def __init__(self, key):
        self.key, self.visuals, self.links, self.z = key, [], [], 0

    def add(self, vid, vtype, roles=None, order=None, objects=None, title=None, subtitle=None, rect=None,
            filters=None, extra=None, vc=None, names=None):
        x, y, w, h = rect or PAGES[self.key][vid]
        self.z += 1
        sv = {"visualType": vtype, "drillFilterOtherVisuals": True}
        if roles:
            proj, q = Query().build(roles, order)
            sv["projections"], sv["prototypeQuery"] = proj, q
            if names:
                sv["columnProperties"] = {f"{t}.{c}": {"displayName": n}
                                          for (_, t, c), n in names.items()}
        sv["objects"] = objects or {}
        vco = {"visualHeader": [{"properties": {"show": lit(False)}}]}
        if title:
            t = {"show": lit(True), "fontColor": solid(INK), "fontSize": lit(14.0)}
            t["text"] = measure_expr(title[1]) if isinstance(title, tuple) else lit(title)
            vco["title"] = [{"properties": t}]
        else:
            vco["title"] = [{"properties": {"show": lit(False)}}]
        if subtitle:
            vco["subTitle"] = [{"properties": {"show": lit(True), "text": lit(subtitle), "fontColor": solid(SOFT_INK),
                                               "fontSize": lit(11.0)}}]
        vco["padding"] = [{"properties": {"top": lit(14.0), "bottom": lit(10.0), "left": lit(16.0), "right": lit(14.0)}}]
        vco.update(vc or {})
        sv["vcObjects"] = vco
        if extra:
            sv.update(extra)
        name = f"{self.key}_{vid}".replace("-", "_")
        cfg = {"name": name, "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": self.z * 1000, "width": w, "height": h}}],
               "singleVisual": sv}
        self.visuals.append({"config": json.dumps(cfg), "filters": json.dumps(filters or []),
                             "x": x, "y": y, "z": self.z * 1000, "width": w, "height": h})
        return name


def fill_by(measure):
    # "fx > Field value" colouring: every bar takes its colour from a measure
    return {"dataPoint": [{"properties": {"fill": {"solid": {"color": measure_expr(measure)}}},
                           "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}}]}


def series_colours(pairs):
    return [{"properties": {"fill": solid(c)}, "selector": {"metadata": f"{KM}.{m}"}} for m, c in pairs]


def labels(show=True, size=10.0, colour=SOFT_INK):
    return [{"properties": {"show": lit(show), "fontSize": lit(size), "color": solid(colour)}}]


def card_objects(size=30.0):
    return {"labels": [{"properties": {"color": solid(INK), "fontSize": lit(size), "labelDisplayUnits": lit(1.0)}}],
            "categoryLabels": [{"properties": {"show": lit(True), "color": solid(SOFT_INK), "fontSize": lit(12.0)}}]}


def text_box(page, vid, paragraphs):
    runs = []
    for i, (txt, style) in enumerate(paragraphs):
        if style == "h":
            ts = {"fontWeight": "bold", "fontSize": "16pt", "color": INK, "fontFamily": "Segoe UI Semibold"}
        else:
            ts = {"fontSize": "12pt", "color": TEXT}
        runs.append({"textRuns": [{"value": txt, "textStyle": ts}]})
        if i < len(paragraphs) - 1:
            runs.append({"textRuns": [{"value": "", "textStyle": {"fontSize": "6pt"}}]})
    page.add(vid, "textbox", objects={"general": [{"properties": {"paragraphs": runs}}]})


def in_filter(table, col, values, alias="f"):
    vals = [[{"Literal": {"Value": f"{v}L" if isinstance(v, int) else "'" + v + "'"}}] for v in values]
    return {"Version": 2, "From": [{"Name": alias, "Entity": table, "Type": 0}],
            "Where": [{"Condition": {"In": {"Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": alias}},
                                                                         "Property": col}}], "Values": vals}}}]}


def dataset_slicer(page):
    return page.add("dataset", "slicer", {"Values": [C("datasets", "name")]}, rect=SLICER, objects={
        "data": [{"properties": {"mode": lit("Basic")}}],
        "general": [{"properties": {"orientation": lit(1.0), "outlineWeight": lit(0.0),
                                    "filter": {"filter": in_filter("datasets", "name", ["Heart disease"])}}}],
        "selection": [{"properties": {"singleSelect": lit(True), "strictSingleSelect": lit(True), "selectAllCheckboxEnabled": lit(False)}}],
        "header": [{"properties": {"show": lit(False)}}],
        "items": [{"properties": {"fontColor": solid(INK), "background": solid(SURFACE), "textSize": lit(13.0),
                                  "outline": lit("None")}}],
    }, extra={"syncGroup": {"groupName": "dataset", "fieldChanges": True, "filterChanges": True}})


def kpi(page, vid, measure, size=30.0, colour=INK):
    objects = card_objects(size)
    objects["labels"][0]["properties"]["color"] = solid(colour)
    return page.add(vid, "card", {"Values": [M(measure)]}, objects=objects)


def axis(show=True, margin=None):
    cat = {"show": lit(show), "labelColor": solid(SOFT_INK), "fontSize": lit(11.0), "showAxisTitle": lit(False)}
    if margin:
        cat["maxMarginFactor"] = lit(float(margin))
    return {"categoryAxis": [{"properties": cat}],
            "valueAxis": [{"properties": {"show": lit(show), "labelColor": solid(SOFT_INK), "fontSize": lit(10.0),
                                          "showAxisTitle": lit(False), "gridlineColor": solid(GRID)}}]}




def table_style(size=12.0):
    return {"columnHeaders": [{"properties": {"backColor": solid(SURFACE2), "fontColor": solid(SOFT_INK), "fontSize": lit(size),
                                              "bold": lit(True), "wordWrap": lit(True)}}],
            "values": [{"properties": {"fontSize": lit(size), "fontColorPrimary": solid(INK), "fontColorSecondary": solid(INK),
                                       "backColorPrimary": solid(SURFACE), "backColorSecondary": solid("#0F2219")}}],
            "grid": [{"properties": {"rowPadding": lit(6.0), "gridHorizontalColor": solid(GRID), "gridVertical": lit(False)}}],
            "total": [{"properties": {"totals": lit(False)}}]}




def header(page, subtitle):
    # a bright green dot, then the name in white
    head = {"fontWeight": "bold", "fontSize": "16pt", "color": INK, "fontFamily": "Segoe UI Semibold"}
    runs = [{"textRuns": [{"value": "\u25CF  ", "textStyle": {**head, "color": HIGH, "fontSize": "12pt"}},
                          {"value": "Cardiovascular Risk Suite", "textStyle": head},
                          {"value": "   " + TITLES[page.key].upper(), "textStyle": {**head, "color": SOFT_INK, "fontSize": "11pt"}}]},
            {"textRuns": [{"value": "", "textStyle": {"fontSize": "6pt"}}]},
            {"textRuns": [{"value": subtitle, "textStyle": {"fontSize": "12pt", "color": TEXT}}]}]
    page.add("header", "textbox", objects={"general": [{"properties": {"paragraphs": runs}}]})


def by_filter(value, fid):
    return [{"name": fid, "expression": {"Column": {"Expression": {"SourceRef": {"Entity": "fairness"}}, "Property": "By"}},
             "filter": in_filter("fairness", "By", [value]), "type": "Categorical", "howCreated": 1}]


def legend(pos="Top"):
    return {"legend": [{"properties": {"show": lit(True), "position": lit(pos), "labelColor": solid(SOFT_INK), "fontSize": lit(10.0)}}]}


def line_style(markers=True):
    return {"lineStyles": [{"properties": {"strokeWidth": lit(3.0), "showMarker": lit(markers)}}]}


def build_pages(notes):
    pages = []

    # 1. overview ----------------------------------------------------------------------------
    p = Page("overview")
    header(p, "Test patients of the chosen dataset. Not medical advice - a learning project.")
    dataset_slicer(p)
    for vid, m in zip([f"kpi{i}" for i in range(1, 7)],
                      ["Patients", "Prevalence", "Test ROC-AUC", "Test Brier", "Calibration Slope", "Recall At Screening"]):
        kpi(p, vid, m, colour=HIGH if m == "Prevalence" else INK)
    p.add("drivers", "clusteredBarChart", {"Category": [C("shap_importance", "Feature")], "Y": [M("Mean |SHAP|")]},
          order=(M("Mean |SHAP|"), True), title="What drives the risk",
          subtitle="Mean |SHAP| on test patients (log-odds). Brightest green = top 3.",
          objects={**fill_by("Driver Colour"), "labels": labels(), **axis()})
    p.add("donut", "donutChart", {"Y": [M("Low Risk"), M("Medium Risk"), M("High Risk")]},
          title="Risk categories of test patients",
          subtitle="low < screening threshold <= medium < rule-in threshold <= high",
          objects={"dataPoint": series_colours([("Low Risk", LOW), ("Medium Risk", MED), ("High Risk", HIGH)]),
                   **legend("Right"), "labels": [{"properties": {"labelStyle": lit("Category, percent of total"), "color": solid(SOFT_INK)}}]})
    p.add("info", "card", {"Values": [M("Model Info")]}, objects=card_objects(15.0), title="Final model")
    p.add("in_high", "card", {"Values": [M("Disease In High")]}, objects=card_objects(30.0),
          title="High-risk group", names={M("Disease In High"): "had the disease"})
    p.add("in_low", "card", {"Values": [M("Disease In Low")]}, objects=card_objects(30.0),
          title="Low-risk group", names={M("Disease In Low"): "had the disease"})
    p.add("feature", "slicer", {"Values": [C("disease_rates", "Feature")]}, objects={
        "data": [{"properties": {"mode": lit("Dropdown")}}],
        "selection": [{"properties": {"singleSelect": lit(True), "strictSingleSelect": lit(True)}}],
        "header": [{"properties": {"show": lit(True), "text": lit("Pick a feature"), "fontColor": solid(INK)}}]})
    p.add("rates", "clusteredColumnChart", {"Category": [C("disease_rates", "Group")], "Y": [M("Group Disease Rate")]},
          order=(M("Group Disease Rate"), True), title=("measure", "Feature Title"),
          subtitle="Bright green = 25% or more above the average rate, dark green = 25% or more below",
          objects={**fill_by("Rate Colour"), "labels": labels(), **axis()})
    pages.append(p)

    # 2. thresholds --------------------------------------------------------------------------
    p = Page("thresholds")
    header(p, "Pick a threshold and see what it means on the test patients.")
    dataset_slicer(p)
    # no default selection: with nothing picked every measure uses the screening threshold
    p.add("threshold", "slicer", {"Values": [C("Threshold", "Threshold %")]}, objects={
        "data": [{"properties": {"mode": lit("Dropdown")}}],
        # single select on a dropdown auto-picks the first value (1%), so keep it multi
        "selection": [{"properties": {"singleSelect": lit(False), "strictSingleSelect": lit(False),
                                      "selectAllCheckboxEnabled": lit(False)}}],
        "header": [{"properties": {"show": lit(True), "fontColor": solid(INK), "textSize": lit(13.0),
                                   "text": lit("Threshold % (empty = screening threshold)")}}],
        "items": [{"properties": {"fontColor": solid(INK), "textSize": lit(13.0)}}]})
    text_box(p, "howto", [("How to read this page", "h"),
                          ("With no threshold picked, every number uses the screening threshold. It was chosen on the "
                           "training data so that 90% (heart) or 80% (stroke, CVD) of sick patients are flagged.", "p"),
                          ("Lower threshold: fewer missed patients, more false alarms. In screening a missed patient "
                           "usually costs more than one extra test.", "p"),
                          ("The decision curve shows when the model beats treating everyone or no one: the lime line "
                           "must be above both.", "p")])
    for vid, m in zip([f"t{i}" for i in range(1, 7)],
                      ["Threshold Used", "Flagged %", "Recall", "Specificity", "Precision", "Missed"]):
        kpi(p, vid, m, 26.0, HIGH if m == "Missed" else INK)
    p.add("curve", "lineChart", {"Category": [C("Threshold Axis", "Threshold axis %")],
                                 "Y": [M("Recall At"), M("Specificity At"), M("Precision At")]},
          title="Recall, specificity and precision for every threshold (%)",
          subtitle="Test patients", objects={"dataPoint": series_colours([("Recall At", HIGH), ("Specificity At", LOW),
                                                                          ("Precision At", ACCENT)]),
                                             **line_style(False), **legend(), **axis()})
    p.add("outcomes", "donutChart", {"Y": [M("Caught"), M("Missed"), M("False Alarms"), M("Correctly Cleared")]},
          title="Test patients at this threshold", subtitle="Caught / missed sick patients, false alarms, correctly cleared",
          objects={"dataPoint": series_colours([("Caught", SICK), ("Missed", SICK_DIM), ("False Alarms", WELL),
                                                ("Correctly Cleared", WELL_DIM)]),
                   **legend("Bottom"), "labels": [{"properties": {"labelStyle": lit("Data value")}}]})
    p.add("dca", "lineChart", {"Category": [C("decision_curve", "Threshold %")],
                               "Y": [M("Net Benefit Model"), M("Net Benefit Treat All"), M("Net Benefit Treat None")]},
          title="Decision curve: net benefit vs threshold probability (%)",
          subtitle="Net benefit = TP/n - FP/n x t/(1-t). The model is useful where its line is above both others.",
          objects={"dataPoint": series_colours([("Net Benefit Model", ACCENT), ("Net Benefit Treat All", HIGH),
                                                ("Net Benefit Treat None", LIGHT)]),
                   "lineStyles": [{"properties": {"strokeWidth": lit(3.0)}}], **legend(),
                   **axis(), "valueAxis": [{"properties": {"start": lit(-0.05), "labelColor": solid(SOFT_INK),
                                                           "showAxisTitle": lit(False), "gridlineColor": solid(GRID)}}]})
    pages.append(p)

    # 3. calibration and fairness ------------------------------------------------------------
    p = Page("calibration")
    header(p, "Does 30% mean 30 in 100? And does the model work the same for every group?")
    dataset_slicer(p)
    p.add("calib", "lineChart", {"Category": [C("calibration", "Risk group")], "Y": [M("Predicted"), M("Observed")]},
          title="Calibration on the test set", subtitle="Groups from low to high predicted risk. Close lines = honest risks.",
          objects={"dataPoint": series_colours([("Predicted", MED), ("Observed", ACCENT)]), **line_style(), **legend(),
                   **axis()})
    p.add("metrics", "tableEx", {"Values": [C("test_metrics", "Metric"), C("test_metrics", "Test value"),
                                            C("test_metrics", "95% CI low"), C("test_metrics", "95% CI high")]},
          title="Final model on the test set", subtitle="95% bootstrap intervals (1,000 resamples)", objects=table_style())
    p.add("source", "card", {"Values": [M("Fairness Source")]}, objects=card_objects(13.0))
    text_box(p, "notes", notes["calibration"])
    p.add("by_sex", "clusteredColumnChart", {"Category": [C("fairness", "Group")],
                                             "Y": [M("Group Recall"), M("Group False Positive Rate")]},
          title="By sex: recall and false positive rate", filters=by_filter("Sex", "fsex"),
          objects={"dataPoint": series_colours([("Group Recall", ACCENT), ("Group False Positive Rate", HIGH)]),
                   "labels": labels(), **legend(), **axis()})
    p.add("by_age", "clusteredColumnChart", {"Category": [C("fairness", "Group")],
                                             "Y": [M("Group Recall"), M("Group False Positive Rate")]},
          title="By age group: recall and false positive rate", filters=by_filter("Age group", "fage"),
          objects={"dataPoint": series_colours([("Group Recall", ACCENT), ("Group False Positive Rate", HIGH)]),
                   "labels": labels(), **legend(), **axis()})
    p.add("fair_table", "tableEx", {"Values": [C("fairness", "By"), C("fairness", "Group"), C("fairness", "Patients"),
                                               C("fairness", "Observed rate"), C("fairness", "Mean predicted"),
                                               C("fairness", "ROC-AUC"), C("fairness", "Recall"), C("fairness", "Precision")]},
          title="All groups", subtitle="Observed vs mean predicted = calibration by group", objects=table_style(11.0))
    pages.append(p)

    # 4. patients ----------------------------------------------------------------------------
    p = Page("patients")
    header(p, "Test patients, riskiest first. Patient IDs are made up; no raw measurements are stored.")
    dataset_slicer(p)
    widths = [("patients.Patient", 80.0), ("patients.Risk", 72.0), ("patients.Category", 82.0),
              ("patients.Had disease", 76.0), (f"{KM}.Result", 110.0), (f"{KM}.Main Reason", 236.0)]
    table = p.add("table", "tableEx", {"Values": [C("patients", "Patient"), C("patients", "Risk"), C("patients", "Category"),
                                                  C("patients", "Had disease"), M("Result"), M("Main Reason")]},
                  order=(C("patients", "Risk"), True), title="Test patients",
                  subtitle="Result at the screening threshold. Click a row to see its top 5 reasons.",
                  objects={**table_style(12.0),
                           "values": table_style(12.0)["values"] + [
                               {"properties": {"backColor": {"solid": {"color": measure_expr("Result Colour")}}},
                                "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                             "metadata": f"{KM}.Result"}}],
                           "columnWidth": [{"properties": {"value": lit(w)}, "selector": {"metadata": m}} for m, w in widths]})
    reasons = p.add("reasons", "clusteredBarChart", {"Category": [C("reasons", "Feature")], "Y": [M("Reason Impact")]},
                    order=(M("Reason Impact"), True), title=("measure", "Reason Title"),
                    subtitle="Click any patient on the left to see theirs. Bright green pushes the risk up, dark green pushes it down (log-odds).",
                    objects={**fill_by("Reason Colour"), "labels": labels(True, 11.0, INK), **axis()})
    hist = p.add("histogram", "columnChart", {"Category": [C("patients", "Risk band")], "Y": [M("Healthy"), M("Cases")]},
                 title="Predicted risk of all test patients",
                 subtitle="5% bands. Bright green = had the disease, dark green = did not.",
                 objects={"dataPoint": series_colours([("Healthy", WELL), ("Cases", SICK)]), **legend(), **axis()})
    p.links = [(table, reasons, 1), (table, hist, 3)]
    pages.append(p)

    # 5. models ------------------------------------------------------------------------------
    p = Page("models")
    header(p, "Five models, same cross-validation folds (training data only).")
    dataset_slicer(p)
    p.add("cv", "clusteredBarChart", {"Category": [C("cv_results", "Model")], "Y": [M("CV ROC-AUC"), M("CV PR-AUC")]},
          order=(M("CV ROC-AUC"), True), title="Ranking: cross-validated ROC-AUC and PR-AUC",
          subtitle="The dummy model shows the floor (ROC-AUC 0.5, PR-AUC = prevalence)",
          objects={"dataPoint": series_colours([("CV ROC-AUC", ACCENT), ("CV PR-AUC", LOW)]), "labels": labels(True, 9.0),
                   **legend(), **axis(margin=40)})
    p.add("brier", "clusteredBarChart", {"Category": [C("cv_results", "Model")], "Y": [M("CV Brier")]},
          order=(M("CV Brier"), False), title="Brier score (lower is better) - the selection metric",
          subtitle="Rewards good ranking and honest probabilities together",
          objects={"dataPoint": series_colours([("CV Brier", ACCENT)]), "labels": labels(True, 10.0), **axis(margin=40)})
    text_box(p, "notes", notes["models"])
    p.add("data", "tableEx", {"Values": [C("datasets", "name"), C("datasets", "train_patients"), C("datasets", "test_patients"),
                                         C("datasets", "prevalence"), C("datasets", "model"), C("datasets", "calibration"),
                                         C("datasets", "screening_threshold"), C("datasets", "rule_in_threshold")]},
          title="Final model for the chosen dataset", subtitle="Thresholds were chosen on training data",
          objects=table_style(11.0), names={
              C("datasets", "name"): "Dataset", C("datasets", "train_patients"): "Train",
              C("datasets", "test_patients"): "Test", C("datasets", "prevalence"): "Prevalence",
              C("datasets", "model"): "Model", C("datasets", "calibration"): "Calibration",
              C("datasets", "screening_threshold"): "Screening cut-off", C("datasets", "rule_in_threshold"): "Rule-in cut-off"})
    pages.append(p)
    return pages


def notes_text():
    import pandas as pd
    cv = pd.read_csv(HERE / "data" / "cv_results.csv")
    ds = pd.read_csv(HERE / "data" / "datasets.csv").set_index("dataset")
    best = {n: g[g.model != "Dummy (prior)"].nsmallest(1, "brier_mean").iloc[0] for n, g in cv.groupby("dataset")}
    return {
        "calibration": [("What to look for", "h"),
                        ("Calibration: the green (predicted) and lime (observed) lines should lie on top of each other.", "p"),
                        ("Fairness: when one group has far fewer sick people (women for heart disease, young people for "
                         "stroke), one shared threshold gives that group a lower recall even if the risks are equally "
                         "accurate. That is a choice to make on purpose, not a bug to hide.", "p")],
        "models": [("How the final model was picked", "h"),
                   ("Lowest cross-validated Brier score; if the two best were not significantly different "
                    "(corrected resampled t-test), the simpler one won.", "p"),
                   (f"Lowest CV Brier: heart {best['heart']['model']} ({best['heart']['brier_mean']:.4f}), stroke "
                    f"{best['stroke']['model']} ({best['stroke']['brier_mean']:.4f}), CVD {best['cardio']['model']} "
                    f"({best['cardio']['brier_mean']:.4f}).", "p"),
                   (f"Final: heart {ds.loc['heart', 'model']}, stroke {ds.loc['stroke', 'model']}, CVD "
                    f"{ds.loc['cardio', 'model']} (after tuning and the t-test, see Step 8 of notebooks 02-04).", "p")],
    }


def make_background(path):
    """1920x1080 page background: plain charcoal with a very faint heartbeat line near the bottom."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1920)
    ax.set_ylim(1080, 0)
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    # slightly lighter at the top so the page is not one flat block
    yy = np.linspace(0, 1, 270)[:, None] * np.ones((1, 4))
    img = np.zeros(yy.shape + (4,))
    img[..., :3] = 1.0
    img[..., 3] = 0.025 * (1 - yy)
    ax.imshow(img, extent=(0, 1920, 1080, 0), aspect="auto", interpolation="bilinear", zorder=0)
    shape_x = np.array([0, .14, .22, .3, .4, .44, .5, .56, .62, .74, .86, 1.0])
    shape_y = np.array([0, 0, -.12, 0, 0, .05, -1, .08, 0, -.16, 0, 0])
    xs, ys, bw = [], [], 160
    for i in range(1920 // bw + 1):
        xs += list(i * bw + shape_x * bw)
        ys += list(1052 + shape_y * 22)
    ax.plot(xs, ys, color=SOFT_INK, alpha=0.12, lw=1.2, zorder=1)
    ax.set_xlim(0, 1920)
    ax.set_ylim(1080, 0)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def write_report(root, pages):
    rep = root / f"{NAME}.Report"
    res = rep / "StaticResources" / "RegisteredResources"
    res.mkdir(parents=True, exist_ok=True)
    (rep / "definition.pbir").write_text(json.dumps(
        {"version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}}, indent=2))
    shutil.copy(HERE / "theme.json", res / "cardio_theme.json")
    make_background(res / "ecg_background.png")
    items = [{"name": "cardio_theme.json", "path": "cardio_theme.json", "type": 201},
             {"name": "ecg_background.png", "path": "ecg_background.png", "type": 100}]
    sections = []
    for i, p in enumerate(pages):
        image = {"name": lit("ecg_background.png"), "scaling": lit("Fill"),
                 "url": {"expr": {"ResourcePackageItem": {"PackageName": "RegisteredResources", "PackageType": 1,
                                                          "ItemName": "ecg_background.png"}}}}
        bg = {"background": [{"properties": {"color": solid(BG), "image": {"image": image}, "transparency": lit(0.0)}}],
              "outspace": [{"properties": {"color": solid(BG)}}]}
        rel = [{"source": s, "target": t, "type": typ} for s, t, typ in p.links]
        sections.append({"name": f"section_{p.key}", "displayName": TITLES[p.key], "displayOption": 1, "ordinal": i,
                         "width": 1920, "height": 1080, "filters": "[]", "visualContainers": p.visuals,
                         "config": json.dumps({"objects": bg, "relationships": rel})})
    cfg = {"version": "5.59", "themeCollection": {"customTheme": {"name": "cardio_theme.json", "version": "5.59", "type": 1}},
           "activeSectionIndex": 0, "linguisticSchemaSyncVersion": 0,
           "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": 1},
           "objects": {"section": [{"properties": {"verticalAlignment": lit("Top")}}]}}
    report = {"config": json.dumps(cfg), "layoutOptimization": 0,
              "resourcePackages": [{"resourcePackage": {"disabled": False, "items": items, "name": "RegisteredResources", "type": 1}}],
              "sections": sections}
    (rep / "report.json").write_text(json.dumps(report, indent=2))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    (OUT / f"{NAME}.pbip").write_text(json.dumps(
        {"version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
         "settings": {"enableAutoRecovery": True}}, indent=2))
    (OUT / ".gitignore").write_text("**/.pbi/localSettings.json\\n**/.pbi/cache.abf\\n")
    write_model(OUT)
    pages = build_pages(notes_text())
    write_report(OUT, pages)
    n = sum(len(p.visuals) for p in pages)
    print(f"wrote {OUT} with {len(pages)} pages, {n} visuals and {len(MEASURES)} measures, data folder: {DATA_DIR}")


if __name__ == "__main__":
    main()
