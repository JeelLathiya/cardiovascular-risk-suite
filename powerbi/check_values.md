# Values the Power BI report should show

Computed in Python by `src/export_powerbi.py` from the same CSV files. Use them to check the DAX measures.

| Dataset | Test patients | Prevalence (test) | Screening threshold | Flagged | Recall | Specificity | Precision | Missed |
|---|---|---|---|---|---|---|---|---|
| Heart disease | 184 | 55.4% | 40.3% | 61.4% | 86.3% | 69.5% | 77.9% | 14 |
| Stroke | 1,022 | 4.9% | 5.6% | 28.6% | 80.0% | 74.1% | 13.7% | 10 |
| CVD | 13,709 | 49.5% | 37.5% | 58.0% | 80.4% | 63.8% | 68.5% | 1,332 |

Risk categories (test patients):

| Dataset | low | medium | high |
|---|---|---|---|
| Heart disease | 71 | 46 | 67 |
| Stroke | 730 | 167 | 125 |
| CVD | 5,752 | 3,811 | 4,146 |
