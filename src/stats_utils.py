"""Statistics helpers: CIs, tests with effect sizes, VIF, calibration, decision curves, odds ratios."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)


# ---------- proportions ----------

def wilson_ci(k, n, conf=0.95):
    """Wilson score interval for k successes out of n (better than the normal one near 0 or 1)."""
    if n == 0:
        return np.nan, np.nan
    lo, hi = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=conf, method="wilson")
    return float(lo), float(hi)


def rate_table(df, col, target):
    """Disease rate per category with a Wilson 95% CI."""
    g = df.groupby(col, observed=True)[target].agg(n="size", cases="sum")
    g["rate"] = g["cases"] / g["n"]
    ci = [wilson_ci(k, n) for k, n in zip(g["cases"], g["n"])]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return g


# ---------- univariate ----------

def iqr_outliers(s):
    """Tukey rule: below Q1 - 1.5 IQR or above Q3 + 1.5 IQR."""
    s = s.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {"q1": q1, "q3": q3, "low_fence": lo, "high_fence": hi,
            "n_outliers": int(((s < lo) | (s > hi)).sum()), "pct_outliers": float(((s < lo) | (s > hi)).mean())}


def describe_numeric(df, cols):
    rows = []
    for c in cols:
        s = df[c].dropna()
        o = iqr_outliers(s)
        rows.append({"feature": c, "n": len(s), "mean": s.mean(), "median": s.median(), "std": s.std(),
                     "min": s.min(), "max": s.max(), "skew": stats.skew(s), "iqr_outliers": o["n_outliers"],
                     "outlier_%": 100 * o["pct_outliers"]})
    return pd.DataFrame(rows).set_index("feature")


# ---------- bivariate tests ----------

def cramers_v(table):
    """Cramér's V with the usual bias-free chi-square (no Yates correction)."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def categorical_tests(df, cols, target):
    rows = []
    for c in cols:
        t = pd.crosstab(df[c], df[target])
        chi2, p, dof, expected = stats.chi2_contingency(t, correction=False)
        rows.append({"feature": c, "test": "chi-square", "statistic": chi2, "dof": dof, "p": p,
                     "effect": "Cramér's V", "effect_size": cramers_v(t),
                     "min_expected": expected.min()})
    return pd.DataFrame(rows)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled)


def normality_p(s, seed=0):
    """D'Agostino-Pearson test (works for large n; Shapiro is limited to 5000)."""
    s = s.dropna()
    if len(s) > 5000:
        s = s.sample(5000, random_state=seed)
    return float(stats.normaltest(s).pvalue)


def numeric_tests(df, cols, target):
    """Mann-Whitney U (with rank-biserial r) and Welch t-test (with Cohen's d) per feature."""
    rows = []
    for c in cols:
        a = df.loc[df[target] == 1, c].dropna()
        b = df.loc[df[target] == 0, c].dropna()
        u, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
        t, p_t = stats.ttest_ind(a, b, equal_var=False)
        rows.append({"feature": c, "normal_p_cases": normality_p(a), "normal_p_controls": normality_p(b),
                     "mw_U": u, "p_mw": p_u, "rank_biserial": float(2 * u / (len(a) * len(b)) - 1),
                     "welch_t": t, "p_t": p_t, "cohens_d": cohens_d(a, b),
                     "median_cases": a.median(), "median_controls": b.median()})
    return pd.DataFrame(rows)


def bh(pvals):
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    return stats.false_discovery_control(np.asarray(pvals, dtype=float), method="bh")


def vif(X):
    """Variance inflation factor: 1 / (1 - R^2) of each column regressed on the others."""
    X = X.dropna()
    out = {}
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out, name="VIF")


# ---------- model metrics ----------

def ece(y, p, n_bins=10):
    """Expected calibration error, equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def calib_slope_intercept(y, p):
    """Logistic recalibration: slope 1 and intercept 0 = well calibrated, slope < 1 = too extreme."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def threshold_for_recall(y, p, target):
    """Highest threshold that still flags at least `target` of the positives."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    return float(pos[max(int(np.ceil(target * len(pos))) - 1, 0)])


def threshold_for_specificity(y, p, target):
    """Lowest threshold where at least `target` of the negatives are below it (flag = p >= threshold)."""
    neg = np.sort(np.asarray(p)[np.asarray(y) == 0])
    k = int(np.ceil(target * len(neg))) - 1
    return float(np.nextafter(neg[k], np.inf))


def youden_threshold(y, p):
    """Threshold that maximises sensitivity + specificity - 1."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr - fpr))
    return float(min(thr[i], 1.0))


def scores(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    slope, inter = calib_slope_intercept(y, p)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "ece": ece(y, p), "calib_slope": slope, "calib_intercept": inter,
            "recall": recall_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
            "specificity": tn / (tn + fp) if tn + fp else np.nan, "f1": f1_score(y, pred, zero_division=0),
            "flagged": float(pred.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def bootstrap_ci(y, p, metric, n=1000, seed=42):
    """Percentile bootstrap 95% CI of a metric on a fixed set of predictions."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def reliability_table(y, p, n_bins=10):
    """Mean predicted vs observed per quantile bin, with a Wilson CI for the observed rate."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            lo, hi = wilson_ci(y[m].sum(), m.sum())
            rows.append({"mean_pred": p[m].mean(), "observed": y[m].mean(), "n": int(m.sum()), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


# ---------- decision curve ----------

def net_benefit(y, p, thresholds):
    """Net benefit of 'treat if risk >= t' (Vickers & Elkin 2006): TP/n - FP/n * t/(1-t)."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    out = []
    for t in thresholds:
        flag = p >= t
        tp, fp = (flag & (y == 1)).sum(), (flag & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def net_benefit_all(y, thresholds):
    prev = np.mean(y)
    return np.array([prev - (1 - prev) * t / (1 - t) for t in thresholds])


# ---------- odds ratios ----------

def odds_ratios(X, y, names=None):
    """Unpenalised logistic regression with Wald 95% CIs (standard errors from the inverse
    Fisher information). X should already be imputed / encoded; no intercept column needed."""
    X = np.asarray(X, dtype=float)
    lr = LogisticRegression(C=1e8, max_iter=10000).fit(X, y)
    beta = np.r_[lr.intercept_, lr.coef_[0]]
    Xd = np.c_[np.ones(len(X)), X]
    p = lr.predict_proba(X)[:, 1]
    W = p * (1 - p)
    cov = np.linalg.inv(Xd.T @ (Xd * W[:, None]))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    out = pd.DataFrame({"coef": beta, "se": se, "odds_ratio": np.exp(beta),
                        "ci_low": np.exp(beta - 1.96 * se), "ci_high": np.exp(beta + 1.96 * se),
                        "p": 2 * stats.norm.sf(np.abs(z))},
                       index=["intercept"] + list(names if names is not None else range(X.shape[1])))
    return out.drop(index="intercept")
