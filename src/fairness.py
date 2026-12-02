import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stats_utils import ece, wilson_ci


def _order(g):
    # "<50" before "50-59" before "60+"
    return (not str(g).startswith("<"), str(g))


def group_report(y, p, group, thr):
    """Per group: size, base rate, mean risk, ROC-AUC, recall, precision, FPR and ECE at one threshold."""
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    rows = []
    for g in sorted(pd.unique(group), key=_order):
        m = group == g
        yg, pg = y[m], p[m]
        flag = pg >= thr
        tp, fp = int((flag & (yg == 1)).sum()), int((flag & (yg == 0)).sum())
        fn = int((~flag & (yg == 1)).sum())
        rec_lo, rec_hi = wilson_ci(tp, tp + fn)
        rows.append({
            "group": g, "n": int(m.sum()), "cases": int(yg.sum()),
            "observed_rate": yg.mean(), "mean_predicted": pg.mean(),
            "roc_auc": roc_auc_score(yg, pg) if 0 < yg.sum() < len(yg) else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan, "recall_ci_low": rec_lo, "recall_ci_high": rec_hi,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "fpr": fp / (yg == 0).sum() if (yg == 0).any() else np.nan,
            "flagged": flag.mean(), "ece": ece(yg, pg),
        })
    out = pd.DataFrame(rows)
    out["calib_gap"] = out["mean_predicted"] - out["observed_rate"]
    return out
