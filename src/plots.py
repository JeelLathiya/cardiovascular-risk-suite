"""Chart helpers so every figure in the notebooks has the same look.

Colours (Okabe-Ito, colour-blind safe): blue = no disease, orange = disease.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

from features import LABELS
from stats_utils import reliability_table

BLUE, DARK_BLUE, ORANGE, GREEN, PINK, YELLOW = "#56B4E9", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"
GREY, BLACK = "#9a9a9a", "#1a1a1a"
MODEL_COLORS = {"baseline": GREY, "logreg": DARK_BLUE, "random_forest": GREEN,
                "gradient_boosting": PINK, "hist_gb": ORANGE}
DS_NAMES = {"heart": "Heart disease", "stroke": "Stroke", "cardio": "CVD"}
SEQ = LinearSegmentedColormap.from_list("bo", [DARK_BLUE, "#eeeeee", ORANGE])


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Public Sans", "Inter", "DejaVu Sans"] if f in fonts), "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444",
        "axes.labelcolor": BLACK, "text.color": BLACK, "xtick.color": "#444", "ytick.color": "#444",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
    })


def label(c):
    return LABELS.get(c, c.replace("_", " "))


def rate_bars(tab, ax, title, overall=None, color=ORANGE):
    """Disease rate per category with Wilson 95% CI error bars and n under each bar."""
    x = np.arange(len(tab))
    err = np.vstack([tab["rate"] - tab["ci_low"], tab["ci_high"] - tab["rate"]]) * 100
    ax.bar(x, tab["rate"] * 100, color=color, alpha=0.85)
    ax.errorbar(x, tab["rate"] * 100, yerr=err, fmt="none", ecolor=BLACK, capsize=3, lw=1)
    ax.set_xticks(x, [f"{i}\n(n={n:,})" for i, n in zip(tab.index, tab["n"])], fontsize=8)
    if overall is not None:
        ax.axhline(overall * 100, color=GREY, ls="--", lw=1)
    ax.set_ylabel("% with disease")
    ax.set_title(title)


def reliability(ax, y, preds, title, n_bins=10):
    """Predicted vs observed risk per bin (Wilson CI on the observed rate)."""
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1, label="perfect")
    colors = [GREY, DARK_BLUE, ORANGE, GREEN]
    hi = 0
    for (name, p), c in zip(preds.items(), colors):
        t = reliability_table(y, p, n_bins)
        ax.errorbar(t["mean_pred"], t["observed"], yerr=[t["observed"] - t["lo"], t["hi"] - t["observed"]],
                    fmt="o-", color=c, ms=4, lw=1.4, capsize=2, label=name)
        hi = max(hi, t["mean_pred"].max(), t["hi"].max())
    hi = min(1, hi * 1.08)
    ax.set_xlim(0, hi), ax.set_ylim(0, hi)
    ax.set_xlabel("Mean predicted risk"), ax.set_ylabel("Observed rate")
    ax.set_title(title), ax.legend(fontsize=8)


def roc_pr(axes, y, preds, names=None):
    for k, p in preds.items():
        c = MODEL_COLORS.get(k, BLACK)
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, lw=1.5, label=(names or {}).get(k, k))
        axes[1].plot(rec, prec, color=c, lw=1.5)
    axes[0].plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    axes[1].axhline(np.mean(y), ls="--", color=GREY, lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    axes[0].legend(fontsize=8)


def confusion(ax, s, title):
    m = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}\n({m[i, j] / m.sum():.1%})", ha="center", va="center",
                    color="white" if m[i, j] > m.max() * 0.6 else BLACK, fontsize=9)
    ax.set_xticks([0, 1], ["predicted no", "predicted yes"]), ax.set_yticks([0, 1], ["actual no", "actual yes"])
    ax.set_title(title)


def shap_beeswarm(ax, phi, X, top=10, title="SHAP values"):
    """One dot per patient. Colour = feature value (blue low, orange high, grey = category/missing)."""
    cols = phi.abs().mean().sort_values().tail(top).index
    rng = np.random.default_rng(0)
    for i, c in enumerate(cols):
        v = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float) if c in X else np.full(len(phi), np.nan)
        if np.isfinite(v).sum() > 1 and np.nanstd(v) > 0:
            lo, hi = np.nanpercentile(v, [5, 95])
            z = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
            col = np.where(np.isnan(z)[:, None], [[0.6, 0.6, 0.6, 1]], SEQ(np.nan_to_num(z)))
        else:
            col = np.tile([[0.6, 0.6, 0.6, 1]], (len(phi), 1))
        ax.scatter(phi[c], i + rng.uniform(-0.3, 0.3, len(phi)), s=5, c=col, alpha=0.8, linewidths=0)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(range(len(cols)), [label(c) for c in cols])
    ax.set_xlabel("SHAP value (log-odds); blue = low value, orange = high")
    ax.set_title(title)


def waterfall(ax, phi_row, base, x_row, title, top=8):
    """How one patient's prediction is built from the base value, biggest reasons first."""
    s = phi_row.reindex(phi_row.abs().sort_values(ascending=False).index)
    items = list(s.iloc[:top].items())
    if len(s) > top:
        items.append(("other features", s.iloc[top:].sum()))
    cur, names = base, []
    for i, (k, v) in enumerate(items):
        ax.barh(i, v, left=cur, color=ORANGE if v > 0 else DARK_BLUE)
        ax.text(max(cur, cur + v) + 0.03, i, f"{v:+.2f}", va="center", fontsize=8)
        cur += v
        val = x_row[k] if k in x_row.index else None
        if isinstance(val, (float, np.floating)):
            val = "missing" if np.isnan(val) else f"{val:.1f}"
        names.append(label(k) if val is None else f"{label(k)} = {val}")
    ax.set_yticks(range(len(items)), names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(base, color=GREY, lw=1, ls="--")
    ax.set_xlabel(f"log-odds (base {base:.2f} -> patient {cur:.2f})")
    ax.set_title(title)


def group_bars(ax, rep, title):
    x = np.arange(len(rep))
    err = np.vstack([rep["recall"] - rep["recall_ci_low"], rep["recall_ci_high"] - rep["recall"]])
    ax.bar(x - 0.27, rep["recall"], 0.27, color=DARK_BLUE, label="recall")
    ax.errorbar(x - 0.27, rep["recall"], yerr=err, fmt="none", ecolor=BLACK, capsize=2, lw=1)
    ax.bar(x, rep["precision"], 0.27, color=GREEN, label="precision")
    ax.bar(x + 0.27, rep["fpr"], 0.27, color=ORANGE, label="false positive rate")
    ax.set_xticks(x, [f"{g}\n(n={n:,})" for g, n in zip(rep["group"], rep["n"])], fontsize=8)
    ax.set_ylim(0, 1.1), ax.set_title(title)
