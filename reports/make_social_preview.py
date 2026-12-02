"""Social preview image for the GitHub repo (Settings -> Social preview), 1280 x 640.

Left: the project and the three test ROC-AUCs. Right: the real heart test risks with the screening line,
the same picture as Step 4 of the web page.

Run after the notebooks: python reports/make_social_preview.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_dashboard  # noqa: E402

BG, LINE, INK, TEXT, MUTED = "#000000", "#1C2E24", "#FFFFFF", "#B8C4BC", "#8A988F"
GREEN, AMBER, RED = "#39FF88", "#FFA51F", "#FF3B3B"


def main():
    crowd = build_dashboard.export_crowd("heart")
    p, y = np.array(crowd["p"]), np.array(crowd["y"])
    thr = json.loads((ROOT / "models" / "final_config.json").read_text())["heart"]["thresholds"]["screening"]
    caught, missed = int(((p >= thr) & (y == 1)).sum()), int(((p < thr) & (y == 1)).sum())
    summary = json.loads((ROOT / "reports" / "summary.json").read_text())["table"]
    aucs = [row["ROC-AUC (95% CI)"].split()[0] for row in summary]

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(BG)
    t = fig.add_axes([0, 0, 1, 1])
    t.set_xlim(0, 1280)
    t.set_ylim(640, 0)
    t.axis("off")

    t.text(64, 110, "Cardiovascular Risk Suite", color=INK, fontsize=34, fontweight="bold", va="center")
    t.text(64, 170, "Heart disease, stroke and CVD: calibrated risk", color=TEXT, fontsize=16, va="center")
    t.text(64, 202, "models, a screening line and a fairness check", color=TEXT, fontsize=16, va="center")

    for i, (name, auc) in enumerate(zip(["heart", "stroke", "CVD"], aucs)):
        x = 64 + i * 150
        t.text(x, 290, auc, color=GREEN if i == 0 else INK, fontsize=30, fontweight="bold", va="center")
        t.text(x, 330, f"test ROC-AUC\n{name}", color=MUTED, fontsize=11.5, va="top", linespacing=1.4)
    t.plot([64, 560], [410, 410], color=LINE, lw=1.5)
    t.text(64, 445, "Python  /  scikit-learn  /  SHAP  /  JavaScript  /  Power BI", color=TEXT, fontsize=12.5, va="center")
    t.text(64, 575, "github.com/JeelLathiya/cardiovascular-risk-suite", color=MUTED, fontsize=12, va="center")

    # right side: the two risk curves and the screening line
    ax = fig.add_axes([0.5, 0.2, 0.44, 0.58])
    ax.set_facecolor(BG)
    xs = np.linspace(0, 1, 300)
    for grp, color, label in [(0, GREEN, "did not"), (1, AMBER, "had heart disease")]:
        d = gaussian_kde(p[y == grp], bw_method=0.25)(xs) * (y == grp).sum()
        ax.fill_between(xs, d, color=color, alpha=0.25, lw=0)
        ax.plot(xs, d, color=color, lw=2.2, label=label)
    ax.axvline(thr, color=INK, lw=1.6)
    top = ax.get_ylim()[1]
    ax.text(thr - 0.02, top * 0.95, f"missed {missed}", color=RED, fontsize=12, fontweight="bold", ha="right", va="top")
    ax.text(thr + 0.02, top * 0.95, f"caught {caught}", color=AMBER, fontsize=12, fontweight="bold", ha="left", va="top")
    ax.text(thr, top * 1.04, f"screening line {thr:.0%}", color=INK, fontsize=11, ha="center", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=MUTED, fontsize=10)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=LINE)
    ax.set_xlabel(f"predicted risk, {len(p)} heart test patients", color=MUTED, fontsize=11, labelpad=8)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=11)
    for txt in leg.get_texts():
        txt.set_color(TEXT)

    out = ROOT / "reports" / "figures" / "social_preview.png"
    fig.savefig(out, facecolor=BG, metadata={"Software": None})
    plt.close(fig)
    print("wrote", out, f"(caught {caught}, missed {missed})")


if __name__ == "__main__":
    main()
