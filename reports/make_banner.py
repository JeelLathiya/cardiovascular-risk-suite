"""Banner for the README: monitor-style ECG rows from the real heart test risks, in the web page colours.

Run after the notebooks: python reports/make_banner.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_dashboard  # noqa: E402

BG, GREEN, RED, INK, MUTED = "#000000", "#39FF88", "#FF3B3B", "#FFFFFF", "#8A988F"

# one heartbeat, same shape as the web page (x from 0 to 1, y: up is negative)
SHAPE_X = np.array([0, .14, .22, .3, .4, .44, .5, .56, .62, .74, .86, 1.0])
SHAPE_Y = np.array([0, 0, -.12, 0, 0, .05, -1, .08, 0, -.16, 0, 0])


def main():
    crowd = build_dashboard.export_crowd("heart")
    risks, cases = np.array(crowd["p"]), int(sum(crowd["y"]))
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(12.8, 4.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1280)
    ax.set_ylim(400, 0)
    ax.axis("off")
    fig.patch.set_facecolor(BG)

    bw = 44
    for r, base in enumerate([70, 150, 230, 310, 390]):
        depth = 0.45 + 0.55 * ((r * 37) % 5) / 5
        xs, ys = [], []
        for i, p in enumerate(rng.choice(risks, size=1280 // bw + 2)):
            xs += list(i * bw + SHAPE_X * bw)
            ys += list(base + SHAPE_Y * 30 * (0.55 + p) * depth)
        ax.plot(xs, ys, color=GREEN, alpha=0.06 + 0.1 * depth, lw=1.2)

    # the bright beat under the title
    xs, ys = [], []
    for i, p in enumerate(risks[:9]):
        amp = 70 if i == 4 else 28 * (0.5 + p)
        xs += list(640 - 4.5 * 120 + i * 120 + SHAPE_X * 120)
        ys += list(300 + SHAPE_Y * amp)
    ax.plot(xs, ys, color=GREEN, lw=6, alpha=0.18, solid_joinstyle="round")
    ax.plot(xs, ys, color=GREEN, lw=2, solid_joinstyle="round")

    ax.text(640, 105, "Cardiovascular Risk Suite", color=INK, fontsize=38, fontweight="bold", ha="center", va="center")
    ax.text(640, 160, "Heart disease  ·  Stroke  ·  CVD   -   calibrated risk models, SHAP, fairness, a web page and Power BI",
            color=MUTED, fontsize=12.5, ha="center", va="center")
    ax.text(640, 205, f"{len(risks)} heart test patients,", color=INK, fontsize=15, ha="right", va="center")
    ax.text(648, 205, f"{cases}", color=RED, fontsize=15, fontweight="bold", ha="left", va="center")
    ax.text(648 + 11 * len(str(cases)) + 6, 205, "with heart disease", color=INK, fontsize=15, ha="left", va="center")

    out = ROOT / "reports" / "figures" / "banner.png"
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
