"""Every heart test patient as a small person icon, sorted by the model's risk and cut by the screening line.

Amber = had heart disease, green = did not, dim = sent home healthy, red ring = sick but missed.
Writes reports/figures/crowd.svg and .png (needs rsvg-convert).

Run after the notebooks: python reports/make_crowd.py
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_dashboard  # noqa: E402

W, H, ROWS = 1600, 800, 8
X0, Y0, PX, PY = 82, 214, 65, 52
BG, GRID, INK, TEXT, MUTED = "#000000", "#0B1A12", "#FFFFFF", "#B8C4BC", "#8A988F"
SICK, WELL, MISS = "#FFA51F", "#39FF88", "#FF3B3B"
FONT = 'font-family="Inter"'

def heart(cx, cy, r, fill):
    return (f'<path d="M{cx} {cy + r * 0.9} C{cx - r * 1.3} {cy} {cx - r * 1.1} {cy - r} {cx - r * 0.5} {cy - r} '
            f'C{cx - r * 0.15} {cy - r} {cx} {cy - r * 0.7} {cx} {cy - r * 0.45} C{cx} {cy - r * 0.7} {cx + r * 0.15} {cy - r} '
            f'{cx + r * 0.5} {cy - r} C{cx + r * 1.1} {cy - r} {cx + r * 1.3} {cy} {cx} {cy + r * 0.9} Z" fill="{fill}"/>')

def icon(x, y, colour, op, ring):
    o = []
    if ring:
        o.append(f'<circle cx="{x}" cy="{y + 18}" r="25" fill="none" stroke="{MISS}" stroke-width="2.5"/>')
    o.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{colour}" opacity="{op}"/>')
    o.append(f'<path d="M{x - 13} {y + 40} L{x - 13} {y + 22} Q{x - 13} {y + 11} {x} {y + 11} Q{x + 13} {y + 11} {x + 13} {y + 22} L{x + 13} {y + 40} Z" fill="{colour}" opacity="{op}"/>')
    o.append(heart(x, y + 23, 4.5, "#000"))
    return "".join(o)

def main():
    c = build_dashboard.export_crowd("heart")
    p, y = np.array(c["p"]), np.array(c["y"]).astype(int)
    thr = json.loads((ROOT / "models/final_config.json").read_text())["heart"]["thresholds"]["screening"]
    o = np.argsort(p, kind="stable"); p, y = p[o], y[o]
    f = p >= thr
    n = dict(missed=int((~f & (y == 1)).sum()), cleared=int((~f & (y == 0)).sum()), false=int((f & (y == 0)).sum()), found=int((f & (y == 1)).sum()))
    low = int((~f).sum())
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="{BG}"/>',
         *[f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="{GRID}"/>' for gx in range(0, W, 40)],
         *[f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="{GRID}"/>' for gy in range(0, H, 40)],
         f'<text x="64" y="74" {FONT} font-size="40" font-weight="700" fill="{INK}">Who gets a follow-up test?</text>',
         f'<text x="66" y="108" {FONT} font-size="18" fill="{MUTED}">Every one of the {len(p)} heart test patients, sorted by the risk the model gave them.</text>',
         f'<line x1="64" y1="166" x2="1520" y2="166" stroke="{MUTED}" stroke-width="2"/><path d="M1520 159 L1534 166 L1520 173 Z" fill="{MUTED}"/>',
         f'<text x="64" y="154" {FONT} font-size="14" fill="{MUTED}">lower risk</text><text x="1534" y="154" {FONT} font-size="14" fill="{MUTED}" text-anchor="end">higher risk</text>']
    for i in range(len(p)):
        col, row = divmod(i, ROWS)
        x, yy = X0 + col * PX, Y0 + row * PY
        sick = y[i] == 1
        s.append(icon(x, yy, SICK if sick else WELL, 1 if (f[i] or sick) else 0.45, sick and not f[i]))
    col, row = divmod(low, ROWS)
    gx = X0 + col * PX - PX / 2
    top, bot = Y0 - 22, Y0 + ROWS * PY - 4
    sy = Y0 + row * PY - 16
    s.append(f'<path d="M{gx + PX} {top} L{gx + PX} {sy} L{gx} {sy} L{gx} {bot}" fill="none" stroke="{INK}" stroke-width="3" stroke-dasharray="8 6"/>')
    s.append(f'<text x="{gx + PX + 10}" y="{top + 2}" {FONT} font-size="15" font-weight="600" fill="{INK}">screening line: risk {thr:.0%} or more gets a follow-up test</text>')
    ly = Y0 + ROWS * PY + 56
    L, R = (X0 + gx) / 2, (gx + X0 + 22 * PX) / 2
    for x, big, small, col in [(L - 130, n["missed"], "sick, missed (red ring)", MISS), (L + 120, n["cleared"], "healthy, sent home", WELL),
                               (R - 200, n["false"], "healthy, one extra test", WELL), (R + 170, n["found"], f"sick, found ({n['found'] / (n['found'] + n['missed']):.0%})", SICK)]:
        s.append(f'<text x="{x}" y="{ly}" {FONT} font-size="34" font-weight="700" fill="{col}" text-anchor="middle">{big}</text>'
                 f'<text x="{x}" y="{ly + 26}" {FONT} font-size="15" fill="{TEXT}" text-anchor="middle">{small}</text>')
    fy = H - 30
    s += [f'<circle cx="72" cy="{fy - 6}" r="7" fill="{SICK}"/><text x="88" y="{fy}" {FONT} font-size="15" fill="{TEXT}">had heart disease</text>',
          f'<circle cx="250" cy="{fy - 6}" r="7" fill="{WELL}"/><text x="266" y="{fy}" {FONT} font-size="15" fill="{TEXT}">did not</text>',
          f'<text x="1536" y="{fy}" {FONT} font-size="15" fill="{TEXT}" text-anchor="end">The line was picked on training data to catch 90% of sick patients. On the test set it finds {n["found"]} of {n["found"] + n["missed"]}.</text></svg>']
    out = ROOT / "reports" / "figures" / "crowd.svg"; out.write_text("\n".join(s))
    subprocess.run(["rsvg-convert", "-o", str(out.with_suffix(".png")), str(out)], check=True); print("saved", out.with_suffix(".png"), n)


if __name__ == "__main__":
    main()
