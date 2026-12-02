"""Picture of what the heart model does, with the real heart test numbers.

Patients in hospital gowns walk along a heartbeat line, sorted by the risk the model gave them. The heart on each
gown is amber if they had heart disease and green if not, and the bubble shows the risk of a real test patient
from that group. Everyone past the screening line gets a follow-up test with the cardiologist.
Writes reports/figures/cartoon.svg and .png (needs rsvg-convert).

Run after the notebooks: python reports/make_cartoon.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_dashboard  # noqa: E402

W, H, FLOOR = 1600, 700, 500
BG, GRID, EDGE, INK, TEXT, MUTED = "#000000", "#0B1A12", "#1C2E24", "#FFFFFF", "#B8C4BC", "#8A988F"
SICK, WELL, MISS = "#FFA51F", "#39FF88", "#FF3B3B"
GOWN, GOWN_DARK = "#C9D6CF", "#9FB1A7"
FONT = 'font-family="Inter"'
SKINS = ["#F1C27D", "#8D5524", "#FFDBAC", "#C68642", "#E0AC69", "#6B3E26"]
HAIRS = ["#2B1B12", "#111111", "#7A4B2A", "#4A3123", "#B8B8B8", "#111111"]
_n = [0]


def heart(cx, cy, r, fill, stroke=None):
    d = (f"M{cx} {cy + r * 0.9} C{cx - r * 1.3} {cy} {cx - r * 1.1} {cy - r} {cx - r * 0.5} {cy - r} "
         f"C{cx - r * 0.15} {cy - r} {cx} {cy - r * 0.7} {cx} {cy - r * 0.45} C{cx} {cy - r * 0.7} {cx + r * 0.15} {cy - r} "
         f"{cx + r * 0.5} {cy - r} C{cx + r * 1.1} {cy - r} {cx + r * 1.3} {cy} {cx} {cy + r * 0.9} Z")
    extra = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
    return f'<path d="{d}" fill="{fill}"{extra}/>'


def patient(x, sick, walk=0, mirror=False, ring=None):
    """A patient in a hospital gown with a glowing heart on the chest."""
    k = _n[0]
    _n[0] += 1
    skin, hair = SKINS[k % len(SKINS)], HAIRS[k % len(HAIRS)]
    colour = SICK if sick else WELL
    hip, top = FLOOR - 58, FLOOR - 136
    o = [f'<g transform="translate({x} 0) scale({-1 if mirror else 1} 1) translate({-x} 0)">',
         f'<ellipse cx="{x}" cy="{FLOOR + 3}" rx="30" ry="5" fill="#000" opacity="0.6"/>']
    for dx in ([-7, 7] if not walk else [-16, 14]):     # bare legs under the gown, slippers
        o.append(f'<line x1="{x + dx * 0.3}" y1="{hip}" x2="{x + dx}" y2="{FLOOR - 6}" stroke="{skin}" stroke-width="10" stroke-linecap="round"/>')
        o.append(f'<ellipse cx="{x + dx + 4}" cy="{FLOOR - 3}" rx="10" ry="5" fill="#E8EEEA"/>')
    for side in (-1, 1):                                # short gown sleeves and arms
        hx, hy = x + side * (22 + 4 * walk), top + 58 - 6 * walk * (side > 0)
        o.append(f'<line x1="{x + side * 14}" y1="{top + 10}" x2="{hx}" y2="{hy}" stroke="{skin}" stroke-width="9" stroke-linecap="round"/>')
        o.append(f'<path d="M{x + side * 12} {top + 2} L{x + side * 26} {top + 18} L{x + side * 18} {top + 26} Z" fill="{GOWN_DARK}"/>')
    # gown: wider at the bottom, little dots like a real hospital gown
    o.append(f'<path d="M{x - 15} {top} L{x + 15} {top} L{x + 24} {hip + 8} Q{x} {hip + 14} {x - 24} {hip + 8} Z" fill="{GOWN}"/>')
    o += [f'<circle cx="{x + dx}" cy="{top + dy}" r="1.6" fill="{GOWN_DARK}"/>'
          for dx, dy in [(-10, 58), (8, 64), (-4, 72), (12, 50), (-14, 40)]]
    o.append(f'<path d="M{x - 7} {top} L{x} {top + 9} L{x + 7} {top} Z" fill="{skin}"/>')
    # the heart on the chest, with a soft glow
    o.append(f'<circle cx="{x}" cy="{top + 30}" r="15" fill="{colour}" opacity="0.18"/>')
    o.append(heart(x, top + 30, 9, colour, ring))
    # head
    hx, hy = x, top - 18
    o.append(f'<rect x="{hx - 5}" y="{hy + 10}" width="10" height="10" fill="{skin}"/>')
    if k % 3 == 1:
        o.append(f'<ellipse cx="{hx - 6}" cy="{hy + 7}" rx="13" ry="18" fill="{hair}"/>')
    o.append(f'<circle cx="{hx}" cy="{hy}" r="15" fill="{skin}"/>')
    o.append(f'<path d="M{hx - 15.5} {hy - 1} Q{hx - 14} {hy - 18} {hx} {hy - 16} Q{hx + 15} {hy - 17} {hx + 15.5} {hy - 2} '
             f'Q{hx + 6} {hy - 9} {hx - 15.5} {hy - 1} Z" fill="{hair}"/>')
    o.append(f'<circle cx="{hx + 7}" cy="{hy + 2}" r="1.8" fill="#1A1A1A"/>')
    o.append(f'<rect x="{x - 24}" y="{top + 54}" width="7" height="4" rx="1" fill="#FFFFFF"/>')   # wristband
    o.append("</g>")
    return "\n".join(o)


def doctor(x):
    """Cardiologist in a white coat with a stethoscope, facing the patients."""
    skin, hair = "#C68642", "#111111"
    hip, top = FLOOR - 58, FLOOR - 140
    o = [f'<ellipse cx="{x}" cy="{FLOOR + 3}" rx="32" ry="5" fill="#000" opacity="0.6"/>']
    for dx in (-8, 8):
        o.append(f'<line x1="{x + dx * 0.4}" y1="{hip}" x2="{x + dx}" y2="{FLOOR - 6}" stroke="#2F3A4A" stroke-width="13" stroke-linecap="round"/>')
        o.append(f'<ellipse cx="{x + dx - 4}" cy="{FLOOR - 3}" rx="11" ry="5" fill="#111"/>')
    o.append(f'<line x1="{x}" y1="{top + 12}" x2="{x - 30}" y2="{top + 52}" stroke="#F4F7F5" stroke-width="12" stroke-linecap="round"/>')
    o.append(f'<path d="M{x - 18} {top} L{x + 18} {top} L{x + 22} {hip + 12} L{x - 22} {hip + 12} Z" fill="#F4F7F5"/>')
    o.append(f'<path d="M{x - 6} {top} L{x} {top + 30} L{x + 6} {top} Z" fill="{WELL}" opacity="0.8"/>')
    o.append(f'<path d="M{x - 9} {top + 2} Q{x - 14} {top + 34} {x - 2} {top + 40}" fill="none" stroke="#33414F" stroke-width="3"/>')
    o.append(f'<circle cx="{x - 2}" cy="{top + 42}" r="4" fill="#9AA7B2"/>')
    # clipboard with a heartbeat
    o.append(f'<rect x="{x - 52}" y="{top + 38}" width="26" height="32" rx="3" fill="#FFFFFF"/>')
    o.append(f'<path d="M{x - 49} {top + 56} L{x - 43} {top + 56} L{x - 40} {top + 46} L{x - 36} {top + 64} L{x - 33} {top + 56} L{x - 29} {top + 56}" '
             f'fill="none" stroke="#0E7A3E" stroke-width="2"/>')
    o.append(f'<circle cx="{x - 31}" cy="{top + 54}" r="6" fill="{skin}"/>')
    hx, hy = x, top - 18
    o.append(f'<rect x="{hx - 5}" y="{hy + 10}" width="10" height="10" fill="{skin}"/>')
    o.append(f'<circle cx="{hx}" cy="{hy}" r="15" fill="{skin}"/>')
    o.append(f'<path d="M{hx - 15.5} {hy - 1} Q{hx - 14} {hy - 18} {hx} {hy - 16} Q{hx + 15} {hy - 17} {hx + 15.5} {hy - 2} '
             f'Q{hx - 6} {hy - 9} {hx - 15.5} {hy - 1} Z" fill="{hair}"/>')
    o.append(f'<circle cx="{hx - 7}" cy="{hy + 2}" r="1.8" fill="#1A1A1A"/>')
    return "\n".join(o)


def bubble(x, risk, colour):
    y = FLOOR - 200
    return (f'<rect x="{x - 30}" y="{y - 16}" width="60" height="26" rx="13" fill="#0A0F0C" stroke="{colour}" stroke-width="1.5"/>'
            f'<path d="M{x - 5} {y + 10} L{x} {y + 17} L{x + 5} {y + 10} Z" fill="{colour}"/>'
            f'<text x="{x}" y="{y + 3}" {FONT} font-size="13" font-weight="600" fill="{INK}" text-anchor="middle">{risk:.0%}</text>')


def floor_beat(x_spike):
    """The floor is one long heartbeat line, with the big beat at the screening line."""
    pts, x = [], 0
    while x < W:
        if x <= x_spike - 60 < x + 60:
            x = x_spike - 60
            pts += [(x, 0), (x + 30, 0), (x + 45, -14), (x + 52, 0), (x + 56, 6), (x + 60, -70), (x + 66, 20), (x + 72, 0)]
            x += 120
        else:
            pts += [(x, 0), (x + 40, 0), (x + 48, -4), (x + 54, 0)]
            x += 60
    return " ".join(f"{'M' if i == 0 else 'L'}{px} {FLOOR + 8 + py}" for i, (px, py) in enumerate(pts))


def main():
    crowd = build_dashboard.export_crowd("heart")
    p, y = np.array(crowd["p"]), np.array(crowd["y"]).astype(int)
    thr = json.loads((ROOT / "models" / "final_config.json").read_text())["heart"]["thresholds"]["screening"]
    flag = p >= thr
    groups = {"missed": p[~flag & (y == 1)], "cleared": p[~flag & (y == 0)],
              "false": p[flag & (y == 0)], "found": p[flag & (y == 1)]}
    n = {k: len(v) for k, v in groups.items()}

    def risks(k, m):
        # real risks from the group, spread over it (lowest to highest)
        v = np.sort(groups[k])
        return [v[int(round(q * (len(v) - 1)))] for q in np.linspace(0.15, 0.85, m)] if m > 1 else [np.median(v)]

    LINE_X = 640
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="{BG}"/>',
           *[f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="{GRID}" stroke-width="1"/>' for gx in range(0, W, 40)],
           *[f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="{GRID}" stroke-width="1"/>' for gy in range(0, H, 40)],
           f'<rect y="{FLOOR + 8}" width="{W}" height="{H - FLOOR - 8}" fill="#030806" opacity="0.85"/>',
           f'<path d="{floor_beat(LINE_X)}" fill="none" stroke="{WELL}" stroke-width="3" stroke-linejoin="round"/>',
           f'<text x="64" y="74" {FONT} font-size="40" font-weight="700" fill="{INK}">Who gets a follow-up test?</text>',
           f'<text x="66" y="108" {FONT} font-size="18" fill="{MUTED}">{len(p)} heart test patients the model never saw, '
           f'lined up by the risk it gave them. The bubbles are real risks from each group.</text>',
           f'<line x1="300" y1="166" x2="1500" y2="166" stroke="{MUTED}" stroke-width="2"/>',
           f'<path d="M1500 159 L1514 166 L1500 173 Z" fill="{MUTED}"/>',
           f'<text x="300" y="154" {FONT} font-size="14" fill="{MUTED}">lower risk</text>',
           f'<text x="1514" y="154" {FONT} font-size="14" fill="{MUTED}" text-anchor="end">higher risk</text>']

    # exit sign on the left
    svg += [f'<rect x="60" y="220" width="120" height="44" rx="6" fill="#0A0F0C" stroke="{EDGE}" stroke-width="2"/>',
            f'<path d="M78 242 L98 230 L98 254 Z" fill="{MUTED}"/>',
            f'<text x="108" y="249" {FONT} font-size="17" font-weight="700" fill="{INK}">HOME</text>']

    # the screening line as a glowing scanner bar
    svg += [f'<rect x="{LINE_X - 9}" y="200" width="18" height="{FLOOR - 186}" fill="{INK}" opacity="0.06"/>',
            f'<line x1="{LINE_X}" y1="200" x2="{LINE_X}" y2="{FLOOR + 96}" stroke="{INK}" stroke-width="2.5" stroke-dasharray="9 7"/>',
            f'<text x="{LINE_X + 14}" y="214" {FONT} font-size="15" font-weight="600" fill="{INK}">screening line: risk {thr:.0%} '
            f'or more gets a follow-up test</text>']

    people = [("missed", [250], True, MISS), ("cleared", [370, 445, 520], False, None),
              ("false", [730, 815], False, None), ("found", [980, 1070, 1160], True, None)]
    for k, xs, sick, ring in people:
        for x, r in zip(xs, risks(k, len(xs))):
            svg.append(patient(x, sick, walk=1 if k == "missed" else 0, mirror=k == "missed", ring=ring))
            svg.append(bubble(x, r, MISS if k == "missed" else (SICK if sick else WELL)))

    # cardiologist and a monitor at the right
    svg += [f'<rect x="1310" y="214" width="180" height="96" rx="8" fill="#050A07" stroke="{EDGE}" stroke-width="3"/>',
            f'<path d="M1322 268 L1364 268 L1373 254 L1382 268 L1392 268 L1402 228 L1413 298 L1422 268 L1478 268" fill="none" '
            f'stroke="{WELL}" stroke-width="3" stroke-linejoin="round"/>',
            f'<text x="1400" y="202" {FONT} font-size="17" font-weight="700" fill="{INK}" text-anchor="middle">CARDIOLOGY</text>',
            doctor(1440)]

    def stat(x, big, small, colour):
        return (f'<text x="{x}" y="{FLOOR + 64}" {FONT} font-size="34" font-weight="700" fill="{colour}" text-anchor="middle">{big}</text>'
                f'<text x="{x}" y="{FLOOR + 90}" {FONT} font-size="15" fill="{TEXT}" text-anchor="middle">{small}</text>')

    svg += [stat(250, n["missed"], "sick, missed", MISS), stat(445, n["cleared"], "healthy, sent home", WELL),
            stat(772, n["false"], "healthy, one extra test", WELL),
            stat(1070, n["found"], f"sick, found ({n['found'] / (n['found'] + n['missed']):.0%})", SICK)]

    fy = H - 30
    svg += [heart(72, fy - 6, 8, SICK), f'<text x="88" y="{fy}" {FONT} font-size="15" fill="{TEXT}">had heart disease</text>',
            heart(250, fy - 6, 8, WELL), f'<text x="266" y="{fy}" {FONT} font-size="15" fill="{TEXT}">did not</text>',
            f'<text x="1536" y="{fy}" {FONT} font-size="15" fill="{TEXT}" text-anchor="end">The line was picked on training data '
            f'to catch 90% of sick patients. On the test set it finds {n["found"]} of {n["found"] + n["missed"]}.</text>']
    svg.append("</svg>")

    out = ROOT / "reports" / "figures" / "cartoon.svg"
    out.write_text("\n".join(svg))
    subprocess.run(["rsvg-convert", "-o", str(out.with_suffix(".png")), str(out)], check=True)
    print("saved", out.with_suffix(".png"), n)


if __name__ == "__main__":
    main()
