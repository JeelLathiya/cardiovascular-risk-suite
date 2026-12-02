"""Project logo: a heart outline with a heartbeat running through it, in the web page colours.

Writes reports/figures/logo.svg, logo.png (512 px) and logo_wide.png (with the name), needs rsvg-convert.
The page uses the same SVG as its tab icon.

python reports/make_logo.py
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
BG, GREEN, RED, INK, MUTED = "#000000", "#39FF88", "#FF3B3B", "#FFFFFF", "#8A988F"

# heart outline in a 100 x 100 box
HEART = "M50 86 C22 66 8 50 8 33 C8 19 19 10 31 10 C40 10 46 15 50 22 C54 15 60 10 69 10 C81 10 92 19 92 33 C92 50 78 66 50 86 Z"
# heartbeat across the middle, goes past the heart on both sides
BEAT = "M2 48 L28 48 L34 40 L40 48 L44 48 L50 20 L57 70 L62 48 L70 48 L75 42 L80 48 L98 48"


def mark(size=100):
    s = size / 100
    return (f'<g transform="scale({s})">'
            f'<path d="{HEART}" fill="none" stroke="{GREEN}" stroke-width="6" stroke-linejoin="round" opacity="0.35"/>'
            f'<path d="{BEAT}" fill="none" stroke="{GREEN}" stroke-width="6.5" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="50" cy="20" r="5" fill="{RED}"/></g>')


def square_svg():
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 100 100">'
            f'<rect width="100" height="100" rx="22" fill="{BG}"/>'
            f'<g transform="translate(10 12) scale(0.8)">{mark()}</g></svg>')


def wide_svg():
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="300" viewBox="0 0 1200 300">'
            f'<rect width="1200" height="300" fill="{BG}"/>'
            f'<g transform="translate(60 40)">{mark(220)}</g>'
            f'<text x="320" y="150" font-family="Inter" font-size="72" font-weight="700" fill="{INK}">Cardiovascular</text>'
            f'<text x="320" y="230" font-family="Inter" font-size="72" font-weight="700" fill="{GREEN}">Risk Suite</text></svg>')


def main():
    for name, svg in [("logo", square_svg()), ("logo_wide", wide_svg())]:
        path = OUT / f"{name}.svg"
        path.write_text(svg)
        subprocess.run(["rsvg-convert", "-o", str(path.with_suffix(".png")), str(path)], check=True)
        print("saved", path.with_suffix(".png"))
    (OUT / "logo_wide.svg").unlink()  # only the png is needed for the wide one


if __name__ == "__main__":
    main()
