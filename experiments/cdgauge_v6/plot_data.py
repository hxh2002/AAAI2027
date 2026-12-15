"""Common plot styling and checks on the archived measurements for both papers."""

import os
from matplotlib import font_manager
import csv, json
from collections import Counter
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib.backends.backend_pdf import RendererPdf


def outlines(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
    self._draw_text_as_path(gc, x, y, s, prop, angle, ismath)


RendererPdf.draw_text = outlines


mpl.rcParams["hatch.linewidth"] = 0.5
here = Path(__file__).resolve().parent
p = here / "results"
root = Path(os.environ.get("PAPER_ROOT", here.parent / "work" / "figures"))


def destination(name):
    out = root / name / "Figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


# Keep legend widths stable on machines without Microsoft fonts.
try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    font_name = "Times New Roman"
except ValueError:
    font_name = "DejaVu Serif"
    print("Times New Roman unavailable. Using DejaVu Serif for preview.")
mpl.rcParams["font.family"] = [font_name]
ink, blue, red, grey, muted = "#172B40", "#145A99", "#B72930", "#E5EAF0", "#465E75"
white = "#ffffff"
with (p / "signs.csv").open() as f:
    data = list(csv.DictReader(f))
hist = {}
summary = {}
for w in (1024, 2048, 4096):
    rows = [r for r in data if int(r["width"]) == w]
    assert len(rows) == 3000
    assert all(
        len(r["step_1_to_10_negative"]) == 10
        and int(r["hit_count"]) == r["step_1_to_10_negative"].count("1")
        for r in rows
    )
    h = hist[w] = Counter(int(r["hit_count"]) for r in rows)
    odd = sum(h[i] for i in range(1, 11, 2))
    even = sum(h[i] for i in range(2, 11, 2))
    summary[w] = (odd, even, odd + even, h[0])
    assert odd + even + h[0] == 3000
assert summary == {
    1024: (1464, 1534, 2998, 2),
    2048: (1475, 764, 2239, 761),
    4096: (1519, 1264, 2783, 217),
}
assert hist[1024][10] == 85
assert [
    i
    for i, r in enumerate([r for r in data if r["width"] == "1024"])
    if int(r["additional_chart"])
] == [478, 1975]
z = json.loads((p / "boundary.json").read_text())
steps = json.loads((p / "sweep.json").read_text())
sweep = {(r["method"], r["N"]): (r["full"], r["total"]) for r in steps}
assert sweep["Euler", 100] == (0, 16000)
groups = {}
for r in z["classes"]:
    assert r["schur_upper"] < 0
    groups.setdefault(r["end"], []).append(r["label"])
assert sorted(groups) == list(range(214, 219)) and z["positive_from"] == 219
assert sorted(sum(groups.values(), [])) == list(range(10)) and groups[218] == [7]

import numpy as np
from math import acos, sin

# Fig. 1. Distinguish zeros from turning points. The latter give half the
# backward excursion, NOT the locations where the two hands exchange order.
a = 1.6
b = acos(1 / a)
e = a * sin(b) - b
lo, hi = b, 2.2
for _ in range(65):
    v = (lo + hi) / 2
    if v - a * sin(v) < 0:
        lo = v
    else:
        hi = v
assert abs(v - a * sin(v)) < 1e-12 and abs(e - 0.353) < 0.0005
# Prefixes and the product sign for each of the ten Euler updates.
series = {}
for w in (1024, 2048, 4096):
    rows = [r["step_1_to_10_negative"] for r in data if int(r["width"]) == w]
    counts = np.array([[s[:k].count("1") for s in rows] for k in range(1, 11)])
    odd = (counts % 2).sum(axis=1)
    seen = (counts > 0).sum(axis=1)
    assert (odd[-1], seen[-1]) == (summary[w][0], summary[w][2])
    assert odd[0] == seen[0] and np.all(seen >= odd)
    series[w] = (seen, odd)
