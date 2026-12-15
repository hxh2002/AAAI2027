"""Figures 1–5 for the AAAI camera-ready paper."""

from plot_data import (
    a,
    b,
    e,
    v,
    series,
    steps,
    z,
    p,
    destination,
    ink,
    blue,
    red,
    grey,
    muted,
    white,
    font_name,
)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

out = destination("CameraReady")


def canvas(h):
    global fig, ax
    fig = plt.figure(figsize=(242 / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 242), ylim=(0, h))
    ax.axis("off")


def text(x, y, s, c=ink, b=False, ha="center", fs=9):
    ax.text(
        x,
        y,
        s,
        va="center",
        ha=ha,
        color=c,
        fontsize=max(9.35, fs),
        weight="bold" if b else "normal",
    )


def line(x, y, x1, y1, c=grey, w=0.65):
    ax.plot([x, x1], [y, y1], lw=max(0.6, w), color=c, solid_capstyle="butt", zorder=0)


def rect(x, y, w, h, c, hatch=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec=white, lw=0, hatch=hatch))


def save(n):
    fig.savefig(
        out / (n + ".pdf"), metadata={"CreationDate": None, "Creator": "CD-GAUGE"}
    )
    plt.close(fig)


from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath


def key(y, items, left=0, width=242, span=16, pad=4):
    """Center the legend in physical points. Each swatch uses the plotted line and symbol."""
    fs = 9.75
    face = FontProperties(family=font_name, size=fs)
    tp = TextToPath()
    widths = [tp.get_text_width_height_descent(t, face, False)[0] for t, *_ in items]
    gap = min(
        16, (width - 4 - sum(widths) - (span + pad) * len(items)) / (len(items) - 1)
    )
    assert gap > 4
    x = (
        left
        + (width - sum(widths) - (span + pad) * len(items) - gap * (len(items) - 1)) / 2
    )
    for (t, c, ls, m), w in zip(items, widths):
        if ls:
            ax.plot(
                [x, x + span], [y, y], lw=1.45, ls=ls, color=c, solid_capstyle="butt"
            )
        if m == "cell":
            cell(x + span / 2, y, span, 8, c)
        elif m == "ring":
            ax.plot(x + span / 2, y, "o", ms=7.6, mew=1.35, mec=c, mfc="none")
        elif m:
            ax.plot(x + span / 2, y, marker=m, ms=4.4, mew=0, color=c)
        text(x + span + pad, y, t, ha="left", fs=fs)
        x += span + pad + w + gap


canvas(145)
X = lambda x: 133 + 42 * x
Y = lambda y: 79 + 34 * y
for y in [-1, 0, 1]:
    line(29, Y(y), 237, Y(y), grey if y else "#8799AD", 0.75)
    text(25, Y(y), str(y).replace("-", "−"), muted, ha="right", fs=9.35)
line(29, 28, 237, 28)
for x in range(-2, 3):
    text(X(x), 20, str(x).replace("-", "−"), muted, fs=9.35)
    line(X(x), 27, X(x), 31, muted)
text(133, 6, "Initial gap (rad)")
ax.text(
    6,
    79,
    "Final gap (rad)",
    rotation=90,
    ha="center",
    va="center",
    color=ink,
    fontsize=9.35,
)
xs = np.linspace(-2.45, 2.45, 501)
dash = (0, (3, 1.55))
key(138, [("Exact flow", blue, "-", None), ("One Euler step", red, dash, None)])
ax.plot(X(xs), Y(2 * np.arctan(np.exp(-a) * np.tan(xs / 2))), color=blue, lw=1.5)
ax.plot(X(xs), Y(xs - a * np.sin(xs)), color=red, lw=1.5, ls=dash)
ax.scatter(
    X(np.array([-v, 0, v])), [Y(0)] * 3, fc=red, ec=white, lw=0.85, s=34, zorder=5
)
for x, y, sign in [(-b, e, "+"), (b, -e, "−")]:
    line(X(x), Y(y), X(x), Y(y) + 9 * np.sign(y), red, 0.8)
    text(X(x), Y(y) + 15 * np.sign(y), sign + f"{e:.3f}", red, True, fs=9.35)
save("fold")

# Fig. 2. Edges connect successive discrete states; after meeting there is a single edge.
canvas(98)
cols = [19, 88, 157, 224]
for i, x in enumerate(cols):
    line(x, 17, x, 83)
    text(x, 6, "Start" if i == 0 else "Step " + str(i), fs=9)
green = "#086650"
key(
    91,
    [
        ("Reference", ink, "-", "o"),
        ("Early", green, "-", "s"),
        ("Late", blue, "-", "D"),
        ("First meeting", red, None, "ring"),
    ],
)
for xx, yy, c, m in [
    (cols, [73, 73, 73, 23], blue, "D"),
    (cols[:2], [48, 23], green, "s"),
    (cols, [23] * 4, ink, "o"),
]:
    ax.plot(
        xx,
        yy,
        color=c,
        lw=1.5,
        marker=m,
        markevery=slice(None, -1) if m == "D" else None,
        ms=5.7,
        mec=white,
        mew=0.7,
    )
for x in [88, 224]:
    ax.scatter([x], [23], s=83, lw=1.4, facecolor="none", ec=red, zorder=5)
save("meetings")


def curves(xs, yy, seen, odd):
    ax.fill_between(xs, yy(odd), yy(seen), color="#DCE9F5")
    for values, c, m, ls in [(seen, blue, "o", "-"), (odd, red, "s", dash)]:
        ax.plot(xs, yy(values), lw=1.25, color=c, marker=m, ls=ls, ms=3.3, mew=0)


canvas(131)
key(
    124,
    [
        ("At least one reversal", blue, "-", "o"),
        ("Odd number of reversals", red, dash, "s"),
    ],
)
text(1, 6, "Step", muted, ha="left")
for j, (w, (seen, odd)) in enumerate(series.items()):
    x = 29 + 73 * j
    xs = np.linspace(x, x + 56, 10)
    Y = lambda t: 17 + t * 0.0255
    text(x + 28, 108, f"n{w}", ink, True, fs=10.2)
    for n in [0, 1000, 2000, 3000]:
        line(x, Y(n), x + 56, Y(n))
        if j == 0:
            text(24, Y(n), f"{n:,}", muted, ha="right")
    for k in [1, 4, 7, 10]:
        text(xs[k - 1], 6, k, muted)
    curves(xs, Y, seen, odd)
save("prefix")

# Fig. 4. All ten classes, first example of each class, no image modification.
fig = plt.figure(figsize=(503 / 72, 109 / 72), dpi=144)
samples = np.load(p / "examples.npz")
for i, tag in enumerate("Plane Car Bird Cat Deer Dog Frog Horse Ship Truck".split()):
    x = 62 + i * 44.25
    fig.text(
        (x + 20.5) / 503,
        98 / 109,
        tag,
        ha="center",
        va="center",
        color=muted,
        fontsize=9.4,
    )
    for j, sample in enumerate(("factory_euler10", "field_fp64_dopri5")):
        panel = fig.add_axes([x / 503, (46 - 44 * j) / 109, 41 / 503, 41 / 109])
        panel.imshow(samples[sample][i], interpolation="nearest")
        panel.axis("off")
for y, c, name in [(66.5, red, "Euler/10"), (22.5, blue, "DOPRI5")]:
    fig.text(
        0.103,
        y / 109,
        name,
        color=c,
        ha="right",
        va="center",
        weight="bold",
        fontsize=9.4,
    )
    fig.add_artist(
        Line2D(
            [0.112, 0.112],
            [(y - 20) / 109, (y + 20) / 109],
            transform=fig.transFigure,
            color=c,
            lw=2,
        )
    )
fig.savefig(
    out / "pairs.pdf", dpi=432, metadata={"CreationDate": None, "Creator": "CD-GAUGE"}
)
plt.close(fig)

# Empirical estimates use the full one-step determinant. Matrix cells refer to Euler only.
solvers = [("Euler", ink, "-", "o"), ("RK4", blue, dash, "s")]


def sweepplot(left, right, bottom, h):
    X = lambda n: left + (right - left) * (n - 5) / 95
    Y = lambda r: bottom + r * h * 2
    for r in [0, 0.25, 0.50]:
        line(left, Y(r), right, Y(r))
        text(left - 5, Y(r), f"{r:.0%}", muted, ha="right")
    for n in [5, 25, 50, 100]:
        text(X(n), bottom - 9, n, muted)
    for method, c, ls, m in solvers:
        rr = sorted([r for r in steps if r["method"] == method], key=lambda r: r["N"])
        assert all(r["total"] == 160 * r["N"] for r in rr)
        ax.plot(
            [X(r["N"]) for r in rr],
            [Y(r["full"] / r["total"]) for r in rr],
            color=c,
            ls=ls,
            marker=m,
            lw=1.35,
            ms=3.7,
            mew=0,
        )
    text(right + 3, Y(0.08), "0 / 16,000", ink, True, "right")


def cell(x, y, w, h, c):
    rect(x - w / 2, y - h / 2, w, h, c)
    if c == red:
        ax.plot([x - 2.2, x + 2.2], [y, y], color=white, lw=1.3, solid_capstyle="round")
    if c == blue:
        ax.plot(x, y, "o", color=white, ms=3.2, mec="none")


def status(row, n):
    return red if n <= row["end"] else blue if n >= 219 else grey


canvas(154)
states = [
    ("Collision", red, None, "cell"),
    ("Open", grey, None, "cell"),
    ("Flow", blue, None, "cell"),
]
key(147, solvers, left=2, width=92)
key(147, states, left=108, width=134, span=11, pad=3)
text(51, 133, "Negative determinants", ink, True, fs=9.8)
text(178, 133, "Euler maps by class", ink, True, fs=9.8)
sweepplot(26, 103, 28, 88)
text(62, 6, "Steps", muted)
for j, n in enumerate([214, 215, 216, 217, 218, 219]):
    x = 136 + 18.65 * j
    text(x, 18, n, red if n == 218 else blue if n == 219 else ink, n >= 218, fs=9.35)
for row in z["classes"]:
    i = row["label"]
    y = 119 - i * 10.1
    text(120, y, i, red if i == 7 else ink, i == 7)
    for j, n in enumerate(range(214, 220)):
        cell(136 + 18.65 * j, y, 16.2, 9.1, status(row, n))
text(183, 6, "Euler steps", muted)
save("boundary")
