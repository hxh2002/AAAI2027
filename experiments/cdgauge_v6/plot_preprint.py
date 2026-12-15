"""Figures 1–8 for the IEEEtran preprint."""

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
)
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

out = destination("arXiv")


def save(n):
    fig.savefig(
        out / (n + ".pdf"), metadata={"CreationDate": None, "Creator": "CD-GAUGE"}
    )
    plt.close(fig)


# Widths in points. The first two diagrams fit one column. The rest span both columns.
mpl.rcParams.update(
    {
        "font.size": 10.5,
        "axes.labelsize": 10.6,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#96AABC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.color": muted,
        "ytick.color": muted,
        "text.color": ink,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "axes.axisbelow": True,
        "lines.linewidth": 1.65,
        "grid.color": grey,
        "grid.linewidth": 0.72,
        "legend.fontsize": 10.5,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "legend.columnspacing": 1.6,
        "legend.handletextpad": 0.55,
        "legend.borderpad": 0,
    }
)
dash = (0, (3.2, 1.6))
green = "#086650"
wash = "#DCE9F5"


def canvas(h, w=450):
    global fig, W, H
    W, H = w, h
    fig = plt.figure(figsize=(w / 72, h / 72))


def panel(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.grid(axis="y")
    a.tick_params(length=2.7, pad=3.3, width=0.7)
    return a


def label(x, y, t, c=ink, size=10.7):
    fig.text(
        x / W, y / H, t, ha="center", va="center", size=size, color=c, weight="bold"
    )


def line(c, m=None, ls="-", size=5):
    return Line2D([], [], color=c, marker=m, ls=ls, ms=size, mew=0)


def legend(items, x=None, y=None, **kw):
    labels, handles = zip(*items)
    loc = (0.5 if x is None else x / W, (H - 9 if y is None else y) / H)
    l = fig.legend(
        handles, labels, loc="center", bbox_to_anchor=loc, ncol=len(items), **kw
    )
    fig.canvas.draw()
    bb = l.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    assert bb.x0 >= 0 and bb.x1 * 72 <= W and bb.y1 * 72 <= H, bb


# The gap is on a single centered lift. The red points are preimages of 0.
canvas(167, 280)
ax = panel(38, 34, 236, 107)
xs = np.linspace(-2.47, 2.47, 801)
ax.axhline(0, c="#96AABC", lw=0.85)
ax.plot(xs, 2 * np.arctan(np.exp(-a) * np.tan(xs / 2)), color=blue)
ax.plot(xs, xs - a * np.sin(xs), color=red, ls=dash)
ax.scatter([-v, 0, v], [0] * 3, fc=red, ec=white, lw=0.9, s=40, zorder=5)
for x, y, sgn in [(-b, e, "+"), (b, -e, "−")]:
    ax.annotate(
        sgn + f"{e:.3f}",
        (x, y),
        xytext=(0, 15 * np.sign(y)),
        textcoords="offset points",
        ha="center",
        va="center",
        color=red,
        weight="bold",
        arrowprops=dict(arrowstyle="-", lw=0.95, color=red),
    )
ax.set(
    xlim=(-2.48, 2.48),
    ylim=(-1.55, 1.55),
    xticks=range(-2, 3),
    yticks=[-1, 0, 1],
    xlabel="Initial gap (rad)",
    ylabel="Final gap (rad)",
)
legend(
    [
        ("Exact flow", line(blue)),
        ("One Euler step", line(red, ls=dash)),
        ("Zero final gap", line(red, "o", "none", 6)),
    ],
    handlelength=1.55,
    columnspacing=1.1,
    handletextpad=0.42,
)
save("fold")
# This schematic has no vertical metric.
canvas(121, 280)
ax = panel(13, 22, 254, 71)
ax.axis("off")
ax.set(xlim=(-0.09, 3.09), ylim=(-0.24, 2.23))
for i in range(4):
    ax.axvline(i, color=grey, lw=0.8)
    ax.text(i, -0.62, "Start" if i == 0 else f"Step {i}", ha="center", va="center")
for xx, yy, c, m in [
    ([0, 1, 2, 3], [2, 2, 2, 0], blue, "D"),
    ([0, 1], [1, 0], green, "s"),
    (range(4), [0] * 4, ink, "o"),
]:
    ax.plot(
        xx,
        yy,
        color=c,
        marker=m,
        markevery=slice(None, -1) if m == "D" else None,
        ms=6.5,
        mec=white,
        mew=0.7,
    )
ax.scatter([1, 3], [0, 0], s=138, lw=1.6, facecolor="none", ec=red, zorder=6)
legend(
    [
        ("Reference", line(ink, "o")),
        ("Early", line(green, "s")),
        ("Late", line(blue, "D")),
        (
            "First meeting",
            Line2D([], [], ls="none", marker="o", mfc="none", mec=red, ms=8, mew=1.5),
        ),
    ],
    handlelength=1.55,
    columnspacing=1.15,
    handletextpad=0.42,
)
save("meetings")
# Circle formula and order-preserving approximant, evaluated analytically.
canvas(193)
ax = panel(39, 34, 174, 116)
ax2 = panel(268, 34, 173, 116)
xs = np.linspace(-2.17, 2.17, 2001)
ys = xs - a * np.sin(xs)
mid = (np.maximum.accumulate(ys) + np.minimum.accumulate(ys[::-1])[::-1]) / 2
ax.plot(xs, ys, color=red, ls=dash)
ax.plot(xs, mid, color=blue)
ax.scatter([-b, b], [e, -e], color=red, s=16, zorder=5)
ax.hlines([e, -e], [-b, 0], [0, b], color=muted, lw=0.8, ls=":")
ax.annotate(
    "",
    xy=(0, e),
    xytext=(0, -e),
    arrowprops=dict(arrowstyle="<->", color=ink, lw=0.9, shrinkA=0, shrinkB=0),
)
ax.set(
    xlim=(-2.17, 2.17),
    ylim=(-0.95, 0.95),
    xticks=range(-2, 3),
    yticks=[-0.8, -0.4, 0, 0.4, 0.8],
    xlabel="Initial gap (rad)",
    ylabel="Final gap (rad)",
)
t = np.linspace(0, 2, 501)
z0 = np.maximum(t, 1)
ax2.plot(t, np.sqrt(z0 * z0 - 1) - np.arccos(1 / z0), color=green)
ax2.plot(a, e, "o", color=green, ms=5)
ax2.axvline(1, ls=":", lw=1, c=muted)
ax2.annotate(
    "0.353",
    (a, e),
    xytext=(-9, 4),
    textcoords="offset points",
    ha="right",
    color=green,
    weight="bold",
)
ax2.set(
    xlim=(0, 2),
    ylim=(-0.03, 0.73),
    xticks=[0, 0.5, 1, 1.5, 2],
    yticks=[0, 0.2, 0.4, 0.6],
    xlabel="Coupling strength a",
    ylabel="Error (rad)",
)
legend(
    [
        ("One Euler step", line(red, ls=dash)),
        ("Monotone fit", line(blue)),
        ("Optimal error", line(green)),
    ]
)
label(126, 164, "A   Fold at a = 1.6")
label(354, 164, "B   Onset of error")
save("inverse")
# Certificate constants in the paper, with the same conservative rounding.
canvas(197)
ax = panel(53, 34, 166, 115)
ax2 = panel(272, 34, 168, 115)
leg = []
for w, s, M, r, d, c, m, ls in [
    (1024, 0.170, 36, 0.21, 0.024, blue, "o", "-"),
    (2048, 0.089, 29, 0.17, 0.010, red, "s", dash),
    (4096, 0.140, 26, 0.22, 0.021, green, "D", "-."),
]:
    B = 0.101 * M
    x = np.linspace(0, r, 150)
    y = s * x - B * x**3 / 3
    assert B * r * r < s and y[-1] > d
    ax.plot(x, y, c=c, ls=ls)
    ax.plot(r, y[-1], marker=m, color=c, ms=5)
    leg.append(("n" + str(w), line(c, m, ls)))
ax.set(
    xlim=(0, 0.235),
    ylim=(0, 0.026),
    xticks=[0, 0.05, 0.1, 0.15, 0.2],
    yticks=[0, 0.005, 0.01, 0.015, 0.02, 0.025],
    xlabel="Input radius (rad)",
    ylabel="Clearance (rad)",
)
k = np.arange(21)
ax2.plot(k, 0.93**k, c=muted, lw=1, zorder=1)
for j, c, m, name in [(0, blue, "o", "Positive"), (1, red, "s", "Negative")]:
    kt = k[j::2]
    ax2.plot(kt, 0.93**kt, ls="none", color=c, marker=m, ms=4.9)
    leg.append((name, line(c, m, "none")))
ax2.set(
    xlim=(-0.4, 20.4),
    ylim=(0, 1.06),
    xticks=[0, 5, 10, 15, 20],
    yticks=[0, 0.25, 0.5, 0.75, 1],
    xlabel="Euler steps",
    ylabel="Distance ratio bound",
)
legend(leg[:3], 125, handlelength=1.55, columnspacing=0.9)
legend(leg[3:], 354, handlelength=1)
label(134, 165, "A   Boundary clearance")
label(356, 165, "B   Contraction at n1024")
save("geometry")
canvas(183)
for j, (w, (seen, odd)) in enumerate(series.items()):
    x = 49 + 138 * j
    ax = panel(x, 34, 117, 105)
    xs = np.arange(1, 11)
    ax.fill_between(xs, odd, seen, color=wash)
    for u, c, m, ls in [(seen, blue, "o", "-"), (odd, red, "s", dash)]:
        ax.plot(xs, u, lw=1.55, color=c, marker=m, ls=ls, ms=4.15, mew=0)
    ax.set(
        xlim=(0.7, 10.3),
        ylim=(0, 3100),
        xticks=[1, 4, 7, 10],
        yticks=[0, 1000, 2000, 3000],
        xlabel="Euler step",
    )
    if j == 0:
        ax.set_ylabel("Paths")
    else:
        ax.tick_params(left=False, labelleft=False)
    label(x + 58, 152, "n" + str(w))
legend(
    [
        ("At least one reversal", line(blue, "o")),
        ("Odd number of reversals", line(red, "s", dash)),
        ("Positive even count", Patch(color=wash)),
    ],
    columnspacing=1.15,
    handlelength=1.7,
)
save("prefix")
# Raw sweep points. Connecting lines only guide the eye.
canvas(212)
ax = panel(45, 35, 160, 131)
solvers = [("Euler", ink, "o", "-"), ("RK4", blue, "s", dash)]
for method, c, m, ls in solvers:
    rr = sorted([r for r in steps if r["method"] == method], key=lambda r: r["N"])
    assert all(r["total"] == 160 * r["N"] for r in rr)
    ax.plot(
        [r["N"] for r in rr],
        [r["full"] / r["total"] for r in rr],
        color=c,
        ls=ls,
        marker=m,
        ms=4.8,
        mew=0,
    )
ax.set(
    xlim=(0, 104),
    ylim=(-0.024, 0.555),
    xticks=[5, 25, 50, 75, 100],
    yticks=[0, 0.25, 0.5],
    xlabel="Steps per trajectory",
    ylabel="Negative signs",
)
ax.set_yticklabels(["0%", "25%", "50%"])
ax.annotate(
    "0 / 16,000",
    (100, 0),
    xytext=(76, 0.127),
    ha="center",
    color=ink,
    weight="bold",
    arrowprops=dict(arrowstyle="-", color=ink, lw=0.95),
)
legend([(t, line(c, m, ls)) for t, c, m, ls in solvers], 124)
label(125, 180, "A   Sampled full determinants")
label(353, 180, "B   Certified Euler maps")
ax = panel(266, 35, 179, 131)
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0, pad=4)
ax.set(
    xlim=(213.5, 219.5),
    ylim=(9.5, -0.5),
    xticks=range(214, 220),
    yticks=range(10),
    xlabel="Equal Euler steps",
    ylabel="Class",
)
for t in ax.get_xticklabels()[-2:] + [ax.get_yticklabels()[7]]:
    t.set_weight("bold")
    t.set_color(blue if t.get_text() == "219" else red)
for row in z["classes"]:
    j = row["label"]
    for n in range(214, 220):
        c = red if n <= row["end"] else blue if n >= 219 else grey
        ax.add_patch(Rectangle((n - 0.47, j - 0.446), 0.94, 0.892, color=c, lw=0))
        if c == red:
            ax.plot([n - 0.11, n + 0.11], [j, j], c=white, lw=1.45)
        if c == blue:
            ax.plot(n, j, "o", color=white, ms=4, mew=0)
from matplotlib.legend_handler import HandlerTuple


def swatch(c, sym):
    return (
        Patch(fc=c),
        line(white, sym, "none", 4) if sym else line(grey, None, "none"),
    )


legend(
    [
        (
            "Collision",
            (
                Patch(fc=red),
                Line2D([], [], color=white, marker="_", ls="none", ms=6, mew=1.4),
            ),
        ),
        ("Open", swatch(grey, None)),
        ("Flow", swatch(blue, "o")),
    ],
    348,
    columnspacing=1.0,
    handlelength=1.3,
    handler_map={tuple: HandlerTuple(ndivide=1)},
)
save("boundary")
# Two solver rows across ten classes. All twenty arrays retain their source pixels.
canvas(103, 510)
samples = np.load(p / "examples.npz")
for i, tag in enumerate("Plane Car Bird Cat Deer Dog Frog Horse Ship Truck".split()):
    x = 59 + 45 * i
    label(x + 21, 96, tag, muted, 9.6)
    for j, (sample, name, c) in enumerate(
        [("factory_euler10", "Euler/10", red), ("field_fp64_dopri5", "DOPRI5", blue)]
    ):
        y = 1 + 45 * (1 - j)
        panel0 = fig.add_axes([x / W, y / H, 42 / W, 42 / H])
        panel0.imshow(samples[sample][i], interpolation="none")
        panel0.axis("off")
        if i == 0:
            label(24, y + 21, name, c, 9.6)
            fig.add_artist(
                Line2D(
                    [53 / W] * 2,
                    [y / H, (y + 42) / H],
                    transform=fig.transFigure,
                    color=c,
                    lw=2,
                )
            )
save("pairs")
canvas(183)
r, j = np.loadtxt(p / "distances.csv", delimiter=",", unpack=True)
assert (
    len(j) == 3000
    and abs(np.median(r) - 0.761) < 0.0005
    and abs(np.median(j) - 31.49) < 0.005
)
for i, (vals, name, title) in enumerate(
    [(r, "Phase RMS (rad)", "A   Full state"), (j, "RGB change (levels)", "B   Image")]
):
    x = 35 + 148 * i
    ax = panel(x, 35, 107, 104)
    ax.hist(vals, bins=21, color=blue, edgecolor=white, lw=0.4)
    ax.axvline(np.median(vals), c=red, ls=dash)
    ax.set(xlabel=name, ylim=(0, 600), yticks=[0, 200, 400, 600])
    if i == 0:
        ax.set_ylabel("Pairs")
    else:
        ax.tick_params(labelleft=False, left=False)
    ax.set_xticks([0.5, 0.75, 1, 1.25] if i == 0 else [0, 25, 50, 75, 100])
    label(x + 54, 151, title)
    assert np.histogram(vals, 21)[0].max() < 600
idx = np.argsort(r).reshape(10, 300)
p10, p50, p90 = np.percentile(j[idx], [10, 50, 90], axis=1)
assert abs(p50[0] - 24.95) < 0.005 and abs(p50[-1] - 37.90) < 0.005
ax = panel(333, 35, 110, 104)
ax.fill_between(range(1, 11), p10, p90, color=wash)
ax.plot(range(1, 11), p50, color=blue, marker="o", ms=4)
ax.set(
    xlim=(0.75, 10.25),
    ylim=(0, 60),
    xticks=[1, 4, 7, 10],
    yticks=[0, 20, 40, 60],
    xlabel="Phase RMS decile",
    ylabel="RGB change",
)
label(389, 151, "C   Paired changes")
legend(
    [
        ("Pairs", Patch(color=blue)),
        ("Median", line(red, ls=dash)),
        ("Decile median", line(blue, "o")),
        ("10th–90th percentile", Patch(color=wash)),
    ],
    columnspacing=1.3,
    handlelength=1.7,
)
save("errors")
