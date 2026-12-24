"""Report figures from rollout-results.csv.
usage: python make_figures.py ../rollout_results.csv . training_loss.txt"""

import csv
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 9,
        "text.color": "#191919",
        "axes.labelcolor": "#666666",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.edgecolor": "#c2c2c2",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)
R = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))
O = sys.argv[2]


def col(c, s=None):
    return np.array(
        [int(r[c]) for r in R if r[c] != "" and (s is None or r["seed"] == s)]
    )


def wil(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return 100 * (c - h), 100 * (c + h)


def save(f, n):
    for e in ("png", "pdf"):
        f.savefig(f"{O}/{n}.{e}", dpi=220, bbox_inches="tight")
    plt.close(f)


B, Or, A = "#257de0", "#f47230", "#00b894"
# 1 main result
M = [
    ("Diffusion, v3\n234 demos", "diffusion_v3_65k"),
    ("ACT, v3 subset\n171 demos", "act_v3_sub171"),
    ("ACT, v3\n234 demos", "act_v3_140k"),
    ("ACT, v2\n171 demos", "act_v2"),
]
f, a = plt.subplots(figsize=(6, 2.7))
for i, (l, c) in enumerate(M):
    v = col(c)
    k, n = v.sum(), len(v)
    lo, hi = wil(k, n)
    print(l.replace("\n", " "), k, n, round(lo), round(hi))
    a.barh(-i, 100 * k / n, height=0.42, color=B)
    a.plot([lo, hi], [-i] * 2, color="#191919", lw=1.2, solid_capstyle="butt")
    a.text(hi + 1.5, -i, f"{100 * k / n:.0f}%", va="center", weight="semibold")
a.set_yticks([0, -1, -2, -3], [m[0] for m in M], color="#191919")
a.tick_params(length=0)
a.set_xlim(0, 100)
a.grid(axis="x")
a.set_xlabel(
    "Success rate over 100 rounds (%), seeds 42 and 43. Line: 95% confidence interval"
)
a.spines["bottom"].set_visible(False)
save(f, "fig1_success_by_model")
# 2 distance
d = np.array(
    [
        math.hypot(
            float(r["blue_x"]) - float(r["pink_x"]),
            float(r["blue_y"]) - float(r["pink_y"]),
        )
        for r in R
    ]
)
E = [(0, 0.2), (0.2, 0.26), (0.26, 0.3), (0.3, 9)]
X = ["< 20", "20–26", "26–30", "≥ 30"]
demos = [121, 71, 37, 5]
f, (a, b) = plt.subplots(
    2,
    1,
    figsize=(6, 4.3),
    sharex=True,
    gridspec_kw={"height_ratios": [2.3, 1], "hspace": 0.32},
)
for l, c, h, mk, dy in (
    ("Diffusion, v3", "diffusion_v3_65k", A, "o", 3),
    ("ACT, v3", "act_v3_140k", B, "s", 0),
    ("ACT, v2", "act_v2", Or, "^", -1),
):
    v = col(c)
    y = [100 * v[(d >= lo) & (d < hi)].mean() for lo, hi in E]
    print(
        l,
        [
            (int(v[(d >= lo) & (d < hi)].sum()), int(((d >= lo) & (d < hi)).sum()))
            for lo, hi in E
        ],
    )
    a.plot(range(4), y, color=h, lw=2, marker=mk, ms=7, mec="white", mew=1.2, label=l)
    a.text(3.12, y[-1], f"{l} {y[-1]:.0f}%", va="center", color="#191919")
n = [int(((d >= lo) & (d < hi)).sum()) for lo, hi in E]
a.set_ylim(0, 100)
a.set_xlim(-0.4, 3.95)
a.grid(axis="y")
a.set_ylabel("Success rate (%)")
a.legend(frameon=False, loc="lower left", labelcolor="#191919")
b.bar(range(4), [100 * x / 234 for x in demos], width=0.3, color=B)
for i, x in enumerate(demos):
    b.text(i, 100 * x / 234 + 2, str(x), ha="center", color="#191919")
b.set_ylim(0, 65)
b.grid(axis="y")
b.set_ylabel("Share of v3\ndemos (%)")
b.set_xticks(range(4), [f"{x}\n({m} rounds)" for x, m in zip(X, n)])
b.set_xlabel("Start distance between the cups (cm). Numbers on bars: v3 demonstrations")
for z in (a, b):
    z.tick_params(length=0)
save(f, "fig2_success_by_cup_distance")
# 3 ablations
f, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)


def line(ax, x, cs, xl):
    y = []
    for i, c in enumerate(cs):
        v = col(c, "42")
        k, n = v.sum(), len(v)
        lo, hi = wil(k, n)
        y.append(100 * k / n)
        ax.plot([x[i]] * 2, [lo, hi], color="#666666", lw=1.1)
        ax.text(x[i], hi + 1.5, f"{y[-1]:.0f}%", va="bottom", ha="center")
    ax.plot(x, y, color=B, lw=2, marker="o", ms=7, mec="white", mew=1.2)
    ax.set_xticks(x)
    ax.set_xlim(0, max(x) * 1.17)
    ax.set_ylim(0, 100)
    ax.grid(axis="y")
    ax.set_xlabel(xl)
    ax.tick_params(length=0)


line(
    a,
    [20, 60, 100, 140],
    ["act_v3_20k", "act_v3_60k", "act_v3_100k", "act_v3_140k"],
    "Training steps (thousands)",
)
line(
    b,
    [25, 50, 100],
    ["act_v3_140k_exec25", "act_v3_140k_exec50", "act_v3_140k"],
    "Actions executed per prediction",
)
a.set_ylabel("Success rate (%)")
f.subplots_adjust(wspace=0.12)
save(f, "fig3_act_ablations")

# 4 loss (ACT and Diffusion optimise different losses, so separate panels and scales)
L = {
    l.split()[0]: np.array(
        [list(map(float, p.split(":"))) for p in l.split()[1].split(",")]
    )
    for l in Path(sys.argv[3]).read_text().splitlines()
}
f, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
for k, l, h, ls in (
    ("act_v3", "v3, 234 demos", B, "-"),
    ("act_v3_sub171", "v3 subset, 171 demos", "#6a4ce2", "--"),
    ("act_v2", "v2, 171 demos", Or, ":"),
):
    a.plot(L[k][:, 0] / 1e3, L[k][:, 1], color=h, lw=2, ls=ls, label=l)
b.plot(L["diffusion_v3"][:, 0] / 1e3, L["diffusion_v3"][:, 1], color=A, lw=2)
a.legend(frameon=False, labelcolor="#191919")
for z, t in ((a, "ACT (batch 8)"), (b, "Diffusion Policy, v3 (batch 32)")):
    z.set_yscale("log")
    z.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    z.minorticks_off()
    z.grid(axis="y")
    z.set_title(t, loc="left", fontsize=9, weight="semibold")
    z.set_xlabel("Training steps (thousands)")
    z.set_xlim(0)
    z.tick_params(length=0)
a.set_ylabel("Training loss (log scale)")
f.subplots_adjust(wspace=0.25)
save(f, "fig4_training_loss")

# 5 success where v2 had too few demos (blue-cup cells x 8.80-8.95, y 6.53-6.58) against everywhere else
gap = np.array([float(r["blue_x"]) < 8.95 and float(r["blue_y"]) >= 6.53 for r in R])
f, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
for z, m, t in (
    (ax[0], gap, f"Blue cup in the 3 cells v2 missed ({gap.sum()} rounds)"),
    (ax[1], ~gap, f"Blue cup anywhere else ({(~gap).sum()} rounds)"),
):
    for i, (l, c) in enumerate(
        [
            ("ACT, v2", "act_v2"),
            ("ACT, v3 (234 demos)", "act_v3_140k"),
            ("ACT, v3 subset (171)", "act_v3_sub171"),
            ("Diffusion, v3", "diffusion_v3_65k"),
        ]
    ):
        v = col(c)[m]
        p = 100 * v.mean()
        print(t, l, v.sum(), len(v))
        z.barh(-i, p, height=0.45, color=B)
        z.text(p + 2, -i, f"{p:.0f}%", va="center")
    z.set_yticks(
        [0, -1, -2, -3],
        ["ACT, v2", "ACT, v3 (234 demos)", "ACT, v3 subset (171)", "Diffusion, v3"],
        color="#191919",
    )
    z.set_xlim(0, 108)
    z.set_xticks([0, 50, 100])
    z.grid(axis="x")
    z.tick_params(length=0)
    z.set_title(t, loc="left", fontsize=8.5, weight="semibold")
    z.set_xlabel("Success rate (%)")
    z.spines["bottom"].set_visible(False)
f.subplots_adjust(wspace=0.12)
save(f, "fig5_success_in_v2_gap")
