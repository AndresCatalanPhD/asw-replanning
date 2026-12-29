"""Draw the schematic figure of the paper: platform effect against spatial effect, and a
fixed plan against an adaptive policy.

    python3 analysis/make_schematic.py

Saves figures/where_which_schematic.pdf, 7.2 in wide.  The figure is a schematic and uses
no run records: a 6x6 area with one region of likely target positions, the same in every
map; cell shading is the detection rate of one searcher, a base rate that is slightly
higher near the lower edge multiplied by a regime factor.  Under the platform effect the
factor is the same in every cell (1 in regime 1, 0.38 in regime 2); under the spatial
effect it is high in the left half in regime 1 and in the right half in regime 2.  The
routes are drawn by hand through the cells where the rate times the presence of the target
is high, with one move per period.  The lower panel shows binary signals after periods 2
and 4 and the tree of signal histories that they create.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "regular",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})
GREY, ROUTE, NAVY = "#6B6B6B", "#C2410C", "#0B3C8C"
cmap = mcolors.LinearSegmentedColormap.from_list("rate", plt.cm.Blues(np.linspace(0.08, 0.80, 256)))

n = 6
cc, rr = np.meshgrid(np.arange(n), np.arange(n))
base = 0.85 - 0.06 * rr
pres = np.exp(-((cc - 2.5) / 1.35) ** 2 - ((rr - 2.7) / 0.95) ** 2)
pres = pres / pres.max()
rate_pe = [base * 1.0, base * 0.38]
left = (cc <= 2).astype(float)
rate_se = [base * (0.32 + 0.68 * left), base * (0.32 + 0.68 * (1 - left))]
route_same = [(2, 0), (2, 1), (2, 2), (3, 2), (3, 3), (2, 3), (2, 4)]
route_left = [(2, 0), (1, 1), (1, 2), (2, 2), (2, 3), (1, 3), (1, 4)]
route_right = [(2, 0), (3, 1), (3, 2), (4, 2), (4, 3), (3, 3), (3, 4)]


def draw_map(ax, rate, route, label):
    ax.imshow(rate, origin="lower", cmap=cmap, vmin=0, vmax=1, extent=(-0.5, n - 0.5, -0.5, n - 0.5),
              interpolation="nearest")
    for k in range(n + 1):
        ax.axhline(k - 0.5, color="white", lw=0.6)
        ax.axvline(k - 0.5, color="white", lw=0.6)
    m = pres > 0.18
    ax.scatter(cc[m], rr[m], s=34 * pres[m], color="#1A1A1A", edgecolor="white", lw=0.5, zorder=3)
    xs, ys = zip(*route)
    ax.plot(xs, ys, color=ROUTE, lw=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.add_patch(FancyArrowPatch((xs[-2], ys[-2]), (xs[-1], ys[-1] + 0.25), arrowstyle="-|>",
                                 mutation_scale=9, color=ROUTE, lw=2.0, zorder=4))
    ax.plot(xs[0], ys[0], marker="^", ms=6, color="white", mec=ROUTE, mew=1.4, zorder=5)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#BFBFBF")
        s.set_linewidth(0.6)
    ax.set_title(label, loc="center", fontsize=8, pad=3)


fig = plt.figure(figsize=(7.2, 4.4))
top, bottom = fig.subfigures(2, 1, height_ratios=[2.65, 1.45], hspace=0.0)
fa, fb = top.subfigures(1, 2, wspace=0.04)
for f, rates, routes, letter, title in (
        (fa, rate_pe, (route_same, route_same), "a",
         "Platform effect: the regime scales detection\neverywhere, and the best route does not change"),
        (fb, rate_se, (route_left, route_right), "b",
         "Spatial effect: the regime changes where\ndetection is likely, and the best route changes")):
    axs = f.subplots(1, 2, gridspec_kw=dict(wspace=0.10, left=0.08, right=0.97, bottom=0.18, top=0.75))
    for ax, rate, route, lab in zip(axs, rates, routes, ("Regime 1", "Regime 2")):
        draw_map(ax, rate, route, lab)
    f.text(0.0, 0.985, letter, ha="left", va="top", fontsize=10, fontweight="bold")
    f.text(0.045, 0.985, title, ha="left", va="top", fontsize=9)

kax = top.add_axes([0.04, 0.045, 0.10, 0.032])
kax.imshow(np.linspace(0, 1, 100)[None, :], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1))
kax.set_xticks([0, 1])
kax.set_xticklabels(["low", "high"])
kax.set_yticks([])
kax.tick_params(length=0, pad=1.5)
for s in kax.spines.values():
    s.set_visible(False)
top.text(0.155, 0.061, "detection rate", fontsize=8, va="center", ha="left")
handles = [Line2D([], [], ls="", marker="o", ms=5, color="#1A1A1A", mec="white", mew=0.5,
                  label="likely positions of the target"),
           Line2D([], [], color=ROUTE, lw=2.0, marker="^", ms=6, mfc="white", mec=ROUTE, mew=1.4,
                  markevery=[0], label="best route of one searcher, from its start")]
top.legend(handles=handles, loc="center left", bbox_to_anchor=(0.31, 0.061), ncol=2, fontsize=8,
           handlelength=1.8, columnspacing=1.6, frameon=False, borderaxespad=0)

ax = bottom.subplots(gridspec_kw=dict(left=0.16, right=0.80, bottom=0.24, top=0.62))
T, s1, s2 = 8, 2, 4
ax.plot([0, T], [1.55, 1.55], color=GREY, lw=2.0, solid_capstyle="butt")
ax.plot([0, s1], [0.55, 0.55], color=NAVY, lw=2.0, solid_capstyle="butt")
for d1 in (+1, -1):
    y1 = 0.55 + 0.30 * d1
    ax.plot([s1, s1 + 0.35, s2], [0.55, y1, y1], color=NAVY, lw=1.6, solid_joinstyle="round")
    for d2 in (+1, -1):
        y2 = y1 + 0.12 * d2
        ax.plot([s2, s2 + 0.35, T], [y1, y2, y2], color=NAVY, lw=1.2, solid_joinstyle="round")
for s in (s1, s2):
    ax.plot([s, s], [0.0, 1.95], color=GREY, ls=(0, (2, 2)), lw=0.8, zorder=0, clip_on=False)
    ax.text(s, 2.0, "signal", ha="center", va="bottom", fontsize=7, color=GREY)
ax.text(-0.15, 1.55, "Fixed plan", ha="right", va="center", fontsize=8)
ax.text(-0.15, 0.55, "Adaptive policy", ha="right", va="center", fontsize=8)
ax.text(T + 0.15, 1.55, "one route, chosen\nbefore the mission", ha="left", va="center", fontsize=7, color=GREY)
ax.text(T + 0.15, 0.55, "one route for each\nhistory of signals", ha="left", va="center", fontsize=7, color=GREY)
ax.set_xlim(0, T)
ax.set_ylim(0.0, 1.85)
ax.set_xticks(range(0, T + 1))
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Period")
bottom.text(0.0, 0.985, "c", ha="left", va="top", fontsize=10, fontweight="bold")
bottom.text(0.045, 0.985, "A fixed plan commits to one route; an adaptive policy revises the\n"
            "routes only when a signal about the regime arrives", ha="left", va="top", fontsize=9)

fig.savefig(os.path.join(OUT, "where_which_schematic.pdf"))
plt.close(fig)
print("schematic written to", os.path.abspath(os.path.join(OUT, "where_which_schematic.pdf")))
