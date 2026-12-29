"""Draw the three figures of the computational study.

    python3 analysis/make_figures.py

Reads results/phase2b/phase2b_reference.json and the tables in results/phase2c/
(written by analysis/derived_tables.py) and saves figures/price_fig1.png,
figures/predictors_fig2.png and figures/limits_fig3.png, each 7.2 in wide at 400 dpi.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "regular",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})
GREY = "#6B6B6B"


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            ha="left", va="bottom")


with open(os.path.join(RES, "phase2b", "phase2b_reference.json")) as fh:
    ref = json.load(fh)["ref"]

# ------------------------------------------------------------------ Figure 3 (price_fig1.png)
# Certified price P = V_A / V_OL - 1 of the divisible-effort model from the phase-2b runs
# (lower end of the certified interval, of width at most 0.02 points).  Panel a: family F1
# (6x6, T = 8, two searchers), lines join the medians over three seeds, small markers are
# the seeds.  Panel b: family F2s (7x7, T = 10), signals of accuracy 0.8 after periods 2 and
# 5, lines join the mean of the two target variants, small markers are the variants.
df = pd.DataFrame([dict(name=n, P=100 * (v["VA"] / v["OL_bound"] - 1)) for n, v in ref.items()])
f1 = df[df.name.str.startswith("F1_r6")].copy()
f1["kappa"] = f1.name.str.extract(r"_k([0-9.]+)_")[0].astype(float)
f1["design"] = f1.name.str.extract(r"_(A[1-4])_")[0]
f2 = df[df.name.str.startswith("F2s")].copy()
f2["acc"] = f2.name.str.extract(r"acc(\d+)")[0].astype(int)
f2["rho"] = f2.name.str.extract(r"rho([0-9.]+)")[0].astype(float)
f2["lam"] = f2.name.str.extract(r"lam([0-9.]+)")[0].astype(float)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.38))
designs = [("A1", "perfect, after period 2", "o", "#0B3C8C"),
           ("A2", "accuracy 0.8, after 2 and 4", "s", "#4A79C9"),
           ("A3", "accuracy 0.8, after 5", "^", "#C2410C"),
           ("A4", "accuracy 0.65, after 2 and 4", "D", "#E08A4C")]
ks = [1.5, 2, 4, 8]
for d, lab, mk, col in designs:
    sub = f1[f1.design == d]
    med = [sub[sub.kappa == k].P.median() for k in ks]
    ax1.plot(ks, med, marker=mk, color=col, lw=1.4, ms=4.5, label=f"{d}: {lab}", zorder=3)
    for k in ks:
        vals = sub[sub.kappa == k].P.values
        ax1.scatter([k] * len(vals), vals, marker=mk, s=9, color=col, alpha=0.35, lw=0, zorder=2)
ax1.set_xscale("log")
ax1.set_xticks(ks)
ax1.set_xticklabels(["1.5", "2", "4", "8"])
ax1.minorticks_off()
ax1.set_xlabel(r"Regime contrast $\kappa$ (ratio of glimpse probabilities)")
ax1.set_ylabel("Price of not replanning (%)")
ax1.set_title("Grid family: the price grows with contrast,\nearliness, and accuracy", loc="left")
ax1.set_xlim(1.35, 9.0)
ax1.set_ylim(0, 38)
ax1.legend(loc="upper left", fontsize=7, handlelength=1.6, borderaxespad=0.2)
panel_letter(ax1, "a")

lams = [0, 0.25, 0.5]
rhos = [(0.0, "o", "#0B3C8C", r"$\varrho=0$ (complementary)"), (0.5, "s", "#5E8FD6", r"$\varrho=0.5$"),
        (1.0, "^", "#C2410C", r"$\varrho=1$ (aligned)")]
sub8 = f2[f2.acc == 80]
for rho, mk, col, lab in rhos:
    s = sub8[sub8.rho == rho]
    mean = [s[s.lam == lv].P.mean() for lv in lams]
    ax2.plot(lams, mean, marker=mk, color=col, lw=1.4, ms=4.5, label=lab, zorder=3)
    for lv in lams:
        vals = s[s.lam == lv].P.values
        ax2.scatter([lv] * len(vals), vals, marker=mk, s=9, color=col, alpha=0.4, lw=0, zorder=2)
ax2.set_xticks(lams)
ax2.set_xticklabels(["0", "0.25", "0.5"])
ax2.set_xlim(-0.03, 0.53)
ax2.set_xlabel(r"Spatial share of the regime effect $\lambda$")
ax2.set_ylabel("Price of not replanning (%)")
ax2.set_title("Three platforms: the price follows the spatial\nshare, not the platform correlation", loc="left")
ax2.set_ylim(0, 2.6)
ax2.legend(loc="upper left", fontsize=7, handlelength=1.6, borderaxespad=0.2)
panel_letter(ax2, "b")
fig.savefig(os.path.join(OUT, "price_fig1.png"))
plt.close(fig)

# ------------------------------------------------------------------ Figure 4 (predictors_fig2.png)
# The 74 instances of phase 2b.  Panel a: first-order predictor Gamma_A / W_OL; the
# instances with Gamma_A = 0 are drawn as open markers at the labelled floor "0".
# Panel b: Frank-Wolfe gap Delta_A at the optimal fixed plan over V_OL, a certified upper
# bound on the price.  Dashed line: equality.  Log scales.
s1 = pd.read_csv(os.path.join(RES, "phase2c", "phase2c_instances.csv"))
s1 = s1[s1.section.str.startswith("S1")].copy()
s1["P"] = [100 * (ref[n]["VA"] / ref[n]["OL_bound"] - 1) for n in s1.instance]
s1["G"] = 100 * s1.Gamma_rel
s1["D"] = 100 * s1.Delta_A_rel
s1["fam"] = np.where(s1.instance.str.startswith("F1"), "F1", "F2s")
floor = 0.03

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.34))
sty = {"F1": dict(marker="o", color="#0B3C8C", label="Grid family F1 (n = 52)"),
       "F2s": dict(marker="^", color="#C2410C", label="Three platforms F2s (n = 22)")}
ticks = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
fmt = FuncFormatter(lambda v, p: "0" if abs(v - floor) < 1e-9 else f"{v:g}")
for fam, st in sty.items():
    s = s1[s1.fam == fam]
    pos, zer = s[s.G > 1e-7], s[s.G <= 1e-7]
    ax1.scatter(pos.G, pos.P, s=16, marker=st["marker"], color=st["color"], alpha=0.85, lw=0,
                label=st["label"], zorder=3)
    ax1.scatter([floor] * len(zer), zer.P, s=18, marker=st["marker"], facecolor="white",
                edgecolor=st["color"], lw=0.9, zorder=3)
    ax2.scatter(s.D, s.P, s=16, marker=st["marker"], color=st["color"], alpha=0.85, lw=0,
                label=st["label"], zorder=3)
for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot([0.02, 120], [0.02, 120], ls="--", lw=0.8, color=GREY, zorder=1)
    ax.set_ylim(0.03, 60)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_ylabel("Certified price (%)")
ax1.set_xlim(0.022, 120)
ax1.xaxis.set_major_locator(FixedLocator(ticks))
ax1.xaxis.set_major_formatter(fmt)
ax1.set_xlabel(r"First-order predictor $\Gamma_{\mathrm{A}}/W_{\mathrm{OL}}$ (%)")
ax1.set_title("The first-order value ranks the prices\nbut overstates them", loc="left")
ax1.text(0.035, 0.6, r"$\Gamma_{\mathrm{A}}=0$", fontsize=7, color=GREY, ha="left", va="bottom")
ax1.text(30, 45, "equality", fontsize=7, color=GREY, ha="right", va="center")
ax1.legend(loc="upper left", fontsize=7, handlelength=1.2, borderaxespad=0.2)
ax2.set_xlim(0.3, 120)
ax2.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30, 100]))
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
ax2.set_xlabel(r"Frank$-$Wolfe gap at the fixed plan $\Delta_{\mathrm{A}}(x^{\circ})/V_{\mathrm{OL}}$ (%)")
ax2.set_title("The gap at the fixed plan bounds every price\nand ranks them more closely", loc="left")
ax2.text(30, 45, "equality", fontsize=7, color=GREY, ha="right", va="center")
panel_letter(ax1, "a")
panel_letter(ax2, "b")
fig.savefig(os.path.join(OUT, "predictors_fig2.png"))
plt.close(fig)

# ------------------------------------------------------------------ Figure 5 (limits_fig3.png)
# Panel a: 8 grid instances with every detection rate multiplied by c (40 runs); certified
# price over the first-order predictor Gamma_A / W_OL, which does not depend on c.  Panel b:
# one grid instance with contrast 4 and a single binary signal of accuracy q after period
# tau (20 runs); price relative to the perfect signal at the same period.  Dashed curve:
# the bound 2q - 1; dotted curve: (2q - 1)^2, a post hoc comparison.
s5 = pd.read_csv(os.path.join(RES, "phase2c", "phase2c_S5.csv"))
s6 = pd.read_csv(os.path.join(RES, "phase2c", "phase2c_S6.csv"))
s5["ratio"] = s5.P_pct / s5.Gamma_rel_pct
s5["key"] = s5.kappa.astype(str) + s5.design + s5.seed.astype(str)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.34))
cs = [0.25, 0.5, 1, 2, 4]
for k, grp in s5.groupby("key"):
    grp = grp.sort_values("c")
    ax1.plot(grp.c, grp.ratio, color="#9AA9C2", lw=0.8, alpha=0.9, zorder=2)
med = s5.groupby("c").ratio.median()
ax1.plot(med.index, med.values, color="#0B3C8C", lw=1.8, marker="o", ms=4.5, zorder=3,
         label="median of 8 instances")
ax1.set_xscale("log")
ax1.minorticks_off()
ax1.set_xticks(cs)
ax1.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
ax1.set_ylim(0, 1.05)
ax1.set_xlim(0.21, 4.8)
ax1.axhline(1, ls="--", lw=0.8, color=GREY, zorder=1)
ax1.text(4.5, 0.97, r"first-order limit $\Gamma_{\mathrm{A}}/W_{\mathrm{OL}}$", fontsize=7, color=GREY,
         ha="right", va="top")
ax1.set_xlabel(r"Effort multiplier $c$ (all rates times $c$)")
ax1.set_ylabel(r"Price / $(\Gamma_{\mathrm{A}}/W_{\mathrm{OL}})$")
ax1.set_title("The price approaches the first-order\nvalue as effort becomes scarce", loc="left")
ax1.legend(loc="lower left", fontsize=7, handlelength=1.6, borderaxespad=0.2)
panel_letter(ax1, "a")

qq = np.linspace(0.5, 1, 101)
ax2.plot(qq, 2 * qq - 1, ls="--", lw=0.9, color=GREY, zorder=1)
ax2.plot(qq, (2 * qq - 1) ** 2, ls=":", lw=1.1, color=GREY, zorder=1)
taus = [(1, "o", "#0B3C8C"), (2, "s", "#4A79C9"), (4, "^", "#C2410C"), (6, "D", "#E08A4C")]
for tau, mk, col in taus:
    grp = s6[s6.tau == tau].sort_values("q")
    ax2.plot(grp.q, grp.price_over_price_q1, marker=mk, ms=4, lw=1.2, color=col,
             label=rf"signal after period {tau}", zorder=3)
ax2.text(0.70, 0.43, r"bound $2q-1$", fontsize=7, color=GREY, ha="right")
ax2.text(0.86, 0.36, r"$(2q-1)^2$", fontsize=7, color=GREY, ha="left")
ax2.set_xlim(0.48, 1.02)
ax2.set_ylim(-0.03, 1.05)
ax2.set_xlabel(r"Signal accuracy $q$")
ax2.set_ylabel("Price relative to a perfect signal")
ax2.set_title("A noisy signal is worth far less than its\nshare of the perfect signal", loc="left")
ax2.legend(loc="upper left", fontsize=7, handlelength=1.6, borderaxespad=0.2)
panel_letter(ax2, "b")
fig.savefig(os.path.join(OUT, "limits_fig3.png"))
plt.close(fig)
print("figures written to", os.path.abspath(OUT))
