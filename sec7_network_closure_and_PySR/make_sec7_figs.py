"""Section 7 figure (PySR closure), bold serif style of the Section 5-6 figures.
Inputs (same folder): SR_equations_pysr.csv (PySR Pareto front), NR_PySR19_per_test.csv (Newton-Raphson with the selected
complexity-19 formula, from run_pysr_nr.py). Output: Fig_sec7_PySR.png (1000 dpi)"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator, FuncFormatter
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
MM = 1 / 25.4
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "font.weight": "bold", "axes.labelweight": "bold",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif:bold", "mathtext.it": "Liberation Serif:italic:bold", "mathtext.bf": "Liberation Serif:bold",
    "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": .8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": .8, "ytick.major.width": .8,
    "lines.linewidth": 1.4, "legend.frameon": False, "figure.constrained_layout.use": True, "savefig.facecolor": "white"})
BLUE, STAR = "#2a78d6", "#eb6834"
def lab(ax, s): ax.set_title(f"({s})", loc="left", fontweight="bold", fontsize=10)

EQ = pd.read_csv("SR_equations_pysr.csv"); SEL = EQ[EQ.complexity == 19].iloc[0]
P = pd.read_csv("NR_PySR19_per_test.csv"); e = 100 * (P.h_PySR / P.h_exp - 1)
fig, ax = plt.subplots(1, 2, figsize=(190 * MM, 92 * MM))

# (a) Pareto front: RMSE of ln f_i (formula vs network f_i) vs complexity, selected formula written in the panel
a = ax[0]
a.plot(EQ.complexity, EQ.rmse_lnfi, "-o", color=BLUE, ms=4, lw=1.3, zorder=2)
a.plot(SEL.complexity, SEL.rmse_lnfi, marker="*", ms=13, color=STAR, mec="k", mew=.5, ls="none", zorder=3)
a.set_xlim(0, 26); a.set_ylim(0, 1.4); a.set_xticks([0, 5, 10, 15, 20, 25])
a.set_xlabel("Complexity"); a.set_ylabel(r"RMSE of ln $f_i$ (formula vs network) [–]")
# selected formula written for f_i (identical to the PySR output: ln f_i = 2u_b + u_c + 0.5736 u_f - 1.6288 tanh(u_b) tanh(u_c) - 5.4458,
# u = ln(group) - mean ln(group) over the data); reference values = exp(mean ln group): Re_c0 = 34,392, Re_f0 = 1,059.4, beta0 = 0.005812
F = (r"Selected formula (complexity 19):" "\n"
     r"$f_i$ = 4.31$\times$10$^{-3}\,$($Re_c/Re_{c,0}$)($Re_f/Re_{f,0}$)$^{0.574}$($\beta/\beta_0$)$^{2}$" "\n"
     r"$\;\;\;\;\;\;\;\;\times$ exp[−1.629 tanh($\xi_c$) tanh($\xi_\beta$)]" "\n"
     r"$\xi_c$ = ln($Re_c/Re_{c,0}$),  $\xi_\beta$ = ln($\beta/\beta_0$)" "\n"
     r"$Re_{c,0}$ = 34,390,  $Re_{f,0}$ = 1,059,  $\beta_0$ = 0.00581")
a.annotate(F, xy=(SEL.complexity, SEL.rmse_lnfi), xytext=(.97, .95), textcoords="axes fraction", ha="right", va="top", multialignment="left",
           fontsize=7.6, linespacing=1.45, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.5", lw=.6),
           arrowprops=dict(arrowstyle="-|>", color="0.3", lw=.7, shrinkB=6, connectionstyle="arc3,rad=-0.15"))
lab(a, "a")

# (b) HTC parity, Newton-Raphson with the PySR formula
b = ax[1]
b.scatter(P.h_exp / 1e3, P.h_PySR / 1e3, s=14, facecolors="none", edgecolors=BLUE, linewidths=.8, marker="^")
b.set_xscale("log"); b.set_yscale("log"); lo, hi = 0.2, 2.5
b.plot([lo, hi], [lo, hi], "k-", lw=1); b.plot([lo, hi], [1.3 * lo, 1.3 * hi], "k--", lw=.8); b.plot([lo, hi], [lo / 1.3, hi / 1.3], "k--", lw=.8)
b.set_xlim(lo, hi); b.set_ylim(lo, hi); b.set_aspect("equal")
t = [0.2, 0.3, 0.4, 0.6, 0.8, 1, 1.5, 2, 2.5]
for ax_ in (b.xaxis, b.yaxis):
    ax_.set_major_locator(FixedLocator(t)); ax_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax_.set_minor_formatter(NullFormatter())
b.text(1.05, 1.95, "+30%", fontsize=8); b.text(0.40, 0.255, "−30%", fontsize=8)
b.set_xlabel(r"$\bar{h}_{\mathrm{exp}}$ [kW m$^{-2}$ K$^{-1}$]"); b.set_ylabel(r"$\bar{h}_{\mathrm{model}}$ [kW m$^{-2}$ K$^{-1}$]")
b.text(.96, .04, f"PySR formula\nMAE = {e.abs().mean():.2f}%\nwithin ±30%: {100 * (e.abs() <= 30).mean():.1f}%\n{len(P)} tests",
       transform=b.transAxes, ha="right", va="bottom", fontsize=8.5)
lab(b, "b")
fig.savefig("Fig_sec7_PySR.png", dpi=1000); plt.close(fig)
print(f"selected: complexity {SEL.complexity}, RMSE {SEL.rmse_lnfi:.4f}; NR MAE {e.abs().mean():.3f}%, within30 {100*(e.abs()<=30).mean():.1f}%, {len(P)} tests")
