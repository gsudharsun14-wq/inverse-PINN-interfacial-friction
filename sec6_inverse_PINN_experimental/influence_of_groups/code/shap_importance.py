"""Panel (a) candidates: SHAP importance of Re_c, Re_f, beta for the learned f_i (all ISS nodes)."""
import os, numpy as np, pandas as pd, matplotlib, shap
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import sys
SELF = os.path.dirname(os.path.abspath(__file__))
STEP2 = os.path.join(SELF, "..", "..", "cross_validation", "code"); sys.path.insert(0, STEP2); os.chdir(STEP2)
from common import *
import nr_core as N
OUT = os.path.join(SELF, "..", "figures")
G = groups(load("nr_T1.pkl"), N.BOOK, list(N.BOOK)); C = Centred(load("centroid.pkl")); q = C.q(T_LEARNED)
lnf = lambda X: q[0] + (X - C.m) @ q[1:]                                  # ln f_i of the learned correlation
# SHAP on ln f_i with the SHAP library (model-agnostic permutation explainer on a subsample) -> checks the exact values
rng = np.random.default_rng(0); sub = G[rng.choice(len(G), 2000, replace=False)]; bg = G[rng.choice(len(G), 200, replace=False)]
ex = shap.Explainer(lnf, shap.maskers.Independent(bg, max_samples=200), algorithm="permutation")
sv_lib = ex(sub, silent=True).values
sv_exact = (sub - bg.mean(0)) * q[1:]
print("SHAP library vs exact (max abs diff):", np.abs(sv_lib - sv_exact).max())
PHI = (G - G.mean(0)) * q[1:]                                            # exact SHAP for all 133k nodes (additive model)
imp = np.abs(PHI).mean(0)
y = lnf(G)
stats = pd.DataFrame({"group": ["Re_c", "Re_f", "beta"], "exponent": q[1:], "mean_abs_SHAP_lnfi": imp,
                      "typical_factor_on_fi": np.exp(imp), "share_of_total_mean_abs_SHAP_pct": 100 * imp / imp.sum(),
                      "pearson_ln": [pearsonr(G[:, i], y)[0] for i in range(3)], "spearman": [spearmanr(G[:, i], y)[0] for i in range(3)]})
print(stats.round(3).to_string()); stats.to_csv(os.path.join(OUT, "importance_measures.csv"), index=False)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 13, "axes.linewidth": 1.1, "savefig.facecolor": "white"})
order = [2, 1, 0]; LAB = [r"Re$_c$", r"Re$_f$", r"$\beta$"]; COL = {0: "#1f77b4", 1: "#2ca02c", 2: "#d62728"}
# candidate A: mean |SHAP| bars
fig, ax = plt.subplots(figsize=(6.2, 5))
ax.bar(range(3), [100 * imp[i] / imp.sum() for i in order], color=[COL[i] for i in order], width=0.6)
for k, i in enumerate(order):
    ax.text(k, 100 * imp[i] / imp.sum() + 1.5, f"{100 * imp[i] / imp.sum():.0f} %", ha="center", fontsize=16, fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels([LAB[i] for i in order], fontsize=17); ax.set_ylim(0, 60)
ax.set_ylabel(r"importance for $f_i$:  share of mean |SHAP|  [%]"); ax.grid(axis="y", ls="--", alpha=0.4)
ax.set_title(r"(a) Which group controls $f_i$?", fontsize=15)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "panel_a_SHAP_bars.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
# candidate B: SHAP beeswarm with the importance written on each row
fig, ax = plt.subplots(figsize=(8.2, 5))
sel = rng.choice(len(G), 6000, replace=False)
for k, i in enumerate(order):
    v = PHI[sel, i] / np.log(10); z = (G[sel, i] - np.percentile(G[:, i], 2)) / (np.percentile(G[:, i], 98) - np.percentile(G[:, i], 2))
    jit = rng.normal(0, 0.10, len(v)) * np.clip(1 - np.abs(v) / 2.0, 0.25, 1)
    sc = ax.scatter(np.clip(v, -1.95, 1.95), 2 - k + jit, c=np.clip(z, 0, 1), cmap="coolwarm", s=5, alpha=0.6, edgecolor="none")
    ax.text(2.05, 2 - k, f"{100 * imp[i] / imp.sum():.0f} %", va="center", fontsize=15, fontweight="bold", color=COL[i])
ax.text(2.05, 2.55, "importance", fontsize=11, ha="left")
ax.axvline(0, color="k", lw=0.9); ax.set_yticks([2, 1, 0]); ax.set_yticklabels([LAB[i] for i in order], fontsize=17)
ax.set_xlim(-2, 2); ax.set_ylim(-0.6, 2.75)
ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(["÷100", "÷10", "no change", "×10", "×100"])
ax.set_xlabel(r"effect of the group on $f_i$  (SHAP value)")
cb = fig.colorbar(sc, ax=ax, ticks=[0, 1], fraction=0.04, pad=0.13); cb.ax.set_yticklabels(["low", "high"]); cb.set_label("value of the group")
ax.set_title(r"(a) Effect of each group on $f_i$", fontsize=15); ax.grid(axis="x", ls="--", alpha=0.4)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "panel_a_SHAP_beeswarm.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
print("saved")
