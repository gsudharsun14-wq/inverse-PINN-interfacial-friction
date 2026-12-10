"""Section 5.2 figures from the fresh inverse-PINN training runs (new random networks) on synthetic data (Shah & London truth)."""
import os, sys, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
W = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(W, "data", "fresh", "runs"); OUT = os.path.join(W, "figs"); os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "font.weight": "bold", "axes.labelweight": "bold",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif:bold", "mathtext.it": "Liberation Serif:italic:bold", "mathtext.bf": "Liberation Serif:bold",
    "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": .8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": .8, "ytick.major.width": .8,
    "lines.linewidth": 1.4, "legend.frameon": False, "figure.constrained_layout.use": True, "savefig.facecolor": "white"})
TRUTH = (0.079, -0.25, 0.0, 0.0); START = (7.636933692523165e-04, 1.0293996733942334, 0.7074715507903042, 2.7322005959591293)
COL = {0: "#111111", 5: "#2a78d6", 10: "#eb6834", 15: "#1baf7a"}
def lab(ax, s): ax.set_title(f"({s})", loc="left", fontweight="bold", fontsize=10)
import torch
def load(L, sd):
    ck = torch.load(os.path.join(RUNS, f"LM_noise{L:02d}_seed{sd}.pkl.ckpt"), weights_only=False, map_location="cpu"); H = ck["B"]["hist"]
    n0 = sum(h["part"] == "A" for h in H)                     # epoch at which the HTC data loss and a, b, d, e enter
    return n0, np.arange(len(H)), {k: np.array([h[k] for h in H], float) for k in ("L_eq", "L_data", "a", "b", "d", "e")}
S = pd.read_excel(os.path.join(W, "adding_noise", "noise_results_fresh.xlsx"), sheet_name="per_run")
CASES = [(0, 0), (5, 1), (10, 1), (15, 1)]
NAMES = [r"$a$", r"$b$", r"$d$", r"$e$"]
def vline(a, n0): a.axvline(n0 - .5, color="#9a9994", lw=.8, ls=(0, (1, 1.5)), zorder=0)
XMAX = max(len(load(L, sd)[1]) for L, sd in CASES) + 3
# ---------------- Fig 1: losses
fig, ax = plt.subplots(1, 2, figsize=(190 * MM, 72 * MM))
for L, sd in CASES[::-1]:
    n0, ep, h = load(L, sd); lb = "Noise-free" if L == 0 else f"{L}% noise"
    ax[0].semilogy(ep, h["L_eq"], color=COL[L], label=lb)
    ax[1].semilogy(ep[n0:], h["L_data"][n0:], color=COL[L], label=lb)
    if L: ax[1].axhline(S[(S.noise_percent == L)].truth_vs_noisy_data_percent.mean() / 100, color=COL[L], lw=.9, ls=(0, (2, 2)))
for a in ax: a.set_xlim(-3, XMAX); a.set_xlabel("Epoch"); vline(a, n0)
ax[0].set_ylim(1e-7, 1e5); ax[0].set_ylabel(r"Equation loss, $L_{\mathrm{eq}}$"); lab(ax[0], "a")
h_, l_ = ax[0].get_legend_handles_labels(); ax[0].legend(h_[::-1], l_[::-1], loc="upper right")
ax[1].set_ylim(1e-4, 1); ax[1].set_ylabel(r"HTC data loss, $L_{\mathrm{data}}$"); lab(ax[1], "b")
ax[1].plot([], [], color="k", lw=.9, ls=(0, (2, 2)), label="Noise level of the data")
h_, l_ = ax[1].get_legend_handles_labels(); ax[1].legend(h_[:4][::-1] + h_[4:], l_[:4][::-1] + l_[4:], loc="lower left")
fig.savefig(os.path.join(OUT, "Fig_sec5_losses.png"), dpi=1000); plt.close(fig)
# ---------------- Fig 2: constants during training, noise-free (2 x 2)
n0, ep, h = load(0, 0)
fig, ax = plt.subplots(2, 2, figsize=(140 * MM, 112 * MM)); ax = ax.ravel()
for a, k, nm, i, s in zip(ax, "abde", NAMES, range(4), "abcd"):
    a.plot(ep, h[k], color=COL[5], label="Inverse PINN"); a.axhline(TRUTH[i], color="k", lw=1, ls=(0, (4, 2)), label="Shah & London (truth)")
    a.set_xlim(-3, len(ep) + 3); vline(a, n0)
    if k == "a": a.set_yscale("log")
    a.set_xlabel("Epoch"); a.set_ylabel(nm); lab(a, s)
    pos = {"a": (.40, .84, "center", "top"), "b": (.04, .3, "left", "bottom"), "d": (.96, .93, "right", "top"), "e": (.96, .93, "right", "top")}[k]
    a.text(pos[0], pos[1], f"Recovered: {h[k][-1]:.4f}\nTrue: {TRUTH[i]:g}", transform=a.transAxes, ha=pos[2], va=pos[3], fontsize=8)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=8.5)
fig.savefig(os.path.join(OUT, "Fig_sec5_constants_recovery.png"), dpi=1000); plt.close(fig)
# ---------------- Fig 3: constants during training for each noise level (2 x 2)
fig, ax = plt.subplots(2, 2, figsize=(140 * MM, 112 * MM)); ax = ax.ravel()
for L, sd in CASES:
    n0, ep, h = load(L, sd)
    for a, k in zip(ax, "abde"): a.plot(ep, h[k], color=COL[L], lw=1.2, label="Noise-free" if L == 0 else f"{L}% noise")
for a, k, nm, i, s_ in zip(ax, "abde", NAMES, range(4), "abcd"):
    a.axhline(TRUTH[i], color="k", lw=1, ls=(0, (4, 2)), label="Shah & London (truth)"); a.set_xlim(-3, XMAX); vline(a, n0)
    a.set_xlabel("Epoch"); a.set_ylabel(nm); lab(a, s_)
    if k == "a": a.set_yscale("log")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=8.5)
fig.savefig(os.path.join(OUT, "Fig_sec5_noise_constants.png"), dpi=1000); plt.close(fig)
print("data loss and a, b, d, e enter at epoch", n0)
print(S[["noise_percent", "seed", "a", "b", "d", "e", "fi_median_abs_err_percent", "NR_local_HTC_vs_truth_percent", "truth_vs_noisy_data_percent", "epochs", "minutes"]].round(4).to_string(index=False))
