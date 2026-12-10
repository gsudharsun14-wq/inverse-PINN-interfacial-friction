"""Influence of Re_c, Re_f and beta on f_i (two figures + table)."""
import os, sys, pickle, numpy as np, pandas as pd, matplotlib
# runs on the files of ../../cross_validation/code (NR solutions, cross-validation results)
SELF = os.path.dirname(os.path.abspath(__file__))
STEP2 = os.path.join(SELF, "..", "..", "cross_validation", "code")
sys.path.insert(0, STEP2); os.chdir(STEP2)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
import nr_core as N
BOOK = N.BOOK; KEYS = list(BOOK)
OUT = os.path.join(SELF, ".."); os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 12, "axes.linewidth": 1.1, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.edgecolor": "black",
                     "legend.fancybox": False, "savefig.facecolor": "white"})
NAMES = [r"Re$_c$", r"Re$_f$", r"$\beta$"]; COL = ["tab:blue", "tab:green", "tab:red"]
T1 = load("nr_T1.pkl"); G = groups(T1, BOOK, KEYS)                       # ln Re_c, ln Re_f, ln beta at every node
CEN = Centred(G.mean(0)); X = G - CEN.m
FOLDS = [pickle.load(open(os.path.join(HERE, "cv", f"pinn_fold{k}.pkl"), "rb"))["abde"] for k in range(5)]
EXP = np.array([T_LEARNED[1:]] + [f[1:] for f in FOLDS])                  # row 0: all data, rows 1-5: CV folds


def savefig(fig, name):
    fig.savefig(os.path.join(OUT, "figures", name + ".png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "figures", name + ".pdf"), bbox_inches="tight"); plt.close(fig); print("saved", name)


# ---------------------------------------------------------------- Figure 1: how much each group changes f_i over the ISS data
lo, hi = np.percentile(G, 5, axis=0), np.percentile(G, 95, axis=0)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
p = np.linspace(5, 95, 61)
rows = []
for i in range(3):
    xg = np.percentile(G[:, i], p) - CEN.m[i]                            # group value at each percentile, centred
    F = np.exp(np.outer(EXP[:, i], xg))                                   # factor on f_i from this term alone
    ax[0].fill_between(p, F[1:].min(0), F[1:].max(0), color=COL[i], alpha=0.25, lw=0)
    ax[0].plot(p, F[0], color=COL[i], lw=2.4, label=f"{NAMES[i]}:  exponent {EXP[0, i]:.2f},  range "
               + (f"{np.exp(lo[i]):.3g}–{np.exp(hi[i]):.3g}" if i == 2 else f"{np.exp(lo[i]):,.0f}–{np.exp(hi[i]):,.0f}"))
    fac = [np.exp(EXP[r, i] * (hi[i] - lo[i])) for r in range(6)]
    rows.append(dict(group=["Re_c", "Re_f", "beta"][i], exponent=EXP[0, i], exponent_CV_min=EXP[1:, i].min(), exponent_CV_max=EXP[1:, i].max(),
                     group_5pct=np.exp(lo[i]), group_95pct=np.exp(hi[i]), group_range_factor=np.exp(hi[i] - lo[i]),
                     fi_factor_over_range=fac[0], fi_factor_CV_min=min(fac[1:]), fi_factor_CV_max=max(fac[1:])))
ax[0].set_yscale("log"); ax[0].axhline(1, color="k", lw=0.8)
ax[0].set_xlabel("position of the group within the ISS data (percentile)")
ax[0].set_ylabel(r"$f_i \,/\, f_{i,\mathrm{ref}}$  from this group alone")
ax[0].set_title("(a) change of $f_i$ across the measured range of each group", fontsize=12)
ax[0].legend(fontsize=9.5, loc="upper left"); ax[0].grid(ls="--", alpha=0.4, which="both")
ax[0].text(0.98, 0.03, "lines: correlation learned from all 498 tests\nbands: the 5 cross-validation correlations",
           transform=ax[0].transAxes, ha="right", va="bottom", fontsize=9)
# (b) share of the variation of ln f_i over all data nodes, from each term (covariance decomposition; shares add to 1)
share = []
for r in range(6):
    terms = X * EXP[r]; lnf = terms.sum(1); V = lnf.var()
    share.append([np.cov(terms[:, i], lnf)[0, 1] / V for i in range(3)])
share = np.array(share)
b = ax[1].bar(range(3), 100 * share[0], color=COL, width=0.6)
ax[1].errorbar(range(3), 100 * share[0], yerr=[100 * (share[0] - share[1:].min(0)), 100 * (share[1:].max(0) - share[0])],
               fmt="none", ecolor="k", capsize=6)
for i in range(3):
    ax[1].text(i, 100 * share[0, i] + (6 if share[0, i] >= 0 else -10), f"{100 * share[0, i]:.0f} %", ha="center", fontsize=11)
    rows[i]["share_of_fi_variation_pct"] = 100 * share[0, i]
    rows[i]["share_CV_min_pct"] = 100 * share[1:, i].min(); rows[i]["share_CV_max_pct"] = 100 * share[1:, i].max()
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(NAMES)
ax[1].set_ylabel(r"share of the variation of $\ln f_i$ over all data  [%]"); ax[1].set_ylim(-25, 115)
ax[1].set_title("(b) which group drives the variation of $f_i$", fontsize=12); ax[1].grid(axis="y", ls="--", alpha=0.4)
fig.tight_layout(); savefig(fig, "FIG_influence_on_fi")

# ---------------------------------------------------------------- Figure 2: why it matters - HTC bias of Shah & London vs each group
SL = pickle.load(open(os.path.join(HERE, "cv", "nr_ShahLondon.pkl"), "rb"))
rec, idx = [], 0
for k in KEYS:
    n = T1[k]["n"]; g = G[idx:idx + n]; idx += n
    hx = BOOK[k]["h"].to_numpy(float)
    def bias(r):
        m_ = min(r["n"], n); h = r["h"][:m_]; x = hx[:m_]; ok = np.isfinite(h) & (x > 0)
        return 100 * (h[ok].mean() / x[ok].mean() - 1)
    rec.append(dict(test=k, Re_c=np.exp(g[:, 0].mean()), Re_f=np.exp(g[:, 1].mean()), beta=np.exp(g[:, 2].mean()),
                    bias_SL=bias(SL[k]), bias_new=bias(T1[k])))
D = pd.DataFrame(rec)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
binrows = []
for i, (c, lab) in enumerate(zip(["Re_c", "Re_f", "beta"], NAMES)):
    D["bin"] = pd.qcut(D[c], 8, labels=False)
    B = D.groupby("bin").agg(x=(c, "median"), sl=("bias_SL", "mean"), sl_sd=("bias_SL", "std"),
                             nw=("bias_new", "mean"), nw_sd=("bias_new", "std"), n=("test", "size"))
    ax[i].scatter(D[c], D.bias_SL, s=7, color="0.75", zorder=1)
    ax[i].scatter(D[c], D.bias_new, s=7, color="#f4a6a6", zorder=1)
    ax[i].errorbar(B.x, B.sl, yerr=B.sl_sd, fmt="s-", color="0.25", ms=6, capsize=3, lw=1.8, zorder=3, label="Shah & London")
    ax[i].errorbar(B.x, B.nw, yerr=B.nw_sd, fmt="o-", color="crimson", ms=6, capsize=3, lw=1.8, zorder=3, label="learned $f_i$")
    ax[i].axhline(0, color="k", lw=0.9); ax[i].set_xscale("log"); ax[i].set_xlabel(f"test-averaged {lab}")
    ax[i].set_ylim(-60, 80); ax[i].grid(ls="--", alpha=0.4, which="both")
    ax[i].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[i].set_xlim(D[c].min() / 1.15, D[c].max() * 1.15)
    r_sl = np.corrcoef(np.log(D[c]), D.bias_SL)[0, 1]; r_nw = np.corrcoef(np.log(D[c]), D.bias_new)[0, 1]
    ax[i].text(0.03, 0.97, f"correlation of the HTC error with ln {c.replace('beta', 'β')}:\nShah & London  r = {r_sl:+.2f}\nlearned $f_i$       r = {r_nw:+.2f}",
               transform=ax[i].transAxes, va="top", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="0.6"))
    ax[i].set_title(f"({'abc'[i]}) HTC error vs {lab}", fontsize=12)
    B = B.reset_index(); B.insert(0, "group", c); binrows.append(B)
    rows[i]["corr_HTCerror_ShahLondon"] = r_sl; rows[i]["corr_HTCerror_learned"] = r_nw
ax[0].set_ylabel(r"$\bar h_{model}/\bar h_{exp} - 1$  [%]   (per test)"); ax[0].legend(loc="lower left", fontsize=10)
fig.text(0.5, -0.03, "dots: the 498 ISS tests; lines: mean ± standard deviation in 8 equal-count bins", ha="center", fontsize=10)
fig.tight_layout(); savefig(fig, "FIG_HTC_error_vs_groups")

T = pd.DataFrame(rows)
with pd.ExcelWriter(os.path.join(OUT, "influence_results.xlsx"), engine="openpyxl") as xw:
    T.to_excel(xw, sheet_name="influence_summary", index=False)
    pd.concat(binrows).rename(columns={"sl": "bias_ShahLondon_mean", "sl_sd": "bias_ShahLondon_std", "nw": "bias_learned_mean",
                                       "nw_sd": "bias_learned_std", "n": "tests"}).to_excel(xw, sheet_name="HTC_error_bins", index=False)
    D.drop(columns="bin").to_excel(xw, sheet_name="per_test", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string())
