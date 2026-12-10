"""Simple 1x2 figure: which group matters most for f_i and for the HTC.
(a) SHAP importance of each group for the learned f_i over all data nodes: share of the mean |SHAP value| of ln f_i
    (exact for the power law, which is additive in log space; checked against the SHAP library in shap_importance.py)
(b) HTC MAE of Newton-Raphson when the group is removed from the learned f_i (its exponent set to 0, f_i unchanged at
    the centre of the data, other constants not refitted). Runs inside the Step 2 code folder (needs its NR results)."""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SELF = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(SELF, "..")
STEP2 = os.path.join(SELF, "..", "..", "cross_validation", "code"); sys.path.insert(0, STEP2); sys.path.insert(0, SELF); os.chdir(STEP2)
from common import *
import nr_core as N
if __name__ == "__main__":
    if load("nr_without_beta.pkl") is None:
        os.system(f'"{sys.executable}" "{os.path.join(SELF, "remove_one_group_NR.py")}"')
    BOOK = N.BOOK; KEYS = list(BOOK)
    G = groups(load("nr_T1.pkl"), BOOK, KEYS); C = Centred(load("centroid.pkl")); q = C.q(T_LEARNED); lnf = q[0] + (G - C.m) @ q[1:]
    PHI = (G - G.mean(0)) * q[1:]                                         # SHAP values of ln f_i (Re_c, Re_f, beta)
    imp = np.abs(PHI).mean(0); R2 = [100 * imp[i] / imp.sum() for i in (2, 1, 0)]     # beta, Re_f, Re_c
    import pickle
    SL = pickle.load(open(os.path.join(STEP2, "cv", "nr_ShahLondon.pkl"), "rb"))
    mae = dict(SL=N.avg_mae(SL)[0], full=N.avg_mae(load("nr_T1.pkl"))[0],
               beta=N.avg_mae(load("nr_without_beta.pkl"))[0], Re_f=N.avg_mae(load("nr_without_Re_f.pkl"))[0],
               Re_c=N.avg_mae(load("nr_without_Re_c.pkl"))[0])
    print("SHAP share % (beta, Re_f, Re_c):", np.round(R2, 1)); print("MAE %:", {k: round(v, 2) for k, v in mae.items()})

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 13, "axes.linewidth": 1.1, "savefig.facecolor": "white"})
    COL = ["#d62728", "#2ca02c", "#1f77b4"]; LAB = [r"$\beta$", r"Re$_f$", r"Re$_c$"]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.3), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax[0].bar(range(3), R2, color=COL, width=0.6)
    for i, v in enumerate(R2):
        ax[0].text(i, v + 2, f"{v:.0f} %", ha="center", fontsize=16, fontweight="bold")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(LAB, fontsize=17); ax[0].set_ylim(0, 60)
    ax[0].set_ylabel(r"importance for $f_i$: share of mean |SHAP|  [%]")
    ax[0].set_title(r"(a) Which group controls $f_i$?  (SHAP)", fontsize=15); ax[0].grid(axis="y", ls="--", alpha=0.4)

    names = ["Shah &\nLondon", "learned $f_i$\n(all groups)", r"without $\beta$", r"without Re$_f$", r"without Re$_c$"]
    vals = [mae["SL"], mae["full"], mae["beta"], mae["Re_f"], mae["Re_c"]]; cols = ["0.55", "0.15"] + COL
    ax[1].bar(range(5), vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.35, f"{v:.1f} %", ha="center", fontsize=14, fontweight="bold")
    ax[1].axhline(mae["full"], color="0.15", ls="--", lw=1)
    ax[1].set_xticks(range(5)); ax[1].set_xticklabels(names, fontsize=12.5); ax[1].set_ylim(0, 21)
    ax[1].set_ylabel("HTC error of the annular model, MAE  [%]")
    ax[1].set_title(r"(b) HTC error when one group is removed from $f_i$", fontsize=15); ax[1].grid(axis="y", ls="--", alpha=0.4)
    fig.tight_layout()
    for ext, kw in (("png", dict(dpi=600)), ("pdf", {})):
        fig.savefig(os.path.join(OUT, "figures", f"FIG_influence_beta_Ref_Rec.{ext}"), bbox_inches="tight", **kw)
    print("saved")
