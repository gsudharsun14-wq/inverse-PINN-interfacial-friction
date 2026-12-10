"""STEP 0 of the synthetic-data study (run once, before the two subfolders).
  1. Truth: Newton-Raphson with Shah & London, f_i = 0.079 Re_c^-0.25 (a, b, d, e = 0.079, -0.25, 0, 0), on the 83-test
     subset -> noise-free synthetic local HTC at every node (data/synthetic_truth_nodes.pkl).
  2. Synthetic datasets h_exp = h_true (1 + s N(0,1)), s = 0, 5, 10, 15 % (data/synthetic_noiseXX_seedY.pkl).
  3. Part A of the inverse PINN at the START constants (the power law learned from the ISS data, b = 1.03, d = 0.71,
     e = 2.73): the four equations solved from random network outputs, no HTC data (data/partA_state_start.pt).
     Every optimizer and every noise level starts Part B from this same state.
  4. FIG_synthetic_data.png: truth vs noisy local HTC for one test, and the start f_i vs the true f_i over the data.
usage: python step0_synthetic_data_and_partA.py
"""
import os, sys
import numpy as np, pandas as pd
TOP = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(TOP, "shared"))
from synth_common import *

NOISES, SEEDS = [0.0, 0.05, 0.10, 0.15], [1, 2]


def main():
    T = truth_nodes()
    print(f"synthetic truth: {T.test_number.nunique()} tests, {len(T):,} nodes")
    files = {(0.0, 0): synthetic_dataset(0.0, 0)}
    for s in NOISES[1:]:
        for sd in SEEDS:
            files[(s, sd)] = synthetic_dataset(s, sd)
    if not os.path.exists(PARTA_CKPT):
        out = os.path.join(DATA, "partA_run.pkl")
        if os.path.exists(out):
            os.remove(out)
        r = run_pinn(files[(0.0, 0)], out, os.path.join(DATA, "log_partA.txt"), env={"PARTA_ONLY": "1"})
        print(f"Part A at the start constants: {r['minutes']:.1f} min")
    # ------------------------------------------------------------------ figure
    sys.path.insert(0, os.path.join(TOP, "shared")); import plots, matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    k = T.groupby("test_number").size().sort_values().index[len(T.test_number.unique()) // 2]   # a test of median length
    nd = nodes_subset(); z = nd[nd.test_number == k].z_m.to_numpy()
    ax = axs[0]
    for (s, sd), mk, c in [((0.15, 1), "^", "#c62828"), ((0.10, 1), "s", "#ef6c00"), ((0.05, 1), "o", "#1565c0")]:
        D = pd.read_pickle(files[(s, sd)])["Nodes_ISS"]; h = D[D.test_number == k].h_exp_W_m2K.to_numpy()
        ax.plot(z[:len(h)][::3], h[::3] / 1e3, mk, ms=3.5, mfc="none", color=c, lw=0, label=f"{int(100 * s)} % Gaussian noise")
    h0 = T[T.test_number == k].h_true.to_numpy()
    ax.plot(z[:len(h0)], h0 / 1e3, "k-", lw=1.8, label="noise-free (NR + Shah & London)")
    ax.set_xlabel("z [m]"); ax.set_ylabel(r"local $h$ [kW m$^{-2}$ K$^{-1}$]")
    ax.set_title(f"(a) synthetic local HTC, ISS test {k} (every 3rd node)", fontsize=11); ax.legend(fontsize=8.5)
    ax = axs[1]
    lf_true = lnfi_power(TRUTH, T.lnRec, T.lnRef, T.lnb); lf_start = lnfi_power(START, T.lnRec, T.lnRef, T.lnb)
    ax.plot(np.exp(T.lnb[::5]), np.exp(lf_start[::5]), ".", ms=2, color="#9e9e9e", label="start: power law learned from ISS data")
    ax.plot(np.exp(T.lnb[::5]), np.exp(lf_true[::5]), ".", ms=2, color="k", label="truth: Shah & London")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$f_i$")
    ax.set_title(r"(b) $f_i$ at the synthetic-data nodes: truth vs start", fontsize=11); ax.legend(fontsize=8.5, markerscale=5)
    fig.tight_layout(); fig.savefig(os.path.join(TOP, "FIG_synthetic_data.png"), bbox_inches="tight")
    fig.savefig(os.path.join(TOP, "FIG_synthetic_data.pdf"), bbox_inches="tight")
    print("saved FIG_synthetic_data.png")


if __name__ == "__main__":
    main()
