"""FRESH training (new random networks, NET_SEED=1; equation solve recomputed in data/fresh). Section 5.3: effect of Gaussian noise on the synthetic local HTC (inverse PINN, Levenberg-Marquardt).

Truth: Shah & London, f_i = 0.079 Re_c^-0.25 (a, b, d, e = 0.079, -0.25, 0, 0). The inverse PINN learns all four
constants of f_i = a Re_c^b Re_f^d beta^e, starting from the power law learned from the ISS data (b = 1.03, d = 0.71,
e = 2.73), from the same Part A state for every case. Noise: h_exp = h_true (1 + s N(0, 1)), s = 0, 5, 10, 15 %,
two noise seeds each. Each recovered f_i is then solved with Newton-Raphson and compared with the noise-free truth.

usage (after ../step0_synthetic_data_and_partA.py):  python run_noise_fresh.py
outputs (this folder): noise_results.xlsx, FIG_noise_parameter_recovery.png, FIG_noise_fi_and_HTC.png,
                       FIG_noise_training.png (+ .pdf)
"""
import os, sys, pickle, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TOP, "shared"))
from synth_common import *

RUNS = os.path.join(DATA, "fresh", "runs"); os.makedirs(RUNS, exist_ok=True)
CASES = [(0.0, 0), (0.05, 1), (0.05, 2), (0.10, 1), (0.10, 2), (0.15, 1), (0.15, 2)]
LM_ENV = {"OPTIMIZER": "LM", "NEP_B": "150", "EARLY_STOP": "1", "NET_SEED": "1", "PARTA_CKPT": os.path.join(DATA, "fresh", "partA_fresh.pt")}


def run_all():
    out = {}
    for s, sd in CASES:
        name = f"LM_noise{int(round(100 * s)):02d}_seed{sd}"
        t = time.time()
        r = run_pinn(synthetic_dataset(s, sd), os.path.join(RUNS, name + ".pkl"), os.path.join(RUNS, name + "_log.txt"), LM_ENV)
        if r is None:
            sys.exit(f"{name}: inverse PINN did not finish (see {name}_log.txt); run again to resume")
        print(f"{name}: a={r['abde'][0]:.4g} b={r['abde'][1]:.4f} d={r['abde'][2]:.4f} e={r['abde'][3]:.4f}  "
              f"({r['minutes']:.0f} min)", flush=True)
        out[(s, sd)] = r
    return out


def l1_relative_bias(s, n=400000):
    """bias of the data loss itself: for data h_true (1 + s N(0,1)) the value h that minimises the mean of
    |h / h_exp - 1| (the L1 relative-error loss of the PINN) is below h_true; returned as h/h_true - 1 [%]"""
    if s == 0:
        return 0.0
    from scipy.optimize import minimize_scalar
    x = 1 + s * np.random.default_rng(0).standard_normal(n)
    x = x[x > 0.05]
    return 100 * (minimize_scalar(lambda h: np.mean(np.abs(h / x - 1)), bounds=(0.8, 1.1), method="bounded").x - 1)


def nr_check(R):
    """Newton-Raphson with every recovered f_i on the subset; compared with the noise-free truth"""
    import nr_core as N
    T = truth_nodes(); keys = sorted(T.test_number.unique())
    rows = []
    for (s, sd), r in R.items():
        f = os.path.join(RUNS, f"NR_LM_noise{int(round(100 * s)):02d}_seed{sd}.pkl")
        if not os.path.exists(f):
            pickle.dump(N.solve(r["abde"], keys), open(f, "wb"))
        Q = N.node_table(pickle.load(open(f, "rb")))[["test_number", "node", "h"]].merge(T, on=["test_number", "node"])
        g = Q.groupby("test_number")
        loc = float((Q.h / Q.h_true - 1).abs().mean() * 100)
        avg = float(((g.h.mean() / g.h_true.mean() - 1).abs()).mean() * 100)
        lf_rec = lnfi_power(r["abde"], T.lnRec, T.lnRef, T.lnb); lf_true = lnfi_power(TRUTH, T.lnRec, T.lnRef, T.lnb)
        dfi = np.exp(lf_rec - lf_true) - 1
        D = pd.read_pickle(synthetic_dataset(s, sd))["Nodes_ISS"][["test_number", "node", "h_exp_W_m2K"]]
        Qd = Q.merge(D, on=["test_number", "node"])
        bias = float((Q.h / Q.h_true - 1).mean() * 100)
        rows.append(dict(noise_percent=100 * s, seed=sd, NR_local_HTC_signed_bias_percent=bias,
                         loss_optimum_bias_theory_percent=l1_relative_bias(s), a=r["abde"][0], b=r["abde"][1], d=r["abde"][2], e=r["abde"][3],
                         a_rel_err_percent=100 * (r["abde"][0] / TRUTH[0] - 1), b_err=r["abde"][1] - TRUTH[1],
                         d_err=r["abde"][2] - TRUTH[2], e_err=r["abde"][3] - TRUTH[3],
                         fi_median_abs_err_percent=100 * float(np.median(np.abs(dfi))), fi_p95_abs_err_percent=100 * float(np.percentile(np.abs(dfi), 95)),
                         NR_local_HTC_vs_truth_percent=loc, NR_avg_HTC_vs_truth_percent=avg,
                         NR_local_HTC_vs_noisy_data_percent=float((Qd.h / Qd.h_exp_W_m2K - 1).abs().mean() * 100),
                         truth_vs_noisy_data_percent=float((Qd.h_true / Qd.h_exp_W_m2K - 1).abs().mean() * 100),
                         epochs=len(r["hist"]) - 1, minutes=r["minutes"]))
    return pd.DataFrame(rows)


def figures(R, S):
    import plots, matplotlib.pyplot as plt
    lev = sorted(S.noise_percent.unique())
    # ---- parameter recovery
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
    for ax, k, lab in zip(axs, NAMES, [r"$a$", r"$b$ (exponent of $Re_c$)", r"$d$ (exponent of $Re_f$)", r"$e$ (exponent of $\beta$)"]):
        tv = TRUTH[NAMES.index(k)]
        for sd, mk in [(0, "o"), (1, "o"), (2, "s")]:
            q = S[S.seed == sd]
            ax.plot(q.noise_percent, q[k], mk, ms=7, mfc="none" if sd == 2 else "#1565c0", color="#1565c0",
                    label={0: None, 1: "recovered, noise seed 1", 2: "recovered, noise seed 2"}[sd])
        m = S.groupby("noise_percent")[k].mean()
        ax.plot(m.index, m.values, "-", color="#1565c0", lw=1)
        ax.axhline(tv, color="k", lw=1.4, label="truth (Shah & London)")
        ax.set_xlabel("noise added to the synthetic HTC [%]"); ax.set_title(lab, fontsize=11); ax.set_xticks(lev)
        if k == "a":
            ax.set_yscale("log")
        ax.text(0.5, 0.95, f"start of training: {START[NAMES.index(k)]:.3g}", transform=ax.transAxes, fontsize=9,
                color="#616161", ha="center", va="top")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(r"Recovery of $f_i = a\,Re_c^b\,Re_f^d\,\beta^e$ from synthetic local HTC (truth: Shah & London, $f_i$ = 0.079 $Re_c^{-0.25}$)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_noise_parameter_recovery.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_noise_parameter_recovery.pdf"), bbox_inches="tight"); plt.close(fig)
    # ---- f_i and HTC errors
    T = truth_nodes()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axs[0]
    data = []
    for L in lev:
        q = S[S.noise_percent == L]
        d_all = np.concatenate([100 * (np.exp(lnfi_power(R[(L / 100, int(sd))]["abde"], T.lnRec, T.lnRef, T.lnb)
                                              - lnfi_power(TRUTH, T.lnRec, T.lnRef, T.lnb)) - 1) for sd in q.seed])
        data.append(d_all)
    ax.boxplot(data, positions=lev, widths=2.2, showfliers=False)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(lev); ax.set_xticklabels([f"{int(L)}" for L in lev])
    ax.set_xlabel("noise added to the synthetic HTC [%]"); ax.set_ylabel(r"$f_{i,recovered}/f_{i,true} - 1$  [%]")
    ax.set_title(r"(a) error of the recovered $f_i$ over all data nodes", fontsize=11)
    ax = axs[1]
    m = S.groupby("noise_percent").mean(numeric_only=True)
    ax.plot(m.index, m.NR_local_HTC_vs_truth_percent, "o-", color="#1565c0", label="NR(recovered) vs NR(truth), local HTC")
    ax.plot(m.index, m.NR_avg_HTC_vs_truth_percent, "s-", color="#2e7d32", label="NR(recovered) vs NR(truth), average HTC per test")
    ax.plot(m.index, m.truth_vs_noisy_data_percent, "k:", label="noise level: mean |noisy / true $-$ 1|")
    ax.plot(m.index, -m.NR_local_HTC_signed_bias_percent, "v", color="#c62828", ms=7, mfc="none",
            label="$-$(mean signed difference), local HTC")
    ax.plot(m.index, -m.loss_optimum_bias_theory_percent, "--", color="#c62828", lw=1.2,
            label="bias of the L1 relative-error loss itself (theory)")
    for _, rr in S.iterrows():
        ax.plot(rr.noise_percent, rr.NR_local_HTC_vs_truth_percent, ".", color="#1565c0", ms=5)
    ax.set_xticks(lev); ax.set_xlabel("noise added to the synthetic HTC [%]"); ax.set_ylabel("mean absolute difference [%]")
    ax.set_title("(b) HTC predicted with the recovered $f_i$ (Newton–Raphson)", fontsize=11); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_noise_fi_and_HTC.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_noise_fi_and_HTC.pdf"), bbox_inches="tight"); plt.close(fig)
    # ---- training histories (seed 1 of each noise level, and the noise-free case)
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
    cols = {0: "k", 5: "#1565c0", 10: "#ef6c00", 15: "#c62828"}
    for (s, sd), r in R.items():
        if sd not in (0, 1):
            continue
        H = r["hist"]; ep = np.arange(len(H)); L = int(round(100 * s))
        axs[0].semilogy(ep, [h["L_data"] for h in H], color=cols[L], label=f"{L} % noise")
        for ax, k in zip(axs[1:], ["b", "d", "e"]):
            ax.plot(ep, [h[k] for h in H], color=cols[L])
    for ax, k in zip(axs[1:], ["b", "d", "e"]):
        ax.axhline(TRUTH[NAMES.index(k)], color="k", ls="--", lw=1); ax.set_title(f"{k}", fontsize=11); ax.set_xlabel("LM epoch (Part B)")
    axs[0].set_title(r"HTC data loss $L_{data}$", fontsize=11); axs[0].set_xlabel("LM epoch (Part B)"); axs[0].legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_noise_training.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_noise_training.pdf"), bbox_inches="tight"); plt.close(fig)


def main():
    R = run_all()
    S = nr_check(R)
    with pd.ExcelWriter(os.path.join(HERE, "noise_results_fresh.xlsx")) as xw:
        S.to_excel(xw, sheet_name="per_run", index=False)
        S.groupby("noise_percent").agg(["mean", "std"]).to_excel(xw, sheet_name="by_noise_level")
        pd.DataFrame({"constant": NAMES, "truth": TRUTH, "start": START}).to_excel(xw, sheet_name="truth_and_start", index=False)
    print(S[["noise_percent", "seed", "a", "b", "d", "e", "fi_median_abs_err_percent", "NR_local_HTC_vs_truth_percent",
             "NR_avg_HTC_vs_truth_percent", "NR_local_HTC_signed_bias_percent", "loss_optimum_bias_theory_percent"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
