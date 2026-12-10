"""Section 5.2: optimizer analysis for the inverse PINN on noise-free synthetic data.

Same problem for every optimizer: truth Shah & London (a, b, d, e = 0.079, -0.25, 0, 0); the four constants of
f_i = a Re_c^b Re_f^d beta^e start from the power law learned from the ISS data; same Part A state, same loss
(W L_eq + L_data, L1 data loss by IRLS), same trainable parameters (output layers of the window networks + a, b, d, e).
  LM          full-batch Levenberg-Marquardt with exact block elimination (m6_partB.py), up to 150 epochs
  Adam        Adam (lr 1e-4 network output layers, 3e-2 f_i constants: best of a short sweep 1e-4/3e-5 x 1e-2/3e-2),
              ADAM_IT iterations
  Adam+L-BFGS Adam for ADAM_IT_HYBRID iterations, then L-BFGS (strong-Wolfe line search) for LBFGS_IT gradient evaluations
Each recovered f_i is solved with Newton-Raphson and compared with the truth.

usage (after ../step0_synthetic_data_and_partA.py):  python run_optimizers.py
outputs (this folder): optimizer_results.xlsx, FIG_optimizer_convergence.png, FIG_optimizer_parameters.png (+ .pdf)
"""
import os, sys, pickle, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TOP, "shared"))
from synth_common import *

RUNS = os.path.join(DATA, "runs"); os.makedirs(RUNS, exist_ok=True)
ADAM_IT = int(os.environ.get("ADAM_IT", 2500))                    # same budget of gradient evaluations for Adam and
ADAM_IT_HYBRID = int(os.environ.get("ADAM_IT_HYBRID", 800))       # Adam + L-BFGS (800 + 1700)
LBFGS_IT = int(os.environ.get("LBFGS_IT", 1700))
LR = {"LR_THETA": "1e-4", "LR_P": "3e-2"}
CASES = {
    "LM": ("LM_noise00_seed0", {"OPTIMIZER": "LM", "NEP_B": "150", "EARLY_STOP": "1"}),       # shared with ../adding noise
    "Adam": ("Adam_noise00_seed0", {"OPTIMIZER": "ADAM", "ADAM_IT": str(ADAM_IT), **LR}),
    "Adam + L-BFGS": ("AdamLBFGS_noise00_seed0", {"OPTIMIZER": "ADAM_LBFGS", "ADAM_IT": str(ADAM_IT_HYBRID), "LBFGS_IT": str(LBFGS_IT), **LR}),
}
COL = {"LM": "#c62828", "Adam": "#1565c0", "Adam + L-BFGS": "#2e7d32"}


def main():
    ds = synthetic_dataset(0.0, 0)
    R = {}
    for k, (name, env) in CASES.items():
        r = run_pinn(ds, os.path.join(RUNS, name + ".pkl"), os.path.join(RUNS, name + "_log.txt"), env)
        if r is None:
            sys.exit(f"{k}: inverse PINN did not finish (see {name}_log.txt); run again to resume")
        R[k] = r
        print(f"{k:14s}: a={r['abde'][0]:.4g} b={r['abde'][1]:.4f} d={r['abde'][2]:.4f} e={r['abde'][3]:.4f}  ({r['minutes']:.0f} min)", flush=True)

    # ------------------------------------------------------------------ Newton-Raphson with each recovered f_i
    import nr_core as N
    T = truth_nodes(); keys = sorted(T.test_number.unique())
    rows = []
    for k, (name, _) in CASES.items():
        r = R[k]; f = os.path.join(RUNS, f"NR_{name}.pkl")
        if not os.path.exists(f):
            pickle.dump(N.solve(r["abde"], keys), open(f, "wb"))
        Q = N.node_table(pickle.load(open(f, "rb")))[["test_number", "node", "h"]].merge(T, on=["test_number", "node"])
        g = Q.groupby("test_number")
        dfi = np.exp(lnfi_power(r["abde"], T.lnRec, T.lnRef, T.lnb) - lnfi_power(TRUTH, T.lnRec, T.lnRef, T.lnb)) - 1
        H = r["hist"]; last = H[-1]
        rows.append(dict(optimizer=k, a=r["abde"][0], b=r["abde"][1], d=r["abde"][2], e=r["abde"][3],
                         a_rel_err_percent=100 * (r["abde"][0] / TRUTH[0] - 1), b_err=r["abde"][1] - TRUTH[1],
                         d_err=r["abde"][2] - TRUTH[2], e_err=r["abde"][3] - TRUTH[3],
                         fi_median_abs_err_percent=100 * float(np.median(np.abs(dfi))),
                         final_loss=last["loss"], final_L_eq=last["L_eq"], final_L_data=last["L_data"],
                         final_PINN_avg_HTC_MAE_percent=last["MAE"]["ISS"],
                         NR_local_HTC_vs_truth_percent=float((Q.h / Q.h_true - 1).abs().mean() * 100),
                         NR_avg_HTC_vs_truth_percent=float(((g.h.mean() / g.h_true.mean() - 1).abs()).mean() * 100),
                         iterations=len(H) - 1 if k == "LM" else last.get("n_grad"), wall_minutes=(last["time"] - H[0]["time"]) / 60,
                         stopped="L-BFGS stagnated" if last.get("note") else ""))
    S = pd.DataFrame(rows)
    with pd.ExcelWriter(os.path.join(HERE, "optimizer_results.xlsx")) as xw:
        S.to_excel(xw, sheet_name="summary", index=False)
        for k in CASES:
            pd.DataFrame([dict(iteration=h.get("n_grad"), method=h.get("method"), minutes=(h["time"] - R[k]["hist"][0]["time"]) / 60, loss=h["loss"],
                               L_eq=h["L_eq"], L_data=h["L_data"], PINN_avg_HTC_MAE_percent=h["MAE"]["ISS"],
                               a=h["a"], b=h["b"], d=h["d"], e=h["e"]) for h in R[k]["hist"]]).to_excel(
                xw, sheet_name=k.replace(" ", "").replace("+", "_")[:31], index=False)
    print(S.round(4).to_string(index=False))

    # ------------------------------------------------------------------ figures
    import plots, matplotlib.pyplot as plt
    q_err = lambda h: np.sqrt(sum((h[n] - TRUTH[i]) ** 2 for i, n in enumerate(NAMES) if n != "a"))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    for k in CASES:
        H = R[k]["hist"]; t = np.array([h["time"] for h in H]); t = (t - t[0]) / 60
        it = np.array([h.get("n_grad") or 0 for h in H])
        axs[0].loglog(np.maximum(it, 1), [h["loss"] for h in H], "-", color=COL[k], lw=1.6, label=k)
        axs[1].semilogy(t, [h["loss"] for h in H], "-", color=COL[k], lw=1.6, label=k)
        axs[2].semilogy(t, [q_err(h) for h in H], "-", color=COL[k], lw=1.6, label=k)
    axs[0].set_xlabel("iterations (LM: epochs; Adam, L-BFGS: gradient evaluations)"); axs[0].set_ylabel(r"loss $W L_{eq} + L_{data}$")
    axs[0].set_title("(a) loss vs iterations", fontsize=11)
    axs[1].set_xlabel("wall-clock time [min]"); axs[1].set_ylabel(r"loss $W L_{eq} + L_{data}$"); axs[1].set_title("(b) loss vs time", fontsize=11)
    axs[2].set_xlabel("wall-clock time [min]"); axs[2].set_ylabel(r"$\|(b, d, e) - (b, d, e)_{true}\|$")
    axs[2].set_title("(c) distance of the exponents from the truth", fontsize=11)
    for ax in axs:
        ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_optimizer_convergence.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_optimizer_convergence.pdf"), bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
    for ax, n, lab in zip(axs, NAMES, [r"$a$", r"$b$ (exponent of $Re_c$)", r"$d$ (exponent of $Re_f$)", r"$e$ (exponent of $\beta$)"]):
        for k in CASES:
            H = R[k]["hist"]; t = np.array([h["time"] for h in H]); t = (t - t[0]) / 60
            ax.plot(t, [h[n] for h in H], "-", color=COL[k], lw=1.6, label=k)
        ax.axhline(TRUTH[NAMES.index(n)], color="k", ls="--", lw=1.2, label="truth")
        ax.set_xlabel("wall-clock time [min]"); ax.set_title(lab, fontsize=11)
        if n == "a":
            ax.set_yscale("log")
    axs[0].legend(fontsize=8.5)
    fig.suptitle("Inverse PINN on noise-free synthetic HTC: constants of $f_i$ during training (start: power law learned from the ISS data)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_optimizer_parameters.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_optimizer_parameters.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
