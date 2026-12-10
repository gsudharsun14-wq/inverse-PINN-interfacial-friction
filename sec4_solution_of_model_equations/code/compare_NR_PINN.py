"""Section 4: Newton-Raphson vs forward PINN (windowed networks), Shah & London f_i, all 498 ISS tests.

Needs forward_PINN_solution.pkl (forward_PINN.py). Solves the same tests with the Newton-Raphson code (nr_core.py = the
code of NR_annular_Microgravity_learned_fi.ipynb, f_i = Shah & London) and compares node by node.

usage:  python compare_NR_PINN.py
outputs (folder above this one):
  FIG_forward_PINN_loss.png               loss of the forward PINN: LM iterations per window, march rounds, final window losses
  FIG_NR_vs_PINN_states_6tests.png        delta, u_i, tau_i, -dP/dz along the tube, six tests (NR lines, PINN symbols)
  FIG_NR_vs_PINN_parity_all_nodes.png     node-by-node PINN vs NR for delta, u_i, tau_i, -dP/dz and local h (133,221 nodes)
  FIG_NR_vs_PINN_difference_along_tube.png relative PINN-NR difference vs position in the tube, and PINN residuals
  FIG_NR_vs_PINN_HTC_parity.png           average HTC vs experiment: NR | forward PINN (both Shah & London)
  NR_vs_PINN_summary.xlsx                 all numbers (summary, per test, per variable)
Differences: |PINN/NR - 1| for delta, u_i, tau_i, h; for dP/dz |PINN - NR| / (test-average |dP/dz|_NR), because dP/dz
passes close to zero at some nodes.
"""
import os, sys, time, pickle
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
OUTDIR = os.path.dirname(HERE)
CASES = [(38, "Case 1, 3.0 g/s"), (41, "Case 2, 4.0 g/s"), (533, "Case 3, 5.0 g/s"), (389, "Case 4, 6.0 g/s"),
         (403, "Case 5, 7.0 g/s"), (418, "Case 6, 8.0 g/s")]      # nPFH flow rate; water 25 g/s
CCOL = ["#0059bf", "#cc261a", "#1a8c33", "#8c33a6", "#e6800d", "#1aa6b3"]
VARS = [("delta_m", "delta", r"$\delta$ [$\mu$m]", 1e6), ("ui_m_s", "ui", r"$u_i$ [m s$^{-1}$]", 1.0),
        ("taui_Pa", "taui", r"$\tau_i$ [Pa]", 1.0), ("dpdz_Pa_m", "dpdz", r"$-dP/dz$ [Pa m$^{-1}$]", -1.0)]


def main():
    sys.path.insert(0, HERE)
    import nr_core as N
    import plots, matplotlib.pyplot as plt
    P = pickle.load(open("forward_PINN_solution.pkl", "rb"))
    nodes = P["nodes"]
    keys = sorted(nodes.test_number.unique())
    f = "NR_ShahLondon_solution.pkl"
    if not os.path.exists(f):
        t = time.time(); R = N.solve(None, keys); t_nr = time.time() - t
        pickle.dump(dict(res=R, seconds=t_nr), open(f, "wb"))
    D = pickle.load(open(f, "rb")); R, t_nr = D["res"], D["seconds"]
    rows = []
    for k in keys:
        r = R[k]; n = r["n"]
        rows.append(pd.DataFrame(dict(test_number=k, node=np.arange(n), delta_NR=r["delta"], ui_NR=r["ui"], taui_NR=r["taui"],
                                      dpdz_NR=r["dpdz"], h_NR=r["h"])))
    NRT = pd.concat(rows, ignore_index=True)
    C = nodes.merge(NRT, on=["test_number", "node"], how="inner")
    C["pos"] = C.groupby("test_number").node.transform(lambda s: s / max(s.max(), 1))
    n_unsolved = len(nodes) - len(C)
    rel = {}
    for col, short, _, _ in VARS:
        rel[short] = (C[col] / C[f"{short}_NR"] - 1).to_numpy()
    rel["h"] = (C.h_PINN / C.h_NR - 1).to_numpy()
    # dP/dz changes sign / passes close to zero at some nodes: its difference is taken relative to the test-average |dP/dz|
    rel["dpdz"] = ((C.dpdz_Pa_m - C.dpdz_NR) / C.groupby("test_number").dpdz_NR.transform(lambda s: s.abs().mean())).to_numpy()
    S = pd.DataFrame([dict(variable=k, median_abs_rel_diff_percent=100 * np.median(np.abs(v)),
                           p95_abs_rel_diff_percent=100 * np.percentile(np.abs(v), 95),
                           max_abs_rel_diff_percent=100 * np.max(np.abs(v)), mean_rel_diff_percent=100 * np.mean(v))
                      for k, v in rel.items()])
    # average HTC vs experiment
    g = C[C.h_exp_W_m2K > 0].groupby("test_number")
    TT = pd.DataFrame({"h_exp": g.h_exp_W_m2K.mean(), "h_NR": g.h_NR.mean(), "h_PINN": g.h_PINN.mean()})
    mae_nr = 100 * (TT.h_NR / TT.h_exp - 1).abs().mean(); mae_pinn = 100 * (TT.h_PINN / TT.h_exp - 1).abs().mean()
    st = P["settings"]
    info = pd.DataFrame([
        ("tests", len(keys)), ("nodes compared", len(C)), ("nodes not solved by NR", n_unsolved),
        ("NR wall time [min] (2 processes)", t_nr / 60), ("forward PINN wall time [min] (2 threads)", P["minutes"]),
        ("windows", st["windows"]), ("nodes per window", st["WIN"]), ("network per window", f"2 x {st['W_H']} tanh, {st['params_per_window']} weights"),
        ("march rounds", st["rounds"]), ("NR average-HTC MAE vs experiment [%]", mae_nr), ("PINN average-HTC MAE vs experiment [%]", mae_pinn),
        ("PINN mean squared normalised residual", float(np.mean(C[["R1", "R2", "R3", "R4"]].to_numpy() ** 2))),
        ("PINN median |R| (all equations)", float(np.median(np.abs(C[["R1", "R2", "R3", "R4"]].to_numpy()))))],
        columns=["quantity", "value"])
    with pd.ExcelWriter(os.path.join(OUTDIR, "NR_vs_PINN_summary.xlsx")) as xw:
        info.to_excel(xw, sheet_name="summary", index=False)
        S.to_excel(xw, sheet_name="node_differences", index=False)
        TT.reset_index().to_excel(xw, sheet_name="average_HTC_per_test", index=False)
        pd.DataFrame([dict(round=h["epoch"], minutes=h["time"] / 60, L_eq=h["L_eq"], R1=h["L_R"][0], R2=h["L_R"][1], R3=h["L_R"][2],
                           R4=h["L_R"][3], PINN_avg_HTC_MAE_percent=h["MAE"]["ISS"]) for h in P["hist"]]).to_excel(
            xw, sheet_name="loss_per_round_all_nodes", index=False)
        pd.DataFrame([dict(Case_ID=c, window=k + 1, final_loss=v) for (c, k), v in P["window_loss"].items() if c != "-"]).to_excel(
            xw, sheet_name="window_losses", index=False)
    print(info.to_string(index=False)); print(S.round(3).to_string(index=False))

    # ------------------------------------------------------------------ FIG: forward PINN loss
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axs[0]
    cmap = plt.get_cmap("viridis")
    nr = st["rounds"]
    for k, h in P["lm_hist"]:
        ax.semilogy(np.arange(1, len(h) + 1), h, "-", lw=0.6, alpha=0.6, color=cmap(k / max(nr - 1, 1)))
    ax.axhline(st["tol"], color="k", ls=":", lw=1); ax.text(2, st["tol"] * 1.8, "tolerance", fontsize=8)
    ax.axhline(st["retry"], color="#c62828", ls="--", lw=1); ax.text(2, st["retry"] * 1.8, "retry threshold", fontsize=8, color="#c62828")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, nr)); cb = fig.colorbar(sm, ax=ax); cb.set_label("window number along the tube")
    ax.set_xlabel("Levenberg–Marquardt iteration"); ax.set_ylabel("window loss (mean squared residual), median of a batch")
    ax.set_title("(a) training of the window networks", fontsize=11)
    ax = axs[1]
    WL = pd.DataFrame([(k, v) for (c, k), v in P["window_loss"].items() if c != "-" and np.isfinite(v)], columns=["k", "loss"])
    ks = sorted(WL.k.unique())
    ax.boxplot([np.log10(np.maximum(WL.loss[WL.k == k], 1e-16)) for k in ks], positions=[k + 1 for k in ks], widths=0.6,
               showfliers=True, flierprops=dict(marker=".", ms=2, alpha=0.4))
    ax.axhline(np.log10(st["retry"]), color="#c62828", ls="--", lw=1)
    ax.set_xlabel("window number along the tube (solved in this order)"); ax.set_ylabel(r"log$_{10}$ final window loss")
    ax.set_title("(b) final loss of the windows along the tube", fontsize=11)
    ax.text(0.98, 0.97, f"{(WL.k.value_counts().sort_index()).iloc[0]:,} windows in round 1, {WL.k.value_counts().sort_index().iloc[-1]} in round {len(ks)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
    ax = axs[2]
    wl = np.array([v for v in P["window_loss"].values() if np.isfinite(v)])
    ax.hist(np.log10(np.maximum(wl, 1e-16)), bins=50, color="#546e7a")
    ax.axvline(np.log10(st["retry"]), color="#c62828", ls="--", lw=1)
    ax.set_xlabel(r"log$_{10}$ final window loss"); ax.set_ylabel("windows")
    ax.set_title(f"(c) final loss of the {len(wl):,} windows (median {np.median(wl):.1e})", fontsize=11)
    ax.text(0.97, 0.97, f"below 1e-7: {100 * (wl < 1e-7).mean():.1f} %\nbelow 1e-5: {100 * (wl < 1e-5).mean():.1f} %\nmax: {wl.max():.1e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    fig.suptitle("Forward PINN (windowed networks), Shah & London $f_i$, 498 ISS tests: training from random network outputs", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, "FIG_forward_PINN_loss.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUTDIR, "FIG_forward_PINN_loss.pdf"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ FIG: states along the tube, six tests
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (col, short, lab, sc) in zip(axs.ravel(), VARS):
        for (k, name), c in zip(CASES, CCOL):
            q = C[C.test_number == k].sort_values("node")
            if not len(q):
                continue
            ax.plot(q.z_m, sc * q[f"{short}_NR"], "-", color=c, lw=1.6, label=f"{name} (test {k})")
            ax.plot(q.z_m[::6], sc * q[col][::6], "o", color=c, ms=4, mfc="none", mew=1.0)
        ax.set_xlabel("z [m]"); ax.set_ylabel(lab)
    axs[0, 0].plot([], [], "k-", label="Newton–Raphson"); axs[0, 0].plot([], [], "ko", mfc="none", label="forward PINN (every 6th node)")
    axs[0, 0].legend(fontsize=8, ncol=1)
    for ax, t in zip(axs.ravel(), ["(a) film thickness", "(b) interfacial velocity", "(c) interfacial shear stress", "(d) pressure gradient"]):
        ax.set_title(t, fontsize=11)
    fig.suptitle("Annular model with Shah & London $f_i$: Newton–Raphson (lines) and forward PINN (symbols)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, "FIG_NR_vs_PINN_states_6tests.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUTDIR, "FIG_NR_vs_PINN_states_6tests.pdf"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ FIG: node-by-node parity, all nodes
    allv = VARS + [("h_PINN", "h", r"local $h$ [kW m$^{-2}$ K$^{-1}$]", 1e-3)]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.6))
    for ax, (col, short, lab, sc) in zip(axs, allv):
        x = sc * C[f"{short}_NR"].to_numpy(); y = sc * C[col].to_numpy()
        lo, hi = np.percentile(np.r_[x, y], [0.1, 99.9])
        hb = ax.hexbin(x, y, gridsize=120, bins="log", cmap="Blues", mincnt=1, extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"Newton–Raphson: {lab}"); ax.set_ylabel(f"forward PINN: {lab}")
        v = rel[short]
        ax.text(0.04, 0.96, f"median |diff| {100 * np.median(np.abs(v)):.3f} %\n95th pct {100 * np.percentile(np.abs(v), 95):.3f} %",
                transform=ax.transAxes, va="top", fontsize=9)
    fig.suptitle(f"Forward PINN vs Newton–Raphson at every node ({len(C):,} nodes, {len(keys)} tests), Shah & London $f_i$", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, "FIG_NR_vs_PINN_parity_all_nodes.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUTDIR, "FIG_NR_vs_PINN_parity_all_nodes.pdf"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ FIG: difference along the tube + residuals
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axs[0]
    bins = np.linspace(0, 1, 21); mid = 0.5 * (bins[1:] + bins[:-1]); idx = np.digitize(C.pos, bins[1:-1])
    for short, c, lab in [("delta", "#0059bf", r"$\delta$"), ("ui", "#cc261a", r"$u_i$"), ("taui", "#1a8c33", r"$\tau_i$"),
                          ("dpdz", "#8c33a6", r"$dP/dz$ (rel. to test-average $|dP/dz|$)"), ("h", "k", r"local $h$")]:
        v = 100 * np.abs(rel[short])
        med = [np.median(v[idx == i]) for i in range(len(mid))]; p95 = [np.percentile(v[idx == i], 95) for i in range(len(mid))]
        ax.semilogy(mid, med, "-", color=c, lw=1.6, label=lab + " (median)")
        ax.semilogy(mid, p95, ":", color=c, lw=1.0)
    ax.set_xlabel("relative position along the solved length of a test"); ax.set_ylabel("|relative difference PINN vs NR|  [%]")
    ax.set_title("(a) PINN$-$NR difference along the tube (dotted: 95th percentile)", fontsize=11); ax.legend(fontsize=8, ncol=2)
    ax = axs[1]
    for j, lab in enumerate([r"$R_1$ (Eq. 16)", r"$R_2$ (Eq. 15)", r"$R_3$ (Eq. 19)", r"$R_4$ (Eq. 20)"]):
        ax.hist(np.log10(np.maximum(np.abs(C[f"R{j + 1}"]), 1e-14)), bins=60, histtype="step", lw=1.4, label=lab)
    ax.set_xlabel(r"log$_{10}$ |normalised residual| of the PINN at the nodes"); ax.set_ylabel("nodes")
    ax.set_title("(b) how well the PINN satisfies the four equations", fontsize=11); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, "FIG_NR_vs_PINN_difference_along_tube.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUTDIR, "FIG_NR_vs_PINN_difference_along_tube.pdf"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ FIG: average HTC vs experiment
    plots.parity_figure([(TT.h_exp, TT.h_NR, "Newton–Raphson + Shah & London $f_i$", int(len(C))),
                         (TT.h_exp, TT.h_PINN, "forward PINN + Shah & London $f_i$", int(len(C)))],
                        os.path.join(OUTDIR, "FIG_NR_vs_PINN_HTC_parity.png"), "Microgravity (ISS), average heat transfer coefficient per test")


if __name__ == "__main__":
    main()
