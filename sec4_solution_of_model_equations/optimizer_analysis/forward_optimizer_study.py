"""Section 4.2: optimizer analysis for the FORWARD PINN (windowed networks), Shah & London f_i.

Problem: all windows of six representative ISS tests (38, 41, 533, 389, 403, 418; nPFH 3-8 g/s, water 25 g/s):
58 windows of <= 32 nodes, 1,773 nodes. Each window network (2 hidden tanh layers of 16, all 404 weights trained)
must satisfy the four model equations at its nodes (loss = mean squared normalised residual, as in forward_PINN.py).
To give every optimizer EXACTLY the same problems, each window takes its inflow (reference state and film thickness at
the end of the window upstream) from the Newton-Raphson solution, so the 58 windows are independent problems.
Same for every optimizer: the same random initial network for each window, the same two-stage causal curriculum
(first half of the window's nodes, then all nodes), no retries.

  LM            Levenberg-Marquardt per window (as in forward_PINN.py): stage budgets 40 + 200 iterations, stop when
                the loss is below 1e-12 or has not improved by 0.1 % for 10 iterations
  Adam          Adam, all windows together (the loss is a sum over windows, so this is Adam per window),
                stage budgets ADAM_IT1 + ADAM_IT2 iterations, learning rate LR (best of a short sweep)
  Adam + L-BFGS Adam for ADAM_IT1 + HYB_ADAM_IT2 iterations, then L-BFGS (strong-Wolfe line search) window by window
                on the full window, up to LBFGS_EVALS loss/gradient evaluations per window

usage:  python forward_optimizer_study.py [--sweep]      (--sweep: short Adam learning-rate sweep first)
outputs (this folder): FIG_optimizer_forward_convergence.png, FIG_optimizer_forward_final_loss.png,
        FIG_optimizer_forward_states.png, FIG_optimizer_forward_accuracy.png (+ .pdf), optimizer_forward_results.xlsx,
        optimizer_forward_runs.pkl (all histories; reruns only redo what is missing)
"""
import os, sys, time, pickle, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(os.path.dirname(HERE), "code")
sys.path.insert(0, CODE); os.chdir(CODE)
os.environ["FI_MODE"] = "SL"
TESTS = [38, 41, 533, 389, 403, 418]
LR = float(os.environ.get("LR", 3e-3))
ADAM_IT1, ADAM_IT2 = 2000, 8000            # Adam: stage 1 (first half of the window), stage 2 (all nodes)
HYB_ADAM_IT2, LBFGS_EVALS = 2000, 2000     # Adam + L-BFGS: Adam stage 2 shortened, then L-BFGS
RUNS = os.path.join(HERE, "optimizer_forward_runs.pkl")
ap = argparse.ArgumentParser(); ap.add_argument("--sweep", action="store_true"); args = ap.parse_args()

# ------------------------------------------------------------------ model code (m1-m4) on the six tests
nodes = pd.read_excel("ISS_microgravity_nodes.xlsx", sheet_name="Nodes_ISS")
nodes = nodes[nodes.test_number.isin(TESTS)].sort_values(["Case_ID", "node"], kind="stable").reset_index(drop=True)
_read = pd.read_excel
pd.read_excel = lambda f, sheet_name=None, **k: ({"Nodes_ISS": nodes} if sheet_name is None else nodes)
G0 = {}
for f in ["m1_setup.py", "m2_data.py", "m3_physics.py", "m4_net.py"]:
    exec(compile(open(f).read(), f, "exec"), G0)
pd.read_excel = _read
globals().update({k: v for k, v in G0.items() if not k.startswith("__")})
set_stage("all")
p = torch.tensor(P_INIT, device=device)                    # unused with Shah & London (FI_MODE = SL)

# ------------------------------------------------------------------ one batch with all windows; inflow from NR
NRres = pickle.load(open("NR_ShahLondon_solution.pkl", "rb"))["res"]
NRN = {c: np.zeros(NN) for c in ST}
for i, (t, n) in enumerate(zip(ND.test_number, ND.node)):
    r = NRres[int(t)]
    NRN["delta_m"][i], NRN["ui_m_s"][i], NRN["taui_Pa"][i], NRN["dpdz_Pa_m"][i] = r["delta"][n], r["ui"][n], r["taui"][n], r["dpdz"][n]
TF = thin_film_guess(ND.mf_kg_s.values, ND.mg_kg_s.values, ND.Gamma_fg_kg_s_m.values)
GB = build_windows(SPEC)
T_ = lambda v: torch.tensor(v, device=device)[:, None]
up = np.array([k > 0 for _, a, b, k in SPEC]); rp = np.array([ROWS[c][a - 1] if k > 0 else ROWS[c][0] for c, a, b, k in SPEC])
sh = lambda key, ref: np.where(up, np.log(NRN[key][rp] / ref[rp]), 0.0)
GB["ld0"] = GB["ld0"] + T_(sh("delta_m", TF[0])); GB["lu0"] = GB["lu0"] + T_(sh("ui_m_s", TF[1]))
GB["lt0"] = GB["lt0"] + T_(sh("taui_Pa", TF[2])); GB["dpb"] = GB["dpb"] + T_(np.where(up, NRN["dpdz_Pa_m"][rp], 0.0))
GB["d_in"] = torch.tensor(np.where(up, NRN["delta_m"][rp], 1e-4), device=device)
B = GB["B"]
SEEDS = [0, 1, 2]                                          # random starts of the window networks
TH_SEED = {sd: init_theta(B, seed=1000 * sd, out_std=OUT_STD) for sd in SEEDS}   # same start for every optimizer
TH0 = TH_SEED[0]


def sub(G, idx):
    out = {}
    for k, v in G.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == G["B"]:
            out[k] = v[torch.as_tensor(idx)]
        elif isinstance(v, np.ndarray) and v.shape[:1] == (G["B"],):
            out[k] = v[idx]
        elif isinstance(v, list) and len(v) == G["B"]:
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    out["B"] = len(idx)
    return out


def stage_batch(G, frac):
    n_act = torch.minimum(torch.clamp(torch.ceil(frac * G["n"]), min=5), G["n"]).long()
    act = (torch.arange(G["N"], device=device)[None, :] < n_act[:, None]).double()
    Gs = dict(G); Gs["mask"] = G["mask"] * act; Gs["wp"] = Gs["mask"]; Gs["wd"] = torch.zeros_like(G["wd"])
    return Gs


def wloss(th, G):
    """mean squared normalised residual of each window over its active nodes (B,)"""
    o = net_batch(th, G["phi"]); R = phys_res(o, prev0(o), G, p)[0]; m = G["mask"]
    return ((R ** 2).sum(-1) * m).sum(1) / (4 * m.sum(1))


def record(H, it, th, t):
    with torch.no_grad():
        H.append((it, t, wloss(th, GB).cpu().numpy()))           # loss over ALL nodes of every window


# ------------------------------------------------------------------ optimizers
def run_lm():
    th = TH0.clone(); lam = torch.full((B,), 1e-2, device=device); H = []; t0 = time.time(); it = 0
    record(H, 0, th, 0.0)
    for frac, itmax in zip(STAGES_A, IT_A):
        Gs = stage_batch(GB, frac)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        best = wloss(th, Gs); since = torch.zeros(B, dtype=torch.long, device=device)
        for _ in range(itmax):
            idx = torch.where(~done)[0]
            if len(idx) == 0:
                break
            Gi = sub(Gs, idx.cpu().numpy()); thi = th[idx]
            with torch.no_grad():
                r, J, _, _, _, _, _ = jacobian(thi, Gi, p, data=False)
                A = J.transpose(1, 2) @ J; g = (J.transpose(1, 2) @ r[..., None])[..., 0]
                dA = torch.diagonal(A, dim1=1, dim2=2)
                Lc, info = torch.linalg.cholesky_ex(A + (lam[idx][:, None] * (dA + 1e-12 * dA.max(1, keepdim=True).values))[..., None] * torch.eye(A.shape[1], device=device))
                step = torch.where((info == 0)[:, None], -torch.cholesky_solve(g[..., None], Lc)[..., 0], torch.zeros_like(g))
                l0 = wloss(thi, Gi); lt = wloss(thi + step, Gi)
                ok = torch.isfinite(lt) & (lt < l0)
                th[idx] = torch.where(ok[:, None], thi + step, thi)
                lam[idx] = torch.where(ok, torch.clamp(lam[idx] / 3, min=1e-15), torch.clamp(lam[idx] * 4, max=1e12))
                lnew = torch.where(ok, lt, l0)
                imp = lnew < best[idx] * (1 - 1e-3)
                best[idx] = torch.where(imp, lnew, best[idx]); since[idx] = torch.where(imp, torch.zeros_like(since[idx]), since[idx] + 1)
                done[idx] = (lnew < TOL_A) | (since[idx] >= STALL_A) | (lam[idx] >= 1e12)
            it += 1; record(H, it, th, time.time() - t0)
    return dict(th=th, hist=H, minutes=(time.time() - t0) / 60, unit="LM iterations (one Jacobian each)")


def adam_stage(th, Gs, n_it, lr, H, it0, t0, every=20):
    th = th.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr)
    for k in range(1, n_it + 1):
        opt.zero_grad()
        l = wloss(th, Gs)
        torch.nan_to_num(l, nan=1e6, posinf=1e6).sum().backward()
        opt.step()
        if k % every == 0 or k == n_it:
            record(H, it0 + k, th.detach(), time.time() - t0)
    return th.detach(), it0 + n_it


def run_adam(it2=ADAM_IT2, lr=None):
    lr = lr or LR
    H = []; t0 = time.time(); record(H, 0, TH0, 0.0)
    th, it = adam_stage(TH0, stage_batch(GB, STAGES_A[0]), ADAM_IT1, lr, H, 0, t0)
    th, it = adam_stage(th, stage_batch(GB, STAGES_A[1]), it2, lr, H, it, t0)
    return dict(th=th, hist=H, minutes=(time.time() - t0) / 60, unit="gradient evaluations")


def run_hybrid():
    r = run_adam(HYB_ADAM_IT2)
    th, H = r["th"].clone(), r["hist"]; t_adam = H[-1][1]; it0 = H[-1][0]
    t0 = time.time() - t_adam
    Gs = stage_batch(GB, 1.0)
    evals = np.zeros(B, int); curves = []
    for b in range(B):                                        # L-BFGS window by window (no coupling between windows)
        Gb = sub(Gs, [b]); x = th[b:b + 1].clone().requires_grad_(True)
        lb = torch.optim.LBFGS([x], lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-14, tolerance_change=1e-16)
        cnt = [0]; cur = []

        def closure():
            lb.zero_grad(); l = torch.nan_to_num(wloss(x, Gb).sum(), nan=1e6, posinf=1e6); l.backward(); cnt[0] += 1
            return l
        last = None
        while cnt[0] < LBFGS_EVALS:
            lb.step(closure)
            with torch.no_grad():
                lv = float(wloss(x, Gb).sum())
            cur.append((cnt[0], lv))
            if last is not None and abs(last - lv) <= 1e-10 * max(lv, 1e-30) or lv < TOL_A:
                break
            last = lv
        with torch.no_grad():
            th[b] = x.detach()[0]
        evals[b] = cnt[0]; curves.append(cur)
    t_lb = time.time() - t0 - t_adam
    # history on a common axis: L-BFGS evaluations per window (the windows are run one after another; the time of the
    # whole L-BFGS phase is spread over the evaluation axis)
    grid = np.unique(np.r_[np.linspace(0, evals.max(), 60).astype(int)])
    for gpt in grid[1:]:
        lv = np.array([next((v for c, v in reversed(cu) if c <= gpt), cu[0][1] if cu else np.nan) for cu in curves])
        lv = np.where(np.isfinite(lv), lv, H[-1][2])
        H.append((it0 + gpt, t_adam + t_lb * gpt / max(evals.max(), 1), lv))
    with torch.no_grad():
        H[-1] = (H[-1][0], t_adam + t_lb, wloss(th, GB).cpu().numpy())
    return dict(th=th, hist=H, minutes=(t_adam + t_lb) / 60, lbfgs_evals=evals, adam_minutes=t_adam / 60,
                unit="gradient evaluations (Adam) + L-BFGS evaluations per window")


def states(th):
    with torch.no_grad():
        o = net_batch(th, GB["phi"]); d, u, t, q = (v.cpu().numpy() for v in state(o, GB))
    S = {c: np.zeros(NN) for c in ST}
    for i, rows in enumerate(GB["rows"]):
        for v, c in zip((d, u, t, q), ST):
            S[c][rows] = v[i, :len(rows)]
    return S


def main():
    global TH0, LR
    R = pickle.load(open(RUNS, "rb")) if os.path.exists(RUNS) else {}
    if args.sweep and "sweep" not in R:
        sw = {}
        for lr in [1e-3, 3e-3, 1e-2]:
            H = []; t0 = time.time()
            th, _ = adam_stage(TH0, stage_batch(GB, STAGES_A[0]), 500, lr, H, 0, t0, every=500)
            sw[lr] = float(np.median(H[-1][2])); print(f"Adam lr {lr:g}: median window loss after 500 stage-1 iterations {sw[lr]:.2e}", flush=True)
        R["sweep"] = sw; pickle.dump(R, open(RUNS, "wb"))
    if "sweep" in R:
        LR = min(R["sweep"], key=R["sweep"].get); print(f"Adam learning rate: {LR:g} (best of the sweep)", flush=True)
    for sd in SEEDS:
        TH0 = TH_SEED[sd]
        for name, fn in [("LM", run_lm), ("Adam", run_adam), ("Adam + L-BFGS", run_hybrid)]:
            key = name if sd == 0 else f"{name}|seed{sd}"
            if key not in R:
                t = time.time(); r = fn(); r["th"] = r["th"].cpu(); r["lr"] = LR if name != "LM" else None; r["seed"] = sd; R[key] = r
                pickle.dump(R, open(RUNS, "wb"))
                fl = r["hist"][-1][2]
                print(f"{name} (start {sd}): median final window loss {np.median(fl):.2e}, max {fl.max():.2e}, {r['minutes']:.1f} min", flush=True)
    TH0 = TH_SEED[0]
    figures(R)


def figures(R):
    import plots, matplotlib.pyplot as plt
    R = {k: v for k, v in R.items() if k != "sweep"} | ({"sweep": R["sweep"]} if "sweep" in R else {})
    names = ["LM", "Adam", "Adam + L-BFGS"]; col = {"LM": "#c62828", "Adam": "#1565c0", "Adam + L-BFGS": "#2e7d32"}
    rows = []; Sst = {}
    for nm in names:
        r = R[nm]; S = states(r["th"].to(device)); Sst[nm] = S
        rel = {c: np.abs(S[c] / NRN[c] - 1) for c in ["delta_m", "ui_m_s", "taui_Pa"]}
        rel["dpdz_Pa_m"] = np.abs(S["dpdz_Pa_m"] - NRN["dpdz_Pa_m"]) / pd.Series(np.abs(NRN["dpdz_Pa_m"])).groupby(ND.test_number.values).transform("mean").to_numpy()
        rel = {c: np.where(np.isfinite(v), v, np.inf) for c, v in rel.items()}          # a diverged window: infinite error
        allfl = np.concatenate([R[k]["hist"][-1][2] for k in R if k.split("|")[0] == nm])
        allfl = np.where(np.isfinite(allfl), allfl, np.inf)
        keys_nm = [k for k in R if k.split("|")[0] == nm]
        rows.append(dict(optimizer=nm, random_starts=len(keys_nm), window_problems=len(allfl),
                         median_final_loss=float(np.median(allfl)), p90_final_loss=float(np.percentile(allfl, 90)),
                         windows_below_1e_7_percent=100 * float((allfl < 1e-7).mean()),
                         windows_below_1e_5_percent=100 * float((allfl < 1e-5).mean()),
                         windows_below_1e_4_percent=100 * float((allfl < 1e-4).mean()),
                         windows_diverged_above_1_percent=100 * float((allfl > 1).mean()),
                         **{f"median_rel_diff_vs_NR_{c.split('_')[0]}_percent_start0": 100 * float(np.median(v)) for c, v in rel.items()},
                         **{f"p95_rel_diff_vs_NR_{c.split('_')[0]}_percent_start0": 100 * float(np.percentile(v, 95)) for c, v in rel.items()},
                         iterations=int(r["hist"][-1][0]), wall_minutes_per_start=float(np.mean([R[k]["minutes"] for k in keys_nm]))))
    S_ = pd.DataFrame(rows)
    with pd.ExcelWriter(os.path.join(HERE, "optimizer_forward_results.xlsx")) as xw:
        S_.to_excel(xw, sheet_name="summary", index=False)
        pd.DataFrame([dict(Case_ID=c, window=k + 1, nodes=b - a, **{nm: float(R[nm]["hist"][-1][2][i]) for nm in names})
                      for i, (c, a, b, k) in enumerate(SPEC)]).to_excel(xw, sheet_name="final_loss_per_window", index=False)
        pd.DataFrame([dict(run=k, **{f"window_{i + 1}": float(v) for i, v in enumerate(R[k]["hist"][-1][2])}) for k in R if k != "sweep"]).to_excel(
            xw, sheet_name="final_loss_all_starts", index=False)
        for nm in names:
            H = R[nm]["hist"]
            pd.DataFrame([dict(iteration=it, seconds=t, median_loss=np.median(l), p10=np.percentile(l, 10), p90=np.percentile(l, 90),
                               max_loss=np.max(l)) for it, t, l in H]).to_excel(xw, sheet_name=nm.replace(" ", "").replace("+", "_"), index=False)
        if "sweep" in R:
            pd.DataFrame([dict(lr=k, median_loss_after_500_stage1_iterations=v) for k, v in R["sweep"].items()]).to_excel(xw, sheet_name="adam_lr_sweep", index=False)
    print(S_.round(4).T.to_string())

    # ---- convergence
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for nm in names:
        H = R[nm]["hist"]; it = np.array([h[0] for h in H]); t = np.array([h[1] for h in H]) / 60
        L = np.vstack([h[2] for h in H]); med = np.median(L, 1); p10, p90 = np.percentile(L, 10, 1), np.percentile(L, 90, 1)
        axs[0].loglog(np.maximum(it, 1), med, "-", color=col[nm], lw=1.8, label=nm)
        axs[0].fill_between(np.maximum(it, 1), p10, p90, color=col[nm], alpha=0.15, lw=0)
        axs[1].semilogy(t, med, "-", color=col[nm], lw=1.8, label=nm)
        axs[1].fill_between(t, p10, p90, color=col[nm], alpha=0.15, lw=0)
    for ax in axs:
        ax.axhline(1e-7, color="k", ls=":", lw=1); ax.legend(fontsize=9)
        ax.set_ylabel("window loss (mean squared normalised residual)")
    axs[0].set_xlabel("iterations (LM: iterations; Adam: gradient steps; L-BFGS: evaluations per window)")
    axs[1].set_xlabel(f"wall-clock time for all {B} windows [min] (2 CPU cores)")
    axs[0].set_title("(a) loss vs iterations (line: median of the windows; band: 10th–90th percentile)", fontsize=10)
    axs[1].set_title("(b) loss vs wall-clock time", fontsize=10)
    fig.suptitle(f"Forward PINN, Shah & London $f_i$: optimizers on the same {B} window problems (6 tests, {NN:,} nodes)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_convergence.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_convergence.pdf"), bbox_inches="tight"); plt.close(fig)

    # ---- final losses
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    data = [np.log10(np.clip(np.nan_to_num(np.concatenate([R[k]["hist"][-1][2] for k in R if k.split("|")[0] == nm]), nan=1e12, posinf=1e12),
                             1e-16, 1e12)) for nm in names]
    axs[0].boxplot(data, tick_labels=names, showfliers=True)
    for i, d in enumerate(data):
        axs[0].plot(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d, ".", color=col[names[i]], alpha=0.6, ms=4)
    axs[0].axhline(-7, color="k", ls=":", lw=1); axs[0].set_ylabel(r"log$_{10}$ final window loss")
    axs[0].set_title(f"(a) final loss: {B} windows x {len(SEEDS)} random starts", fontsize=11)
    x = np.arange(len(SPEC)) + 1
    for nm in names:
        axs[1].semilogy(x, R[nm]["hist"][-1][2], "o-" if nm == "LM" else ".-", color=col[nm], ms=4, lw=0.8, label=nm)
    axs[1].axhline(1e-7, color="k", ls=":", lw=1); axs[1].set_xlabel("window (tests 38, 41, 389, 403, 418, 533; inlet → exit)")
    axs[1].set_ylabel("final window loss"); axs[1].set_title("(b) final loss window by window (random start 0)", fontsize=11); axs[1].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_final_loss.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_final_loss.pdf"), bbox_inches="tight"); plt.close(fig)

    # ---- states along the tube, one test per row? -> one test (418, highest flow) all four variables
    k = 418; m = (ND.test_number == k).to_numpy(); z = ND.z_m.to_numpy()[m]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
    VARS = [("delta_m", r"$\delta$ [$\mu$m]", 1e6), ("ui_m_s", r"$u_i$ [m s$^{-1}$]", 1), ("taui_Pa", r"$\tau_i$ [Pa]", 1), ("dpdz_Pa_m", r"$-dP/dz$ [Pa m$^{-1}$]", -1)]
    for ax, (c, lab, sc) in zip(axs.ravel(), VARS):
        ax.plot(z, sc * NRN[c][m], "k-", lw=2.2, label="Newton–Raphson")
        for nm, mk in zip(names, ["o", "s", "^"]):
            ax.plot(z[::5], sc * Sst[nm][c][m][::5], mk, color=col[nm], ms=4, mfc="none", label=f"forward PINN, {nm}")
        ax.set_xlabel("z [m]"); ax.set_ylabel(lab)
    axs[0, 0].legend(fontsize=8.5)
    fig.suptitle(f"ISS test {k} (8 g/s): solution of the window networks trained by each optimizer vs Newton–Raphson", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_states.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_states.pdf"), bbox_inches="tight"); plt.close(fig)

    # ---- accuracy vs NR
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    vv = [("delta", r"$\delta$"), ("ui", r"$u_i$"), ("taui", r"$\tau_i$"), ("dpdz", r"$dP/dz$")]
    w = 0.26
    for j, nm in enumerate(names):
        q = S_[S_.optimizer == nm].iloc[0]
        ax.bar(np.arange(4) + (j - 1) * w, [q[f"median_rel_diff_vs_NR_{v}_percent_start0"] for v, _ in vv], w, color=col[nm], label=f"{nm} (median)")
        p95 = [q[f"p95_rel_diff_vs_NR_{v}_percent_start0"] for v, _ in vv]
        ax.plot(np.arange(4) + (j - 1) * w, np.minimum(p95, 1e3), "_", color="k", ms=14, mew=2)
    ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in vv])
    ax.set_ylabel("difference from Newton–Raphson [%]")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title("node-by-node difference from NR, 6 tests, random start 0 (bars: median; black ticks: 95th percentile)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_accuracy.png"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "FIG_optimizer_forward_accuracy.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
