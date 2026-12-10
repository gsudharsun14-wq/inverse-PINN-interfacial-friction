"""Section 4.2: FORWARD PINN (windowed networks) for the annular condensation model, Shah & London f_i.

The four model equations (Eqs. 15, 16, 19, 20; f_i = Shah & London exactly as in the Newton-Raphson code) are solved by
small neural networks, one per window of WIN = 32 consecutive axial nodes of a test (2 hidden tanh layers of 16;
inputs: position along the window, log-stretched position, laminar-first-node flag; outputs: ln delta, ln u_i,
ln tau_i, dP/dz about a reference state). No HTC data are used. As in the NR march, the windows are solved in order
along the tube: round k solves window k of every test (Levenberg-Marquardt per window, causal curriculum over the
window's nodes: first half, then all nodes; windows that do not reach 1e-7 are retried with a new random network).
The first node of a window takes the film thickness at the last node of the window upstream (momentum flux term).
Networks start from RANDOM outputs. This is Part A of the inverse PINN (m5_partA.py), run here on its own.
Repair pass: tests in which a window is still above REPAIR_TOL = 1e-4 after the march (film-initiation windows of a
few tests) are solved again with up to REPAIR_RETRIES = 10 new random networks per window.

usage:  python forward_PINN.py            (all 498 ISS tests; restartable round by round: forward_PINN_checkpoint.pt)
output: forward_PINN_solution.pkl  (node states delta, u_i, tau_i, dP/dz, PINN local HTC, normalised residuals R1-R4,
        loss history per round and per LM iteration, window losses, run time)
"""
import os, sys, time, pickle
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
CKPT = os.path.join(HERE, "forward_PINN_checkpoint.pt")
OUT = os.path.join(HERE, "forward_PINN_solution.pkl")
os.environ.update(INV_CKPT=CKPT, FI_MODE="SL")


REPAIR_TOL = 1e-4          # tests with a window loss above this after the march are solved again ...
REPAIR_RETRIES = 10        # ... with up to this many new random networks per window (instead of 2)


def run_modules(ckpt, nodes=None, retries=None):
    """execute m1-m5 (the march of the window networks); nodes: optional node table (subset of tests)"""
    os.environ["INV_CKPT"] = ckpt
    if retries:
        os.environ["N_RETRY_A"] = str(retries)
    _read = pd.read_excel
    if nodes is not None:
        pd.read_excel = lambda f, sheet_name=None, **k: ({"Nodes_ISS": nodes} if sheet_name is None else nodes)
    G = {}
    try:
        for f in ["m1_setup.py", "m2_data.py", "m3_physics.py", "m4_net.py", "m5_partA.py"]:
            exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), G)
    finally:
        pd.read_excel = _read
        os.environ.pop("N_RETRY_A", None)
    return G


def main():
    t0 = time.time()
    G = run_modules(CKPT)
    torch, ND, SOL, ST = G["torch"], G["ND"], G["SOL"], G["ST"]
    # ---- repair pass: tests whose march left a window above REPAIR_TOL are solved again with more retries
    bad = sorted({int(c.split("_")[-1]) for (c, k), v in G["WLOSS"].items() if c != "-" and not v < REPAIR_TOL})
    repair = None
    if bad:
        tr = time.time()
        nodes_bad = pd.read_excel(os.path.join(HERE, "ISS_microgravity_nodes.xlsx"), sheet_name="Nodes_ISS")
        nodes_bad = nodes_bad[nodes_bad.test_number.isin(bad)]
        G2 = run_modules(os.path.join(HERE, "forward_PINN_repair_checkpoint.pt"), nodes_bad, REPAIR_RETRIES)
        key = pd.MultiIndex.from_frame(ND[["Case_ID", "node"]]); key2 = pd.MultiIndex.from_frame(G2["ND"][["Case_ID", "node"]])
        pos = key.get_indexer(key2)
        old_wl = {k: v for k, v in G["WLOSS"].items() if k[0] in set(G2["ND"].Case_ID)}
        for c in ST:
            SOL[c][pos] = G2["SOL"][c]
        G["WLOSS"].update({k: v for k, v in G2["WLOSS"].items() if k[0] != "-"})
        repair = dict(tests=bad, minutes=(time.time() - tr) / 60, window_loss_before=old_wl,
                      window_loss_after={k: v for k, v in G2["WLOSS"].items() if k[0] != "-"})
        print(f"repair pass: tests {bad} solved again with up to {REPAIR_RETRIES} retries per window "
              f"({repair['minutes']:.1f} min); worst window loss {max(old_wl.values()):.1e} -> "
              f"{max(repair['window_loss_after'].values()):.1e}", flush=True)
    # ---- node-level residuals R1..R4 (normalised as in the PINN loss) and the PINN local HTC
    NN, NODE_B, NODE_SC, PREV, dev = G["NN"], G["NODE_B"], G["NODE_SC"], G["PREV"], G["device"]
    T_ = {c: torch.tensor(SOL[c], device=dev).reshape(-1, 1) for c in ST}
    R = np.zeros((NN, 4)); H = np.zeros(NN)
    with torch.no_grad():
        for a in range(0, NN, 10000):
            i = slice(a, min(a + 10000, NN))
            Bc = {k: v[i] for k, v in NODE_B.items()}; Sc = {k: v[i] for k, v in NODE_SC.items()}
            d_, u_, t_, q_ = (T_[c][i] for c in ST)
            dp16, ui15, t19, t20, _ = G["equations"](d_, u_, t_, q_, T_["delta_m"][torch.as_tensor(PREV[i])], Bc, G["p"])
            R[i] = torch.cat([(dp16 - q_) / Sc["Sp"], (ui15 - u_) / Sc["usc"], (t19 - t_) / Sc["tsc"], (t20 - t_) / Sc["tsc"]], 1).cpu().numpy()
            H[i] = G["htc"](d_, u_, t_, q_, Bc["gfg"], Bc["s"], Bc["lam"]).cpu().numpy().ravel()
    nodes = ND[["Case_ID", "test_number", "node", "z_m", "x_quality", "h_exp_W_m2K"]].copy()
    for c in ST:
        nodes[c] = SOL[c]
    nodes["h_PINN"] = H
    for j in range(4):
        nodes[f"R{j + 1}"] = R[:, j]
    hist = [h for h in G["HIST"] if h.get("part") == "A"]
    out = dict(nodes=nodes, hist=hist, lm_hist=G["LM_HIST"], window_loss=G["WLOSS"], repair=repair,
               minutes=hist[-1]["time"] / 60 + (repair["minutes"] if repair else 0.0),
               settings=dict(WIN=G["WIN"], W_H=G["W_H"], params_per_window=G["P"], windows=G["NW"], rounds=G["N_ROUNDS"],
                             stages=G["STAGES_A"], max_lm_iterations=G["IT_A"], tol=G["TOL_A"], retry=G["RETRY_A"]))
    pickle.dump(out, open(OUT, "wb"))
    print(f"forward PINN: {G['NW']:,} windows, {NN:,} nodes, {out['minutes']:.1f} min (this session {(time.time() - t0) / 60:.1f} min); "
          f"mean squared residual {np.mean(R ** 2):.2e}  -> {OUT}")


if __name__ == "__main__":
    main()
