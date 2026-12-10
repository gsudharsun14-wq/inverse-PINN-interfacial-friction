"""STEP 1. Inverse PINN with a NETWORK interfacial friction factor, f_i = NN(Re_c, Re_f, beta), ISS microgravity data.

Same inverse PINN as Inverse_PINN_Microgravity.ipynb / Step2_cross_validation (window networks, four NR equations,
local measured HTC, full-batch Levenberg-Marquardt). The ONLY change: the 4-constant power law
    f_i = a Re_c^b Re_f^d beta^e
is replaced by
    ln f_i = c0 + b u_c + d u_f + e u_b + g(u_c/S_c, u_f/S_f, u_b/S_b),     u = centred ln Re_c, ln Re_f, ln beta
where g is a small tanh network (2 hidden layers, FI_WIDTH wide; output layer zero at the start). All its weights and
c0, b, d, e are trained together with the window networks. The power law is the special case g = 0, so whatever g
learns is the part of f_i that a power law cannot represent.

usage:  python inverse_PINN_NN_fi.py [--start powerlaw|SL] [--epochs 150] [--width 8] [--ridge 1e-4] [--tests 60]
  --start powerlaw  (default) start from the Newton-Raphson solution with the power law learned earlier
                    (a, b, d, e in LEARNED_POWER_LAW below); g = 0 at the start, so training starts at MAE 9.56 %
  --start SL        start from the Part A state (equations solved from random network outputs, Shah & London,
                    partA_sol_full.pkl), c0, b, d, e at Shah & London: no information from the earlier run is used
  --tests N         quick check on the first N tests only

outputs (this folder):
  NN_fi_model.json                     trained f_i (all weights + scaling); read by the NR code and by the PySR script
  NN_fi_training_history.csv           losses per epoch
  FIG_NN_fi_loss.png / .pdf            loss vs epoch
  FIG_NN_fi_HTC_parity.png / .pdf      HTC parity: NR + Shah & London | PINN (network f_i) | NR + network f_i
  NR_NN_fi_nodes.csv                   every converged NR node with the network f_i: ln Re_c, ln Re_f, ln beta, ln f_i, h
                                       -> the training table of the PySR step
The run is restartable: interrupted training resumes from NN_fi_checkpoint.pt.
"""
import os, sys, json, time, argparse, pickle
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
LEARNED_POWER_LAW = (7.636933692523165e-04, 1.0293996733942334, 0.7074715507903042, 2.7322005959591293)   # 9.56 % run

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="powerlaw", choices=["powerlaw", "SL"])
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--width", type=int, default=8)
ap.add_argument("--ridge", type=float, default=1e-4)
ap.add_argument("--tests", type=int, default=0)
ap.add_argument("--tag", default="")
args = ap.parse_args()
TAG = args.tag or ("" if not args.tests else f"_first{args.tests}")
CKPT = os.path.join(HERE, f"NN_fi_checkpoint{TAG}.pt")


def main():
    import nr_core as N                                                         # Newton-Raphson (general f_i)
    nodes = pd.read_excel(os.path.join(HERE, "ISS_microgravity_nodes.xlsx"), sheet_name="Nodes_ISS")
    if args.tests:
        nodes = nodes[nodes.test_number.isin(sorted(nodes.test_number.unique())[:args.tests])]
    nodes = nodes.sort_values(["Case_ID", "node"], kind="stable").reset_index(drop=True)
    keys = sorted(nodes.test_number.unique())

    # ------------------------------------------------------------------ start state of the window networks
    if args.start == "powerlaw":
        f0 = os.path.join(HERE, f"start_NR_powerlaw{TAG}.pkl")
        if not os.path.exists(f0):
            t = time.time(); pickle.dump(N.solve(LEARNED_POWER_LAW, keys), open(f0, "wb"))
            print(f"start state: Newton-Raphson with the learned power law, {len(keys)} tests ({time.time() - t:.0f} s)", flush=True)
        R0 = pickle.load(open(f0, "rb"))
        parts = []
        for k in keys:
            r = R0[k]; n = len(nodes[nodes.test_number == k])
            if r["n"] < n:                                                      # NR stopped early: hold the last state
                r = {c: np.r_[r[c], np.full(n - r["n"], r[c][-1])] for c in ["delta", "ui", "taui", "dpdz"]}
            parts.append(pd.DataFrame(dict(test_number=k, node=np.arange(n), delta_m=r["delta"][:n], ui_m_s=r["ui"][:n],
                                           taui_Pa=r["taui"][:n], dpdz_Pa_m=r["dpdz"][:n])))
        sol = nodes[["test_number", "node"]].merge(pd.concat(parts), on=["test_number", "node"], how="left")
        start_abde = LEARNED_POWER_LAW
    else:
        solA = pd.read_pickle(os.path.join(HERE, "partA_sol_full.pkl"))
        sol = nodes[["Case_ID", "node"]].merge(solA, on=["Case_ID", "node"], how="left")
        start_abde = (0.079, -0.25, 0.0, 0.0)
    assert sol[["delta_m", "ui_m_s", "taui_Pa", "dpdz_Pa_m"]].isna().sum().sum() == 0

    # ------------------------------------------------------------------ inverse PINN (m1 ... m6, network f_i)
    import torch
    if not os.path.exists(CKPT):
        dummy = [dict(epoch=0, part="A", time=0.0, L_eq=np.nan, L_data=np.nan, MAE={"ISS": np.nan, "all": np.nan},
                      L_R=np.full(4, np.nan), a=start_abde[0], b=start_abde[1], d=start_abde[2], e=start_abde[3], W=1e4, loss=np.nan)]
        torch.save({"A": {"sol": {c: sol[c].to_numpy() for c in ["delta_m", "ui_m_s", "taui_Pa", "dpdz_Pa_m"]},
                          "hist": dummy, "lm_hist": [], "wloss": {("-", 0): 0.0}}}, CKPT)
    os.environ.update(INV_CKPT=CKPT, NEP_B=str(args.epochs), START_ABDE=json.dumps(list(start_abde)),
                      FI_WIDTH=str(args.width), FI_RIDGE=str(args.ridge), EARLY_STOP="1")
    if args.tests:                                                              # the modules read the node file themselves
        _read = pd.read_excel
        pd.read_excel = lambda f, sheet_name=None, **k: ({"Nodes_ISS": nodes} if sheet_name is None else nodes)
    G = {}
    for f in ["m1_setup.py", "m2_data.py", "m3_physics.py", "m4_net.py", "m5_partA.py", "m6_partB.py"]:
        exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), G)
    if args.tests:
        pd.read_excel = _read
    model = json.load(open(os.path.join(HERE, "NN_fi_model.json")))
    model.update(kind="nn", start=args.start, ridge=args.ridge, tests=len(keys))
    if TAG:
        os.replace(os.path.join(HERE, "NN_fi_model.json"), os.path.join(HERE, f"NN_fi_model{TAG}.json"))
    json.dump(model, open(os.path.join(HERE, f"NN_fi_model{TAG}.json"), "w"), indent=1)

    # ------------------------------------------------------------------ training history + loss figure
    import plots
    HB = [dict(h, width=args.width) for h in G["HIST"] if h.get("part") == "B"]
    pd.DataFrame([dict(epoch=h["epoch"], L_eq=h["L_eq"], L_data=h["L_data"], MAE_percent=h["MAE"]["ISS"], ridge=h.get("ridge"),
                       a=h["a"], b=h["b"], d=h["d"], e=h["e"], w3_norm=np.linalg.norm(h["p"][-args.width:]),
                       minutes=h["time"] / 60) for h in HB]).to_csv(os.path.join(HERE, f"NN_fi_training_history{TAG}.csv"), index=False)
    plots.history_figure(HB, os.path.join(HERE, f"FIG_NN_fi_loss{TAG}.png"),
                         f"Inverse PINN with network $f_i$ = NN($Re_c$, $Re_f$, $\\beta$), ISS microgravity, {len(keys)} tests "
                         f"(start: {'learned power law' if args.start == 'powerlaw' else 'Shah & London'})")

    # ------------------------------------------------------------------ Newton-Raphson with the network f_i
    t = time.time()
    R_nn = N.solve(model, keys)
    print(f"Newton-Raphson with the network f_i: {len(keys)} tests ({time.time() - t:.0f} s)", flush=True)
    T_nn = N.node_table(R_nn); T_nn.to_csv(os.path.join(HERE, f"NR_NN_fi_nodes{TAG}.csv"), index=False)
    fsl = os.path.join(HERE, f"NR_ShahLondon{TAG}.pkl")
    if not os.path.exists(fsl):
        pickle.dump(N.solve(None, keys), open(fsl, "wb"))
    R_sl = pickle.load(open(fsl, "rb"))
    P_sl, P_nn = N.per_test(R_sl, keys), N.per_test(R_nn, keys)
    # PINN's own HTC (window-network state), averaged per test over the same nodes as the measurement
    pin = pd.DataFrame({"test_number": G["ND"].test_number, "h": G["H_NODE"], "x": G["ND"].h_exp_W_m2K}).groupby("test_number").mean()
    pd.DataFrame({"test_number": P_nn[:, 0].astype(int), "h_exp_mean_W_m2K": P_nn[:, 1], "h_NR_network_fi_W_m2K": P_nn[:, 2]}).merge(
        pd.DataFrame({"test_number": P_sl[:, 0].astype(int), "h_NR_ShahLondon_W_m2K": P_sl[:, 2]}), on="test_number", how="outer").merge(
        pin.h.rename("h_PINN_network_fi_W_m2K").reset_index(), on="test_number", how="left").to_csv(
        os.path.join(HERE, f"NN_fi_parity_per_test{TAG}.csv"), index=False)
    maes = plots.parity_figure(
        [(P_sl[:, 1], P_sl[:, 2], "Newton–Raphson + Shah & London $f_i$", int(P_sl[:, 3].sum())),
         (pin.x.values, pin.h.values, "inverse PINN, network $f_i$ (PINN HTC)", int(len(G["ND"]))),
         (P_nn[:, 1], P_nn[:, 2], "Newton–Raphson + network $f_i$", int(P_nn[:, 3].sum()))],
        os.path.join(HERE, f"FIG_NN_fi_HTC_parity{TAG}.png"), "Microgravity (ISS), average heat transfer coefficient per test")
    model.update(NR_MAE_percent=float(maes[2]), PINN_MAE_percent=float(maes[1]), NR_tests_solved=int(len(P_nn)))
    json.dump(model, open(os.path.join(HERE, f"NN_fi_model{TAG}.json"), "w"), indent=1)
    print(f"average-HTC MAE: NR + Shah & London {maes[0]:.2f} %,  PINN (network f_i) {maes[1]:.2f} %,  "
          f"NR + network f_i {maes[2]:.2f} %  ({len(P_nn)} of {len(keys)} tests solved by NR)")
    print(f"power-law reference (NR + learned a, b, d, e): 9.56 % on all 498 tests")


if __name__ == "__main__":
    main()
