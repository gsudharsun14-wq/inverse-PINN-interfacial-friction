"""One inverse-PINN Part B run on a given node dataset (real or synthetic local HTC), starting from the Part A state
(the equations solved from random network outputs with a, b, d, e at the Shah & London start; Part A uses no HTC
data, so the same Part A state serves every data set).
usage: python run_pinn_case.py <dataset.pkl> <out.pkl> <epochs>"""
import sys, os, time, pickle
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
data_pkl, out_pkl, n_ep = sys.argv[1], sys.argv[2], int(sys.argv[3])
DS = pd.read_pickle(data_pkl)                                   # {"Nodes_ISS": node table with h_exp_W_m2K}
pd.read_excel = lambda f, sheet_name=None, **k: dict(DS) if sheet_name is None else DS[sheet_name]
nd = DS["Nodes_ISS"].sort_values(["Case_ID", "node"], kind="stable")
solA = pd.read_pickle(os.path.join(HERE, "partA_sol_full.pkl"))
m = nd[["Case_ID", "node"]].merge(solA, on=["Case_ID", "node"], how="left")
assert m.isna().sum().sum() == 0
ck = out_pkl + ".ckpt"
if not os.path.exists(ck):
    dummy = [dict(epoch=0, part="A", time=0.0, L_eq=np.nan, L_data=np.nan, MAE={"ISS": np.nan, "all": np.nan},
                  L_R=np.full(4, np.nan), a=0.079, b=-0.25, d=0.0, e=0.0, W=1e4, loss=np.nan)]
    torch.save({"A": {"sol": {c: m[c].to_numpy() for c in ["delta_m", "ui_m_s", "taui_Pa", "dpdz_Pa_m"]},
                      "hist": dummy, "lm_hist": [], "wloss": {("-", 0): 0.0}}}, ck)
os.environ["INV_CKPT"] = ck; os.environ["NEP_B"] = str(n_ep)
G = {}
t0 = time.time()
for f in ["m1_setup.py", "m2_data.py", "m3_physics.py", "m4_net.py", "m5_partA.py", "m6_partB.py"]:
    exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), G)
H = [h for h in G["HIST"] if h.get("part") == "B"]
a, b, d, e = G["abde"](G["P_FINAL"])
pickle.dump(dict(abde=(a, b, d, e), p=G["P_FINAL"], MC=G["MC"], MF=G["MF"], MB=G["MB"], hist=H,
                 h_pinn=pd.DataFrame({"Case_ID": G["ND"].Case_ID, "node": G["ND"].node, "h": G["H_NODE"]}),
                 minutes=(time.time() - t0) / 60), open(out_pkl, "wb"))
print(f"DONE {out_pkl}: a={a:.6g} b={b:.4f} d={d:.4f} e={e:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
