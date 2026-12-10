"""One inverse-PINN run on a synthetic dataset (subprocess of synth_common.run_pinn).
usage: python run_case.py <dataset.pkl> <out.pkl>
environment: OPTIMIZER (LM | ADAM | ADAM_LBFGS), NEP_B (LM epochs), ADAM_IT, LBFGS_IT, LR_THETA, LR_P, EARLY_STOP,
             PARTA_ONLY=1 (only solve Part A at the START constants and save it to data/partA_state_start.pt)"""
import sys, os, time, pickle, json, shutil
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synth_common import START, PARTA_CKPT
data_pkl, out_pkl = sys.argv[1], sys.argv[2]
DS = pd.read_pickle(data_pkl)
pd.read_excel = lambda f, sheet_name=None, **k: dict(DS) if sheet_name is None else DS[sheet_name]
ck = out_pkl + ".ckpt"
parta_only = os.environ.get("PARTA_ONLY") == "1"
if not parta_only and not os.path.exists(ck):
    shutil.copy(PARTA_CKPT, ck)                                   # Part A state at START (no HTC data used)
os.environ.update(INV_CKPT=ck, START_ABDE=json.dumps(list(START)), SHARED_DIR=HERE)
if parta_only:
    os.environ["NEP_B"] = "0"; os.environ["OPTIMIZER"] = "LM"
G = {}
t0 = time.time()
for f in ["m1_setup.py", "m2_data.py", "m3_physics.py", "m4_net.py", "m5_partA.py", "m6_partB.py"]:
    exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), G)
if parta_only:
    torch.save({"A": G["CKA"]["A"]}, PARTA_CKPT)
    pickle.dump(dict(minutes=(time.time() - t0) / 60, hist=[h for h in G["HIST"]]), open(out_pkl, "wb"))
    print(f"Part A saved to {PARTA_CKPT} ({(time.time() - t0) / 60:.1f} min)")
    sys.exit()
H = [h for h in G["HIST"] if h.get("part") == "B"]
a, b, d, e = G["abde"](G["P_FINAL"])
pickle.dump(dict(abde=(a, b, d, e), p=G["P_FINAL"], hist=H, optimizer=os.environ.get("OPTIMIZER", "LM"),
                 h_pinn=pd.DataFrame({"test_number": G["ND"].test_number, "node": G["ND"].node, "h": G["H_NODE"],
                                      "h_exp": G["ND"].h_exp_W_m2K}),
                 minutes=(time.time() - t0) / 60), open(out_pkl, "wb"))
print(f"DONE {out_pkl}: a={a:.6g} b={b:.4f} d={d:.4f} e={e:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
