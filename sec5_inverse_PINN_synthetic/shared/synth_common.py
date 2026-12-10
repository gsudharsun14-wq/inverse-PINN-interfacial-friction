"""Shared definitions of the synthetic-data study (Section 5): truth, start, test subset, synthetic HTC, PINN runs."""
import os, sys, json, pickle, subprocess, time
import numpy as np, pandas as pd

SHARED = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(SHARED)
DATA = os.path.join(TOP, "data"); os.makedirs(DATA, exist_ok=True)

# truth: Shah & London (turbulent branch) written in the form of the inverse PINN, f_i = a Re_c^b Re_f^d beta^e
TRUTH = (0.079, -0.25, 0.0, 0.0)
# start of the inverse PINN: the power law learned from the measured ISS HTC (strong Re_f and beta dependence)
START = (7.636933692523165e-04, 1.0293996733942334, 0.7074715507903042, 2.7322005959591293)
NAMES = ["a", "b", "d", "e"]
SUB_TESTS = pd.read_csv(os.path.join(SHARED, "subset_83_tests.csv")).test_number.to_numpy()   # 83-test subset (as V2)
PARTA_CKPT = os.environ.get("PARTA_CKPT", os.path.join(DATA, "partA_state_start.pt"))        # Part A at the START constants (no HTC data used)


def nodes_subset():
    nd = pd.read_excel(os.path.join(SHARED, "ISS_microgravity_nodes.xlsx"), sheet_name="Nodes_ISS")
    return nd[nd.test_number.isin(SUB_TESTS)].sort_values(["Case_ID", "node"], kind="stable").reset_index(drop=True)


def truth_nodes():
    """noise-free synthetic local HTC: Newton-Raphson with the TRUTH f_i on the nodes of the subset (cached)"""
    f = os.path.join(DATA, "synthetic_truth_nodes.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    sys.path.insert(0, SHARED)
    import nr_core as N
    nd = nodes_subset()
    t = time.time(); R = N.solve(TRUTH, sorted(nd.test_number.unique()))
    T = N.node_table(R).rename(columns={"h": "h_true"})
    n_in = nd.groupby("test_number").size(); n_ok = T.groupby("test_number").size()
    bad = n_in.index[n_ok.reindex(n_in.index).fillna(0).to_numpy() < n_in.to_numpy()]
    print(f"truth: Newton-Raphson on {len(n_in)} tests ({time.time() - t:.0f} s); tests not fully solved: {list(bad)}")
    T = T[~T.test_number.isin(bad)][["test_number", "node", "h_true", "lnRec", "lnRef", "lnb", "lnfi"]]
    T.to_pickle(f)
    return T


def synthetic_dataset(noise, seed):
    """dataset for the inverse PINN: node table of the subset with h_exp = h_true (1 + noise * N(0, 1)), noise e.g. 0.05"""
    f = os.path.join(DATA, f"synthetic_noise{int(round(100 * noise)):02d}_seed{seed}.pkl")
    if not os.path.exists(f):
        nd = nodes_subset(); T = truth_nodes()
        nd = nd.merge(T[["test_number", "node", "h_true"]], on=["test_number", "node"], how="inner")
        eps = np.random.default_rng(1000 + seed).standard_normal(len(nd))
        nd["h_exp_W_m2K"] = nd.h_true * np.maximum(1 + noise * eps, 0.05)
        pd.to_pickle({"Nodes_ISS": nd.drop(columns="h_true")}, f)
    return f


def run_pinn(dataset, out_pkl, log, env=None):
    """one inverse-PINN run (Part B from the Part A state at START) in a separate process; restartable"""
    if os.path.exists(out_pkl):
        return pickle.load(open(out_pkl, "rb"))
    e = dict(os.environ, **(env or {}))
    with open(log, "a") as fl:
        subprocess.run([sys.executable, os.path.join(SHARED, "run_case.py"), dataset, out_pkl], stdout=fl,
                       stderr=subprocess.STDOUT, env=e, check=False)
    return pickle.load(open(out_pkl, "rb")) if os.path.exists(out_pkl) else None


def lnfi_power(abde, lnRec, lnRef, lnb):
    a, b, d, e = abde
    return np.log(a) + b * lnRec + d * lnRef + e * lnb
