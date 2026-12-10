"""Shared definitions for the V2 (synthetic recovery) and V4 (identifiability) studies."""
import os, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "res"); os.makedirs(RES, exist_ok=True)
D, rhof, rhog, mug, muf = 0.00724, 1600.55, 16.93, 1.18e-5, 4.0e-4
T_LEARNED = (7.636933692523165e-04, 1.0293996733942334, 0.7074715507903042, 2.7322005959591293)   # random-start run
T_EARLIER = (5.174069832694295e-03, 0.8511986575812998, 0.6112020750550794, 2.604975026651041)    # S&L-solution-start run
SL = None
_NODES_PKL = os.path.join(RES, "iss_nodes_cache.pkl")         # the Excel sheet is read once and cached
if os.path.exists(_NODES_PKL):
    NODES = pd.read_pickle(_NODES_PKL)
else:
    NODES = pd.read_excel(os.path.join(HERE, "ISS_microgravity_nodes.xlsx"), sheet_name="Nodes_ISS"); NODES.to_pickle(_NODES_PKL)
SUB_TESTS = pd.read_csv(os.path.join(HERE, "subset_83_tests.csv")).test_number.to_numpy()     # 83-test subset used for the V2 grid


def save(obj, name):
    pickle.dump(obj, open(os.path.join(RES, name), "wb"))


def load(name):
    p = os.path.join(RES, name)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def groups(res, book, keys):
    """ln Re_c, ln Re_f, ln beta at every converged node of an NR solution"""
    out = []
    for k in keys:
        r = res[k]; n = r["n"]; df = book[k]
        dl, ui = r["delta"], r["ui"]
        mg, mf, gfg = (df[c].to_numpy(float)[:n] for c in ["mg", "mf", "gfg"])
        Ag = 0.25 * np.pi * (D - 2 * dl) ** 2; ug = mg / (rhog * Ag); du = np.maximum(ug - ui, 1e-9)
        out.append(np.c_[np.log(rhog * du * (D - 2 * dl) / mug), np.log(4 * mf / (np.pi * D * muf)),
                         np.log(np.maximum(gfg, 1e-12) / (np.pi * (D - 2 * dl) * rhog * du))])
    return np.vstack(out)


class Centred:
    """f_i = a Re_c^b Re_f^d beta^e  <->  q = (ln f_ref, b, d, e),  ln f_i = ln f_ref + b (ln Re_c - m_c) + d (ln Re_f - m_f)
    + e (ln beta - m_b); (m_c, m_f, m_b) = mean logs over the data at the reference solution"""
    def __init__(self, m):
        self.m = np.asarray(m, float)

    def q(self, abde):
        a, b, d, e = abde
        return np.array([np.log(a) + b * self.m[0] + d * self.m[1] + e * self.m[2], b, d, e])

    def abde(self, q):
        q = np.asarray(q, float)
        return (float(np.exp(q[0] - q[1] * self.m[0] - q[2] * self.m[1] - q[3] * self.m[2])), float(q[1]), float(q[2]), float(q[3]))


def node_table(res, book, keys, h_exp=True):
    """per-node table of an NR solution: test, node, h (and h_exp)"""
    rows = []
    for k in keys:
        r = res[k]; n = r["n"]
        d = {"test_number": k, "node": np.arange(n), "h": r["h"]}
        if h_exp:
            d["h_exp"] = book[k]["h"].to_numpy(float)[:n]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def losses(res, book, keys):
    """L_data (test-averaged mean |h/h_exp - 1|, local) and average-HTC MAE [%] of an NR solution"""
    T = node_table(res, book, keys)
    T = T[np.isfinite(T.h) & (T.h_exp > 0)]
    T["e"] = (T.h / T.h_exp - 1).abs()
    g = T.groupby("test_number")
    L = float(g.e.mean().mean())
    mae = float(100 * (g.h.mean() / g.h_exp.mean() - 1).abs().mean())
    return L, mae, int(g.ngroups)
