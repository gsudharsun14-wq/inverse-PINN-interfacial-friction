"""Step 2: 5-fold cross-validation by test. Shared definitions."""
import os, pickle, numpy as np, pandas as pd
from common import HERE, NODES, T_LEARNED
CV = os.path.join(HERE, "cv"); os.makedirs(CV, exist_ok=True)
K = 5


def cv_save(obj, name):
    pickle.dump(obj, open(os.path.join(CV, name), "wb"))


def cv_load(name):
    p = os.path.join(CV, name)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def make_folds(seed=0):
    """folds stratified by test conditions: tests sorted by mean total mass flow rate, then by heat flux, cut into
    consecutive blocks of 5 and the 5 tests of each block dealt at random to the 5 folds"""
    f = os.path.join(CV, "folds.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    t = NODES.groupby("test_number").agg(mtotal=("mtotal_kg_s", "mean"), q=("q_wall_W_m2", "mean"),
                                         x_in=("x_quality", "max"), nodes=("node", "size")).reset_index()
    t = t.sort_values(["mtotal", "q"]).reset_index(drop=True)
    rng = np.random.default_rng(seed); fold = np.zeros(len(t), int)
    for s in range(0, len(t), K):
        n = min(K, len(t) - s); fold[s:s + n] = rng.permutation(K)[:n]
    t["fold"] = fold
    t.to_csv(f, index=False)
    return t
