"""Newton-Raphson annular model: the code of NR_annular_Microgravity_learned_fi.ipynb (cells 1-10, unchanged), ISS tests
only, tests solved in parallel. The only addition: f_i can be ANY function of (Re_c, Re_f, beta).

solve(corr) -> {test_number: dict(n, h, delta, ui, taui, dpdz, lnRec, lnRef, lnb, lnfi)}
   corr = None                         Shah & London (as published)
   corr = (a, b, d, e)                 f_i = a Re_c^b Re_f^d beta^e (4-constant inverse PINN)
   corr = {"kind": "nn", ...}          the f_i network of inverse_PINN_NN_fi.py (contents of NN_fi_model.json)
   corr = {"kind": "expr", "expr": s}  ln f_i = s(lnRec, lnRef, lnb), a formula (e.g. found by PySR)
"""
import json, io, contextlib, os, multiprocessing as mp
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_nb = json.load(open(os.path.join(_HERE, "NR_annular_Microgravity_learned_fi.ipynb"), encoding="utf-8"))
_src = {i: "".join(c["source"]) for i, c in enumerate(_nb["cells"])}
_cwd = os.getcwd(); os.chdir(_HERE)
import __main__ as _M                                   # the notebook code refers to its physics as __main__ (ph)
with contextlib.redirect_stdout(io.StringIO()):
    for _i in [1, 3, 5, 6, 8, 10]:
        exec(compile(_src[_i], f"nr_cell{_i}", "exec"), _M.__dict__)
os.chdir(_cwd)
BOOK = _M.books["ISS"]                                  # test_number -> node table (same nodes as ISS_microgravity_nodes.xlsx)
set_gravity, set_correlation, march = _M.set_gravity, _M.set_correlation, _M.march
COLS_IN = ["z", "q", "h", "x", "mtotal", "mg", "mf", "gfg"]
D, rhog, mug, muf = _M.D, _M.rhog, _M.mug, _M.muf
_FI_POWER = _M.fi_new                                   # the notebook's power-law f_i (kept for corr = (a, b, d, e))


# ------------------------------------------------------------------ general f_i
def lnfi_nn(model, lnRec, lnRef, lnb):
    """ln f_i of the f_i network (same formula as fi_model in m3_physics.py)"""
    p, H = np.asarray(model["p"], float), int(model["width"])
    u = np.c_[np.ravel(lnRec) - model["M"][0], np.ravel(lnRef) - model["M"][1], np.ravel(lnb) - model["M"][2]]
    x = u / np.asarray(model["S"], float)
    i = 4; W1 = p[i:i + 3 * H].reshape(3, H); i += 3 * H; b1 = p[i:i + H]; i += H
    W2 = p[i:i + H * H].reshape(H, H); i += H * H; b2 = p[i:i + H]; i += H; w3 = p[i:i + H]
    return p[0] + u @ p[1:4] + np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) @ w3


_SAFE = {k: getattr(np, k) for k in ["exp", "log", "sqrt", "tanh", "sin", "cos", "abs", "square", "cbrt", "maximum", "minimum", "where"]}
_SAFE.update(pi=np.pi, e=np.e)


def lnfi_expr(expr, lnRec, lnRef, lnb):
    """ln f_i of a formula string in lnRec, lnRef, lnb (numpy syntax, e.g. '-6.1 + 0.9*lnRec + 2.7*lnb')"""
    env = dict(_SAFE, lnRec=np.asarray(lnRec, float), lnRef=np.asarray(lnRef, float), lnb=np.asarray(lnb, float))
    return np.asarray(eval(expr, {"__builtins__": {}}, env), float) * np.ones_like(env["lnRec"])


def lnfi_of(corr, lnRec, lnRef, lnb):
    if corr is None:
        Rec = np.exp(lnRec)
        return np.log(np.where(Rec < 2000, 16 / Rec, np.where(Rec < 20000, 0.079 * Rec ** -0.25, 0.046 * Rec ** -0.2)))
    if isinstance(corr, dict):
        out = lnfi_nn(corr, lnRec, lnRef, lnb) if corr["kind"] == "nn" else lnfi_expr(corr["expr"], lnRec, lnRef, lnb)
        return out + corr.get("dlnf", 0.0)                 # optional uniform shift of ln f_i (sensitivity runs)
    a, b, d, e = corr
    return np.log(a) + b * lnRec + d * lnRef + e * lnb


def _install(corr):
    """activate corr in the notebook physics: for a general f_i the notebook's fi_new is replaced by f(corr)"""
    if corr is None:
        set_correlation(None); _M.fi_new = _FI_POWER
    elif isinstance(corr, dict):
        set_correlation(1.0, 0.0, 0.0, 0.0)              # switches the notebook to its "new f_i" branch (fi_new)

        def fi_general(Rec, mf, gfg, delta, ug, ui):
            lb = np.log(_M.suction_parameter(gfg, delta, ug, ui))
            lRef = np.log(4.0 * mf / (np.pi * D * muf))
            f = float(np.exp(np.ravel(lnfi_of(corr, np.array([np.log(Rec)]), np.array([lRef]), np.array([lb])))[0]))
            return max(f, 1e-6) if np.isfinite(f) else 1e-6
        _M.fi_new = fi_general
    else:
        set_correlation(*corr); _M.fi_new = _FI_POWER


def groups(delta, ui, mg, mf, gfg):
    """ln Re_c, ln Re_f, ln beta at converged nodes"""
    Ag = 0.25 * np.pi * (D - 2 * delta) ** 2; ug = mg / (rhog * Ag); du = np.maximum(ug - ui, 1e-9)
    return (np.log(rhog * du * (D - 2 * delta) / mug), np.log(4 * mf / (np.pi * D * muf)),
            np.log(np.maximum(gfg, 1e-12) / (np.pi * (D - 2 * delta) * rhog * du)))


def _solve_one(args):
    key, corr = args
    set_gravity(0.0)
    _install(corr)
    df = BOOK[key]
    d = {c: df[c].to_numpy(float) for c in COLS_IN}
    R, n, stop = march(d)
    out = dict(n=int(n), stop=stop, **{k: np.asarray(R[k][:n], float) for k in ["h", "delta", "ui", "taui", "dpdz"]})
    lc, lf, lb = groups(out["delta"], out["ui"], d["mg"][:n], d["mf"][:n], d["gfg"][:n])
    out.update(lnRec=lc, lnRef=lf, lnb=lb, lnfi=lnfi_of(corr, lc, lf, lb) if n else np.zeros(0))
    return key, out


def solve(corr, keys=None, procs=None):
    keys = list(BOOK) if keys is None else list(keys)
    procs = procs or os.cpu_count() or 2
    if corr is not None and not isinstance(corr, dict):
        corr = tuple(float(v) for v in corr)
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")    # Windows: spawn
    with ctx.Pool(procs) as pool:
        out = pool.map(_solve_one, [(k, corr) for k in keys], chunksize=4)
    return dict(out)


def per_test(res, keys=None):
    """one row per test: mean measured and mean model HTC over the converged nodes (as the parity plots)"""
    rows = []
    for k in (res if keys is None else keys):
        r = res[k]; n = r["n"]
        h_exp = BOOK[k]["h"].to_numpy(float)[:n]
        m = np.isfinite(r["h"]) & (h_exp > 0)
        if m.sum() >= 5:
            rows.append((k, h_exp[m].mean(), r["h"][m].mean(), int(m.sum())))
    return np.array(rows, dtype=float)


def avg_mae(res, keys=None):
    """average-HTC MAE [%] over tests, number of tests solved"""
    T = per_test(res, keys)
    return 100 * float(np.mean(np.abs(T[:, 2] / T[:, 1] - 1))), len(T)


def node_table(res):
    """every converged node: test, node, h_exp, h, ln Re_c, ln Re_f, ln beta, ln f_i"""
    import pandas as pd
    parts = []
    for k, r in res.items():
        n = r["n"]
        parts.append(pd.DataFrame(dict(test_number=k, node=np.arange(n), h_exp=BOOK[k]["h"].to_numpy(float)[:n], h=r["h"],
                                       lnRec=r["lnRec"], lnRef=r["lnRef"], lnb=r["lnb"], lnfi=r["lnfi"])))
    return pd.concat(parts, ignore_index=True)
