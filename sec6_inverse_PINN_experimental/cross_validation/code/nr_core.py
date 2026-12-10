"""Newton-Raphson annular model (the code of NR_annular_Microgravity_learned_fi.ipynb, cells 1-10, unchanged),
ISS tests only, with the tests solved in parallel. solve(corr) -> {test_number: dict(n, h, delta, ui, taui, dpdz)}.
corr = None -> Shah & London; corr = (a, b, d, e) -> f_i = a Re_c^b Re_f^d beta^e."""
import json, io, contextlib, os, multiprocessing as mp
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_nb = json.load(open(os.path.join(_HERE, "NR_annular_Microgravity_learned_fi.ipynb")))
_src = {i: "".join(c["source"]) for i, c in enumerate(_nb["cells"])}
_cwd = os.getcwd(); os.chdir(_HERE)
import __main__ as _M                                   # the notebook code refers to its physics as __main__ (ph)
with contextlib.redirect_stdout(io.StringIO()):
    for _i in [1, 3, 5, 6, 8, 10]:
        exec(compile(_src[_i], f"nr_cell{_i}", "exec"), _M.__dict__)
os.chdir(_cwd)
BOOK = _M.books["ISS"]
set_gravity, set_correlation, march = _M.set_gravity, _M.set_correlation, _M.march                                     # test_number -> 400-point-derived node table
COLS_IN = ["z", "q", "h", "x", "mtotal", "mg", "mf", "gfg"]


def _solve_one(args):
    key, corr = args
    set_gravity(0.0)
    set_correlation(*corr) if corr is not None else set_correlation(None)
    df = BOOK[key]
    d = {c: df[c].to_numpy(float) for c in COLS_IN}
    R, n, stop = march(d)
    return key, dict(n=int(n), stop=stop, **{k: np.asarray(R[k][:n], float) for k in ["h", "delta", "ui", "taui", "dpdz"]})


def solve(corr, keys=None, procs=None):
    keys = list(BOOK) if keys is None else list(keys)
    procs = procs or os.cpu_count() or 2
    corr = None if corr is None else tuple(float(v) for v in corr)
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")    # Windows: spawn
    with ctx.Pool(procs) as pool:
        out = pool.map(_solve_one, [(k, corr) for k in keys], chunksize=4)
    return dict(out)


def avg_mae(res, keys=None):
    """average-HTC MAE [%] over tests (mean h over converged nodes, as the parity plots), tests solved"""
    errs = []
    for k in (res if keys is None else keys):
        r = res[k]; n = r["n"]
        h_exp = BOOK[k]["h"].to_numpy(float)[:n]
        m = np.isfinite(r["h"]) & (h_exp > 0)
        if m.sum() >= 5:
            errs.append(abs(r["h"][m].mean() / h_exp[m].mean() - 1))
    return 100 * float(np.mean(errs)), len(errs)
