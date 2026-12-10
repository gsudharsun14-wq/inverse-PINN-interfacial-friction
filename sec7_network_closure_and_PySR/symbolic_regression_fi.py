"""STEP 2. Symbolic regression: turn the trained f_i network into a formula, then pick the formula that predicts the HTC best.

  1. Training table: every node converged by Newton-Raphson with the network f_i (NR_NN_fi_nodes.csv, written by
     inverse_PINN_NN_fi.py): inputs ln Re_c, ln Re_f, ln beta (centred: u_c, u_f, u_b), target ln f_i of the network.
     Each test contributes the same number of nodes (NODES_PER_TEST, evenly spaced along the test).
     Each node is weighted by (d ln h / d ln f_i)^2 (--weight htc, default; one extra NR run with f_i x 1.1), so that
     fitting ln f_i means fitting the HTC: where the HTC hardly responds to f_i, the network f_i is not set by the data.
  2. Symbolic regression of ln f_i = F(u_c, u_f, u_b):
        --engine pysr     PySR (default; needs Julia, which `pip install pysr` downloads by itself on first use)
        --engine gplearn  gplearn (pure Python genetic programming; used where Julia cannot be installed)
     -> a set of formulas of increasing complexity (the Pareto front).
  3. Every formula on the front is put into Newton-Raphson (nr_core.py) for all 498 tests; the average-HTC MAE decides.
     The best one is written to PySR_selected_fi.json, read by NR_annular_Microgravity_PySR_fi.ipynb.

usage:  python symbolic_regression_fi.py [--engine pysr|gplearn] [--max_complexity 25] [--nr_candidates 8]
outputs:
  SR_equations_<engine>.csv          the Pareto front: complexity, RMSE of ln f_i vs the network, formula, NR MAE
  FIG_SR_pareto_<engine>.png / .pdf  (a) RMSE vs complexity, (b) NR average-HTC MAE vs complexity
  PySR_selected_fi.json              selected formula (ln f_i in lnRec, lnRef, lnb) + its MAE + references
"""
import os, sys, json, time, argparse, pickle
import numpy as np, pandas as pd
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
LEARNED_POWER_LAW = (7.636933692523165e-04, 1.0293996733942334, 0.7074715507903042, 2.7322005959591293)   # 9.56 %
NODES_PER_TEST = 25

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="pysr", choices=["pysr", "gplearn"])
ap.add_argument("--max_complexity", type=int, default=25)
ap.add_argument("--nr_candidates", type=int, default=8)
ap.add_argument("--nodes", default="NR_NN_fi_nodes.csv")
ap.add_argument("--iterations", type=int, default=300)
ap.add_argument("--quick", action="store_true", help="tiny search, only to check that everything runs")
ap.add_argument("--research", action="store_true", help="search again even if SR_raw_<engine>.json exists")
ap.add_argument("--weight", default="htc", choices=["htc", "none"],
                help="htc: each node weighted by (d ln h / d ln f_i)^2, so that fitting ln f_i means fitting the HTC")
args = ap.parse_args()

uc, uf, ub = sp.symbols("u_c u_f u_b")
lnRec, lnRef, lnb = sp.symbols("lnRec lnRef lnb")


def htc_sensitivity(T):
    """d ln h / d ln f_i at every node of the NR solution with the network f_i: one extra NR run with f_i x 1.1"""
    import nr_core as N
    model = json.load(open("NN_fi_model.json")); model["kind"] = "nn"; model["dlnf"] = float(np.log(1.1))
    keys = sorted(T.test_number.unique())
    t = time.time(); R = N.solve(model, keys)
    P = N.node_table(R)[["test_number", "node", "h"]].rename(columns={"h": "h_fi_x1.1"})
    T = T.drop(columns=[c for c in ["h_fi_x1.1", "dlnh_dlnfi"] if c in T]).merge(P, on=["test_number", "node"], how="left")
    T["dlnh_dlnfi"] = np.log(T["h_fi_x1.1"] / T.h) / np.log(1.1)
    print(f"HTC sensitivity to f_i (NR, f_i x 1.1, {time.time() - t:.0f} s): median d ln h / d ln f_i = {T.dlnh_dlnfi.median():.3f}")
    return T


def training_table():
    T = pd.read_csv(args.nodes)
    if args.weight == "htc" and "dlnh_dlnfi" not in T:
        T = htc_sensitivity(T); T.to_csv(args.nodes, index=False)       # stored with the nodes (computed once)
    T = T[np.isfinite(T.lnfi) & np.isfinite(T.lnRec) & np.isfinite(T.lnb)]
    M = T[["lnRec", "lnRef", "lnb"]].mean().to_numpy()          # centring (centroid of the data)
    idx = []
    for _, g in T.groupby("test_number"):
        idx += list(g.index[np.unique(np.linspace(0, len(g) - 1, min(NODES_PER_TEST, len(g))).round().astype(int))])
    S = T.loc[idx]
    X = S[["lnRec", "lnRef", "lnb"]].to_numpy() - M
    if args.weight == "htc":
        w = np.nan_to_num(S.dlnh_dlnfi.to_numpy(), nan=0.0) ** 2
        w = w / w.mean()
    else:
        w = np.ones(len(S))
    return T, S, X, S.lnfi.to_numpy(), M, w


# ------------------------------------------------------------------ engines -> list of (complexity, sympy expr in u_c, u_f, u_b)
def run_pysr(X, y, w):
    from pysr import PySRRegressor
    m = PySRRegressor(
        niterations=args.iterations, populations=30, population_size=50, maxsize=args.max_complexity,
        binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "tanh", "square"],
        nested_constraints={"exp": {"exp": 0, "tanh": 0}, "tanh": {"exp": 0, "tanh": 0}},
        elementwise_loss="L2DistLoss()", model_selection="best", random_state=0, verbosity=1, progress=True,
        temp_equation_file=True)
    m.fit(X, y, weights=w, variable_names=["u_c", "u_f", "u_b"])
    out = []
    for _, r in m.equations_.iterrows():
        out.append((int(r["complexity"]), sp.sympify(str(r["sympy_format"]), locals={"u_c": uc, "u_f": uf, "u_b": ub})))
    return out


def refit_constants(e, X, y, w):
    """least-squares refit of every numerical constant of a formula on the training table (gplearn does not optimise its
    constants; PySR does, so for PySR this changes little)"""
    from scipy.optimize import least_squares
    consts = sorted({a for a in e.atoms(sp.Number) if a.is_Float}, key=lambda a: -abs(float(a)))
    if not consts:
        return e
    ks = sp.symbols(f"k0:{len(consts)}")
    et = e.xreplace(dict(zip(consts, ks)))
    f = sp.lambdify((uc, uf, ub, *ks), et, "numpy")
    sw = np.sqrt(w)
    res = lambda k: sw * np.nan_to_num(np.asarray(f(X[:, 0], X[:, 1], X[:, 2], *k), float) * np.ones(len(y)) - y, nan=1e3, posinf=1e3, neginf=-1e3)
    k0 = np.array([float(c) for c in consts])
    try:
        r = least_squares(res, k0, method="lm", max_nfev=2000)
        if np.mean(r.fun ** 2) < np.mean(res(k0) ** 2):
            return et.xreplace({k: sp.Float(v, 8) for k, v in zip(ks, r.x)})
    except Exception:
        pass
    return e


def run_gplearn(X, y, w):
    """gplearn searches the CORRECTION to the best power law, g = ln f_i - (c0 + b u_c + d u_f + e u_b); each candidate
    is power law + g, with all constants refitted together afterwards"""
    from gplearn.genetic import SymbolicRegressor
    from gplearn.functions import make_function

    def _exp(a):
        with np.errstate(over="ignore"):
            return np.where(np.abs(a) < 30, np.exp(np.clip(a, -30, 30)), 0.0)
    pexp = make_function(function=_exp, name="exp", arity=1)
    ptanh = make_function(function=np.tanh, name="tanh", arity=1)
    conv = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
            "neg": lambda a: -a, "tanh": sp.tanh, "exp": sp.exp, "X0": uc, "X1": uf, "X2": ub}
    out = []
    # the parsimony coefficient sets how strongly long formulas are penalised: one run per value gives the front
    for k, pc in enumerate([3e-2, 1e-3] if args.quick else [3e-2, 1e-2, 5e-3, 3e-3, 2e-3, 1.5e-3, 1.2e-3]):
        t = time.time()
        m = SymbolicRegressor(population_size=300 if args.quick else 4000, generations=3 if args.quick else 30, tournament_size=20, stopping_criteria=0.0,
                              const_range=(-3.0, 3.0), init_depth=(2, 5), function_set=("add", "sub", "mul", "div", ptanh, pexp),
                              metric="rmse", parsimony_coefficient=pc, p_crossover=0.7, p_subtree_mutation=0.1,
                              p_hoist_mutation=0.05, p_point_mutation=0.1, max_samples=0.5, n_jobs=2, random_state=k)
        A = np.c_[np.ones(len(X)), X]; sw = np.sqrt(w); cpl = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        m.fit(X, y - A @ cpl, sample_weight=w)
        g = sp.sympify(str(m._program), locals=conv)                 # no sp.simplify: it can turn tanh into complex forms
        e = sp.Float(cpl[0]) + sp.Float(cpl[1]) * uc + sp.Float(cpl[2]) * uf + sp.Float(cpl[3]) * ub + g
        print(f"  gplearn, parsimony {pc:g}: {e}   ({time.time() - t:.0f} s)", flush=True)
        out.append((None, e))
    return out


def complexity(e):
    """number of nodes of the expression tree (PySR's measure, roughly)"""
    return int(sum(1 for _ in sp.preorder_traversal(e)))


def main():
    T, S, X, y, M, W = training_table()
    print(f"training table: {len(S):,} nodes from {S.test_number.nunique()} tests  (all converged nodes: {len(T):,})")
    # reference: the best plain power law fitted to the network's ln f_i (linear least squares in the centred logs)
    A = np.c_[np.ones(len(X)), X]; sw = np.sqrt(W); cpl = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    rmse_pl = float(np.sqrt(np.mean(W * (A @ cpl - y) ** 2)))
    print(f"power law fitted to the network f_i: RMSE(ln f_i) = {rmse_pl:.4f}; exponents b, d, e = {cpl[1]:.3f}, {cpl[2]:.3f}, {cpl[3]:.3f}")

    t = time.time()
    cache = f"SR_raw_{args.engine}{'' if args.weight == 'htc' else '_unweighted'}.json"                               # raw search results (a rerun skips the search)
    if os.path.exists(cache) and not args.research:
        raw = [(c, sp.sympify(e, locals={"u_c": uc, "u_f": uf, "u_b": ub})) for c, e in json.load(open(cache))]
        print(f"symbolic regression ({args.engine}): {len(raw)} formulas read from {cache} (use --research to search again)")
    else:
        raw = run_pysr(X, y, W) if args.engine == "pysr" else run_gplearn(X, y, W)
        json.dump([(c, str(e)) for c, e in raw], open(cache, "w"), indent=1)
        print(f"symbolic regression ({args.engine}): {time.time() - t:.0f} s")
    raw = [(c, e) for c, e in raw if e.free_symbols <= {uc, uf, ub} and not e.has(sp.I)]   # real formulas in u_c, u_f, u_b only
    f_np = lambda e: sp.lambdify((uc, uf, ub), e, "numpy")
    rows = []
    for c, e in raw:
        e = refit_constants(e, X, y, W)
        pred = np.asarray(f_np(e)(X[:, 0], X[:, 1], X[:, 2]), float) * np.ones(len(X))
        rmse = float(np.sqrt(np.mean(W * (pred - y) ** 2))) if np.all(np.isfinite(pred)) else np.inf
        raw_e = e.subs({uc: lnRec - float(M[0]), uf: lnRef - float(M[1]), ub: lnb - float(M[2])})
        rows.append(dict(complexity=complexity(e) if args.engine == "gplearn" else c, rmse_lnfi=rmse, formula_centred=str(e),
                         expr=str(sp.expand(raw_e)) if complexity(e) < 40 else str(raw_e)))
    F = pd.DataFrame(rows).drop_duplicates("formula_centred")
    F = F[np.isfinite(F.rmse_lnfi)].sort_values("complexity")
    F = F[F.rmse_lnfi.cummin() == F.rmse_lnfi].reset_index(drop=True)          # Pareto front: each longer one must be better

    # ------------------------------------------------------------------ Newton-Raphson with each formula (the HTC decides)
    import nr_core as N
    keys = sorted(T.test_number.unique())
    cand = F.tail(args.nr_candidates).index if len(F) > args.nr_candidates else F.index
    F["NR_MAE_percent"] = np.nan; F["NR_tests_solved"] = np.nan
    for i in cand:
        t = time.time()
        try:
            R = N.solve({"kind": "expr", "expr": F.loc[i, "expr"]}, keys)
            mae, nt = N.avg_mae(R, keys)
        except Exception as err:                                       # a formula NR cannot use: skip it
            print(f"  NR failed for complexity {F.loc[i, 'complexity']}: {err}", flush=True); continue
        F.loc[i, ["NR_MAE_percent", "NR_tests_solved"]] = mae, nt
        print(f"  NR, complexity {F.loc[i, 'complexity']:2d}: MAE {mae:.2f} % ({nt} tests)  ln f_i = {F.loc[i, 'expr']}   "
              f"({time.time() - t:.0f} s)", flush=True)
    F.to_csv(f"SR_equations_{args.engine}{'' if args.weight == 'htc' else '_unweighted'}.csv", index=False)
    ok = F[F.NR_tests_solved >= 0.99 * len(keys)]
    best = ok.loc[ok.NR_MAE_percent.idxmin()]
    # the simplest formula within 0.1 percentage point of the best one is preferred
    best = ok[ok.NR_MAE_percent <= best.NR_MAE_percent + 0.1].sort_values("complexity").iloc[0]
    nn_mae = json.load(open("NN_fi_model.json")).get("NR_MAE_percent") if os.path.exists("NN_fi_model.json") else None
    sel = dict(engine=args.engine, expr=best.expr, formula_centred=best.formula_centred,
               centring=dict(M_c=float(M[0]), M_f=float(M[1]), M_b=float(M[2])),
               meaning="ln f_i = expr(lnRec, lnRef, lnb);  lnRec = ln Re_c, lnRef = ln Re_f, lnb = ln beta;  "
                       "u_c = lnRec - M_c, u_f = lnRef - M_f, u_b = lnb - M_b",
               complexity=int(best.complexity), rmse_lnfi_vs_network=float(best.rmse_lnfi),
               NR_MAE_percent=float(best.NR_MAE_percent), NR_tests_solved=int(best.NR_tests_solved),
               power_law_reference=dict(a=LEARNED_POWER_LAW[0], b=LEARNED_POWER_LAW[1], d=LEARNED_POWER_LAW[2],
                                        e=LEARNED_POWER_LAW[3], NR_MAE_percent=9.56))
    sel["weighting"] = args.weight
    json.dump(sel, open("PySR_selected_fi.json" if args.weight == "htc" else "PySR_selected_fi_unweighted.json", "w"), indent=1)
    print(f"\nselected (complexity {sel['complexity']}): ln f_i = {sel['expr']}\n  NR average-HTC MAE {sel['NR_MAE_percent']:.2f} %"
          f"  (power law 9.56 %)  -> PySR_selected_fi.json")

    # ------------------------------------------------------------------ figure
    import plots, matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axs[0]
    ax.plot(F.complexity, F.rmse_lnfi, "o-", color="#1565c0", lw=1.3, ms=5, label=f"symbolic regression ({args.engine})")
    ax.axhline(rmse_pl, ls="--", color="#c62828", lw=1.2, label="power law fitted to the network $f_i$")
    ax.set_xlabel("complexity (nodes of the expression tree)"); ax.set_ylabel(r"RMSE of ln $f_i$ vs the network")
    ax.set_title(r"(a) accuracy of the formula for the network $f_i$", fontsize=11); ax.legend(fontsize=9)
    ax = axs[1]
    m = F.NR_MAE_percent.notna()
    ax.plot(F.complexity[m], F.NR_MAE_percent[m], "s-", color="#1565c0", lw=1.3, ms=5, label="NR + formula")
    ax.axhline(9.56, ls="--", color="#c62828", lw=1.2, label="NR + power law (inverse PINN), 9.56 %")
    if nn_mae:
        ax.axhline(nn_mae, ls=":", color="k", lw=1.2, label=f"NR + network $f_i$, {nn_mae:.2f} %")
    ax.plot([sel["complexity"]], [sel["NR_MAE_percent"]], "*", color="#ef6c00", ms=14, label="selected")
    ax.set_xlabel("complexity (nodes of the expression tree)"); ax.set_ylabel("average-HTC MAE, 498 tests [%]")
    ax.set_title("(b) Newton–Raphson with each formula", fontsize=11); ax.legend(fontsize=9)
    fig.tight_layout(); sfx = args.engine + ("" if args.weight == "htc" else "_unweighted")
    fig.savefig(f"FIG_SR_pareto_{sfx}.png", bbox_inches="tight"); fig.savefig(f"FIG_SR_pareto_{sfx}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
