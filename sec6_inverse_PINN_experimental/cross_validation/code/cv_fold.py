"""Step 2, one fold: inverse PINN (Part B from the Part A state, a,b,d,e from Shah & London) trained on the other
4 folds' measured local HTC; then Newton-Raphson with the fold's learned f_i on ALL tests (train and held-out).
usage: python cv_fold.py <k> [max_epochs]"""
import os, sys, subprocess, time
from cv_common import *
if __name__ == "__main__":
    k = int(sys.argv[1]); nep = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    F = make_folds(); train = F.test_number[F.fold != k].to_numpy()
    out = os.path.join(CV, f"pinn_fold{k}.pkl")
    if not os.path.exists(out):
        ds = os.path.join(CV, f"ds_fold{k}.pkl")
        if not os.path.exists(ds):
            pd.to_pickle({"Nodes_ISS": NODES[NODES.test_number.isin(train)].copy()}, ds)
        env = dict(os.environ, EARLY_STOP="1")
        with open(os.path.join(CV, f"log_fold{k}.txt"), "a") as f:
            budget = float(os.environ.get("CV_BUDGET_S", "0")) or None     # optional wall-clock limit; the run resumes next time
            try:
                subprocess.run([sys.executable, os.path.join(HERE, "run_pinn_case.py"), ds, out, str(nep)], stdout=f,
                               stderr=subprocess.STDOUT, env=env, check=False, timeout=budget)
            except subprocess.TimeoutExpired:
                sys.exit(f"fold {k}: time budget reached, resume by running again")
    r = cv_load(f"pinn_fold{k}.pkl")
    if r is None:
        sys.exit(f"fold {k}: PINN run not finished")
    if cv_load(f"nr_fold{k}.pkl") is None:
        import nr_core as N
        t = time.time(); cv_save(N.solve(r["abde"]), f"nr_fold{k}.pkl")
        print(f"fold {k}: NR on all tests {time.time() - t:.0f} s", flush=True)
    print(f"fold {k} done: a,b,d,e = {r['abde']}", flush=True)
