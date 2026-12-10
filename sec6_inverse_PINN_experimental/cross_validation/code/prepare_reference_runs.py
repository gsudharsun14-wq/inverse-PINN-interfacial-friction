"""Reference solutions read by the Section 6 figure scripts (run once, after run_CV.py):
  res/nr_T1.pkl    Newton-Raphson with the identified closure of Eq. (39) on all 498 tests (~3 min on two cores)
  cv/pinn_all.pkl  repeated inverse-PINN training on all 498 tests from the same equation-solved state
                   (Section 6.1, the values marked in Fig. 10; ~1.5 h on two cores; log of the original run: cv/log_all.txt)
res/centroid.pkl (included) holds the mean logarithms M_c, M_f, M_beta of the groups over the data."""
import os, sys, subprocess
import pandas as pd
from common import HERE, NODES, T_LEARNED, save, load
from cv_common import CV

if __name__ == "__main__":
    if load("nr_T1.pkl") is None:
        import nr_core as N
        save(N.solve(T_LEARNED), "nr_T1.pkl"); print("saved res/nr_T1.pkl")
    out = os.path.join(CV, "pinn_all.pkl")
    if not os.path.exists(out):
        ds = os.path.join(CV, "ds_all.pkl")
        if not os.path.exists(ds):
            pd.to_pickle({"Nodes_ISS": NODES.copy()}, ds)
        with open(os.path.join(CV, "log_all_rerun.txt"), "a") as f:
            subprocess.run([sys.executable, os.path.join(HERE, "run_pinn_case.py"), ds, out, "173"],
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        print("saved cv/pinn_all.pkl")
