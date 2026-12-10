"""Remove one group from the learned correlation (its exponent set to 0, f_i unchanged at the centre of the data)
and solve Newton-Raphson for all tests."""
import os, sys, time, numpy as np
STEP2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cross_validation", "code")
sys.path.insert(0, STEP2); os.chdir(STEP2)
from common import *
import nr_core as N
def main():
    C = Centred(load("centroid.pkl")); q = C.q(T_LEARNED)
    for j, name in [(3, "beta"), (2, "Re_f"), (1, "Re_c")]:
        f = f"nr_without_{name}.pkl"
        if load(f) is None:
            qq = q.copy(); qq[j] = 0.0; t = time.time(); r = N.solve(C.abde(qq)); save(r, f)
            print(name, C.abde(qq), f"MAE {N.avg_mae(r)[0]:.2f} %  ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
