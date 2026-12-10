"""Step 2 setup: folds and the Shah & London NR reference on all tests."""
import time
from cv_common import *
if __name__ == "__main__":
    F = make_folds()
    print(F.groupby("fold").agg(tests=("test_number", "size"), mtotal=("mtotal", "mean"), q=("q", "mean"), nodes=("nodes", "sum")))
    if cv_load("nr_ShahLondon.pkl") is None:
        import nr_core as N
        t = time.time(); r = N.solve(None); cv_save(r, "nr_ShahLondon.pkl")
        print(f"Shah & London NR: {N.avg_mae(r)[0]:.2f} %  ({time.time() - t:.0f} s)")
