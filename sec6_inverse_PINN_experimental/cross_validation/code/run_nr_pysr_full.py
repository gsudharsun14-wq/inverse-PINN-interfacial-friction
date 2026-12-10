"""Newton-Raphson with the selected PySR formula (complexity 19); saves the full per-node solution (pickle)."""
import sys, pickle, pandas as pd, nr_core_pysr as N
eq = pd.read_csv(sys.argv[1]); row = eq[eq.complexity == 19].iloc[0]
R = N.solve({"kind": "expr", "expr": row.expr}); pickle.dump(R, open(sys.argv[2], "wb")); print("saved", sys.argv[2], N.avg_mae(R))
