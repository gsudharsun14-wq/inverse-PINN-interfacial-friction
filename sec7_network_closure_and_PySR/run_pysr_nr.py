"""Newton-Raphson with the selected PySR formula (complexity 19) -> per-test average HTC (usage: python run_pysr_nr.py SR_equations_pysr.csv NR_PySR19_per_test.csv)"""
import sys, time, numpy as np, pandas as pd, nr_core as N
eq = pd.read_csv(sys.argv[1]); row = eq[eq.complexity == 19].iloc[0]
corr = {"kind": "expr", "expr": row.expr}; print("ln f_i =", row.expr, flush=True)
t = time.time(); R = N.solve(corr); P = N.per_test(R)
df = pd.DataFrame(P, columns=["test", "h_exp", "h_PySR", "nodes"]); df["test"] = df.test.astype(int)
e = df.h_PySR / df.h_exp - 1
print(f"MAE {100*e.abs().mean():.3f}%  within30 {100*(e.abs()<=.3).mean():.1f}%  tests {len(df)}  ({(time.time()-t)/60:.1f} min)")
df.to_csv(sys.argv[2], index=False)
