# Section 4: solution of the model equations (Newton–Raphson and forward PINN)

With the Shah and London closure, the residual system of Section 3 is solved for all 498 tests (133,221 nodes) by
Newton–Raphson and by windowed forward PINNs (4,419 windows of at most 32 nodes, one network with two hidden layers of
16 tanh units per window, trained by Levenberg–Marquardt from random networks).

## `code/`

```
python forward_PINN.py      # forward PINN, ~2 h on two cores; restartable round by round
python compare_NR_PINN.py   # Newton-Raphson (~3 min), node-by-node comparison, figures, NR_vs_PINN_summary.xlsx
```

| File | Contents |
|---|---|
| `m1_setup.py` … `m5_partA.py` | settings, nodes and windows, the four equations and the heat transfer coefficient, window networks, the march |
| `nr_core.py` | Newton–Raphson (code of `newton_raphson/NR_annular_Microgravity_learned_fi.ipynb`) |
| `forward_PINN_log_part*.txt`, `compare_log.txt` | logs of the runs reported in the paper |
| `compare_NR_PINN.py` | Fig. 6 (`FIG_NR_vs_PINN_states_6tests`) and the comparison statistics of Section 4.2 |

`../NR_vs_PINN_summary.xlsx`: summary, node-by-node differences, test-averaged heat transfer coefficients, window losses.

## `optimizer_analysis/` (Section 4.3, Fig. 7, Table 1)

Levenberg–Marquardt, Adam and Adam + L-BFGS on the same 58 windows of six tests, three random initializations.

```
python forward_optimizer_study.py --sweep     # ~65 min on two cores (uses ../code)
```

`optimizer_forward_results.xlsx`: summary (Table 1), final loss of every window, loss histories, Adam learning-rate sweep.
