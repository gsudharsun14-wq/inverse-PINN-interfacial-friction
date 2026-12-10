# Section 7: network closure and PySR correlation

1. **Network closure** (Eq. 40): `python inverse_PINN_NN_fi.py` trains ln f_i = c0 + b A_c + d A_f + e A_β + g(A_c, A_f, A_β)
   (g: tanh network, two hidden layers of eight units, 116 closure parameters) together with the window networks,
   starting from the power law of Eq. (39) (94 min on two cores). Outputs: `NN_fi_model.json`,
   `NN_fi_training_history.csv`, `NN_fi_parity_per_test.csv` (MAE 7.3 %) and `NR_NN_fi_nodes.csv` (the network f_i at
   every node, from Newton–Raphson). Log: `run_NN_fi_log.txt`.
2. **Symbolic regression**: `python symbolic_regression_fi.py` (PySR; 25 evenly spaced nodes per test, weights
   (∂ln h/∂ln f_i)², operators + − × ÷ exp tanh square, complexity ≤ 25). The search results are cached in
   `SR_raw_pysr.json`; `SR_equations_pysr.csv` lists the Pareto front (Fig. 13a) with the Newton–Raphson MAE of each
   formula. Use `--research` to search again.
3. **Selected formula** (complexity 19, Eq. 41, the only formula that solves all 498 tests):
   `python run_pysr_nr.py SR_equations_pysr.csv NR_PySR19_per_test.csv` (MAE 8.7 %).
4. `python make_sec7_figs.py`: Fig. 13.

`partA_sol_full.pkl` is needed only for `inverse_PINN_NN_fi.py --start SL`.
