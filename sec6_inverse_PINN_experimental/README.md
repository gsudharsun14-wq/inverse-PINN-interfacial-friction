# Section 6: inverse PINN with the ISS data

## `all_data_identification/` (Section 6.1, Eq. 39)

`Inverse_PINN_Microgravity.ipynb`: equation-solving stage (14 epochs) from random networks with the constants at the
Shah and London power law, then all 4,419 window networks and the constants a, b, d, e trained together by full-batch
Levenberg–Marquardt with the Schur complement (4.3 h on two cores). Output: `inverse_PINN_learned_fi_Microgravity.json`.
`NR_annular_Microgravity_learned_fi.ipynb` solves all tests with the identified closure (MAE 9.6 %).

## `cross_validation/` (Section 6.2, Figs. 10, 11, 14)

```
cd cross_validation/code
python run_CV.py 5                  # folds, Shah & London reference, the five folds (5 = folds in parallel), CV figures
python prepare_reference_runs.py    # Newton-Raphson with Eq. (39) and the repeated all-data training
python make_sec6_figs.py            # Figs. 10 and 11
python run_nr_pysr_full.py ../../../sec7_network_closure_and_PySR/SR_equations_pysr.csv res/nr_PySR19.pkl
python make_local_htc_fig.py . res/nr_PySR19.pkl     # Fig. 14
```

| File | Contents |
|---|---|
| `cv/folds.csv` | assignment of the 498 tests to the five folds |
| `cv/log_all.txt`, `cv/log_fold*.txt` | logs of the repeated all-data training and of the five folds |
| `partA_sol_full.pkl` | network state after the equation-solving stage (start of every run) |
| `../results/CV_results.xlsx` | constants and errors per fold, held-out predictions of every test |

## `influence_of_groups/` (Section 6.3, Fig. 12)

```
python influence_of_groups/code/remove_one_group_NR.py   # Newton-Raphson with each group removed (after prepare_reference_runs.py)
python influence_of_groups/code/influence_simple.py      # Fig. 12 (SHAP shares and MAE with one group removed)
```
`shap_importance.py` checks the analytical SHAP values against the SHAP library. Results: `importance_measures.csv`,
`influence_results.xlsx`.
