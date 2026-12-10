# Identifying interfacial friction in condensation from local heat transfer experimental data using inverse PINNs

Code and data for the article

> S. Govindaraj, F. Barghi Golezani, S. Khodakarami, C.R. Kharangate,
> *Identifying interfacial friction in condensation from local heat transfer experimental data using inverse PINNs*,
> submitted to Computer Methods in Applied Mechanics and Engineering (2026).

Archived version: https://doi.org/10.5281/zenodo.25023661

The interfacial friction factor *f*<sub>i</sub> of a separated-flow annular condensation model is identified from the
local heat transfer coefficients of 498 flow condensation tests performed on the International Space Station (ISS),
using windowed physics-informed neural networks (PINNs) trained by the Levenberg–Marquardt method.

## Contents

| Folder | Paper | What it contains |
|---|---|---|
| `data/` | Section 2 | Processed ISS database: 498 tests, 133,221 axial nodes (see `data/README.md`) |
| `newton_raphson/` | Sections 3, 4.1 | Newton–Raphson solution of the annular model (Jupyter notebook) |
| `sec4_solution_of_model_equations/` | Section 4, Figs. 6–7, Table 1 | Forward PINN with windowed networks, comparison with Newton–Raphson, optimizer study (Levenberg–Marquardt, Adam, Adam + L-BFGS) |
| `sec5_inverse_PINN_synthetic/` | Section 5, Figs. 8–9, Table 2 | Inverse PINN on synthetic data: recovery of a known closure, optimizers, measurement noise |
| `sec6_inverse_PINN_experimental/` | Section 6, Figs. 10–12, 14 | Inverse PINN on the ISS data (Eq. 39), five-fold cross-validation, influence of Re<sub>c</sub>, Re<sub>f</sub> and β |
| `sec7_network_closure_and_PySR/` | Section 7, Fig. 13 | Network closure for *f*<sub>i</sub> trained in the inverse PINN, PySR symbolic regression (Eq. 41) |

Each `sec*` folder is self-contained: its scripts and modules are the versions that produced the results of the paper,
and the logs and result tables of those runs are included. The modules `m1_setup.py` … `m6_partB.py` appear in several
folders with small differences (e.g. the closure form in Section 7, the optimizer switch in Section 5).

## Getting started

1. Python 3.10 or newer: `pip install -r requirements.txt` (PySR is needed only for Section 7; it installs Julia on first use).
2. Copy the data files next to the scripts that read them (run once from this folder):
   ```
   python setup_data.py
   ```
3. Run the scripts of a section as described in its `README.md`.

All run times quoted below and in the paper are for two CPU cores.

| Step | Script | Time |
|---|---|---|
| Newton–Raphson, all 498 tests | `newton_raphson/NR_annular_Microgravity_learned_fi.ipynb` or any `nr_core.py` | ~3 min |
| Forward PINN, all tests | `sec4_solution_of_model_equations/code/forward_PINN.py` | ~2 h |
| Inverse PINN, synthetic data (one case) | `sec5_inverse_PINN_synthetic/adding_noise/run_noise_fresh.py` | ~10 min |
| Inverse PINN, all ISS tests | `sec6_inverse_PINN_experimental/all_data_identification/Inverse_PINN_Microgravity.ipynb` | ~4.3 h |
| Five-fold cross-validation | `sec6_inverse_PINN_experimental/cross_validation/code/run_CV.py` | 3–6 h per fold (one core per fold) |
| Network closure | `sec7_network_closure_and_PySR/inverse_PINN_NN_fi.py` | ~1.5 h |

## Main results

| Closure for *f*<sub>i</sub> | MAE of the test-averaged heat transfer coefficient (498 tests) |
|---|---|
| Shah and London (1978) | 18.1 % |
| Power law identified by the inverse PINN, *f*<sub>i</sub> = 7.64 × 10<sup>−4</sup> Re<sub>c</sub><sup>1.03</sup> Re<sub>f</sub><sup>0.71</sup> β<sup>2.73</sup> | 9.6 % (9.6 % in five-fold cross-validation) |
| Network closure | 7.3 % (training error) |
| PySR formula, Eq. (41) | 8.7 % (training error) |

## Note on the Newton–Raphson solver

The Newton–Raphson solution of the annular model and the data reduction of the ISS measurements were developed in a
companion study (Govindaraj et al., *Microgravity annular flow condensation on the International Space Station:
experiments and fully coupled analytical modeling*, Int. J. Heat Mass Transfer, under review; ref. [19] of the paper).
Please cite that study as well when using the Newton–Raphson code or the database.

## License

Code: MIT License (`LICENSE`). Data (`data/`): Creative Commons Attribution 4.0 International (CC BY 4.0).

## Citation

If you use this code or data, please cite the article above (full reference to be added on publication) and the
archived version on Zenodo (https://doi.org/10.5281/zenodo.25023661).

## Acknowledgments

The ISS data were obtained with the Flow Boiling and Condensation Experiment (FBCE); the authors thank NASA and the FBCE
team. Funding: Office of Naval Research MURI Grant N00014-24-1-2545 (METHODS), National Science Foundation Grant
2322928, and the Center for the Advancement of Science in Space and NASA (agreement 80JSC018M0005).
