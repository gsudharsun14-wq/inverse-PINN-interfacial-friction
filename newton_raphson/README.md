# Newton–Raphson solution of the annular model (Sections 3 and 4.1)

`NR_annular_Microgravity_learned_fi.ipynb` solves the four equations of the annular model (Section 3) node by node with
a damped Newton–Raphson method, marching along the tube, for all 498 ISS tests. It is run twice: with the Shah and
London correlation (MAE 18.1 %) and with the closure identified by the inverse PINN (Eq. 39, read from
`inverse_PINN_learned_fi_Microgravity.json`; MAE 9.6 %).

Run `python setup_data.py` in the repository folder first (copies `combined_all.xlsx` here), then run all cells.

The `nr_core.py` files in the `sec*` folders execute the code cells of this notebook unchanged and solve the tests in
parallel; they are used by the PINN scripts as the reference solution.

The Newton–Raphson procedure was developed in the companion study (ref. [19] of the paper).
