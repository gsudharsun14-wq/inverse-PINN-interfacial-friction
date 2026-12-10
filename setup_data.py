"""Copy the data files and the Newton-Raphson notebook into the folders whose scripts read them from their own
folder (as in the original runs). Run once from the repository folder:  python setup_data.py"""
import os, shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = ["data/ISS_microgravity_nodes.xlsx", "data/combined_all.xlsx"]
NR_NOTEBOOK = "newton_raphson/NR_annular_Microgravity_learned_fi.ipynb"
TARGETS = {
    "newton_raphson": DATA,
    "sec4_solution_of_model_equations/code": DATA + [NR_NOTEBOOK],
    "sec5_inverse_PINN_synthetic/shared": DATA + [NR_NOTEBOOK],
    "sec6_inverse_PINN_experimental/all_data_identification": DATA,
    "sec6_inverse_PINN_experimental/cross_validation/code": DATA + [NR_NOTEBOOK],
    "sec7_network_closure_and_PySR": DATA + [NR_NOTEBOOK],
}
for folder, files in TARGETS.items():
    for f in files:
        dst = os.path.join(ROOT, folder, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(ROOT, f), dst)
            print("copied", f, "->", folder)
print("done")
