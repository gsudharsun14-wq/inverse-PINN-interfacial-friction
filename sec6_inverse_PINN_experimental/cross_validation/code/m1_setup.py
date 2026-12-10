from pathlib import Path
import os, time, json, warnings

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", os.cpu_count() or 2)))
SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)

# ------------------------------------------------------------------ files (same folder as this notebook)
OUT_DIR    = Path(".")
DATA_FILE  = OUT_DIR / "ISS_microgravity_nodes.xlsx"     # node inputs (z, x, q'', mdot, mdot_f, mdot_g, Gamma_fg) and measured local HTC
FIG_LOSS   = OUT_DIR / "FIG_inverse_PINN_loss_Microgravity.png"
FIG_PARAMS = OUT_DIR / "FIG_inverse_PINN_abde_Microgravity.png"
FI_JSON    = OUT_DIR / "inverse_PINN_learned_fi_Microgravity.json"   # learned a, b, d, e (read by the NR notebook)
CKPT       = os.environ.get("INV_CKPT")                  # optional checkpoint file: an interrupted run resumes from it

GSIGN_OF = {"ISS": 0.0}                                  # microgravity (ISS) data, gravity sign s = 0

# ------------------------------------------------------------------ PINN settings
WIN      = 32               # nodes per window: each test is split into consecutive windows along z
W_H      = 16               # hidden width of each window's network (2 hidden tanh layers)
GROUP    = 256              # windows evaluated together (memory only)
OUT_STD  = 0.7              # spread of the RANDOM initial network outputs (log delta, log u_i, log tau_i, dP/dz / S_P)
# Part A: the four equations from random network outputs, window by window along the tube (a, b, d, e fixed at the
#         Shah & London start). Levenberg-Marquardt per window, causal curriculum, retries with a new random network.
STAGES_A = [0.50, 1.00]     # active fraction of a window's nodes
IT_A     = [40, 200]        # maximum LM iterations per stage
TOL_A    = 1e-12            # window converged when its mean squared residual is below this ...
STALL_A  = 10               # ... or when it has not improved by 0.1 % for this many iterations
RETRY_A  = 1e-7             # windows above this are retried with a new random network (up to N_RETRY_A times)
N_RETRY_A = 2
# Part B: inverse training, all windows and a, b, d, e together (full-batch Levenberg-Marquardt epochs)
N_EPOCH_B = int(os.environ.get("NEP_B", 173))
W_PHYS   = 1e4              # Loss = W_PHYS * L_eq + L_data
REBASE_EVERY = 10           # every 10 epochs the window networks restart from their current output
E_L1     = 0.02             # L1 data loss (IRLS): errors below 2 % are weighted as if they were 2 %
MU0      = 1e-3             # initial LM damping
FD_H     = 1e-7             # finite-difference step for the local physics / HTC Jacobians
print(f"device = {device}, threads = {torch.get_num_threads()}")
