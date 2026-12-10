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
FI_MODEL_JSON = OUT_DIR / "NN_fi_model.json"            # trained f_i network (read by the NR code and the PySR script)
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
N_EPOCH_B = int(os.environ.get("NEP_B", 150))
W_PHYS   = 1e4              # Loss = W_PHYS * L_eq + L_data
REBASE_EVERY = 10           # every 10 epochs the window networks restart from their current output
E_L1     = 0.02             # L1 data loss (IRLS): errors below 2 % are weighted as if they were 2 %
MU0      = 1e-3             # initial LM damping
FD_H     = 1e-7             # finite-difference step for the local physics / HTC Jacobians
# ------------------------------------------------------------------ NETWORK f_i (new; replaces the 4-constant power law)
#   ln f_i = c0 + b u_c + d u_f + e u_b  +  g(u_c/S_c, u_f/S_f, u_b/S_b)
#   u_c = ln Re_c - M_c, u_f = ln Re_f - M_f, u_b = ln beta - M_b (centred logs), S = spread of each log over the data
#   g = w3 . tanh(W2 tanh(W1 x + b1) + b2): small tanh network, output layer zero at the start (g = 0)
#   The power law is the special case g = 0, so the network f_i can only do as well as or better than the power law.
FI_WIDTH = int(os.environ.get("FI_WIDTH", 8))     # hidden width of the f_i network (2 hidden layers)
FI_RIDGE = float(os.environ.get("FI_RIDGE", 1e-4))  # ridge on the f_i network: hidden weights held near their initial
                                                    # values, output weights near 0 (keeps g smooth, avoids fitting noise)
FI_SEED  = 7                                        # seed of the f_i network's initial hidden weights
print(f"device = {device}, threads = {torch.get_num_threads()}")
