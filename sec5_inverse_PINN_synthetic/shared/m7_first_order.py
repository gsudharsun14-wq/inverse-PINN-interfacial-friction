# FIRST-ORDER OPTIMIZERS for Part B (executed by m6_partB.py when OPTIMIZER = ADAM or ADAM_LBFGS).
# Same loss, same start state and same trainable parameters as the Levenberg-Marquardt of m6_partB.py:
#   Loss = W * L_eq + L_data   (sum of squared residuals r; L1 data loss by IRLS, weights refreshed every IRLS_EVERY
#                                iterations from the current local HTC)
#   trainable: the output layers of all window networks (hidden layers fixed random tanh features) and p = (c0, b, d, e)
# Gradients by automatic differentiation through the four NR equations and the HTC integral. The coupling between
# consecutive windows of a test (film thickness at the end of the upstream window, d_in) is refreshed from the current
# state before every gradient evaluation (not differentiated through; the LM treats it exactly).
#   OPTIMIZER = ADAM        ADAM_IT Adam iterations
#   OPTIMIZER = ADAM_LBFGS  ADAM_IT Adam iterations, then L-BFGS (strong-Wolfe line search) for LBFGS_IT gradient evaluations
ADAM_IT = int(os.environ.get("ADAM_IT", 3000))
LBFGS_IT = int(os.environ.get("LBFGS_IT", 0)) if OPTIMIZER == "ADAM_LBFGS" else 0
LR_THETA = float(os.environ.get("LR_THETA", 1e-3))       # Adam step, window-network output layers
LR_P = float(os.environ.get("LR_P", 1e-2))               # Adam step, f_i constants (c0, b, d, e)
IRLS_EVERY = 10
RECORD_EVERY = int(os.environ.get("RECORD_EVERY", 10))
NOUT = len(OUT_IDX)
TH_FIX = [th.detach().clone() for th in THETA]
TH_OUT = [th[:, -NOUT:].detach().clone().requires_grad_(True) for th in THETA]
P_T = p.detach().clone().requires_grad_(True)
N_GRAD = [0]                                             # gradient evaluations so far


def full_theta(k):
    return torch.cat([TH_FIX[k][:, :-NOUT], TH_OUT[k]], 1)


def loss_and_grad():
    """full-batch loss sum r^2 over all windows and its gradient (accumulated in .grad)"""
    with torch.no_grad():
        set_inflow([full_theta(k) for k in range(len(GROUPS))])
    total = 0.0
    for k, G in enumerate(GROUPS):
        o = net_batch(full_theta(k), G["phi"])
        R, _ = phys_res(o, prev0(o), G, P_T)
        q = lnh_res(o, G)
        r = torch.cat([(G["wp"][..., None] * R).reshape(G["B"], -1), G["wd"] * q], 1)
        l = (r ** 2).sum()
        l.backward()
        total += float(l)
    N_GRAD[0] += 1
    return total


def snapshot(it, method):
    """evaluate the current state exactly as the LM epochs do (loss_pass + stats) and record it"""
    global THETA, p
    with torch.no_grad():
        THETA = [full_theta(k).detach().clone() for k in range(len(GROUPS))]
        p = P_T.detach().clone()
        _, out = loss_pass(THETA, p)
    st = stats(out)
    record(it, st, True, 1.0, time.time() - t_start, W_PHYS)
    HIST[-1].update(method=method, n_grad=N_GRAD[0])
    set_irls()


ITER0 = len(HIST)
set_masks(W_PHYS); set_irls()
opt = torch.optim.Adam([{"params": TH_OUT, "lr": LR_THETA}, {"params": [P_T], "lr": LR_P}])
IT_START = 1
if CKPT and "FO" in CKA:                                  # resume an interrupted Adam / L-BFGS run
    FO_ = CKA["FO"]
    with torch.no_grad():
        for t_, v_ in zip(TH_OUT, FO_["th_out"]):
            t_.copy_(v_)
        P_T.copy_(FO_["p"])
    opt.load_state_dict(FO_["opt"]); HIST[:] = FO_["hist"]; N_GRAD[0] = FO_["n_grad"]; IT_START = FO_["it"] + 1
    ITER0 = FO_["iter0"]; t_start = time.time() - HIST[-1]["time"]
    print(f"Adam resumed after iteration {FO_['it']}", flush=True)


def save_fo(it):
    if CKPT:
        CKA["FO"] = dict(th_out=[t_.detach().clone() for t_ in TH_OUT], p=P_T.detach().clone(), opt=opt.state_dict(),
                         hist=list(HIST), n_grad=N_GRAD[0], it=it, iter0=ITER0)
        torch.save(CKA, CKPT)


for it in range(IT_START, ADAM_IT + 1):
    opt.zero_grad()
    loss_and_grad()
    opt.step()
    if it % RECORD_EVERY == 0 or it == ADAM_IT:
        snapshot(ITER0 + it - 1, "Adam")
    if it % 100 == 0 or it == ADAM_IT:
        save_fo(it)
if LBFGS_IT > 0:
    lb = torch.optim.LBFGS(TH_OUT + [P_T], lr=1.0, max_iter=RECORD_EVERY, history_size=50, line_search_fn="strong_wolfe",
                           tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        lb.zero_grad()
        return torch.tensor(loss_and_grad())
    n0 = N_GRAD[0]; k = 0; LB_LOSS = []
    while N_GRAD[0] - n0 < LBFGS_IT:
        lb.step(closure); k += 1
        snapshot(ITER0 + ADAM_IT + k * RECORD_EVERY - 1, "L-BFGS")
        LB_LOSS.append(HIST[-1]["loss"])
        if len(LB_LOSS) > 20 and abs(LB_LOSS[-21] - LB_LOSS[-1]) <= 1e-7 * abs(LB_LOSS[-1]):   # stagnation
            print(f"L-BFGS stopped after {N_GRAD[0] - n0} gradient evaluations: loss unchanged over 20 steps", flush=True)
            HIST[-1]["note"] = "L-BFGS stagnated"
            break
with torch.no_grad():
    THETA = [full_theta(k).detach().clone() for k in range(len(GROUPS))]
    p = P_T.detach().clone()
if CKPT:
    CKA["B"] = {"theta": THETA, "p": p, "mu_t": MU_T, "mu_p": MU_P, "hist": HIST, "h_node": H_NODE,
                "base": [{k_: G[k_] for k_ in BASE_KEYS} for G in GROUPS]}
    torch.save(CKA, CKPT)
