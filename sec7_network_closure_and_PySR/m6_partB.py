# Inverse PINN training: all window networks theta and the f_i parameters p (power-law part + f_i network, NP values),
# trained together on
#   Loss = W * L_eq + L_data + FI_RIDGE |p_net - anchor|^2      (ridge on the f_i network only)
#   L_eq   = <R1^2 + R2^2 + R3^2 + R4^2> / 4 over the nodes      (the four NR equations, Eqs. 16, 15, 19, 20 with the new f_i)
#   L_data = (1/N_tests) sum_t <|h_PINN / h_exp - 1|>_t          (local measured HTC at every node; L1 via IRLS)
# Full-batch Levenberg-Marquardt. The Gauss-Newton system is sparse: a window is coupled to the window upstream (its
# first node uses delta at the last node of that window in d(rho_g u_g^2 A_g)/dz) and to all other windows only through
# p. It is solved exactly by block elimination: windows are eliminated from the tube exit to the inlet (each passes a
# rank-one term upstream), which leaves an NP x NP (Schur-complement) system for dp; the window steps follow from the inlet
# to the exit. Damping and step acceptance are per test (a test keeps its old networks if the step does not help it).
# PART B starts from the PART A state: the window networks restart with their output equal to it (output layers zero,
# new random hidden layers); a, b, d, e start from the Shah & London values and are trained from the first epoch.
ACTIVE = np.ones(NN, bool)
H_NODE = np.full(NN, np.nan)
DLAST = np.zeros(NW)
N_A = sum(h.get("part") == "A" for h in HIST) - 1                         # epochs used by Part A (rounds of the march)
for G in GROUPS:
    pad_ = lambda v: torch.tensor(np.stack([np.pad(v[r], (0, G["N"] - len(r)), mode="edge") for r in G["rows"]]), device=device)
    G["ld0"], G["lu0"], G["lt0"], G["dpb"] = (torch.log(pad_(SOL["delta_m"])), torch.log(pad_(SOL["ui_m_s"])),
                                              torch.log(pad_(SOL["taui_Pa"])), pad_(SOL["dpdz_Pa_m"]))
if "B" in CKA:
    CK = CKA["B"]
    THETA, p, MU_T, MU_P, HIST = CK["theta"], CK["p"], CK["mu_t"], CK["mu_p"], CK["hist"]
    H_NODE[:] = CK["h_node"]
    for G, b_ in zip(GROUPS, CK["base"]):
        G.update(b_)
    print(f"Part B resumed after epoch {len(HIST) - 1}")
else:
    THETA = [init_theta(G["B"], seed=k) for k, G in enumerate(GROUPS)]
    MU_T, MU_P = np.full(NT_TESTS, MU0), MU0
BASE_KEYS = ["ld0", "lu0", "lt0", "dpb"]


def node_grid(G, v):
    """per-node array (NN) -> padded (B, L) tensor of a batch"""
    return torch.tensor(np.stack([np.pad(v[r], (0, G["N"] - len(r)), mode="constant") for r in G["rows"]]) * 1.0, device=device)


def set_masks(w):
    """node masks, equation weights sqrt(W / 4N) and data weights sqrt(1 / (N_tests n_t)) of the nodes in the march"""
    n_act = np.bincount(ND.Case_ID.map(TID).to_numpy(), weights=ACTIVE, minlength=NT_TESTS)
    nt = max((n_act > 0).sum(), 1)
    nw = np.where(ACTIVE, 1.0 / (nt * np.maximum(n_act, 1))[ND.Case_ID.map(TID).to_numpy()], 0.0)
    for G in GROUPS:
        m = node_grid(G, ACTIVE)
        G["mask"] = m
        G["wp"] = np.sqrt(w / (4 * NN)) * m
        G["wd0"] = torch.sqrt(node_grid(G, nw))


def set_irls():
    """L1 data loss by iteratively reweighted least squares: weight sqrt(w_t / max(|e|, E_L1)), e = h/h_exp - 1"""
    for G in GROUPS:
        e = torch.tensor(np.stack([np.pad(np.nan_to_num(H_NODE[r] / ND.h_exp_W_m2K.to_numpy()[r] - 1, nan=1.0), (0, G["N"] - len(r)))
                                   for r in G["rows"]]), device=device)
        G["wd"] = G["wd0"] / torch.sqrt(torch.clamp(e.abs(), min=E_L1))


def set_inflow(thetas):
    with torch.no_grad():
        for G, th in zip(GROUPS, thetas):
            DLAST[G["wid"]] = last_delta(net_batch(th, G["phi"]), G).cpu().numpy()
    for G in GROUPS:
        G["d_in"] = torch.tensor(np.where(G["wprev"] >= 0, DLAST[np.maximum(G["wprev"], 0)], 1e-4), device=device)


def test_sum(G, v):
    return np.bincount(G["tid"], weights=v, minlength=NT_TESTS)


def loss_pass(thetas, p_):
    """total loss of every test and (R, data error) of every batch, exact inflow coupling"""
    set_inflow(thetas)
    lt, out = np.zeros(NT_TESTS), []
    for G, th in zip(GROUPS, thetas):
        r, R, q = residuals(th, G, p_)
        lt += test_sum(G, (r ** 2).sum(1).cpu().numpy()); out.append((R, q))
    return lt, out


def stats(out):
    eq = np.zeros(4); dat = 0.0
    for G, (R, q) in zip(GROUPS, out):
        eq += ((R ** 2) * G["mask"][..., None]).sum((0, 1)).cpu().numpy() / ACTIVE.sum()
        dat += (G["wd0"] ** 2 * q.abs()).sum().item()
        h = ((q + 1.0) * torch.exp(G["lnh"])).cpu().numpy()
        for i, r in enumerate(G["rows"]):
            H_NODE[r] = h[i, :len(r)]
    T = pd.DataFrame({"e": ND.Experiment, "c": ND.Case_ID, "h": np.where(ACTIVE, H_NODE, np.nan),
                      "x": np.where(ACTIVE, ND.h_exp_W_m2K, np.nan)}).groupby(["e", "c"]).mean().dropna()
    E_ = 100 * (T.h / T.x - 1).abs()
    return dict(L_eq=eq.sum() / 4, L_R=eq, L_data=dat, MAE={**E_.groupby(level=0).mean().to_dict(), "all": E_.mean()},
                tests=E_.groupby(level=0).size().to_dict(), nodes=int(ACTIVE.sum()))


def record(ep, st, accepted, frac, t, w):
    a, b, d, e = abde(p.cpu().numpy())
    HIST.append(dict(epoch=ep, part="B", p=p.cpu().numpy().copy(), a=a, b=b, d=d, e=e, mu=MU_P, W=w, accepted=accepted, frac=frac,
                     time=t, loss=w * st["L_eq"] * ACTIVE.sum() / NN + st["L_data"], ridge=ridge(p), **st))
    m = st["MAE"]
    print(f"epoch {ep:3d} (Part B): L_eq {st['L_eq']:.2e}  L_data {st['L_data']:.5f}  avg-HTC MAE {m['ISS']:.2f} %  a={a:.5g} b={b:.4f} "
          f"d={d:.4f} e={e:.4f}  |w3|={np.linalg.norm(p.cpu().numpy()[-FI_WIDTH:]):.3f}  mu_p={MU_P:.0e} tests stepped {frac * 100:.0f}%{'' if accepted else ' (rejected)'}  "
          f"[{t / 60:.1f} min]", flush=True)


def rebase(ep):
    """restart of the networks: their current output becomes the base state (output layers reset to zero, so the
    state and the loss are unchanged); from here on the networks learn only the further change"""
    with torch.no_grad():
        for k, (G, th) in enumerate(zip(GROUPS, THETA)):
            dl, ui, ti, dp_ = state(net_batch(th, G["phi"]), G)
            ok = G["mask"] > 0
            G["ld0"] = torch.where(ok, torch.log(dl), G["ld0"]); G["lu0"] = torch.where(ok, torch.log(ui), G["lu0"])
            G["lt0"] = torch.where(ok, torch.log(ti), G["lt0"]); G["dpb"] = torch.where(ok, dp_, G["dpb"])
            THETA[k] = init_theta(G["B"], seed=k + 1000 * ep)


RIDGE_T = FI_RIDGE                             # normal equations of sum r^2 + FI_RIDGE |p - anchor|^2
RMASK_T = torch.tensor(RIDGE_MASK, device=device)
ANCHOR_T = torch.tensor(P_ANCHOR, device=device)


def ridge(p_):
    return float(FI_RIDGE * (RMASK_T * (p_ - ANCHOR_T) ** 2).sum())


def lm_epoch(w):
    """one joint LM step on (theta, p); returns accepted?, fraction of tests that took the network step, outputs"""
    global THETA, p, MU_T, MU_P
    set_inflow(THETA)
    SIG, KAP, GAM = np.zeros(NW), np.zeros((NW, NP)), np.zeros(NW)
    S, tv = torch.zeros(NP, NP, device=device), torch.zeros(NP, device=device)
    Y, ELL, l0 = [None] * len(GROUPS), [None] * len(GROUPS), np.zeros(NT_TESTS)
    for gi in ORDER_UP[::-1]:                                         # exit -> inlet
        G, th = GROUPS[gi], THETA[gi]
        r, Jth, Jp, R0, q0, qv, ell = jacobian(th, G, p)
        l0 += test_sum(G, (r ** 2).sum(1).cpu().numpy())
        Jt = Jth.transpose(1, 2)
        A = Jt @ Jth
        RHS = torch.cat([(Jt @ r[..., None]), Jt @ Jp, (Jt @ qv[..., None])], 2)      # [g | C | c]
        w_ = G["wid"]
        sig, kap, gam = (torch.tensor(v[w_], device=device) for v in (SIG, KAP, GAM))   # from the window downstream
        A = A + sig[:, None, None] * ell[:, :, None] * ell[:, None, :]
        RHS[..., 0] += gam[:, None] * ell
        RHS[..., 1:1 + NP] += ell[:, :, None] * kap[:, None, :]
        dA = torch.diagonal(A, dim1=1, dim2=2)
        mu_w = torch.tensor(MU_T[G["tid"]], device=device)[:, None]
        for boost in (1.0, 1e3, 1e6):
            Lc, info = torch.linalg.cholesky_ex(A + torch.diag_embed(mu_w * boost * dA + 1e-12 * dA.max(1, keepdim=True).values + 1e-300))
            if (info == 0).all():
                break
        Yg = torch.cholesky_solve(RHS, Lc)
        Yg = torch.where((info == 0)[:, None, None], Yg, torch.zeros_like(Yg))
        Cc = RHS[..., 1:]
        PQ = torch.cat([Jp, qv[..., None]], 2)
        Hr = PQ.transpose(1, 2) @ PQ - Cc.transpose(1, 2) @ Yg[..., 1:]               # reduced (NP+1 x NP+1) Hessian
        hr = (PQ.transpose(1, 2) @ r[..., None])[..., 0] - (Cc.transpose(1, 2) @ Yg[..., :1])[..., 0]
        S += Hr[:, :NP, :NP].sum(0); tv += hr[:, :NP].sum(0)
        up = G["wprev"] >= 0
        SIG[G["wprev"][up]] = Hr[up, NP, NP].cpu().numpy()
        KAP[G["wprev"][up]] = Hr[up, :NP, NP].cpu().numpy()
        GAM[G["wprev"][up]] = hr[up, NP].cpu().numpy()
        Y[gi], ELL[gi] = Yg, ell
        del A, Jth, Jt, Jp, RHS
    S = S + RIDGE_T * torch.diag(RMASK_T); tv = tv + RIDGE_T * RMASK_T * (p - ANCHOR_T)          # ridge on the f_i network
    dp = -torch.linalg.solve(S + MU_P * torch.diag(torch.diagonal(S).abs()) + 1e-12 * torch.eye(NP, device=device), tv)
    DD, STEP = np.zeros(NW), [None] * len(GROUPS)
    for gi in ORDER_UP:                                               # inlet -> exit
        G = GROUPS[gi]
        dd = torch.tensor(np.where(G["wprev"] >= 0, DD[np.maximum(G["wprev"], 0)], 0.0), device=device)
        st_ = -(Y[gi][..., 0] + Y[gi][..., 1:1 + NP] @ dp + Y[gi][..., 1 + NP] * dd[:, None])
        STEP[gi] = st_
        DD[G["wid"]] = (ELL[gi] * st_).sum(1).cpu().numpy()
    del Y
    for alpha in (1.0, 0.25):                                         # full step, then a quarter step
        p_t = p + alpha * dp
        th_A = [th.index_add(1, TRAIN_IDX, alpha * s_) for th, s_ in zip(THETA, STEP)]
        lA, outA = loss_pass(th_A, p_t)                               # new networks, new p
        lB, outB = loss_pass(THETA, p_t)                              # old networks, new p
        lA = np.where(np.isfinite(lA), lA, np.inf); lB = np.where(np.isfinite(lB), lB, np.inf)
        takeA = lA <= lB
        l_new = np.where(takeA, lA, lB).sum()
        if np.isfinite(l_new) and l_new + ridge(p_t) < l0.sum() + ridge(p):
            p = p_t
            THETA = [torch.where(torch.tensor(takeA[G["tid"]], device=device)[:, None], a_, b_) for G, a_, b_ in zip(GROUPS, th_A, THETA)]
            out = [tuple(torch.where(torch.tensor(takeA[G["tid"]], device=device).reshape(-1, *([1] * (x.dim() - 1))), x, y)
                         for x, y in zip(oa, ob)) for G, oa, ob in zip(GROUPS, outA, outB)]
            MU_T = np.where(takeA, np.maximum(MU_T / 2, 1e-15), np.minimum(MU_T * 4, 1e10))
            MU_P = max(MU_P / (2.0 if alpha == 1.0 else 0.5), 1e-15)
            return True, float(takeA.mean()), out
    MU_T = np.minimum(MU_T * 2, 1e10); MU_P = min(MU_P * 10, 1e10)
    return False, 0.0, None


# ------------------------------------------------------------------ training
t_start = time.time() - HIST[-1]["time"]
set_stage("out")
set_masks(W_PHYS); _, out = loss_pass(THETA, p); stats(out)              # local HTC of the Part A state (IRLS weights)
while len(HIST) <= N_A + N_EPOCH_B:
    ep = len(HIST); W_NOW = W_PHYS
    set_masks(W_NOW); set_irls()
    if ep > N_A + 1 and (ep - N_A - 1) % REBASE_EVERY == 0:
        rebase(ep)
    accepted, frac, out = lm_epoch(W_NOW)
    if out is None:
        _, out = loss_pass(THETA, p)
    st = stats(out)
    record(ep, st, accepted, frac, time.time() - t_start, W_NOW)
    if CKPT:
        CKA["B"] = {"theta": THETA, "p": p, "mu_t": MU_T, "mu_p": MU_P, "hist": HIST, "h_node": H_NODE,
                    "base": [{k: G[k] for k in BASE_KEYS} for G in GROUPS]}
        torch.save(CKA, CKPT)
    # optional early stop (env EARLY_STOP=1): data loss and MAE unchanged over 15 epochs
    HB = [h for h in HIST if h.get("part") == "B"]
    if os.environ.get("EARLY_STOP") and len(HB) >= 40:
        h0, h1 = HB[-16], HB[-1]
        if abs(h1["L_data"] - h0["L_data"]) < 2e-5 and abs(h1["MAE"]["ISS"] - h0["MAE"]["ISS"]) < 0.02:
            print(f"early stop at epoch {ep}: L_data and average-HTC MAE unchanged over 15 epochs", flush=True)
            break
P_FINAL = p.cpu().numpy()
A_, B_, D_, E_ = abde(P_FINAL)
json.dump(fi_model_dict(P_FINAL), open(FI_MODEL_JSON, "w"), indent=1)
print(f"\nlearned f_i network saved to {FI_MODEL_JSON}; its power-law part: a = {A_:.6g}, b = {B_:.4f}, d = {D_:.4f}, e = {E_:.4f}"
      f"   (total training {HIST[-1]['time'] / 60:.1f} min)")
