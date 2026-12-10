# PART A. The four equations solved by the window networks, starting from RANDOM network outputs.
# a, b, d, e are held at the Shah & London start (f_i = 0.079 Re_c^-0.25). As in the NR march, the windows are solved in
# order along the tube: round k trains window k of every test (Levenberg-Marquardt per window, causal curriculum over
# the window's nodes, retries with a new random network). A window's network is random; its output is taken about a
# reference state: the thin-film estimate for the first window of a test, the PINN state at the end of the window
# upstream for the others. The first node of a window uses delta at the last node of the window upstream in
# d(rho_g u_g^2 A_g)/dz. After every round the losses are evaluated over ALL nodes (windows not yet trained: random).
GROUPS = []
for k in range(N_ROUNDS):
    sp = sorted([t for t in SPEC if t[3] == k], key=lambda t: t[2] - t[1])
    GROUPS += [build_windows(sp[i:i + GROUP]) for i in range(0, len(sp), GROUP)]
ROUND_OF = [G["spec"][0][3] for G in GROUPS]
ORDER_UP = sorted(range(len(GROUPS)), key=lambda i: ROUND_OF[i])          # inlet -> exit
print(f"{len(GROUPS)} batches; network per window: 2 hidden tanh layers of width {W_H} ({P} weights; {P * NW:,} in all windows)")
TEST_OF = ND.Case_ID.map(TID).to_numpy()
N_T = np.bincount(TEST_OF, minlength=NT_TESTS)                             # nodes per test
p = torch.tensor(P_INIT, device=device)
TF = thin_film_guess(ND.mf_kg_s.values, ND.mg_kg_s.values, ND.Gamma_fg_kg_s_m.values)   # thin-film reference of every node


def sub(G, idx):
    """the windows idx of a batch"""
    out = {}
    for k, v in G.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == G["B"]:
            out[k] = v[torch.as_tensor(idx)]
        elif isinstance(v, np.ndarray) and v.shape[:1] == (G["B"],):
            out[k] = v[idx]
        elif isinstance(v, list) and len(v) == G["B"]:
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    out["B"] = len(idx)
    return out


def put(STATE, G, o):
    """write the state of a batch of windows (network outputs o) into the node arrays STATE"""
    st_ = [v.cpu().numpy() for v in state(o, G)]
    for i, r in enumerate(G["rows"]):
        for v, c in zip(st_, ST):
            STATE[c][r] = v[i, :len(r)]


# ------------------------------------------------------------------ losses over all nodes (node-level evaluation)
PREV = np.where(ND.node.to_numpy() == 0, np.arange(NN), np.arange(NN) - 1)
NODE_B = {k: torch.tensor(v, device=device).reshape(-1, 1) for k, v in dict(
    mf=ND.mf_kg_s.values, mg=ND.mg_kg_s.values, gfg=ND.Gamma_fg_kg_s_m.values, s=ND.s.values * 1.0,
    lam=(ND.node.values == 0) * 1.0, mgp=ND.mg_kg_s.values[PREV],
    dz=np.where(ND.node.values == 0, 1.0, ND.z_m.values - ND.z_m.values[PREV])).items()}
_tsc = TF[2]                                                              # residual scales of every node (thin film)
NODE_SC = {k: torch.tensor(v, device=device).reshape(-1, 1) for k, v in dict(usc=TF[1], tsc=_tsc, Sp=4 * _tsc / D).items()}


def global_losses(STATE):
    """L_eq (and per equation), L_data, average-HTC MAE of a state given at every node"""
    T_ = {c: torch.tensor(STATE[c], device=device).reshape(-1, 1) for c in ST}
    R2 = np.zeros(4); H = np.zeros(NN)
    with torch.no_grad():
        for a in range(0, NN, 10000):
            i = slice(a, min(a + 10000, NN))
            Bc = {k: v[i] for k, v in NODE_B.items()}; Sc = {k: v[i] for k, v in NODE_SC.items()}
            d_, u_, t_, q_ = (T_[c][i] for c in ST)
            dp16, ui15, t19, t20, _ = equations(d_, u_, t_, q_, T_["delta_m"][torch.as_tensor(PREV[i])], Bc, p)
            R = torch.cat([(dp16 - q_) / Sc["Sp"], (ui15 - u_) / Sc["usc"], (t19 - t_) / Sc["tsc"], (t20 - t_) / Sc["tsc"]], 1)
            R2 += torch.nan_to_num(R, nan=1e3, posinf=1e3, neginf=-1e3).pow(2).sum(0).cpu().numpy()
            H[i] = htc(d_, u_, t_, q_, Bc["gfg"], Bc["s"], Bc["lam"]).cpu().numpy().ravel()
    e = np.abs(np.nan_to_num(H / ND.h_exp_W_m2K.values - 1, nan=1.0))
    L_data = float((NODE_W * e).sum())
    Tm = pd.DataFrame({"c": ND.Case_ID, "h": H, "x": ND.h_exp_W_m2K}).groupby("c").mean()
    mae = float(100 * (Tm.h / Tm.x - 1).abs().mean())
    return dict(L_R=R2 / NN, L_eq=R2.sum() / (4 * NN), L_data=L_data, MAE={"ISS": mae, "all": mae}, H=H)


def record_A(ep, STATE, t):
    g_ = global_losses(STATE); g_.pop("H")
    a, b, d, e = abde(p.cpu().numpy())
    HIST.append(dict(epoch=ep, part="A", p=p.cpu().numpy().copy(), a=a, b=b, d=d, e=e, W=W_PHYS, time=t,
                     loss=W_PHYS * g_["L_eq"] + g_["L_data"], **g_))
    print(f"epoch {ep:3d} (Part A, after round {ep}): L_eq {g_['L_eq']:.2e}  L_data {g_['L_data']:.5f}  "
          f"avg-HTC MAE {g_['MAE']['ISS']:.2f} %  [{t / 60:.1f} min]", flush=True)


# ------------------------------------------------------------------ Levenberg-Marquardt for a batch of windows (equations only)
def window_loss(th, G):
    o = net_batch(th, G["phi"]); R = phys_res(o, prev0(o), G, p)[0]; m = G["mask"]
    return ((R ** 2).sum(-1) * m).sum(1) / (4 * m.sum(1))


def lm_windows(G, seed):
    """train the networks of a batch of windows (all weights) from random outputs; returns weights, final losses, history"""
    B = G["B"]; th = init_theta(B, seed, out_std=OUT_STD)
    lam = torch.full((B,), 1e-2, device=device); hist = []
    for frac, itmax in zip(STAGES_A, IT_A):
        n_act = torch.minimum(torch.clamp(torch.ceil(frac * G["n"]), min=5), G["n"]).long()
        act = (torch.arange(G["N"], device=device)[None, :] < n_act[:, None]).double()
        Gs = dict(G); Gs["mask"] = G["mask"] * act; Gs["wp"] = Gs["mask"]; Gs["wd"] = torch.zeros_like(G["wd"])
        done = torch.zeros(B, dtype=torch.bool, device=device)
        loss = window_loss(th, Gs); best = loss.clone(); since = torch.zeros(B, dtype=torch.long, device=device)
        for it in range(itmax):
            idx = torch.where(~done)[0]
            if len(idx) == 0:
                break
            Gi = sub(Gs, idx.cpu().numpy()); thi = th[idx]
            r, J, _, _, _, _, _ = jacobian(thi, Gi, p, data=False)
            A = J.transpose(1, 2) @ J; g = (J.transpose(1, 2) @ r[..., None])[..., 0]
            dA = torch.diagonal(A, dim1=1, dim2=2)
            Lc, info = torch.linalg.cholesky_ex(A + (lam[idx][:, None] * (dA + 1e-12 * dA.max(1, keepdim=True).values))[..., None] * torch.eye(A.shape[1], device=device))
            step = torch.where((info == 0)[:, None], -torch.cholesky_solve(g[..., None], Lc)[..., 0], torch.zeros_like(g))
            l0 = window_loss(thi, Gi); lt = window_loss(thi + step, Gi)
            ok = torch.isfinite(lt) & (lt < l0)
            th[idx] = torch.where(ok[:, None], thi + step, thi)
            lam[idx] = torch.where(ok, torch.clamp(lam[idx] / 3, min=1e-15), torch.clamp(lam[idx] * 4, max=1e12))
            lnew = torch.where(ok, lt, l0); loss[idx] = lnew
            imp = lnew < best[idx] * (1 - 1e-3)
            best[idx] = torch.where(imp, lnew, best[idx]); since[idx] = torch.where(imp, torch.zeros_like(since[idx]), since[idx] + 1)
            done[idx] = (lnew < TOL_A) | (since[idx] >= STALL_A) | (lam[idx] >= 1e12)
            hist.append(float(loss.median()))
    return th, loss, hist


# ------------------------------------------------------------------ random start and the march
SOL = {c: np.full(NN, np.nan) for c in ST}                                # PINN state (filled round by round)
STATE0 = {c: np.full(NN, np.nan) for c in ST}                             # random network outputs (epoch 0)
set_stage("all")
for gi, G in enumerate(GROUPS):
    with torch.no_grad():
        put(STATE0, G, net_batch(init_theta(G["B"], seed=gi, out_std=OUT_STD), G["phi"]))
HIST, LM_HIST, WLOSS = [], [], {}
CKA = torch.load(CKPT, weights_only=False) if CKPT and os.path.exists(CKPT) else {}
t0 = time.time()
if "A" in CKA:                                                            # resume: Part A already done
    SOL, LM_HIST, WLOSS = CKA["A"]["sol"], CKA["A"]["lm_hist"], CKA["A"]["wloss"]
    HIST = [h for h in CKA["A"]["hist"] if h.get("part") == "A"]
    for h in HIST:
        print(f"epoch {h['epoch']:3d} (Part A): L_eq {h['L_eq']:.2e}  L_data {h['L_data']:.5f}  avg-HTC MAE {h['MAE']['ISS']:.2f} %")
else:
    k0 = 0
    if "A_round" in CKA:                                                  # resume an interrupted march
        R_ = CKA["A_round"]; SOL, HIST, LM_HIST, WLOSS, k0 = R_["sol"], R_["hist"], R_["lm_hist"], R_["wloss"], R_["k"] + 1
        t0 = time.time() - HIST[-1]["time"]
        print(f"Part A resumed after round {k0}")
    else:
        record_A(0, STATE0, 0.0)
    for k in range(k0, N_ROUNDS):
        t1 = time.time(); n_retry = 0
        for gi in [i for i in ORDER_UP if ROUND_OF[i] == k]:
            G = GROUPS[gi]
            if k > 0:                                                     # reference: state at the end of the window upstream
                rp = np.array([ROWS[c][a - 1] for c, a, _, _ in G["spec"]])
                T_ = lambda v: torch.tensor(v, device=device)[:, None]
                G["ld0"] = G["ld0"] + T_(np.log(SOL["delta_m"][rp] / TF[0][rp])); G["lu0"] = G["lu0"] + T_(np.log(SOL["ui_m_s"][rp] / TF[1][rp]))
                G["lt0"] = G["lt0"] + T_(np.log(SOL["taui_Pa"][rp] / TF[2][rp])); G["dpb"] = G["dpb"] + T_(SOL["dpdz_Pa_m"][rp])
                G["d_in"] = torch.tensor(SOL["delta_m"][rp], device=device)
            th, loss, hist = lm_windows(G, seed=gi)
            LM_HIST.append((k, hist))
            for rt in range(N_RETRY_A):                                   # retries: new random network
                bad = torch.where(~(loss < RETRY_A))[0]
                if len(bad) == 0:
                    break
                n_retry += len(bad)
                Gb = sub(G, bad.cpu().numpy())
                thb, lossb, _ = lm_windows(Gb, seed=10000 * (rt + 1) + gi)
                better = lossb < loss[bad]
                th[bad] = torch.where(better[:, None], thb, th[bad]); loss[bad] = torch.where(better, lossb, loss[bad])
            with torch.no_grad():
                put(SOL, G, net_batch(th, G["phi"]))
            for (c, a, b, kk), l in zip(G["spec"], loss.cpu().numpy()):
                WLOSS[(c, kk)] = float(l)
        cur = {c: np.where(np.isfinite(SOL[c]), SOL[c], STATE0[c]) for c in ST}
        lv = np.array([v for (c, kk), v in WLOSS.items() if kk == k])
        print(f"  round {k + 1:2d}/{N_ROUNDS}: {len(lv)} windows, loss median {np.median(lv):.1e}, max {lv.max():.1e}, "
              f"retried {n_retry}  ({time.time() - t1:.0f} s)", flush=True)
        record_A(k + 1, cur, time.time() - t0)
        if CKPT:
            torch.save({"A_round": {"k": k, "sol": SOL, "hist": HIST, "lm_hist": LM_HIST, "wloss": WLOSS}}, CKPT)
    CKA = {"A": {"sol": SOL, "hist": list(HIST), "lm_hist": LM_HIST, "wloss": WLOSS}}
    if CKPT:
        torch.save(CKA, CKPT)
LV = np.array(list(WLOSS.values()))
print(f"Part A: {len(LV):,} windows from random outputs; final loss median {np.median(LV):.1e}, "
      f"90th percentile {np.percentile(LV, 90):.1e}, max {LV.max():.1e}")
