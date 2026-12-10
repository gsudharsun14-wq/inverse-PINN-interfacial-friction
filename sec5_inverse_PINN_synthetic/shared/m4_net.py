# One small tanh network per window (as in the forward PINN); all windows of all tests are trained together with the
# four global constants of the new f_i. Windows of a test are coupled exactly: the first node of a window takes the film
# thickness at the last node of the window upstream (d_in) in d(rho_g u_g^2 A_g)/dz.
#   input  phi = (2 zeta - 1, log-stretched zeta, laminar-first-node flag) along the window
#   output o -> delta = delta_0 e^{o1}, u_i = u_i0 e^{o2}, tau_i = tau_i0 e^{o3}, dP/dz = dP/dz_0 + S_P o4
#   (_0: base state = thin-film scales of the node at the start; RANDOM output layer at the start, so the initial
#    delta, u_i, tau_i, dP/dz are random. At every restart the base becomes the current network output.)
N_IN = 3
SHAPES = [("W1", (N_IN, W_H)), ("b1", (W_H,)), ("W2", (W_H, W_H)), ("b2", (W_H,)), ("W3", (W_H, 4)), ("b3", (4,))]
P = sum(int(np.prod(s)) for _, s in SHAPES)


# trainable parameters of each window network in the current stage: "out" = output layer (W3, b3) only (the hidden
# layers act as fixed random tanh features, so the network output is linear in the trained weights), "all" = every weight
OUT_IDX = torch.arange(P - (W_H * 4 + 4), P)
ALL_IDX = torch.arange(P)
TRAIN_IDX = OUT_IDX


def set_stage(which):
    global TRAIN_IDX
    TRAIN_IDX = OUT_IDX if which == "out" else ALL_IDX


def unpack(th):
    out, i = {}, 0
    for k, s in SHAPES:
        n = int(np.prod(s)); out[k] = th[:, i:i + n].reshape(th.shape[0], *s); i += n
    return out


def net_batch(th, phi):
    p = unpack(th)
    h1 = torch.tanh(phi @ p["W1"] + p["b1"][:, None, :])
    h2 = torch.tanh(h1 @ p["W2"] + p["b2"][:, None, :])
    return h2 @ p["W3"] + p["b3"][:, None, :]


def jac_batch(th, phi):
    """analytic Jacobian do/dtheta (B, N, 4, P)"""
    p = unpack(th); B, N = phi.shape[:2]
    h1 = torch.tanh(phi @ p["W1"] + p["b1"][:, None, :])
    h2 = torch.tanh(h1 @ p["W2"] + p["b2"][:, None, :])
    G2 = p["W3"].transpose(1, 2)[:, None] * (1 - h2 ** 2)[:, :, None, :]
    G1 = (G2 @ p["W2"].transpose(1, 2)[:, None]) * (1 - h1 ** 2)[:, :, None, :]
    eye4 = torch.eye(4, device=phi.device)
    parts = {"W1": torch.einsum("bni,bnjl->bnjil", phi, G1).reshape(B, N, 4, -1), "b1": G1,
             "W2": torch.einsum("bnl,bnjm->bnjlm", h1, G2).reshape(B, N, 4, -1), "b2": G2,
             "W3": torch.einsum("bna,jk->bnjak", h2, eye4).reshape(B, N, 4, -1), "b3": eye4.expand(B, N, 4, 4)}
    return torch.cat([parts[k] for k, _ in SHAPES], -1)


def init_theta(B, seed=0, out_std=0.0):
    """random tanh hidden layers; output layer random with spread ~out_std (training start) or zero (restart: the
    network output is then exactly its base state)"""
    g = torch.Generator().manual_seed(int(seed) + 100003 * int(os.environ.get("NET_SEED", 0)))   # NET_SEED: new random initialisation
    th, i = torch.zeros(B, P), 0
    for k, s in SHAPES:
        n = int(np.prod(s))
        if k in ("W1", "W2"):
            th[:, i:i + n] = torch.randn(B, n, generator=g) / np.sqrt(s[0])
        elif k == "W3" and out_std > 0:
            th[:, i:i + n] = torch.randn(B, n, generator=g) * out_std / np.sqrt(0.5 * W_H) * 0.7
        elif k == "b3" and out_std > 0:
            th[:, i:i + n] = torch.randn(B, n, generator=g) * out_std * 0.7
        i += n
    return th.to(device)


def state(o, G):
    delta = torch.clamp(torch.exp(G["ld0"] + o[..., 0]), max=0.45 * D)
    return delta, torch.exp(G["lu0"] + o[..., 1]), torch.exp(G["lt0"] + o[..., 2]), G["dpb"] + G["Sp"] * o[..., 3]


def prev0(o):
    return torch.cat([o[:, :1, 0], o[:, :-1, 0]], 1)


F_ = lambda a: a.reshape(-1, 1)


def phys_res(o, oprev0, G, p):
    """R1..R4 (B, L, 4) normalised as in the forward PINN, and dR4/dp (B, L, 4)"""
    delta, ui, taui, dpdz = state(o, G)
    ld_prev = torch.cat([G["ld0"][:, :1], G["ld0"][:, :-1]], 1)
    dprev = torch.clamp(torch.exp(ld_prev + oprev0), max=0.45 * D)
    dprev = torch.cat([G["d_in"][:, None], dprev[:, 1:]], 1)
    Bd = {k: F_(G[k]) for k in ["mf", "mg", "gfg", "s", "lam", "mgp", "dz"]}
    dp16, ui15, t19, t20, dtp = equations(F_(delta), F_(ui), F_(taui), F_(dpdz), F_(dprev), Bd, p)
    sh = delta.shape
    R = torch.stack([(dp16.reshape(sh) - dpdz) / G["Sp"], (ui15.reshape(sh) - ui) / G["usc"],
                     (t19.reshape(sh) - taui) / G["tsc"], (t20.reshape(sh) - taui) / G["tsc"]], -1)
    R = torch.nan_to_num(R, nan=1e3, posinf=1e3, neginf=-1e3)       # a node without a solution: large residual
    return R, torch.nan_to_num(dtp.reshape(*sh, 4) / G["tsc"][..., None])


def lnh_res(o, G):
    """local HTC error h_PINN / h_exp - 1 at every node (B, L)"""
    delta, ui, taui, dpdz = state(o, G)
    h = htc(F_(delta), F_(ui), F_(taui), F_(dpdz), F_(G["gfg"]), F_(G["s"]), F_(G["lam"])).reshape(delta.shape)
    return torch.nan_to_num(torch.exp(torch.log(h) - G["lnh"]) - 1.0, nan=0.0, posinf=0.0, neginf=0.0) * (G["mask"] > 0)


def residuals(th, G, p):
    """weighted residual vector r (B, 5L) = [sqrt(W / 4N) R1..R4, data weight x (h/h_exp - 1)];
    sum r^2 over all windows = W * L_eq + L_data. Also returns R and h/h_exp - 1."""
    with torch.no_grad():
        o = net_batch(th, G["phi"])
        R, _ = phys_res(o, prev0(o), G, p)
        q = lnh_res(o, G)
        r = torch.cat([(G["wp"][..., None] * R).reshape(G["B"], -1), G["wd"] * q], 1)
    return r, R, q


def last_delta(o, G):
    """film thickness at the last node of each window (B,)"""
    k = (G["n"] - 1).long()
    return state(o, G)[0][torch.arange(G["B"]), k]


def jacobian(th, G, p, data=True):
    """r, J_theta = dr/dtheta (B, 5L, P), J_p = dr/dp (B, 5L, 4), q = dr/d(d_in) (B, 5L) and
    l = d delta_last / d theta (B, P) (the coupling to the next window).
    Network part analytic; local physics/HTC part by finite differences (R and h at a node depend only on o at
    that node and on o1 at the node before)."""
    with torch.no_grad():
        o = net_batch(th, G["phi"]); op = prev0(o)
        R0, dR4p = phys_res(o, op, G, p)
        q0 = lnh_res(o, G) if data else torch.zeros_like(o[..., 0])
        dR, dq = [], []
        for j in range(4):
            oh = o.clone(); oh[..., j] += FD_H
            dR.append((phys_res(oh, op, G, p)[0] - R0) / FD_H)
            dq.append((lnh_res(oh, G) - q0) / FD_H if data else torch.zeros_like(q0))
        dRp = (phys_res(o, op + FD_H, G, p)[0] - R0) / FD_H
        Jo = jac_batch(th, G["phi"])[..., TRAIN_IDX]                                    # (B, L, 4, P_train)
        Jprev = torch.cat([torch.zeros_like(Jo[:, :1, 0, :]), Jo[:, :-1, 0, :]], 1)
        wp, wd, B = G["wp"], G["wd"], G["B"]
        JR = torch.einsum("bnij,bnjp->bnip", torch.stack(dR, -1), Jo) + dRp[..., None] * Jprev[:, :, None, :]
        JR = JR * wp[..., None, None]
        Jq = torch.einsum("bnj,bnjp->bnp", torch.stack(dq, -1), Jo) * wd[..., None]
        Jth = torch.cat([JR.reshape(B, -1, len(TRAIN_IDX)), Jq], 1)
        Jp_R = torch.zeros(*R0.shape, 4, device=device); Jp_R[:, :, 3, :] = dR4p * wp[..., None]
        Jp = torch.cat([Jp_R.reshape(B, -1, 4), torch.zeros(B, q0.shape[1], 4, device=device)], 1)
        r = torch.cat([(wp[..., None] * R0).reshape(B, -1), wd * q0], 1)
        # coupling to the upstream window: R3 at the first node depends on d_in
        hin = 1e-7 * G["d_in"]
        Gi = dict(G); Gi["d_in"] = G["d_in"] + hin
        qv = (phys_res(o, op, Gi, p)[0] - R0) / hin[:, None, None] * wp[..., None]
        qv = torch.cat([qv.reshape(B, -1), torch.zeros_like(q0)], 1) * (1.0 - G["first"])[:, None]
        k = (G["n"] - 1).long(); ar = torch.arange(B)
        dl = state(o, G)[0][ar, k]
        free = (dl < 0.45 * D).double()
        ell = (dl * free)[:, None] * Jo[ar, k, 0, :]
    return r, Jth, Jp, R0, q0, qv, ell


def local_blocks(th, G, p):
    """Local physics/HTC derivatives at the current PINN state (for the sensitivity of the PINN solution to p):
    dR/do (B, L, 4, 4), dR/do1(previous node) (B, L, 4), dR/d d_in at the first node (B, 4), dR/dp (B, L, 4, 4),
    d(h/h_exp)/do (B, L, 4), the current R, data error q and the output-layer features h2 (B, L, W_H)."""
    with torch.no_grad():
        o = net_batch(th, G["phi"]); op = prev0(o)
        R0, dR4p = phys_res(o, op, G, p)
        q0 = lnh_res(o, G)
        dR, dq = [], []
        for j in range(4):
            oh = o.clone(); oh[..., j] += FD_H
            dR.append((phys_res(oh, op, G, p)[0] - R0) / FD_H)
            dq.append((lnh_res(oh, G) - q0) / FD_H)
        dRp = (phys_res(o, op + FD_H, G, p)[0] - R0) / FD_H
        hin = 1e-7 * G["d_in"]
        Gi = dict(G); Gi["d_in"] = G["d_in"] + hin
        din = ((phys_res(o, op, Gi, p)[0] - R0) / hin[:, None, None])[:, 0, :] * (1.0 - G["first"])[:, None]
        Pm = torch.zeros(*R0.shape, 4, device=device); Pm[:, :, 3, :] = dR4p
        pp = unpack(th)
        h1 = torch.tanh(G["phi"] @ pp["W1"] + pp["b1"][:, None, :])
        h2 = torch.tanh(h1 @ pp["W2"] + pp["b2"][:, None, :])
    return dict(o=o, R=R0, q=q0, A=torch.stack(dR, -1), b=dRp, din=din, P=Pm, dq=torch.stack(dq, -1), h2=h2)
