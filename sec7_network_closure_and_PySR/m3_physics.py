ETA = torch.linspace(0.0, 1.0, NPTS, device=device).reshape(1, -1)
ETA_H = torch.linspace(0.0, 1.0, NPTS_H, device=device).reshape(1, -1)
TINY = 1e-30


def trapz(f, dy):
    return (0.5 * (f[:, 1:] + f[:, :-1])).sum(1, keepdim=True) * dy


def cumtrapz(f, dy):
    c = torch.cumsum(0.5 * (f[:, 1:] + f[:, :-1]), 1) * dy
    return torch.cat([torch.zeros_like(c[:, :1]), c], 1)


def eddy(delta, ui, taui, dpdz, gfg, s, lam, eta):
    """eps_m/nu_f as annular_physics_g.eddy_ratio(): Kim & Mudawar form for s = 0, Park et al. form for s = +-1,
    n = 0, laminar at the first node of each test (unchanged from the forward PINN)."""
    y = delta * eta
    Pfy, Pfd = PI * (D - 2 * y), PI * (D - 2 * delta)
    Afs = 0.25 * PI * ((D - 2 * y) ** 2 - (D - 2 * delta) ** 2)
    Aft = 0.25 * PI * (D ** 2 - (D - 2 * delta) ** 2)
    drv = -dpdz + s * rhof * G_ACC
    tau = (drv * Afs + taui * Pfd + gfg * ui) / Pfy
    tauw = torch.clamp((drv * Aft + taui * Pfd + gfg * ui) / (PI * D), min=1e-12)
    ratio = torch.clamp(tau / tauw, min=0.0)
    yplus = y * torch.sqrt(tauw / rhof) / nuf
    Aplus = 26.0 / torch.clamp(1.0 + 30.18 * muf * rhof ** -0.5 * tauw ** -1.5 * dpdz, min=1e-3)
    edge = torch.clamp(1.0 - eta, min=0.0)
    arg = torch.where(s == 0.0, torch.clamp(ratio, min=TINY), torch.clamp(edge, min=TINY) * torch.ones_like(ratio))
    expo = torch.exp(-torch.sqrt(arg) * yplus / Aplus)
    damp_n = edge ** N_DAMP if N_DAMP != 0.0 else torch.ones_like(edge)
    inside = 1.0 + 4.0 * Kvon ** 2 * yplus ** 2 * (1.0 - expo) ** 2 * damp_n * ratio
    em = -0.5 + 0.5 * torch.sqrt(torch.clamp(inside, min=TINY))
    return torch.where(lam > 0.5, torch.zeros_like(em), em), Pfy, Afs, Pfd


_FI_SCALE = None


def fi_model(delta, ui, du, mf, gfg, p):
    """NETWORK interfacial friction factor (replaces Shah & London and the 4-constant power law):
         ln f_i = c0 + b u_c + d u_f + e u_b + g(x),   g = w3 . tanh(W2^T tanh(W1^T x + b1) + b2)
         u = (ln Re_c - M_c, ln Re_f - M_f, ln beta - M_b),  x = u / (S_c, S_f, S_b)
         Re_c = rho_g (u_g-u_i)(D-2 delta)/mu_g,  Re_f = 4 m_f/(pi D mu_f),  beta = Gamma_fg / (pi (D-2 delta) rho_g (u_g-u_i))
       p = (c0, b, d, e, W1, b1, W2, b2, w3) all trainable (NP values).
       Returns f_i (clipped at 1e-6 as in the NR code) and X = d ln f_i / d p (N, NP), analytic."""
    global _FI_SCALE
    if _FI_SCALE is None:
        _FI_SCALE = torch.tensor([SC, SF, SB], device=p.device)
    H = FI_WIDTH
    dup = torch.clamp(du, min=1e-9)
    lRec = torch.log(rhog * dup * (D - 2 * delta) / mug)
    lRef = torch.log(4 * mf / (PI * D * muf))
    lb = torch.log(torch.clamp(gfg, min=1e-12) / (PI * (D - 2 * delta) * rhog * dup))
    U = torch.cat([lRec - MC, lRef - MF, lb - MB], 1)                     # (N, 3)
    x = U / _FI_SCALE
    i = 4; W1 = p[i:i + 3 * H].reshape(3, H); i += 3 * H; b1 = p[i:i + H]; i += H
    W2 = p[i:i + H * H].reshape(H, H); i += H * H; b2 = p[i:i + H]; i += H; w3 = p[i:i + H]
    h1 = torch.tanh(x @ W1 + b1)
    h2 = torch.tanh(h1 @ W2 + b2)
    lnf = p[0] + U @ p[1:4] + h2 @ w3
    G2 = w3 * (1 - h2 ** 2)                                                 # d g / d (h1 W2 + b2)
    G1 = (G2 @ W2.T) * (1 - h1 ** 2)                                        # d g / d (x W1 + b1)
    N_ = x.shape[0]
    X = torch.cat([torch.ones_like(lRec), U,
                   torch.einsum("ni,nj->nij", x, G1).reshape(N_, -1), G1,
                   torch.einsum("nl,nm->nlm", h1, G2).reshape(N_, -1), G2, h2], 1)
    f = torch.exp(lnf)[:, None]
    return torch.clamp(f, min=1e-6), X * (f > 1e-6)


def equations(delta, ui, taui, dpdz, delta_prev, B, p):
    """Right-hand sides of the four NR equations (column tensors): dP/dz (Eq. 16), u_i (Eq. 15), tau_i (Eq. 19),
    tau_i (Eq. 20 with the network f_i); also d t20 / d p (N, NP)."""
    mf, mg, gfg, s, lam = B["mf"], B["mg"], B["gfg"], B["s"], B["lam"]
    em, Pfy, Afs, Pfd = eddy(delta, ui, taui, dpdz, gfg, s, lam, ETA)
    w = 1.0 / (1.0 + em)
    fA, f1 = Afs / Pfy * w, w / Pfy
    dy = delta / (NPTS - 1)
    IA, I1 = trapz(fA, dy), trapz(f1, dy)
    JA, J1 = trapz(Pfy * cumtrapz(fA, dy), dy), trapz(Pfy * cumtrapz(f1, dy), dy)
    bf_f, bf_g = s * rhof * G_ACC, s * rhog * G_ACC
    ui15 = ((-dpdz + bf_f) * IA + taui * Pfd * I1) / (muf - gfg * I1)                          # Eq. 15
    dp16 = bf_f - (muf * mf / rhof - (taui * Pfd + gfg * ui) * J1) / JA                          # Eq. 16
    Ag, Agp = 0.25 * PI * (D - 2 * delta) ** 2, 0.25 * PI * (D - 2 * delta_prev) ** 2
    ug = mg / (rhog * Ag)
    flux, flux_p = mg ** 2 / (rhog * Ag), B["mgp"] ** 2 / (rhog * Agp)
    dflux = torch.where(lam > 0.5, torch.zeros_like(flux), (flux - flux_p) / B["dz"])
    t19 = (Ag * (-dpdz + bf_g) - dflux - gfg * ui) / Pfd                                        # Eq. 19
    du = ug - ui
    fi, X = fi_model(delta, ui, du, mf, gfg, p)
    shear = fi * 0.5 * rhog * du ** 2
    pos = du > 0
    t20 = torch.where(pos, shear + gfg * du / (2 * Pfd), torch.zeros_like(shear))              # Eq. 20 (Wallis)
    dt20_dp = torch.where(pos, shear * X, torch.zeros_like(X))
    return dp16, ui15, t19, t20, dt20_dp


def htc(delta, ui, taui, dpdz, gfg, s, lam):
    """annular_physics_g.htc(): PrT = 1.4 exp(-15 y/delta) + 0.66; q''/q''_w = D/(D-2y) (s = 0) or D/(D-2 delta) (s = +-1)."""
    em, _, _, _ = eddy(delta, ui, taui, dpdz, gfg, s, lam, ETA_H)
    y = delta * ETA_H
    PrT = 1.4 * torch.exp(-15.0 * ETA_H) + 0.66
    qr = torch.where(s == 0.0, D / (D - 2 * y), D / (D - 2 * delta) * torch.ones_like(y))
    return kf / trapz(qr / (1.0 + Prf / PrT * em), delta / (NPTS_H - 1))
