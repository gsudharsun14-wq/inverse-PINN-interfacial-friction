# ------------------------------------------------------------------ constants (annular_physics_g.py, unchanged)
D, rhof, rhog, mug, muf = 0.00724, 1600.55, 16.93, 1.18e-5, 4.0e-4
cpf, kf, hfg, G_ACC = 1113.66, 0.0529, 92315.0, 9.81
nuf, Prf, Kvon = muf / rhof, cpf * muf / kf, 0.4
N_DAMP = 0.0                    # interfacial dampening exponent n = 0 at every gravity level
NPTS, NPTS_H = 151, 401         # transverse points: film integrals / HTC integral (same as NR)
PI = np.pi
ST = ["delta_m", "ui_m_s", "taui_Pa", "dpdz_Pa_m"]

# ------------------------------------------------------------------ nodes and measured local HTC (no model solution is used)
SHEETS = pd.read_excel(DATA_FILE, sheet_name=None)
parts = []
for e, s in GSIGN_OF.items():
    d = SHEETS[f"Nodes_{e}"].copy()
    d.insert(0, "Experiment", e); d.insert(1, "s", s)
    parts.append(d)
ND = pd.concat(parts, ignore_index=True).sort_values(["Experiment", "Case_ID", "node"], kind="stable").reset_index(drop=True)
NN = len(ND)
print(ND.groupby("Experiment", sort=False).agg(tests=("Case_ID", "nunique"), nodes=("node", "size")).to_string())
print(f"total: {ND.Case_ID.nunique()} tests, {NN:,} nodes, local h_exp > 0 at {(ND.h_exp_W_m2K > 0).mean() * 100:.1f} % of them")


def fi_np(Re):
    Re = np.maximum(Re, 1e-12)
    return np.where(Re < 2000, 16 / Re, np.where(Re < 20000, 0.079 * Re ** -0.25, 0.046 * Re ** -0.2))


def thin_film_guess(mf, mg, gfg):
    """shear-driven thin-film estimate of a node from its inputs (x, q'', mdot): order of magnitude of delta, u_i, tau_i,
    used only as scales (residual normalisation, and the reference about which the random network outputs start)"""
    Ag = 0.25 * PI * D ** 2; ug = mg / (rhog * Ag)
    ti = 0.5 * fi_np(rhog * ug * D / mug) * rhog * ug ** 2
    de = np.clip(np.sqrt(2 * muf * mf / (rhof * PI * D * np.maximum(ti, 1e-8))), 1e-8, 0.05 * D)
    Dc = D - 2 * de; Agc = 0.25 * PI * Dc ** 2; ugc = mg / (rhog * Agc)
    ui = np.clip(ti * de / muf, 1e-4, 0.5 * ugc)
    ti = 0.5 * fi_np(rhog * (ugc - ui) * Dc / mug) * rhog * (ugc - ui) ** 2 + gfg * (ugc - ui) / (2 * PI * Dc)
    return de, ui, ti


# ------------------------------------------------------------------ the three groups of the new correlation
def groups_np(delta, ui, mg, mf, gfg):
    Ag = 0.25 * PI * (D - 2 * delta) ** 2; ug = mg / (rhog * Ag); du = np.maximum(ug - ui, 1e-9)
    Rec = rhog * du * (D - 2 * delta) / mug
    Ref = 4 * mf / (PI * D * muf)
    beta = np.maximum(gfg, 1e-12) / (PI * (D - 2 * delta) * rhog * du)
    return Rec, Ref, beta


_d, _u, _t = thin_film_guess(ND.mf_kg_s.values, ND.mg_kg_s.values, ND.Gamma_fg_kg_s_m.values)
Rec0, Ref0, beta0 = groups_np(_d, _u, ND.mg_kg_s.values, ND.mf_kg_s.values, ND.Gamma_fg_kg_s_m.values)
# f_i = a Re_c^b Re_f^d beta^e is trained as ln f_i = c0 + b (ln Re_c - M_c) + d (ln Re_f - M_f) + e (ln beta - M_b):
# centring the logarithms decorrelates ln a from b, d, e (a = exp(c0 - b M_c - d M_f - e M_b)); M from the thin-film estimate
MC, MF, MB = np.log(Rec0).mean(), np.log(Ref0).mean(), np.log(beta0).mean()
SC, SF, SB = np.log(Rec0).std(), np.log(Ref0).std(), np.log(beta0).std()    # spreads: inputs of the f_i network
# initial power-law part: Shah & London, f_i = 0.079 Re_c^-0.25 (d = e = 0), or the a, b, d, e given by the driver
# (environment variable START_ABDE, e.g. the correlation learned earlier by the 4-constant inverse PINN)
A0, B0, D0, E0 = json.loads(os.environ["START_ABDE"]) if os.environ.get("START_ABDE") else (0.079, -0.25, 0.0, 0.0)

# f_i network parameters, flattened after the 4 power-law constants: W1 (3 x H), b1 (H), W2 (H x H), b2 (H), w3 (H)
FI_SHAPES = [("W1", (3, FI_WIDTH)), ("b1", (FI_WIDTH,)), ("W2", (FI_WIDTH, FI_WIDTH)), ("b2", (FI_WIDTH,)), ("w3", (FI_WIDTH,))]
NP_NET = sum(int(np.prod(sh)) for _, sh in FI_SHAPES)
NP = 4 + NP_NET                                                               # all trainable f_i parameters
_g = np.random.default_rng(FI_SEED)
_net0 = []
for k_, sh in FI_SHAPES:
    if k_ in ("W1", "W2"):
        _net0.append(_g.standard_normal(sh).ravel() / np.sqrt(sh[0]))          # random hidden layers
    elif k_ == "b1":
        _net0.append(0.5 * _g.standard_normal(sh))
    else:
        _net0.append(np.zeros(sh))                                            # b2 = 0, w3 = 0  ->  g = 0 at the start
P_INIT = np.concatenate([[np.log(A0) + B0 * MC + D0 * MF + E0 * MB, B0, D0, E0], *_net0])
# ridge anchor: hidden layers pulled toward their initial (random) values, output layer toward 0
P_ANCHOR = P_INIT.copy()
RIDGE_MASK = np.r_[np.zeros(4), np.ones(NP_NET)]


def abde(p):
    """power-law part (c0, b, d, e) -> (a, b, d, e)"""
    return float(np.exp(p[0] - p[1] * MC - p[2] * MF - p[3] * MB)), float(p[1]), float(p[2]), float(p[3])


def fi_model_dict(p):
    """everything needed to evaluate the trained f_i outside this code (NR, PySR)"""
    p = np.asarray(p, float)
    return dict(form="ln f_i = c0 + b u_c + d u_f + e u_b + w3 . tanh(W2^T tanh(W1^T x + b1) + b2),  "
                     "u = (ln Re_c - M_c, ln Re_f - M_f, ln beta - M_b),  x = u / (S_c, S_f, S_b)",
                p=p.tolist(), width=FI_WIDTH, M=[float(MC), float(MF), float(MB)], S=[float(SC), float(SF), float(SB)],
                abde_power_law_part=abde(p))


def lnfi_numpy(model, lnRec, lnRef, lnb):
    """ln f_i of a saved model (numpy; same formula as fi_model in m3_physics)"""
    p, H = np.asarray(model["p"]), model["width"]
    u = np.c_[np.ravel(lnRec) - model["M"][0], np.ravel(lnRef) - model["M"][1], np.ravel(lnb) - model["M"][2]]
    x = u / np.asarray(model["S"])
    i = 4; W1 = p[i:i + 3 * H].reshape(3, H); i += 3 * H; b1 = p[i:i + H]; i += H
    W2 = p[i:i + H * H].reshape(H, H); i += H * H; b2 = p[i:i + H]; i += H; w3 = p[i:i + H]
    g = np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) @ w3
    return p[0] + u @ p[1:4] + g


print("initial power-law part: a = %.4g, b = %.4f, d = %.4f, e = %.4f;  f_i network: 2 x %d tanh, %d weights (output layer 0)"
      % (*abde(P_INIT), FI_WIDTH, NP_NET))

# ------------------------------------------------------------------ tests -> consecutive windows of about WIN nodes (as the forward PINN)
ROWS = {c: np.where(ND.Case_ID.to_numpy() == c)[0] for c in ND.Case_ID.unique()}
TID = {c: i for i, c in enumerate(ROWS)}                                     # test index
COLS = {k: ND[k].to_numpy(float) for k in ["z_m", "mf_kg_s", "mg_kg_s", "Gamma_fg_kg_s_m", "s", "h_exp_W_m2K"]}
WINDOWS = {}
for c, r in ROWS.items():
    n = len(r); k = int(np.ceil(n / WIN))
    e = np.round(np.linspace(0, n, k + 1)).astype(int)
    WINDOWS[c] = [(int(e[j]), int(e[j + 1])) for j in range(k)]
N_ROUNDS = max(len(w) for w in WINDOWS.values())
WID, SPEC = {}, []                                                            # window id; (Case_ID, a, b, k)
for c in ROWS:
    for k, (a, b) in enumerate(WINDOWS[c]):
        WID[(c, k)] = len(SPEC); SPEC.append((c, a, b, k))
NW = len(SPEC)
WPREV = np.array([WID[(c, k - 1)] if k > 0 else -1 for c, a, b, k in SPEC])  # window just upstream (-1: none)
NT_TESTS = len(ROWS)
# HTC data loss: every test counts equally (as in the parity plots): node weight 1 / (N_tests n_t)
NODE_W = np.zeros(NN)
for c, r in ROWS.items():
    ok = COLS["h_exp_W_m2K"][r] > 0
    NODE_W[r[ok]] = 1.0 / (NT_TESTS * ok.sum())
print(f"{NW:,} windows of {WIN} nodes or fewer ({N_ROUNDS} along the longest test)")



def build_windows(spec):
    """Padded (B, L) tensors for a batch of windows; spec = [(Case_ID, a, b, k), ...] (nodes a..b-1, k-th window)."""
    B, L = len(spec), max(b - a for _, a, b, _ in spec)
    rows = [ROWS[c][a:b] for c, a, b, _ in spec]
    n = np.array([len(r) for r in rows])

    def pad(v_all):
        out = np.zeros((B, L))
        for i, r in enumerate(rows):
            v = v_all[r]; out[i, :len(v)] = v; out[i, len(v):] = v[-1]
        return out

    z = pad(COLS["z_m"])
    for i, r in enumerate(rows):
        k = n[i]; step = z[i, k - 1] - z[i, k - 2] if k > 1 else 1e-3
        z[i, k:] = z[i, k - 1] + step * np.arange(1, L - k + 1)
    mf, mg, gfg = pad(COLS["mf_kg_s"]), pad(COLS["mg_kg_s"]), pad(COLS["Gamma_fg_kg_s_m"])
    s = np.repeat(np.array([COLS["s"][r[0]] for r in rows])[:, None], L, 1)
    first = np.array([a == 0 for _, a, _, _ in spec])
    rprev = np.array([ROWS[c][a - 1] if a > 0 else ROWS[c][0] for c, a, _, _ in spec])
    mg_in = np.where(first, mg[:, 0], COLS["mg_kg_s"][rprev])
    dz_in = np.where(first, 1.0, z[:, 0] - COLS["z_m"][rprev])
    d0, u0, t0 = thin_film_guess(mf, mg, gfg)
    tsc = t0 + np.abs(s) * rhof * G_ACC * d0                       # residual scales (as in the forward PINN)
    zeta = (z - z[:, :1]) / np.maximum(z[np.arange(B), n - 1] - z[:, 0], 1e-12)[:, None]
    zs = (2.0 / np.maximum(n, 2))[:, None]
    lam = np.zeros((B, L)); lam[first, 0] = 1.0                    # laminar film-initiation node
    # inputs: position along the window (linear and log-stretched near the start) and the laminar first node of the test
    # (the model switches from a laminar to a turbulent film there, so the solution jumps between nodes 0 and 1)
    phi = np.stack([2 * zeta - 1, 2 * np.log1p(zeta / zs) / np.log1p(1 / zs) - 1, 2 * lam - 1], -1)
    mask = (np.arange(L)[None, :] < n[:, None]).astype(float)
    hexp = pad(COLS["h_exp_W_m2K"]); wd = pad(NODE_W) * mask
    T = lambda a: torch.tensor(a, device=device)
    # reference state = thin-film scales of the node; the network outputs (random at the start) are taken about it
    wid = np.array([WID[(c, k)] for c, _, _, k in spec])
    G = dict(B=B, N=L, n=T(n), spec=list(spec), rows=rows, wid=wid, wprev=WPREV[wid], tid=np.array([TID[c] for c, *_ in spec]),
             first_np=first, first=T(first * 1.0), s=T(s), mf=T(mf), mg=T(mg),
             gfg=T(gfg), mgp=T(np.c_[mg_in, mg[:, :-1]]), dz=T(np.c_[dz_in, np.diff(z, axis=1)]), lam=T(lam), phi=T(phi),
             ld0=T(np.log(d0)), lu0=T(np.log(u0)), lt0=T(np.log(t0)), dpb=T(np.zeros((B, L))),
             usc=T(u0), tsc=T(tsc), Sp=T(4 * tsc / D), mask=T(mask),
             lnh=T(np.log(np.where(hexp > 0, hexp, 1.0))), wd0=T(np.sqrt(wd)), wd=T(np.sqrt(wd)), wp=T(mask / np.sqrt(4 * NN)))
    G["d_in"] = torch.ones(B, device=device) * 1e-4
    return G
