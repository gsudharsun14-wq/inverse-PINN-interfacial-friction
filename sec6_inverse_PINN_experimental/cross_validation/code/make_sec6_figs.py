"""Section 6 figures (inverse PINN on the measured ISS local HTC), bold serif style of the Section 5 figures.
Run from the Step2_cross_validation/code folder. Inputs: cv/pinn_all.pkl (all 498 tests), cv/pinn_fold*.pkl, cv/nr_*.pkl,
res/nr_T1.pkl, cv/hist_eqsolve_all.json (first 14 epochs of the all-data run), ../results/CV_results.xlsx.
Outputs: ../figures_sec6/Fig_sec6_*.png (1000 dpi) and ../figures_sec6/sec6_numbers.xlsx"""
import os, sys, json, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator, FuncFormatter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
from common import T_LEARNED, groups, load, Centred
import nr_core as N
BOOK = N.BOOK; KEYS = list(BOOK)
CV = os.path.join(HERE, "cv"); OUT = os.path.join(HERE, "..", "figures_sec6"); os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "font.weight": "bold", "axes.labelweight": "bold",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif:bold", "mathtext.it": "Liberation Serif:italic:bold", "mathtext.bf": "Liberation Serif:bold",
    "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": .8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": .8, "ytick.major.width": .8,
    "lines.linewidth": 1.4, "legend.frameon": False, "figure.constrained_layout.use": True, "savefig.facecolor": "white"})
SLC, LRC = "#6b6b6b", "#eb6834"                                      # Shah & London grey, learned orange
FCOL = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5bd6", "#e05a9c"]       # folds 1-5
def lab(ax, s): ax.set_title(f"({s})", loc="left", fontweight="bold", fontsize=10)
def save(fig, name): fig.savefig(os.path.join(OUT, name + ".png"), dpi=1000); plt.close(fig); print("saved", name)
NUM = {}


def per_test(res, keys):
    rows = []
    for k in keys:
        r = res[k]; n = r["n"]; hx = BOOK[k]["h"].to_numpy(float)[:n]; h = r["h"]; m = np.isfinite(h) & (hx > 0)
        if m.sum() >= 5:
            rows.append(dict(test_number=k, h_model=h[m].mean(), h_exp=hx[m].mean()))
    T = pd.DataFrame(rows); T["err"] = 100 * (T.h_model / T.h_exp - 1); return T


def parity_axes(a):
    a.set_xscale("log"); a.set_yscale("log"); lo, hi = 0.2, 2.5
    a.plot([lo, hi], [lo, hi], "k-", lw=1); a.plot([lo, hi], [1.3 * lo, 1.3 * hi], "k--", lw=.8); a.plot([lo, hi], [lo / 1.3, hi / 1.3], "k--", lw=.8)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
    t = [0.2, 0.3, 0.4, 0.6, 0.8, 1, 1.5, 2, 2.5]
    for ax_ in (a.xaxis, a.yaxis):
        ax_.set_major_locator(FixedLocator(t)); ax_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax_.set_minor_formatter(NullFormatter())
    a.text(1.05, 1.95, "+30%", fontsize=8); a.text(0.40, 0.255, "−30%", fontsize=8)
    a.set_xlabel(r"$\bar{h}_{\mathrm{exp}}$ [kW m$^{-2}$ K$^{-1}$]"); a.set_ylabel(r"$\bar{h}_{\mathrm{model}}$ [kW m$^{-2}$ K$^{-1}$]")


def stats_txt(e):
    return f"MAE = {np.abs(e).mean():.2f}%\nwithin ±30%: {100 * (np.abs(e) <= 30).mean():.1f}%\n{len(e)} tests"


# ======================================================== Fig A: training history, all 498 tests + 5 folds
NA = 14                                                           # epochs 0-13: equations from random network outputs
ALL = pickle.load(open(os.path.join(CV, "pinn_all.pkl"), "rb")) if os.path.exists(os.path.join(CV, "pinn_all.pkl")) else None
if ALL is not None:
    EQ = json.load(open(os.path.join(CV, "hist_eqsolve_all.json")))
    fig, ax = plt.subplots(2, 3, figsize=(190 * MM, 112 * MM)); ax = ax.ravel()
    runs = [("All 498 tests", ALL, "k", 1.8, 5)] + [(f"Fold {k + 1}", pickle.load(open(os.path.join(CV, f"pinn_fold{k}.pkl"), "rb")), FCOL[k], 1.0, 3) for k in range(5)]
    for nm, r, c, lw, z in runs[::-1]:
        H = pd.DataFrame(r["hist"]); ep = NA + np.arange(len(H))
        for a, k in zip(ax, ["L_eq", "L_data", "a", "b", "d", "e"]):
            a.plot(ep, H[k], color=c, lw=lw, zorder=z, label=nm)
        NUM[f"hist_{nm}"] = H[["L_eq", "L_data", "a", "b", "d", "e"]].iloc[[0, -1]].to_dict("list")
    ep0 = np.array([e[0] for e in EQ]); ax[0].plot(ep0, [e[1] for e in EQ], color="k", lw=1.8, zorder=5)
    for a, k in zip(ax[2:], "abde"):                               # constants are at the Shah & London start during epochs 0-13
        a.plot(np.r_[ep0, NA], np.full(NA + 1, dict(a=0.079, b=-0.25, d=0.0, e=0.0)[k]), color="k", lw=1.8, zorder=5)
    xmax = NA + max(len(r[1]["hist"]) for r in runs) + 3
    ylab = [r"Equation loss, $L_{\mathrm{eq}}$", r"HTC data loss, $L_{\mathrm{data}}$", r"$a$", r"$b$", r"$d$", r"$e$"]
    for i, (a, yl) in enumerate(zip(ax, ylab)):
        a.set_xlim(-3, xmax); a.axvline(NA - .5, color="#9a9994", lw=.8, ls=(0, (1, 1.5)), zorder=0)
        a.set_xlabel("Epoch"); a.set_ylabel(yl); lab(a, "abcdef"[i])
    ax[0].set_yscale("log"); ax[2].set_yscale("log"); ax[0].set_ylim(1e-7, 1e6)
    fin = ALL["abde"]
    for a, k, v, pos in zip(ax[2:], "abde", fin, [(.93, .78), (.93, .5), (.93, .5), (.93, .5)]):
        a.axhline(v, color="k", lw=.8, ls=(0, (4, 2)), zorder=1)
        a.text(*pos, rf"{k} = {v/10**np.floor(np.log10(v)):.2f}$\times$10$^{{{int(np.floor(np.log10(v)))}}}$" if k == "a" else f"{k} = {v:.3f}", transform=a.transAxes, ha="right", va="center", fontsize=8)
    h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_[::-1], l_[::-1], loc="outside upper center", ncol=6, fontsize=8)
    save(fig, "Fig_sec6_training_history")
    NUM["all_data_abde_rerun"] = list(fin); NUM["all_data_abde_published"] = list(T_LEARNED)

# ======================================================== Fig B: parity, Shah & London vs learned (all 498 tests)
SL = per_test(pickle.load(open(os.path.join(CV, "nr_ShahLondon.pkl"), "rb")), KEYS)
LR = per_test(load("nr_T1.pkl"), KEYS)
fig, ax = plt.subplots(1, 2, figsize=(190 * MM, 92 * MM))
for a, T, c, mk, name, s in [(ax[0], SL, SLC, "s", "Shah & London", "a"), (ax[1], LR, LRC, "o", "Learned power law", "b")]:
    a.scatter(T.h_exp / 1e3, T.h_model / 1e3, s=14, facecolors="none", edgecolors=c, linewidths=.8, marker=mk)
    parity_axes(a); lab(a, s)
    a.text(.96, .04, name + "\n" + stats_txt(T.err), transform=a.transAxes, ha="right", va="bottom", fontsize=8.5)
    NUM[f"parity_{name}"] = dict(MAE=np.abs(T.err).mean(), within30=100 * (np.abs(T.err) <= 30).mean(), n=len(T))
save(fig, "Fig_sec6_parity_ShahLondon_vs_learned")

# ======================================================== Fig C: 5-fold cross-validation
X = pd.ExcelFile(os.path.join(HERE, "..", "results", "CV_results.xlsx"))
HO = pd.read_excel(X, "held_out_tests"); PF = pd.read_excel(X, "per_fold")
fig, ax = plt.subplots(1, 2, figsize=(190 * MM, 88 * MM), gridspec_kw=dict(width_ratios=[1, 1.15]))
mks = ["o", "s", "^", "D", "v"]
for k in range(1, 6):
    T = HO[HO.fold == k]
    ax[0].scatter(T.h_exp / 1e3, T.h_model / 1e3, s=13, facecolors="none", edgecolors=FCOL[k - 1], marker=mks[k - 1], linewidths=.8, label=f"Fold {k}")
parity_axes(ax[0]); lab(ax[0], "a"); ax[0].legend(loc="upper left", handletextpad=.2)
ax[0].text(.96, .04, "Held-out tests\n" + stats_txt(HO.err_pct), transform=ax[0].transAxes, ha="right", va="bottom", fontsize=8.5)
w = .2; x = np.arange(5)
bars = [("test_MAE_ShahLondon_pct", "Shah & London, held-out", SLC), ("train_MAE_pct", "Learned, training tests", "#2a78d6"),
        ("test_MAE_pct", "Learned, held-out tests", LRC), ("test_MAE_learned_all_data_pct", "Learned on all tests, held-out", "#1baf7a")]
for j, (c, nm, col) in enumerate(bars):
    ax[1].bar(x + (j - 1.5) * w, PF[c], w * .92, color=col, label=nm)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"Fold {k}" for k in range(1, 6)]); ax[1].set_ylabel("Average-HTC MAE [%]")
ax[1].set_ylim(0, 30); ax[1].legend(loc="upper center", ncol=2, fontsize=7.5); lab(ax[1], "b"); ax[1].tick_params(axis="x", top=False)
save(fig, "Fig_sec6_cross_validation")
NUM["cv"] = dict(MAE=np.abs(HO.err_pct).mean(), within30=100 * (np.abs(HO.err_pct) <= 30).mean())

# ======================================================== groups at the nodes (learned closure) and per-test errors
T1 = load("nr_T1.pkl"); G = groups(T1, BOOK, KEYS); CEN = Centred(G.mean(0)); XC = G - CEN.m
FOLDS = [pickle.load(open(os.path.join(CV, f"pinn_fold{k}.pkl"), "rb"))["abde"] for k in range(5)]
EXP = np.array([T_LEARNED[1:]] + [f[1:] for f in FOLDS])
SLr = pickle.load(open(os.path.join(CV, "nr_ShahLondon.pkl"), "rb"))
rec, idx = [], 0
for k in KEYS:
    n = T1[k]["n"]; g = G[idx:idx + n]; idx += n; hx = BOOK[k]["h"].to_numpy(float)
    def bias(r):
        m_ = min(r["n"], n); h = r["h"][:m_]; xx = hx[:m_]; ok = np.isfinite(h) & (xx > 0)
        return 100 * (h[ok].mean() / xx[ok].mean() - 1)
    rec.append(dict(test=k, Re_c=np.exp(g[:, 0].mean()), Re_f=np.exp(g[:, 1].mean()), beta=np.exp(g[:, 2].mean()), SL=bias(SLr[k]), LR=bias(T1[k])))
D = pd.DataFrame(rec)

# ======================================================== Fig D: HTC error vs Re_c, Re_f, beta
fig, ax = plt.subplots(1, 3, figsize=(190 * MM, 70 * MM), sharey=True)
GN = [("Re_c", r"Test-averaged $Re_c$"), ("Re_f", r"Test-averaged $Re_f$"), ("beta", r"Test-averaged $\beta$")]
YL = (-60, 140); out_sl = int((D.SL > YL[1]).sum())
for i, (c, xl) in enumerate(GN):
    D["bin"] = pd.qcut(D[c], 8, labels=False)
    B = D.groupby("bin").agg(x=(c, "median"), sl=("SL", "mean"), sls=("SL", "std"), lr=("LR", "mean"), lrs=("LR", "std"))
    ax[i].scatter(D[c], D.SL, s=4, color="#bdbdbd", zorder=1, lw=0); ax[i].scatter(D[c], D.LR, s=4, color="#f6b89a", zorder=1, lw=0)
    ax[i].errorbar(B.x, B.sl, yerr=B.sls, fmt="s-", color=SLC, ms=4, capsize=2.5, lw=1.3, zorder=3, label="Shah & London")
    ax[i].errorbar(B.x, B.lr, yerr=B.lrs, fmt="o-", color=LRC, ms=4, capsize=2.5, lw=1.3, zorder=4, label="Learned power law")
    ax[i].axhline(0, color="k", lw=.8); ax[i].set_xscale("log"); ax[i].set_xlabel(xl); ax[i].set_ylim(*YL)
    ax[i].xaxis.set_minor_formatter(NullFormatter())
    tk = {"Re_c": [1e4, 2e4, 5e4], "Re_f": [500, 1000, 2000], "beta": [1e-3, 3e-3, 1e-2]}[c]
    ax[i].xaxis.set_major_locator(FixedLocator(tk)); ax[i].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v >= 1 else f"{v:.0e}".replace("e-0", "e-")))
    ax[i].set_xlim(D[c].min() / 1.15, D[c].max() * 1.15)
    r_sl = np.corrcoef(np.log(D[c]), D.SL)[0, 1]; r_lr = np.corrcoef(np.log(D[c]), D.LR)[0, 1]
    ax[i].text(.97, .97, f"$r$ = {r_sl:+.2f} (S&L)\n$r$ = {r_lr:+.2f} (learned)", transform=ax[i].transAxes, ha="right", va="top", fontsize=8)
    lab(ax[i], "abc"[i]); NUM[f"r_{c}"] = (r_sl, r_lr)
    NUM[f"bins_{c}"] = B.round(2).to_dict("list")
ax[0].set_ylabel(r"$\bar{h}_{\mathrm{model}}/\bar{h}_{\mathrm{exp}} - 1$ [%]"); ax[0].legend(loc="upper left", fontsize=7.5)
NUM["SL_tests_above_range"] = out_sl; NUM["SL_max_err"] = D.SL.max()
save(fig, "Fig_sec6_HTC_error_vs_groups")

# ======================================================== Fig E: influence of each group on f_i (factor and variance share)
lo, hi = np.percentile(G, 5, axis=0), np.percentile(G, 95, axis=0)
fac = np.exp(EXP * (hi - lo))                                     # rows: all data, folds; cols: Re_c, Re_f, beta
share = []
for r in range(6):
    terms = XC * EXP[r]; lnf = terms.sum(1); share.append([np.cov(terms[:, i], lnf)[0, 1] / lnf.var() for i in range(3)])
share = 100 * np.array(share)
order = [2, 1, 0]; NM = [r"$\beta$", r"$Re_f$", r"$Re_c$"]; CC = ["#1baf7a", "#e8a33d", "#2a78d6"]
fig, ax = plt.subplots(1, 2, figsize=(140 * MM, 64 * MM))
for a, V, s, yl in [(ax[0], fac, "a", "Change of $f_i$ across the\nmeasured range (5th–95th pct.) [–]"),
                    (ax[1], share, "b", r"Share of variation of $\ln f_i$ [%]")]:
    v0 = V[0, order]; vlo = V[1:, order].min(0); vhi = V[1:, order].max(0)
    a.bar(range(3), v0, .6, color=CC); a.errorbar(range(3), v0, yerr=[v0 - vlo, vhi - v0], fmt="none", ecolor="k", capsize=4, lw=.9)
    a.set_xticks(range(3)); a.set_xticklabels(NM); a.set_ylabel(yl); lab(a, s); a.tick_params(axis="x", top=False)
    for i, v in enumerate(v0):
        a.text(i, (vhi[i] * 1.12 if s == "a" else max(vhi[i], 0) + 4) if v >= 0 else vlo[i] - 4, (f"{v:.1f}×" if s == "a" else f"{v:.0f}%"),
               ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
ax[0].set_yscale("log"); ax[0].set_ylim(1, 100); ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[1].axhline(0, color="k", lw=.8); ax[1].set_ylim(-25, 118)
save(fig, "Fig_sec6_influence_on_fi")
NUM["factor"] = dict(zip(["Re_c", "Re_f", "beta"], fac[0])); NUM["factor_CV_min"] = dict(zip(["Re_c", "Re_f", "beta"], fac[1:].min(0)))
NUM["factor_CV_max"] = dict(zip(["Re_c", "Re_f", "beta"], fac[1:].max(0))); NUM["share"] = dict(zip(["Re_c", "Re_f", "beta"], share[0]))
NUM["share_CV_min"] = dict(zip(["Re_c", "Re_f", "beta"], share[1:].min(0))); NUM["share_CV_max"] = dict(zip(["Re_c", "Re_f", "beta"], share[1:].max(0)))
NUM["range"] = dict(zip(["Re_c", "Re_f", "beta"], zip(np.exp(lo), np.exp(hi))))
for k, v in NUM.items():
    print(k, v)
