"""Step 2: figures and tables of the 5-fold cross-validation (uses whatever folds are finished)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cv_common import *
from common import HERE
from common import Centred, T_LEARNED, T_EARLIER, groups, load
import nr_core as N
BOOK = N.BOOK; KEYS = list(BOOK)
FIG = os.path.join(HERE, "..", "figures"); RESULTS = os.path.join(HERE, "..", "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 11, "axes.linewidth": 1.1, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.edgecolor": "black",
                     "legend.fancybox": False, "savefig.facecolor": "white"})
COL = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig); print("saved", name)


def per_test(res, keys):
    """length-averaged model and measured HTC per test (mean over the converged nodes, as in the NR parity plots),
    and the mean local |h/h_exp - 1|"""
    rows = []
    for k in keys:
        r = res[k]; n = r["n"]; hx = BOOK[k]["h"].to_numpy(float)[:n]; h = r["h"]
        m = np.isfinite(h) & (hx > 0)
        if m.sum() >= 5:
            rows.append(dict(test_number=k, h_model=h[m].mean(), h_exp=hx[m].mean(), local_L1=np.mean(np.abs(h[m] / hx[m] - 1)),
                             n=n, solved_all=n == len(BOOK[k])))
    T = pd.DataFrame(rows); T["err_pct"] = 100 * (T.h_model / T.h_exp - 1)
    return T


F = make_folds()
SL = per_test(cv_load("nr_ShahLondon.pkl"), KEYS)
FULL = per_test(load("nr_T1.pkl"), KEYS)                                      # learned on all 498 tests
CEN = Centred(load("centroid.pkl"))
rows, held, hists = [], [], {}
for k in range(K):
    r, nr = cv_load(f"pinn_fold{k}.pkl"), cv_load(f"nr_fold{k}.pkl")
    if r is None or nr is None:
        continue
    test = F.test_number[F.fold == k].to_numpy(); train = F.test_number[F.fold != k].to_numpy()
    Tt, Tr = per_test(nr, test), per_test(nr, train)
    Tt["fold"] = k; held.append(Tt); hists[k] = pd.DataFrame(r["hist"])
    s = SL[SL.test_number.isin(test)]; fu = FULL[FULL.test_number.isin(test)]
    a, b, d, e = r["abde"]
    rows.append(dict(fold=k, train_tests=len(train), test_tests=len(test), a=a, b=b, d=d, e=e,
                     ln_f_ref=CEN.q(r["abde"])[0], epochs=int(hists[k].epoch.iloc[-1] - hists[k].epoch.iloc[0] + 1),
                     train_MAE_pct=Tr.err_pct.abs().mean(), test_MAE_pct=Tt.err_pct.abs().mean(),
                     test_MAE_ShahLondon_pct=s.err_pct.abs().mean(), test_MAE_learned_all_data_pct=fu.err_pct.abs().mean(),
                     train_local_L1=Tr.local_L1.mean(), test_local_L1=Tt.local_L1.mean(),
                     test_within_10pct=100 * (Tt.err_pct.abs() <= 10).mean(), test_within_20pct=100 * (Tt.err_pct.abs() <= 20).mean(),
                     test_tests_fully_solved=int(Tt.solved_all.sum()), PINN_minutes=hists[k].time.iloc[-1] / 60))
R = pd.DataFrame(rows)
if len(R) == 0:
    raise SystemExit("no finished folds yet")
H = pd.concat(held, ignore_index=True)
summ = {"folds finished": len(R), "held-out tests": len(H),
        "cross-validated MAE [%] (every test predicted by the model that did not see it)": H.err_pct.abs().mean(),
        "fold test MAE mean [%]": R.test_MAE_pct.mean(), "fold test MAE std [%]": R.test_MAE_pct.std(),
        "fold train MAE mean [%]": R.train_MAE_pct.mean(),
        "Shah & London MAE on the same tests [%]": SL[SL.test_number.isin(H.test_number)].err_pct.abs().mean(),
        "learned on all data (T1), MAE on the same tests [%]": FULL[FULL.test_number.isin(H.test_number)].err_pct.abs().mean(),
        "within +-10 % (CV) [%]": 100 * (H.err_pct.abs() <= 10).mean(), "within +-20 % (CV) [%]": 100 * (H.err_pct.abs() <= 20).mean(),
        **{f"{c} mean": R[c].mean() for c in "bde"}, **{f"{c} std": R[c].std() for c in "bde"},
        "ln f_ref mean": R.ln_f_ref.mean(), "ln f_ref std": R.ln_f_ref.std()}
S = pd.DataFrame({"quantity": list(summ), "value": list(summ.values())})
print(R.round(4).to_string()); print(S.to_string())

# ---------------------------------------------------------------- 1x2 parity: Shah & London | cross-validated learned f_i
fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
lim = [0, 1.08 * max(H.h_exp.max(), H.h_model.max(), SL.h_model.max())]
for a_, T, title in [(ax[0], SL[SL.test_number.isin(H.test_number)], "NR with Shah & London $f_i$"),
                     (ax[1], H, f"NR with $f_i$ learned by the inverse PINN\n{K}-fold cross-validation: held-out tests only")]:
    if "fold" in T:
        for k in sorted(T.fold.unique()):
            d = T[T.fold == k]; a_.scatter(d.h_exp, d.h_model, s=14, color=COL[k], alpha=0.75, edgecolor="none", label=f"fold {k + 1} (held out)")
    else:
        a_.scatter(T.h_exp, T.h_model, s=14, color="0.35", alpha=0.75, edgecolor="none")
    x = np.array(lim)
    a_.plot(x, x, "k-", lw=1); a_.plot(x, 1.1 * x, "k--", lw=0.8); a_.plot(x, 0.9 * x, "k--", lw=0.8)
    a_.plot(x, 1.2 * x, "k:", lw=0.8); a_.plot(x, 0.8 * x, "k:", lw=0.8)
    mae = T.err_pct.abs().mean()
    a_.text(0.04, 0.96, f"MAE = {mae:.2f} %\nwithin ±10 %: {100 * (T.err_pct.abs() <= 10).mean():.0f} %\n"
                         f"within ±20 %: {100 * (T.err_pct.abs() <= 20).mean():.0f} %\n{len(T)} ISS tests",
            transform=a_.transAxes, va="top", fontsize=10.5, bbox=dict(facecolor="white", edgecolor="0.6"))
    a_.set_xlim(lim); a_.set_ylim(lim); a_.set_aspect("equal")
    a_.set_xlabel(r"$\bar h_{exp}$  [W m$^{-2}$ K$^{-1}$]"); a_.set_ylabel(r"$\bar h_{model}$  [W m$^{-2}$ K$^{-1}$]"); a_.set_title(title)
ax[1].legend(loc="lower right", fontsize=9)
fig.tight_layout(); savefig(fig, "CV_parity_ShahLondon_vs_crossvalidated")

# ---------------------------------------------------------------- per-fold constants
fig, axs = plt.subplots(1, 5, figsize=(20, 4.2))
full = dict(zip("abde", T_LEARNED)); full["ln_f_ref"] = CEN.q(T_LEARNED)[0]
for i, (c, lab) in enumerate([("ln_f_ref", r"$\ln f_{ref}$ (centred level)"), ("a", "$a$"), ("b", r"$b$ (Re$_c$)"), ("d", r"$d$ (Re$_f$)"), ("e", r"$e$ ($\beta$)")]):
    for _, rw in R.iterrows():
        axs[i].plot(rw.fold + 1, rw[c], "o", ms=10, color=COL[int(rw.fold)])
    axs[i].axhline(full[c], color="k", ls="--", label="learned on all 498 tests")
    if len(R) > 1:
        axs[i].axhspan(R[c].mean() - R[c].std(), R[c].mean() + R[c].std(), color="0.85", zorder=0, label="fold mean ± std")
    if c == "a":
        axs[i].set_yscale("log")
    axs[i].set_xlim(0.5, K + 0.5); axs[i].grid(ls="--", alpha=0.4)
    axs[i].set_title(lab); axs[i].set_xlabel("fold"); axs[i].set_xticks(range(1, K + 1))
axs[0].legend(fontsize=9)
fig.suptitle(f"constants learned on each 80 % training split (mean ± std over folds: b = {R.b.mean():.3f} ± {R.b.std():.3f}, "
             f"d = {R.d.mean():.3f} ± {R.d.std():.3f}, e = {R.e.mean():.3f} ± {R.e.std():.3f})", y=1.03)
fig.tight_layout(); savefig(fig, "CV_constants_per_fold")

# ---------------------------------------------------------------- train vs held-out MAE per fold
fig, ax = plt.subplots(figsize=(8.5, 4.6)); w = 0.2; x = R.fold + 1
ax.bar(x - 1.5 * w, R.test_MAE_ShahLondon_pct, w, color="0.6", label="Shah & London, held-out tests")
ax.bar(x - 0.5 * w, R.train_MAE_pct, w, color="steelblue", label="learned on the fold, training tests")
ax.bar(x + 0.5 * w, R.test_MAE_pct, w, color="crimson", label="learned on the fold, held-out tests")
ax.bar(x + 1.5 * w, R.test_MAE_learned_all_data_pct, w, color="seagreen", label="learned on all tests, same held-out tests")
for xi, v in zip(x, R.test_MAE_pct):
    ax.text(xi + 0.5 * w, v + 0.3, f"{v:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([f"fold {k}" for k in x]); ax.set_ylabel("average-HTC MAE [%]")
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2); ax.grid(axis="y", ls="--", alpha=0.4)
ax.set_title("5-fold cross-validation by test (Newton-Raphson with each fold's learned $f_i$)")
savefig(fig, "CV_train_vs_heldout_MAE")

# ---------------------------------------------------------------- training histories of the folds
fig, axs = plt.subplots(1, 5, figsize=(22, 4.2))
for k, Hk in hists.items():
    ep = Hk.epoch - Hk.epoch.iloc[0] + 1
    axs[0].semilogy(ep, Hk.L_eq, color=COL[k], label=f"fold {k + 1}"); axs[1].plot(ep, Hk.L_data, color=COL[k])
    for i, c in enumerate("bde"):
        axs[2 + i].plot(ep, Hk[c], color=COL[k])
for i, c in enumerate("bde"):
    axs[2 + i].axhline(full[c], color="k", ls="--", lw=1)
for a_, t in zip(axs, ["equation loss $L_{eq}$", "HTC data loss $L_{data}$ (training tests)", "$b$", "$d$", "$e$"]):
    a_.set_title(t); a_.set_xlabel("epoch (Part B)"); a_.grid(ls="--", alpha=0.4)
axs[0].legend(fontsize=9); fig.tight_layout(); savefig(fig, "CV_training_histories")

# ---------------------------------------------------------------- f_i of the fold models over the data
G = groups(load("nr_T1.pkl"), BOOK, KEYS) - CEN.m
q0 = CEN.q(T_LEARNED); lnf0 = q0[0] + G @ q0[1:]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ratios = []
for _, rw in R.iterrows():
    q = CEN.q((rw.a, rw.b, rw.d, rw.e)); rr = np.exp(q[0] + G @ q[1:] - lnf0); ratios.append(rr)
    ax.hist(100 * (rr - 1), bins=80, histtype="step", color=COL[int(rw.fold)], lw=1.4, label=f"fold {int(rw.fold) + 1}", density=True)
allr = 100 * (np.concatenate(ratios) - 1); ax.set_xlim(np.percentile(allr, 0.2) - 1, np.percentile(allr, 99.8) + 1)
ax.set_xlabel(r"$f_i$(fold) / $f_i$(all tests) $-$ 1  [%]  over all 133k data nodes"); ax.set_ylabel("density"); ax.legend(fontsize=9)
ax.grid(ls="--", alpha=0.4); ax.set_title("stability of the learned $f_i$ across the training splits")
savefig(fig, "CV_fi_ratio_to_all_data")
ratio_tab = pd.DataFrame({"fold": R.fold + 1, "median |f_i(fold)/f_i(all) - 1| [%]": [100 * np.median(np.abs(r_ - 1)) for r_ in ratios],
                          "95th pct |f_i(fold)/f_i(all) - 1| [%]": [100 * np.percentile(np.abs(r_ - 1), 95) for r_ in ratios]})

with pd.ExcelWriter(os.path.join(RESULTS, "CV_results.xlsx"), engine="openpyxl") as xw:
    S.to_excel(xw, sheet_name="summary", index=False)
    R.assign(fold=R.fold + 1).to_excel(xw, sheet_name="per_fold", index=False)
    ratio_tab.to_excel(xw, sheet_name="fi_stability", index=False)
    H.assign(fold=H.fold + 1).merge(SL[["test_number", "h_model", "err_pct"]].rename(columns={"h_model": "h_ShahLondon", "err_pct": "err_ShahLondon_pct"}),
                                    on="test_number").to_excel(xw, sheet_name="held_out_tests", index=False)
    F.assign(fold=F.fold + 1).to_excel(xw, sheet_name="folds", index=False)
