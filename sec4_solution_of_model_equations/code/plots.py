"""Figure style and the two figure types used in this folder (HTC parity, training history)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.linewidth": 1.2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 5, "ytick.major.size": 5, "legend.fancybox": False, "legend.edgecolor": "black",
    "figure.dpi": 110, "savefig.dpi": 600, "savefig.facecolor": "white"})
INK = "#222222"
LO, HI = 0.2, 2.6
TICKS = [0.2, 0.3, 0.4, 0.6, 0.8, 1, 1.2, 1.6, 2]


def parity_panel(ax, h_exp, h_mod, title, n_nodes=None):
    """average HTC per test, model vs measured [kW m-2 K-1], log axes, +-30 % band, MAE box"""
    h_exp, h_mod = np.asarray(h_exp) / 1e3, np.asarray(h_mod) / 1e3
    err = 100 * np.abs(h_mod / h_exp - 1)
    xx = np.array([LO, HI])
    ax.plot(xx, xx, "-", color=INK, lw=1.3)
    for f in (1.3, 0.7):
        ax.plot(xx, f * xx, ":", color=INK, lw=1.0)
    ax.text(0.86 * HI / 1.3, HI * 0.93, "+30%", fontsize=9, ha="right", va="top")
    ax.text(HI * 0.93, 0.7 * HI * 0.93, "−30%", fontsize=9, ha="right", va="top")
    ax.plot(h_exp, h_mod, "+", color=INK, ms=6, mew=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(LO, HI); ax.set_ylim(LO, HI)
    ax.set_xticks(TICKS); ax.set_yticks(TICKS)
    ax.set_xticklabels([f"{t:g}" for t in TICKS]); ax.set_yticklabels([f"{t:g}" for t in TICKS])
    ax.minorticks_off()
    ax.set_xlabel(r"$\bar{h}_{tp}$ (exp)  [kW m$^{-2}$ K$^{-1}$]")
    ax.set_ylabel(r"$\bar{h}_{tp}$ (model)  [kW m$^{-2}$ K$^{-1}$]")
    ax.set_title(title, fontsize=11)
    txt = f"MAE = {err.mean():.2f}%\nwithin ±30%: {100 * (err <= 30).mean():.1f}%\n{len(err)} tests"
    if n_nodes is not None:
        txt += f"\n{n_nodes:,} nodes"
    ax.text(0.95, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
    ax.set_aspect("equal")
    return err.mean()


def parity_figure(panels, path, suptitle=None):
    """panels = [(h_exp, h_model, title, n_nodes), ...] side by side"""
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.4))
    axs = np.atleast_1d(axs)
    maes = [parity_panel(ax, *pn) for ax, pn in zip(axs, panels)]
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight"); fig.savefig(str(path).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    return maes


def history_figure(H, path, title):
    """training history of Part B: (a) equation loss, (b) HTC data loss and average-HTC MAE, (c) |w3| of the f_i network"""
    ep = np.array([h["epoch"] for h in H]) - H[0]["epoch"] + 1
    LR = np.vstack([h["L_R"] for h in H]); Leq = np.array([h["L_eq"] for h in H])
    Ld = np.array([h["L_data"] for h in H]); mae = np.array([h["MAE"]["ISS"] for h in H])
    w3 = np.array([np.linalg.norm(h["p"][-h.get("width", 8):]) for h in H])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axs[0]
    for j, lab in enumerate([r"$R_1$: Eq. 16, film mass balance ($dP/dz$)", r"$R_2$: Eq. 15, interfacial velocity $u_i$",
                             r"$R_3$: Eq. 19, vapor-core momentum", r"$R_4$: Eq. 20, Wallis with network $f_i$"]):
        ax.semilogy(ep, LR[:, j], lw=1.0, label=lab)
    ax.semilogy(ep, Leq, "k-", lw=1.8, label=r"equation loss $L_{eq}$")
    ax.set_xlabel("epoch (Part B)"); ax.set_ylabel("mean squared normalised residual")
    ax.set_title("(a) physics (equation) loss", fontsize=11); ax.legend(fontsize=7.5, loc="best")
    ax = axs[1]
    ax.plot(ep, Ld, "-", color="#7b1fa2", lw=1.8, label=r"$L_{data}$ = test-averaged mean $|h_{PINN}/h_{exp}-1|$")
    ax.set_xlabel("epoch (Part B)"); ax.set_ylabel(r"HTC data loss $L_{data}$")
    ax2 = ax.twinx(); ax2.plot(ep, mae, "--", color="#1565c0", lw=1.4, label="average-HTC MAE of the PINN [%]")
    ax2.set_ylabel("average-HTC MAE [%]"); ax2.ticklabel_format(useOffset=False, axis="y"); ax.ticklabel_format(useOffset=False, axis="y")
    ax.set_title("(b) HTC data loss and average-HTC MAE", fontsize=11)
    l1, n1 = ax.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, n1 + n2, fontsize=8, loc="upper right")
    ax.text(0.97, 0.50, f"last epoch:\n$L_{{data}}$ = {Ld[-1]:.4f}\nMAE = {mae[-1]:.2f} %", transform=ax.transAxes, ha="right",
            fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8))
    ax = axs[2]
    tot = np.array([h["loss"] + h.get("ridge", 0.0) for h in H])
    ax.semilogy(ep, tot, "k-", lw=1.6, label=r"total loss $W L_{eq} + L_{data}$ + ridge")
    ax.semilogy(ep, [h.get("ridge", np.nan) for h in H], "-", color="#ef6c00", lw=1.2, label=r"ridge on the $f_i$ network")
    ax.set_xlabel("epoch (Part B)"); ax.set_ylabel("loss")
    ax3 = ax.twinx(); ax3.plot(ep, w3, ":", color="#2e7d32", lw=1.5, label=r"$|w_3|$ (size of the network correction)")
    ax3.set_ylabel(r"$|w_3|$"); ax3.ticklabel_format(useOffset=False, axis="y")
    l1, n1 = ax.get_legend_handles_labels(); l2, n2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, n1 + n2, fontsize=8, loc="best")
    ax.set_title("(c) total loss and size of the network correction", fontsize=11)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path); fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)
