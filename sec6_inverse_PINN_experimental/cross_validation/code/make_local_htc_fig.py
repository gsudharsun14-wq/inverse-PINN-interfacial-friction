"""Local heat transfer coefficient vs local quality for G = 73, 121, 194 kg/m2s in one plot: experiment and Newton-Raphson
with Shah & London, the inverse-PINN power law and the PySR formula, for one representative test per G.
Only tests with water flow rate 25 g/s are used. Representative test: the test whose local MAEs with the three closures are
closest (log distance) to the median local MAEs over those tests at that G, i.e. the typical accuracy of each closure there.
Usage: python make_local_htc_fig.py <out_dir> <nr_PySR19.pkl>
Outputs: Fig_local_HTC_vs_x.png (1000 dpi), local_HTC_vs_x.xlsx (selected tests, plotted data, local MAE by G)"""
import os, sys, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import nr_core as N
from common import D
OUT, PYPKL = sys.argv[1], sys.argv[2]
MM = 1 / 25.4
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "font.weight": "bold", "axes.labelweight": "bold",
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif:bold", "mathtext.it": "Liberation Serif:italic:bold", "mathtext.bf": "Liberation Serif:bold",
    "font.size": 8.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "axes.linewidth": .8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": .8, "ytick.major.width": .8,
    "lines.linewidth": 1.5, "legend.frameon": False, "figure.constrained_layout.use": True, "savefig.facecolor": "white"})
B = N.BOOK; A = np.pi / 4 * D ** 2
CA = pd.read_excel("combined_all.xlsx", sheet_name="Sheet1").set_index("Case_ID")            # module inlet quality, water flow rate
R = {"Shah & London": pickle.load(open("cv/nr_ShahLondon.pkl", "rb")),
     "Inverse PINN (power law)": pickle.load(open("res/nr_T1.pkl", "rb")),
     "PySR formula": pickle.load(open(PYPKL, "rb"))}
LS = {"Shah & London": (0, (5, 2.5)), "Inverse PINN (power law)": (0, (6, 1.6, 1.4, 1.6)), "PySR formula": (0, (1.4, 1.1))}
MW = 25.0                                                       # water flow rate of the tests shown [g/s]
ABB = {"Shah & London": "S&L", "Inverse PINN (power law)": "PINN", "PySR formula": "PySR"}
GT = [73, 121, 194]; GC = {73: "#2a78d6", 121: "#eb6834", 194: "#1baf7a"}; MK = {73: "o", 121: "s", 194: "^"}   # colours as in Fig. 2(c)
xin = lambda k: B[k].x.iloc[0]
def local_err(r, k):
    n = r[k]["n"]; return np.abs(r[k]["h"][:n] / B[k].h.to_numpy(float)[:n] - 1)
def avg_err(r, k):
    n = r[k]["n"]; h = r[k]["h"][:n]; he = B[k].h.to_numpy(float)[:n]; ok = np.isfinite(h)
    return abs(h[ok].mean() / he[ok].mean() - 1)
def typical(ks):
    E = pd.DataFrame({c: [100 * np.nanmean(local_err(r, k)) for k in ks] for c, r in R.items()}, index=ks)
    d = np.sqrt((np.log(E / E.median()) ** 2).sum(1)); return d.idxmin(), E.median()
fig, a = plt.subplots(figsize=(140 * MM, 100 * MM))
sel, data, stats, mae_txt = [], [], [], []
for g0 in GT:
    ks_all = [k for k in B if abs(B[k].mtotal.iloc[0] / A - g0) < 3
              and abs(CA.loc[f"ISS_{int(k):04d}", "moduleWaterFlowRate g/s (Mean)"] - MW) < 1]
    for c, r in R.items():
        stats.append(dict(G=g0, closure=c, tests=len(ks_all), avg_HTC_MAE_pct=100 * np.mean([avg_err(r, k) for k in ks_all]),
                          local_MAE_all_tests_pct=100 * np.nanmean(np.concatenate([local_err(r, k) for k in ks_all]))))
    k, med = typical(ks_all)
    x = B[k].x.to_numpy(float); he = B[k].h.to_numpy(float) / 1e3
    a.plot(x, he, color=GC[g0], lw=2.6, ls="-", zorder=2)                                     # local h from the fitted temperature profiles
    d = pd.DataFrame({"G": g0, "test": k, "x": x, "h_exp": he}); e_k = {}
    for c, r in R.items():
        n = r[k]["n"]; h = np.full(len(x), np.nan); h[:n] = r[k]["h"][:n] / 1e3; d[f"h_{ABB[c]}"] = h
        a.plot(x[1:], h[1:], color=GC[g0], ls=LS[c], lw=1.4, zorder=3)            # first (laminar film-initiation) node not drawn
        e_k[ABB[c]] = 100 * np.nanmean(local_err(r, k))
    c0 = CA.loc[f"ISS_{int(k):04d}"]; xin_mod, mw = c0["inlet_quality"], c0["moduleWaterFlowRate g/s (Mean)"]
    data.append(d); sel.append(dict(G=g0, module_inlet_quality=xin_mod, water_flow_g_s=mw, tests=len(ks_all), **{f"median_local_MAE_{ABB[c]}": med[c] for c in R}, test=k, inlet_x=xin(k), outlet_x=x[-1], **{f"local_MAE_{c}": v for c, v in e_k.items()}))
    am = {ABB[c]: 100 * np.mean([avg_err(r, kk) for kk in ks_all]) for c, r in R.items()}
    mae_txt.append(f"{g0} ({len(ks_all)} tests): {am['S&L']:.1f} / {am['PINN']:.1f} / {am['PySR']:.1f}")
a.set_xlim(1.0, 0.1); a.xaxis.set_major_locator(MultipleLocator(0.1)); a.set_ylim(0, 4.0); a.yaxis.set_major_locator(MultipleLocator(0.5))
a.set_xlabel("Local quality, $x$ [–]"); a.set_ylabel(r"Local $h$ [kW m$^{-2}$ K$^{-1}$]")
hG = [Patch(facecolor=GC[g], edgecolor="none", label=f"$G$ = {g} kg m$^{{-2}}$ s$^{{-1}}$, $x_{{\\mathrm{{in}}}}$ = {s['module_inlet_quality']:.2f}") for g, s in zip(GT, sel)]
hC = [Line2D([], [], color="k", lw=2.6, label="Experiment")] + \
     [Line2D([], [], color="k", ls=LS[c], lw=1.4, label=c) for c in R]
l1 = a.legend(handles=hG, loc="upper right", handlelength=1.0, handleheight=1.0); a.add_artist(l1)
a.legend(handles=hC, loc="upper right", bbox_to_anchor=(1.0, 0.80), handlelength=2.6)
a.text(.03, .04, "Average-HTC MAE [%]\n$G$:  S&L / PINN / PySR\n" + "\n".join(mae_txt), transform=a.transAxes, ha="left", va="bottom",
       fontsize=8, linespacing=1.25)
fig.savefig(os.path.join(OUT, "Fig_local_HTC_vs_x.png"), dpi=1000); plt.close(fig)
SEL, ST = pd.DataFrame(sel), pd.DataFrame(stats)
print(SEL.round(3).to_string(index=False))
with pd.ExcelWriter(os.path.join(OUT, "local_HTC_vs_x.xlsx")) as w:
    SEL.to_excel(w, sheet_name="selected_tests", index=False); ST.to_excel(w, sheet_name="local_MAE_by_G", index=False)
    pd.concat(data).to_excel(w, sheet_name="plotted_h_kW_m2K", index=False)
