# -*- coding: utf-8 -*-
"""EPSR 投稿用图 1–5 → results/figures/。先运行 fig_data.py 等生成 results/analysis/*.csv。

尺寸按 Elsevier 版心：单栏 90 mm，双栏 190 mm。输出矢量 PDF（投稿）与 600 dpi PNG（嵌入 Word）。
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig_data import EXP, LAM, OUT as DATA

HERE = Path(__file__).resolve().parent
FIG = DATA.parent / "figures"
PCT = rf"{LAM:.0%}".replace("%", r"\%")
FIG.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
E_ABS_S = 68.759  # E|s| over the GD-Spot test period (CNY/MWh), exp1_meta.json

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def panel(ax, letter):
    ax.text(-0.16, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=600)
    plt.close(fig)


def u_table(eps, lam, ug, tg):
    L = 1 + eps
    A = np.minimum(ug[:, None], (1 + lam) * L[None, :]).mean(1)
    Bv = np.maximum(ug[:, None], (1 - lam) * L[None, :]).mean(1)
    return ug[(tg[:, None] * A[None, :] - (1 - tg)[:, None] * Bv[None, :]).argmax(1)]


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 62 * MM), gridspec_kw={"wspace": 0.32})
    ax = axs[0]
    lam = LAM
    w = 3 * lam
    u = np.linspace(1 - w, 1 + w, 601)
    ax.axvspan(1 + lam, 1 + w, color=OI["verm"], alpha=0.08, lw=0)
    ax.axvspan(1 - w, 1 - lam, color=OI["blue"], alpha=0.08, lw=0)
    ax.plot(u, u, color=OI["verm"], ls=":", lw=1)
    ax.plot(u, np.minimum(u, 1 + lam), color=OI["verm"], label=r"$s>0$: gain $s\cdot\min\{q,(1+\lambda_0)L\}$")
    ax.plot(u, -u, color=OI["blue"], ls=":", lw=1)
    ax.plot(u, -np.maximum(u, 1 - lam), color=OI["blue"], label=r"$s<0$: gain $s\cdot\max\{q,(1-\lambda_0)L\}$")
    ax.plot([], [], color=OI["grey"], ls=":", lw=1, label="Without recovery (gain $s\\cdot q$)")
    ax.axvline(1, color=OI["grey"], lw=0.5)
    ax.set_xlabel(r"Bid relative to realised load, $q/L$")
    ax.set_ylabel(r"Spread gain per unit load, $G/(|s|L)$")
    ax.set_xlim(1 - w, 1 + w)
    ax.set_ylim(-1 - w - 0.1, 1 + w + 0.1)
    ax.text(1 + 2 * lam, 0.6, "recovered\nif $s>0$", ha="center", color=OI["verm"], fontsize=6.5)
    ax.text(1 - 2 * lam, -1.35, "recovered\nif $s<0$", ha="center", color=OI["blue"], fontsize=6.5)
    ax.legend(loc="center", handlelength=1.8)
    panel(ax, "a")

    ax = axs[1]
    rng = np.random.default_rng(1)
    eps = rng.normal(0, 0.08, 6000)
    ug, tg = np.linspace(0.5, 1.5, 1001), np.linspace(0, 1, 401)
    cols = [OI["black"], OI["sky"], OI["blue"], OI["orange"], OI["verm"]]
    for lam, c in zip((0.0, 0.02, 0.05, 0.10, 0.20), cols):
        ax.plot(tg, u_table(eps, lam, ug, tg), color=c, label=rf"$\lambda_0={lam:.0%}$".replace("%", r"\%"))
    ax.axhline(1, color=OI["grey"], lw=0.5)
    ax.axvline(0.5, color=OI["grey"], lw=0.5)
    ax.set_xlabel(r"Spread-sign weight, $\tau=\mathrm{E}[s^+]/\mathrm{E}|s|$")
    ax.set_ylabel(r"Optimal bid ratio, $u^*=q^*/\hat L$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, 1.5)
    ax.legend(loc="upper left", ncol=1)
    panel(ax, "b")
    save(fig, "Figure_1")


def fig2():
    d = pd.read_csv(DATA / "fig2_decomposition_lambda.csv")
    rg = pd.read_csv(DATA / "fig2_range.csv")
    fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 62 * MM), gridspec_kw={"wspace": 0.38})
    style = {"LOAD_ONLY": (OI["black"], "-", "o", r"$C_\mathrm{LOAD}$: load only"),
             "EWM14": (OI["orange"], "-", "s", r"$C_\mathrm{FEAS}$: EWM-14d rule"),
             "LOAD_ORACLE": (OI["green"], "--", "^", r"$C_\mathrm{LORC}$: perfect load"),
             "SIGN_ORACLE": (OI["blue"], "--", "D", r"$C_\mathrm{SIGN}$: known sign")}
    for ax, key, title, letter in ((axs[0], "EWELD260", "Real loads, EWELD (260-week shift)", "a"),
                                    (axs[1], "GD2024_ALL14", "Real loads, Guangdong 2024 (concurrent)", "b")):
        t = d[d.data == key]
        for m, (c, ls, mk, lab) in style.items():
            x = t[t.model == m].sort_values("lam")
            ax.plot(100 * x.lam, x.cost, color=c, ls=ls, marker=mk, label=lab, ms=2.8)
        ax.set_xlabel(r"Allowed deviation ratio, $\lambda_0$ (%)")
        ax.set_ylabel("Excess cost (CNY/MWh)")
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_xlim(-1, 31)
        ax.set_ylim(bottom=0)
        ax.axvline(100 * LAM, color=OI["grey"], lw=0.5, ls=":")
        panel(ax, letter)
    axs[0].legend(loc="upper left", handlelength=2.2)

    ax = axs[2]
    t = rg[np.isclose(rg.lam, LAM)]
    order = [("EWELD208", "EWELD\n208-wk"), ("EWELD260", "EWELD\n260-wk"), ("GD2024_ALL14", "GD 2024\nconcurrent")]
    ranges = [0.1, 0.2, 0.5]
    shades = [OI["sky"], OI["blue"], "#003f66"]
    w = 0.26
    for i, (key, _) in enumerate(order):
        for j, r in enumerate(ranges):
            row = t[(t.dataset == key) & np.isclose(t.range, r)].iloc[0]
            x = i + (j - 1) * w
            ax.bar(x, row.V_max, w * 0.92, color="white", edgecolor=shades[j], lw=0.8)
            ax.bar(x, row.V_feas, w * 0.92, color=shades[j], lw=0)
            ax.text(x, row.V_max + 0.12, f"{row.capture:.0%}", ha="center", fontsize=5.8)
    ax.set_xticks(range(len(order)), [lab for _, lab in order])
    ax.set_ylabel("Value of spread information (CNY/MWh)")
    ax.set_ylim(0, 1.45 * t.V_max.max())
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=shades[j], label=rf"$r=\pm{int(100 * r)}\%$") for j, r in enumerate(ranges)]
    hs += [Patch(facecolor="white", edgecolor="k", lw=0.8, label="Potential (outline)"),
           Patch(facecolor="grey", label="Realised (filled)")]
    ax.legend(handles=hs, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)
    ax.set_title(rf"Bid range $r$ ($\lambda_0={PCT}$); labels: capture rate", loc="left", fontsize=7)
    panel(ax, "c")
    save(fig, "Figure_2")


def fig3():
    d = pd.read_csv(DATA / "fig3_accuracy_value.csv", index_col=0)
    s1 = pd.read_csv(EXP / "exp1_stats.csv", index_col=0)
    d["grp"] = np.where(d.index.isin(s1.index), "raw", "post")
    from scipy.stats import spearmanr
    fig = plt.figure(figsize=(190 * MM, 58 * MM))
    gl = fig.add_gridspec(1, 3, left=0.065, right=0.70, wspace=0.10, bottom=0.2, top=0.92)
    axs = [fig.add_subplot(gl[0])]
    axs += [fig.add_subplot(gl[k], sharey=axs[0]) for k in (1, 2)]
    for ax in axs[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    metrics = [("wbrier", r"$|s|$-weighted Brier score"), ("auc", "AUC of spread sign"),
               ("wacc", r"$|s|$-weighted dir. accuracy")]
    for k, (ax, (m, lab)) in enumerate(zip(axs, metrics)):
        for g, c, mk, name in (("raw", OI["grey"], "o", "Feature/model variants (Exp. 1)"),
                               ("post", OI["blue"], "s", "Selection/calibration/shrinkage (Exp. 1b)")):
            x = d[d.grp == g]
            ax.scatter(x[m], x.saving, s=8, color=c, marker=mk, alpha=0.75, lw=0, label=name)
        for name in ("EWM14", "RECENT28", "CLIM"):
            ax.scatter(d.loc[name, m], d.loc[name, "saving"], s=22, facecolor="none", edgecolor=OI["verm"], lw=0.9)
        txt = []
        for g, name in (("raw", "Exp. 1"), ("post", "Exp. 1b")):
            x = d[d.grp == g]
            r = spearmanr(x[m], x.saving)
            star = "" if r.pvalue < 0.05 else " (n.s.)"
            txt.append(rf"{name}: $\rho$ = {r.statistic:+.2f}{star}")
        ax.text(0.03, 0.04 if m == "wbrier" else 0.97, "\n".join(txt), transform=ax.transAxes,
                ha="left", va="bottom" if m == "wbrier" else "top", fontsize=6.2)
        ax.axhline(0, color=OI["grey"], lw=0.5)
        ax.set_xlabel(lab)
        panel(ax, "abc"[k])
    axs[0].set_ylabel(r"Saving vs. $C_\mathrm{LOAD}$ (CNY/MWh)")
    axs[0].invert_xaxis()
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.38, -0.085), ncol=2, handletextpad=0.2)
    e = d.loc["EWM14"]
    axs[2].annotate("EWM-14d", (e.wacc, e.saving), xytext=(-30, 8), textcoords="offset points", fontsize=6.3,
                    color=OI["verm"], arrowprops=dict(arrowstyle="-", color=OI["verm"], lw=0.5))
    c = d.loc["CLIM"]
    axs[2].annotate("Climatology", (c.wacc, c.saving), xytext=(4, -13), textcoords="offset points", fontsize=6.3,
                    color=OI["verm"], arrowprops=dict(arrowstyle="-", color=OI["verm"], lw=0.5))

    # (d) rank correlation of each measure with the saving, synthetic and real load
    ax = fig.add_axes([0.785, 0.2, 0.21, 0.72])
    sp = pd.read_csv(DATA / "exp10_spearman.csv")
    order = [("wbrier", "Brier\n(rev.)"), ("auc", "AUC"), ("acc", "Dir.\nacc."), ("wacc", "Weighted\ndir. acc.")]
    loads = [("SYN", OI["grey"], "Synthetic"), ("EW260", OI["blue"], "EWELD-260"), ("EW208", OI["orange"], "EWELD-208")]
    for i, (m, _) in enumerate(order):
        for j, (ld, col, _) in enumerate(loads):
            for g, mk, dx in (("exp1", "o", -0.07), ("exp1b", "s", 0.07)):
                r = sp[(sp.group == g) & (sp.data == ld) & (sp.metric == m)].iloc[0]
                y = -r.rho if m == "wbrier" else r.rho
                ax.scatter(i + (j - 1) * 0.24 + dx, y, s=13, marker=mk, lw=0.7, edgecolor=col,
                           facecolor=col if r.p < 0.05 else "none")
    ax.set_xticks(range(len(order)), [lab for _, lab in order], fontsize=6.3)
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(r"Rank correlation with saving, $\rho$")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=col, ms=3.5, label=lab) for _, col, lab in loads]
    hs += [Line2D([], [], marker="o", ls="", color="k", ms=3.5, label="Exp. 1"),
           Line2D([], [], marker="s", ls="", color="k", ms=3.5, label="Exp. 1b")]
    ax.legend(handles=hs, loc="upper center", ncol=2, fontsize=5.8, handletextpad=0.1, labelspacing=0.25,
              columnspacing=0.6, borderaxespad=0.1)
    ax.text(-0.3, 1.04, "(d)", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")
    save(fig, "Figure_3")


def fig4():
    d = pd.read_csv(DATA / "fig4_counterfactual.csv", index_col=0).dropna()
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), gridspec_kw={"wspace": 0.22, "width_ratios": [1, 1.2]})
    ax = axs[0]
    w = np.linspace(0.44, 0.70, 50)
    k = int(round(100 * LAM))
    cur, cf = d[f"cur{k}"], d[f"cf{k}"]
    ax.plot(w, LAM * E_ABS_S * (2 * w - 1), color=OI["blue"], lw=0.8,
            label=r"Proposition 3: $c\,\mathrm{E}|s|\,(2\,\mathrm{wacc}-1)$")
    ax.scatter(d.wacc, cf, s=10, marker="s", color=OI["blue"], lw=0,
               label=rf"No recovery, hourly cap $c=\pm{PCT}$")
    ax.scatter(d.wacc, cur, s=10, marker="o", facecolor="none", edgecolor=OI["verm"], lw=0.7,
               label=rf"Current rule, $\lambda_0={PCT}$")
    for name, lbl in (("EWM14", "EWM-14d"), ("CLIM", "Climatology")):
        ax.plot([d.wacc[name]] * 2, [cur[name], cf[name]], color=OI["grey"], lw=0.6)
        ax.annotate(lbl, (d.wacc[name], cf[name]), xytext=(7, -11) if name == "EWM14" else (4, 6), textcoords="offset points",
                    fontsize=6.3)
    ax.axhline(0, color=OI["grey"], lw=0.5)
    ax.set_xlabel(r"$|s|$-weighted directional accuracy (wacc)")
    ax.set_ylabel(r"Saving vs. load-only bid (CNY/MWh)")
    ax.set_title("Synthetic load, 51 forecast variants", loc="left", fontsize=7)
    ax.legend(loc="upper left")
    panel(ax, "a")

    ax = axs[1]
    r = pd.read_csv(DATA / "cf_real.csv")
    r = r[(r.model == "EWM14") & np.isclose(r.level, LAM)].set_index("data")
    order = [("EW208-25M", "EWELD-208\n25 months"), ("EW208", "EWELD-208\n11 months"), ("EW260", "EWELD-260\n11 months"),
             ("GD-ALL14", "GD 2024\nsum"), ("GD-EQ14", "GD 2024\nequal")]
    kinds = [("cur", OI["verm"], rf"Current rule, $\lambda_0={PCT}$"), ("cf", OI["blue"], rf"No recovery, hourly cap $\pm{PCT}$"),
             ("cfd", OI["sky"], "No recovery, hourly and daily cap")]
    bw = 0.26
    for j, (k, col, lab) in enumerate(kinds):
        x = np.arange(len(order)) + (j - 1) * bw
        y = np.array([r.loc[o, k] for o, _ in order])
        lo = y - np.array([r.loc[o, f"{k}_lo"] for o, _ in order])
        hi = np.array([r.loc[o, f"{k}_hi"] for o, _ in order]) - y
        ax.bar(x, y, bw * 0.9, color=col, lw=0, label=lab)
        ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5, capthick=0.6)
    ax.set_xticks(range(len(order)), [lab for _, lab in order], fontsize=6.5)
    ax.set_ylabel("EWM-14d saving (CNY/MWh)")
    ax.set_ylim(0, 1.35 * max(r.loc[o, f"{k}_hi"] for o, _ in order for k, _, _ in kinds))
    ax.set_title("Real load, EWM-14d", loc="left", fontsize=7)
    ax.legend(loc="upper left")
    panel(ax, "b")
    save(fig, "Figure_4")


def fig5():
    a = pd.read_csv(DATA / "fig5_pairing.csv")
    fig, ax = plt.subplots(figsize=(90 * MM, 62 * MM))
    order = [("SYNC", "Concurrent"), ("D-28", "Load 28 d\nearlier"), ("D+28", "Load 28 d\nlater"),
             ("Y+1", "Load 1 yr\nlater")]
    for k, (p, c, mk) in enumerate((("ALL14", OI["black"], "o"), ("EQ14", OI["orange"], "s"))):
        t = a[a.portfolio == p].set_index("pairing")
        x = np.arange(len(order)) + (k - 0.5) * 0.22
        y = [t.loc[o, "saving"] for o, _ in order]
        lo = [t.loc[o, "saving"] - t.loc[o, "lo"] for o, _ in order]
        hi = [t.loc[o, "hi"] - t.loc[o, "saving"] for o, _ in order]
        ax.errorbar(x, y, yerr=[lo, hi], fmt=mk, color=c, ms=3.5, capsize=2, lw=0.8,
                    label={"ALL14": "Sum of 14 users", "EQ14": "Equal-weight 14 users"}[p])
    ax.set_xticks(range(len(order)), [lab for _, lab in order])
    ax.axhline(0, color=OI["grey"], lw=0.5)
    ax.set_ylabel("EWM-14d saving (CNY/MWh)")
    ax.set_ylim(min(0, a.lo.min()) - 0.3, 1.15 * a.hi.max())
    ax.legend(loc="upper right")
    save(fig, "Figure_5")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
    print(sorted(p.name for p in FIG.iterdir()))
