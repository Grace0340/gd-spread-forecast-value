# -*- coding: utf-8 -*-
"""补充材料表 S1–S10 → results/tables/supp_s*.tex。

S1：EWM 半衰期敏感性（实验 5，results/experiments/exp5_halflife.csv）；
S2：Diebold–Mariano 检验与留一月（dm_tests.py 输出）；
S3：真实负荷下的反事实（cf_real.py 输出）与虚拟负荷对照（fig4_counterfactual.csv）。
"""
from pathlib import Path

import pandas as pd

import fig_data as F

HERE = Path(__file__).resolve().parent
DATA = F.OUT
EXP = F.EXP
TAB = HERE.parent / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

COLS5 = ["Synthetic", "EWELD260", "EWELD208", "GD2024_ALL14", "GD2024_EQ14"]
HEAD5 = "& Synthetic & EWELD-260 & EWELD-208 & GD-2024 sum & GD-2024 equal \\\\"
NAMES = {"CLIM": "Climatology", "HOUR": "Hourly climatology", "RECENT28": "Recent-28d", "RECENT56": "Recent-56d",
         "EWM14": "EWM-14d", "LGB_PM": "LightGBM, $\\pm$ spread regression", "LGB_WCLS": "LightGBM, weighted classifier",
         "MLP_WCLS": "MLP, weighted classifier", "SEL_DEC": "Selected by settlement cost",
         "SEL_BRIER": "Selected by weighted Brier", "SEL_AUC": "Selected by AUC",
         "ENS_R28_SELDEC": "Ensemble: Recent-28d + selected"}


def num(x, d=2):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def pct(x):
    return f"{x * 100:+.0f}\\%".replace("+", "$+$").replace("-", "$-$")


def ci(v, lo, hi):
    return f"{num(v)} [{num(lo)}, {num(hi)}]"


def s1():
    t = pd.read_csv(EXP / "exp5_halflife.csv")
    t["data"] = t.data.map({"SYN": "Synthetic", "EW260": "EWELD260", "EW208": "EWELD208",
                            "GD-ALL14": "GD2024_ALL14", "GD-EQ14": "GD2024_EQ14"})
    order = [("RECENT28", "Recent-28d"), ("RECENT56", "Recent-56d")] + [(f"EWM{h}", f"EWM-{h}d") for h in (7, 10, 14, 21, 28)]
    lines = ["\\begin{tabular}{lccccc}", "\\hline", "Rule " + HEAD5, "\\hline"]
    for m, name in order:
        r = t[t.model == m].set_index("data")
        lines.append(name + " & " + " & ".join(ci(*r.loc[c, ["saving", "lo", "hi"]]) for c in COLS5) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def s2():
    d = pd.read_csv(DATA / "dm_tests.csv")
    lo = pd.read_csv(DATA / "lomo.csv")
    lines = ["\\begin{tabular}{lccccc}", "\\hline", "Spread forecast " + HEAD5, "\\hline",
             "\\multicolumn{6}{@{}l}{\\textit{(a) Saving relative to the load-only bid: $p$ (Holm-adjusted $p$)}} \\\\"]
    for test, models in (("vs_load_only", list(NAMES)), ("ewm_vs", [m for m in NAMES if m != "EWM14"])):
        if test == "ewm_vs":
            lines.append("\\multicolumn{6}{@{}l}{\\textit{(b) EWM-14d minus the forecast: difference, $p$ (Holm-adjusted $p$)}} \\\\")
        for m in models:
            r = d[(d.test == test) & (d.model == m)].set_index("data")
            cells = []
            for c in COLS5:
                if c not in r.index:
                    cells.append("--")
                    continue
                x = r.loc[c]
                txt = f"{pfmt(x.p)} ({pfmt(x.p_holm)})"
                cells.append(f"{num(x['diff'])}, {txt}" if test == "ewm_vs" else txt)
            lines.append("\\quad " + NAMES[m] + " & " + " & ".join(cells) + " \\\\")
    g = lo.groupby("data")
    lines.append("\\multicolumn{6}{@{}l}{\\textit{(c) Leave one test month out: range over the omitted month}} \\\\")
    lines.append("\\quad EWM-14d saving & " + " & ".join(
        f"{num(g.get_group(c).ewm_saving.min())}--{num(g.get_group(c).ewm_saving.max())}" for c in COLS5) + " \\\\")
    lines.append("\\quad EWM-14d minus Recent-28d & " + " & ".join(
        f"{num(g.get_group(c).ewm_minus_r28.min())} to {num(g.get_group(c).ewm_minus_r28.max())}" for c in COLS5) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s3():
    r = pd.read_csv(DATA / "cf_real.csv")
    syn = pd.read_csv(DATA / "fig4_counterfactual.csv", index_col=0)
    names = {"EW208-25M": "EWELD-208, 25 months", "EW208": "EWELD-208", "EW260": "EWELD-260",
             "GD-ALL14": "GD-2024 sum", "GD-EQ14": "GD-2024 equal"}
    lines = ["\\begin{tabular}{llccccc}", "\\hline",
             "Data & $\\lambda_0=c$ & Current rule & Hourly cap & Hourly cap $-$ current & Hourly and daily cap & "
             "Daily cap $-$ current \\\\", "\\hline"]
    for m, mname in (("EWM14", "EWM-14d"), ("RECENT28", "Recent-28d")):
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{mname}}}}} \\\\")
        for lev in (0.1, 0.2):
            k = int(lev * 100)
            cur, cf = syn.loc[m, f"cur{k}"], syn.loc[m, f"cf{k}"]
            lines.append(f"\\quad Synthetic & {k}\\% & {num(cur)} & {num(cf)} & {num(cf - cur)} & -- & -- \\\\")
        for data, dn in names.items():
            for lev in (0.1, 0.2):
                x = r[(r.data == data) & (r.level == lev) & (r.model == m)].iloc[0]
                lines.append(f"\\quad {dn} & {int(lev * 100)}\\% & {ci(x.cur, x.cur_lo, x.cur_hi)} & "
                             f"{ci(x.cf, x.cf_lo, x.cf_hi)} & {ci(x['diff'], x.diff_lo, x.diff_hi)} & "
                             f"{ci(x.cfd, x.cfd_lo, x.cfd_hi)} & {ci(x.diffd, x.diffd_lo, x.diffd_hi)} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s4():
    t = pd.read_csv(DATA / "exp7_table.csv")
    cols = [(208, "full"), (208, "2024-05..2025-06"), (208, "2025-07..2026-05"), (200, "full"), (216, "full")]
    rows = [("CLIM", "Climatology"), ("HOUR", "Hourly climatology"), ("RECENT28", "Recent-28d"), ("RECENT56", "Recent-56d"),
            ("EWM7", "EWM-7d"), ("EWM14", "EWM-14d"), ("EWM28", "EWM-28d"), ("SIGN_ORACLE", "Known spread sign"),
            ("LOAD_ORACLE", "Perfect load forecast")]
    lines = ["\\begin{tabular}{lccccc}", "\\hline",
             " & \\multicolumn{3}{c}{208-week shift} & 200-week shift & 216-week shift \\\\",
             "Spread forecast & May 2024--May 2026 & May 2024--Jun 2025 & Jul 2025--May 2026 & May 2024--May 2026 & "
             "May 2024--May 2026 \\\\", "\\hline"]
    get = lambda w, per, m: t[(t.weeks == w) & (t.period == per) & (t.model == m)].iloc[0]
    for m, name in rows:
        lines.append(name + " & " + " & ".join(ci(*get(w, per, m)[["saving", "lo", "hi"]]) for w, per in cols) + " \\\\")
    lines.append("\\hline")
    lines.append("Load-only excess cost & " + " & ".join(num(get(w, per, "LOAD_ONLY_COST").saving) for w, per in cols) + " \\\\")
    e = pd.read_csv(DATA / "exp7_extra.csv").set_index(["weeks", "period"])
    lines.append("Normal days & " + " & ".join(str(int(e.loc[c, "days"])) for c in cols) + " \\\\")
    lines.append("Months with positive EWM-14d saving & " + " & ".join(
        f"{int(e.loc[c, 'months_pos'])} of {int(e.loc[c, 'months'])}" for c in cols) + " \\\\")
    lines.append("Diebold--Mariano $p$, EWM-14d vs load only & " + " & ".join(pfmt(e.loc[c, "p_ewm"]) for c in cols) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s4.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s5():
    t = pd.read_csv(DATA / "exp8_table.csv")
    t = t[t.kind == "saving"].set_index(["model", "data"])
    st = pd.read_csv(DATA / "exp8_stats.csv").set_index("model")
    lines = ["\\begin{tabular}{llcccc}", "\\hline",
             "Spread forecast & Retraining & wacc & Synthetic & EWELD-260 & EWELD-208 \\\\", "\\hline"]
    cell = lambda m: " & ".join(ci(*t.loc[(m, d), ["saving", "lo", "hi"]]) for d in ("SYN", "EW260", "EW208"))
    for m in ("LGB_PM", "LGB_WCLS", "MLP_WCLS"):
        for pre, freq in (("M", "Monthly"), ("W", "Weekly"), ("D", "Daily")):
            k = f"{pre}_{m}"
            lines.append(f"{NAMES[m] if pre == 'M' else ''} & {freq} & {st.wacc[k]:.3f} & {cell(k)} \\\\")
    lines.append("\\hline")
    for m in ("RECENT28", "EWM14"):
        lines.append(f"{NAMES[m]} & Daily update & {st.wacc[m]:.3f} & {cell(m)} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s5.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s6():
    t = pd.read_csv(DATA / "exp10_spearman.csv").set_index(["group", "data", "metric"])
    lines = ["\\begin{tabular}{lcccccc}", "\\hline",
             " & \\multicolumn{3}{c}{Exp.~1 variants ($n=36$)} & \\multicolumn{3}{c}{Exp.~1b variants ($n=49$)} \\\\",
             "Accuracy measure & Synthetic & EWELD-260 & EWELD-208 & Synthetic & EWELD-260 & EWELD-208 \\\\", "\\hline"]
    for k, name in (("wacc", "$|s|$-weighted directional accuracy"), ("acc", "Directional accuracy"),
                    ("auc", "AUC of the spread sign"), ("wbrier", "$|s|$-weighted Brier score")):
        cells = []
        for g in ("exp1", "exp1b"):
            for d in ("SYN", "EW260", "EW208"):
                x = t.loc[(g, d, k)]
                cells.append(num(x.rho) + ("" if x.p < 0.05 else " (n.s.)"))
        lines.append(name + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s6.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s7():
    t = pd.read_csv(DATA / "risk.csv").set_index("data")
    names = {"Synthetic": "Synthetic", "EWELD260": "EWELD-260", "EWELD208": "EWELD-208", "GD2024_ALL14": "GD-2024 sum",
             "GD2024_EQ14": "GD-2024 equal", "EWELD208_25M": "EWELD-208, 25 months"}
    lines = ["\\begin{tabular}{lccccccccc}", "\\hline",
             " & & & \\multicolumn{3}{c}{EWM-14d saving} & \\multicolumn{2}{c}{S.d.\\ of daily cost} & "
             "\\multicolumn{2}{c}{Worst 5\\% of days} \\\\",
             "Data & Days & Days $>0$ & Months $>0$ & Worst month & Best month & Load only & EWM-14d & Load only & EWM-14d \\\\",
             "\\hline"]
    for k, name in names.items():
        x = t.loc[k]
        tail = ["--"] * 4 if k == "Synthetic" else [num(x.sd_LOAD_ONLY, 1), num(x.sd_EWM14, 1), num(x.es95_LOAD_ONLY, 1),
                                                    num(x.es95_EWM14, 1)]
        lines.append(f"{name} & {int(x.days)} & {x.days_pos * 100:.0f}\\% & {int(x.months_pos)} of {int(x.months)} & "
                     f"{num(x.worst_month)} & {num(x.best_month)} & " + " & ".join(tail) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s7.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


DATA6 = {"SYN": "Synthetic", "EW260": "EWELD-260", "EW208": "EWELD-208", "GD-ALL14": "GD-2024 sum",
         "GD-EQ14": "GD-2024 equal", "EW208-25M": "\\makecell{EWELD-208,\\\\25 months}"}


def s8():
    """价格可得滞后敏感性（实验 11）。"""
    t = pd.read_csv(DATA / "exp11_table.csv").set_index(["kind", "rule", "lag", "data"])
    lines = ["\\begin{tabular}{lcccccc}", "\\hline", "Rule and minimum lag & " + " & ".join(DATA6.values()) + " \\\\", "\\hline"]
    cell = lambda k, r, lag: " & ".join(ci(*t.loc[(k, r, lag, d), ["v", "lo", "hi"]]) for d in DATA6)
    for rule, name in (("EWM14", "EWM-14d"), ("RECENT28", "Recent-28d")):
        for lag in (7, 4, 2):
            lines.append(f"{name}, {lag} days" + (" (main text)" if lag == 7 else "") + " & " + cell("saving", rule, lag) + " \\\\")
        for lag in (4, 2):
            lines.append(f"\\quad {lag} days minus 7 days & " + cell("minus_lag7", rule, lag) + " \\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}"]
    (TAB / "supp_s8.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s9():
    """价格日历上的节假日也剔除后的复核。"""
    t = pd.read_csv(DATA / "holiday_check.csv").set_index(["case", "model", "data"])
    cols = {"SYN": "Synthetic", "EW260": "EWELD-260", "EW208": "EWELD-208", "EW208-25M": "EWELD-208, 25 months"}
    rows = [("EWM14", "EWM-14d"), ("RECENT28", "Recent-28d"), ("LGB_PM", NAMES["LGB_PM"]), ("LGB_WCLS", NAMES["LGB_WCLS"]),
            ("MLP_WCLS", NAMES["MLP_WCLS"]), ("SIGN_ORACLE", "Known spread sign"),
            ("EWM14-RECENT28", "EWM-14d minus Recent-28d"), ("EWM14-LGB_PM", "EWM-14d minus LightGBM regression"),
            ("EWM14-LGB_WCLS", "EWM-14d minus LightGBM classifier"), ("EWM14-MLP_WCLS", "EWM-14d minus MLP classifier")]
    lines = ["\\begin{tabular}{lcccc}", "\\hline", " & " + " & ".join(cols.values()) + " \\\\", "\\hline"]
    for case, title in (("BASE", "(a) Days of the main text (special days on the load calendar excluded; all days for synthetic load)"),
                        ("PRICE_CAL", "(b) Special days on the price calendar also excluded")):
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        lines.append("\\quad Days & " + " & ".join(str(int(t.loc[(case, "EWM14", d), "days"])) for d in cols) + " \\\\")
        lines.append("\\quad Load-only excess cost & " + " & ".join(num(t.loc[(case, "LOAD_ONLY_COST", d), "saving"]) for d in cols) + " \\\\")
        for m, name in rows:
            cells = [ci(*t.loc[(case, m, d), ["saving", "lo", "hi"]]) if (case, m, d) in t.index else "--" for d in cols]
            lines.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s9.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def s10():
    """日电量上限水平敏感性（实验 12）。"""
    t = pd.read_csv(DATA / "exp12_table.csv").set_index(["model", "level", "data", "kind"])
    names = {"EW260": "EWELD-260", "EW208": "EWELD-208", "EW208-25M": "EWELD-208, 25 months",
             "GD-ALL14": "GD-2024 sum", "GD-EQ14": "GD-2024 equal"}
    kinds = ("cfd", "cfd_k1.05", "cfd_k1.10", "cf")
    lines = ["\\begin{tabular}{llccccc}", "\\hline",
             " & & & \\multicolumn{3}{c}{Hourly cap and daily cap at $\\kappa\\sum_t\\hat L_t$} & \\\\",
             "Data & $\\lambda_0=c$ & Current rule & $\\kappa=1.00$ & $\\kappa=1.05$ & $\\kappa=1.10$ & Hourly cap only \\\\", "\\hline"]
    for m, mname in (("EWM14", "EWM-14d"), ("RECENT28", "Recent-28d")):
        for panel, title in (("v", "value"), ("d", "value minus value under the current rule")):
            lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{mname}: {title}}}}} \\\\")
            for data, dn in names.items():
                for lev in (0.1, 0.2):
                    x = lambda k: t.loc[(m, lev, data, k)]
                    if panel == "v":
                        cells = [num(x("cur").v)] + [num(x(k).v) for k in kinds]
                    else:
                        cells = ["--"] + [ci(*x(f"{k}-cur")[["v", "lo", "hi"]]) for k in kinds]
                    lines.append(f"\\quad {dn} & {int(lev * 100)}\\% & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (TAB / "supp_s10.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for f in (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10):
        f()
    for f in ("supp_s8", "supp_s9", "supp_s10"):
        print((TAB / f"{f}.tex").read_text(encoding="utf-8"), "\n")
