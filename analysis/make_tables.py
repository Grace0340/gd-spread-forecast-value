# -*- coding: utf-8 -*-
"""由 results/analysis/table3_methods.csv、table4_robustness.csv 生成 LaTeX 表 3、表 4，写入 results/tables/。"""
from pathlib import Path

import pandas as pd

import fig_data as F

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

COLS = [("Synthetic", "Synthetic"), ("EWELD260", "EWELD-260"), ("EWELD208", "EWELD-208"),
        ("GD2024_ALL14", "GD-2024 sum"), ("GD2024_EQ14", "GD-2024 equal")]
ROWS = [("CLIM", "Climatology"), ("HOUR", "Hourly climatology"), ("RECENT28", "Recent-28d"),
        ("RECENT56", "Recent-56d"), ("EWM14", "EWM-14d"), ("LGB_PM", "LightGBM, $\\pm$ spread regression"),
        ("LGB_WCLS", "LightGBM, weighted classifier"), ("MLP_WCLS", "MLP, weighted classifier"),
        ("SEL_DEC", "Selected by settlement cost"), ("SEL_BRIER", "Selected by weighted Brier"),
        ("SEL_AUC", "Selected by AUC"), ("ENS_R28_SELDEC", "Ensemble: Recent-28d + selected"),
        ("SIGN_ORACLE", "Oracle: known spread sign"), ("LOAD_ORACLE", "Oracle: perfect load")]


def num(x):
    s = f"{x:.2f}" if abs(x) >= 0.005 else ("-0.00" if x < 0 else "0.00")
    return "$-$" + s[1:] if s.startswith("-") else s


def main():
    t = pd.read_csv(F.OUT / "table3_methods.csv").set_index(["model", "data"])
    lines = [r"\begin{tabular}{@{}l" + "c" * len(COLS) + r"@{}}", r"\toprule",
             "Spread forecast & " + " & ".join(h for _, h in COLS) + r" \\", r"\midrule"]
    for m, name in ROWS:
        bold = m == "EWM14"
        cells = []
        for c, _ in COLS:
            if (m, c) not in t.index:
                cells.append("--")
                continue
            r = t.loc[(m, c)]
            v = num(r.saving)
            ci = f"[{num(r.lo)}, {num(r.hi)}]"
            if bold:
                v, ci = rf"\textbf{{{v}}}", rf"\textbf{{{ci}}}"
            cells.append(rf"\makecell{{{v}\\{{\scriptsize {ci}}}}}")
        label = rf"\textbf{{{name}}}" if bold else name
        lines.append(label + " & " + " & ".join(cells) + r" \\")
        if m in ("ENS_R28_SELDEC",):
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    lines.append(r"$C_{\mathrm{LOAD}}$ (cost) & " + " & ".join(
        num(t.loc[("LOAD_ONLY_COST", c)].saving) for c, _ in COLS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


COLS4 = [("EWELD260", "EWELD-260"), ("EWELD208", "EWELD-208"), ("GD2024_ALL14", "GD-2024 sum"),
         ("GD2024_EQ14", "GD-2024 equal")]
ROWS4 = [(None, "Baseline"), ("BASE", "LightGBM load, normal days"),
         (None, "Load forecast"), ("SNAIVE", "Robust naive load forecast"),
         (None, "Calendar"), ("ALLDAYS", "All days, including holidays"),
         (None, "Customer sector"), ("MFG", "Manufacturing users"), ("SERV", "Services and other users"),
         (None, "Random portfolios"), ("R100", "100 users"), ("R30", "30 users"), ("R10", "10 users"),
         ("R5", "5 users"), ("U", "Single users"),
         (None, "Joint minus independent table"), ("JOINT10", r"Bid range $r=\pm10\%$"),
         ("JOINT50", r"Bid range $r=\pm50\%$")]


def table4():
    t = pd.read_csv(F.OUT / "table4_robustness.csv").set_index(["check", "data"])
    lines = [r"\begin{tabular}{@{}l" + "c" * len(COLS4) + r"@{}}", r"\toprule",
             "Check & " + " & ".join(h for _, h in COLS4) + r" \\"]
    for k, name in ROWS4:
        if k is None:
            lines += [r"\midrule", rf"\multicolumn{{{len(COLS4) + 1}}}{{@{{}}l}}{{\textit{{{name}}}}} \\"]
            continue
        cells = []
        for c, _ in COLS4:
            if (k, c) not in t.index:
                cells.append("--")
                continue
            r = t.loc[(k, c)]
            sub = f"({r.lo:.0%})".replace("%", r"\%") if r.kind == "spread" else f"[{num(r.lo)}, {num(r.hi)}]"
            cells.append(rf"\makecell{{{num(r.v)}\\{{\scriptsize {sub}}}}}")
        lines.append(r"\quad " + name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table4.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
    table4()
