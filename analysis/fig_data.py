# -*- coding: utf-8 -*-
"""从实验输出（results/experiments，或环境变量 SPOT_RESULTS）汇总出图、制表所需的全部数字，写入 results/analysis/*.csv。

口径：λ0 = 20%（SPOT_LAM=0.05 时复现旧口径）、正常日（剔除特殊日）、LightGBM 负荷预测，除非另有说明。
节省 = 相对 LOAD_ONLY 的超额成本下降（元/MWh）；区间为移动块自助法 95% 区间（块长 7 日，2000 次），
因逐日节省存在序列相关（一阶自相关 0.28–0.47），不能按日独立重抽。
逐日结果只在基准 λ0 下保存，SPOT_LAM 必须与生成 SPOT_RESULTS 时的取值一致。
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LAM = float(os.environ.get("SPOT_LAM", "0.2"))
ROOT = Path(__file__).resolve().parents[1]
EXP = Path(os.environ.get("SPOT_RESULTS", ROOT / "results" / "experiments"))
OUT = Path(os.environ.get("SPOT_ANALYSIS", ROOT / "results" / "analysis"))
OUT.mkdir(parents=True, exist_ok=True)
B = 2000
BLOCK = 7

TABLE_MODELS = ["CLIM", "HOUR", "RECENT28", "RECENT56", "EWM14", "ENS_R28_SELDEC", "SEL_DEC", "SEL_BRIER", "SEL_AUC",
                "LGB_PM", "LGB_WCLS", "MLP_WCLS", "SIGN_ORACLE", "LOAD_ORACLE"]


def block_idx(T, seed):
    """移动块自助法的抽样下标（块长 BLOCK 日，按时间顺序排列的日序列）。"""
    starts = np.random.default_rng(seed).integers(0, T - BLOCK + 1, size=(B, -(-T // BLOCK)))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(B, -1)[:, :T]


def boot(piv, L, models, ref="LOAD_ONLY", seed=7):
    """piv：日 × 模型 的超额成本（按日排序）；L：日负荷。返回 模型 → (点估计, 下限, 上限)。"""
    L = np.asarray(L, float)
    bidx = block_idx(len(piv), seed)
    out = {}
    for m in models:
        if m not in piv:
            continue
        d = (piv[ref] - piv[m]).to_numpy()
        v = d[bidx].sum(1) / L[bidx].sum(1)
        out[m] = (d.sum() / L.sum(), np.quantile(v, .025), np.quantile(v, .975))
    return out


def synthetic():
    """实验 1 / 1b：GD-Spot 价差 + 虚拟负荷（MAPE 8%），3 个噪声种子取平均。"""
    d1 = pd.read_csv(EXP / "exp1_daily.csv.gz")
    d1 = d1[(d1.lam == LAM) & (d1.mape == 0.08)]
    d1b = pd.read_csv(EXP / "exp1b_daily.csv.gz")
    d = pd.concat([d1[["model", "seed", "day", "exc_sum", "n"]], d1b[~d1b.model.isin(d1.model.unique())]])
    g = d.groupby(["day", "model"])[["exc_sum", "n"]].mean().reset_index()
    piv = g.pivot(index="day", columns="model", values="exc_sum")
    L = g[g.model == "LOAD_ONLY"].set_index("day").n.reindex(piv.index)
    return piv, L


def daily_piv(df):
    piv = df.pivot_table(index="day", columns="model", values="exc", aggfunc="sum")
    L = df[df.model == "LOAD_ONLY"].groupby("day").L.sum().reindex(piv.index)
    return piv, L


def table3():
    cols = {}
    piv, L = synthetic()
    cols["Synthetic"] = (boot(piv, L, TABLE_MODELS), (piv.LOAD_ONLY.sum() / L.sum()))
    e2 = pd.read_csv(EXP / "exp2_daily.csv.gz")
    for w in (260, 208):
        g = e2[(e2.portfolio == "ALL") & (e2.weeks == w) & (e2.load_model == "LGB") & ~e2.special]
        piv, L = daily_piv(g)
        cols[f"EWELD{w}"] = (boot(piv, L, TABLE_MODELS), piv.LOAD_ONLY.sum() / L.sum())
    e3 = pd.read_csv(EXP / "exp3_daily.csv.gz")
    for p in ("ALL14", "EQ14"):
        g = e3[(e3.portfolio == p) & (e3.pairing == "SYNC") & (e3.load_model == "LGB") & ~e3.special]
        piv, L = daily_piv(g)
        cols[f"GD2024_{p}"] = (boot(piv, L, TABLE_MODELS), piv.LOAD_ONLY.sum() / L.sum())
    rows = []
    for c, (res, c_load) in cols.items():
        rows.append((c, "LOAD_ONLY_COST", c_load, np.nan, np.nan))
        for m, (v, lo, hi) in res.items():
            rows.append((c, m, v, lo, hi))
    t = pd.DataFrame(rows, columns=["data", "model", "saving", "lo", "hi"])
    t.to_csv(OUT / "table3_methods.csv", index=False)
    return t


def decomposition():
    """各 λ0 下四个成本：LOAD_ONLY / EWM14 / SIGN_ORACLE / LOAD_ORACLE（元/MWh）。"""
    keep = ["LOAD_ONLY", "EWM14", "SIGN_ORACLE", "LOAD_ORACLE"]
    r2 = pd.read_csv(EXP / "exp2_results.csv.gz")
    r2 = r2[(r2.subset == "NORMAL") & (r2.portfolio == "ALL") & (r2.load_model == "LGB") & r2.model.isin(keep)]
    a2 = r2.groupby(["weeks", "model", "lam"])[["exc", "L"]].sum()
    a2 = (a2.exc / a2.L).rename("cost").reset_index()
    a2["data"] = "EWELD" + a2.weeks.astype(str)
    r3 = pd.read_csv(EXP / "exp3_results.csv.gz")
    r3 = r3[(r3.subset == "NORMAL") & (r3.pairing == "SYNC") & r3.portfolio.isin(["ALL14", "EQ14"])
            & (r3.load_model == "LGB") & r3.model.isin(keep)]
    a3 = r3.groupby(["portfolio", "model", "lam"])[["exc", "L"]].sum()
    a3 = (a3.exc / a3.L).rename("cost").reset_index()
    a3["data"] = "GD2024_" + a3.portfolio
    d = pd.concat([a2[["data", "model", "lam", "cost"]], a3[["data", "model", "lam", "cost"]]])
    d.to_csv(OUT / "fig2_decomposition_lambda.csv", index=False)

    r4 = pd.read_csv(EXP / "exp4_results.csv.gz")
    sel = {("gd2024", "SYNC", "ALL14"): "GD2024_ALL14", ("eweld260", "SHIFT260", "ALL"): "EWELD260",
           ("eweld208", "SHIFT208", "ALL"): "EWELD208"}
    r4 = r4[(r4.table == "IND") & (r4.load_model == "LGB")]
    r4 = r4[[(a, b, c) in sel for a, b, c in zip(r4.data, r4.pairing, r4.portfolio)]]
    a4 = r4.groupby(["data", "pairing", "portfolio", "range", "lam", "model"])[["exc", "L"]].sum()
    a4 = (a4.exc / a4.L).rename("cost").reset_index()
    a4["dataset"] = [sel[(a, b, c)] for a, b, c in zip(a4.data, a4.pairing, a4.portfolio)]
    pv = a4.pivot_table(index=["dataset", "range", "lam"], columns="model", values="cost").reset_index()
    pv["V_max"] = pv.LOAD_ONLY - pv.SIGN_ORACLE
    pv["V_feas"] = pv.LOAD_ONLY - pv.EWM14
    pv["capture"] = pv.V_feas / pv.V_max
    pv.to_csv(OUT / "fig2_range.csv", index=False)
    return d, pv


def accuracy_value():
    s1 = pd.read_csv(EXP / "exp1_stats.csv", index_col=0)
    s1b = pd.read_csv(EXP / "exp1b_stats.csv", index_col=0)
    c1 = pd.read_csv(EXP / "exp1_summary.csv")
    c1 = c1[c1.mape == 0.08].set_index("model")[str(LAM)]
    sv1 = (c1["LOAD_ONLY"] - c1).rename("saving")
    sv1b = pd.read_csv(EXP / "exp1b_savings.csv")
    sv1b = sv1b[sv1b.mape == 0.08].set_index("model")[str(LAM)].rename("saving")
    a = s1[["wbrier", "acc", "wacc", "auc"]].join(sv1, how="inner")
    b = s1b[["wbrier", "acc", "wacc", "auc"]].join(sv1b, how="inner")
    d = pd.concat([a, b[~b.index.isin(a.index)]])
    d["family"] = np.where(d.index.str.match(r"^(F\d\d|LGB|C:LGB)"), "LightGBM",
                   np.where(d.index.str.contains("MLP"), "MLP", "Rule/ensemble"))
    d.index.name = "model"
    d.to_csv(OUT / "fig3_accuracy_value.csv")
    rho = {k: spearmanr(d[k], d.saving) for k in ("wbrier", "auc", "acc", "wacc")}
    pd.DataFrame({k: {"rho": r.statistic, "p": r.pvalue, "n": len(d)} for k, r in rho.items()}).T.to_csv(
        OUT / "fig3_spearman.csv")
    return d, rho


def counterfactual():
    st = pd.read_csv(EXP / "exp1b_stats.csv", index_col=0)
    sv = pd.read_csv(EXP / "exp1b_savings.csv")
    sv = sv[sv.mape == 0.08].set_index("model")
    d = pd.DataFrame({"wacc": st.wacc, "cur10": sv["0.1"], "cf10": st.cap10, "cur20": sv["0.2"], "cf20": st.cap20})
    d.index.name = "model"
    d.to_csv(OUT / "fig4_counterfactual.csv")
    return d


def concurrent():
    e3 = pd.read_csv(EXP / "exp3_daily.csv.gz")
    rows, diffs = [], []
    for p in ("ALL14", "EQ14"):
        g = e3[(e3.portfolio == p) & (e3.load_model == "LGB") & ~e3.special]
        sv = {}
        for pk, gg in g.groupby("pairing"):
            piv, L = daily_piv(gg)
            v, lo, hi = boot(piv, L, ["EWM14"])["EWM14"]
            rows.append((p, pk, v, lo, hi, len(piv)))
            sv[pk] = pd.DataFrame({"d": piv.LOAD_ONLY - piv.EWM14, "L": L})
        for ctrl in ("D-28", "D+28", "Y+1"):
            j = sv["SYNC"].join(sv[ctrl], lsuffix="_s", rsuffix="_c", how="inner").sort_index()
            bidx = block_idx(len(j), 11)
            diff, Ls = (j.d_s - j.d_c).to_numpy(), j.L_s.to_numpy()
            v = diff[bidx].sum(1) / Ls[bidx].sum(1)
            diffs.append((p, ctrl, diff.sum() / Ls.sum(), np.quantile(v, .025), np.quantile(v, .975), len(j)))
    a = pd.DataFrame(rows, columns=["portfolio", "pairing", "saving", "lo", "hi", "days"])
    b = pd.DataFrame(diffs, columns=["portfolio", "control", "diff", "lo", "hi", "days"])
    a.to_csv(OUT / "fig5_pairing.csv", index=False)
    b.to_csv(OUT / "fig5_diff.csv", index=False)
    return a, b


def _portfolio_spread(res, grp_re, extra):
    """月度结果 → 每个随机组合 / 单户的 EWM14 节省；返回 组 → (中位数, 为正比例, 组合数)。"""
    r = res[(res.subset == "NORMAL") & (res.lam == LAM) & (res.load_model == "LGB") & res.model.isin(["LOAD_ONLY", "EWM14"])]
    for k, v in extra.items():
        r = r[r[k] == v]
    r = r.assign(grp=r.portfolio.str.extract(grp_re)[0])
    r = r[r.grp.notna()]
    a = r.groupby(["grp", "portfolio", "model"])[["exc", "L"]].sum()
    c = (a.exc / a.L).unstack("model")
    sv = (c.LOAD_ONLY - c.EWM14).groupby(level="grp")
    return {g: (x.median(), (x > 0).mean(), len(x)) for g, x in sv}


def robustness():
    """表 4：EWM14 相对 LOAD_ONLY 的节省在各稳健性口径下的取值（基准 λ0）。"""
    rows = []

    def add(check, data, res, kind="boot"):
        v, lo, hi = res
        rows.append((check, data, kind, v, lo, hi))

    e2 = pd.read_csv(EXP / "exp2_daily.csv.gz")
    e3 = pd.read_csv(EXP / "exp3_daily.csv.gz")
    for w in (260, 208):
        g = e2[e2.weeks == w]
        cases = {"BASE": (g.portfolio == "ALL") & (g.load_model == "LGB") & ~g.special,
                 "SNAIVE": (g.portfolio == "ALL") & (g.load_model == "SNAIVE") & ~g.special,
                 "ALLDAYS": (g.portfolio == "ALL") & (g.load_model == "LGB"),
                 "MFG": (g.portfolio == "MFG") & (g.load_model == "LGB") & ~g.special,
                 "SERV": (g.portfolio == "SERV") & (g.load_model == "LGB") & ~g.special}
        for k, m in cases.items():
            piv, L = daily_piv(g[m])
            add(k, f"EWELD{w}", boot(piv, L, ["EWM14"])["EWM14"])
    for p in ("ALL14", "EQ14"):
        g = e3[(e3.portfolio == p) & (e3.pairing == "SYNC")]
        cases = {"BASE": (g.load_model == "LGB") & ~g.special,
                 "SNAIVE": (g.load_model == "SNAIVE") & ~g.special,
                 "ALLDAYS": g.load_model == "LGB"}
        for k, m in cases.items():
            piv, L = daily_piv(g[m])
            add(k, f"GD2024_{p}", boot(piv, L, ["EWM14"])["EWM14"])

    r2 = pd.read_csv(EXP / "exp2_results.csv.gz")
    for w in (260, 208):
        for gname, (med, pos, n) in _portfolio_spread(r2, r"^(R\d+)_", {"weeks": w}).items():
            add(gname, f"EWELD{w}", (med, pos, n), "spread")
    r3 = pd.read_csv(EXP / "exp3_results.csv.gz")
    for gname, (med, pos, n) in _portfolio_spread(r3, r"^(R\d+|U)_", {"pairing": "SYNC"}).items():
        add(gname, "GD2024_ALL14", (med, pos, n), "spread")

    e4 = pd.read_csv(EXP / "exp4_daily.csv.gz")
    e4 = e4[e4.model == "EWM14"]
    sel = {("eweld260", "SHIFT260", "ALL"): "EWELD260", ("eweld208", "SHIFT208", "ALL"): "EWELD208",
           ("gd2024", "SYNC", "ALL14"): "GD2024_ALL14", ("gd2024", "SYNC", "EQ14"): "GD2024_EQ14"}
    for (d, pk, p, rg), g in e4.groupby(["data", "pairing", "portfolio", "range"]):
        if (d, pk, p) not in sel or rg not in (0.1, 0.5):
            continue
        piv = g.pivot_table(index="day", columns="table", values="exc", aggfunc="sum")
        L = g[g.table == "IND"].set_index("day").L.reindex(piv.index)
        piv = piv.rename(columns={"IND": "LOAD_ONLY", "JOINT": "EWM14"})
        add(f"JOINT{int(rg * 100)}", sel[(d, pk, p)], boot(piv, L, ["EWM14"], seed=3)["EWM14"])

    t = pd.DataFrame(rows, columns=["check", "data", "kind", "v", "lo", "hi"])
    t.to_csv(OUT / "table4_robustness.csv", index=False)

    nv = []
    a2 = r2[(r2.subset == "NORMAL") & (r2.lam == LAM) & (r2.portfolio == "ALL")].groupby(
        ["weeks", "load_model", "model"])[["exc", "L"]].sum()
    a2 = (a2.exc / a2.L).unstack("model")
    for (w, lm), x in a2.iterrows():
        nv.append((f"EWELD{w}", lm, x.LOAD_ONLY, x.LOAD_ONLY - x.EWM14))
    a3 = r3[(r3.subset == "NORMAL") & (r3.lam == LAM) & (r3.pairing == "SYNC") & r3.portfolio.isin(["ALL14", "EQ14"])]
    a3 = a3.groupby(["portfolio", "load_model", "model"])[["exc", "L"]].sum()
    a3 = (a3.exc / a3.L).unstack("model")
    for (p, lm), x in a3.iterrows():
        nv.append((f"GD2024_{p}", lm, x.LOAD_ONLY, x.LOAD_ONLY - x.EWM14))
    lm = pd.DataFrame(nv, columns=["data", "load_model", "c_load", "ewm14_saving"])
    lm.to_csv(OUT / "table4_load_models.csv", index=False)

    dg = pd.read_csv(EXP / "exp3_diag.csv.gz")
    dg = dg[(dg.pairing != "ACC") & (dg.load_model == "LGB")]
    dg = dg.assign(grp=dg.portfolio.str.extract(r"^(R\d+|U)_")[0].fillna(dg.portfolio))
    corr = dg.groupby(["grp", "pairing"])["corr"].agg(["mean", "min", "max"]).unstack("pairing")
    corr.to_csv(OUT / "table4_corr.csv")
    return t, lm, corr


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    if "robust" in __import__("sys").argv:
        t, lm, corr = robustness()
        print(t.round(3).to_string())
        print(lm.round(2).to_string())
        print(corr.round(3).to_string())
        raise SystemExit
    t = table3()
    print(t.pivot(index="model", columns="data", values="saving").round(2).to_string())
    d, pv = decomposition()
    print(pv[pv.lam == LAM].round(2).to_string())
    acc, rho = accuracy_value()
    print({k: (round(r.statistic, 2), round(r.pvalue, 4)) for k, r in rho.items()}, len(acc))
    print(counterfactual().round(2).to_string())
    a, b = concurrent()
    print(a.round(2).to_string())
    print(b.round(2).to_string())
