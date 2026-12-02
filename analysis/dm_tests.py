# -*- coding: utf-8 -*-
"""Diebold–Mariano 检验与留一月稳健性（口径同表 3：λ0 = 20%、正常日、LightGBM 负荷）。

损失差 d_t 取第 t 日两种申报的超额成本之差除以日均负荷，使 mean(d) 恰为表 3 的节省（元/MWh）。
DM 统计量 = mean(d) / sqrt(LRV / T)，LRV 用 Newey–West（Bartlett 核，滞后 7 日），参照 t(T−1) 分布，双侧。
两组比较：(a) 各预测 vs 只看负荷；(b) EWM-14d vs 其余可行预测。每列（每套评估）内分别做 Holm 校正。
留一月：依次剔除一个测试月，重算 EWM-14d 相对只看负荷的节省及其相对 Recent-28d 的差。
输出 out/data/dm_tests.csv、out/data/lomo.csv。
"""
import numpy as np
import pandas as pd
from scipy import stats

import fig_data as F

LAG = 7
FEASIBLE = [m for m in F.TABLE_MODELS if m not in ("SIGN_ORACLE", "LOAD_ORACLE")]


def dm(d, lag=LAG):
    d = np.asarray(d, float)
    T = len(d)
    e = d - d.mean()
    lrv = e @ e / T
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / T
    t = d.mean() / np.sqrt(lrv / T)
    return t, 2 * stats.t.sf(abs(t), T - 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def columns():
    cols = {"Synthetic": F.synthetic()}
    e2 = pd.read_csv(F.EXP / "exp2_daily.csv.gz")
    for w in (260, 208):
        g = e2[(e2.portfolio == "ALL") & (e2.weeks == w) & (e2.load_model == "LGB") & ~e2.special]
        cols[f"EWELD{w}"] = F.daily_piv(g)
    e3 = pd.read_csv(F.EXP / "exp3_daily.csv.gz")
    for p in ("ALL14", "EQ14"):
        g = e3[(e3.portfolio == p) & (e3.pairing == "SYNC") & (e3.load_model == "LGB") & ~e3.special]
        cols[f"GD2024_{p}"] = F.daily_piv(g)
    return cols


def main():
    rows, lomo = [], []
    for col, (piv, L) in columns().items():
        piv = piv.sort_index()
        L = L.reindex(piv.index).to_numpy(float)
        Lbar = L.mean()
        models = [m for m in FEASIBLE if m in piv]
        for test, ref, sign in (("vs_load_only", "LOAD_ONLY", 1), ("ewm_vs", "EWM14", -1)):
            res = []
            for m in models:
                if m == ref:
                    continue
                d = sign * (piv[ref] - piv[m]).to_numpy() / Lbar
                t, p = dm(d)
                res.append(dict(data=col, test=test, model=m, diff=d.mean(), dm=t, p=p, T=len(d)))
            adj = holm([r["p"] for r in res])
            for r, a in zip(res, adj):
                r["p_holm"] = a
            rows += res
        month = pd.PeriodIndex(pd.to_datetime(piv.index), freq="M")
        for mon in month.unique():
            keep = (month != mon)
            sav = (piv.LOAD_ONLY - piv.EWM14).to_numpy()[keep].sum() / L[keep].sum()
            gap = (piv.RECENT28 - piv.EWM14).to_numpy()[keep].sum() / L[keep].sum()
            lomo.append(dict(data=col, dropped=str(mon), ewm_saving=sav, ewm_minus_r28=gap))
    out = pd.DataFrame(rows)
    out.to_csv(F.OUT / "dm_tests.csv", index=False)
    lo = pd.DataFrame(lomo)
    lo.to_csv(F.OUT / "lomo.csv", index=False)

    pd.set_option("display.width", 250)
    for test in ("vs_load_only", "ewm_vs"):
        t = out[out.test == test].assign(txt=lambda d: d["diff"].map("{:.2f}".format) + " (" + d.p.map("{:.3f}".format)
                                         + "/" + d.p_holm.map("{:.3f}".format) + ")")
        print(f"\n== {test}: diff (p / Holm p) ==")
        print(t.pivot(index="model", columns="data", values="txt").to_string())
    print("\n== leave-one-month-out ==")
    print(lo.groupby("data").agg(sav_min=("ewm_saving", "min"), sav_max=("ewm_saving", "max"),
                                 gap_min=("ewm_minus_r28", "min"), gap_max=("ewm_minus_r28", "max")).round(2))


if __name__ == "__main__":
    main()
