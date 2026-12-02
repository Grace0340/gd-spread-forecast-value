# -*- coding: utf-8 -*-
"""实验 7–10 的汇总与风险指标，写入 out/data/*.csv（口径同表 3：λ0 = 20%、正常日、LightGBM 负荷，除非另有说明）。

  exp7()  ：25 个月（2024-05 ~ 2026-05）回测，EWELD 平移 208 / 200 / 216 周 → exp7_table.csv、exp7_extra.csv
  risk()  ：EWM-14d 相对只看负荷的逐日 / 逐月表现与尾部风险 → risk.csv
  exp8()  ：机器学习模型每月 / 每周 / 每日重训 → exp8_table.csv
  exp9()  ：取消回收的两种反事实（逐小时上限、另加日电量上限）→ cf_real.csv（覆盖旧表并增加 cfd 列）
  exp10() ：精度指标与真实负荷下决策价值的秩相关 → exp10_accuracy_value.csv、exp10_spearman.csv
区间一律为移动块自助法 95% 区间（块长 7 日，2000 次）。
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import dm_tests as D
import fig_data as F

RULES7 = ["CLIM", "HOUR", "RECENT28", "RECENT56", "EWM7", "EWM14", "EWM28", "SIGN_ORACLE", "LOAD_ORACLE"]
ML = ("LGB_PM", "LGB_WCLS", "MLP_WCLS")


def _piv(g):
    piv, L = F.daily_piv(g)
    piv = piv.sort_index()
    return piv, L.reindex(piv.index)


def _boot_rows(tag, piv, L, models, ref="LOAD_ONLY"):
    return [dict(tag, model=m, saving=v, lo=lo, hi=hi) for m, (v, lo, hi) in F.boot(piv, L, models, ref).items()]


def _dm_p(piv, L, m, ref="LOAD_ONLY"):
    return D.dm((piv[ref] - piv[m]).to_numpy() / L.mean())[1]


def exp7_frames():
    d = pd.read_csv(F.EXP / "exp7_daily.csv.gz", parse_dates=["day"])
    return d[d.lam == F.LAM]


def exp7():
    d = exp7_frames()
    rows, extra = [], []
    split = pd.Timestamp("2025-07-01")
    for w in (208, 200, 216):
        g = d[(d.weeks == w) & (d.portfolio == "ALL") & (d.load_model == "LGB") & ~d.special]
        cases = {"full": g}
        if w == 208:
            cases.update({"2024-05..2025-06": g[g.day < split], "2025-07..2026-05": g[g.day >= split]})
        for per, gg in cases.items():
            piv, L = _piv(gg)
            tag = dict(weeks=w, period=per)
            rows.append(dict(tag, model="LOAD_ONLY_COST", saving=piv.LOAD_ONLY.sum() / L.sum()))
            rows += _boot_rows(tag, piv, L, RULES7)
            sav = piv.LOAD_ONLY - piv.EWM14
            mon = sav.groupby(piv.index.to_period("M")).sum() / L.groupby(piv.index.to_period("M")).sum()
            lomo = [(sav.sum() - sav[piv.index.to_period("M") == m].sum())
                    / (L.sum() - L[piv.index.to_period("M") == m].sum()) for m in mon.index]
            extra.append(dict(tag, case="BASE", days=len(piv), months=len(mon), months_pos=int((mon > 0).sum()),
                              p_ewm=_dm_p(piv, L, "EWM14"), p_r28=_dm_p(piv, L, "RECENT28"),
                              p_ewm_vs_r28=_dm_p(piv, L, "EWM14", "RECENT28"),
                              gap_r28=(piv.RECENT28 - piv.EWM14).sum() / L.sum(), lomo_min=min(lomo), lomo_max=max(lomo),
                              acf1=float(pd.Series(sav.to_numpy() / L.mean()).autocorr(1))))
    g208 = d[d.weeks == 208]
    other = {"SNAIVE": (g208.portfolio == "ALL") & (g208.load_model == "SNAIVE") & ~g208.special,
             "NAIVE": (g208.portfolio == "ALL") & (g208.load_model == "NAIVE") & ~g208.special,
             "ALLDAYS": (g208.portfolio == "ALL") & (g208.load_model == "LGB"),
             "MFG": (g208.portfolio == "MFG") & (g208.load_model == "LGB") & ~g208.special,
             "SERV": (g208.portfolio == "SERV") & (g208.load_model == "LGB") & ~g208.special}
    for k, m in other.items():
        piv, L = _piv(g208[m])
        rows += _boot_rows(dict(weeks=208, period=k), piv, L, ["EWM14", "RECENT28"])
    r = pd.read_csv(F.EXP / "exp7_results.csv.gz")
    for gname, (med, pos, n) in F._portfolio_spread(r, r"^(R\d+)_", {"weeks": 208}).items():
        rows.append(dict(weeks=208, period=gname, model="EWM14", saving=med, lo=pos, hi=n))
    a = r[(r.subset == "NORMAL") & (r.portfolio == "ALL") & (r.load_model == "LGB") & (r.weeks == 208)
          & r.model.isin(["LOAD_ONLY", "EWM14", "SIGN_ORACLE", "LOAD_ORACLE"])].groupby(["lam", "model"])[["exc", "L"]].sum()
    (a.exc / a.L).unstack("model").to_csv(F.OUT / "exp7_lambda.csv")
    acc = pd.read_csv(F.EXP / "exp7_loadacc.csv.gz")
    acc = acc[(acc.portfolio == "ALL") & (acc.subset == "NORMAL")]
    w = acc.assign(a=acc.wape * acc.L_sum, b=acc.bias * acc.L_sum).groupby(["weeks", "load_model"])[["a", "b", "L_sum"]].sum()
    pd.DataFrame({"wape": w.a / w.L_sum, "bias": w.b / w.L_sum}).to_csv(F.OUT / "exp7_loadacc.csv")
    t, e = pd.DataFrame(rows), pd.DataFrame(extra)
    t.to_csv(F.OUT / "exp7_table.csv", index=False)
    e.to_csv(F.OUT / "exp7_extra.csv", index=False)
    return t, e


def risk():
    cols = dict(D.columns())
    d7 = exp7_frames()
    g = d7[(d7.weeks == 208) & (d7.portfolio == "ALL") & (d7.load_model == "LGB") & ~d7.special]
    cols["EWELD208_25M"] = F.daily_piv(g.assign(day=g.day.dt.strftime("%Y-%m-%d")))
    rows = []
    for name, (piv, L) in cols.items():
        piv = piv.sort_index()
        L = L.reindex(piv.index).to_numpy(float)
        sav = (piv.LOAD_ONLY - piv.EWM14).to_numpy()
        mon = pd.PeriodIndex(pd.to_datetime(piv.index), freq="M")
        ms = pd.Series(sav).groupby(mon).sum() / pd.Series(L).groupby(mon).sum()
        r = dict(data=name, days=len(sav), saving=sav.sum() / L.sum(), days_pos=float((sav > 0).mean()),
                 months=len(ms), months_pos=int((ms > 0).sum()), worst_month=ms.min(), best_month=ms.max())
        for m in ("LOAD_ONLY", "EWM14"):
            c = piv[m].to_numpy() / L                      # 逐日超额成本，元/MWh
            k = max(1, int(np.ceil(0.05 * len(c))))
            mc = pd.Series(piv[m].to_numpy()).groupby(mon).sum() / pd.Series(L).groupby(mon).sum()
            r.update({f"sd_{m}": c.std(ddof=1), f"es95_{m}": np.sort(c)[-k:].mean(), f"worst_month_cost_{m}": mc.max()})
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "risk.csv", index=False)
    return t


def exp8():
    d = pd.read_csv(F.EXP / "exp8_daily.csv.gz")
    rows = []
    for data, g in d.groupby("data"):
        piv, L = _piv(g[~g.special.astype(bool)])
        tag = dict(data=data)
        models = ["EWM14", "RECENT28"] + [f"{p}_{m}" for m in ML for p in "MWD"]
        for r in _boot_rows(tag, piv, L, models):
            rows.append(dict(r, kind="saving", p=_dm_p(piv, L, r["model"])))
        for m in ML:
            for p in "WD":                                  # 重训更频繁带来的增益
                v, lo, hi = F.boot(piv, L, [f"{p}_{m}"], ref=f"M_{m}", seed=5)[f"{p}_{m}"]
                rows.append(dict(tag, model=f"{p}_{m}", kind="minus_monthly", saving=v, lo=lo, hi=hi,
                                 p=_dm_p(piv, L, f"{p}_{m}", f"M_{m}")))
            v, lo, hi = F.boot(piv, L, ["EWM14"], ref=f"D_{m}", seed=5)["EWM14"]   # EWM-14d 相对每日重训模型
            rows.append(dict(tag, model=f"D_{m}", kind="ewm_minus", saving=v, lo=lo, hi=hi, p=_dm_p(piv, L, "EWM14", f"D_{m}")))
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "exp8_table.csv", index=False)
    st = []
    old = pd.read_csv(F.EXP / "exp1_stats.csv", index_col=0)
    for pre, pat in (("W", "exp8_pred_step7*.csv.gz"), ("D", "exp8_pred_step1_part*.csv.gz")):
        q = pd.concat([pd.read_csv(f) for f in sorted(F.EXP.glob(pat))])
        w, pos = q.s.abs().to_numpy(), q.s.to_numpy() > 0
        for m in ML:
            hit = (q[f"tau_{m}"].to_numpy() > 0.5) == pos
            st.append(dict(model=f"{pre}_{m}", wacc=(w * hit).sum() / w.sum(), acc=hit.mean(), hours=len(q)))
    st += [dict(model=f"M_{m}", wacc=old.wacc[m], acc=old.acc[m], hours=len(q)) for m in ML]
    st += [dict(model=m, wacc=pd.read_csv(F.EXP / "exp1b_stats.csv", index_col=0).wacc[m]) for m in ("EWM14", "RECENT28")]
    pd.DataFrame(st).to_csv(F.OUT / "exp8_stats.csv", index=False)
    return t


def exp9():
    d = pd.read_csv(F.EXP / "exp9_cf_daily.csv.gz")
    d7 = pd.read_csv(F.EXP / "exp7_cf_daily.csv.gz")
    d = pd.concat([d, d7[d7.weeks == 208].drop(columns=["weeks", "portfolio"]).assign(data="EW208-25M")])
    d = d[d.model.isin(["EWM14", "RECENT28", "RECENT56", "CLIM", "SIGN_ORACLE"])]
    rows = []
    for (data, lev, m), g in d.groupby(["data", "level", "model"]):
        p = g.pivot_table(index="day", columns="kind", values="sav", aggfunc="sum").sort_index()
        L = g[g.kind == "cur"].set_index("day").L.reindex(p.index).to_numpy()
        bidx = F.block_idx(len(p), 7)
        r = dict(data=data, level=lev, model=m)
        for k, x in (("cur", p.cur), ("cf", p.cf), ("cfd", p.cfd), ("diff", p.cf - p.cur), ("diffd", p.cfd - p.cur)):
            x = x.to_numpy()
            v = x[bidx].sum(1) / L[bidx].sum(1)
            r.update({k: x.sum() / L.sum(), f"{k}_lo": np.quantile(v, .025), f"{k}_hi": np.quantile(v, .975)})
        r["rel"], r["reld"] = r["cf"] / r["cur"] - 1, r["cfd"] / r["cur"] - 1
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "cf_real.csv", index=False)
    return t


def exp10():
    a = pd.read_csv(F.OUT / "fig3_accuracy_value.csv", index_col=0)
    d = pd.read_csv(F.EXP / "exp10_daily.csv.gz")
    g = d[~d.special.astype(bool)].groupby(["data", "model"])[["exc", "L"]].sum()
    c = (g.exc / g.L).unstack("data")
    j = a.join(c.rsub(c.loc["LOAD_ONLY"], axis=1), how="inner").rename(columns={"saving": "SYN"})
    j["group"] = np.where(j.index.isin(pd.read_csv(F.EXP / "exp1_stats.csv", index_col=0).index), "exp1", "exp1b")
    j.to_csv(F.OUT / "exp10_accuracy_value.csv")
    rows = []
    for grp, x in list(j.groupby("group")) + [("all", j)]:
        for col in ("SYN", "EW260", "EW208"):
            for k in ("wbrier", "auc", "acc", "wacc"):
                s = spearmanr(x[k], x[col])
                rows.append(dict(group=grp, data=col, metric=k, rho=s.statistic, p=s.pvalue, n=len(x)))
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "exp10_spearman.csv", index=False)
    # 事后看，候选模型里有没有显著好于 EWM-14d 的
    best = []
    for data, gg in d[~d.special.astype(bool)].groupby("data"):
        piv, L = _piv(gg)
        for m in j.index:
            if m == "EWM14":
                continue
            v, lo, hi = F.boot(piv, L, [m], ref="EWM14", seed=9)[m]
            best.append(dict(data=data, model=m, minus_ewm=v, lo=lo, hi=hi, p=_dm_p(piv, L, m, "EWM14")))
    b = pd.DataFrame(best)
    b["p_holm"] = b.groupby("data").p.transform(lambda p: D.holm(p.to_numpy()))
    b.to_csv(F.OUT / "exp10_vs_ewm.csv", index=False)
    return j, t, b


DATA6 = ("SYN", "EW260", "EW208", "GD-ALL14", "GD-EQ14", "EW208-25M")


def exp11():
    """价格可得滞后 2 / 4 / 7 天下两条规则的节省，以及滞后 2 天相对 7 天的增量 → exp11_table.csv。"""
    d = pd.read_csv(F.EXP / "exp11_daily.csv.gz", parse_dates=["day"])
    d = d[(d.lam == F.LAM) & ~d.special.astype(bool)]
    rows = []
    for data in DATA6:
        piv, L = _piv(d[d.data == data])
        for rule in ("EWM14", "RECENT28"):
            for lag in (2, 4, 7):
                m = f"{rule}_L{lag}"
                v, lo, hi = F.boot(piv, L, [m])[m]
                rows.append(dict(data=data, rule=rule, lag=lag, kind="saving", v=v, lo=lo, hi=hi, p=_dm_p(piv, L, m)))
            for lag in (2, 4):
                m = f"{rule}_L{lag}"
                v, lo, hi = F.boot(piv, L, [m], ref=f"{rule}_L7", seed=5)[m]
                rows.append(dict(data=data, rule=rule, lag=lag, kind="minus_lag7", v=v, lo=lo, hi=hi,
                                 p=_dm_p(piv, L, m, f"{rule}_L7")))
        v, lo, hi = F.boot(piv, L, ["EWM14_L2"], ref="RECENT28_L2", seed=5)["EWM14_L2"]
        rows.append(dict(data=data, rule="EWM14-RECENT28", lag=2, kind="ewm_minus_r28", v=v, lo=lo, hi=hi,
                         p=_dm_p(piv, L, "EWM14_L2", "RECENT28_L2")))
        if "SIGN_ORACLE" in piv:
            rows.append(dict(data=data, rule="SIGN_ORACLE", lag=0, kind="saving",
                             v=(piv.LOAD_ONLY - piv.SIGN_ORACLE).sum() / L.sum()))
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "exp11_table.csv", index=False)
    return t


def price_special(days):
    """价格日历上的特殊日（与负荷日历同一规则：春节 -7..+21 天，其他法定假日前后 2 天）。"""
    import chinese_calendar as cc
    days = pd.DatetimeIndex(days)
    cal = pd.date_range(days.min() - pd.Timedelta(days=60), days.max() + pd.Timedelta(days=60), freq="D")
    work = pd.Series([int(cc.is_workday(x.date())) for x in cal], index=cal)
    names = pd.Series([cc.get_holiday_detail(x.date())[1] for x in cal], index=cal)
    hol = (names.notna() & (work == 0)).to_numpy()
    sf = cal[(names == "Spring Festival").to_numpy()]
    sp = pd.Series(False, index=cal)
    for d0 in [x for x in sf if (x - pd.Timedelta(days=1)) not in sf]:
        dist = (cal - d0).days
        sp |= (dist >= -7) & (dist <= 21)
    for d0 in cal[hol & (names != "Spring Festival").to_numpy()]:
        sp |= (cal >= d0 - pd.Timedelta(days=2)) & (cal <= d0 + pd.Timedelta(days=2))
    return sp.reindex(days).to_numpy()


def holiday():
    """在负荷日历之外，再按价格日历剔除特殊日，复核主要结果 → holiday_check.csv。
    2024 广东数据的负荷与价格同期，两套日历相同，不受影响；虚拟负荷的基准口径是全部日。"""
    frames = {}
    piv, L = F.synthetic()
    frames["SYN"] = (piv.set_axis(pd.to_datetime(piv.index)), L.set_axis(pd.to_datetime(L.index)))
    e2 = pd.read_csv(F.EXP / "exp2_daily.csv.gz", parse_dates=["day"])
    for w in (260, 208):
        frames[f"EW{w}"] = F.daily_piv(e2[(e2.portfolio == "ALL") & (e2.weeks == w) & (e2.load_model == "LGB") & ~e2.special])
    d7 = exp7_frames()
    frames["EW208-25M"] = F.daily_piv(d7[(d7.weeks == 208) & (d7.portfolio == "ALL") & (d7.load_model == "LGB") & ~d7.special])
    models = ["RECENT28", "EWM14", "LGB_PM", "LGB_WCLS", "MLP_WCLS", "SIGN_ORACLE", "LOAD_ORACLE"]
    rows = []
    for data, (piv, L) in frames.items():
        piv = piv.sort_index()
        L = L.reindex(piv.index)
        sp = price_special(piv.index)
        for case, keep in (("BASE", np.ones(len(piv), bool)), ("PRICE_CAL", ~sp), ("PRICE_SPECIAL_ONLY", sp)):
            p, l = piv[keep], L[keep]
            tag = dict(data=data, case=case, days=int(keep.sum()))
            rows.append(dict(tag, model="LOAD_ONLY_COST", saving=p.LOAD_ONLY.sum() / l.sum()))
            for r in _boot_rows(tag, p, l, models):
                rows.append(dict(r, p=_dm_p(p, l, r["model"])))
            for m in ("LGB_PM", "LGB_WCLS", "MLP_WCLS", "RECENT28"):
                if m in p:
                    v, lo, hi = F.boot(p, l, ["EWM14"], ref=m, seed=5)["EWM14"]
                    rows.append(dict(tag, model=f"EWM14-{m}", saving=v, lo=lo, hi=hi, p=_dm_p(p, l, "EWM14", m)))
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "holiday_check.csv", index=False)
    return t


def exp12():
    """取消回收、逐小时范围 ±c 时，日电量上限取 κ·ΣL̂（κ = 1.00 / 1.05 / 1.10）的预测价值 → exp12_table.csv。"""
    d = pd.read_csv(F.EXP / "exp12_cf_daily.csv.gz")
    d = d[d.model.isin(["EWM14_L7", "RECENT28_L7", "SIGN_ORACLE"])]
    kinds = ("cur", "cfd", "cfd_k1.05", "cfd_k1.10", "cf")
    rows = []
    for (data, lev, m), g in d.groupby(["data", "level", "model"]):
        p = g.pivot_table(index="day", columns="kind", values="sav", aggfunc="sum").sort_index()
        L = g[g.kind == "cur"].set_index("day").L.reindex(p.index).to_numpy()
        bidx = F.block_idx(len(p), 7)
        for k in kinds:
            for name, x in ((k, p[k]),) + (((f"{k}-cur", p[k] - p.cur),) if k != "cur" else ()):
                x = x.to_numpy()
                v = x[bidx].sum(1) / L[bidx].sum(1)
                rows.append(dict(data=data, level=lev, model=m.replace("_L7", ""), kind=name, v=x.sum() / L.sum(),
                                 lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
    t = pd.DataFrame(rows)
    t.to_csv(F.OUT / "exp12_table.csv", index=False)
    return t


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250, "display.max_rows", 300)
    todo = sys.argv[1:] or ["exp7", "risk", "exp8", "exp9", "exp10", "exp11", "holiday", "exp12"]
    txt = lambda t, c="v": [f"{v:.2f}" + ("" if np.isnan(lo) else f" [{lo:.2f}, {hi:.2f}]") for v, lo, hi in zip(t[c], t.lo, t.hi)]
    if "exp11" in todo:
        t = exp11()
        t = t.assign(txt=txt(t), col=t.rule + "_L" + t.lag.astype(str))
        for k in ("saving", "minus_lag7", "ewm_minus_r28"):
            print(f"\n== exp11 {k} ==\n", t[t.kind == k].pivot(index="col", columns="data", values="txt")[list(DATA6)].to_string())
        print(t[t.kind != "saving"].pivot(index=["kind", "col"], columns="data", values="p")[list(DATA6)].round(3).to_string())
    if "holiday" in todo:
        t = holiday()
        t = t.assign(txt=txt(t, "saving"))
        print("\n== holiday ==\n", t.pivot(index="model", columns=["data", "case"], values="txt").to_string())
        print(t.pivot(index="model", columns=["data", "case"], values="p").round(3).to_string())
        print(t.drop_duplicates(["data", "case"])[["data", "case", "days"]].to_string(index=False))
    if "exp12" in todo:
        t = exp12()
        t = t.assign(txt=txt(t))
        for lev in (0.1, 0.2):
            print(f"\n== exp12 c = {lev} ==\n", t[t.level == lev].pivot(index=["model", "kind"], columns="data", values="txt").to_string())
    if "exp7" in todo:
        t, e = exp7()
        f = t[t.period.isin(["full", "2024-05..2025-06", "2025-07..2026-05"])]
        f = f.assign(txt=[f"{v:.2f}" + ("" if np.isnan(lo) else f" [{lo:.2f}, {hi:.2f}]") for v, lo, hi in zip(f.saving, f.lo, f.hi)])
        print(f.pivot(index="model", columns=["weeks", "period"], values="txt").to_string())
        print(t[~t.period.isin(["full", "2024-05..2025-06", "2025-07..2026-05"])].round(2).to_string(index=False))
        print(e.round(3).to_string(index=False))
    if "risk" in todo:
        print(risk().round(2).T.to_string())
    if "exp8" in todo:
        t = exp8()
        t["txt"] = [f"{v:.2f} [{lo:.2f}, {hi:.2f}] p={p:.3f}" for v, lo, hi, p in zip(t.saving, t.lo, t.hi, t.p)]
        for k in ("saving", "minus_monthly", "ewm_minus"):
            print(f"\n== {k} ==\n", t[t.kind == k].pivot(index="model", columns="data", values="txt").to_string())
    if "exp9" in todo:
        t = exp9()
        print(t[t.model.isin(["EWM14", "RECENT28"])].round(2).to_string(index=False))
    if "exp10" in todo:
        j, t, b = exp10()
        print(t.assign(txt=t.rho.round(2).astype(str) + np.where(t.p < 0.05, "", " n.s.")).pivot(
            index=["group", "metric"], columns="data", values="txt").to_string())
        print(b.sort_values("minus_ewm", ascending=False).groupby("data").head(5).round(3).to_string(index=False))
