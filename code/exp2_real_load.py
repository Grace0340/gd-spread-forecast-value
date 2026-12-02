# -*- coding: utf-8 -*-
"""实验 2：用真实工商业用户负荷（EWELD）拼成售电公司组合，替换虚拟负荷，重估价差预测的决策价值。

负荷：EWELD 386 个华南工商业用户（Liu et al., Sci. Data 2023, CC BY 4.0），整周平移到 GD-Spot 价格期
（主：260 周，即 2020-01 ~ 2021-05；稳健性：208 周，即 2021-01 ~ 2022-05），保留星期与小时结构。
负荷预测：售电公司在 D-1 申报时只能用 D-4 及以前的计量数据（电网 D+3 推送），
LightGBM（L1，直接预测负荷水平，含春节距离等原始日历特征）、朴素法（上周同时刻）、
稳健朴素法（前 1/2/3 周同时刻的中位数）三种；决策所需的误差分布取训练期末 60 天正常日的样本外残差。
评价分两种口径：NORMAL 剔除原始日历的特殊日（春节 -7..+21 天、其他法定假日前后 2 天），ALLDAYS 为全部日。
价差侧：直接读取实验 1 / 1b 保存的各模型逐小时 τ。
"""
import argparse
import os
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import chinese_calendar as cc
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SPOT_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = ROOT / "out"
LAMBDAS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
BASE_LAM = float(os.environ.get("SPOT_LAM", "0.2"))
VAL_DAYS = 60
TEST_MONTHS = pd.period_range("2025-07", "2026-05", freq="M")
UG = np.linspace(0.5, 1.5, 1001)
TG = np.linspace(0.0, 1.0, 401)
TAU_MODELS = ["CLIM", "RECENT28", "RECENT56", "EWM14", "SEL_DEC", "SEL_BRIER", "SEL_AUC", "SEL_WACC",
              "ENS_R28_SELDEC", "LGB_PM", "LGB_WCLS", "MLP_WCLS"]


def gain(q, L, s, lam):
    return np.where(s > 0, s * np.minimum(q, (1 + lam) * L), s * np.maximum(q, (1 - lam) * L))


def u_table(eps, lam, rng):
    e = eps if len(eps) <= 6000 else rng.choice(eps, 6000, replace=False)
    L = 1 + e
    A = np.minimum(UG[:, None], (1 + lam) * L[None, :]).mean(1)
    B = np.maximum(UG[:, None], (1 - lam) * L[None, :]).mean(1)
    return UG[(TG[:, None] * A[None, :] - (1 - TG)[:, None] * B[None, :]).argmax(1)]


def load_prices():
    p1 = pd.read_csv(OUT / "exp1_pred.csv.gz", parse_dates=["dt"])
    p1b = pd.read_csv(OUT / "exp1b_pred.csv.gz", parse_dates=["dt"])
    keep1 = ["dt", "tau_LGB_PM", "tau_LGB_WCLS", "tau_MLP_WCLS"]
    keep1b = ["dt", "s"] + [f"tau_{m}" for m in TAU_MODELS if f"tau_{m}" in p1b.columns]
    return p1b[keep1b].merge(p1[keep1], on="dt").set_index("dt")


def load_eweld():
    z = np.load(ROOT / "data" / "eweld_hourly.npz", allow_pickle=False)
    t = z["time"]
    unit = "ns" if t.max() > 1e17 else "us" if t.max() > 1e14 else "s"
    idx = pd.to_datetime(t, unit=unit)
    return pd.DataFrame(z["X"], index=idx, columns=z["users"]), pd.Series(z["section"], index=z["users"])


def native_calendar(native_idx):
    """原始日历：工作日、法定假日、距春节天数、特殊日（春节 -7..+21 天，其他法定假日前后 2 天）。"""
    days = pd.date_range(native_idx.min().normalize() - pd.Timedelta(days=60),
                         native_idx.max().normalize() + pd.Timedelta(days=60), freq="D")
    work = pd.Series([int(cc.is_workday(d.date())) for d in days], index=days)
    names = pd.Series([cc.get_holiday_detail(d.date())[1] for d in days], index=days)
    hol = (names.notna() & (work == 0)).astype(int)
    sf_days = days[(names == "Spring Festival").to_numpy()]
    sf_first = pd.DatetimeIndex(sorted({d for d in sf_days if (d - pd.Timedelta(days=1)) not in sf_days}))
    sf_dist = pd.Series(99, index=days)
    special = pd.Series(False, index=days)
    for d0 in sf_first:
        dist = (days - d0).days
        sf_dist = sf_dist.where(np.abs(sf_dist) <= np.abs(dist), dist)
        special |= (dist >= -7) & (dist <= 21)
    other = days[(hol == 1).to_numpy() & (names != "Spring Festival").to_numpy()]
    for d0 in other:
        special |= (days >= d0 - pd.Timedelta(days=2)) & (days <= d0 + pd.Timedelta(days=2))
    sf_dist = sf_dist.clip(-30, 30)
    nd = native_idx.normalize()
    return (work.reindex(nd).to_numpy(), hol.reindex(nd).to_numpy(), sf_dist.reindex(nd).to_numpy(),
            special.reindex(nd).to_numpy(), hol)


def build_load_frame(L_native, weeks, gd_index):
    """L_native：组合在 EWELD 原始时间上的逐小时负荷。返回以 GD 时间为索引的特征表。"""
    shift = pd.Timedelta(weeks=weeks)
    native_idx = gd_index - shift
    L = L_native.reindex(native_idx).to_numpy()
    df = pd.DataFrame({"L": L}, index=gd_index)
    ser = pd.Series(L, index=gd_index)
    lag = lambda k: ser.reindex(gd_index - pd.Timedelta(days=k)).to_numpy()
    for k in (4, 5, 6, 7, 14, 21, 28):
        df[f"lag{k}"] = lag(k)
    day_mean = ser.groupby(gd_index.normalize()).transform("mean")
    dm = lambda k: day_mean.reindex(gd_index - pd.Timedelta(days=k)).to_numpy()
    df["lvl"] = np.nanmean(np.vstack([dm(k) for k in range(4, 11)]), axis=0)
    df["lvl_h"] = np.nanmean(np.vstack([lag(k) for k in range(4, 11)]), axis=0)
    df["dmean4"], df["dmean7"] = dm(4), dm(7)
    work, hol, sf_dist, special, hol_day = native_calendar(native_idx)
    df["work"], df["hol"], df["sf_dist"], df["special"] = work, hol, sf_dist, special
    df["work_l7"] = pd.Series(work, index=gd_index).reindex(gd_index - pd.Timedelta(days=7)).to_numpy()
    nd = native_idx.normalize()
    df["hol_cnt"] = sum(hol_day.reindex(nd - pd.Timedelta(days=k)).to_numpy() for k in range(4, 11))
    df["hour"], df["dow"] = gd_index.hour, gd_index.dayofweek
    doy = native_idx.dayofyear.to_numpy()
    df["doy_s"], df["doy_c"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["snaive"] = np.nanmedian(np.vstack([df.lag7, df.lag14, df.lag21]), axis=0)
    return df


FEATS = ["lag4", "lag5", "lag6", "lag7", "lag14", "lag21", "lag28", "lvl", "lvl_h", "dmean4", "dmean7",
         "work", "hol", "work_l7", "sf_dist", "hol_cnt", "hour", "dow", "doy_s", "doy_c"]
LGB_P = dict(objective="l1", learning_rate=0.05, n_estimators=400, num_leaves=31, min_child_samples=30,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=2, verbose=-1)


def fit_predict(tr, te):
    m = lgb.LGBMRegressor(**LGB_P).fit(tr[FEATS], tr.L)
    lv = te.lvl.to_numpy()
    return np.clip(m.predict(te[FEATS]), 0.2 * lv, 3.0 * lv)


def run_portfolio(job):
    name, weeks, users, X, prices = job["name"], job["weeks"], job["users"], job["X"], job["prices"]
    rng = np.random.default_rng(zlib.crc32(f"{name}|{weeks}".encode()))
    Lnat = X[users].sum(axis=1)
    gd_index = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")
    df = build_load_frame(Lnat, weeks, gd_index)
    valid_from = gd_index.min() + pd.Timedelta(days=35)
    s_all = prices.s.reindex(gd_index).to_numpy()
    rows, daily, meta = [], [], []
    for mon in TEST_MONTHS:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_m = (gd_index >= valid_from) & (gd_index < tr_end)
        fit_m = tr_m & (gd_index < tr_end - pd.Timedelta(days=VAL_DAYS))
        val_m = tr_m & ~fit_m
        te_m = (gd_index >= t0) & (gd_index < t1)
        tr, fit, val, te = df[tr_m].dropna(subset=["L"]), df[fit_m].dropna(subset=["L"]), df[val_m], df[te_m]
        fc = {}
        v_hat = fit_predict(fit, val)
        t_hat = fit_predict(tr, te)
        val_norm = ~val.special.to_numpy().astype(bool)
        fc["LGB"] = (val.L.to_numpy() / v_hat - 1, t_hat)
        fc["NAIVE"] = (val.L.to_numpy() / val.lag7.to_numpy() - 1, te.lag7.to_numpy())
        fc["SNAIVE"] = (val.L.to_numpy() / val.snaive.to_numpy() - 1, te.snaive.to_numpy())
        s_te = s_all[te_m]
        L_te = te.L.to_numpy()
        normal = ~te.special.to_numpy().astype(bool)
        tau = {m: prices[f"tau_{m}"].reindex(te.index).to_numpy() for m in TAU_MODELS if f"tau_{m}" in prices}
        tau["SIGN_ORACLE"] = (s_te > 0).astype(float)
        days = te.index.normalize()
        for lm, (e_val, Lhat) in fc.items():
            e_val = e_val[np.isfinite(e_val) & val_norm]
            e_val = np.clip(e_val, -0.9, 3.0)
            ok_all = np.isfinite(Lhat) & np.isfinite(L_te) & np.isfinite(s_te) & (Lhat > 0)
            med = np.median(e_val)
            for sub, ok in (("NORMAL", ok_all & normal), ("ALLDAYS", ok_all)):
                meta.append(dict(portfolio=name, weeks=weeks, month=str(mon), load_model=lm, subset=sub,
                                 mape=float(np.mean(np.abs(L_te[ok] / Lhat[ok] - 1))),
                                 wape=float(np.sum(np.abs(L_te[ok] - Lhat[ok])) / np.sum(L_te[ok])),
                                 bias=float(np.sum(L_te[ok] - Lhat[ok]) / np.sum(L_te[ok])), n=int(ok.sum()),
                                 L_sum=float(L_te[ok].sum())))
            for lam in LAMBDAS:
                table = u_table(e_val, lam, rng)
                g_or = L_te * s_te + lam * L_te * np.abs(s_te)
                bids = {m: np.interp(np.clip(t, 0, 1), TG, table) for m, t in tau.items()}
                bids["SIGN_ORACLE"] = np.where(s_te > 0, UG[-1], UG[0])
                bids["LOAD_ONLY"] = np.full(len(te), np.clip(1 + med, UG[0], UG[-1]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    bids["LOAD_ORACLE"] = np.clip(L_te / Lhat, UG[0], UG[-1])
                for m, u in bids.items():
                    exc_all = g_or - gain(u * Lhat, L_te, s_te, lam)
                    for sub, ok in (("NORMAL", ok_all & normal), ("ALLDAYS", ok_all)):
                        rows.append((name, weeks, lm, m, lam, sub, str(mon), float(exc_all[ok].sum()),
                                     float(L_te[ok].sum())))
                    if lam == BASE_LAM and lm in ("LGB", "SNAIVE"):
                        ok = ok_all
                        dd = pd.DataFrame({"day": days[ok], "exc": exc_all[ok], "L": L_te[ok],
                                           "special": ~normal[ok]}).groupby("day").agg(
                            exc=("exc", "sum"), L=("L", "sum"), special=("special", "max"))
                        daily.append(pd.DataFrame({"portfolio": name, "weeks": weeks, "load_model": lm, "model": m,
                                                   "day": dd.index, "exc": dd.exc.to_numpy(), "L": dd.L.to_numpy(),
                                                   "special": dd.special.to_numpy()}))
    return rows, (pd.concat(daily) if daily else None), meta


def fill_gaps(X):
    Y = X.copy()
    for k in (168, 336, 24):
        Y = Y.fillna(Y.shift(k))
    return Y.interpolate(limit=6, limit_direction="both")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=12)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    t_start = time.time()
    prices = load_prices()
    X, sec = load_eweld()
    jobs = []
    rng = np.random.default_rng(20261130)
    for weeks in (260, 208):
        lo = pd.Timestamp("2025-01-01") - pd.Timedelta(weeks=weeks) - pd.Timedelta(days=40)
        hi = pd.Timestamp("2026-05-23 23:00") - pd.Timedelta(weeks=weeks)
        W = X.loc[lo:hi]
        cov = W.notna().mean()
        elig = cov[(cov >= 0.95) & (W.mean() > 0)].index.to_list()
        Xf = fill_gaps(X.loc[lo - pd.Timedelta(days=30):hi, elig])
        mfg = [u for u in elig if sec[u] == "C"]
        srv = [u for u in elig if sec[u] != "C"]
        base = [("ALL", elig), ("MFG", mfg), ("SERV", srv)]
        for size in (10, 30, 100):
            for d in range(args.draws):
                base.append((f"R{size}_{d:02d}", list(rng.choice(elig, size, replace=False))))
        for name, users in base:
            jobs.append(dict(name=name, weeks=weeks, users=users, X=Xf, prices=prices))
        print(f"[weeks={weeks}] 合格用户 {len(elig)}（制造业 {len(mfg)}，服务等 {len(srv)}），组合 {len(base)} 个", flush=True)

    rows, dailies, metas = [], [], []
    with Pool(args.procs) as pool:
        for i, (r, d, m) in enumerate(pool.imap_unordered(run_portfolio, jobs)):
            rows += r
            metas += m
            if d is not None:
                dailies.append(d)
            if i % 10 == 9:
                print(f"  完成 {i + 1}/{len(jobs)}，用时 {time.time() - t_start:.0f}s", flush=True)

    res = pd.DataFrame(rows, columns=["portfolio", "weeks", "load_model", "model", "lam", "subset", "month", "exc", "L"])
    meta = pd.DataFrame(metas)
    daily = pd.concat(dailies, ignore_index=True)
    res.to_csv(OUT / "exp2_results.csv.gz", index=False)
    meta.to_csv(OUT / "exp2_loadacc.csv.gz", index=False)
    daily.to_csv(OUT / "exp2_daily.csv.gz", index=False)
    print(f"完成，用时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
