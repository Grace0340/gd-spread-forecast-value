# -*- coding: utf-8 -*-
"""实验 5：EWM 半衰期敏感性（回应“EWM-14d 是否事后挑选”的质疑）。

同一次运行中，半衰期 7 / 10 / 14 / 21 / 28 天的 EWM 规则与 Recent-28d、Recent-56d 共用同一负荷预测与决策表，
只换 τ。三套数据与正文口径一致（λ0 = 5%，r = ±50%，LightGBM 负荷）：
  SYN   虚拟负荷（MAPE 8%，种子 0/1/2 取平均，全部日），复现实验 1b 的设计；
  EW260 / EW208  EWELD 全部合格用户，平移 260 / 208 周，正常日（实验 2）；
  GD-ALL14 / GD-EQ14  2024 同期 14 户合计 / 等权，正常日（实验 3）。
区间为移动块自助法 95% 区间（块长 7 日，2000 次）。结果写入 OUT/exp5_halflife.csv 与逐日 OUT/exp5_daily.csv.gz。

运行：set SPOT_ROOT=<含 data/ 与 out/ 的目录>; python exp5_halflife.py
  data/{legacy_settlement,boundary_forecast_d1,boundary_actual}.csv
  data/eweld_hourly.npz
  data/dataset0/Dataset/...
"""
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "exp2"), str(HERE.parent / "exp3")]
import exp2_real_load as X2  # noqa: E402
import exp3_concurrent as X3  # noqa: E402

ROOT = Path(os.environ.get("SPOT_ROOT", str(Path(__file__).resolve().parents[1])))
GD = ROOT / "data"
OUT = ROOT / "out"
HALF_LIVES = (7, 10, 14, 21, 28)
LAM = X2.BASE_LAM
MAPE, SEEDS = 0.08, (0, 1, 2)
GD_INDEX = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")
BLOCK = 7
DAILY = []


def hourly(name):
    d = pd.read_csv(GD / name)
    d["dt"] = pd.to_datetime(d["date"] + " " + d["hour_hhmm"])
    return d.drop(columns=["date", "hour_hhmm"]).groupby("dt").mean(numeric_only=True)


def rules(s, idx, clim):
    """s：逐小时价差（索引为负荷时间）。返回各规则在 idx 上的 τ（同一小时、滞后 7–62 天）。"""
    pos, neg = s.clip(lower=0), (-s).clip(lower=0)
    lagarr = lambda ser, k: ser.reindex(idx - pd.Timedelta(days=k)).to_numpy()
    P = np.vstack([lagarr(pos, k) for k in range(7, 63)])
    N = np.vstack([lagarr(neg, k) for k in range(7, 63)])
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        p, n = np.nanmean(P[:28], 0), np.nanmean(N[:28], 0)
        out["RECENT28"] = np.where(p + n > 0, p / (p + n), clim)
        p, n = np.nansum(P, 0), np.nansum(N, 0)
        out["RECENT56"] = np.where(p + n > 0, p / (p + n), clim)
        for hl in HALF_LIVES:
            w = 0.5 ** (np.arange(P.shape[0]) / hl)
            p, n = np.nansum(P * w[:, None], 0), np.nansum(N * w[:, None], 0)
            out[f"EWM{hl}"] = np.where(p + n > 0, p / (p + n), clim)
    return out


def evaluate(day_rows, label):
    """day_rows：DataFrame(model, day, exc, n)。返回相对 LOAD_ONLY 的节省与按日自助法区间。"""
    piv = day_rows.pivot_table(index="day", columns="model", values="exc", aggfunc="sum").sort_index()
    n = day_rows[day_rows.model == "LOAD_ONLY"].groupby("day").n.sum().reindex(piv.index).to_numpy()
    DAILY.append(piv.assign(n=n, data=label))
    T = len(piv)
    starts = np.random.default_rng(7).integers(0, T - BLOCK + 1, size=(2000, -(-T // BLOCK)))
    bidx = (starts[:, :, None] + np.arange(BLOCK)).reshape(2000, -1)[:, :T]
    res = []
    for m in piv.columns:
        if m == "LOAD_ONLY":
            continue
        d = (piv.LOAD_ONLY - piv[m]).to_numpy()
        v = d[bidx].sum(1) / n[bidx].sum(1)
        res.append(dict(data=label, model=m, saving=d.sum() / n.sum(),
                        lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
    return res


def run_synthetic():
    px = hourly("legacy_settlement.csv")
    s = (px.real_time_price - px.day_ahead_price).rename("s")
    idx = s.index
    f_load = hourly("boundary_forecast_d1.csv").load_forecast_mw.reindex(idx)
    la = hourly("boundary_actual.csv").load_actual_mw.reindex(idx)
    e_sys = (la / f_load - 1).to_numpy()
    eps = {sd: make_eps(e_sys, MAPE, sd) for sd in SEEDS}
    rng = np.random.default_rng(20261130)
    valid_from = idx.min() + pd.Timedelta(days=35)
    rows = []
    for mon in X2.TEST_MONTHS:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_m = (idx >= valid_from) & (idx < tr_end)
        te_m = (idx >= t0) & (idx < t1)
        s_tr, s_te = s.to_numpy()[tr_m], s.to_numpy()[te_m]
        clim = np.clip(s_tr, 0, None).sum() / np.abs(s_tr).sum()
        tau = rules(s, idx[te_m], clim)
        days = idx[te_m].normalize()
        for sd in SEEDS:
            e_tr, L_te = eps[sd][tr_m], 1 + eps[sd][te_m]
            table = X2.u_table(e_tr, LAM, rng)
            g_or = L_te * s_te + LAM * L_te * np.abs(s_te)
            bids = {k: np.interp(np.clip(v, 0, 1), X2.TG, table) for k, v in tau.items()}
            bids["LOAD_ONLY"] = np.full(len(s_te), 1 + np.median(e_tr))
            for k, u in bids.items():
                exc = g_or - X2.gain(u, L_te, s_te, LAM)
                g = pd.DataFrame({"day": days, "exc": exc}).groupby("day").exc.agg(["sum", "count"])
                rows.append(pd.DataFrame({"model": k, "day": g.index, "exc": g["sum"].to_numpy(),
                                          "n": g["count"].to_numpy()}))
    return evaluate(pd.concat(rows), "SYN")


def make_eps(e_sys, mape, seed):
    z = np.random.default_rng(1000 + seed).standard_normal(len(e_sys))
    e0 = np.nan_to_num(e_sys)
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(np.abs(e0 + mid * z)) < mape else (lo, mid)
    return e0 + (lo + hi) / 2 * z


def run_real(name, seed_key, df, s_ser, index):
    """与实验 2/3 相同的月度滚动、LightGBM 负荷预测与决策表；只评价 LGB、正常日、λ0 = 5%。"""
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    valid_from = index.min() + pd.Timedelta(days=35)
    rows = []
    for mon in (X3.TEST_MONTHS if index[0].year == 2024 else X2.TEST_MONTHS):
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_m = (index >= valid_from) & (index < tr_end)
        fit_m = tr_m & (index < tr_end - pd.Timedelta(days=X2.VAL_DAYS))
        val_m = tr_m & ~fit_m
        te_m = (index >= t0) & (index < t1)
        tr, fit, val, te = df[tr_m].dropna(subset=["L"]), df[fit_m].dropna(subset=["L"]), df[val_m], df[te_m]
        val_norm = ~val.special.to_numpy().astype(bool)
        e_val = val.L.to_numpy() / X2.fit_predict(fit, val) - 1
        e_val = np.clip(e_val[np.isfinite(e_val) & val_norm], -0.9, 3.0)
        Lhat, L_te = X2.fit_predict(tr, te), te.L.to_numpy()
        s_te = s_ser.reindex(te.index).to_numpy()
        h = s_ser[s_ser.index < tr_end].dropna()
        clim = h.clip(lower=0).sum() / h.abs().sum()
        tau = rules(s_ser, te.index, clim)
        table = None
        for lam in X2.LAMBDAS:
            t = X2.u_table(e_val, lam, rng)
            if lam == LAM:
                table = t
        ok = np.isfinite(Lhat) & np.isfinite(L_te) & np.isfinite(s_te) & (Lhat > 0) & ~te.special.to_numpy().astype(bool)
        g_or = L_te * s_te + LAM * L_te * np.abs(s_te)
        bids = {k: np.interp(np.clip(v, 0, 1), X2.TG, table) for k, v in tau.items()}
        bids["LOAD_ONLY"] = np.full(len(te), np.clip(1 + np.median(e_val), X2.UG[0], X2.UG[-1]))
        days = te.index.normalize()
        for k, u in bids.items():
            exc = g_or - X2.gain(u * Lhat, L_te, s_te, LAM)
            g = pd.DataFrame({"day": days[ok], "exc": exc[ok], "L": L_te[ok]}).groupby("day").sum()
            rows.append(pd.DataFrame({"model": k, "day": g.index, "exc": g.exc.to_numpy(), "n": g.L.to_numpy()}))
    return evaluate(pd.concat(rows), name)


def main():
    t0 = time.time()
    res = run_synthetic()
    print(f"[SYN] {time.time() - t0:.0f}s", flush=True)

    px = hourly("legacy_settlement.csv")
    s_gd = (px.real_time_price - px.day_ahead_price).reindex(GD_INDEX)
    X, _ = X2.load_eweld()
    for weeks in (260, 208):
        lo = pd.Timestamp("2025-01-01") - pd.Timedelta(weeks=weeks) - pd.Timedelta(days=40)
        hi = pd.Timestamp("2026-05-23 23:00") - pd.Timedelta(weeks=weeks)
        W = X.loc[lo:hi]
        cov = W.notna().mean()
        elig = cov[(cov >= 0.95) & (W.mean() > 0)].index.to_list()
        Xf = X2.fill_gaps(X.loc[lo - pd.Timedelta(days=30):hi, elig])
        df = X2.build_load_frame(Xf[elig].sum(axis=1), weeks, GD_INDEX)
        res += run_real(f"EW{weeks}", f"ALL|{weeks}", df, s_gd, GD_INDEX)
        print(f"[EW{weeks}] {len(elig)} users, {time.time() - t0:.0f}s", flush=True)

    U, full = X3.load_users()
    s24 = X3.load_spread().reindex(X3.IDX)
    for name, L in (("ALL14", U.sum(axis=1)), ("EQ14", (U / U.mean()).sum(axis=1))):
        df = X2.build_load_frame(L, 0, X3.IDX)
        res += run_real(f"GD-{name}", name, df, s24, X3.IDX)
        print(f"[GD-{name}] {time.time() - t0:.0f}s", flush=True)

    out = pd.DataFrame(res)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "exp5_halflife.csv", index=False)
    pd.concat(DAILY).rename_axis("day").reset_index().to_csv(OUT / "exp5_daily.csv.gz", index=False)
    order = ["RECENT28", "RECENT56"] + [f"EWM{h}" for h in HALF_LIVES]
    tab = out.assign(txt=lambda d: d.saving.map("{:.2f}".format) + " [" + d.lo.map("{:.2f}".format) + ", "
                     + d.hi.map("{:.2f}".format) + "]").pivot(index="model", columns="data", values="txt")
    pd.set_option("display.width", 250)
    print(tab.loc[order, ["SYN", "EW260", "EW208", "GD-ALL14", "GD-EQ14"]].to_string())
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
