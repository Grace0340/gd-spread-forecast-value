# -*- coding: utf-8 -*-
"""实验 7–10 共用：真实负荷 / 虚拟负荷下，把一组 τ 预测换成申报并逐日记账。

口径与实验 2、3 完全一致（月度滚动、D-4 负荷信息、LightGBM / 朴素 / 稳健朴素负荷预测、
训练期末 60 天正常日残差做决策表、申报范围 ±50%），只是把循环抽成函数，便于换数据、换 τ。
另含“取消回收”的两种反事实：
  cf  ：逐小时对称上限，q ∈ [(1−c)L̂, (1+c)L̂]，申报 u = 1 + c·sgn(2τ̂ − 1)；
  cfd ：逐小时范围同上，另加日电量上限 Σq ≤ κ·ΣL̂（κ = 1），按 τ̂ 从高到低把额度分给看涨时段
        （已知方向的参照按真实价差排序，即线性规划最优解）。
"""
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE.parent / d) for d in ("exp1", "exp2", "exp3")]
import exp2_real_load as X2  # noqa: E402

ROOT = Path(os.environ.get("SPOT_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = ROOT / "out"
HALF_LIVES = (7, 14, 28)
MAPE, SEEDS = 0.08, (0, 1, 2)


def hourly_gd(name):
    d = pd.read_csv(ROOT / "data" / name)
    d["dt"] = pd.to_datetime(d["date"] + " " + d["hour_hhmm"])
    return d.drop(columns=["date", "hour_hhmm"]).groupby("dt").mean(numeric_only=True)


def rules(s, idx, hist_end):
    """同一小时、滞后 7–62 天的价差规则；CLIM / HOUR 用 hist_end 之前的全部历史。与 exp3.tau_rules 同式。"""
    pos, neg = s.clip(lower=0), (-s).clip(lower=0)
    lagarr = lambda ser, k: ser.reindex(idx - pd.Timedelta(days=k)).to_numpy()
    P = np.vstack([lagarr(pos, k) for k in range(7, 63)])
    N = np.vstack([lagarr(neg, k) for k in range(7, 63)])
    h = s[s.index < hist_end].dropna()
    clim = h.clip(lower=0).sum() / h.abs().sum()
    hour = h.clip(lower=0).groupby(h.index.hour).sum() / h.abs().groupby(h.index.hour).sum()
    out = {"CLIM": np.full(len(idx), clim), "HOUR": hour.reindex(idx.hour).fillna(clim).to_numpy()}
    with np.errstate(invalid="ignore", divide="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        p, n = np.nanmean(P[:28], 0), np.nanmean(N[:28], 0)
        out["RECENT28"] = np.where(p + n > 0, p / (p + n), clim)
        p, n = np.nansum(P, 0), np.nansum(N, 0)
        out["RECENT56"] = np.where(p + n > 0, p / (p + n), clim)
        for hl in HALF_LIVES:
            w = 0.5 ** (np.arange(P.shape[0]) / hl)
            p, n = np.nansum(P * w[:, None], 0), np.nansum(N * w[:, None], 0)
            out[f"EWM{hl}"] = np.where(p + n > 0, p / (p + n), clim)
    return out


def daily_cap_gain(score, s, Lhat, day, c, kappa=1.0):
    """日电量上限下相对 q = L̂ 的逐小时收益。score > 0 的时段按 score 从高到低抬到上限，直到额度用完；
    score 并列的时段按预测电量均分额度（否则全天同一 τ̂ 的预测会被任意地偏向某些时段）。"""
    out = np.zeros(len(s))
    for d in np.unique(day):
        i = np.flatnonzero(day == d)
        L, sc = Lhat[i], np.round(score[i], 12)
        q = np.where(sc == 0, L, (1 - c) * L)
        budget = kappa * L.sum() - q.sum()
        for v in np.unique(sc[sc > 0])[::-1]:
            if budget <= 0:
                break
            j = sc == v
            add = min(2 * c * L[j].sum(), budget)
            q[j] += add * L[j] / L[j].sum()
            budget -= add
        out[i] = s[i] * (q - L)
    return out


def evaluate(name, df, index, months, s_ser, tau_fn, seed_key, load_models=("LGB", "NAIVE", "SNAIVE"),
             daily_lams=(0.05,), monthly=True, cf_levels=(), sign_fn=None, tag=None, cf_kappas=()):
    """返回 dict(monthly=[...], daily=[DataFrame], cf=[DataFrame], acc=[...])。tag 为附加标识列（dict）。
    cf_kappas：日电量上限放宽到 κ·ΣL̂ 的各个 κ（实验 12），记为 kind = cfd_k{κ:.2f}；默认只算 κ = 1（kind = cfd）。"""
    tag = tag or {}
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    valid_from = index.min() + pd.Timedelta(days=35)
    out = dict(monthly=[], daily=[], cf=[], acc=[])
    lams = X2.LAMBDAS if monthly else sorted(set(daily_lams) | set(cf_levels))
    for mon in months:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_m = (index >= valid_from) & (index < tr_end)
        fit_m = tr_m & (index < tr_end - pd.Timedelta(days=X2.VAL_DAYS))
        val_m = tr_m & ~fit_m
        te_m = (index >= t0) & (index < t1)
        tr, fit, val, te = df[tr_m].dropna(subset=["L"]), df[fit_m].dropna(subset=["L"]), df[val_m], df[te_m]
        if len(te) == 0:
            continue
        val_norm = ~val.special.to_numpy().astype(bool)
        fc = {}
        if "LGB" in load_models:
            fc["LGB"] = (val.L.to_numpy() / X2.fit_predict(fit, val) - 1, X2.fit_predict(tr, te))
        if "NAIVE" in load_models:
            fc["NAIVE"] = (val.L.to_numpy() / val.lag7.to_numpy() - 1, te.lag7.to_numpy())
        if "SNAIVE" in load_models:
            fc["SNAIVE"] = (val.L.to_numpy() / val.snaive.to_numpy() - 1, te.snaive.to_numpy())
        s_te = s_ser.reindex(te.index).to_numpy()
        L_te = te.L.to_numpy()
        normal = ~te.special.to_numpy().astype(bool)
        days = te.index.normalize()
        tau = dict(tau_fn(te.index, tr_end))
        tau["SIGN_ORACLE"] = (s_te > 0).astype(float)
        sgn = sign_fn(te.index) if sign_fn else {}
        for lm, (e_val, Lhat) in fc.items():
            e_val = np.clip(e_val[np.isfinite(e_val) & val_norm], -0.9, 3.0)
            u0 = np.clip(1 + np.median(e_val), X2.UG[0], X2.UG[-1])
            ok_all = np.isfinite(Lhat) & np.isfinite(L_te) & np.isfinite(s_te) & (Lhat > 0)
            ok_n = ok_all & normal
            for sub, ok in (("NORMAL", ok_n), ("ALLDAYS", ok_all)):
                if ok.any():
                    out["acc"].append(dict(tag, data=name, month=str(mon), load_model=lm, subset=sub,
                                           wape=float(np.sum(np.abs(L_te[ok] - Lhat[ok])) / np.sum(L_te[ok])),
                                           bias=float(np.sum(L_te[ok] - Lhat[ok]) / np.sum(L_te[ok])),
                                           corr=float(np.corrcoef(L_te[ok] / Lhat[ok] - 1, s_te[ok])[0, 1]),
                                           L_sum=float(L_te[ok].sum()), n=int(ok.sum())))
            for lam in lams:
                table = X2.u_table(e_val, lam, rng)
                g_or = L_te * s_te + lam * L_te * np.abs(s_te)
                bids = {m: np.interp(np.clip(t, 0, 1), X2.TG, table) for m, t in tau.items()}
                bids["SIGN_ORACLE"] = np.where(s_te > 0, X2.UG[-1], X2.UG[0])
                bids["LOAD_ONLY"] = np.full(len(te), u0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    bids["LOAD_ORACLE"] = np.clip(L_te / Lhat, X2.UG[0], X2.UG[-1])
                for m, sg in sgn.items():
                    bids[m] = u0 * (1 + lam * sg)
                exc = {m: g_or - X2.gain(u * Lhat, L_te, s_te, lam) for m, u in bids.items()}
                if monthly:
                    for m, e in exc.items():
                        for sub, ok in (("NORMAL", ok_n), ("ALLDAYS", ok_all)):
                            out["monthly"].append((name, lm, m, lam, sub, str(mon), float(e[ok].sum()),
                                                   float(L_te[ok].sum())))
                if lam in daily_lams and ok_all.any():
                    for m, e in exc.items():
                        dd = pd.DataFrame({"day": days[ok_all], "exc": e[ok_all], "L": L_te[ok_all],
                                           "special": ~normal[ok_all]}).groupby("day").agg(
                            exc=("exc", "sum"), L=("L", "sum"), special=("special", "max"))
                        out["daily"].append(pd.DataFrame(dict(tag, data=name, load_model=lm, model=m, lam=lam,
                                                              day=dd.index, exc=dd.exc.to_numpy(), L=dd.L.to_numpy(),
                                                              special=dd.special.to_numpy())))
                if lm == "LGB" and lam in cf_levels and ok_n.any():
                    dn = days[ok_n]
                    Ln, sn, Lh = L_te[ok_n], s_te[ok_n], Lhat[ok_n]
                    code = dn.factorize()[0]

                    def add(kind, m, sav):
                        g = pd.DataFrame({"day": dn, "sav": sav, "L": Ln}).groupby("day").sum()
                        out["cf"].append(pd.DataFrame(dict(tag, data=name, kind=kind, level=lam, model=m, day=g.index,
                                                           sav=g.sav.to_numpy(), L=g.L.to_numpy())))

                    for m, t in tau.items():
                        t = np.asarray(t, float)[ok_n]
                        add("cur", m, (exc["LOAD_ONLY"] - exc[m])[ok_n])
                        add("cf", m, lam * sn * Lh * np.sign(2 * t - 1))
                        score = sn if m == "SIGN_ORACLE" else t - 0.5
                        add("cfd", m, daily_cap_gain(score, sn, Lh, code, lam))
                        for kap in cf_kappas:
                            add(f"cfd_k{kap:.2f}", m, daily_cap_gain(score, sn, Lh, code, lam, kappa=kap))
    return out


def make_eps(e_sys, mape, seed):
    z = np.random.default_rng(1000 + seed).standard_normal(len(e_sys))
    e0 = np.nan_to_num(e_sys)
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(np.abs(e0 + mid * z)) < mape else (lo, mid)
    return e0 + (lo + hi) / 2 * z


def evaluate_synth(tau_fn, lam=X2.BASE_LAM, months=X2.TEST_MONTHS):
    """虚拟负荷（MAPE 8%，三个噪声种子），全部日；复现实验 1b 的口径。tau_fn(idx, clim) → {模型: τ}。"""
    px = hourly_gd("legacy_settlement.csv")
    s = (px.real_time_price - px.day_ahead_price).rename("s")
    idx = s.index
    e_sys = (hourly_gd("boundary_actual.csv").load_actual_mw.reindex(idx)
             / hourly_gd("boundary_forecast_d1.csv").load_forecast_mw.reindex(idx) - 1).to_numpy()
    eps = {sd: make_eps(e_sys, MAPE, sd) for sd in SEEDS}
    rng = np.random.default_rng(20261130)
    valid_from = idx.min() + pd.Timedelta(days=35)
    rows = []
    for mon in months:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_m = (idx >= valid_from) & (idx < t0 - pd.Timedelta(days=6))
        te_m = (idx >= t0) & (idx < t1)
        s_tr, s_te = s.to_numpy()[tr_m], s.to_numpy()[te_m]
        clim = np.clip(s_tr, 0, None).sum() / np.abs(s_tr).sum()
        tau = tau_fn(idx[te_m], clim)
        days = idx[te_m].normalize()
        for sd in SEEDS:
            e_tr, L_te = eps[sd][tr_m], 1 + eps[sd][te_m]
            table = X2.u_table(e_tr, lam, rng)
            g_or = L_te * s_te + lam * L_te * np.abs(s_te)
            bids = {k: np.interp(np.clip(v, 0, 1), X2.TG, table) for k, v in tau.items()}
            bids["LOAD_ONLY"] = np.full(len(s_te), 1 + np.median(e_tr))
            for k, u in bids.items():
                g = pd.DataFrame({"day": days, "exc": g_or - X2.gain(u, L_te, s_te, lam)}).groupby("day").exc.agg(
                    ["sum", "count"])
                rows.append(pd.DataFrame({"data": "SYN", "load_model": "SYN", "model": k, "lam": lam, "seed": sd,
                                          "day": g.index, "exc": g["sum"].to_numpy(), "L": g["count"].to_numpy(),
                                          "special": False}))
    d = pd.concat(rows, ignore_index=True)
    return d.groupby(["data", "load_model", "model", "lam", "day", "special"], as_index=False)[["exc", "L"]].mean()


def eweld_frames(shifts, index):
    """EWELD 合格用户（覆盖率 ≥ 95%）及其补缺后的逐小时负荷；返回 {weeks: (Xf, elig, sec)}。"""
    X, sec = X2.load_eweld()
    res = {}
    for weeks in shifts:
        lo = index.min() - pd.Timedelta(weeks=weeks) - pd.Timedelta(days=40)
        hi = index.max() - pd.Timedelta(weeks=weeks)
        W = X.loc[lo:hi]
        cov = W.notna().mean()
        elig = cov[(cov >= 0.95) & (W.mean() > 0)].index.to_list()
        res[weeks] = (X2.fill_gaps(X.loc[lo - pd.Timedelta(days=30):hi, elig]), elig, sec)
    return res
