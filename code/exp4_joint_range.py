# -*- coding: utf-8 -*-
"""实验 4：利用负荷误差—价差相关性（联合决策表）与申报范围敏感性。

决策表两种：
  IND   假设负荷误差 ε 与价差 s 独立，用验证期 ε 的经验分布（实验 2/3 的做法）；
  JOINT 用验证期 (ε, s) 联合样本：按 s 的正负拆成两组，组内按 |s| 加权，
        u*(τ) = argmax τ·A⁺(u) − (1−τ)·B⁻(u)，A⁺/B⁻ 分别为 s>0 / s<0 组的加权期望。
        只用申报时已知的价差（早于月初 8 天）。
申报范围：u ∈ [1−r, 1+r]，r ∈ {0.1, 0.2, 0.5}。

数据：
  gd2024  广东 14 户同期负荷（实验 3），配对 SYNC 与 D-28（安慰剂）；
  eweld   EWELD 平移 260 / 208 周（实验 2），本身即错期配对（安慰剂）。
价格规则统一用滞后价差重算（CLIM、RECENT28、EWM14），另有已知价差方向与负荷全知两个参照。
"""
import argparse
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_real_load as X2  # noqa: E402
import exp3_concurrent as E3  # noqa: E402

OUT = X2.OUT
LAMBDAS = [0.0, 0.02, 0.05, 0.10, 0.20]
RANGES = [0.1, 0.2, 0.5]
TG = X2.TG
DAILY_PORTS = {"ALL14", "EQ14", "ALL"}
DAILY_MODELS = {"LOAD_ONLY", "RECENT28", "EWM14", "SIGN_ORACLE"}


def tables(e_ind, e_j, s_j, lam, r, rng):
    ug = np.linspace(1 - r, 1 + r, 401)
    e = e_ind if len(e_ind) <= 6000 else rng.choice(e_ind, 6000, replace=False)
    L = 1 + e
    A = np.minimum(ug[:, None], (1 + lam) * L[None, :]).mean(1)
    B = np.maximum(ug[:, None], (1 - lam) * L[None, :]).mean(1)
    t_ind = ug[(TG[:, None] * A[None, :] - (1 - TG)[:, None] * B[None, :]).argmax(1)]
    pos, neg = s_j > 0, s_j < 0
    if pos.sum() < 50 or neg.sum() < 50:
        return ug, t_ind, t_ind
    Lp, wp = 1 + e_j[pos], s_j[pos] / s_j[pos].sum()
    Ln, wn = 1 + e_j[neg], -s_j[neg] / (-s_j[neg]).sum()
    Ap = (np.minimum(ug[:, None], (1 + lam) * Lp[None, :]) * wp[None, :]).sum(1)
    Bn = (np.maximum(ug[:, None], (1 - lam) * Ln[None, :]) * wn[None, :]).sum(1)
    t_j = ug[(TG[:, None] * Ap[None, :] - (1 - TG)[:, None] * Bn[None, :]).argmax(1)]
    return ug, t_ind, t_j


def evaluate(job):
    """job: name, data, df(负荷特征表, 索引为价格时间), pairs{配对名: s 序列(同索引)}, months, hist_from"""
    name, data, df, pairs, months = job["name"], job["data"], job["df"], job["pairs"], job["months"]
    idx = df.index
    rng = np.random.default_rng(zlib.crc32(f"{data}|{name}".encode()))
    valid_from = idx.min() + pd.Timedelta(days=35)
    rows, daily = [], []
    for mon in months:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_m = (idx >= valid_from) & (idx < tr_end)
        fit_m = tr_m & (idx < tr_end - pd.Timedelta(days=X2.VAL_DAYS))
        val_m = tr_m & ~fit_m
        te_m = (idx >= t0) & (idx < t1)
        tr, fit, val, te = df[tr_m].dropna(subset=["L"]), df[fit_m].dropna(subset=["L"]), df[val_m], df[te_m]
        if len(fit) < 24 * 20 or te.L.notna().sum() == 0:
            continue
        val_norm = ~val.special.to_numpy().astype(bool)
        known = (val.index < t0 - pd.Timedelta(days=8))
        fc = {"LGB": (val.L.to_numpy() / X2.fit_predict(fit, val) - 1, X2.fit_predict(tr, te)),
              "SNAIVE": (val.L.to_numpy() / val.snaive.to_numpy() - 1, te.snaive.to_numpy())}
        L_te = te.L.to_numpy()
        normal = ~te.special.to_numpy().astype(bool)
        days = te.index.normalize()
        for lm, (e_val, Lhat) in fc.items():
            ok_e = np.isfinite(e_val) & val_norm
            e_ind = np.clip(e_val[ok_e], -0.9, 3.0)
            med = np.median(e_ind)
            for pk, s_ser in pairs.items():
                s_val = s_ser.reindex(val.index).to_numpy()
                okj = ok_e & known & np.isfinite(s_val)
                e_j, s_j = np.clip(e_val[okj], -0.9, 3.0), s_val[okj]
                s_te = s_ser.reindex(te.index).to_numpy()
                ok = np.isfinite(Lhat) & np.isfinite(L_te) & np.isfinite(s_te) & (Lhat > 0) & normal
                if ok.sum() == 0:
                    continue
                hist = s_ser[s_ser.index >= job["hist_from"]]
                tau = {k: v for k, v in E3.tau_rules(hist, te.index, tr_end).items() if k in ("CLIM", "RECENT28", "EWM14")}
                tau["SIGN_ORACLE"] = (s_te > 0).astype(float)
                for lam in LAMBDAS:
                    g_or = L_te * s_te + lam * L_te * np.abs(s_te)
                    for r in RANGES:
                        ug, t_ind, t_j = tables(e_ind, e_j, s_j, lam, r, rng)
                        base = {"LOAD_ONLY": np.full(len(te), np.clip(1 + med, ug[0], ug[-1]))}
                        with np.errstate(divide="ignore", invalid="ignore"):
                            base["LOAD_ORACLE"] = np.clip(L_te / Lhat, ug[0], ug[-1])
                        for tb, table in (("IND", t_ind), ("JOINT", t_j)):
                            bids = dict(base)
                            bids.update({m: np.interp(np.clip(t, 0, 1), TG, table) for m, t in tau.items()})
                            bids["SIGN_ORACLE"] = np.where(s_te > 0, ug[-1], ug[0])
                            for m, u in bids.items():
                                exc = (g_or - X2.gain(u * Lhat, L_te, s_te, lam))[ok]
                                rows.append((data, pk, name, lm, tb, r, m, lam, str(mon), float(exc.sum()), float(L_te[ok].sum())))
                                if (lam == X2.BASE_LAM and lm == "LGB" and name in DAILY_PORTS and m in DAILY_MODELS):
                                    dd = pd.DataFrame({"day": days[ok], "exc": exc, "L": L_te[ok]}).groupby("day").sum()
                                    daily.append(pd.DataFrame({"data": data, "pairing": pk, "portfolio": name, "table": tb,
                                                               "range": r, "model": m, "day": dd.index,
                                                               "exc": dd.exc.to_numpy(), "L": dd.L.to_numpy()}))
    return rows, (pd.concat(daily) if daily else None)


def jobs_gd2024(draws):
    X, full = E3.load_users()
    s = E3.load_spread()
    pairs = {k: s.reindex(E3.IDX + pd.Timedelta(days=d)).set_axis(E3.IDX) for k, d in (("SYNC", 0), ("D-28", -28))}
    rng = np.random.default_rng(20261130)
    ports = [("ALL14", X.sum(axis=1)), ("EQ14", (X / X.mean()).sum(axis=1))] + [(f"U_{u}", X[u]) for u in full]
    for size in (5, 10):
        for d in range(draws):
            ports.append((f"R{size}_{d:02d}", X[list(rng.choice(full, size, replace=False))].sum(axis=1)))
    for n, L in ports:
        yield dict(name=n, data="gd2024", df=X2.build_load_frame(L, 0, E3.IDX), pairs=pairs,
                   months=E3.TEST_MONTHS, hist_from=E3.IDX.min())


def jobs_eweld(draws):
    s24 = E3.load_spread()
    s26 = X2.load_prices().s
    s = s24.combine_first(s26).sort_index()
    gd_index = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")
    Xe, sec = X2.load_eweld()
    rng = np.random.default_rng(20261130)
    for weeks in (260, 208):
        lo = pd.Timestamp("2025-01-01") - pd.Timedelta(weeks=weeks) - pd.Timedelta(days=40)
        hi = pd.Timestamp("2026-05-23 23:00") - pd.Timedelta(weeks=weeks)
        W = Xe.loc[lo:hi]
        cov = W.notna().mean()
        elig = cov[(cov >= 0.95) & (W.mean() > 0)].index.to_list()
        Xf = X2.fill_gaps(Xe.loc[lo - pd.Timedelta(days=30):hi, elig])
        ports = [("ALL", elig), ("MFG", [u for u in elig if sec[u] == "C"]), ("SERV", [u for u in elig if sec[u] != "C"])]
        ports += [(f"R30_{d:02d}", list(rng.choice(elig, 30, replace=False))) for d in range(draws)]
        pairs = {f"SHIFT{weeks}": s.reindex(gd_index)}
        for n, users in ports:
            yield dict(name=n, data=f"eweld{weeks}", df=X2.build_load_frame(Xf[users].sum(axis=1), weeks, gd_index),
                       pairs=pairs, months=X2.TEST_MONTHS, hist_from=pd.Timestamp("2025-01-01"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--procs", type=int, default=14)
    args = ap.parse_args()
    t0 = time.time()
    jobs = list(jobs_gd2024(args.draws)) + list(jobs_eweld(args.draws // 2))
    print(f"组合 {len(jobs)} 个，准备用时 {time.time() - t0:.0f}s", flush=True)
    rows, dailies = [], []
    with Pool(args.procs) as pool:
        for i, (r, d) in enumerate(pool.imap_unordered(evaluate, jobs)):
            rows += r
            if d is not None:
                dailies.append(d)
            if i % 10 == 9:
                print(f"  完成 {i + 1}/{len(jobs)}，用时 {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows, columns=["data", "pairing", "portfolio", "load_model", "table", "range", "model", "lam",
                                "month", "exc", "L"]).to_csv(OUT / "exp4_results.csv.gz", index=False)
    pd.concat(dailies, ignore_index=True).to_csv(OUT / "exp4_daily.csv.gz", index=False)
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
