# -*- coding: utf-8 -*-
"""实验 3：同期验证。广东 30 户工商业用户 2024-01-01 ~ 2025-02-09 的真实负荷与同期用户侧统一结算点价差。

数据：IEEE DataPort "Guangdong Smart Grid AI Dataset"（doi:10.21227/9avf-qp24）。其价差与 GD-Spot 用户侧
统一结算点价差在 2025-07 ~ 2025-12 重叠期逐小时一致（相关 0.9999），可视为同一口径向 2024 年的延伸。
规则：广东结算细则 2024 修订 §9.2.4（2024 年 1 月起执行）与 2025/2026 修订公式相同。

价格侧只用申报时可得的滞后价差（滞后 ≥ 7 天）构造简单规则；负荷预测与特殊日处理沿用实验 2。
对照：把价差相对负荷错开 -28 天、+28 天、+364 天，切断天气等共同驱动，比较同期与错期下价格信息的价值。
"""
import argparse
import glob
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp2_real_load as X2  # noqa: E402

ROOT = Path(os.environ.get("SPOT_ROOT", str(Path(__file__).resolve().parents[1])))
DS = ROOT / "data" / "dataset0" / "Dataset"
OUT = ROOT / "out"
TEST_MONTHS = pd.period_range("2024-05", "2025-01", freq="M")
PAIRINGS = {"SYNC": 0, "D-28": -28, "D+28": 28, "Y+1": 364}
DAILY_PORTS = ("ALL14", "EQ14")
IDX = pd.date_range("2024-01-01", "2025-02-09 23:00", freq="h")


def load_users():
    H = [f"{h:02d}:00" for h in range(24)]
    cols = {}
    for f in sorted(glob.glob(str(DS / "Industry and Commerce_Load_Data_CSV" / "*.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["Date"] = pd.to_datetime(d.Date)
        d = d.drop_duplicates("Date").set_index("Date")
        x = d[H].apply(pd.to_numeric, errors="coerce").stack()
        x.index = x.index.get_level_values(0) + pd.to_timedelta(x.index.get_level_values(1).str[:2].astype(int), unit="h")
        cols[Path(f).stem] = x
    X = pd.DataFrame(cols).reindex(IDX)
    full = [u for u in X.columns if X[u].notna().mean() >= 0.99 and X[u].mean() > 0]
    return X2.fill_gaps(X[full]), full


def load_spread():
    P = DS / "Guangdong electricity market data"

    def long(f):
        d = pd.read_csv(P / f, encoding="utf-8-sig")
        d["Date"] = pd.to_datetime(d.Date)
        m = d.melt(id_vars="Date", var_name="h", value_name="p")
        m["dt"] = m.Date + pd.to_timedelta(m.h.str[-2:].astype(int), unit="h")
        return m.set_index("dt").p.sort_index()

    return long("Guangdong_Electricity_Spot_Real-time_Prices_2024-2025.csv") - \
        long("Guangdong_Electricity_Spot_Day-ahead_Prices_2024-2025.csv")


def tau_rules(s, idx, hist_end):
    """s：以负荷时间为索引的价差序列（对照组已平移）。返回各规则在 idx 上的 τ。"""
    pos, neg = s.clip(lower=0), (-s).clip(lower=0)
    lagarr = lambda ser, k: ser.reindex(idx - pd.Timedelta(days=k)).to_numpy()
    Pm = np.vstack([lagarr(pos, k) for k in range(7, 63)])
    Nm = np.vstack([lagarr(neg, k) for k in range(7, 63)])
    h = s[(s.index < hist_end)].dropna()
    clim = h.clip(lower=0).sum() / h.abs().sum()
    hour = (h.clip(lower=0).groupby(h.index.hour).sum() / h.abs().groupby(h.index.hour).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        p28, n28 = np.nanmean(Pm[:28], 0), np.nanmean(Nm[:28], 0)
        ps, ns = np.nansum(Pm, 0), np.nansum(Nm, 0)
        w = 0.5 ** (np.arange(Pm.shape[0]) / 14.0)
        pw, nw = np.nansum(Pm * w[:, None], 0), np.nansum(Nm * w[:, None], 0)
        out = {"CLIM": np.full(len(idx), clim),
               "HOUR": hour.reindex(idx.hour).fillna(clim).to_numpy(),
               "RECENT28": np.where(p28 + n28 > 0, p28 / (p28 + n28), clim),
               "RECENT56": np.where(ps + ns > 0, ps / (ps + ns), clim),
               "EWM14": np.where(pw + nw > 0, pw / (pw + nw), clim)}
    out["ENS_R28_CLIM"] = 0.5 * out["RECENT28"] + 0.5 * clim
    return out


def run_portfolio(job):
    name, Lser, s_full = job["name"], job["L"], job["s"]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    df = X2.build_load_frame(Lser, 0, IDX)
    valid_from = IDX.min() + pd.Timedelta(days=35)
    s_pair = {k: s_full.reindex(IDX + pd.Timedelta(days=d)).set_axis(IDX) for k, d in PAIRINGS.items()}
    rows, daily, diag = [], [], []
    for mon in TEST_MONTHS:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_m = (IDX >= valid_from) & (IDX < tr_end)
        fit_m = tr_m & (IDX < tr_end - pd.Timedelta(days=X2.VAL_DAYS))
        val_m = tr_m & ~fit_m
        te_m = (IDX >= t0) & (IDX < t1)
        tr, fit, val, te = df[tr_m].dropna(subset=["L"]), df[fit_m].dropna(subset=["L"]), df[val_m], df[te_m]
        val_norm = ~val.special.to_numpy().astype(bool)
        fc = {"LGB": (val.L.to_numpy() / X2.fit_predict(fit, val) - 1, X2.fit_predict(tr, te)),
              "NAIVE": (val.L.to_numpy() / val.lag7.to_numpy() - 1, te.lag7.to_numpy()),
              "SNAIVE": (val.L.to_numpy() / val.snaive.to_numpy() - 1, te.snaive.to_numpy())}
        L_te = te.L.to_numpy()
        normal = ~te.special.to_numpy().astype(bool)
        days = te.index.normalize()
        for lm, (e_val, Lhat) in fc.items():
            e_val = np.clip(e_val[np.isfinite(e_val) & val_norm], -0.9, 3.0)
            med = np.median(e_val)
            tables = {lam: X2.u_table(e_val, lam, rng) for lam in X2.LAMBDAS}
            for pk, s_ser in s_pair.items():
                s_te = s_ser.to_numpy()[te_m]
                ok_all = np.isfinite(Lhat) & np.isfinite(L_te) & np.isfinite(s_te) & (Lhat > 0)
                if not ok_all.any():
                    continue
                tau = tau_rules(s_ser, te.index, tr_end)
                tau["SIGN_ORACLE"] = (s_te > 0).astype(float)
                ok_n = ok_all & normal
                eps = L_te / Lhat - 1
                if ok_n.sum() > 24:
                    diag.append(dict(portfolio=name, pairing=pk, load_model=lm, month=str(mon),
                                     corr=float(np.corrcoef(eps[ok_n], s_te[ok_n])[0, 1]),
                                     eps_pos=float(np.mean(eps[ok_n & (s_te > 0)])),
                                     eps_neg=float(np.mean(eps[ok_n & (s_te < 0)])),
                                     n=int(ok_n.sum())))
                for lam in X2.LAMBDAS:
                    table = tables[lam]
                    g_or = L_te * s_te + lam * L_te * np.abs(s_te)
                    bids = {m: np.interp(np.clip(t, 0, 1), X2.TG, table) for m, t in tau.items()}
                    bids["SIGN_ORACLE"] = np.where(s_te > 0, X2.UG[-1], X2.UG[0])
                    bids["LOAD_ONLY"] = np.full(len(te), np.clip(1 + med, X2.UG[0], X2.UG[-1]))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        bids["LOAD_ORACLE"] = np.clip(L_te / Lhat, X2.UG[0], X2.UG[-1])
                    for m, u in bids.items():
                        exc_all = g_or - X2.gain(u * Lhat, L_te, s_te, lam)
                        for sub, ok in (("NORMAL", ok_n), ("ALLDAYS", ok_all)):
                            rows.append((name, pk, lm, m, lam, sub, str(mon), float(exc_all[ok].sum()),
                                         float(L_te[ok].sum())))
                        if lam == X2.BASE_LAM and name in DAILY_PORTS and lm in ("LGB", "SNAIVE"):
                            dd = pd.DataFrame({"day": days[ok_all], "exc": exc_all[ok_all], "L": L_te[ok_all],
                                               "special": ~normal[ok_all]}).groupby("day").agg(
                                exc=("exc", "sum"), L=("L", "sum"), special=("special", "max"))
                            daily.append(pd.DataFrame({"portfolio": name, "pairing": pk, "load_model": lm, "model": m,
                                                       "day": dd.index, "exc": dd.exc.to_numpy(),
                                                       "L": dd.L.to_numpy(), "special": dd.special.to_numpy()}))
            if lm == "LGB":
                ok = np.isfinite(Lhat) & np.isfinite(L_te) & (Lhat > 0)
                for sub, okk in (("NORMAL", ok & normal), ("ALLDAYS", ok)):
                    diag.append(dict(portfolio=name, pairing="ACC", load_model=lm, month=str(mon), subset=sub,
                                     wape=float(np.sum(np.abs(L_te[okk] - Lhat[okk])) / np.sum(L_te[okk])),
                                     bias=float(np.sum(L_te[okk] - Lhat[okk]) / np.sum(L_te[okk])),
                                     L_sum=float(L_te[okk].sum())))
    return rows, (pd.concat(daily) if daily else None), diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--procs", type=int, default=14)
    args = ap.parse_args()
    t_start = time.time()
    X, full = load_users()
    s = load_spread()
    print(f"完整用户 {len(full)} 个：{full}", flush=True)
    print("各户占 ALL14 负荷比例：", (X.mean() / X.mean().sum()).round(3).to_dict(), flush=True)
    rng = np.random.default_rng(20261130)
    ports = [("ALL14", X.sum(axis=1)), ("EQ14", (X / X.mean()).sum(axis=1))]
    ports += [(f"U_{u}", X[u]) for u in full]
    for size in (5, 10):
        for d in range(args.draws):
            ports.append((f"R{size}_{d:02d}", X[list(rng.choice(full, size, replace=False))].sum(axis=1)))
    jobs = [dict(name=n, L=L, s=s) for n, L in ports]
    rows, dailies, diags = [], [], []
    with Pool(args.procs) as pool:
        for i, (r, d, g) in enumerate(pool.imap_unordered(run_portfolio, jobs)):
            rows += r
            diags += g
            if d is not None:
                dailies.append(d)
            if i % 10 == 9:
                print(f"  完成 {i + 1}/{len(jobs)}，用时 {time.time() - t_start:.0f}s", flush=True)
    pd.DataFrame(rows, columns=["portfolio", "pairing", "load_model", "model", "lam", "subset", "month", "exc", "L"]
                 ).to_csv(OUT / "exp3_results.csv.gz", index=False)
    pd.DataFrame(diags).to_csv(OUT / "exp3_diag.csv.gz", index=False)
    pd.concat(dailies, ignore_index=True).to_csv(OUT / "exp3_daily.csv.gz", index=False)
    print(f"完成，用时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
