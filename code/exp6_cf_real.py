# -*- coding: utf-8 -*-
"""实验 6：真实负荷下的“取消回收、只设申报上限”反事实（实验 1b 只在虚拟负荷上做过）。

对 EWELD 全部合格用户（平移 260 / 208 周）与 2024 广东 14 户（合计 / 等权），沿用实验 2/3 的
LightGBM 负荷预测、决策表与正常日口径，逐日记录两种节省（相对只看负荷的申报，元）：
  cur：现行规则，λ0 = 10% / 20%，r = ±50%，按决策表 u*(τ) 申报；
  cf ：反事实 G = s·q，q ∈ [(1−c)L̂, (1+c)L̂]，c = 10% / 20%，申报 u = 1 + c·sgn(2τ̂ − 1)。
结果写入 OUT/exp6_cf_daily.csv.gz 与 OUT/exp6_cf_summary.csv，不覆盖既有结果。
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
OUT = ROOT / "out"
LEVELS = (0.10, 0.20)
GD_INDEX = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")


def run(name, seed_key, df, tau_fn, s_ser, index, months):
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    valid_from = index.min() + pd.Timedelta(days=35)
    rows = []
    for mon in months:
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
        tables = {lam: X2.u_table(e_val, lam, rng) for lam in X2.LAMBDAS}
        tau = tau_fn(te.index, tr_end)
        tau["SIGN_ORACLE"] = (s_te > 0).astype(float)
        ok = (np.isfinite(Lhat) & np.isfinite(L_te) & np.isfinite(s_te) & (Lhat > 0)
              & ~te.special.to_numpy().astype(bool))
        days = te.index.normalize()[ok]
        u0 = np.clip(1 + np.median(e_val), X2.UG[0], X2.UG[-1])

        def add(kind, lev, m, sav):
            g = pd.DataFrame({"day": days, "sav": sav[ok], "L": L_te[ok]}).groupby("day").sum()
            rows.append(pd.DataFrame({"data": name, "kind": kind, "level": lev, "model": m, "day": g.index,
                                      "sav": g.sav.to_numpy(), "L": g.L.to_numpy()}))

        for lam in LEVELS:
            exc0 = -X2.gain(u0 * Lhat, L_te, s_te, lam)
            for m, t in tau.items():
                u = np.interp(np.clip(t, 0, 1), X2.TG, tables[lam])
                if m == "SIGN_ORACLE":
                    u = np.where(s_te > 0, X2.UG[-1], X2.UG[0])
                add("cur", lam, m, exc0 + X2.gain(u * Lhat, L_te, s_te, lam))
        for c in LEVELS:
            for m, t in tau.items():
                add("cf", c, m, c * s_te * Lhat * np.sign(2 * np.asarray(t) - 1))
    return rows


def summarise(d):
    res = []
    for key, g in d.groupby(["data", "kind", "level", "model"]):
        g = g.sort_values("day")
        sav, L = g.sav.to_numpy(), g.L.to_numpy()
        bidx = np.random.default_rng(7).integers(0, len(g), size=(2000, len(g)))
        v = sav[bidx].sum(1) / L[bidx].sum(1)
        res.append(dict(zip(["data", "kind", "level", "model"], key), saving=sav.sum() / L.sum(),
                        lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
    return pd.DataFrame(res)


def main():
    t0 = time.time()
    rows = []
    prices = X2.load_prices()
    s_gd = prices.s.reindex(GD_INDEX)
    ew_tau = lambda idx, _: {m: prices[f"tau_{m}"].reindex(idx).to_numpy()
                             for m in X2.TAU_MODELS if f"tau_{m}" in prices}
    X, _ = X2.load_eweld()
    for weeks in (260, 208):
        lo = pd.Timestamp("2025-01-01") - pd.Timedelta(weeks=weeks) - pd.Timedelta(days=40)
        hi = pd.Timestamp("2026-05-23 23:00") - pd.Timedelta(weeks=weeks)
        W = X.loc[lo:hi]
        cov = W.notna().mean()
        elig = cov[(cov >= 0.95) & (W.mean() > 0)].index.to_list()
        Xf = X2.fill_gaps(X.loc[lo - pd.Timedelta(days=30):hi, elig])
        df = X2.build_load_frame(Xf[elig].sum(axis=1), weeks, GD_INDEX)
        rows += run(f"EW{weeks}", f"ALL|{weeks}", df, ew_tau, s_gd, GD_INDEX, X2.TEST_MONTHS)
        print(f"[EW{weeks}] {time.time() - t0:.0f}s", flush=True)

    U, _ = X3.load_users()
    s24 = X3.load_spread()
    s24_idx = s24.reindex(X3.IDX)
    gd_tau = lambda idx, tr_end: X3.tau_rules(s24_idx, idx, tr_end)
    for name, L in (("ALL14", U.sum(axis=1)), ("EQ14", (U / U.mean()).sum(axis=1))):
        df = X2.build_load_frame(L, 0, X3.IDX)
        rows += run(f"GD-{name}", name, df, gd_tau, s24_idx, X3.IDX, X3.TEST_MONTHS)
        print(f"[GD-{name}] {time.time() - t0:.0f}s", flush=True)

    d = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "exp6_cf_daily.csv.gz", index=False)
    s = summarise(d)
    s.to_csv(OUT / "exp6_cf_summary.csv", index=False)
    pd.set_option("display.width", 250)
    for lev in LEVELS:
        p = s[s.level == lev].pivot_table(index="model", columns=["data", "kind"], values="saving").round(2)
        print(f"\n== level {lev} ==\n{p.to_string()}")
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
