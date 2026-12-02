# -*- coding: utf-8 -*-
"""实验 11、12（回应模拟审稿意见的两项补充）。

实验 11：价格可得滞后敏感性。正文的规则只用滞后 ≥ 7 天的统一结算点价差（GD-Spot 文档的保守取法，
        发布时间未经核实）。这里把最小滞后改为 2 / 4 / 7 天，窗口长度不变（56 天，同一小时），
        Recent-28d 取最近 28 个滞后，EWM-14d 取半衰期 14 天。滞后 7 天应逐位复现正文与实验 7。
实验 12：日电量上限水平敏感性。取消回收、逐小时范围 ±c（10% / 20%），日上限 Σq ≤ κ·ΣL̂，κ = 1.00 / 1.05 / 1.10。
        κ = 1 即实验 9；κ ≥ 1 + c 时日上限不起作用，c = 10%、κ = 1.10 应与仅逐小时上限（实验 6）一致。
数据：EWELD 全部合格用户平移 260 / 208 周（2025-07 ~ 2026-05）、2024 广东 14 户（合计 / 等权）、
      EWELD 平移 208 周 25 个月（实验 7 口径）；实验 11 另含虚拟负荷（实验 1b 口径）。LightGBM 负荷预测。
输出 OUT/exp11_daily.csv.gz（逐日超额成本，含全部日与特殊日标记）、OUT/exp12_cf_daily.csv.gz（逐日节省，正常日）。
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE.parent / d) for d in ("common", "exp2", "exp3", "exp7")]
import exp2_real_load as X2  # noqa: E402
import exp3_concurrent as X3  # noqa: E402
import exp7_extended as X7  # noqa: E402
import rl_eval as RL  # noqa: E402

LAGS = (2, 4, 7)
LEVELS = (0.10, 0.20)
KAPPAS = (1.05, 1.10)
GD_INDEX = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")
REF = {"SYN": 0.608, "EW260": 1.259, "EW208": 0.707, "GD-ALL14": 1.694, "GD-EQ14": 2.053, "EW208-25M": 0.910}


def rules_lag(s, idx, hist_end):
    """同一小时、最小滞后 ℓ 天、共 56 个滞后的 Recent-28d 与 EWM-14d；ℓ = 7 与 rl_eval.rules 同式。"""
    pos, neg = s.clip(lower=0), (-s).clip(lower=0)
    lagarr = lambda ser, k: ser.reindex(idx - pd.Timedelta(days=k)).to_numpy()
    h = s[s.index < hist_end].dropna()
    clim = h.clip(lower=0).sum() / h.abs().sum()
    out = {"CLIM": np.full(len(idx), clim)}
    w = 0.5 ** (np.arange(56) / 14)
    with np.errstate(invalid="ignore", divide="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        for l0 in LAGS:
            P = np.vstack([lagarr(pos, k) for k in range(l0, l0 + 56)])
            N = np.vstack([lagarr(neg, k) for k in range(l0, l0 + 56)])
            p, n = np.nanmean(P[:28], 0), np.nanmean(N[:28], 0)
            out[f"RECENT28_L{l0}"] = np.where(p + n > 0, p / (p + n), clim)
            p, n = np.nansum(P * w[:, None], 0), np.nansum(N * w[:, None], 0)
            out[f"EWM14_L{l0}"] = np.where(p + n > 0, p / (p + n), clim)
    return out


def job(j):
    s = j["s"]
    r = RL.evaluate(j["name"], j["df"], j["index"], j["months"], s, lambda idx, tr_end: rules_lag(s, idx, tr_end),
                    j["name"], load_models=("LGB",), daily_lams=(X2.BASE_LAM,), monthly=False,
                    cf_levels=LEVELS, cf_kappas=KAPPAS)
    return j["name"], r["daily"], r["cf"]


def main():
    t0 = time.time()
    px = RL.hourly_gd("legacy_settlement.csv")
    s_gd = (px.real_time_price - px.day_ahead_price).reindex(GD_INDEX)
    jobs = []
    for weeks, (Xf, elig, _) in RL.eweld_frames((260, 208), GD_INDEX).items():
        jobs.append(dict(name=f"EW{weeks}", df=X2.build_load_frame(Xf[elig].sum(axis=1), weeks, GD_INDEX),
                         index=GD_INDEX, months=X2.TEST_MONTHS, s=s_gd))
        print(f"[EW{weeks}] {len(elig)} 户", flush=True)
    U, _ = X3.load_users()
    s24 = X3.load_spread().reindex(X3.IDX)
    for name, L in (("ALL14", U.sum(axis=1)), ("EQ14", (U / U.mean()).sum(axis=1))):
        jobs.append(dict(name=f"GD-{name}", df=X2.build_load_frame(L, 0, X3.IDX), index=X3.IDX,
                         months=X3.TEST_MONTHS, s=s24))
    s25 = X7.spliced_spread()
    Xf, elig, _ = RL.eweld_frames((208,), X7.INDEX)[208]
    jobs.append(dict(name="EW208-25M", df=X2.build_load_frame(Xf[elig].sum(axis=1), 208, X7.INDEX),
                     index=X7.INDEX, months=X7.MONTHS, s=s25))
    print(f"[EW208-25M] {len(elig)} 户；共 {len(jobs)} 个评估，开始计算 {time.time() - t0:.0f}s", flush=True)

    daily, cf = [], []
    with Pool(len(jobs)) as pool:
        for name, d, c in pool.imap_unordered(job, jobs):
            daily += d
            cf += c
            print(f"  完成 {name}，{time.time() - t0:.0f}s", flush=True)
    syn = RL.evaluate_synth(lambda idx, clim: {k: v for k, v in rules_lag(s_gd, idx, idx.min()).items() if k != "CLIM"})
    print(f"[SYN] {time.time() - t0:.0f}s", flush=True)
    d = pd.concat(daily + [syn], ignore_index=True)
    d.to_csv(RL.OUT / "exp11_daily.csv.gz", index=False)
    c = pd.concat(cf, ignore_index=True)
    c.to_csv(RL.OUT / "exp12_cf_daily.csv.gz", index=False)

    pd.set_option("display.width", 250)
    g = d[~d.special.astype(bool) & (d.lam == X2.BASE_LAM)].groupby(["data", "model"])[["exc", "L"]].sum()
    cost = (g.exc / g.L).unstack("model")
    sav = cost.rsub(cost.LOAD_ONLY, axis=0)
    print("\n实验 11：相对只看负荷的节省（元/MWh，λ0 = 5%，正常日；虚拟负荷为全部日）：\n", sav.round(3).to_string())
    chk = pd.Series({k: sav.loc[k, "EWM14_L7"] - v for k, v in REF.items() if k in sav.index})
    print("\n滞后 7 天的 EWM-14d 与原结果之差：\n", chk.round(4).to_string())

    g = c.groupby(["data", "level", "model", "kind"])[["sav", "L"]].sum()
    v = (g.sav / g.L).unstack("kind")
    v10 = v[v.index.get_level_values("level") == 0.10]
    print(f"\n实验 12：c = 10%、κ = 1.10 与仅逐小时上限的最大绝对偏差 {np.abs(v10['cfd_k1.10'] - v10['cf']).max():.6f} 元/MWh")
    keep = v[v.index.get_level_values("model").isin(["EWM14_L7", "RECENT28_L7", "SIGN_ORACLE"])]
    print("\n各上限水平下的价值（元/MWh）：\n", keep[["cur", "cfd", "cfd_k1.05", "cfd_k1.10", "cf"]].round(3).to_string())
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
