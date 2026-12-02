# -*- coding: utf-8 -*-
"""实验 7：把价差规则的回测从 11 个月拉长到 25 个月（2024-05 ~ 2026-05）。

价格：2024 年取 IEEE DataPort，2025-01 起取 GD-Spot（与实验 1、2 一致）。两者在 2025 年重叠的 8760 小时里
价差符号全部相同，288 小时相差超过 0.01 元/MWh，其中 1 小时（2025-09-03 15:00）相差 78.82，其余不超过 1。
负荷：EWELD 整周平移 208 周（主）、200 / 216 周（稳健性）；260 周平移覆盖不到 2024 年，无法使用。
价差预测：只含规则（气候值、分时气候值、Recent-28d / 56d、EWM-7 / 14 / 28d）与两个参照；
机器学习模型依赖 2025 年起才有的边界条件特征，不能前推。
另记录“取消回收”的两种反事实（逐小时对称上限、另加日电量上限）。
输出 OUT/exp7_{results,daily,cf_daily,loadacc}.csv.gz。
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "exp2"), str(HERE.parent / "exp3")]
import exp2_real_load as X2  # noqa: E402
import exp3_concurrent as X3  # noqa: E402
import rl_eval as RL  # noqa: E402

INDEX = pd.date_range("2024-01-01", "2026-05-23 23:00", freq="h")
MONTHS = pd.period_range("2024-05", "2026-05", freq="M")
SHIFTS = (208, 200, 216)


def spliced_spread():
    a = X3.load_spread()
    px = RL.hourly_gd("legacy_settlement.csv")
    b = px.real_time_price - px.day_ahead_price
    ov = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    d = np.abs(ov.a - ov.b)
    print(f"[price] DataPort {a.index.min()} ~ {a.index.max()}；GD-Spot {b.index.min()} ~ {b.index.max()}；"
          f"重叠 {len(ov)} 小时：价差相差超过 0.01 的 {int((d > 0.01).sum())} 小时，超过 1 的 {int((d > 1).sum())} 小时，"
          f"最大 {d.max():.2f}，符号不同 {int((np.sign(ov.a) != np.sign(ov.b)).sum())} 小时", flush=True)
    # 2025 年起一律用 GD-Spot（与实验 1、2 的价格一致），DataPort 只补 2024 年
    s = b.combine_first(a).sort_index().reindex(INDEX)
    print(f"[price] 拼接后缺失 {int(s.isna().sum())} 小时 / {len(s)}", flush=True)
    return s


def job(j):
    df = X2.build_load_frame(j["X"][j["users"]].sum(axis=1), j["weeks"], INDEX)
    s = j["s"]
    full = j["name"] in ("ALL", "MFG", "SERV")
    r = RL.evaluate(j["name"], df, INDEX, MONTHS, s, lambda idx, tr_end: RL.rules(s, idx, tr_end),
                    f"{j['name']}|{j['weeks']}", daily_lams=(X2.BASE_LAM,) if full else (),
                    cf_levels=(0.10, 0.20) if j["name"] == "ALL" else (), tag={"weeks": j["weeks"]})
    r["weeks"] = j["weeks"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=12)
    ap.add_argument("--procs", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()
    s = spliced_spread()
    rng = np.random.default_rng(20261201)
    jobs = []
    for weeks, (Xf, elig, sec) in RL.eweld_frames(SHIFTS, INDEX).items():
        mfg = [u for u in elig if sec[u] == "C"]
        srv = [u for u in elig if sec[u] != "C"]
        ports = [("ALL", elig), ("MFG", mfg), ("SERV", srv)]
        if weeks == SHIFTS[0]:
            for size in (10, 30, 100):
                if size < len(elig):
                    ports += [(f"R{size}_{d:02d}", list(rng.choice(elig, size, replace=False))) for d in range(args.draws)]
        jobs += [dict(name=n, weeks=weeks, users=u, X=Xf, s=s) for n, u in ports]
        print(f"[weeks={weeks}] 合格用户 {len(elig)}（制造业 {len(mfg)}，其他 {len(srv)}），组合 {len(ports)} 个", flush=True)

    monthly, daily, cf, acc = [], [], [], []
    with Pool(args.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            monthly += [(r["weeks"],) + x for x in r["monthly"]]
            daily += r["daily"]
            cf += r["cf"]
            acc += r["acc"]
            if i % 10 == 9:
                print(f"  完成 {i + 1}/{len(jobs)}，用时 {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(monthly, columns=["weeks", "portfolio", "load_model", "model", "lam", "subset", "month", "exc", "L"])
    res.to_csv(RL.OUT / "exp7_results.csv.gz", index=False)
    pd.concat(daily, ignore_index=True).rename(columns={"data": "portfolio"}).to_csv(RL.OUT / "exp7_daily.csv.gz", index=False)
    pd.concat(cf, ignore_index=True).rename(columns={"data": "portfolio"}).to_csv(RL.OUT / "exp7_cf_daily.csv.gz", index=False)
    pd.DataFrame(acc).rename(columns={"data": "portfolio"}).to_csv(RL.OUT / "exp7_loadacc.csv.gz", index=False)

    pd.set_option("display.width", 250)
    a = res[(res.subset == "NORMAL") & (res.lam == X2.BASE_LAM) & (res.portfolio == "ALL")].groupby(
        ["weeks", "load_model", "model"])[["exc", "L"]].sum()
    c = (a.exc / a.L).unstack("model")
    print("\n超额成本（元/MWh，λ0 = 5%，正常日，全部合格用户）：\n", c.round(2).to_string())
    print("\n相对只看负荷的节省：\n", c.rsub(c.LOAD_ONLY, axis=0).round(2).to_string())
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
