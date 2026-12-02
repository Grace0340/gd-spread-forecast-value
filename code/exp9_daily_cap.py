# -*- coding: utf-8 -*-
"""实验 9：更贴近 2026 年区域规则的反事实——取消回收，逐小时申报范围 ±c，另加日申报电量上限。

区域规则第 2.4.3 条只规定“日申报电量上限”（按中长期净合约电量或月度需求电量核定，具体办法留给各省），
这里取上限 = 当日负荷预测电量合计（κ = 1）。在此约束下，把申报电量抬到上限的时段必须由压到下限的时段来腾额度，
最优申报是按 τ̂ 从高到低分配额度（线性规划的贪心解）。数据与实验 6 相同：EWELD 全部合格用户（平移 260 / 208 周）
与 2024 广东 14 户（合计 / 等权），LightGBM 负荷预测，正常日。
逐日记录三种节省（元，相对按负荷预测申报）：cur 现行规则；cf 仅逐小时上限（应与实验 6 一致）；cfd 另加日上限。
输出 OUT/exp9_cf_daily.csv.gz。
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "exp2"), str(HERE.parent / "exp3")]
import exp2_real_load as X2  # noqa: E402
import exp3_concurrent as X3  # noqa: E402
import rl_eval as RL  # noqa: E402

LEVELS = (0.10, 0.20)
GD_INDEX = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")


def main():
    t0 = time.time()
    cf = []
    prices = X2.load_prices()
    s_gd = prices.s.reindex(GD_INDEX)
    ew_tau = lambda idx, _: {m: prices[f"tau_{m}"].reindex(idx).to_numpy() for m in X2.TAU_MODELS if f"tau_{m}" in prices}
    for weeks, (Xf, elig, _) in RL.eweld_frames((260, 208), GD_INDEX).items():
        df = X2.build_load_frame(Xf[elig].sum(axis=1), weeks, GD_INDEX)
        cf += RL.evaluate(f"EW{weeks}", df, GD_INDEX, X2.TEST_MONTHS, s_gd, ew_tau, f"ALL|{weeks}",
                          load_models=("LGB",), daily_lams=(), monthly=False, cf_levels=LEVELS)["cf"]
        print(f"[EW{weeks}] {len(elig)} 户，{time.time() - t0:.0f}s", flush=True)
    U, _ = X3.load_users()
    s24 = X3.load_spread().reindex(X3.IDX)
    gd_tau = lambda idx, tr_end: X3.tau_rules(s24, idx, tr_end)
    for name, L in (("ALL14", U.sum(axis=1)), ("EQ14", (U / U.mean()).sum(axis=1))):
        df = X2.build_load_frame(L, 0, X3.IDX)
        cf += RL.evaluate(f"GD-{name}", df, X3.IDX, X3.TEST_MONTHS, s24, gd_tau, name,
                          load_models=("LGB",), daily_lams=(), monthly=False, cf_levels=LEVELS)["cf"]
        print(f"[GD-{name}] {time.time() - t0:.0f}s", flush=True)
    d = pd.concat(cf, ignore_index=True)
    d.to_csv(RL.OUT / "exp9_cf_daily.csv.gz", index=False)

    g = d.groupby(["data", "kind", "level", "model"])[["sav", "L"]].sum()
    new = (g.sav / g.L).rename("new").reset_index()
    old = pd.read_csv(RL.OUT / "exp6_cf_summary.csv")[["data", "kind", "level", "model", "saving"]]
    m = new.merge(old, on=["data", "kind", "level", "model"])
    print(f"与实验 6 对照（cur / cf，共 {len(m)} 项）：最大绝对偏差 {np.abs(m.new - m.saving).max():.6f} 元/MWh")
    pd.set_option("display.width", 250)
    for lev in LEVELS:
        p = new[(new.level == lev) & new.model.isin(["EWM14", "RECENT28", "CLIM", "LGB_WCLS", "SIGN_ORACLE"])].pivot_table(
            index="model", columns=["data", "kind"], values="new").round(2)
        print(f"\n== 水平 {lev} ==\n{p.to_string()}")
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
