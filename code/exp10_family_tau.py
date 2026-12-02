# -*- coding: utf-8 -*-
"""实验 10（第一步）：重算实验 1 的 30 个 LightGBM 随机变体的逐小时预测并保存。

实验 1 当时只保存了这些变体的统计指标与虚拟负荷下的成本，没有保存逐小时 τ，
因此无法直接换到真实负荷上评估。本脚本用同一随机种子重建 30 个变体（特征组合、超参数相同），
逐月滚动训练，保存 OUT/exp10_family_pred.csv.gz：tau_Fxx（PM / WCLS 型）或 sgn_Fxx（POINT 型，点预测符号）。
末尾把加权方向准确率与 exp1_stats.csv 对比，确认复现。
"""
import time

import numpy as np
import pandas as pd

import exp1_spread_value as E


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    df = E.build_frame()
    family = E.random_family(30, rng)
    valid_from = df.index.min() + pd.Timedelta(days=35)
    recs = []
    for mon in E.TEST_MONTHS:
        a, b = mon.start_time, (mon + 1).start_time
        tr = df[(df.index >= valid_from) & (df.index < a - pd.Timedelta(days=6))]
        te = df[(df.index >= a) & (df.index < b)]
        s_tr = tr.s.to_numpy()
        pos, neg = np.clip(s_tr, 0, None), np.clip(-s_tr, 0, None)
        ycls, wcls = (s_tr > 0).astype(int), np.abs(s_tr) + 1e-6
        rec = pd.DataFrame({"dt": te.index, "s": te.s.to_numpy()})
        for f in family:
            fc = E.feature_cols(df, f["groups"])
            Xf, Xtf = tr[fc].to_numpy(float), te[fc].to_numpy(float)
            if f["kind"] == "PM":
                rec["tau_" + f["name"]] = E.tau_pm(E.lgb_reg(Xf, pos, Xtf, f["params"]), E.lgb_reg(Xf, neg, Xtf, f["params"]))
            elif f["kind"] == "WCLS":
                rec["tau_" + f["name"]] = E.lgb_cls(Xf, ycls, wcls, Xtf, f["params"])
            else:
                rec["sgn_" + f["name"]] = np.sign(E.lgb_reg(Xf, s_tr, Xtf, f["params"]))
        recs.append(rec)
        print(f"[{mon}] 用时 {time.time() - t0:.0f}s", flush=True)
    pred = pd.concat(recs, ignore_index=True)
    pred.to_csv(E.OUT / "exp10_family_pred.csv.gz", index=False)
    old = pd.read_csv(E.OUT / "exp1_stats.csv", index_col=0)
    rows = {}
    for c in pred.columns[2:]:
        t = pred[c].to_numpy() if c.startswith("tau_") else np.where(pred[c].to_numpy() > 0, 1.0, 0.0)
        rows[c[4:]] = dict(wacc_new=E.tau_stats(t, pred.s.to_numpy())["wacc"], wacc_old=old.wacc.get(c[4:], np.nan))
    cmp = pd.DataFrame(rows).T
    print(cmp.round(4).to_string())
    print("最大偏差", float((cmp.wacc_new - cmp.wacc_old).abs().max()), f"；用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
