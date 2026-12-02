# -*- coding: utf-8 -*-
"""实验 8：机器学习价差模型改为每周 / 每日重训（原实验每月初只训一次，而近期规则每天更新）。

与实验 1 相同的特征、超参数与信息时点（训练样本截止到预测块起点前 6 天），只把重训步长从
“每月”改为 --step 天（7 或 1）。模型：LightGBM ± 价差回归、|s| 加权 LightGBM 分类、|s| 加权 MLP 分类。
输出 OUT/exp8_pred_step{step}.csv.gz（dt, s, tau_*）；--parts n --part k 只算第 k 份（块序号模 n），便于并行。
评估见 exp8_10_eval.py。
"""
import argparse
import time

import numpy as np
import pandas as pd

import exp1_spread_value as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--no-mlp", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    t_start = time.time()
    df = E.build_frame()
    feats = E.feature_cols(df)
    idx = df.index
    valid_from = idx.min() + pd.Timedelta(days=35)
    b, end = E.TEST_MONTHS[0].start_time, idx.max()
    recs, k = [], 0
    while b <= end:
        tr_m = (idx >= valid_from) & (idx < b - pd.Timedelta(days=6))
        te_m = (idx >= b) & (idx < b + pd.Timedelta(days=args.step))
        tr, te = df[tr_m], df[te_m]
        b += pd.Timedelta(days=args.step)
        k += 1
        if len(te) == 0 or (k - 1) % args.parts != args.part:
            continue
        X, Xt = tr[feats].to_numpy(float), te[feats].to_numpy(float)
        s_tr = tr.s.to_numpy()
        pos, neg = np.clip(s_tr, 0, None), np.clip(-s_tr, 0, None)
        ycls, wcls = (s_tr > 0).astype(int), np.abs(s_tr) + 1e-6
        rec = pd.DataFrame({"dt": te.index, "s": te.s.to_numpy()})
        rec["tau_LGB_PM"] = E.tau_pm(E.lgb_reg(X, pos, Xt), E.lgb_reg(X, neg, Xt))
        rec["tau_LGB_WCLS"] = E.lgb_cls(X, ycls, wcls, Xt)
        if not args.no_mlp:
            Xs, Xts = E.standardize(X, Xt)
            rec["tau_MLP_WCLS"] = E.mlp_wcls(Xs, ycls.astype(np.float32), wcls, Xts)
        recs.append(rec)
        if k % 10 == 0:
            print(f"[step={args.step}] 块 {k}，截至 {te.index.max()}，训练 {len(tr)}，用时 {time.time() - t_start:.0f}s", flush=True)
    pred = pd.concat(recs, ignore_index=True)
    suffix = f"_part{args.part}" if args.parts > 1 else ""
    pred.to_csv(E.OUT / f"exp8_pred_step{args.step}{suffix}.csv.gz", index=False)
    st = {c[4:]: E.tau_stats(pred[c].to_numpy(), pred.s.to_numpy()) for c in pred.columns if c.startswith("tau_")}
    print(pd.DataFrame(st).T.round(4).to_string())
    print(f"完成，{len(pred)} 小时，用时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
