# -*- coding: utf-8 -*-
"""实验 8 / 10 的评估：把新算出的价差预测换成申报，在虚拟负荷和 EWELD 真实负荷上逐日记账（λ0 = 5%）。

--exp 8 ：每月（M_，原实验 1）、每周（W_）、每日（D_）重训的三个机器学习模型，加 EWM-14d、Recent-28d 作对照。
           数据：虚拟负荷（SYN）、EWELD 全部合格用户平移 260 / 208 周（LightGBM 负荷预测）。输出 exp8_daily.csv.gz。
--exp 10：实验 1 / 1b 的全部预测变体（主模型、42 个候选、30 个随机变体等）在 EWELD 上的逐日超额成本，
           用来检验“精度指标能否预示决策价值”在真实负荷下是否仍成立。输出 exp10_daily.csv.gz。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "exp2")]
import exp2_real_load as X2  # noqa: E402
import rl_eval as RL  # noqa: E402

GD_INDEX = pd.date_range("2025-01-01", "2026-05-23 23:00", freq="h")
ML = ("LGB_PM", "LGB_WCLS", "MLP_WCLS")


def read(name):
    files = [RL.OUT / name] if (RL.OUT / name).exists() else sorted(RL.OUT.glob(name.replace(".csv.gz", "_part*.csv.gz")))
    return pd.concat([pd.read_csv(f, parse_dates=["dt"]) for f in files]).set_index("dt").sort_index()


def taus_exp8():
    p = X2.load_prices()
    T = {"EWM14": p.tau_EWM14, "RECENT28": p.tau_RECENT28}
    T.update({f"M_{m}": p[f"tau_{m}"] for m in ML})
    for pre, step in (("W", 7), ("D", 1)):
        q = read(f"exp8_pred_step{step}.csv.gz")
        assert np.allclose(q.s.reindex(p.index).dropna(), p.s.reindex(q.index).dropna())
        T.update({f"{pre}_{m}": q[f"tau_{m}"] for m in ML if f"tau_{m}" in q})
    return p.s, T, {}


def taus_exp10():
    p1, p1b, pf = read("exp1_pred.csv.gz"), read("exp1b_pred.csv.gz"), read("exp10_family_pred.csv.gz")
    T, S = {}, {}
    for p in (p1b, p1, pf):
        for c in p.columns:
            if c.startswith("tau_") and c[4:] not in T:
                T[c[4:]] = p[c]
            elif c.startswith("sgn_"):
                S[c[4:]] = p[c]
            elif c.startswith("shat_") and c.endswith("POINT"):
                S[c[5:]] = np.sign(p[c])
    return p1b.s, T, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=(8, 10))
    args = ap.parse_args()
    t0 = time.time()
    s, T, S = taus_exp8() if args.exp == 8 else taus_exp10()
    print(f"[exp{args.exp}] τ 型 {len(T)} 个，符号型 {len(S)} 个", flush=True)
    tau_fn = lambda idx, _: {k: v.reindex(idx).to_numpy() for k, v in T.items()}
    sign_fn = (lambda idx: {k: v.reindex(idx).to_numpy() for k, v in S.items()}) if S else None
    s_gd = s.reindex(GD_INDEX)
    out = []
    if args.exp == 8:
        out.append(RL.evaluate_synth(tau_fn))
        print(f"[SYN] {time.time() - t0:.0f}s", flush=True)
    for weeks, (Xf, elig, _) in RL.eweld_frames((260, 208), GD_INDEX).items():
        df = X2.build_load_frame(Xf[elig].sum(axis=1), weeks, GD_INDEX)
        out += RL.evaluate(f"EW{weeks}", df, GD_INDEX, X2.TEST_MONTHS, s_gd, tau_fn, f"ALL|{weeks}",
                           load_models=("LGB",), daily_lams=(X2.BASE_LAM,), monthly=False, sign_fn=sign_fn)["daily"]
        print(f"[EW{weeks}] {time.time() - t0:.0f}s", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_csv(RL.OUT / f"exp{args.exp}_daily.csv.gz", index=False)
    g = d[~d.special.astype(bool)].groupby(["data", "model"])[["exc", "L"]].sum()
    c = (g.exc / g.L).unstack("data")
    sav = c.rsub(c.loc["LOAD_ONLY"], axis=1)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print("\n相对只看负荷的节省（元/MWh，正常日）：\n", sav.round(2).to_string())
    print(f"完成，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
