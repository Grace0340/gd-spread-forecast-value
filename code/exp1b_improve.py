# -*- coding: utf-8 -*-
"""实验 1b：改进价差模型的决策价值——校准、收缩、近期加权、按验证集选模型。

每个测试月：训练期末 VAL_DAYS 天作为验证窗口。所有选择（特征组合、是否近期加权、
后处理方式、收缩系数）只在验证窗口上做，再用全部训练期重训后预测测试月。
另外比较四种选模标准（验证期结算成本 / 加权 Brier / AUC / 加权方向准确率），
并给出“取消回收、只设申报上限”的反事实（此时 G = s·q，与负荷无关）。
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import exp1_spread_value as E

LAMBDAS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
CAPS = [0.1, 0.2]
VAL_DAYS = 60
HALF_LIFE = 60
SEL_LAM, SEL_MAPE, SEL_SEED = E.BASE_LAM, 0.08, 0
SUBSETS = {"ALL": None, "WC": ["weather", "calendar"], "WCP": ["weather", "calendar", "price"],
           "BC": ["boundary", "calendar"], "BWC": ["boundary", "weather", "calendar"]}
MLP_SUBSETS = ["ALL", "WC"]


def add_baselines(df):
    idx = df.index
    pos, neg = df.s.clip(lower=0), (-df.s).clip(lower=0)
    lagarr = lambda ser, k: ser.reindex(idx - pd.Timedelta(days=k)).to_numpy()
    P = np.vstack([lagarr(pos, k) for k in range(7, 63)])
    N = np.vstack([lagarr(neg, k) for k in range(7, 63)])
    ps, ns = np.nansum(P, 0), np.nansum(N, 0)
    df["b_tau56"] = np.where(ps + ns > 0, ps / (ps + ns), np.nan)
    w = 0.5 ** (np.arange(P.shape[0]) / 14.0)
    pw, nw = np.nansum(P * w[:, None], 0), np.nansum(N * w[:, None], 0)
    df["b_tau_ewm14"] = np.where(pw + nw > 0, pw / (pw + nw), np.nan)
    return df


def recency_w(index, end, half_life):
    age = (end - index).total_seconds().to_numpy() / 86400.0
    return 0.5 ** (age / half_life)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recal(tau_val, s_val, tau_test):
    if np.ptp(tau_val) < 1e-6:
        return tau_test, tau_val
    lr = LogisticRegression(C=1e4)
    lr.fit(logit(tau_val)[:, None], (s_val > 0).astype(int), sample_weight=np.abs(s_val) + 1e-6)
    f = lambda t: lr.predict_proba(logit(t)[:, None])[:, 1]
    return f(tau_test), f(tau_val)


def dec_cost(tau, s, L, table, lam):
    return float(np.mean(E.oracle_gain(L, s, lam) - E.gain(E.u_of(tau, table), L, s, lam)))


def val_metrics(tau, s, L, table):
    st = E.tau_stats(tau, s)
    st["dec"] = dec_cost(tau, s, L, table, SEL_LAM)
    return st


def main():
    t_start = time.time()
    rng = np.random.default_rng(20261130)
    df = add_baselines(E.build_frame())
    print(f"[data] {len(df)} 小时，设备 {E.DEV}", flush=True)
    eps = {(m, sd): E.make_eps(df.e_sys.to_numpy(), m, sd) for m in E.MAPES for sd in E.SEEDS}
    valid_from = df.index.min() + pd.Timedelta(days=35)
    idx = df.index

    pred_rows, daily_rows, month_rows, sel_log = [], [], [], []
    for mon in E.TEST_MONTHS:
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_end = t0 - pd.Timedelta(days=6)
        tr_mask = (idx >= valid_from) & (idx < tr_end)
        fit_mask = tr_mask & (idx < tr_end - pd.Timedelta(days=VAL_DAYS))
        val_mask = tr_mask & ~fit_mask
        te_mask = (idx >= t0) & (idx < t1)
        tr, fit, val, te = df[tr_mask], df[fit_mask], df[val_mask], df[te_mask]
        s_tr, s_fit, s_val, s_te = tr.s.to_numpy(), fit.s.to_numpy(), val.s.to_numpy(), te.s.to_numpy()
        clim = np.clip(s_tr, 0, None).sum() / np.abs(s_tr).sum()

        e_sel = eps[(SEL_MAPE, SEL_SEED)]
        table_val = E.u_table(e_sel[fit_mask], SEL_LAM, rng)
        L_val = 1 + e_sel[val_mask]

        anchor_val = val.p_tau28.fillna(clim).to_numpy()
        anchor_te = te.p_tau28.fillna(clim).to_numpy()

        cands = {}  # name -> (tau_val, tau_test)
        for sub, groups in SUBSETS.items():
            fc = E.feature_cols(df, groups)
            for rw in (False, True):
                def wts(part, end):
                    w = np.abs(part.s.to_numpy()) + 1e-6
                    return w * recency_w(part.index, end, HALF_LIFE) if rw else w
                learners = [("LGB", lambda Xa, ya, wa, Xb: E.lgb_cls(Xa, ya, wa, Xb))]
                if sub in MLP_SUBSETS:
                    def mlp(Xa, ya, wa, Xb):
                        A, B = E.standardize(Xa, Xb)
                        return E.mlp_wcls(A, ya.astype(np.float32), wa, B)
                    learners.append(("MLP", mlp))
                for lname, learn in learners:
                    tv = learn(fit[fc].to_numpy(float), (s_fit > 0).astype(int), wts(fit, fit.index.max()),
                               val[fc].to_numpy(float))
                    tt = learn(tr[fc].to_numpy(float), (s_tr > 0).astype(int), wts(tr, tr.index.max()),
                               te[fc].to_numpy(float))
                    base = f"{lname}_{sub}_{'RW' if rw else 'EQ'}"
                    cands[base + "_RAW"] = (tv, tt)
                    tt_c, tv_c = recal(tv, s_val, tt)
                    cands[base + "_CAL"] = (tv_c, tt_c)
                    best_k, best_c = 1.0, np.inf
                    for k in np.linspace(0, 1.2, 13):
                        c = dec_cost(np.clip(anchor_val + k * (tv - anchor_val), 0, 1), s_val, L_val, table_val, SEL_LAM)
                        if c < best_c:
                            best_k, best_c = k, c
                    cands[base + "_SHR"] = (np.clip(anchor_val + best_k * (tv - anchor_val), 0, 1),
                                            np.clip(anchor_te + best_k * (tt - anchor_te), 0, 1))
                    sel_log.append(dict(month=str(mon), cand=base, shrink_k=best_k))

        vm = pd.DataFrame({k: val_metrics(v[0], s_val, L_val, table_val) for k, v in cands.items()}).T
        picks = {"SEL_DEC": vm.dec.idxmin(), "SEL_BRIER": vm.wbrier.idxmin(),
                 "SEL_AUC": vm.auc.idxmax(), "SEL_WACC": vm.wacc.idxmax()}
        sel_log.append(dict(month=str(mon), **picks))

        tau = {"CLIM": np.full(len(te), clim),
               "RECENT28": anchor_te,
               "RECENT56": te.b_tau56.fillna(clim).to_numpy(),
               "EWM14": te.b_tau_ewm14.fillna(clim).to_numpy()}
        for k, v in picks.items():
            tau[k] = cands[v][1]
        tau["ENS_R28_SELDEC"] = 0.5 * (anchor_te + tau["SEL_DEC"])
        for k, v in cands.items():
            tau["C:" + k] = v[1]

        rec = pd.DataFrame({"dt": te.index, "s": s_te})
        for k, v in tau.items():
            if not k.startswith("C:"):
                rec["tau_" + k] = v
        pred_rows.append(rec)

        days = te.index.normalize()
        for mape in E.MAPES:
            for sd in E.SEEDS:
                e_all = eps[(mape, sd)]
                e_tr, L_te = e_all[tr_mask], 1 + e_all[te_mask]
                med = np.median(e_tr)
                for lam in LAMBDAS:
                    table = E.u_table(e_tr, lam, rng)
                    g_or = E.oracle_gain(L_te, s_te, lam)
                    bids = {k: E.u_of(v, table) for k, v in tau.items()}
                    bids["LOAD_ONLY"] = np.full(len(te), 1 + med)
                    for k, u in bids.items():
                        exc = g_or - E.gain(u, L_te, s_te, lam)
                        month_rows.append((k, lam, mape, sd, str(mon), exc.sum(), len(exc)))
                        if lam == E.BASE_LAM and mape == E.BASE_MAPE:
                            dsum = pd.Series(exc).groupby(days).agg(["sum", "count"])
                            daily_rows.append(pd.DataFrame({"model": k, "seed": sd, "day": dsum.index,
                                                            "exc_sum": dsum["sum"].to_numpy(),
                                                            "n": dsum["count"].to_numpy()}))
        print(f"[{mon}] 候选 {len(cands)}，SEL_DEC={picks['SEL_DEC']}，SEL_BRIER={picks['SEL_BRIER']}，"
              f"用时 {time.time() - t_start:.0f}s", flush=True)
        for k, v in tau.items():
            if k.startswith("C:"):
                rec["tau_" + k] = v
        pred_rows[-1] = rec

    pred = pd.concat(pred_rows, ignore_index=True)
    monthly = pd.DataFrame(month_rows, columns=["model", "lam", "mape", "seed", "month", "exc_sum", "n"])
    daily = pd.concat(daily_rows, ignore_index=True)
    out = E.OUT
    pred.to_csv(out / "exp1b_pred.csv.gz", index=False)
    monthly.to_csv(out / "exp1b_monthly.csv.gz", index=False)
    daily.to_csv(out / "exp1b_daily.csv.gz", index=False)
    pd.DataFrame(sel_log).to_csv(out / "exp1b_selection.csv", index=False)

    agg = monthly.groupby(["model", "lam", "mape", "seed"])[["exc_sum", "n"]].sum()
    exc = (agg.exc_sum / agg.n).groupby(["model", "lam", "mape"]).mean()
    sav = (exc.xs("LOAD_ONLY", level="model") - exc).unstack("lam")
    sav.to_csv(out / "exp1b_savings.csv")

    s_all = pred.s.to_numpy()
    stats, cf = {}, {}
    for c in [c for c in pred.columns if c.startswith("tau_")]:
        t = pred[c].to_numpy()
        stats[c[4:]] = E.tau_stats(t, s_all)
        cf[c[4:]] = {f"cap{int(cap * 100)}": float(cap * np.mean(s_all * np.sign(t - 0.5))) for cap in CAPS}
    stats = pd.DataFrame(stats).T.join(pd.DataFrame(cf).T)
    stats.to_csv(out / "exp1b_stats.csv")

    mm = monthly[(monthly.lam == E.BASE_LAM) & (monthly.mape == E.BASE_MAPE)]
    mexc = mm.groupby(["model", "month"])[["exc_sum", "n"]].sum()
    mexc = (mexc.exc_sum / mexc.n).unstack("model")
    msav = mexc.sub(mexc["LOAD_ONLY"], axis=0).mul(-1)
    msav.to_csv(out / "exp1b_month_savings_base.csv")

    per_day = daily.groupby(["model", "day"])[["exc_sum", "n"]].sum()
    piv, n_day = per_day.exc_sum.unstack("model"), per_day.n.unstack("model").iloc[:, 0].to_numpy()
    bidx = np.random.default_rng(7).integers(0, len(piv), size=(2000, len(piv)))
    boot = {}
    for k in piv.columns:
        for ref in ["LOAD_ONLY", "RECENT28"]:
            d = (piv[ref] - piv[k]).to_numpy()
            v = d[bidx].sum(1) / n_day[bidx].sum(1)
            boot[f"{k}|vs_{ref}"] = dict(mean=float(d.sum() / n_day.sum()), lo=float(np.quantile(v, .025)),
                                         hi=float(np.quantile(v, .975)), p_le0=float(np.mean(v <= 0)))
    (out / "exp1b_bootstrap.json").write_text(json.dumps(boot, ensure_ascii=False, indent=1), encoding="utf-8")

    pd.set_option("display.width", 240)
    main_m = ["CLIM", "RECENT28", "RECENT56", "EWM14", "SEL_DEC", "SEL_BRIER", "SEL_AUC", "SEL_WACC", "ENS_R28_SELDEC"]
    print("\n相对 LOAD_ONLY 的节省（元/MWh，MAPE=8%），列为 λ0：")
    print(sav.xs(0.08, level="mape").loc[main_m].round(3).to_string())
    print("\n上界 λ0·E|s|：", {lam: round(lam * np.abs(s_all).mean(), 2) for lam in LAMBDAS})
    print("\n基准情形 95% 区间：")
    for k in main_m:
        a, b = boot[f"{k}|vs_LOAD_ONLY"], boot[f"{k}|vs_RECENT28"]
        print(f"  {k:16s} vs LOAD_ONLY {a['mean']:6.3f} [{a['lo']:.3f},{a['hi']:.3f}]   "
              f"vs RECENT28 {b['mean']:6.3f} [{b['lo']:.3f},{b['hi']:.3f}]")
    print("\n月度最差 / 亏损月数（基准情形）：")
    for k in main_m:
        print(f"  {k:16s} 最差 {msav[k].min():7.3f}  亏损月 {(msav[k] < 0).sum()}/{len(msav)}")
    print("\n统计指标与反事实（取消回收、申报上限 ±10%/±20% 时相对 u=1 的节省，元/MWh）：")
    print(stats.loc[main_m].round(4).to_string())
    print(f"\n完成，用时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
