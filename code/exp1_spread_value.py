# -*- coding: utf-8 -*-
"""实验 1：偏差收益回收规则下，价差预测的决策价值（月度滚动回测）。

规则：广东电力现货市场结算实施细则（2025/2026 修订）§9.2.4 用户侧偏差收益转移。
记 s = 实时价 − 日前价（用户侧统一结算点），L 为实际用电，q 为日前申报，
售电公司保留的价差收益为
    G = s·min(q, (1+λ0)L)   (s > 0)
    G = s·max(q, (1−λ0)L)   (s < 0)
两阶段决策只需 τ(X) = E[s⁺|X] / E[|s| | X] 与负荷误差分布；
上界（价差与负荷全知）为 G* = L·s + λ0·L·|s|。

售电公司负荷缺失：用全网 D-1 负荷预测相对误差加独立噪声构造虚拟售电公司（目标 MAPE 3% / 8%）。
申报时可用信息遵循 GD-Spot 数据字典：D-1 边界预测与气象预报、日前节点价滞后 1 天、
实际负荷滞后 2 天、统一结算点价滞后 7 天。
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA = Path(os.environ.get("SPOT_DATA", str(Path(__file__).resolve().parents[1] / "data")))
OUT = Path(os.environ.get("SPOT_OUT", str(Path(__file__).resolve().parents[1] / "out")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THREADS = int(os.environ.get("OMP_NUM_THREADS", "16"))

LAMBDAS = [0.0, 0.03, 0.05, 0.10, 0.20]
MAPES = [0.03, 0.08]
SEEDS = [0, 1, 2]
BASE_LAM, BASE_MAPE = float(os.environ.get("SPOT_LAM", "0.2")), 0.08
TEST_MONTHS = pd.period_range("2025-07", "2026-05", freq="M")
UG = np.linspace(0.5, 1.5, 1001)
TG = np.linspace(0.0, 1.0, 401)


# ---------------------------------------------------------------- 数据与特征
def hourly(name, hour_col="hour_hhmm", **kw):
    d = pd.read_csv(DATA / name, **kw)
    if hour_col == "hour_int":
        d["dt"] = pd.to_datetime(d["date"]) + pd.to_timedelta(d["hour_int"], unit="h")
    else:
        d["dt"] = pd.to_datetime(d["date"] + " " + d["hour_hhmm"])
    return d.drop(columns=["date", hour_col]).groupby("dt").mean(numeric_only=True)


def build_frame():
    px = hourly("legacy_settlement.csv")
    df = pd.DataFrame(index=px.index)
    df["da"], df["rt"] = px.day_ahead_price, px.real_time_price
    df["s"] = df.rt - df.da
    idx, day = df.index, df.index.normalize()

    def lag(series, days):
        return series.reindex(idx - pd.Timedelta(days=days)).to_numpy()

    def lagmean(series, d0, d1):
        return np.nanmean(np.vstack([lag(series, k) for k in range(d0, d1 + 1)]), axis=0)

    fc = hourly("boundary_forecast_d1.csv").reindex(idx)
    fc.columns = ["f_" + c.replace("_forecast", "").replace("_mw", "") for c in fc.columns]
    df = df.join(fc)
    df["f_pv_share"] = df.f_pv / df.f_load
    df["f_re_share"] = (df.f_pv + df.f_wind) / df.f_load
    df["f_margin"] = df.f_gen_total - df.f_load
    df["f_res_ratio"] = df.f_reserve_up / df.f_load
    g = df.groupby(day)
    df["f_load_dmax"] = g.f_load.transform("max")
    df["f_load_rel"] = df.f_load / df.f_load_dmax
    df["f_net_dmin"] = g.f_net_load.transform("min")
    df["f_pv_dsum"] = g.f_pv.transform("sum")
    df["f_load_chg"] = df.f_load - lag(df.f_load, 1)

    we = hourly("west_to_east_channels.csv", "hour_int").reindex(idx)
    keep = [c for c in we.columns if c.startswith("fc_")] + ["we_total_forecast_mw", "must_on_forecast_mw", "must_off_forecast_mw"]
    df = df.join(we[keep].add_prefix("w_"))

    wx = pd.read_csv(DATA / "weather_21city_d1_forecast.csv",
                     usecols=["date", "hour_hhmm", "temperature_c", "shortwave_radiation_wm2",
                              "wind_speed_100m_ms", "cloud_cover_pct", "relative_humidity_pct"])
    wx["dt"] = pd.to_datetime(wx.date + " " + wx.hour_hhmm)
    agg = wx.groupby("dt").agg(x_temp=("temperature_c", "mean"), x_tmax=("temperature_c", "max"),
                               x_rad=("shortwave_radiation_wm2", "mean"), x_wind=("wind_speed_100m_ms", "mean"),
                               x_cloud=("cloud_cover_pct", "mean"), x_rh=("relative_humidity_pct", "mean"))
    df = df.join(agg.reindex(idx))

    cal = pd.read_csv(DATA / "calendar.csv")
    cal["date"] = pd.to_datetime(cal.date)
    c = cal.set_index("date").reindex(day)
    for k in ["is_workday", "is_holiday", "is_in_lieu", "days_to_spring_festival"]:
        df["c_" + k] = c[k].to_numpy()
    df["c_hour"] = idx.hour
    df["c_dow"] = idx.dayofweek
    doy = idx.dayofyear.to_numpy()
    df["c_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["c_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    pos, neg = df.s.clip(lower=0), (-df.s).clip(lower=0)
    df["p_s_l7"], df["p_da_l7"], df["p_rt_l7"] = lag(df.s, 7), lag(df.da, 7), lag(df.rt, 7)
    df["p_s_m7"] = lagmean(df.s, 7, 13)
    p7, n7 = lagmean(pos, 7, 13), lagmean(neg, 7, 13)
    p28, n28 = lagmean(pos, 7, 34), lagmean(neg, 7, 34)
    df["p_pos28"], df["p_neg28"] = p28, n28
    df["p_tau7"], df["p_tau28"] = p7 / (p7 + n7), p28 / (p28 + n28)
    df["p_dabs_l7"] = lag(df.s.abs().groupby(day).transform("mean"), 7)
    df["p_ds_l7"] = lag(df.s.groupby(day).transform("mean"), 7)

    nod = hourly("nodal_price.csv").day_ahead_nodal_price
    nod_day = nod.groupby(nod.index.normalize()).transform("mean")
    df["n_da_l1"] = nod.reindex(idx - pd.Timedelta(days=1)).to_numpy()
    df["n_da_dmean_l1"] = nod_day.reindex(idx - pd.Timedelta(days=1)).to_numpy()
    df["n_da_l1_minus_l7"] = df.n_da_l1 - df.p_da_l7

    la = hourly("boundary_actual.csv").load_actual_mw.reindex(idx)
    err = la / df.f_load - 1
    df["l_err_l2"] = lag(err, 2)
    df["l_err_d_l2"] = lag(err.groupby(day).transform("mean"), 2)
    df["e_sys"] = err.to_numpy()
    return df


FEATURE_GROUPS = {
    "boundary": ("f_", "w_"),
    "weather": ("x_",),
    "calendar": ("c_",),
    "price": ("p_", "n_"),
    "load_lag": ("l_",),
}


def feature_cols(df, groups=None):
    groups = groups or list(FEATURE_GROUPS)
    pref = tuple(p for gname in groups for p in FEATURE_GROUPS[gname])
    return [c for c in df.columns if c.startswith(pref)]


# ---------------------------------------------------------------- 规则与决策
def gain(u, L, s, lam):
    return np.where(s > 0, s * np.minimum(u, (1 + lam) * L), s * np.maximum(u, (1 - lam) * L))


def oracle_gain(L, s, lam):
    return L * s + lam * L * np.abs(s)


def u_table(eps_tr, lam, rng):
    e = eps_tr if len(eps_tr) <= 6000 else rng.choice(eps_tr, 6000, replace=False)
    L = 1 + e
    A = np.minimum(UG[:, None], (1 + lam) * L[None, :]).mean(1)
    B = np.maximum(UG[:, None], (1 - lam) * L[None, :]).mean(1)
    obj = TG[:, None] * A[None, :] - (1 - TG)[:, None] * B[None, :]
    return UG[obj.argmax(1)]


def u_of(tau, table):
    return np.interp(np.clip(tau, 0, 1), TG, table)


def make_eps(e_sys, mape, seed):
    z = np.random.default_rng(1000 + seed).standard_normal(len(e_sys))
    e0 = np.nan_to_num(e_sys)
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(np.abs(e0 + mid * z)) < mape else (lo, mid)
    return e0 + (lo + hi) / 2 * z


# ---------------------------------------------------------------- 模型
LGB_BASE = dict(learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                n_jobs=THREADS, verbose=-1)


def lgb_reg(X, y, Xt, params=None, w=None):
    m = lgb.LGBMRegressor(**{**LGB_BASE, **(params or {})})
    m.fit(X, y, sample_weight=w)
    return m.predict(Xt)


def lgb_cls(X, y, w, Xt, params=None):
    m = lgb.LGBMClassifier(**{**LGB_BASE, **(params or {})})
    m.fit(X, y, sample_weight=w)
    return m.predict_proba(Xt)[:, 1]


def tau_pm(a, b):
    a, b = np.clip(a, 1e-3, None), np.clip(b, 1e-3, None)
    return a / (a + b)


class MLP(torch.nn.Module):
    def __init__(self, d, h=128, p=0.1):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(p),
                                       torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(p),
                                       torch.nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def standardize(X, Xt):
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    f = lambda Z: np.nan_to_num((Z - mu) / sd).astype(np.float32)
    return f(X), f(Xt)


def train_mlp(X, Xt, loss_fn, seed, epochs=400, lr=1e-3, wd=1e-4):
    """时间序列末 15% 作验证集做早停；loss_fn(out, sl) 在样本切片 sl 上计算损失。"""
    torch.manual_seed(seed)
    n = len(X)
    n_va = max(int(n * 0.15), 200)
    tr_sl, va_sl = slice(0, n - n_va), slice(n - n_va, n)
    xt = torch.tensor(X, device=DEV)
    model = MLP(X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state = np.inf, None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(xt[tr_sl]), tr_sl)
        loss.backward()
        opt.step()
        if ep % 5 == 4:
            model.eval()
            with torch.no_grad():
                v = loss_fn(model(xt[va_sl]), va_sl).item()
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xt, device=DEV)).cpu().numpy()


def mlp_wcls(X, y, w, Xt, seeds=(0, 1, 2)):
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    wt = torch.tensor(w / w.mean(), dtype=torch.float32, device=DEV)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    fn = lambda out, sl: (bce(out, yt[sl], reduction="none") * wt[sl]).mean()
    return np.mean([1 / (1 + np.exp(-train_mlp(X, Xt, fn, sd))) for sd in seeds], axis=0)


def mlp_e2e(X, s, L, lam, Xt, seed, scale):
    """直接输出申报比例 u = q / L̂ ∈ (0.5, 1.5)，最小化回收规则下的实际成本。"""
    st = torch.tensor(s / scale, dtype=torch.float32, device=DEV)
    Lt = torch.tensor(L, dtype=torch.float32, device=DEV)

    def fn(out, sl):
        u = 0.5 + torch.sigmoid(out)
        ss, LL = st[sl], Lt[sl]
        g = torch.where(ss > 0, ss * torch.minimum(u, (1 + lam) * LL), ss * torch.maximum(u, (1 - lam) * LL))
        return -g.mean()

    return 0.5 + 1 / (1 + np.exp(-train_mlp(X, Xt, fn, seed, epochs=600, lr=2e-3)))


# ---------------------------------------------------------------- 主流程
def tau_stats(tau, s, shat=None):
    y = (s > 0).astype(float)
    w = np.abs(s)
    r = {"wbrier": float(np.sum(w * (tau - y) ** 2) / w.sum()),
         "acc": float(np.mean((tau > 0.5) == (y > 0))),
         "wacc": float(np.sum(w * ((tau > 0.5) == (y > 0))) / w.sum()),
         "auc": float(roc_auc_score(y, tau)) if np.ptp(tau) > 0 else 0.5}
    if shat is not None:
        r["rmse_s"] = float(np.sqrt(np.mean((shat - s) ** 2)))
        r["mae_s"] = float(np.mean(np.abs(shat - s)))
    return r


def random_family(n, rng):
    subsets = [None, ["boundary", "weather", "calendar"], ["boundary", "calendar", "price"],
               ["price", "calendar"], ["boundary", "calendar"], ["calendar"], ["weather", "calendar"]]
    fam = []
    for i in range(n):
        fam.append(dict(
            name=f"F{i:02d}",
            kind=["PM", "WCLS", "POINT"][i % 3],
            groups=subsets[rng.integers(len(subsets))],
            params=dict(num_leaves=int(rng.choice([4, 8, 15, 31, 63])),
                        n_estimators=int(rng.choice([50, 150, 400, 1000])),
                        learning_rate=float(rng.choice([0.01, 0.03, 0.1])),
                        min_child_samples=int(rng.choice([20, 50, 200])),
                        colsample_bytree=float(rng.choice([0.5, 0.8, 1.0])))))
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", type=int, default=30)
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--months", type=int, default=len(TEST_MONTHS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rng = np.random.default_rng(20261130)

    df = build_frame()
    feats = feature_cols(df)
    print(f"[data] {len(df)} 小时 {df.index.min()} ~ {df.index.max()}，特征 {len(feats)} 个，设备 {DEV}", flush=True)
    eps = {(m, sd): make_eps(df.e_sys.to_numpy(), m, sd) for m in MAPES for sd in SEEDS}
    family = random_family(args.family, rng)
    valid_from = df.index.min() + pd.Timedelta(days=35)

    pred_rows, daily_rows, fam_stats = [], [], []
    for mi, mon in enumerate(TEST_MONTHS[: args.months]):
        t0, t1 = mon.start_time, (mon + 1).start_time
        tr_mask = (df.index >= valid_from) & (df.index < t0 - pd.Timedelta(days=6))
        te_mask = (df.index >= t0) & (df.index < t1)
        tr, te = df[tr_mask], df[te_mask]
        if len(te) == 0:
            continue
        X, Xt = tr[feats].to_numpy(float), te[feats].to_numpy(float)
        s_tr, s_te = tr.s.to_numpy(), te.s.to_numpy()
        pos, neg = np.clip(s_tr, 0, None), np.clip(-s_tr, 0, None)
        ycls, wcls = (s_tr > 0).astype(int), np.abs(s_tr) + 1e-6

        tau, shat = {}, {}
        tau["CLIM"] = np.full(len(te), pos.sum() / (pos.sum() + neg.sum()))
        th = pd.Series(pos).groupby(tr.c_hour.to_numpy()).sum() / pd.Series(np.abs(s_tr)).groupby(tr.c_hour.to_numpy()).sum()
        tau["HOUR"] = th.reindex(te.c_hour).fillna(tau["CLIM"][0]).to_numpy()
        tau["RECENT28"] = te.p_tau28.fillna(tau["CLIM"][0]).to_numpy()
        a, b = lgb_reg(X, pos, Xt), lgb_reg(X, neg, Xt)
        tau["LGB_PM"], shat["LGB_PM"] = tau_pm(a, b), a - b
        tau["LGB_WCLS"] = lgb_cls(X, ycls, wcls, Xt)
        shat["LGB_POINT"] = lgb_reg(X, s_tr, Xt)
        Xs, Xts = standardize(X, Xt)
        tau["MLP_WCLS"] = mlp_wcls(Xs, ycls.astype(np.float32), wcls, Xts)

        fam_pred = {}
        for f in family:
            fc = feature_cols(df, f["groups"])
            Xf, Xtf = tr[fc].to_numpy(float), te[fc].to_numpy(float)
            if f["kind"] == "PM":
                a_, b_ = lgb_reg(Xf, pos, Xtf, f["params"]), lgb_reg(Xf, neg, Xtf, f["params"])
                fam_pred[f["name"]] = (tau_pm(a_, b_), a_ - b_)
            elif f["kind"] == "WCLS":
                fam_pred[f["name"]] = (lgb_cls(Xf, ycls, wcls, Xtf, f["params"]), None)
            else:
                sh = lgb_reg(Xf, s_tr, Xtf, f["params"])
                fam_pred[f["name"]] = (None, sh)

        rec = pd.DataFrame({"dt": te.index, "s": s_te, "e_sys": te.e_sys.to_numpy()})
        for k, v in tau.items():
            rec["tau_" + k] = v
        for k, v in shat.items():
            rec["shat_" + k] = v
        pred_rows.append(rec)

        days = te.index.normalize()
        scale = np.mean(np.abs(s_tr))
        for mape in MAPES:
            for sd in SEEDS:
                e_all = eps[(mape, sd)]
                e_tr, e_te = e_all[tr_mask], e_all[te_mask]
                L_te = 1 + e_te
                med = np.median(e_tr)
                for lam in LAMBDAS:
                    table = u_table(e_tr, lam, rng)
                    g_or = oracle_gain(L_te, s_te, lam)
                    bids = {k: u_of(v, table) for k, v in tau.items()}
                    bids["LOAD_ONLY"] = np.full(len(te), 1 + med)
                    bids["LGB_POINT_SIGN"] = (1 + med) * (1 + lam * np.sign(shat["LGB_POINT"]))
                    if not args.no_e2e:
                        bids["MLP_E2E"] = mlp_e2e(Xs, s_tr, 1 + e_tr, lam, Xts, sd, scale)
                    for fname, (ft, fsh) in fam_pred.items():
                        bids[fname] = u_of(ft, table) if ft is not None else (1 + med) * (1 + lam * np.sign(fsh))
                    for k, u in bids.items():
                        exc = g_or - gain(u, L_te, s_te, lam)
                        dsum = pd.Series(exc).groupby(days).agg(["sum", "count"])
                        daily_rows.append(pd.DataFrame({"model": k, "lam": lam, "mape": mape, "seed": sd,
                                                        "day": dsum.index, "exc_sum": dsum["sum"].to_numpy(),
                                                        "n": dsum["count"].to_numpy()}))
        for fname, (ft, fsh) in fam_pred.items():
            fam_stats.append(pd.DataFrame({"model": fname, "dt": te.index, "s": s_te,
                                           "tau": ft if ft is not None else np.where(fsh > 0, 1.0, 0.0),
                                           "shat": fsh if fsh is not None else np.nan}))
        print(f"[{mon}] 训练 {len(tr)} 测试 {len(te)} 用时 {time.time() - t_start:.0f}s", flush=True)

    pred = pd.concat(pred_rows, ignore_index=True)
    daily = pd.concat(daily_rows, ignore_index=True)
    pred.to_csv(OUT / "exp1_pred.csv.gz", index=False)
    daily.to_csv(OUT / "exp1_daily.csv.gz", index=False)

    # 汇总：每 MWh 额外成本（相对价差与负荷全知的上界），元/MWh
    summ = (daily.groupby(["model", "lam", "mape", "seed"])[["exc_sum", "n"]].sum()
            .assign(exc=lambda d: d.exc_sum / d.n).groupby(["model", "lam", "mape"]).exc.mean().unstack(["lam"]))
    summ.to_csv(OUT / "exp1_summary.csv")

    s_all = pred.s.to_numpy()
    stats = {}
    for k in [c[4:] for c in pred.columns if c.startswith("tau_")]:
        sh = pred.get("shat_" + k)
        stats[k] = tau_stats(pred["tau_" + k].to_numpy(), s_all, None if sh is None else sh.to_numpy())
    stats["LGB_POINT"] = tau_stats(np.where(pred.shat_LGB_POINT > 0, 1.0, 0.0), s_all, pred.shat_LGB_POINT.to_numpy())
    fs = pd.concat(fam_stats, ignore_index=True)
    for k, g in fs.groupby("model"):
        stats[k] = tau_stats(g.tau.to_numpy(), g.s.to_numpy(), None if g.shat.isna().all() else g.shat.to_numpy())
    stats = pd.DataFrame(stats).T
    stats.to_csv(OUT / "exp1_stats.csv")

    base = daily[(daily.lam == BASE_LAM) & (daily.mape == BASE_MAPE)]
    per_day = base.groupby(["model", "day"])[["exc_sum", "n"]].sum()
    piv_sum = per_day.exc_sum.unstack("model")
    piv_n = per_day.n.unstack("model").iloc[:, 0]
    boot = {}
    brng = np.random.default_rng(7)
    D = len(piv_sum)
    idx = brng.integers(0, D, size=(2000, D))
    for ref in ["LOAD_ONLY", "CLIM"]:
        for k in piv_sum.columns:
            diff = (piv_sum[ref] - piv_sum[k]).to_numpy()
            vals = diff[idx].sum(1) / piv_n.to_numpy()[idx].sum(1)
            boot[f"{k}|vs_{ref}"] = dict(mean=float(diff.sum() / piv_n.sum()),
                                         lo=float(np.quantile(vals, 0.025)), hi=float(np.quantile(vals, 0.975)))
    with open(OUT / "exp1_bootstrap.json", "w", encoding="utf-8") as fh:
        json.dump(boot, fh, ensure_ascii=False, indent=1)

    bound = {str(lam): float(lam * np.mean(np.abs(s_all))) for lam in LAMBDAS}
    meta = dict(features=feats, n_test=len(pred), test_months=[str(m) for m in TEST_MONTHS[: args.months]],
                bound_lam_E_abs_s=bound, family=family, minutes=(time.time() - t_start) / 60)
    with open(OUT / "exp1_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1, default=str)

    pd.set_option("display.width", 220)
    main_models = ["LOAD_ONLY", "CLIM", "HOUR", "RECENT28", "LGB_PM", "LGB_WCLS", "LGB_POINT_SIGN", "MLP_WCLS", "MLP_E2E"]
    print("\n额外成本（元/MWh，相对价差与负荷全知；越低越好），列为 λ0：")
    print(summ.loc[[m for m in main_models if m in summ.index.get_level_values(0)]].round(3).to_string())
    print("\n价差全知上界 λ0·E|s|：", {k: round(v, 2) for k, v in bound.items()})
    print("\n统计指标：")
    print(stats.loc[[m for m in main_models if m in stats.index] + ["LGB_POINT"]].round(4).to_string())
    print("\n基准情形（λ0=5%，MAPE=8%）相对 LOAD_ONLY 的节省（元/MWh，95% 区间）：")
    for k, v in boot.items():
        if k.endswith("vs_LOAD_ONLY") and not k.startswith("F"):
            print(f"  {k.split('|')[0]:16s} {v['mean']:7.3f}  [{v['lo']:.3f}, {v['hi']:.3f}]")
    print(f"\n完成，用时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
