# -*- coding: utf-8 -*-
"""把 EWELD（386 个华南工商业用户，15 分钟）整理为逐小时宽表，并统计目标窗口内的数据完整度。

输出 eweld_hourly.npz：time（小时时间戳，int64 纳秒）、users、section（ISIC 门类）、X（float32，小时均值）。
"""
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ZIP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "EWELD.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "eweld_hourly.npz"
START, END = "2019-10-01", "2022-08-31 23:00"

z = zipfile.ZipFile(ZIP)
files = [n for n in z.namelist() if n.startswith("EWELD/Electricity Consumption/") and n.endswith(".csv")]
grid = pd.date_range(START, END, freq="h")
users, sections, cols = [], [], []
for n in files:
    parts = n.split("/")
    uid = parts[-1][:-4]
    d = pd.read_csv(z.open(n))
    t = pd.to_datetime(d["Time"], errors="coerce")
    v = pd.to_numeric(d["Value"], errors="coerce")
    s = pd.Series(v.to_numpy(), index=t).dropna()
    s = s[~s.index.duplicated()]
    h = s.resample("h").mean()
    cols.append(h.reindex(grid).to_numpy(np.float32))
    users.append(uid)
    sections.append(parts[2])
X = np.vstack(cols).T
np.savez_compressed(OUT, time=grid.asi8, users=np.array(users), section=np.array(sections), X=X)
print(f"{len(users)} 个用户，{len(grid)} 小时，写入 {OUT}（{OUT.stat().st_size / 1e6:.1f} MB）")

for weeks in (208, 260):
    lo = pd.Timestamp("2025-01-01") - pd.Timedelta(weeks=weeks) - pd.Timedelta(days=40)
    hi = pd.Timestamp("2026-05-23 23:00") - pd.Timedelta(weeks=weeks)
    m = (grid >= lo) & (grid <= hi)
    cov = np.mean(~np.isnan(X[m]), axis=0)
    pos = np.nanmean(X[m], axis=0) > 0
    ok = (cov >= 0.95) & pos
    sec = pd.Series(sections)[ok].value_counts().to_dict()
    print(f"平移 {weeks} 周：窗口 {lo.date()} ~ {hi.date()}，完整度≥95% 的用户 {ok.sum()} 个，"
          f"≥90% {((cov >= 0.90) & pos).sum()} 个；门类 {sec}")
