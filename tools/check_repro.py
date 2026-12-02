"""Compares experiment outputs of a re-run with the archived ones, row by row after sorting.

Usage: python tools/check_repro.py FILE [FILE ...] [--new out] [--old results/experiments] [--models M1,M2]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--new", default=str(ROOT / "out"))
ap.add_argument("--old", default=str(ROOT / "results" / "experiments"))
ap.add_argument("--models", default=None, help="compare only rows of these models")
args = ap.parse_args()

for f in args.files:
    a, b = pd.read_csv(Path(args.old) / f), pd.read_csv(Path(args.new) / f)
    if args.models:
        keep = args.models.split(",")
        a, b = a[a.model.isin(keep)], b[b.model.isin(keep)]
    num = [c for c in a.columns if a[c].dtype.kind == "f"]
    key = [c for c in a.columns if c not in num]
    a, b = (x.sort_values(key + num, ignore_index=True) for x in (a, b))
    if a.shape != b.shape:
        print(f, "shapes differ:", a.shape, b.shape)
        continue
    x, y = a[num].to_numpy(), b[num].to_numpy()
    diff = np.abs(x - y)
    print(f, a.shape, "keys equal:", a[key].equals(b[key]), "max abs diff:", np.nanmax(diff),
          "max rel diff:", np.nanmax(diff / (np.abs(x) + 1e-9)))
    if "model" in a:
        bad = a.loc[np.nan_to_num(diff).max(1) > 1e-6, "model"].value_counts()
        if len(bad):
            print("  models with differences:", bad.to_dict())
