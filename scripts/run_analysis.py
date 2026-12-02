"""Runs the analysis scripts in order: experiment outputs -> results/analysis, results/tables, results/figures.

Set SPOT_RESULTS to analyse a fresh run (default: results/experiments) and SPOT_LAM to the base case used for it.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["fig_data.py"],            # Table 3, Figs. 2-5 data
    ["fig_data.py", "robust"],  # Table 4
    ["dm_tests.py"],            # Table S2
    ["extra_analysis.py"],      # Tables S3-S10 data, Fig. 3d
    ["make_tables.py"],         # Tables 3-4
    ["make_supp_tables.py"],    # Tables S1-S10
    ["make_figures.py"],        # Figures 1-5
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
if "SPOT_RESULTS" in env:
    env["SPOT_RESULTS"] = str(Path(env["SPOT_RESULTS"]).resolve())
for step in STEPS:
    print(">>", " ".join(step), flush=True)
    log = ROOT / "results" / "analysis" / ("log_" + "_".join(s.replace(".py", "") for s in step) + ".txt")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, step[0], *step[1:]], cwd=ROOT / "analysis", env=env,
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"{step[0]} failed, see {log}")
print("done:", ", ".join(str(ROOT / "results" / d) for d in ("analysis", "tables", "figures")))
