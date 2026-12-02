#!/usr/bin/env bash
# Runs all experiments in the order used for the article. Outputs go to out/ (results/ is not touched).
# Hardware used for the article: 16 CPU cores, one GPU. Adjust --procs and OMP_NUM_THREADS to your machine.
set -euo pipefail
cd "$(dirname "$0")/.."
R=$(pwd)
PY=${PYTHON:-python}
export SPOT_ROOT=$R SPOT_DATA=$R/data SPOT_OUT=$R/out SPOT_LAM=${SPOT_LAM:-0.2} PYTHONWARNINGS=ignore
mkdir -p out
log() { echo "[$(date '+%F %T')] $*"; }

# 1. Spread forecasts with synthetic load (Exp. 1, 1b); their hourly forecasts feed all later experiments.
log "Exp. 1";  OMP_NUM_THREADS=16 $PY code/exp1_spread_value.py > out/exp1_full.log 2>&1
log "Exp. 1b"; OMP_NUM_THREADS=16 $PY code/exp1b_improve.py > out/exp1b.log 2>&1

# 2. Retrained learners (Exp. 8) and re-predicted Exp. 1 variants (Exp. 10).
log "Exp. 8 forecasts"
OMP_NUM_THREADS=16 $PY code/exp8_retrain.py --step 7 > out/exp8_step7.log 2>&1
for k in 0 1 2 3 4 5 6 7; do
  OMP_NUM_THREADS=2 $PY code/exp8_retrain.py --step 1 --parts 8 --part $k > out/exp8_step1_part$k.log 2>&1 &
done
wait
log "Exp. 10 forecasts"; OMP_NUM_THREADS=16 $PY code/exp10_family_tau.py > out/exp10_family.log 2>&1

# 3. Real-load evaluations.
log "Exps. 2-7, 11, 12"
OMP_NUM_THREADS=2 $PY -W ignore code/exp2_real_load.py --draws 20 --procs 14 > out/exp2.log 2>&1
OMP_NUM_THREADS=2 $PY -W ignore code/exp3_concurrent.py --draws 20 --procs 14 > out/exp3.log 2>&1
OMP_NUM_THREADS=2 $PY -W ignore code/exp4_joint_range.py --draws 20 --procs 14 > out/exp4.log 2>&1
OMP_NUM_THREADS=8 $PY code/exp5_halflife.py > out/exp5.log 2>&1
OMP_NUM_THREADS=8 $PY code/exp6_cf_real.py > out/exp6.log 2>&1
OMP_NUM_THREADS=4 $PY code/exp7_extended.py > out/exp7.log 2>&1
OMP_NUM_THREADS=8 $PY code/exp11_lag_cap.py > out/exp11_lag_cap.log 2>&1

# 4. Evaluations that need earlier outputs (Exp. 9 reads exp6_cf_summary.csv; Exps. 8 and 10 read the forecasts above).
log "Exps. 8-10 evaluation"
OMP_NUM_THREADS=16 $PY code/exp9_daily_cap.py > out/exp9.log 2>&1
OMP_NUM_THREADS=16 $PY code/exp8_10_eval.py --exp 8 > out/exp8_eval.log 2>&1
OMP_NUM_THREADS=16 $PY code/exp8_10_eval.py --exp 10 > out/exp10_eval.log 2>&1
log "done"
