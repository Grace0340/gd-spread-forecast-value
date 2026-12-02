# Decision value of spread forecasts under Guangdong's deviation-gain recovery rule

Code for the article

> Yao Guo and Penggui Peng. *How much is a price forecast worth to a retailer? Deviation-gain recovery rules and the decision value of spread forecasts in Guangdong's spot market.* Manuscript submitted to *Electric Power Systems Research*, 2026.

A retailer in Guangdong's spot market bids its customers' hourly consumption day ahead. The bid is settled at the day-ahead price, the deviation from metered consumption at the real-time price, and the gain on deviations beyond an allowed ratio λ0 is recovered (Article 9.2.4 of the Guangdong settlement rules). The code evaluates what a forecast of the real-time minus day-ahead price spread is worth to such a retailer: it decomposes the excess bidding cost with perfect-load and known-sign oracles, compares simple spread rules with machine-learning forecasts and validation-based selection, and evaluates stylised versions of the 2026 regional rule change.

The base case is **λ0 = 20%**; results for λ0 from 0 to 30% are reported as sensitivity analyses.

## Repository layout

| Path | Content |
|---|---|
| `code/` | Experiment scripts (Exps. 1–12), exactly as run for the article, with paths made relative to the repository |
| `analysis/` | Scripts that turn experiment outputs into the numbers, tables and figures of the article and its supplementary material |
| `scripts/run_experiments.sh` | Runs all experiments in the order used for the article (Linux) |
| `scripts/run_analysis.py` | Runs the analysis scripts in order (any platform) |
| `tools/verify_data.py` | Checks the input files against `data/SHA256SUMS.txt` |
| `tools/check_repro.py` | Compares a re-run of the experiments with the archived outputs |
| `data/` | Instructions for obtaining the input data (`data/README.md`); the data themselves are not redistributed |
| `results/` | Placeholder. The experiment outputs, tables and figures are released when the article is published |

Code comments and log messages are in Chinese; variable names, file names and outputs are in English.

## Experiments and where they are reported

| Exp. | Script(s) | Question | Reported in |
|---|---|---|---|
| 1 | `exp1_spread_value.py` | Value of rules, learners and 30 LightGBM variants with synthetic load; accuracy versus value | Table 3, Fig. 3 |
| 1b | `exp1b_improve.py` | Validation-based selection, calibration, shrinkage, ensemble; hourly-cap counterfactual | Table 3, Figs. 3–4 |
| 2 | `exp2_real_load.py` (input: `prep_eweld.py`) | EWELD loads shifted by 260 or 208 weeks: decomposition, portfolios, sectors, load forecasts | Tables 3–4, Fig. 2 |
| 3 | `exp3_concurrent.py` | Concurrent 2024 Guangdong loads and shifted pairings | Tables 3–4, Figs. 2, 5 |
| 4 | `exp4_joint_range.py` | Joint decision table; bid range | Table 4, Fig. 2c |
| 5 | `exp5_halflife.py` | Half-life of the exponentially weighted rule | Table S1 |
| 6 | `exp6_cf_real.py` | Hourly-cap counterfactual on real load | Table S3, Fig. 4b |
| 7 | `exp7_extended.py`, `rl_eval.py` | Rules over May 2024–May 2026 | Table S4 |
| 8 | `exp8_retrain.py`, `exp8_10_eval.py --exp 8` | Weekly and daily retraining of the learners | Table S5 |
| 9 | `exp9_daily_cap.py` | Counterfactual with hourly and daily caps | Table S3, Fig. 4b |
| 10 | `exp10_family_tau.py`, `exp8_10_eval.py --exp 10` | Accuracy versus value on real load | Table S6, Fig. 3d |
| 11 | `exp11_lag_cap.py` | Availability lag of settlement-point prices (2, 4, 7 days) | Table S8 |
| 12 | `exp11_lag_cap.py` (same run) | Level of the daily energy cap | Table S10 |
| – | `analysis/dm_tests.py`, `analysis/extra_analysis.py` | Diebold–Mariano tests, leave-one-month-out, risk, price-calendar holidays | Tables S2, S7, S9 |

## Requirements

- Python 3.12 with the packages in `requirements.txt` (`pip install -r requirements.txt`). `chinesecalendar` provides the 2024 holiday calendar.
- The analysis scripts were run on Windows 11 with Python 3.12.10 and exactly the versions in `requirements.txt`. They run in a few minutes on a laptop.
- The experiments were run on a Linux server (16 CPU cores, one NVIDIA RTX 4090 D GPU) running Ubuntu 22.04 with Python 3.12.3, numpy 2.5.5, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.3.0 (CUDA 12.1) and chinesecalendar 1.12.1 (`requirements-experiments.txt`). The MLP in Exps. 1, 1b, 8 and 10 uses the GPU if one is available and the CPU otherwise.

## Reproducing the tables and figures

The experiment outputs are released when the article is published. Place them in `results/` and run from the repository root:

```bash
pip install -r requirements.txt
python scripts/run_analysis.py
```

This reads `results/experiments/` and rewrites `results/analysis/`, `results/tables/` and `results/figures/`. The block-bootstrap seeds are fixed, so the outputs match the archived ones; those were produced on Windows, so on other systems the text files differ only in their line endings (the PDF figures also differ in their creation date).

## Re-running the experiments

1. Install the packages in `requirements-experiments.txt`, obtain the input data as described in `data/README.md` and check them with `python tools/verify_data.py`.
2. Run `bash scripts/run_experiments.sh`. It writes to `out/` and leaves `results/` untouched. The run takes several hours on the hardware above; the script lists the order and the parallelism used for the article.
3. Compare with the archived outputs, e.g. `python tools/check_repro.py exp2_daily.csv.gz exp7_daily.csv.gz`.
4. To analyse the new outputs, run `SPOT_RESULTS=out python scripts/run_analysis.py`. This writes `results/analysis/`, `results/tables/` and `results/figures/`.

Notes:

- `SPOT_LAM` sets the base case λ0 (default 0.2). Monthly results are stored for all λ0 on the grid; daily results, which the bootstrap intervals need, only for the base case. `SPOT_LAM=0.05 bash scripts/run_experiments.sh` reproduces the 5% base case of an earlier version of the manuscript.
- Exp. 1 stores daily results for every λ0 on its grid (0, 3, 5, 10 and 20%); its archived outputs come from the same pipeline run with `SPOT_LAM=0.05`, which only changes the summary printed at the end of its log. The forecasts of Exps. 8 and 10 (`exp8_retrain.py`, `exp10_family_tau.py`) do not depend on λ0 and were likewise taken from that run; their evaluation (`exp8_10_eval.py`) and all other experiments were rerun at λ0 = 20%.
- Rule-based forecasts, load forecasts and the counterfactuals are deterministic. Re-running Exp. 1b retrains its learners, which is not bit-reproducible across runs and hardware; in our two runs this changed only the selected (`SEL_*`) and ensemble (`ENS_*`) forecasts, by amounts that do not affect the conclusions.

## Data

All inputs are public under CC BY 4.0 and are cited in the article:

- GD-Spot v1.1 (prices, boundary forecasts, weather forecasts, calendar): https://doi.org/10.5281/zenodo.23856339
- EWELD (electricity consumption of industrial and commercial users): https://doi.org/10.1038/s41597-023-02503-6
- Guangdong Smart Grid AI dataset (2024 loads and prices), IEEE DataPort: https://doi.org/10.21227/9avf-qp24

Weather data by Open-Meteo.com (DWD ICON Global, CC BY 4.0), as included in GD-Spot.

## Licence

The code (`code/`, `analysis/`, `scripts/`, `tools/`) is released under the MIT licence (`LICENSE`). The computed results will be released under CC BY 4.0 when the article is published; they are derived from the data sets above, whose attribution requirements also apply.

## Citation

Please cite the article and the Zenodo record of this code; see `CITATION.cff`.

## Version history

- 1.0.2: the known-sign oracle bids the edge of the range, u = 1 ± r, as stated in the article; earlier versions took its bid from the decision table at τ = 1 or 0, which could lie inside the range and overstated its cost. The perfect-load oracle is truncated to the range in all experiments. Feasible forecasts are not affected.
- 1.0.0, 1.0.1: first release of the code for the submitted manuscript.

## Contact

Yao Guo, School of Economics and Management, Jiangmen Polytechnic, guoyao@jmpt.edu.cn
