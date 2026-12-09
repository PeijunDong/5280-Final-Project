# ECE 5280 Final Project — Method 1: Traditional Predict-then-Optimize

Battery scheduling in day-ahead markets (lossless and lossy), built as a clean rewrite
of the earlier `../FinalProject` code. Highest authority: `Final_Project_2026.pdf`
(copy in this folder). All results quoted below come from runs recorded under `results/`.

## 1. Problem and model

Each day the scheduler sees only the nine official inputs (calendar, initial energy,
days remaining, today's net-load forecast, 24×7 history of forecasts / realized load /
realized prices, column 1 = yesterday) and returns a 24×1 schedule `p` (MWh, + charge).
Revenue `r = -Σ λ_t p_t`; total over D consecutive days; start full; energy carries over;
leftover energy at the end is worth nothing.

**Pipeline** (`src/methods/traditional_pto/policy.py`)

```
inputs ─► features ─► price model (trained for MSE) ─► λ̂ (24) ─► LP / MILP with terminal value ─► repair ─► p (24×1)
```

**Lossless LP** (`src/optimization/solvers.py`): variables `p_t ∈ [-2.5, 2.5]`,
`s_0 = e0`, `s_{t+1} = s_t + p_t`, `0 ≤ s_t ≤ 5` (24 decisions, 25 states).
Maximize `-Σ λ̂_t p_t + v·s_24`. Solver: `scipy.optimize.linprog(method="highs")`.

**Lossy MILP**: `p_t = c_t − d_t`, `c_t ∈ [0, 2.5]`, `d_t ∈ [0, 2.5]`,
`s_{t+1} = s_t + 0.95 c_t − d_t / 0.95`, binary `z_t`: `c_t ≤ 2.5 z_t`, `d_t ≤ 2.5 (1 − z_t)`.
Solver: `scipy.optimize.milp` (HiGHS).
*Exactness argument* (docstring of `solvers.py`): at an hour with `λ_t ≥ 0`, simultaneous
`c_t, d_t > 0` can be reduced to `(c_t − δ, d_t − η²δ)` without changing any `s` and
without lowering the objective, so binaries are unnecessary there; at `λ_t < 0` the LP
relaxation profits from "buying and burning" energy, which the real battery cannot do.
We therefore place binaries exactly on negative-forecast-price hours (`mode="auto"`).
Tests check `auto` = full MILP on random negative-price instances and that the plain
relaxation is *not* exact with negative prices.

**Feasibility guarantee** (`src/battery/model.py::repair`): every output is replayed
under the exact evaluator dynamics and each hour is clipped to the remaining power and
energy room (1e-9 MWh interior margin). Hence every returned schedule is feasible by
construction, whatever the optimizer returned. Failure chain: model error → yesterday's
prices; solver error → LP relaxation; anything else → idle schedule. The scheduler never raises.

**Cross-day energy (terminal value `v`, $/MWh at hour 24)**
- `none` — daily optimization, `v = 0` (battery empties every day);
- `fixed` — constant `v` chosen on validation folds;
- `adaptive` — `v = κ · reference`, reference = mean predicted price (`mean`) or predicted
  price at hours 5–9 (`morning`, proxy for next morning's peak where carried energy is sold);
- `lookahead` — 48-h plan whose second day reuses today's forecast; execute day 1 only.
On the final day (`days_remaining = 0`) every mode uses `v = 0` (tested).

**Price models** (`src/models/predictors.py`, trained for MSE): persistence (yesterday,
last week, 7-day mean), Ridge, HistGradientBoostingRegressor (replaces XGBoost/LightGBM per
the whitelist), MLPRegressor (early stopping on a *chronological* hold-out of the last
15 % of training days, not sklearn's random split); layout A (one sample per hour) and B (one sample per day,
24 outputs). Feature groups (`src/data/features.py`): calendar (cyclical month/day, weekday,
weekend, hour), load (forecast level/shape/ramps/peak-valley stats), price (7 lags, hourly
mean/std, level, trend, negative-price frequency), load_hist (past realized load, past
forecast errors), implied (price implied by a price~load fit on the last week).
Target `level`: price minus the past-7-day mean price (helps trees with level shifts).
Scalers are fitted on each training split only. At runtime, models are evaluated by
NumPy-only code (`src/models/inference.py`; trees exported node-by-node, tested equal to
scikit-learn) — no pickles and no scikit-learn in the submission.

## 2. Leakage controls

- Features are built from the nine official inputs only (`DailyInputs` in
  `src/data/loader.py` reproduces the evaluator's arguments); a test perturbs today's
  realized price/load and checks features are unchanged.
- Chronological expanding-window folds; no random splits. Selection uses Jul–Aug and
  Sep–Oct; Nov–Dec is a local test fold reported but never used to choose.
- The perfect-foresight oracle (`src/evaluation/evaluator.py::oracle`) is used only for
  reference numbers; it is never called by a scheduler.
- Final models are refit on all 366 supplied days with the selected settings.

## 3. Layout

```
data/                       supplied CSVs (copied unchanged)
configs/method1.json        folds, predictor grid, ablations, terminal-value grid, seed
src/data/                   loader (official inputs), features
src/battery/model.py        parameters, dynamics, feasibility checker, repair
src/optimization/solvers.py LP / MILP (+ oracle horizon)
src/models/                 predictors (sklearn training) + NumPy inference
src/evaluation/evaluator.py local evaluator (official loop), oracle, forecast metrics
src/methods/traditional_pto policy + experiment helpers
src/methods/{smart_pto,direct_policy,reinforcement_learning}  empty placeholders for the other methods
scripts/eda.py              exploratory analysis -> results/eda/
scripts/run_method1.py      training / validation / selection / test / E1-E3 / training logs -> results/method1/<run>/
configs/archive/            full-search config (27 predictors) used before pruning
docs/AUDIT_AND_PRUNING.md   audit, A/B/C/D classification, main experiments, before/after
archive/                    tarball backup of the project before pruning
scripts/export_submission.py  refit selection on all data -> checkpoints/, submission/
scripts/check_submission.py   local autograder-compatibility check (+ --zip)
tests/test_core.py          unit and boundary tests
submission/                 Gradescope folder (entry files at its root)
```

## 4. Results (seed 0)

Run index (`results/method1/`):
- `run4_pruned/` — **main run**: pruned config `configs/method1.json`, 6 predictors, the three
  main experiments E1–E3, full training logs. Takes 52 s.
- `run5_full_search_logged/` — the archived full search
  (`configs/archive/method1_full_search_run3.json`, 27 predictors) re-run with training logs.
- `run3/` — the full search before pruning (the "before" reference for pruning).
- `archive/run1`, `archive/run2` — earlier runs, superseded.

Audit, keep/remove/archive list, the three main experiments and the before/after comparison:
**[docs/AUDIT_AND_PRUNING.md](docs/AUDIT_AND_PRUNING.md)**.

**Training process.** Each run saves `training_logs/<model>__<fold>.json` (training days,
samples, features, fit time, in-sample RMSE, eval metrics, and per-epoch / per-iteration curves),
`training_curves_mlp.png` (train and chronological hold-out RMSE per epoch, best epoch marked)
and `training_curves_hgb.png`. It also writes a table in `SUMMARY.md` and one line per fit in
`run.log` / `<run>.console.log`. The log of the final refit is
`checkpoints/method1_<kind>_train_log.json`.

### Numbers below (identical in run3 and run4_pruned)

Local data only. Folds: train Jan 1 → fold start (expanding), evaluate as one continuous
run starting full. **Selection folds**: Jul–Aug (62 d), Sep–Oct (61 d). **Local test fold**:
Nov–Dec (61 d), never used to select. These are local numbers, not Gradescope scores.

**Selected (both batteries): equal-weight ensemble of 7-day-mean persistence + hourly
Ridge (α = 1000, all feature groups), terminal value `none`.**

| battery | policy | Jul–Aug | Sep–Oct | Nov–Dec (test) | oracle Nov–Dec | test capture |
|---|---|---|---|---|---|---|
| lossless | persistence (yesterday) + none | 23,312 | 19,433 | 13,155 | 13,928 | 94.4% |
| lossless | **selected** | 23,675 | 19,968 | 13,358 | 13,928 | 95.9% |
| lossy | persistence (yesterday) + none | 20,963 | 17,285 | 10,748 | 11,577 | 92.8% |
| lossy | **selected** | 21,312 | 17,629 | 11,021 | 11,577 | 95.2% |

Paired 7-day-block bootstrap vs yesterday-persistence (mean $/day, 95% CI): lossless
selection +7.30 [3.89, 10.89], test +3.34 [0.85, 5.06]; lossy selection +5.63 [2.71, 8.93],
test +4.48 [1.53, 6.82]. Full tables: `SUMMARY.md`, `revenue_runs.csv`,
`paired_bootstrap_vs_persist_yesterday.csv`, `market_conditions.csv`, `forecast_metrics*.csv`.

Observations recorded by the experiments (for the team to analyse and write up):
- Forecast accuracy and revenue disagree: HGB hourly has the lowest selection RMSE (19.3)
  but its revenue gain over persistence is not significant; 7-day-mean persistence has RMSE
  27.8 yet a significant gain. See `accuracy_vs_revenue.png`.
- Layout A (hourly samples) beats layout B (daily, 24 outputs) for every model family.
- Among hourly-layout models the MLPs earned least; daily-layout models (HGB, MLP, Ridge)
  were the weakest overall.
- Terminal value (selected predictor, selection folds): fixed values ≤ 30 $/MWh change no
  decision (35 changes almost none); fixed ≥ 40 and adaptive with κ ≥ 0.8–1.0 lose money
  (fixed 80: −$3.4k lossless / −$5.6k lossy); 48-h lookahead −$105 lossless, +$1 lossy
  (`terminal_value.png`, `revenue_runs.csv`). The perfect-foresight
  oracle does carry energy past midnight on ~27 % (lossless) / ~14 % (lossy) of days, so
  some cross-day value exists but these forecast-based rules did not capture it.
- Per-day oracle capture can exceed 1 in `market_conditions.csv` because the oracle
  optimizes the whole window and its daily split includes cross-day energy moves.
- `results/method1/run1/` is the first run (smaller candidate set: no ensembles, no
  raw-target HGB as candidate, no tie rule). The candidate set for run2/run3 was extended
  after looking at run1's *selection-fold* results; the Nov–Dec test fold remained unused
  for choices. run2 and run3 give identical selections (run3 fixes the bootstrap table).

## 5. Submission (`submission/`, zipped as `submission.zip`)

```
schedule_lossless.py   def schedule_lossless(month, day, weekday, initial_energy, days_remaining,
schedule_lossy.py          net_load_forecast, past_net_load_forecasts, past_realized_net_load,
                           past_realized_da_prices) -> np.ndarray of shape (24, 1)
submission_config.json selected model file + terminal-value rule per battery
models/{lossless,lossy}.npz  fitted arrays (np.load(allow_pickle=False))
pto_runtime/           verbatim copies of the five runtime modules from src/ (test-enforced)
training_code/         src/, scripts/, configs/, tests/ (all processing/training/selection code)
requirements.txt
README.md, docs/        this README and the audit document
```

Each entry file adds its own folder to `sys.path`, imports only NumPy/SciPy and the local
package, trains nothing and reads no data on import, and loads its model lazily on first
call with paths relative to `__file__`. Final models were refit on all 366 supplied days.

**Submitted model (since 2026-12-08): Method 2 scheme 1 blend** (selection file
`results/method2/run1_full/selection_blend.json`). Each battery has one linear model:
w₁·(7-day hourly mean) + w₂·ridge(α=1000) + w₃·SPO+ linear model, with weights lossless
0.6/0.1/0.3 and lossy 0.5/0.4/0.1, and no terminal value. When refit on all 366 days, the
SPO+ member is trained from ridge with start energies {0, 2.5, 5}. κ is chosen among
{0, .01, .1, 1} by regret on the last 15% of days; κ = 0 for both batteries. Logs are in
`checkpoints/method2_blend_<kind>_train_log.json`. The refit path was checked on the test
fold: runtime-inference forecasts equal the experiment's blend to within 2e-10.
The previous Method 1 model (mean7 + ridge) is still in `checkpoints/method1_<kind>.npz` and can
be restored with `export_submission.py --selection results/method1/run4_pruned/selection.json`.

**Local compatibility check** (`scripts/check_submission.py`, report in
`results/submission_check.json`). Copies the submission to a fresh temp dir, runs each
scheduler alone in `python -I` with sockets disabled, over all 366 supplied days with the
official loop:

| check | lossless | lossy |
|---|---|---|
| import audit (runtime files) | numpy, scipy, stdlib, local only | same |
| output shape / finite | (24, 1), finite, every day | same |
| max constraint violation (tol 0) | 0.0 | 0.0 |
| import time / run time for 366 days | 0.33 s / 0.3 s | 0.37 s / 0.4 s |
| runtime limit 30·D | 10,980 s | 10,980 s |
| sklearn / matplotlib loaded at runtime | no | no |
| total revenue (in-sample: models were fit on these days) | $119,481 | $107,399 |

Environment of these checks: macOS, Python 3.9.6, numpy 1.26.4, scipy 1.13.1
(`requirements-lock.txt`). This is **not** the official Gradescope autograder: its Python /
SciPy versions, import mechanism and numerical tolerance have not been verified.
`scipy.optimize.milp` needs SciPy ≥ 1.9.

## 6b. Method 2 experiments: SPO+ and combined losses (`results/method2/run1_full/`)

Code: `src/models/linear_dfl.py` (linear SPO+ / PL / shape trainers, NumPy subgradients,
battery LP/MILP oracle), `scripts/run_method2.py`, `configs/method2.json`, tests in
`tests/test_dfl.py`. All models are linear in the Method 1 hourly features and export to the
same `linear` inference format (`recenter` flag for shape models), so any of them could be
submitted without new runtime code. The scheme 1 blend is the submitted model (see section 5).

Training: Adam (lr 0.02, 16-day batches, ≤40 epochs, patience 8). Each loss term is divided
by its value at the initial model (optional per-day scaling: MSE / s_d², SPO+ / s_d with
s_d = std of the past 7 days' prices + 1). Epoch count is chosen on the last 15% of each
fold's training days (chronological) by realized regret, then the model is refit on all
training days for that many epochs. SPO+ is computed for start energies 0 / 2.5 / 5 MWh
("mix") unless stated otherwise.

| scheme | what is varied | grid |
|---|---|---|
| 1 blend | weights of mean7 / ridge / SPO+ predictions | 1-D SPO+ share + full simplex, step 0.1 (66 points) |
| 2 staged SPO+ | start (ridge, mean7+ridge), anchor κ, start-energy mode | κ ∈ {0, .01, .1, 1}; e0 ∈ {mix, empty, full, trajectory} |
| 3 stacking | member sets S1–S3; weights by revenue on the inner hold-out | simplex step 0.1 |
| 4 loss combo | MSE/MSE0 + β·SPO+/SPO0 (+ μ·PL/PL0), per-day norm | β ∈ {0,.1,.3,1,3,10} × day_norm; β ∈ {.3,1,3} × μ ∈ {.3,1} |

210 fits (each with its full per-epoch log in `training_logs/`), about 22 min on 9 workers.

Totals in $ (the selection columns sum Jul–Aug + Sep–Oct; the test column is Nov–Dec, not used to choose):

| | lossless sel | lossless test | lossy sel | lossy test |
|---|---|---|---|---|
| baseline (yesterday's price) | 42,745 | 13,155 | 38,248 | 10,748 |
| Method 1: mean7 + ridge | 43,643 | 13,358 | 38,941 | 11,021 |
| SPO+ (from ridge, κ auto) | 43,321 | 13,353 | 38,548 | 11,077 |
| Scheme 1 best simplex blend | 43,675 | 13,449 | 38,963 | 11,075 |
| Scheme 2 best (from mean7+ridge) | 43,633 | 13,394 | 38,972 | 11,021 |
| Scheme 3 best learned weights | 43,312 | 13,353 | 38,895 | 11,097 |
| Scheme 4 best (β by selection) | 43,406 | 13,306 | 38,671 | 11,087 |
| daily true-price reference | 44,852 | 13,784 | 39,941 | 11,468 |

Observations (from `SUMMARY.md`, `bootstrap_vs_method1.csv`):
- SPO+ fine-tuning lowers regret well below MSE ridge (lossless selection +1,111 $), but by
  itself it does not beat mean7 + ridge on the selection folds.
- The scheme 1 simplex blend (lossless 0.6/0.1/0.3, lossy 0.5/0.4/0.1) is the only variant
  above Method 1 on selection and test for both batteries. On test the bootstrap CI excludes 0
  (+1.5 and +0.9 $/day). The weights were picked from 66 points on the selection folds, so
  its selection numbers are optimistic.
- Scheme 3: the inner hold-out is 27–46 days, so the learned weights vary between folds and
  do not beat equal weights consistently.
- Scheme 4: revenue rises with β up to 3–10, and per-day normalization helps at small β.
  Pure MSE trained by Adam (β = 0) ends below closed-form ridge because epoch selection on a
  short hold-out is noisy.

Finer blend grids (`scripts/run_blend_grid.py`, `results/method2/run2_blend_grid/`): step
0.05 (231 points) and 0.02 (1,326 points) over mean7/ridge/SPO+, and a 4-member grid with
shape at step 0.05 (1,771 points). Every point was run on all three folds. Weights were
chosen on the selection folds either by the best single point or by the best mean over
neighbours within L1 ≤ 0.2.

| grid / rule | lossless weights | sel $ | test $ | lossy weights | sel $ | test $ |
|---|---|---|---|---|---|---|
| step 0.1 (submitted) | .6/.1/.3 | 43,675 | 13,449 | .5/.4/.1 | 38,963 | 11,075 |
| 0.05 point | .60/.05/.35 | 43,676 | 13,443 | .50/.40/.10 | 38,963 | 11,075 |
| 0.05 smoothed | .65/0/.35 | 43,658 | 13,447 | .60/.40/0 | 38,947 | 11,068 |
| 0.02 point | .60/.02/.38 | 43,681 | 13,441 | .54/0/.46 | 38,974 | 11,153 |
| 0.02 smoothed | .62/0/.38 | 43,661 | 13,441 | .56/.44/0 | 38,949 | 11,050 |
| +shape 0.05 point (m7/r/shape/spo) | .15/.05/.40/.40 | 43,752 | 13,368 | .15/.05/.45/.35 | 39,008 | 11,089 |

On the selection folds the finer grids add at most $6 (lossless) and $11 (lossy) over step 0.1, and their
test results do not improve consistently. For lossy, the 0.02 point and smoothed choices
differ by $103 on test, because the selection surface is flat. Adding shape raises selection
revenue by $40–80 but not test revenue: the Spearman correlation between selection and test
revenue over the grid is 0.15–0.25 with shape, against 0.55–0.71 without it. The step-0.1
weights were therefore kept.

All evaluated variants of Methods 1 and 2 (86 rows; validation and test $ and %, both batteries) are
collected in `results/ALL_EXPERIMENTS.md` / `.csv` by `scripts/build_all_experiments_table.py`.

## 6c. Performance analysis RQ1–RQ4 (`analysis/`)

The analysis covers season, battery efficiency, cross-day planning and price volatility for the existing
methods, with no retraining. It runs from the saved out-of-sample forecasts as one continuous Jul–Dec run per
method and battery, plus a full-year run for the training-free rules. Outputs:
`analysis/results/daily_records.csv` (the unified daily record), RQ tables (`rq*.csv`, `RESULTS.md`),
6 figures (PNG 300 dpi + PDF) in `analysis/results/figures/`, and the technical notes in
`analysis/ANALYSIS_NOTES.md`. Run with `.venv/bin/python analysis/run_analysis.py` (~15 s), then
`.venv/bin/python analysis/run_calendar.py` for the calendar supplement (weekday cycle, US holidays,
full-year season prices; `calendar_*.csv`, `figS1`–`figS3`).

## 6. Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt
.venv/bin/python scripts/eda.py
.venv/bin/python scripts/run_method1.py --out results/method1/run4_pruned          # main, ~1 min
.venv/bin/python scripts/run_method1.py --config configs/archive/method1_full_search_run3.json \
    --out results/method1/run5_full_search_logged                                  # optional full search
.venv/bin/python scripts/run_method2.py --out results/method2/run1_full    # Method 2 experiments, ~22 min
.venv/bin/python scripts/run_blend_grid.py                                     # finer blend grids, ~5 min
.venv/bin/python scripts/export_submission.py --selection results/method2/run1_full/selection_blend.json
.venv/bin/python scripts/check_submission.py --zip
.venv/bin/python -m pytest -q tests
```

Seeds: `seed = 0` in `configs/method1.json` (NumPy, `random_state` of HGB / MLP,
bootstrap). Ridge, persistence, LP and MILP are deterministic.

**Tests** (`tests/`, 39 passing): data/history ordering; features unchanged when today's
realized price/load change; repair always feasible incl. NaN/inf/wrong length; LP vs brute
force; auto-binary MILP = full MILP on negative-price instances; plain LP relaxation not
exact with negative prices; terminal value behaviour and zero value on the last day;
NumPy tree inference = scikit-learn; ensemble save/load; cached-forecast evaluator = live
policy; boundary energies 0 / 5 MWh, negative-price days, corrupted inputs; oracle ≥ policy;
submission copies identical to `src/`; submission = dev policy; alternative input formats.

## 7. Known limitations / not done

- Only Method 1 is in this folder; `src/methods/{smart_pto,direct_policy,reinforcement_learning}`
  are empty placeholders. The earlier `../FinalProject` code was used as reference only.
- Robust optimization (optional extra) was not implemented.
- Two selection folds (123 days) only; differences among top candidates are a few $/day.
  The test fold covers Nov–Dec only; behaviour in spring (many negative prices) was not
  evaluated out-of-sample because no earlier training data exists.
- No online adaptation during an evaluation run beyond what the 7-day history provides.
- The official constraint tolerance is not yet announced; outputs keep a 1e-9 MWh interior
  margin and are exactly feasible under our replay.

## 8. AI assistance

Claude Code (Anthropic) wrote the code in this folder from the team's specification
(problem statement, method requirements, package whitelist), ran the experiments and tests,
and drafted this README's technical documentation. The team is responsible for reviewing
and understanding all code and results. Per course rules, report and presentation text and
analysis must be written by the team; nothing here is intended as report text.
