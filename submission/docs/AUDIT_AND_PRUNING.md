# Method 1 — Post-experiment audit and pruning (2026-12-07)

Technical record for the team (not report text). Every number below comes from
`results/method1/run3/` (before pruning, full search) or `results/method1/run4_pruned/`
(after pruning). The data splits and the evaluation loop are the same in both runs.
Backup of the full pre-pruning state: `archive/pre_pruning_backup_2026-12-07.tar.gz`.

## 1. Audit of the existing implementation

| module | role | evidence of contribution |
|---|---|---|
| `src/data/loader.py` | rebuilds the nine official inputs per day | required; test checks history order |
| `src/data/features.py` | 5 feature groups, hourly (A) / daily (B) layouts | Ridge/HGB/MLP need it; layout B was the worst for every family (run3) |
| `src/battery/model.py` | dynamics, violation check, `repair` | guarantees feasibility (0 violations in all runs) |
| `src/optimization/solvers.py` | LP (lossless), MILP with binaries on negative-price hours (lossy) | E3b: the plain LP relaxation loses $1,553/yr (−1.4 %), up to −4.3 % in April |
| `src/models/predictors.py` + `inference.py` | sklearn training, NumPy-only inference (no pickles) | needed for the selected Ridge member; HGB/MLP exporters kept for E1 |
| `src/methods/traditional_pto/policy.py` | predict → plan → repair, terminal-value rules, fallbacks | required; terminal-value rules: no gain (E2) |
| `src/evaluation/evaluator.py` | official loop, oracle, forecast metrics | required for every result |
| `scripts/run_method1.py` | folds, selection, bootstrap, market conditions, figures, training logs | reproduces all results |
| `scripts/export_submission.py`, `check_submission.py` | refit on all data, build/check submission | required |
| ensembles (`kind="ensemble"`) | equal-weight average of predictors | the selected model; significant over persistence (bootstrap) |
| `src/methods/{smart_pto,direct_policy,reinforcement_learning}` | empty placeholders for the other team methods | no code; kept so the shared layout stays in place |

Current best (unchanged): **ensemble of 7-day-mean persistence + hourly Ridge(α=1000),
terminal value `none`**, LP (lossless) / auto-binary MILP (lossy).

## 2. Classification

| class | item | decision |
|---|---|---|
| A Required | loader, features (hourly), battery model + repair, LP/MILP, policy, NumPy inference, evaluator, entry files, export/check scripts, README | kept |
| B Valuable | MILP binaries at negative-price hours (E3b: +$1,553/yr vs LP relaxation; 4× faster than full MILP with identical result) | kept in submission |
| B Valuable | ensemble mean7 + Ridge (selection +$897 lossless / +$693 lossy over yesterday persistence; test +$204 / +$273; CIs exclude 0) | kept, selected |
| B Valuable | perfect-foresight oracle, paired block bootstrap, market-condition breakdown | kept (cheap, support the choice) |
| B Valuable | fallbacks (yesterday prices → LP relaxation → idle) and `repair` | kept (reliability) |
| C Redundant (removed from main config) | daily layout B models (worst in every family), Ridge α grid {1,10,100}, second HGB setting, second MLP, 3 extra ensembles, 7 feature/target ablations | dropped from `configs/method1.json`; full set archived in `configs/archive/method1_full_search_run3.json` |
| C Redundant | `persist_lastweek` (worst persistence variant) | dropped from main config |
| D Experimental | fixed / adaptive / lookahead terminal value | code kept (E2 uses it); final policy uses `none` |
| D Experimental | HGB and MLP predictors | kept as E1 comparators, not in the final submission |
| D Experimental | runs `run1`, `run2` | moved to `results/method1/archive/` |

No code module was deleted. The daily layout B and the HGB/MLP exporters stay in `src/`
because `run3` / `run5` must stay reproducible and they are small. Pruning targets the
experiment pipeline (27 → 6 predictors, smaller terminal-value grid), not the runtime.

## 3. Code changes made during this pass

1. **MLP early stopping is now chronological.** sklearn's `early_stopping=True` holds out a
   *random* 15 % of samples, i.e. a random split of time-series data, which the project rules
   forbid. `fit_predictor` now trains epoch by epoch and holds out the last 15 % of training
   days (at least 7). It keeps the best hold-out epoch with patience 30. Only the MLP numbers change.
2. **Training-process logging.** Every fit records the training days, samples, features, fit
   time and in-sample RMSE, plus curves: MLP train / hold-out RMSE and sklearn loss per epoch;
   HGB train RMSE per iteration, plus a diagnostic eval-fold RMSE that is never used for choices.
   These go to `training_logs/<model>__<fold>.json`, `training_curves_{mlp,hgb}.png` and the run log.
   The final refit's log is in `checkpoints/method1_<kind>_train_log.json`.
3. **Solver mode passed through the policy** (`plan(..., mode=)`) so E3 can compare
   formulations. The submission uses the default `auto`, so its behaviour is unchanged.

## 4. Main experiments (2–3)

**E1 — price predictor vs realized revenue** (same optimizer, hourly layout, selection folds
= Jul–Oct, test = Nov–Dec). It supports the final choice and shows that accuracy ≠ revenue.

| predictor | lossless sel. | lossless test | lossy sel. | lossy test | selection RMSE |
|---|---|---|---|---|---|
| persistence (yesterday) | 42,745 | 13,155 | 38,248 | 10,748 | 21.9 |
| persistence (7-day mean) | 43,315 | 13,425 | 38,526 | 11,026 | 27.8 |
| Ridge α=1000 | 42,210 | 13,186 | 37,696 | 10,978 | 20.3 |
| HGB (raw target) | 43,031 | 13,250 | 38,527 | 10,979 | 19.8 |
| MLP 64×32 (chronological ES) | 39,839 | 12,958 | 36,036 | 10,810 | 21.4 |
| **ensemble mean7 + Ridge** | **43,643** | **13,358** | **38,941** | **11,021** | 21.8 |
| oracle (perfect foresight) | 45,108 | 13,928 | 40,067 | 11,577 | — |

**E2 — cross-day terminal value** (selected predictor). Fixed values ≤ 30 $/MWh change no
decision. Fixed ≥ 40 and adaptive κ ≥ 0.8–1.0 lose money; lookahead −$105 lossless /
+$1 lossy. → daily optimization (`none`) is kept. Figure: `run4_pruned/terminal_value.png`.

**E3 — lossy formulation** (`solver_exactness.csv`, `solver_formulation_gap_by_month.csv`).
With the forecasts, auto-binary MILP = full MILP on every fold. Mean solve time is
0.26–0.33 ms vs 1.04–1.11 ms. The LP relaxation loses $9 on the test fold, because Jul–Dec
forecasts are rarely negative. With true prices on all 366 days: auto = full MILP =
$110,993 and LP relaxation = $109,440. The gap sits in Feb–Jun, where negative prices
concentrate (April: $12,714 vs $12,169).

## 5. Before / after pruning (same splits, same evaluator)

| battery | policy | before (run3) Jul–Aug / Sep–Oct / Nov–Dec | after (run4) | feasibility | test oracle regret |
|---|---|---|---|---|---|
| lossless | selected | 23,675 / 19,968 / 13,358 | 23,675 / 19,968 / 13,358 | 100 % / 100 % | $570 |
| lossy | selected | 21,312 / 17,629 / 11,021 | 21,312 / 17,629 / 11,021 | 100 % / 100 % | $556 |
| both | persistence, Ridge, HGB | identical | identical | 100 % | — |
| lossless | MLP | 21,057 / 19,529 / 12,674 | 20,852 / 18,987 / 12,958 | 100 % | changed by fix 3.1 |
| lossy | MLP | 18,872 / 17,360 / 10,616 | 18,912 / 17,124 / 10,810 | 100 % | changed by fix 3.1 |

- Whole experiment wall time: 5 min 20 s (run3) → 52 s (run4).
- Scheduler runtime per 61-day fold: ≈0.1 s before and after.
- Submission model arrays are bit-identical to the backup (checked by `np.array_equal`).
- Submission check results are unchanged.
- No performance was lost, so nothing had to be restored.

## 6. Official compatibility (local check, `results/submission_check.json`)

`schedule_lossless.py` and `schedule_lossy.py` are present with the exact official
signatures and return (24, 1) finite floats. Runtime imports are numpy, scipy, stdlib and
the local package only (import audit OK). Each scheduler was run alone in `python -I` with
sockets disabled over all 366 days: max violation 0.0, run time 0.3 s / 0.4 s (limit
10,980 s), and no sklearn or matplotlib loaded. Features come only from the nine inputs
(leakage test). Final models were fit on the supplied data only. 39 tests pass.
This is a local check; the Gradescope autograder itself has not been run.
