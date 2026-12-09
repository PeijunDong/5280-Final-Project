# Method 1 - Traditional PTO: experiment summary

Config: `method1.json`, seed 0. All numbers produced by this run.
Folds (expanding window, chronological): val_JulAug [selection] train 182 d / eval 62 d; val_SepOct [selection] train 244 d / eval 61 d; test_NovDec [test] train 305 d / eval 61 d

Selection uses only the selection folds; the test fold is reported, never used to choose.

## lossless

Selected: **ens_mean7+ridge1000 + none**; selection-fold revenue $43,643; test-fold revenue $13,358 (persistence + daily-only: $13,155; oracle $13,928). Best terminal value before the tie rule: none ($43,643).

Oracle per fold: val_JulAug $24,380, val_SepOct $20,728, test_NovDec $13,928

### Predictors (terminal value: none / lookahead)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | none | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | lookahead | 23,650 | 19,887 | 13,225 | 43,538 |
| persist_mean7 | none | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | lookahead | 23,477 | 19,787 | 13,419 | 43,264 |
| hgbA_l15_raw | none | 23,265 | 19,765 | 13,249 | 43,031 |
| hgbA_l15_raw | lookahead | 23,168 | 19,665 | 12,978 | 42,833 |
| persist_yesterday | none | 23,312 | 19,433 | 13,155 | 42,745 |
| persist_yesterday | lookahead | 23,252 | 19,242 | 12,998 | 42,493 |
| ridgeA_a1000 | none | 22,444 | 19,766 | 13,186 | 42,210 |
| ridgeA_a1000 | lookahead | 22,355 | 19,596 | 12,938 | 41,952 |
| mlpA_64x32 | none | 20,852 | 18,987 | 12,958 | 39,839 |
| mlpA_64x32 | lookahead | 20,821 | 18,871 | 12,781 | 39,692 |

### Terminal value (top predictors, best 12 rows)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | none | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_10 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_20 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_30 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_mean_0.6 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_morning_0.6 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_morning_0.8 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_mean_0.8 | 23,675 | 19,951 | 13,358 | 43,626 |
| ens_mean7+ridge1000 | adaptive_morning_1 | 23,675 | 19,948 | 13,318 | 43,623 |
| ens_mean7+ridge1000 | lookahead | 23,650 | 19,887 | 13,225 | 43,538 |
| ens_mean7+ridge1000 | fixed_40 | 23,653 | 19,877 | 13,319 | 43,530 |
| ens_mean7+ridge1000 | adaptive_mean_1 | 23,576 | 19,878 | 13,358 | 43,454 |

## lossy

Selected: **ens_mean7+ridge1000 + none**; selection-fold revenue $38,941; test-fold revenue $11,021 (persistence + daily-only: $10,748; oracle $11,577). Best terminal value before the tie rule: lookahead ($38,942).

Oracle per fold: val_JulAug $21,777, val_SepOct $18,290, test_NovDec $11,577

### Predictors (terminal value: none / lookahead)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | lookahead | 21,312 | 17,630 | 10,996 | 38,942 |
| ens_mean7+ridge1000 | none | 21,312 | 17,629 | 11,021 | 38,941 |
| hgbA_l15_raw | none | 20,996 | 17,531 | 10,979 | 38,527 |
| persist_mean7 | none | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | lookahead | 21,117 | 17,409 | 11,027 | 38,526 |
| hgbA_l15_raw | lookahead | 20,977 | 17,526 | 10,936 | 38,503 |
| persist_yesterday | none | 20,963 | 17,285 | 10,748 | 38,248 |
| persist_yesterday | lookahead | 20,944 | 17,195 | 10,636 | 38,138 |
| ridgeA_a1000 | none | 20,198 | 17,498 | 10,978 | 37,696 |
| ridgeA_a1000 | lookahead | 20,184 | 17,391 | 10,795 | 37,574 |
| mlpA_64x32 | none | 18,912 | 17,125 | 10,810 | 36,036 |
| mlpA_64x32 | lookahead | 18,887 | 17,049 | 10,677 | 35,935 |

### Terminal value (top predictors, best 12 rows)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | lookahead | 21,312 | 17,630 | 10,996 | 38,942 |
| ens_mean7+ridge1000 | none | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_10 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_20 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_30 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_mean_0.6 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_morning_0.6 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_morning_0.8 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_morning_1 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_mean_0.8 | 21,312 | 17,599 | 11,021 | 38,911 |
| ens_mean7+ridge1000 | adaptive_mean_1 | 21,265 | 17,483 | 11,021 | 38,748 |
| ens_mean7+ridge1000 | fixed_40 | 21,276 | 17,443 | 11,014 | 38,719 |

## Paired block bootstrap vs persistence(yesterday)+none (7-day blocks, 95% CI of mean daily diff)

| battery | predictor | tv | folds | total diff $ | mean $/day | CI95 | significant |
|---|---|---|---|---|---|---|---|
| lossless | ens_mean7+ridge1000 | none | selection | 897 | 7.30 | [3.89, 10.89] | True |
| lossless | ens_mean7+ridge1000 | none | test | 204 | 3.34 | [0.85, 5.06] | True |
| lossless | persist_mean7 | none | selection | 570 | 4.63 | [1.54, 7.76] | True |
| lossless | persist_mean7 | none | test | 270 | 4.43 | [2.24, 5.88] | True |
| lossless | hgbA_l15_raw | none | selection | 285 | 2.32 | [-2.29, 6.98] | False |
| lossless | hgbA_l15_raw | none | test | 95 | 1.55 | [-1.77, 3.76] | False |
| lossless | persist_yesterday | none | selection | 0 | 0.00 | [0.00, 0.00] | False |
| lossless | persist_yesterday | none | test | 0 | 0.00 | [0.00, 0.00] | False |
| lossless | ridgeA_a1000 | none | selection | -536 | -4.35 | [-17.36, 5.17] | False |
| lossless | ridgeA_a1000 | none | test | 31 | 0.51 | [-2.09, 2.54] | False |
| lossless | mlpA_64x32 | none | selection | -2,906 | -23.63 | [-41.78, -10.10] | True |
| lossless | mlpA_64x32 | none | test | -197 | -3.22 | [-6.91, -0.83] | True |
| lossy | ens_mean7+ridge1000 | none | selection | 693 | 5.63 | [2.73, 8.97] | True |
| lossy | ens_mean7+ridge1000 | none | test | 273 | 4.48 | [1.50, 6.81] | True |
| lossy | hgbA_l15_raw | none | selection | 279 | 2.27 | [-1.63, 6.27] | False |
| lossy | hgbA_l15_raw | none | test | 231 | 3.79 | [0.74, 6.13] | True |
| lossy | persist_mean7 | none | selection | 278 | 2.26 | [-0.48, 5.74] | False |
| lossy | persist_mean7 | none | test | 278 | 4.55 | [1.94, 6.81] | True |
| lossy | persist_yesterday | none | selection | 0 | 0.00 | [0.00, 0.00] | False |
| lossy | persist_yesterday | none | test | 0 | 0.00 | [0.00, 0.00] | False |
| lossy | ridgeA_a1000 | none | selection | -551 | -4.48 | [-16.77, 4.21] | False |
| lossy | ridgeA_a1000 | none | test | 230 | 3.78 | [0.79, 6.14] | True |
| lossy | mlpA_64x32 | none | selection | -2,212 | -17.98 | [-35.57, -6.01] | True |
| lossy | mlpA_64x32 | none | test | 62 | 1.02 | [-1.54, 3.34] | False |

## Market conditions (selected policy, per fold)

| battery | fold | condition | days | selected $ | persistence $ | oracle $ | capture |
|---|---|---|---|---|---|---|---|
| lossless | val_JulAug | all | 62 | 23,675 | 23,312 | 24,380 | 0.971 |
| lossless | val_JulAug | has_negative_price | 2 | 411 | 405 | 340 | 1.210 |
| lossless | val_JulAug | no_negative_price | 60 | 23,263 | 22,907 | 24,040 | 0.968 |
| lossless | val_JulAug | spread_low | 21 | 3,788 | 3,760 | 3,997 | 0.948 |
| lossless | val_JulAug | spread_mid | 20 | 4,981 | 4,805 | 5,131 | 0.971 |
| lossless | val_JulAug | spread_high | 21 | 14,906 | 14,747 | 15,252 | 0.977 |
| lossless | val_JulAug | weekend | 17 | 4,309 | 4,241 | 4,507 | 0.956 |
| lossless | val_SepOct | all | 61 | 19,968 | 19,433 | 20,728 | 0.963 |
| lossless | val_SepOct | has_negative_price | 13 | 3,150 | 3,080 | 3,160 | 0.997 |
| lossless | val_SepOct | no_negative_price | 48 | 16,818 | 16,353 | 17,568 | 0.957 |
| lossless | val_SepOct | spread_low | 20 | 4,158 | 4,029 | 4,211 | 0.987 |
| lossless | val_SepOct | spread_mid | 21 | 4,872 | 4,704 | 5,334 | 0.913 |
| lossless | val_SepOct | spread_high | 20 | 10,938 | 10,701 | 11,184 | 0.978 |
| lossless | val_SepOct | weekend | 17 | 4,262 | 4,105 | 4,510 | 0.945 |
| lossless | test_NovDec | all | 61 | 13,358 | 13,155 | 13,928 | 0.959 |
| lossless | test_NovDec | has_negative_price | 14 | 3,865 | 3,765 | 3,835 | 1.008 |
| lossless | test_NovDec | no_negative_price | 47 | 9,493 | 9,390 | 10,093 | 0.941 |
| lossless | test_NovDec | spread_low | 20 | 2,869 | 2,860 | 3,066 | 0.936 |
| lossless | test_NovDec | spread_mid | 21 | 4,449 | 4,317 | 4,562 | 0.975 |
| lossless | test_NovDec | spread_high | 20 | 6,039 | 5,978 | 6,301 | 0.959 |
| lossless | test_NovDec | weekend | 18 | 3,740 | 3,679 | 3,611 | 1.036 |
| lossy | val_JulAug | all | 62 | 21,312 | 20,963 | 21,777 | 0.979 |
| lossy | val_JulAug | has_negative_price | 2 | 400 | 376 | 407 | 0.982 |
| lossy | val_JulAug | no_negative_price | 60 | 20,912 | 20,587 | 21,370 | 0.979 |
| lossy | val_JulAug | spread_low | 21 | 3,213 | 3,160 | 3,348 | 0.960 |
| lossy | val_JulAug | spread_mid | 20 | 4,335 | 4,154 | 4,423 | 0.980 |
| lossy | val_JulAug | spread_high | 21 | 13,765 | 13,650 | 14,007 | 0.983 |
| lossy | val_JulAug | weekend | 17 | 3,972 | 3,816 | 4,174 | 0.952 |
| lossy | val_SepOct | all | 61 | 17,629 | 17,285 | 18,290 | 0.964 |
| lossy | val_SepOct | has_negative_price | 13 | 2,840 | 2,805 | 2,952 | 0.962 |
| lossy | val_SepOct | no_negative_price | 48 | 14,789 | 14,479 | 15,338 | 0.964 |
| lossy | val_SepOct | spread_low | 20 | 3,524 | 3,419 | 3,341 | 1.055 |
| lossy | val_SepOct | spread_mid | 21 | 4,208 | 4,124 | 4,620 | 0.911 |
| lossy | val_SepOct | spread_high | 20 | 9,896 | 9,741 | 10,328 | 0.958 |
| lossy | val_SepOct | weekend | 17 | 3,850 | 3,749 | 3,975 | 0.968 |
| lossy | test_NovDec | all | 61 | 11,021 | 10,748 | 11,577 | 0.952 |
| lossy | test_NovDec | has_negative_price | 14 | 3,436 | 3,331 | 3,176 | 1.082 |
| lossy | test_NovDec | no_negative_price | 47 | 7,585 | 7,417 | 8,401 | 0.903 |
| lossy | test_NovDec | spread_low | 20 | 2,041 | 1,982 | 2,449 | 0.834 |
| lossy | test_NovDec | spread_mid | 21 | 3,672 | 3,564 | 3,787 | 0.970 |
| lossy | test_NovDec | spread_high | 20 | 5,308 | 5,203 | 5,342 | 0.994 |
| lossy | test_NovDec | weekend | 18 | 3,188 | 3,166 | 2,942 | 1.084 |

## E3: lossy solver formulation (selected predictor)

| mode | fold | revenue $ | feasible | mean solve ms | max solve ms | days w/ negative forecast |
|---|---|---|---|---|---|---|
| auto | val_JulAug | 21,312 | 1.00 | 0.26 | 0.41 | 0 |
| auto | val_SepOct | 17,629 | 1.00 | 0.30 | 0.76 | 4 |
| auto | test_NovDec | 11,021 | 1.00 | 0.33 | 1.68 | 10 |
| milp | val_JulAug | 21,312 | 1.00 | 1.06 | 1.27 | 0 |
| milp | val_SepOct | 17,629 | 1.00 | 1.11 | 1.54 | 4 |
| milp | test_NovDec | 11,021 | 1.00 | 1.11 | 1.52 | 10 |
| lp | val_JulAug | 21,312 | 1.00 | 0.26 | 0.31 | 0 |
| lp | val_SepOct | 17,629 | 1.00 | 0.26 | 0.29 | 4 |
| lp | test_NovDec | 11,012 | 1.00 | 0.27 | 0.32 | 10 |

### E3b: formulation gap with true prices (daily perfect-information solves, all 366 days)

| month | negative-price hours | auto $ | milp $ | lp $ |
|---|---|---|---|---|
| 1 | 0 | 9,873 | 9,873 | 9,873 |
| 2 | 103 | 7,877 | 7,877 | 7,803 |
| 3 | 241 | 12,477 | 12,477 | 12,108 |
| 4 | 285 | 12,714 | 12,714 | 12,169 |
| 5 | 299 | 9,915 | 9,915 | 9,492 |
| 6 | 97 | 7,285 | 7,285 | 7,175 |
| 7 | 0 | 12,496 | 12,496 | 12,496 |
| 8 | 16 | 9,100 | 9,100 | 9,095 |
| 9 | 42 | 10,588 | 10,588 | 10,583 |
| 10 | 25 | 7,408 | 7,408 | 7,403 |
| 11 | 56 | 6,637 | 6,637 | 6,620 |
| 12 | 5 | 4,623 | 4,623 | 4,623 |
| year | | 110,993 | 110,993 | 109,440 |

## Training process (per fold; full curves in training_logs/*.json, figures training_curves_*.png)

| predictor | fold | train days | samples | features | train RMSE | fit s | notes |
|---|---|---|---|---|---|---|---|
| persist_yesterday | val_JulAug | 182 | - | - | - | 0.0 | no trainable parameters |
| persist_yesterday | val_SepOct | 244 | - | - | - | 0.0 | no trainable parameters |
| persist_yesterday | test_NovDec | 305 | - | - | - | 0.0 | no trainable parameters |
| persist_mean7 | val_JulAug | 182 | - | - | - | 0.0 | no trainable parameters |
| persist_mean7 | val_SepOct | 244 | - | - | - | 0.0 | no trainable parameters |
| persist_mean7 | test_NovDec | 305 | - | - | - | 0.0 | no trainable parameters |
| ridgeA_a1000 | val_JulAug | 182 | 4368 | 81 | 11.15 | 0.0 |  |
| ridgeA_a1000 | val_SepOct | 244 | 5856 | 81 | 13.24 | 0.1 |  |
| ridgeA_a1000 | test_NovDec | 305 | 7320 | 81 | 14.60 | 0.1 |  |
| hgbA_l15_raw | val_JulAug | 182 | 4368 | 81 | 2.56 | 1.8 | HGB 300 iterations |
| hgbA_l15_raw | val_SepOct | 244 | 5856 | 81 | 4.49 | 1.8 | HGB 300 iterations |
| hgbA_l15_raw | test_NovDec | 305 | 7320 | 81 | 5.24 | 2.0 | HGB 300 iterations |
| mlpA_64x32 | val_JulAug | 182 | 4368 | 81 | 7.14 | 12.8 | MLP epochs 54, best 24, hold-out RMSE 8.01 |
| mlpA_64x32 | val_SepOct | 244 | 5856 | 81 | 10.27 | 3.5 | MLP epochs 51, best 21, hold-out RMSE 14.73 |
| mlpA_64x32 | test_NovDec | 305 | 7320 | 81 | 17.57 | 17.9 | MLP epochs 34, best 4, hold-out RMSE 7.90 |
| ens_mean7+ridge1000 | val_JulAug | 182 | - | - | - | 0.0 | mean of members (members fit as listed) |
| ens_mean7+ridge1000 | val_SepOct | 244 | - | - | - | 0.1 | mean of members (members fit as listed) |
| ens_mean7+ridge1000 | test_NovDec | 305 | - | - | - | 0.1 | mean of members (members fit as listed) |

## Forecast accuracy (mean over selection folds)

| predictor | MAE | RMSE | Spearman | top-4 overlap | bottom-4 overlap | peak +-1h | valley +-1h |
|---|---|---|---|---|---|---|---|
| hgbA_l15_raw | 8.07 | 19.84 | 0.953 | 0.90 | 0.81 | 0.95 | 0.68 |
| ridgeA_a1000 | 8.88 | 20.29 | 0.946 | 0.87 | 0.82 | 0.89 | 0.76 |
| mlpA_64x32 | 10.55 | 21.43 | 0.910 | 0.82 | 0.76 | 0.84 | 0.47 |
| ens_mean7+ridge1000 | 8.11 | 21.76 | 0.955 | 0.90 | 0.83 | 0.93 | 0.76 |
| persist_yesterday | 8.16 | 21.86 | 0.927 | 0.87 | 0.80 | 0.93 | 0.73 |
| persist_mean7 | 11.22 | 27.76 | 0.926 | 0.86 | 0.77 | 0.93 | 0.75 |
