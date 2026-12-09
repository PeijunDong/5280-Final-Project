# Method 1 - Traditional PTO: experiment summary

Config: `method1.json`, seed 0. All numbers produced by this run.
Folds (expanding window, chronological): val_JulAug [selection] train 182 d / eval 62 d; val_SepOct [selection] train 244 d / eval 61 d; test_NovDec [test] train 305 d / eval 61 d

Selection uses only the selection folds; the test fold is reported, never used to choose.

## lossless

Selected: **persist_mean7 + fixed_35**; selection-fold revenue $43,336; test-fold revenue $13,425 (persistence + daily-only: $13,155; oracle $13,928).

Oracle per fold: val_JulAug $24,380, val_SepOct $20,728, test_NovDec $13,928

### Predictors (terminal value: none / lookahead)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| persist_mean7 | none | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | lookahead | 23,477 | 19,787 | 13,419 | 43,264 |
| ridgeA_a100_cal+load | none | 23,161 | 19,987 | 13,113 | 43,148 |
| hgbA_l15_raw | none | 23,265 | 19,765 | 13,249 | 43,031 |
| hgbA_l15_raw | lookahead | 23,168 | 19,665 | 12,978 | 42,833 |
| ridgeA_a100_cal+load | lookahead | 23,024 | 19,808 | 12,686 | 42,832 |
| hgbA_l15_cal+load+price | none | 23,161 | 19,671 | 13,197 | 42,832 |
| persist_yesterday | none | 23,312 | 19,433 | 13,155 | 42,745 |
| hgbA_l15_cal+load+price | lookahead | 23,033 | 19,559 | 13,001 | 42,593 |
| hgbA_l15 | none | 23,189 | 19,399 | 13,190 | 42,588 |
| ridgeA_a100_raw | none | 22,997 | 19,572 | 12,990 | 42,569 |
| persist_yesterday | lookahead | 23,252 | 19,242 | 12,998 | 42,493 |
| hgbA_l7 | none | 23,187 | 19,285 | 13,093 | 42,472 |
| hgbA_l15_cal+load | none | 23,034 | 19,402 | 12,571 | 42,436 |
| ridgeA_a100_raw | lookahead | 22,906 | 19,407 | 12,638 | 42,313 |
| hgbA_l15 | lookahead | 23,018 | 19,279 | 13,006 | 42,298 |
| ridgeA_a1000 | none | 22,444 | 19,766 | 13,186 | 42,210 |
| ridgeA_a100 | none | 22,674 | 19,522 | 13,019 | 42,197 |
| hgbA_l15_cal+load | lookahead | 22,949 | 19,237 | 12,353 | 42,186 |
| hgbA_l7 | lookahead | 23,049 | 19,122 | 12,964 | 42,171 |
| ridgeA_a1000 | lookahead | 22,355 | 19,596 | 12,938 | 41,952 |
| ridgeA_a100 | lookahead | 22,584 | 19,367 | 12,672 | 41,951 |
| ridgeA_a100_no_implied | none | 22,696 | 19,198 | 13,014 | 41,895 |
| ridgeA_a100_cal+load+price | none | 22,651 | 19,229 | 13,016 | 41,881 |
| ridgeA_a10 | none | 22,363 | 19,271 | 12,872 | 41,633 |
| ridgeA_a100_no_implied | lookahead | 22,617 | 19,012 | 12,663 | 41,628 |
| ridgeA_a1 | none | 22,331 | 19,263 | 12,870 | 41,593 |
| ridgeA_a100_cal+load+price | lookahead | 22,554 | 19,033 | 12,717 | 41,587 |
| ridgeA_a10 | lookahead | 22,273 | 19,078 | 12,538 | 41,351 |
| ridgeA_a1 | lookahead | 22,254 | 19,069 | 12,552 | 41,323 |
| persist_lastweek | none | 22,051 | 19,267 | 12,822 | 41,318 |
| persist_lastweek | lookahead | 21,945 | 19,145 | 12,555 | 41,090 |
| mlpA_64x32 | none | 21,057 | 19,529 | 12,674 | 40,586 |
| mlpA_128x64 | none | 21,374 | 18,975 | 12,812 | 40,349 |
| mlpA_64x32 | lookahead | 20,861 | 19,307 | 12,402 | 40,168 |
| mlpA_128x64 | lookahead | 21,236 | 18,811 | 12,594 | 40,048 |
| ridgeB_a10 | none | 21,354 | 18,183 | 13,003 | 39,536 |
| ridgeB_a100 | none | 20,130 | 19,022 | 13,157 | 39,151 |
| ridgeB_a100 | lookahead | 19,955 | 18,991 | 12,950 | 38,946 |
| ridgeB_a10 | lookahead | 20,916 | 17,975 | 12,748 | 38,891 |
| ridgeB_a1000 | none | 19,438 | 18,374 | 13,167 | 37,812 |
| mlpB_64 | none | 21,557 | 16,209 | 12,350 | 37,766 |
| mlpB_64 | lookahead | 21,528 | 16,151 | 12,167 | 37,679 |
| ridgeB_a1000 | lookahead | 19,325 | 18,353 | 13,105 | 37,678 |
| hgbB_l7 | none | 17,115 | 18,157 | 12,697 | 35,271 |
| hgbB_l7 | lookahead | 16,905 | 18,097 | 12,553 | 35,002 |

### Terminal value (top predictors, best 12 rows)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| persist_mean7 | fixed_35 | 23,488 | 19,848 | 13,425 | 43,336 |
| persist_mean7 | none | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | fixed_5 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | fixed_10 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | fixed_15 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | fixed_20 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | fixed_25 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | fixed_30 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | adaptive_mean_0.4 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | adaptive_mean_0.6 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | adaptive_morning_0.4 | 23,490 | 19,825 | 13,425 | 43,315 |
| persist_mean7 | adaptive_morning_0.6 | 23,490 | 19,825 | 13,425 | 43,315 |

## lossy

Selected: **persist_mean7 + none**; selection-fold revenue $38,526; test-fold revenue $11,026 (persistence + daily-only: $10,748; oracle $11,577).

Oracle per fold: val_JulAug $21,777, val_SepOct $18,290, test_NovDec $11,577

### Predictors (terminal value: none / lookahead)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| hgbA_l15_raw | none | 20,996 | 17,531 | 10,979 | 38,527 |
| persist_mean7 | none | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | lookahead | 21,117 | 17,409 | 11,027 | 38,526 |
| hgbA_l15_raw | lookahead | 20,977 | 17,526 | 10,936 | 38,503 |
| hgbA_l15 | none | 20,922 | 17,434 | 10,973 | 38,356 |
| ridgeA_a100_cal+load | none | 20,841 | 17,513 | 10,723 | 38,354 |
| hgbA_l15_cal+load+price | none | 20,914 | 17,390 | 11,029 | 38,304 |
| hgbA_l15 | lookahead | 20,881 | 17,405 | 10,902 | 38,286 |
| persist_yesterday | none | 20,963 | 17,285 | 10,748 | 38,248 |
| hgbA_l15_cal+load+price | lookahead | 20,860 | 17,347 | 10,965 | 38,207 |
| ridgeA_a100_cal+load | lookahead | 20,841 | 17,355 | 10,235 | 38,196 |
| persist_yesterday | lookahead | 20,944 | 17,195 | 10,636 | 38,138 |
| hgbA_l15_cal+load | none | 20,805 | 17,293 | 10,149 | 38,099 |
| hgbA_l15_cal+load | lookahead | 20,805 | 17,205 | 9,981 | 38,011 |
| hgbA_l7 | none | 20,994 | 16,995 | 10,923 | 37,989 |
| ridgeA_a100_raw | none | 20,538 | 17,366 | 10,817 | 37,904 |
| hgbA_l7 | lookahead | 20,962 | 16,897 | 10,850 | 37,859 |
| ridgeA_a1000 | none | 20,198 | 17,498 | 10,978 | 37,696 |
| ridgeA_a100_raw | lookahead | 20,460 | 17,236 | 10,635 | 37,695 |
| ridgeA_a1000 | lookahead | 20,184 | 17,391 | 10,795 | 37,574 |
| ridgeA_a100 | none | 20,318 | 17,227 | 10,831 | 37,545 |
| ridgeA_a100 | lookahead | 20,243 | 17,097 | 10,654 | 37,339 |
| ridgeA_a100_no_implied | none | 20,371 | 16,901 | 10,831 | 37,272 |
| ridgeA_a100_cal+load+price | none | 20,283 | 16,905 | 10,867 | 37,188 |
| ridgeA_a10 | none | 20,047 | 17,018 | 10,752 | 37,065 |
| ridgeA_a1 | none | 20,061 | 17,001 | 10,751 | 37,062 |
| ridgeA_a100_cal+load+price | lookahead | 20,218 | 16,802 | 10,719 | 37,019 |
| ridgeA_a100_no_implied | lookahead | 20,303 | 16,713 | 10,660 | 37,016 |
| persist_lastweek | none | 19,881 | 17,090 | 10,507 | 36,971 |
| ridgeA_a1 | lookahead | 19,977 | 16,900 | 10,497 | 36,877 |
| ridgeA_a10 | lookahead | 19,956 | 16,898 | 10,498 | 36,854 |
| persist_lastweek | lookahead | 19,864 | 16,933 | 10,334 | 36,797 |
| mlpA_128x64 | none | 19,605 | 16,933 | 10,709 | 36,538 |
| mlpA_128x64 | lookahead | 19,605 | 16,854 | 10,524 | 36,459 |
| ridgeB_a100 | none | 19,895 | 16,374 | 10,605 | 36,270 |
| mlpA_64x32 | none | 18,872 | 17,360 | 10,616 | 36,231 |
| ridgeB_a100 | lookahead | 19,882 | 16,299 | 10,475 | 36,181 |
| mlpA_64x32 | lookahead | 18,687 | 17,175 | 10,417 | 35,861 |
| ridgeB_a10 | none | 19,076 | 15,395 | 10,468 | 34,471 |
| ridgeB_a1000 | none | 17,877 | 16,108 | 10,750 | 33,985 |
| ridgeB_a1000 | lookahead | 17,877 | 16,108 | 10,742 | 33,985 |
| ridgeB_a10 | lookahead | 18,578 | 15,141 | 10,323 | 33,719 |
| mlpB_64 | lookahead | 19,287 | 14,279 | 9,957 | 33,565 |
| mlpB_64 | none | 19,287 | 14,216 | 10,057 | 33,502 |
| hgbB_l7 | none | 15,667 | 16,000 | 10,403 | 31,667 |
| hgbB_l7 | lookahead | 15,387 | 16,000 | 10,291 | 31,388 |

### Terminal value (top predictors, best 12 rows)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| persist_mean7 | none | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | lookahead | 21,117 | 17,409 | 11,027 | 38,526 |
| persist_mean7 | fixed_5 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | fixed_10 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | fixed_15 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | fixed_20 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | fixed_25 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | fixed_30 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | fixed_35 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | adaptive_mean_0.4 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | adaptive_mean_0.6 | 21,117 | 17,409 | 11,026 | 38,526 |
| persist_mean7 | adaptive_mean_0.8 | 21,117 | 17,409 | 11,026 | 38,526 |

## Forecast accuracy (mean over selection folds)

| predictor | MAE | RMSE | Spearman | top-4 overlap | bottom-4 overlap | peak +-1h | valley +-1h |
|---|---|---|---|---|---|---|---|
| hgbA_l15 | 8.81 | 19.25 | 0.944 | 0.87 | 0.79 | 0.93 | 0.67 |
| mlpA_128x64 | 10.45 | 19.51 | 0.909 | 0.80 | 0.71 | 0.83 | 0.54 |
| hgbA_l15_raw | 8.07 | 19.84 | 0.953 | 0.90 | 0.81 | 0.95 | 0.68 |
| ridgeA_a100_no_implied | 9.83 | 20.27 | 0.942 | 0.86 | 0.80 | 0.90 | 0.74 |
| ridgeA_a1000 | 8.88 | 20.29 | 0.946 | 0.87 | 0.82 | 0.89 | 0.76 |
| mlpA_64x32 | 11.05 | 20.29 | 0.907 | 0.79 | 0.71 | 0.84 | 0.59 |
| ridgeA_a100 | 10.03 | 20.48 | 0.945 | 0.87 | 0.80 | 0.91 | 0.77 |
| hgbA_l15_cal+load+price | 9.46 | 20.58 | 0.943 | 0.87 | 0.79 | 0.92 | 0.63 |
| hgbA_l7 | 9.36 | 20.89 | 0.940 | 0.88 | 0.82 | 0.93 | 0.70 |
| ridgeA_a100_cal+load+price | 10.92 | 21.48 | 0.942 | 0.86 | 0.81 | 0.92 | 0.72 |
| persist_yesterday | 8.16 | 21.86 | 0.927 | 0.87 | 0.80 | 0.93 | 0.73 |
| ridgeA_a100_raw | 11.79 | 22.53 | 0.949 | 0.87 | 0.81 | 0.93 | 0.76 |
| ridgeB_a100 | 10.46 | 23.08 | 0.889 | 0.78 | 0.64 | 0.89 | 0.37 |
| mlpB_64 | 10.83 | 23.68 | 0.881 | 0.80 | 0.68 | 0.90 | 0.54 |
| ridgeB_a1000 | 11.23 | 24.50 | 0.913 | 0.76 | 0.69 | 0.85 | 0.34 |
| hgbB_l7 | 11.03 | 24.76 | 0.844 | 0.76 | 0.64 | 0.85 | 0.55 |
| hgbA_l15_cal+load | 13.97 | 24.81 | 0.941 | 0.89 | 0.82 | 0.96 | 0.72 |
| ridgeA_a10 | 13.71 | 24.92 | 0.941 | 0.86 | 0.79 | 0.90 | 0.70 |
| ridgeB_a10 | 13.52 | 25.34 | 0.815 | 0.76 | 0.60 | 0.88 | 0.41 |
| persist_mean7 | 11.22 | 27.76 | 0.926 | 0.86 | 0.77 | 0.93 | 0.75 |
| ridgeA_a1 | 15.69 | 27.88 | 0.940 | 0.86 | 0.79 | 0.89 | 0.69 |
| ridgeA_a100_cal+load | 17.02 | 28.44 | 0.943 | 0.89 | 0.83 | 0.93 | 0.76 |
| persist_lastweek | 15.38 | 38.64 | 0.893 | 0.82 | 0.72 | 0.88 | 0.61 |
