# Method 1 - Traditional PTO: experiment summary

Config: `method1_full_search_run3.json`, seed 0. All numbers produced by this run.
Folds (expanding window, chronological): val_JulAug [selection] train 182 d / eval 62 d; val_SepOct [selection] train 244 d / eval 61 d; test_NovDec [test] train 305 d / eval 61 d

Selection uses only the selection folds; the test fold is reported, never used to choose.

## lossless

Selected: **ens_mean7+ridge1000 + none**; selection-fold revenue $43,643; test-fold revenue $13,358 (persistence + daily-only: $13,155; oracle $13,928). Best terminal value before the tie rule: none ($43,643).

Oracle per fold: val_JulAug $24,380, val_SepOct $20,728, test_NovDec $13,928

### Predictors (terminal value: none / lookahead)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ridgeA_a1000_raw | none | 23,696 | 19,951 | 13,206 | 43,648 |
| ens_mean7+ridge1000 | none | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+hgbraw+ridge1000 | none | 23,628 | 19,966 | 13,382 | 43,594 |
| ens_mean7+ridge1000 | lookahead | 23,650 | 19,887 | 13,225 | 43,538 |
| ens_mean7+hgbraw | none | 23,593 | 19,894 | 13,404 | 43,487 |
| ens_mean7+hgbraw+ridge1000 | lookahead | 23,582 | 19,867 | 13,242 | 43,449 |
| ens_mean7+hgbraw | lookahead | 23,563 | 19,873 | 13,331 | 43,437 |
| ens_mean7+yesterday | none | 23,649 | 19,741 | 13,352 | 43,390 |
| ridgeA_a1000_raw | lookahead | 23,616 | 19,772 | 12,955 | 43,388 |
| persist_mean7 | none | 23,490 | 19,825 | 13,425 | 43,315 |
| ens_mean7+yesterday | lookahead | 23,598 | 19,687 | 13,313 | 43,285 |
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
| mlpA_128x64 | none | 21,514 | 18,809 | 12,918 | 40,323 |
| mlpA_128x64 | lookahead | 21,415 | 18,561 | 12,631 | 39,976 |
| mlpA_64x32 | none | 20,852 | 18,987 | 12,958 | 39,839 |
| mlpA_64x32 | lookahead | 20,821 | 18,871 | 12,781 | 39,692 |
| ridgeB_a10 | none | 21,354 | 18,183 | 13,003 | 39,536 |
| ridgeB_a100 | none | 20,130 | 19,022 | 13,157 | 39,151 |
| ridgeB_a100 | lookahead | 19,955 | 18,991 | 12,950 | 38,946 |
| ridgeB_a10 | lookahead | 20,916 | 17,975 | 12,748 | 38,891 |
| ridgeB_a1000 | none | 19,438 | 18,374 | 13,167 | 37,812 |
| ridgeB_a1000 | lookahead | 19,325 | 18,353 | 13,105 | 37,678 |
| hgbB_l7 | none | 17,115 | 18,157 | 12,697 | 35,271 |
| hgbB_l7 | lookahead | 16,905 | 18,097 | 12,553 | 35,002 |
| mlpB_64 | none | 18,728 | 14,881 | 11,732 | 33,609 |
| mlpB_64 | lookahead | 17,767 | 14,813 | 11,555 | 32,580 |

### Terminal value (top predictors, best 12 rows)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | none | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_5 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_10 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_15 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_20 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_25 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | fixed_30 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_mean_0.4 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_mean_0.6 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_morning_0.4 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_morning_0.6 | 23,675 | 19,968 | 13,358 | 43,643 |
| ens_mean7+ridge1000 | adaptive_morning_0.8 | 23,675 | 19,968 | 13,358 | 43,643 |

## lossy

Selected: **ens_mean7+ridge1000 + none**; selection-fold revenue $38,941; test-fold revenue $11,021 (persistence + daily-only: $10,748; oracle $11,577). Best terminal value before the tie rule: lookahead ($38,942).

Oracle per fold: val_JulAug $21,777, val_SepOct $18,290, test_NovDec $11,577

### Predictors (terminal value: none / lookahead)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | lookahead | 21,312 | 17,630 | 10,996 | 38,942 |
| ens_mean7+ridge1000 | none | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+hgbraw+ridge1000 | lookahead | 21,275 | 17,636 | 11,077 | 38,911 |
| ens_mean7+hgbraw+ridge1000 | none | 21,275 | 17,635 | 11,104 | 38,910 |
| ridgeA_a1000_raw | none | 21,307 | 17,601 | 10,964 | 38,908 |
| ridgeA_a1000_raw | lookahead | 21,294 | 17,520 | 10,796 | 38,814 |
| ens_mean7+hgbraw | none | 21,222 | 17,557 | 11,097 | 38,779 |
| ens_mean7+hgbraw | lookahead | 21,222 | 17,557 | 11,089 | 38,779 |
| ens_mean7+yesterday | none | 21,193 | 17,379 | 10,933 | 38,572 |
| ens_mean7+yesterday | lookahead | 21,193 | 17,373 | 10,902 | 38,566 |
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
| ridgeB_a100 | none | 19,895 | 16,374 | 10,605 | 36,270 |
| ridgeB_a100 | lookahead | 19,882 | 16,299 | 10,475 | 36,181 |
| mlpA_128x64 | none | 19,249 | 16,908 | 10,788 | 36,158 |
| mlpA_64x32 | none | 18,912 | 17,125 | 10,810 | 36,036 |
| mlpA_64x32 | lookahead | 18,887 | 17,049 | 10,677 | 35,935 |
| mlpA_128x64 | lookahead | 19,214 | 16,710 | 10,562 | 35,924 |
| ridgeB_a10 | none | 19,076 | 15,395 | 10,468 | 34,471 |
| ridgeB_a1000 | none | 17,877 | 16,108 | 10,750 | 33,985 |
| ridgeB_a1000 | lookahead | 17,877 | 16,108 | 10,742 | 33,985 |
| ridgeB_a10 | lookahead | 18,578 | 15,141 | 10,323 | 33,719 |
| hgbB_l7 | none | 15,667 | 16,000 | 10,403 | 31,667 |
| hgbB_l7 | lookahead | 15,387 | 16,000 | 10,291 | 31,388 |
| mlpB_64 | none | 18,018 | 13,190 | 10,086 | 31,208 |
| mlpB_64 | lookahead | 16,829 | 13,136 | 9,909 | 29,965 |

### Terminal value (top predictors, best 12 rows)

| predictor | tv | val_JulAug | val_SepOct | test_NovDec | selection total |
|---|---|---|---|---|---|
| ens_mean7+ridge1000 | lookahead | 21,312 | 17,630 | 10,996 | 38,942 |
| ens_mean7+ridge1000 | none | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_5 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_10 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_15 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_20 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_25 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_30 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | fixed_35 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_mean_0.4 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_mean_0.6 | 21,312 | 17,629 | 11,021 | 38,941 |
| ens_mean7+ridge1000 | adaptive_morning_0.4 | 21,312 | 17,629 | 11,021 | 38,941 |

## Paired block bootstrap vs persistence(yesterday)+none (7-day blocks, 95% CI of mean daily diff)

| battery | predictor | tv | folds | total diff $ | mean $/day | CI95 | significant |
|---|---|---|---|---|---|---|---|
| lossless | ens_mean7+ridge1000 | none | selection | 897 | 7.30 | [3.89, 10.89] | True |
| lossless | ens_mean7+ridge1000 | none | test | 204 | 3.34 | [0.85, 5.06] | True |
| lossless | ens_mean7+hgbraw+ridge1000 | none | selection | 848 | 6.90 | [3.62, 10.60] | True |
| lossless | ens_mean7+hgbraw+ridge1000 | none | test | 227 | 3.72 | [1.20, 5.52] | True |
| lossless | ens_mean7+hgbraw | none | selection | 742 | 6.03 | [2.85, 9.40] | True |
| lossless | ens_mean7+hgbraw | none | test | 249 | 4.08 | [1.57, 5.87] | True |
| lossless | ens_mean7+yesterday | none | selection | 644 | 5.24 | [2.16, 8.69] | True |
| lossless | ens_mean7+yesterday | none | test | 197 | 3.23 | [1.65, 4.01] | True |
| lossless | persist_mean7 | none | selection | 570 | 4.63 | [1.60, 7.69] | True |
| lossless | persist_mean7 | none | test | 270 | 4.43 | [2.29, 5.78] | True |
| lossless | hgbA_l15_raw | none | selection | 285 | 2.32 | [-2.69, 6.97] | False |
| lossless | hgbA_l15_raw | none | test | 95 | 1.55 | [-1.81, 3.60] | False |
| lossless | persist_yesterday | none | selection | 0 | 0.00 | [0.00, 0.00] | False |
| lossless | persist_yesterday | none | test | 0 | 0.00 | [0.00, 0.00] | False |
| lossless | hgbA_l15 | none | selection | -157 | -1.28 | [-8.25, 4.22] | False |
| lossless | hgbA_l15 | none | test | 36 | 0.59 | [-2.38, 2.64] | False |
| lossless | hgbA_l7 | none | selection | -273 | -2.22 | [-8.35, 2.39] | False |
| lossless | hgbA_l7 | none | test | -62 | -1.02 | [-3.44, 0.52] | False |
| lossless | ridgeA_a1000 | none | selection | -536 | -4.35 | [-17.51, 5.63] | False |
| lossless | ridgeA_a1000 | none | test | 31 | 0.51 | [-2.13, 2.57] | False |
| lossy | ens_mean7+ridge1000 | none | selection | 693 | 5.63 | [2.71, 8.93] | True |
| lossy | ens_mean7+ridge1000 | none | test | 273 | 4.48 | [1.53, 6.82] | True |
| lossy | ens_mean7+hgbraw+ridge1000 | none | selection | 662 | 5.38 | [2.30, 8.95] | True |
| lossy | ens_mean7+hgbraw+ridge1000 | none | test | 356 | 5.83 | [3.49, 7.71] | True |
| lossy | ens_mean7+hgbraw | none | selection | 531 | 4.32 | [1.36, 7.87] | True |
| lossy | ens_mean7+hgbraw | none | test | 349 | 5.73 | [3.26, 8.04] | True |
| lossy | ens_mean7+yesterday | none | selection | 324 | 2.63 | [-0.09, 6.17] | False |
| lossy | ens_mean7+yesterday | none | test | 186 | 3.04 | [1.21, 4.41] | True |
| lossy | hgbA_l15_raw | none | selection | 279 | 2.27 | [-1.85, 6.62] | False |
| lossy | hgbA_l15_raw | none | test | 231 | 3.79 | [0.81, 6.03] | True |
| lossy | persist_mean7 | none | selection | 278 | 2.26 | [-0.45, 5.81] | False |
| lossy | persist_mean7 | none | test | 278 | 4.55 | [2.07, 6.69] | True |
| lossy | hgbA_l15 | none | selection | 108 | 0.88 | [-3.89, 5.47] | False |
| lossy | hgbA_l15 | none | test | 225 | 3.68 | [0.81, 5.55] | True |
| lossy | persist_yesterday | none | selection | 0 | 0.00 | [0.00, 0.00] | False |
| lossy | persist_yesterday | none | test | 0 | 0.00 | [0.00, 0.00] | False |
| lossy | hgbA_l7 | none | selection | -259 | -2.11 | [-9.71, 3.40] | False |
| lossy | hgbA_l7 | none | test | 175 | 2.87 | [-0.46, 5.27] | False |
| lossy | ridgeA_a1000 | none | selection | -551 | -4.48 | [-14.88, 4.01] | False |
| lossy | ridgeA_a1000 | none | test | 230 | 3.78 | [0.90, 6.11] | True |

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

## Training process (per fold; full curves in training_logs/*.json, figures training_curves_*.png)

| predictor | fold | train days | samples | features | train RMSE | fit s | notes |
|---|---|---|---|---|---|---|---|
| persist_yesterday | val_JulAug | 182 | - | - | - | 0.0 | no trainable parameters |
| persist_yesterday | val_SepOct | 244 | - | - | - | 0.0 | no trainable parameters |
| persist_yesterday | test_NovDec | 305 | - | - | - | 0.0 | no trainable parameters |
| persist_lastweek | val_JulAug | 182 | - | - | - | 0.0 | no trainable parameters |
| persist_lastweek | val_SepOct | 244 | - | - | - | 0.0 | no trainable parameters |
| persist_lastweek | test_NovDec | 305 | - | - | - | 0.0 | no trainable parameters |
| persist_mean7 | val_JulAug | 182 | - | - | - | 0.0 | no trainable parameters |
| persist_mean7 | val_SepOct | 244 | - | - | - | 0.0 | no trainable parameters |
| persist_mean7 | test_NovDec | 305 | - | - | - | 0.0 | no trainable parameters |
| ridgeA_a1 | val_JulAug | 182 | 4368 | 81 | 9.63 | 0.1 |  |
| ridgeA_a1 | val_SepOct | 244 | 5856 | 81 | 12.36 | 0.1 |  |
| ridgeA_a1 | test_NovDec | 305 | 7320 | 81 | 13.96 | 0.1 |  |
| ridgeA_a10 | val_JulAug | 182 | 4368 | 81 | 9.68 | 0.1 |  |
| ridgeA_a10 | val_SepOct | 244 | 5856 | 81 | 12.37 | 0.1 |  |
| ridgeA_a10 | test_NovDec | 305 | 7320 | 81 | 13.96 | 0.1 |  |
| ridgeA_a100 | val_JulAug | 182 | 4368 | 81 | 9.98 | 0.1 |  |
| ridgeA_a100 | val_SepOct | 244 | 5856 | 81 | 12.48 | 0.1 |  |
| ridgeA_a100 | test_NovDec | 305 | 7320 | 81 | 14.03 | 0.1 |  |
| ridgeA_a1000 | val_JulAug | 182 | 4368 | 81 | 11.15 | 0.1 |  |
| ridgeA_a1000 | val_SepOct | 244 | 5856 | 81 | 13.24 | 0.1 |  |
| ridgeA_a1000 | test_NovDec | 305 | 7320 | 81 | 14.60 | 0.2 |  |
| ridgeB_a10 | val_JulAug | 182 | 182 | 218 | 7.58 | 0.3 |  |
| ridgeB_a10 | val_SepOct | 244 | 244 | 218 | 9.68 | 0.3 |  |
| ridgeB_a10 | test_NovDec | 305 | 305 | 218 | 11.49 | 0.2 |  |
| ridgeB_a100 | val_JulAug | 182 | 182 | 218 | 9.90 | 0.4 |  |
| ridgeB_a100 | val_SepOct | 244 | 244 | 218 | 11.89 | 0.3 |  |
| ridgeB_a100 | test_NovDec | 305 | 305 | 218 | 13.29 | 0.3 |  |
| ridgeB_a1000 | val_JulAug | 182 | 182 | 218 | 13.12 | 0.5 |  |
| ridgeB_a1000 | val_SepOct | 244 | 244 | 218 | 14.97 | 0.2 |  |
| ridgeB_a1000 | test_NovDec | 305 | 305 | 218 | 15.90 | 0.3 |  |
| hgbA_l15 | val_JulAug | 182 | 4368 | 81 | 2.64 | 2.2 | HGB 300 iterations |
| hgbA_l15 | val_SepOct | 244 | 5856 | 81 | 4.55 | 1.7 | HGB 300 iterations |
| hgbA_l15 | test_NovDec | 305 | 7320 | 81 | 5.72 | 2.0 | HGB 300 iterations |
| hgbA_l7 | val_JulAug | 182 | 4368 | 81 | 4.55 | 0.6 | HGB 200 iterations |
| hgbA_l7 | val_SepOct | 244 | 5856 | 81 | 7.16 | 0.6 | HGB 200 iterations |
| hgbA_l7 | test_NovDec | 305 | 7320 | 81 | 8.32 | 0.7 | HGB 200 iterations |
| hgbB_l7 | val_JulAug | 182 | 182 | 218 | 4.40 | 9.6 | HGB 150 iterations |
| hgbB_l7 | val_SepOct | 244 | 244 | 218 | 4.82 | 9.7 | HGB 150 iterations |
| hgbB_l7 | test_NovDec | 305 | 305 | 218 | 5.24 | 11.3 | HGB 150 iterations |
| mlpA_64x32 | val_JulAug | 182 | 4368 | 81 | 7.14 | 13.3 | MLP epochs 54, best 24, hold-out RMSE 8.01 |
| mlpA_64x32 | val_SepOct | 244 | 5856 | 81 | 10.27 | 13.9 | MLP epochs 51, best 21, hold-out RMSE 14.73 |
| mlpA_64x32 | test_NovDec | 305 | 7320 | 81 | 17.57 | 8.8 | MLP epochs 34, best 4, hold-out RMSE 7.90 |
| mlpA_128x64 | val_JulAug | 182 | 4368 | 81 | 7.71 | 8.5 | MLP epochs 42, best 12, hold-out RMSE 7.69 |
| mlpA_128x64 | val_SepOct | 244 | 5856 | 81 | 9.45 | 14.4 | MLP epochs 50, best 20, hold-out RMSE 14.21 |
| mlpA_128x64 | test_NovDec | 305 | 7320 | 81 | 13.08 | 13.8 | MLP epochs 37, best 7, hold-out RMSE 7.79 |
| mlpB_64 | val_JulAug | 182 | 182 | 218 | 7.07 | 1.7 | MLP epochs 380, best 350, hold-out RMSE 10.45 |
| mlpB_64 | val_SepOct | 244 | 244 | 218 | 9.98 | 6.2 | MLP epochs 338, best 308, hold-out RMSE 16.09 |
| mlpB_64 | test_NovDec | 305 | 305 | 218 | 18.85 | 1.2 | MLP epochs 92, best 62, hold-out RMSE 12.48 |
| hgbA_l15_raw | val_JulAug | 182 | 4368 | 81 | 2.56 | 2.5 | HGB 300 iterations |
| hgbA_l15_raw | val_SepOct | 244 | 5856 | 81 | 4.49 | 2.4 | HGB 300 iterations |
| hgbA_l15_raw | test_NovDec | 305 | 7320 | 81 | 5.24 | 1.8 | HGB 300 iterations |
| ens_mean7+hgbraw | val_JulAug | 182 | - | - | - | 1.7 | mean of members (members fit as listed) |
| ens_mean7+hgbraw | val_SepOct | 244 | - | - | - | 1.8 | mean of members (members fit as listed) |
| ens_mean7+hgbraw | test_NovDec | 305 | - | - | - | 1.8 | mean of members (members fit as listed) |
| ens_mean7+ridge1000 | val_JulAug | 182 | - | - | - | 0.0 | mean of members (members fit as listed) |
| ens_mean7+ridge1000 | val_SepOct | 244 | - | - | - | 0.1 | mean of members (members fit as listed) |
| ens_mean7+ridge1000 | test_NovDec | 305 | - | - | - | 0.1 | mean of members (members fit as listed) |
| ens_mean7+yesterday | val_JulAug | 182 | - | - | - | 0.0 | mean of members (members fit as listed) |
| ens_mean7+yesterday | val_SepOct | 244 | - | - | - | 0.0 | mean of members (members fit as listed) |
| ens_mean7+yesterday | test_NovDec | 305 | - | - | - | 0.0 | mean of members (members fit as listed) |
| ens_mean7+hgbraw+ridge1000 | val_JulAug | 182 | - | - | - | 2.0 | mean of members (members fit as listed) |
| ens_mean7+hgbraw+ridge1000 | val_SepOct | 244 | - | - | - | 1.9 | mean of members (members fit as listed) |
| ens_mean7+hgbraw+ridge1000 | test_NovDec | 305 | - | - | - | 1.8 | mean of members (members fit as listed) |
| ridgeA_a100_cal+load | val_JulAug | 182 | 4368 | 49 | 18.21 | 0.0 |  |
| ridgeA_a100_cal+load | val_SepOct | 244 | 5856 | 49 | 20.80 | 0.0 |  |
| ridgeA_a100_cal+load | test_NovDec | 305 | 7320 | 49 | 21.77 | 0.1 |  |
| ridgeA_a100_cal+load+price | val_JulAug | 182 | 4368 | 69 | 10.81 | 0.1 |  |
| ridgeA_a100_cal+load+price | val_SepOct | 244 | 5856 | 69 | 13.02 | 0.1 |  |
| ridgeA_a100_cal+load+price | test_NovDec | 305 | 7320 | 69 | 14.44 | 0.1 |  |
| ridgeA_a100_no_implied | val_JulAug | 182 | 4368 | 77 | 10.49 | 0.1 |  |
| ridgeA_a100_no_implied | val_SepOct | 244 | 5856 | 77 | 12.83 | 0.1 |  |
| ridgeA_a100_no_implied | test_NovDec | 305 | 7320 | 77 | 14.30 | 0.1 |  |
| ridgeA_a100_raw | val_JulAug | 182 | 4368 | 81 | 9.89 | 0.1 |  |
| ridgeA_a100_raw | val_SepOct | 244 | 5856 | 81 | 12.46 | 0.1 |  |
| ridgeA_a100_raw | test_NovDec | 305 | 7320 | 81 | 14.04 | 0.1 |  |
| hgbA_l15_cal+load | val_JulAug | 182 | 4368 | 49 | 3.17 | 1.9 | HGB 300 iterations |
| hgbA_l15_cal+load | val_SepOct | 244 | 5856 | 49 | 5.42 | 1.6 | HGB 300 iterations |
| hgbA_l15_cal+load | test_NovDec | 305 | 7320 | 49 | 7.30 | 1.6 | HGB 300 iterations |
| hgbA_l15_cal+load+price | val_JulAug | 182 | 4368 | 69 | 2.77 | 1.5 | HGB 300 iterations |
| hgbA_l15_cal+load+price | val_SepOct | 244 | 5856 | 69 | 4.66 | 1.6 | HGB 300 iterations |
| hgbA_l15_cal+load+price | test_NovDec | 305 | 7320 | 69 | 5.88 | 1.7 | HGB 300 iterations |
| ridgeA_a1000_raw | val_JulAug | 182 | 4368 | 81 | 10.84 | 0.0 |  |
| ridgeA_a1000_raw | val_SepOct | 244 | 5856 | 81 | 13.09 | 0.1 |  |
| ridgeA_a1000_raw | test_NovDec | 305 | 7320 | 81 | 14.53 | 0.1 |  |

## Forecast accuracy (mean over selection folds)

| predictor | MAE | RMSE | Spearman | top-4 overlap | bottom-4 overlap | peak +-1h | valley +-1h |
|---|---|---|---|---|---|---|---|
| hgbA_l15 | 8.81 | 19.25 | 0.944 | 0.87 | 0.79 | 0.93 | 0.67 |
| hgbA_l15_raw | 8.07 | 19.84 | 0.953 | 0.90 | 0.81 | 0.95 | 0.68 |
| mlpA_128x64 | 9.44 | 20.14 | 0.914 | 0.82 | 0.75 | 0.85 | 0.46 |
| ridgeA_a100_no_implied | 9.83 | 20.27 | 0.942 | 0.86 | 0.80 | 0.90 | 0.74 |
| ridgeA_a1000 | 8.88 | 20.29 | 0.946 | 0.87 | 0.82 | 0.89 | 0.76 |
| ens_mean7+hgbraw+ridge1000 | 7.64 | 20.47 | 0.957 | 0.91 | 0.84 | 0.94 | 0.75 |
| ridgeA_a100 | 10.03 | 20.48 | 0.945 | 0.87 | 0.80 | 0.91 | 0.77 |
| hgbA_l15_cal+load+price | 9.46 | 20.58 | 0.943 | 0.87 | 0.79 | 0.92 | 0.63 |
| hgbA_l7 | 9.36 | 20.89 | 0.940 | 0.88 | 0.82 | 0.93 | 0.70 |
| mlpA_64x32 | 10.55 | 21.43 | 0.910 | 0.82 | 0.76 | 0.84 | 0.47 |
| ridgeA_a1000_raw | 10.33 | 21.46 | 0.956 | 0.90 | 0.81 | 0.94 | 0.74 |
| ridgeA_a100_cal+load+price | 10.92 | 21.48 | 0.942 | 0.86 | 0.81 | 0.92 | 0.72 |
| ens_mean7+ridge1000 | 8.11 | 21.76 | 0.955 | 0.90 | 0.83 | 0.93 | 0.76 |
| persist_yesterday | 8.16 | 21.86 | 0.927 | 0.87 | 0.80 | 0.93 | 0.73 |
| ens_mean7+yesterday | 8.69 | 22.02 | 0.937 | 0.88 | 0.80 | 0.93 | 0.77 |
| ens_mean7+hgbraw | 8.36 | 22.06 | 0.951 | 0.89 | 0.83 | 0.94 | 0.69 |
| ridgeA_a100_raw | 11.79 | 22.53 | 0.949 | 0.87 | 0.81 | 0.93 | 0.76 |
| ridgeB_a100 | 10.46 | 23.08 | 0.889 | 0.78 | 0.64 | 0.89 | 0.37 |
| ridgeB_a1000 | 11.23 | 24.50 | 0.913 | 0.76 | 0.69 | 0.85 | 0.34 |
| hgbB_l7 | 11.03 | 24.76 | 0.844 | 0.76 | 0.64 | 0.85 | 0.55 |
| hgbA_l15_cal+load | 13.97 | 24.81 | 0.941 | 0.89 | 0.82 | 0.96 | 0.72 |
| ridgeA_a10 | 13.71 | 24.92 | 0.941 | 0.86 | 0.79 | 0.90 | 0.70 |
| ridgeB_a10 | 13.52 | 25.34 | 0.815 | 0.76 | 0.60 | 0.88 | 0.41 |
| mlpB_64 | 13.00 | 26.22 | 0.793 | 0.58 | 0.55 | 0.39 | 0.37 |
| persist_mean7 | 11.22 | 27.76 | 0.926 | 0.86 | 0.77 | 0.93 | 0.75 |
| ridgeA_a1 | 15.69 | 27.88 | 0.940 | 0.86 | 0.79 | 0.89 | 0.69 |
| ridgeA_a100_cal+load | 17.02 | 28.44 | 0.943 | 0.89 | 0.83 | 0.93 | 0.76 |
| persist_lastweek | 15.38 | 38.64 | 0.893 | 0.82 | 0.72 | 0.88 | 0.61 |
