# All Method 1 predictors vs baseline and true-price references

Source: `results/method1/run5_full_search_logged` (terminal value `none`, same LP/MILP for every row).

## lossless

| method | description | Jul–Oct (selection) | Nov–Dec (test) | 184-day total | vs baseline | % of daily true-price | % of window oracle |
|---|---|---|---|---|---|---|---|
| ens_mean7+ridge1000 | Average of 7-day mean and Ridge(alpha=1000)  (SELECTED) | 43,643 | 13,358 | 57,001 | +1,101 (+1.97%) | 97.2% | 96.6% |
| ens_mean7+hgbraw+ridge1000 | Average of 7-day mean, HGB(raw) and Ridge(alpha=1000) | 43,594 | 13,382 | 56,975 | +1,075 (+1.92%) | 97.2% | 96.5% |
| ens_mean7+hgbraw | Average of 7-day mean and HGB(raw) | 43,487 | 13,404 | 56,891 | +991 (+1.77%) | 97.0% | 96.4% |
| ridgeA_a1000_raw | Ablation: Ridge alpha=1000, target = raw price | 43,648 | 13,206 | 56,853 | +953 (+1.71%) | 97.0% | 96.3% |
| ens_mean7+yesterday | Average of 7-day mean and yesterday's price | 43,390 | 13,352 | 56,742 | +842 (+1.51%) | 96.8% | 96.1% |
| persist_mean7 | Persistence: today's price = mean of the last 7 days at the same hour | 43,315 | 13,425 | 56,740 | +840 (+1.50%) | 96.8% | 96.1% |
| hgbA_l15_raw | Gradient-boosted trees (HGB), per hour, 300 trees x 15 leaves, target = raw price | 43,031 | 13,250 | 56,280 | +380 (+0.68%) | 96.0% | 95.3% |
| ridgeA_a100_cal+load | Ablation: Ridge alpha=100, only calendar + load-forecast features | 43,148 | 13,113 | 56,261 | +361 (+0.65%) | 95.9% | 95.3% |
| hgbA_l15_cal+load+price | Ablation: HGB, calendar + load + past-price features | 42,832 | 13,196 | 56,028 | +128 (+0.23%) | 95.6% | 94.9% |
| persist_yesterday | Persistence: today's price = yesterday's price (BASELINE) | 42,746 | 13,155 | 55,900 | +0 (+0.00%) | 95.3% | 94.7% |
| hgbA_l15 | Gradient-boosted trees (HGB), per hour, 300 trees x 15 leaves, target = price - 7-day level | 42,588 | 13,190 | 55,779 | -122 (-0.22%) | 95.1% | 94.5% |
| hgbA_l7 | Gradient-boosted trees (HGB), per hour, 200 trees x 7 leaves, target = price - 7-day level | 42,472 | 13,093 | 55,565 | -335 (-0.60%) | 94.8% | 94.1% |
| ridgeA_a100_raw | Ablation: Ridge alpha=100, target = raw price | 42,568 | 12,990 | 55,558 | -342 (-0.61%) | 94.8% | 94.1% |
| ridgeA_a1000 | Ridge regression, one sample per hour, all features, alpha=1000 | 42,210 | 13,186 | 55,396 | -505 (-0.90%) | 94.5% | 93.8% |
| ridgeA_a100 | Ridge regression, one sample per hour, all features, alpha=100 | 42,197 | 13,019 | 55,216 | -685 (-1.22%) | 94.2% | 93.5% |
| hgbA_l15_cal+load | Ablation: HGB, only calendar + load-forecast features | 42,436 | 12,571 | 55,007 | -894 (-1.60%) | 93.8% | 93.2% |
| ridgeA_a100_no_implied | Ablation: Ridge alpha=100, all features except implied price | 41,895 | 13,014 | 54,908 | -992 (-1.77%) | 93.6% | 93.0% |
| ridgeA_a100_cal+load+price | Ablation: Ridge alpha=100, calendar + load + past-price features | 41,881 | 13,016 | 54,897 | -1,003 (-1.79%) | 93.6% | 93.0% |
| ridgeA_a10 | Ridge regression, one sample per hour, all features, alpha=10 | 41,634 | 12,872 | 54,506 | -1,395 (-2.49%) | 93.0% | 92.3% |
| ridgeA_a1 | Ridge regression, one sample per hour, all features, alpha=1 | 41,593 | 12,870 | 54,463 | -1,437 (-2.57%) | 92.9% | 92.3% |
| persist_lastweek | Persistence: today's price = same weekday last week | 41,318 | 12,822 | 54,140 | -1,760 (-3.15%) | 92.3% | 91.7% |
| mlpA_128x64 | Neural network (MLP 128-64), per hour, chronological early stopping | 40,323 | 12,918 | 53,241 | -2,659 (-4.76%) | 90.8% | 90.2% |
| mlpA_64x32 | Neural network (MLP 64-32), per hour, chronological early stopping | 39,839 | 12,958 | 52,797 | -3,103 (-5.55%) | 90.0% | 89.4% |
| ridgeB_a10 | Ridge regression, one sample per day (24 outputs), alpha=10 | 39,536 | 13,003 | 52,539 | -3,361 (-6.01%) | 89.6% | 89.0% |
| ridgeB_a100 | Ridge regression, one sample per day (24 outputs), alpha=100 | 39,151 | 13,157 | 52,309 | -3,591 (-6.42%) | 89.2% | 88.6% |
| ridgeB_a1000 | Ridge regression, one sample per day (24 outputs), alpha=1000 | 37,812 | 13,167 | 50,979 | -4,921 (-8.80%) | 86.9% | 86.4% |
| hgbB_l7 | Gradient-boosted trees (HGB), one sample per day, 24 models | 35,271 | 12,697 | 47,968 | -7,932 (-14.19%) | 81.8% | 81.3% |
| mlpB_64 | Neural network (MLP 64), one sample per day (24 outputs) | 33,609 | 11,732 | 45,341 | -10,559 (-18.89%) | 77.3% | 76.8% |
| **daily true-price** | plan each day with that day's TRUE prices (reference) | 44,852 | 13,784 | 58,637 | +2,736 | 100.0% | 99.3% |
| **window oracle** | whole period's TRUE prices known in advance (upper bound) | 45,109 | 13,928 | 59,037 | +3,137 | 100.7% | 100.0% |

## lossy

| method | description | Jul–Oct (selection) | Nov–Dec (test) | 184-day total | vs baseline | % of daily true-price | % of window oracle |
|---|---|---|---|---|---|---|---|
| ens_mean7+hgbraw+ridge1000 | Average of 7-day mean, HGB(raw) and Ridge(alpha=1000) | 38,910 | 11,104 | 50,013 | +1,018 (+2.08%) | 97.3% | 96.8% |
| ens_mean7+ridge1000 | Average of 7-day mean and Ridge(alpha=1000)  (SELECTED) | 38,941 | 11,021 | 49,962 | +966 (+1.97%) | 97.2% | 96.7% |
| ens_mean7+hgbraw | Average of 7-day mean and HGB(raw) | 38,779 | 11,097 | 49,876 | +880 (+1.80%) | 97.0% | 96.6% |
| ridgeA_a1000_raw | Ablation: Ridge alpha=1000, target = raw price | 38,908 | 10,964 | 49,872 | +876 (+1.79%) | 97.0% | 96.6% |
| persist_mean7 | Persistence: today's price = mean of the last 7 days at the same hour | 38,526 | 11,026 | 49,552 | +556 (+1.13%) | 96.4% | 95.9% |
| hgbA_l15_raw | Gradient-boosted trees (HGB), per hour, 300 trees x 15 leaves, target = raw price | 38,527 | 10,979 | 49,506 | +510 (+1.04%) | 96.3% | 95.9% |
| ens_mean7+yesterday | Average of 7-day mean and yesterday's price | 38,572 | 10,933 | 49,505 | +509 (+1.04%) | 96.3% | 95.9% |
| hgbA_l15_cal+load+price | Ablation: HGB, calendar + load + past-price features | 38,304 | 11,029 | 49,333 | +338 (+0.69%) | 96.0% | 95.5% |
| hgbA_l15 | Gradient-boosted trees (HGB), per hour, 300 trees x 15 leaves, target = price - 7-day level | 38,356 | 10,973 | 49,328 | +332 (+0.68%) | 96.0% | 95.5% |
| ridgeA_a100_cal+load | Ablation: Ridge alpha=100, only calendar + load-forecast features | 38,354 | 10,723 | 49,078 | +82 (+0.17%) | 95.5% | 95.0% |
| persist_yesterday | Persistence: today's price = yesterday's price (BASELINE) | 38,248 | 10,748 | 48,996 | +0 (+0.00%) | 95.3% | 94.9% |
| hgbA_l7 | Gradient-boosted trees (HGB), per hour, 200 trees x 7 leaves, target = price - 7-day level | 37,989 | 10,923 | 48,911 | -84 (-0.17%) | 95.1% | 94.7% |
| ridgeA_a100_raw | Ablation: Ridge alpha=100, target = raw price | 37,904 | 10,817 | 48,722 | -274 (-0.56%) | 94.8% | 94.3% |
| ridgeA_a1000 | Ridge regression, one sample per hour, all features, alpha=1000 | 37,696 | 10,978 | 48,675 | -321 (-0.65%) | 94.7% | 94.3% |
| ridgeA_a100 | Ridge regression, one sample per hour, all features, alpha=100 | 37,545 | 10,831 | 48,376 | -620 (-1.27%) | 94.1% | 93.7% |
| hgbA_l15_cal+load | Ablation: HGB, only calendar + load-forecast features | 38,098 | 10,149 | 48,247 | -748 (-1.53%) | 93.9% | 93.4% |
| ridgeA_a100_no_implied | Ablation: Ridge alpha=100, all features except implied price | 37,272 | 10,831 | 48,103 | -893 (-1.82%) | 93.6% | 93.1% |
| ridgeA_a100_cal+load+price | Ablation: Ridge alpha=100, calendar + load + past-price features | 37,188 | 10,867 | 48,055 | -941 (-1.92%) | 93.5% | 93.1% |
| ridgeA_a10 | Ridge regression, one sample per hour, all features, alpha=10 | 37,065 | 10,752 | 47,817 | -1,179 (-2.41%) | 93.0% | 92.6% |
| ridgeA_a1 | Ridge regression, one sample per hour, all features, alpha=1 | 37,062 | 10,751 | 47,813 | -1,183 (-2.41%) | 93.0% | 92.6% |
| persist_lastweek | Persistence: today's price = same weekday last week | 36,971 | 10,507 | 47,478 | -1,518 (-3.10%) | 92.4% | 91.9% |
| mlpA_128x64 | Neural network (MLP 128-64), per hour, chronological early stopping | 36,158 | 10,788 | 46,945 | -2,050 (-4.19%) | 91.3% | 90.9% |
| ridgeB_a100 | Ridge regression, one sample per day (24 outputs), alpha=100 | 36,270 | 10,606 | 46,875 | -2,121 (-4.33%) | 91.2% | 90.8% |
| mlpA_64x32 | Neural network (MLP 64-32), per hour, chronological early stopping | 36,036 | 10,810 | 46,846 | -2,149 (-4.39%) | 91.1% | 90.7% |
| ridgeB_a10 | Ridge regression, one sample per day (24 outputs), alpha=10 | 34,471 | 10,468 | 44,939 | -4,057 (-8.28%) | 87.4% | 87.0% |
| ridgeB_a1000 | Ridge regression, one sample per day (24 outputs), alpha=1000 | 33,985 | 10,750 | 44,735 | -4,261 (-8.70%) | 87.0% | 86.6% |
| hgbB_l7 | Gradient-boosted trees (HGB), one sample per day, 24 models | 31,667 | 10,403 | 42,070 | -6,925 (-14.13%) | 81.8% | 81.5% |
| mlpB_64 | Neural network (MLP 64), one sample per day (24 outputs) | 31,208 | 10,086 | 41,293 | -7,703 (-15.72%) | 80.3% | 80.0% |
| **daily true-price** | plan each day with that day's TRUE prices (reference) | 39,941 | 11,468 | 51,409 | +2,413 | 100.0% | 99.5% |
| **window oracle** | whole period's TRUE prices known in advance (upper bound) | 40,067 | 11,577 | 51,644 | +2,648 | 100.5% | 100.0% |

