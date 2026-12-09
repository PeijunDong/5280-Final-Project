# Method 2 - SPO+ and combined losses: experiment summary

All numbers come from this run. Revenue in $; % = share of the daily true-price reference (each day planned with that day's true prices). Selection = Jul-Aug + Sep-Oct; test = Nov-Dec (never used to choose).

## Final comparison - lossless

References: daily true-price selection $44,852, test $13,784; window oracle selection $45,109, test $13,928.

| method | variant | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | feasible |
|---|---|---|---|---|---|---|---|---|
| baseline: yesterday's price | member|persist_yesterday | 95.8 | 94.7 | 42,745 | 13,155 | 95.4 | 21.86 | True |
| 7-day hourly mean | member|mean7 | 96.6 | 96.6 | 43,315 | 13,425 | 97.4 | 27.76 | True |
| ridge (MSE) | member|ridge | 92.3 | 96.3 | 42,210 | 13,186 | 95.7 | 20.29 | True |
| shape ridge | member|shape | 97.5 | 97.2 | 43,672 | 13,245 | 96.1 | 23.67 | True |
| PL ranking member (mu auto) | member|pl | 92.3 | 96.3 | 42,220 | 13,302 | 96.5 | 20.17 | True |
| Method 1 selected: mean7 + ridge | member|ens_mean7_ridge | 97.3 | 97.3 | 43,643 | 13,358 | 96.9 | 21.76 | True |
| SPO+ (init ridge, kappa auto) | member|spo | 95.9 | 97.4 | 43,321 | 13,353 | 96.9 | 20.28 | True |
| Scheme 1 best blend (selection) | blend|simplex_best | 97.4 | 97.3 | 43,675 | 13,449 | 97.6 | 22.92 | True |
| Scheme 2 best SPO+ config (selection) | fit|spo|ens|k1|mix | 97.3 | 97.2 | 43,633 | 13,394 | 97.2 | 21.73 | True |
| Scheme 2 SPO+ auto (any init, hold-out) | auto|spo_any_init | 95.9 | 97.4 | 43,321 | 13,353 | 96.9 | 20.28 | True |
| Scheme 3 best stacking (selection) | stack|S2_mean7_ridge_shape_pl|equal | 97.5 | 97.2 | 43,661 | 13,358 | 96.9 | 20.96 | True |
| Scheme 3 best learned-weight stacking | stack|S1_mean7_ridge_spo|learned | 95.9 | 97.4 | 43,312 | 13,353 | 96.9 | 20.27 | True |
| Scheme 4 best loss combo (selection) | fit|combo|b10|mu0|dn1 | 96.3 | 97.3 | 43,406 | 13,306 | 96.5 | 20.50 | True |
| Scheme 4 loss combo auto (hold-out) | auto|combo | 95.8 | 97.3 | 43,283 | 13,371 | 97.0 | 20.16 | True |

Paired 7-day block bootstrap of daily revenue vs Method 1 selected (mean7 + ridge):

| method | selection diff $ | CI95 $/day | sig | test diff $ | CI95 $/day | sig |
|---|---|---|---|---|---|---|
| baseline: yesterday's price | -897 | [-10.89, -3.89] | True | -204 | [-5.15, -0.94] | True |
| 7-day hourly mean | -328 | [-4.29, -1.03] | True | +66 | [0.15, 2.03] | True |
| ridge (MSE) | -1,433 | [-22.17, -3.90] | True | -173 | [-4.00, -1.84] | True |
| shape ridge | +29 | [-1.04, 1.40] | False | -113 | [-3.12, -0.98] | True |
| PL ranking member (mu auto) | -1,423 | [-21.99, -3.94] | True | -56 | [-2.98, 0.95] | False |
| Method 1 selected: mean7 + ridge | +0 | [0.00, 0.00] | False | +0 | [0.00, 0.00] | False |
| SPO+ (init ridge, kappa auto) | -322 | [-9.62, 1.23] | False | -5 | [-1.26, 0.70] | False |
| Scheme 1 best blend (selection) | +32 | [-0.05, 0.62] | False | +90 | [0.68, 2.18] | True |
| Scheme 2 best SPO+ config (selection) | -10 | [-0.49, 0.33] | False | +35 | [0.10, 1.49] | True |
| Scheme 2 SPO+ auto (any init, hold-out) | -322 | [-9.62, 1.23] | False | -5 | [-1.26, 0.70] | False |
| Scheme 3 best stacking (selection) | +18 | [-1.06, 1.22] | False | -0 | [-0.74, 0.92] | False |
| Scheme 3 best learned-weight stacking | -331 | [-9.66, 1.17] | False | -5 | [-1.26, 0.70] | False |
| Scheme 4 best loss combo (selection) | -237 | [-8.66, 1.58] | False | -52 | [-2.95, 0.32] | False |
| Scheme 4 loss combo auto (hold-out) | -360 | [-10.05, 0.84] | False | +13 | [-1.00, 1.01] | False |

## Final comparison - lossy

References: daily true-price selection $39,941, test $11,468; window oracle selection $40,067, test $11,577.

| method | variant | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | feasible |
|---|---|---|---|---|---|---|---|---|
| baseline: yesterday's price | member|persist_yesterday | 96.3 | 95.2 | 38,248 | 10,748 | 93.7 | 21.86 | True |
| 7-day hourly mean | member|mean7 | 97.0 | 95.8 | 38,526 | 11,026 | 96.1 | 27.76 | True |
| ridge (MSE) | member|ridge | 92.8 | 96.3 | 37,696 | 10,978 | 95.7 | 20.29 | True |
| shape ridge | member|shape | 97.8 | 97.0 | 38,921 | 10,983 | 95.8 | 23.67 | True |
| PL ranking member (mu auto) | member|pl | 93.0 | 96.3 | 37,759 | 10,949 | 95.5 | 20.17 | True |
| Method 1 selected: mean7 + ridge | member|ens_mean7_ridge | 97.9 | 97.0 | 38,941 | 11,021 | 96.1 | 21.76 | True |
| SPO+ (init ridge, kappa auto) | member|spo | 96.1 | 97.0 | 38,548 | 11,077 | 96.6 | 21.99 | True |
| Scheme 1 best blend (selection) | blend|simplex_best | 97.9 | 97.1 | 38,963 | 11,075 | 96.6 | 21.82 | True |
| Scheme 2 best SPO+ config (selection) | fit|spo|ens|k0.1|mix | 98.0 | 97.1 | 38,972 | 11,021 | 96.1 | 21.73 | True |
| Scheme 2 SPO+ auto (any init, hold-out) | auto|spo_any_init | 96.1 | 97.0 | 38,548 | 11,088 | 96.7 | 21.99 | True |
| Scheme 3 best stacking (selection) | stack|S2_mean7_ridge_shape_pl|equal | 97.9 | 96.9 | 38,930 | 11,028 | 96.2 | 20.96 | True |
| Scheme 3 best learned-weight stacking | stack|S3_all5|learned | 97.7 | 97.0 | 38,895 | 11,097 | 96.8 | 22.23 | True |
| Scheme 4 best loss combo (selection) | fit|combo|b3|mu0|dn1 | 96.6 | 97.1 | 38,671 | 11,087 | 96.7 | 20.77 | True |
| Scheme 4 loss combo auto (hold-out) | auto|combo | 96.1 | 97.3 | 38,615 | 11,038 | 96.3 | 20.51 | True |

Paired 7-day block bootstrap of daily revenue vs Method 1 selected (mean7 + ridge):

| method | selection diff $ | CI95 $/day | sig | test diff $ | CI95 $/day | sig |
|---|---|---|---|---|---|---|
| baseline: yesterday's price | -693 | [-9.26, -2.81] | True | -273 | [-6.76, -1.65] | True |
| 7-day hourly mean | -415 | [-4.37, -2.01] | True | +4 | [-1.17, 1.63] | False |
| ridge (MSE) | -1,244 | [-19.15, -3.19] | True | -43 | [-1.79, 0.41] | False |
| shape ridge | -20 | [-0.96, 0.83] | False | -39 | [-1.65, 0.39] | False |
| PL ranking member (mu auto) | -1,182 | [-18.49, -3.17] | True | -73 | [-2.07, -0.14] | True |
| Method 1 selected: mean7 + ridge | +0 | [0.00, 0.00] | False | +0 | [0.00, 0.00] | False |
| SPO+ (init ridge, kappa auto) | -392 | [-9.42, 0.34] | False | +56 | [-0.70, 2.41] | False |
| Scheme 1 best blend (selection) | +22 | [0.03, 0.45] | True | +54 | [0.29, 1.59] | True |
| Scheme 2 best SPO+ config (selection) | +31 | [-0.27, 0.68] | False | +0 | [0.00, 0.00] | False |
| Scheme 2 SPO+ auto (any init, hold-out) | -392 | [-9.42, 0.34] | False | +66 | [-0.16, 2.36] | False |
| Scheme 3 best stacking (selection) | -10 | [-0.96, 0.94] | False | +7 | [-0.63, 1.09] | False |
| Scheme 3 best learned-weight stacking | -46 | [-1.01, 0.35] | False | +75 | [-0.10, 2.69] | False |
| Scheme 4 best loss combo (selection) | -270 | [-7.98, 1.00] | False | +66 | [-0.16, 2.34] | False |
| Scheme 4 loss combo auto (hold-out) | -326 | [-8.99, 0.99] | False | +16 | [-1.65, 2.00] | False |

## Scheme 1 - prediction-level blend (lossless)

Best simplex weights (mean7, ridge, SPO+) by selection: (0.6, 0.1, 0.3)

| variant | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|
| blend|spo0.00 | 97.3 | 97.3 | 43,643 | 13,358 | 96.9 | 21.76 | 0.955 |
| blend|spo0.25 | 95.9 | 97.2 | 43,274 | 13,366 | 97.0 | 20.99 | 0.957 |
| blend|spo0.33 | 95.9 | 97.3 | 43,307 | 13,369 | 97.0 | 20.79 | 0.956 |
| blend|spo0.50 | 96.1 | 97.3 | 43,335 | 13,387 | 97.1 | 20.48 | 0.957 |
| blend|spo0.75 | 96.1 | 97.5 | 43,395 | 13,366 | 97.0 | 20.24 | 0.956 |
| blend|spo1.00 | 95.9 | 97.4 | 43,321 | 13,353 | 96.9 | 20.28 | 0.955 |
| blend|simplex_best | 97.4 | 97.3 | 43,675 | 13,449 | 97.6 | 22.92 | 0.952 |

## Scheme 2 - staged SPO+ (lossless)

| variant | init | kappa | e0 | best epochs | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fit|spo|ens|k1|mix | ens | 1 | mix | 8/1/1 | 97.3 | 97.2 | 43,633 | 13,394 | 97.2 | 21.73 | 0.955 |
| fit|spo|ridge|k0|mix | ridge | 0 | mix | 9/1/12 | 96.2 | 97.4 | 43,397 | 13,353 | 96.9 | 20.68 | 0.956 |
| fit|spo|ridge|k0|empty | ridge | 0 | empty | 6/1/12 | 96.2 | 97.4 | 43,396 | 13,354 | 96.9 | 20.55 | 0.956 |
| fit|spo|ridge|k0|trajectory | ridge | 0 | trajectory | 6/1/12 | 96.2 | 97.4 | 43,396 | 13,354 | 96.9 | 20.55 | 0.956 |
| fit|spo|ridge|k0|full | ridge | 0 | full | 6/1/12 | 96.0 | 97.4 | 43,349 | 13,344 | 96.8 | 20.56 | 0.955 |
| fit|spo|ridge|k0.01|mix | ridge | 0.01 | mix | 12/1/3 | 95.9 | 97.4 | 43,319 | 13,384 | 97.1 | 20.29 | 0.955 |
| fit|spo|ens|k0|mix | ens | 0 | mix | 1/2/18 | 95.8 | 97.5 | 43,314 | 13,341 | 96.8 | 21.69 | 0.956 |
| fit|spo|ens|k0.01|mix | ens | 0.01 | mix | 7/7/14 | 95.9 | 97.4 | 43,308 | 13,402 | 97.2 | 21.84 | 0.955 |
| fit|spo|ens|k0.1|mix | ens | 0.1 | mix | 1/1/0 | 95.8 | 97.2 | 43,273 | 13,358 | 96.9 | 21.69 | 0.955 |
| fit|spo|ridge|k0.1|mix | ridge | 0.1 | mix | 10/6/4 | 93.7 | 97.4 | 42,783 | 13,321 | 96.6 | 20.26 | 0.952 |
| fit|spo|ridge|k0.1|empty | ridge | 0.1 | empty | 10/9/4 | 93.7 | 97.4 | 42,778 | 13,321 | 96.6 | 20.25 | 0.951 |
| fit|spo|ridge|k0.1|trajectory | ridge | 0.1 | trajectory | 10/9/4 | 93.7 | 97.4 | 42,778 | 13,321 | 96.6 | 20.25 | 0.951 |
| fit|spo|ridge|k0.1|full | ridge | 0.1 | full | 14/6/4 | 93.7 | 97.4 | 42,772 | 13,323 | 96.7 | 20.28 | 0.951 |
| fit|spo|ridge|k1|mix | ridge | 1 | mix | 7/9/12 | 92.4 | 96.4 | 42,245 | 13,244 | 96.1 | 20.26 | 0.948 |

SPO+ chosen on the inner hold-out per fold: val_JulAug: spo|ridge|k0.01|mix, val_SepOct: spo|ridge|k0.1|mix, test_NovDec: spo|ridge|k0|mix

## Scheme 3 - decision-focused stacking (lossless)

| set | fold | learned weights (inner hold-out) | hold-out days | eval $ learned | eval $ equal |
|---|---|---|---|---|---|
| S1_mean7_ridge_spo | val_JulAug | mean7=0.0 ridge=0.0 spo=1.0 | 27 | 23,327 | 23,329 |
| S1_mean7_ridge_spo | val_SepOct | mean7=0.0 ridge=0.1 spo=0.9 | 37 | 19,985 | 19,978 |
| S1_mean7_ridge_spo | test_NovDec | mean7=0.0 ridge=0.0 spo=1.0 | 46 | 13,353 | 13,369 |
| S2_mean7_ridge_shape_pl | val_JulAug | mean7=0.2 ridge=0.7 shape=0.0 pl=0.1 | 27 | 23,360 | 23,712 |
| S2_mean7_ridge_shape_pl | val_SepOct | mean7=0.0 ridge=0.0 shape=0.4 pl=0.6 | 37 | 19,943 | 19,949 |
| S2_mean7_ridge_shape_pl | test_NovDec | mean7=0.6 ridge=0.3 shape=0.1 pl=0.0 | 46 | 13,419 | 13,358 |
| S3_all5 | val_JulAug | mean7=0.0 ridge=0.0 shape=0.0 pl=0.0 spo=1.0 | 27 | 23,327 | 23,370 |
| S3_all5 | val_SepOct | mean7=0.0 ridge=0.0 shape=0.0 pl=0.1 spo=0.9 | 37 | 19,985 | 19,966 |
| S3_all5 | test_NovDec | mean7=0.0 ridge=0.0 shape=0.0 pl=0.0 spo=1.0 | 46 | 13,353 | 13,361 |

## Scheme 4 - loss-level combination (lossless)

| variant | beta | mu | day norm | best epochs | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fit|combo|b10|mu0|dn1 | 10 | 0 | True | 17/1/6 | 96.3 | 97.3 | 43,406 | 13,306 | 96.5 | 20.50 | 0.956 |
| fit|combo|b10|mu0|dn0 | 10 | 0 | False | 10/1/4 | 96.0 | 97.4 | 43,351 | 13,350 | 96.9 | 20.25 | 0.955 |
| fit|combo|b1|mu0|dn1 | 1 | 0 | True | 16/1/18 | 96.0 | 97.4 | 43,345 | 13,357 | 96.9 | 20.21 | 0.956 |
| fit|combo|b3|mu0|dn1 | 3 | 0 | True | 8/1/3 | 96.0 | 97.3 | 43,324 | 13,399 | 97.2 | 20.22 | 0.956 |
| fit|combo|b3|mu0|dn0 | 3 | 0 | False | 16/1/6 | 95.8 | 97.4 | 43,299 | 13,325 | 96.7 | 20.15 | 0.955 |
| fit|combo|b3|mu0.3|dn0 | 3 | 0.3 | False | 22/1/10 | 95.8 | 97.4 | 43,293 | 13,359 | 96.9 | 20.21 | 0.956 |
| fit|combo|b3|mu1|dn0 | 3 | 1 | False | 20/1/10 | 95.7 | 97.4 | 43,277 | 13,339 | 96.8 | 20.15 | 0.956 |
| fit|combo|b1|mu0|dn0 | 1 | 0 | False | 29/6/8 | 95.0 | 97.5 | 43,119 | 13,373 | 97.0 | 20.25 | 0.954 |
| fit|combo|b0.3|mu0|dn1 | 0.3 | 0 | True | 20/3/22 | 95.2 | 97.2 | 43,093 | 13,328 | 96.7 | 20.33 | 0.956 |
| fit|combo|b1|mu0.3|dn0 | 1 | 0.3 | False | 12/6/8 | 94.7 | 97.6 | 43,057 | 13,375 | 97.0 | 20.24 | 0.953 |
| fit|combo|b1|mu1|dn0 | 1 | 1 | False | 14/2/8 | 94.8 | 97.3 | 43,041 | 13,371 | 97.0 | 20.17 | 0.954 |
| fit|combo|b0.1|mu0|dn1 | 0.1 | 0 | True | 12/7/16 | 94.2 | 97.2 | 42,874 | 13,294 | 96.4 | 20.36 | 0.954 |
| fit|combo|b0|mu0|dn1 | 0 | 0 | True | 11/16/17 | 93.9 | 97.1 | 42,784 | 13,263 | 96.2 | 20.37 | 0.953 |
| fit|combo|b0.3|mu0.3|dn0 | 0.3 | 0.3 | False | 14/23/16 | 93.5 | 97.3 | 42,726 | 13,364 | 96.9 | 20.21 | 0.952 |
| fit|combo|b0.3|mu1|dn0 | 0.3 | 1 | False | 6/3/24 | 93.5 | 97.2 | 42,705 | 13,371 | 97.0 | 20.23 | 0.951 |
| fit|combo|b0.3|mu0|dn0 | 0.3 | 0 | False | 17/16/15 | 93.4 | 97.3 | 42,697 | 13,378 | 97.1 | 20.24 | 0.952 |
| fit|combo|b0.1|mu0|dn0 | 0.1 | 0 | False | 10/2/7 | 92.5 | 96.3 | 42,286 | 13,332 | 96.7 | 20.25 | 0.950 |
| fit|combo|b0|mu0|dn0 | 0 | 0 | False | 1/15/1 | 92.0 | 96.3 | 42,143 | 13,209 | 95.8 | 20.30 | 0.946 |

PL member (MSE + mu PL) (lossless):

| variant | mu | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|---|
| fit|pl|mu0.3 | 0.3 | 92.3 | 96.3 | 42,220 | 13,186 | 95.7 | 20.17 | 0.949 |
| fit|pl|mu1 | 1 | 92.3 | 96.3 | 42,220 | 13,186 | 95.7 | 20.18 | 0.949 |
| fit|pl|mu3 | 3 | 93.1 | 96.3 | 42,413 | 13,302 | 96.5 | 20.18 | 0.950 |

## Scheme 1 - prediction-level blend (lossy)

Best simplex weights (mean7, ridge, SPO+) by selection: (0.5, 0.4, 0.1)

| variant | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|
| blend|spo0.00 | 97.9 | 97.0 | 38,941 | 11,021 | 96.1 | 21.76 | 0.955 |
| blend|spo0.25 | 96.4 | 97.0 | 38,610 | 11,080 | 96.6 | 21.09 | 0.956 |
| blend|spo0.33 | 96.4 | 97.0 | 38,623 | 11,074 | 96.6 | 20.97 | 0.956 |
| blend|spo0.50 | 96.6 | 96.9 | 38,636 | 11,096 | 96.8 | 20.91 | 0.956 |
| blend|spo0.75 | 96.5 | 97.1 | 38,645 | 11,092 | 96.7 | 21.23 | 0.955 |
| blend|spo1.00 | 96.1 | 97.0 | 38,548 | 11,077 | 96.6 | 21.99 | 0.954 |
| blend|simplex_best | 97.9 | 97.1 | 38,963 | 11,075 | 96.6 | 21.82 | 0.955 |

## Scheme 2 - staged SPO+ (lossy)

| variant | init | kappa | e0 | best epochs | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fit|spo|ens|k0.1|mix | ens | 0.1 | mix | 3/9/0 | 98.0 | 97.1 | 38,972 | 11,021 | 96.1 | 21.73 | 0.955 |
| fit|spo|ens|k1|mix | ens | 1 | mix | 4/2/1 | 97.9 | 97.1 | 38,954 | 11,069 | 96.5 | 21.75 | 0.955 |
| fit|spo|ens|k0|mix | ens | 0 | mix | 1/3/13 | 96.4 | 97.2 | 38,647 | 11,088 | 96.7 | 22.05 | 0.956 |
| fit|spo|ens|k0.01|mix | ens | 0.01 | mix | 1/3/5 | 96.3 | 97.2 | 38,640 | 11,126 | 97.0 | 21.92 | 0.956 |
| fit|spo|ridge|k0|empty | ridge | 0 | empty | 3/1/17 | 96.1 | 97.2 | 38,580 | 11,112 | 96.9 | 21.93 | 0.955 |
| fit|spo|ridge|k0|trajectory | ridge | 0 | trajectory | 3/1/17 | 96.1 | 97.2 | 38,580 | 11,112 | 96.9 | 21.93 | 0.955 |
| fit|spo|ridge|k0|mix | ridge | 0 | mix | 3/1/16 | 96.1 | 97.1 | 38,558 | 11,077 | 96.6 | 21.96 | 0.954 |
| fit|spo|ridge|k0|full | ridge | 0 | full | 3/1/17 | 96.1 | 97.0 | 38,547 | 11,059 | 96.4 | 22.09 | 0.954 |
| fit|spo|ridge|k0.01|mix | ridge | 0.01 | mix | 3/1/4 | 95.9 | 97.0 | 38,503 | 11,091 | 96.7 | 20.82 | 0.954 |
| fit|spo|ridge|k0.1|mix | ridge | 0.1 | mix | 2/7/4 | 94.4 | 97.0 | 38,177 | 11,063 | 96.5 | 20.33 | 0.952 |
| fit|spo|ridge|k0.1|full | ridge | 0.1 | full | 2/3/4 | 94.4 | 96.8 | 38,137 | 11,053 | 96.4 | 20.34 | 0.951 |
| fit|spo|ridge|k0.1|empty | ridge | 0.1 | empty | 1/6/16 | 93.9 | 97.2 | 38,109 | 11,087 | 96.7 | 20.29 | 0.952 |
| fit|spo|ridge|k0.1|trajectory | ridge | 0.1 | trajectory | 1/6/16 | 93.9 | 97.2 | 38,109 | 11,087 | 96.7 | 20.29 | 0.952 |
| fit|spo|ridge|k1|mix | ridge | 1 | mix | 9/0/4 | 92.8 | 96.3 | 37,701 | 10,985 | 95.8 | 20.27 | 0.947 |

SPO+ chosen on the inner hold-out per fold: val_JulAug: spo|ridge|k0|mix, val_SepOct: spo|ridge|k0.1|mix, test_NovDec: spo|ridge|k0|mix

## Scheme 3 - decision-focused stacking (lossy)

| set | fold | learned weights (inner hold-out) | hold-out days | eval $ learned | eval $ equal |
|---|---|---|---|---|---|
| S1_mean7_ridge_spo | val_JulAug | mean7=0.8 ridge=0.0 spo=0.2 | 27 | 21,270 | 21,003 |
| S1_mean7_ridge_spo | val_SepOct | mean7=0.0 ridge=0.0 spo=1.0 | 37 | 17,624 | 17,621 |
| S2_mean7_ridge_shape_pl | val_SepOct | mean7=0.0 ridge=0.0 shape=0.3 pl=0.7 | 37 | 17,607 | 17,607 |
| S1_mean7_ridge_spo | test_NovDec | mean7=0.2 ridge=0.2 spo=0.6 | 46 | 11,097 | 11,074 |
| S2_mean7_ridge_shape_pl | val_JulAug | mean7=0.2 ridge=0.2 shape=0.0 pl=0.6 | 27 | 20,961 | 21,324 |
| S2_mean7_ridge_shape_pl | test_NovDec | mean7=0.5 ridge=0.1 shape=0.3 pl=0.1 | 46 | 11,077 | 11,028 |
| S3_all5 | val_SepOct | mean7=0.0 ridge=0.0 shape=0.1 pl=0.0 spo=0.9 | 37 | 17,624 | 17,621 |
| S3_all5 | val_JulAug | mean7=0.8 ridge=0.0 shape=0.0 pl=0.0 spo=0.2 | 27 | 21,270 | 21,016 |
| S3_all5 | test_NovDec | mean7=0.2 ridge=0.2 shape=0.0 pl=0.0 spo=0.6 | 46 | 11,097 | 11,062 |

## Scheme 4 - loss-level combination (lossy)

| variant | beta | mu | day norm | best epochs | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fit|combo|b3|mu0|dn1 | 3 | 0 | True | 25/2/3 | 96.6 | 97.1 | 38,671 | 11,087 | 96.7 | 20.77 | 0.954 |
| fit|combo|b3|mu0.3|dn0 | 3 | 0.3 | False | 15/1/9 | 96.2 | 97.1 | 38,580 | 11,073 | 96.6 | 20.29 | 0.954 |
| fit|combo|b3|mu0|dn0 | 3 | 0 | False | 23/1/11 | 96.2 | 97.1 | 38,576 | 11,044 | 96.3 | 20.35 | 0.954 |
| fit|combo|b3|mu1|dn0 | 3 | 1 | False | 18/1/9 | 96.1 | 97.1 | 38,565 | 11,055 | 96.4 | 20.43 | 0.954 |
| fit|combo|b1|mu0|dn1 | 1 | 0 | True | 11/3/8 | 96.0 | 97.1 | 38,547 | 11,074 | 96.6 | 20.40 | 0.955 |
| fit|combo|b10|mu0|dn1 | 10 | 0 | True | 3/1/6 | 95.9 | 97.1 | 38,517 | 11,012 | 96.0 | 20.30 | 0.954 |
| fit|combo|b10|mu0|dn0 | 10 | 0 | False | 3/1/11 | 95.9 | 97.1 | 38,514 | 11,038 | 96.3 | 20.43 | 0.954 |
| fit|combo|b1|mu0.3|dn0 | 1 | 0.3 | False | 24/8/12 | 95.1 | 97.3 | 38,393 | 11,067 | 96.5 | 20.28 | 0.954 |
| fit|combo|b1|mu0|dn0 | 1 | 0 | False | 18/7/5 | 94.9 | 97.1 | 38,309 | 11,105 | 96.8 | 20.40 | 0.952 |
| fit|combo|b0.3|mu0|dn1 | 0.3 | 0 | True | 11/3/11 | 94.7 | 97.0 | 38,258 | 11,073 | 96.6 | 20.30 | 0.954 |
| fit|combo|b0.1|mu0|dn1 | 0.1 | 0 | True | 15/6/16 | 94.4 | 97.0 | 38,194 | 11,057 | 96.4 | 20.38 | 0.954 |
| fit|combo|b0.3|mu0|dn0 | 0.3 | 0 | False | 31/10/24 | 94.0 | 97.3 | 38,144 | 11,130 | 97.1 | 20.28 | 0.952 |
| fit|combo|b1|mu1|dn0 | 1 | 1 | False | 6/5/8 | 94.0 | 97.2 | 38,122 | 11,067 | 96.5 | 20.29 | 0.950 |
| fit|combo|b0.3|mu0.3|dn0 | 0.3 | 0.3 | False | 31/25/17 | 94.0 | 97.1 | 38,113 | 11,067 | 96.5 | 20.26 | 0.952 |
| fit|combo|b0|mu0|dn1 | 0 | 0 | True | 6/6/17 | 93.9 | 96.9 | 38,053 | 10,995 | 95.9 | 20.29 | 0.952 |
| fit|combo|b0.3|mu1|dn0 | 0.3 | 1 | False | 2/0/11 | 93.6 | 96.3 | 37,888 | 11,001 | 95.9 | 20.16 | 0.950 |
| fit|combo|b0.1|mu0|dn0 | 0.1 | 0 | False | 1/13/11 | 92.7 | 96.6 | 37,738 | 11,043 | 96.3 | 20.30 | 0.947 |
| fit|combo|b0|mu0|dn0 | 0 | 0 | False | 1/15/1 | 92.5 | 95.8 | 37,550 | 10,982 | 95.8 | 20.30 | 0.946 |

PL member (MSE + mu PL) (lossy):

| variant | mu | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel RMSE | sel Spearman |
|---|---|---|---|---|---|---|---|---|
| fit|pl|mu0.3 | 0.3 | 93.0 | 96.3 | 37,759 | 10,949 | 95.5 | 20.17 | 0.949 |
| fit|pl|mu1 | 1 | 93.0 | 96.3 | 37,739 | 10,978 | 95.7 | 20.18 | 0.949 |
| fit|pl|mu3 | 3 | 93.4 | 96.3 | 37,835 | 10,978 | 95.7 | 20.18 | 0.950 |

## Files

training_logs/*.json (per fit: config, loss normalizers, per-epoch objective / train losses / train RMSE / hold-out regret / hold-out RMSE, best epoch, oracle calls), exp*_*.csv, final_comparison.csv, bootstrap_vs_method1.csv, auto_choices.json, references.json, figures *.png.

