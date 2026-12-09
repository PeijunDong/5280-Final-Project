# Scheme 1 follow-up: finer blend-weight grids

SPO+ member per fold (inner hold-out): {'lossless|val_JulAug': 'spo|ridge|k0.01|mix', 'lossy|val_JulAug': 'spo|ridge|k0|mix', 'lossless|val_SepOct': 'spo|ridge|k0.1|mix', 'lossy|val_SepOct': 'spo|ridge|k0.1|mix', 'lossless|test_NovDec': 'spo|ridge|k0|mix', 'lossy|test_NovDec': 'spo|ridge|k0|mix'}

Consistency with run1 step-0.1 grid: {'points': 396, 'max_abs_diff': 0.049967823950282764, 'mean_abs_diff': 0.025796093936591977}

Method 1 (mean7 + ridge) for reference: lossless selection $43,643 / test $13,358, lossy selection $38,941 / test $11,021

| grid | battery | rule | weights | Jul-Aug % | Sep-Oct % | selection $ | test $ | test % | sel vs M1 $ | test vs M1 $ | test CI $/day | test rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1_m7_ridge_spo_step0.05 | lossless | point | mean7=0.60 ridge=0.05 spo=0.35 | 97.41 | 97.34 | 43,676 | 13,443 | 97.53 | +33 | +85 | [0.44, 2.18] | 28/231 |
| G1_m7_ridge_spo_step0.05 | lossless | smoothed | mean7=0.65 ridge=0.00 spo=0.35 | 97.40 | 97.27 | 43,658 | 13,447 | 97.55 | +15 | +88 | [0.67, 2.21] | 23/231 |
| G1_m7_ridge_spo_step0.05 | lossless | hindsight test max (not usable) | mean7=0.80 ridge=0.10 spo=0.10 |  |  | 43,571 | 13,479 | 97.79 |  | +121 |  |  |
| G1_m7_ridge_spo_step0.05 | lossless | spearman(selection, test) over grid | 0.713 |  |  |  |  |  |  |  |  |  |
| G1_m7_ridge_spo_step0.05 | lossy | point | mean7=0.50 ridge=0.40 spo=0.10 | 97.89 | 97.14 | 38,963 | 11,075 | 96.58 | +22 | +54 | [0.29, 1.59] | 132/231 |
| G1_m7_ridge_spo_step0.05 | lossy | smoothed | mean7=0.60 ridge=0.40 spo=0.00 | 97.97 | 96.95 | 38,947 | 11,068 | 96.52 | +6 | +47 | [0.24, 1.64] | 157/231 |
| G1_m7_ridge_spo_step0.05 | lossy | hindsight test max (not usable) | mean7=0.50 ridge=0.05 spo=0.45 |  |  | 38,637 | 11,166 | 97.37 |  | +145 |  |  |
| G1_m7_ridge_spo_step0.05 | lossy | spearman(selection, test) over grid | 0.553 |  |  |  |  |  |  |  |  |  |
| G2_m7_ridge_spo_step0.02 | lossless | point | mean7=0.60 ridge=0.02 spo=0.38 | 97.43 | 97.34 | 43,681 | 13,441 | 97.51 | +38 | +83 | [0.41, 2.18] | 162/1326 |
| G2_m7_ridge_spo_step0.02 | lossless | smoothed | mean7=0.62 ridge=0.00 spo=0.38 | 97.39 | 97.30 | 43,661 | 13,441 | 97.51 | +18 | +83 | [0.47, 2.15] | 160/1326 |
| G2_m7_ridge_spo_step0.02 | lossless | hindsight test max (not usable) | mean7=0.84 ridge=0.04 spo=0.12 |  |  | 43,453 | 13,484 | 97.82 |  | +126 |  |  |
| G2_m7_ridge_spo_step0.02 | lossless | spearman(selection, test) over grid | 0.710 |  |  |  |  |  |  |  |  |  |
| G2_m7_ridge_spo_step0.02 | lossy | point | mean7=0.54 ridge=0.00 spo=0.46 | 98.07 | 96.98 | 38,974 | 11,153 | 97.25 | +33 | +131 | [1.28, 2.89] | 27/1326 |
| G2_m7_ridge_spo_step0.02 | lossy | smoothed | mean7=0.56 ridge=0.44 spo=0.00 | 97.91 | 97.04 | 38,949 | 11,050 | 96.36 | +8 | +28 | [0.01, 1.33] | 1117/1326 |
| G2_m7_ridge_spo_step0.02 | lossy | hindsight test max (not usable) | mean7=0.50 ridge=0.12 spo=0.38 |  |  | 38,629 | 11,168 | 97.39 |  | +147 |  |  |
| G2_m7_ridge_spo_step0.02 | lossy | spearman(selection, test) over grid | 0.554 |  |  |  |  |  |  |  |  |  |
| G3_m7_ridge_shape_spo_step0.05 | lossless | point | mean7=0.15 ridge=0.05 shape=0.40 spo=0.40 | 97.59 | 97.50 | 43,752 | 13,368 | 96.98 | +109 | +10 | [-0.88, 0.92] | 631/1771 |
| G3_m7_ridge_shape_spo_step0.05 | lossless | smoothed | mean7=0.10 ridge=0.00 shape=0.55 spo=0.35 | 97.62 | 97.41 | 43,743 | 13,357 | 96.90 | +100 | -1 | [-1.04, 0.69] | 811/1771 |
| G3_m7_ridge_shape_spo_step0.05 | lossless | hindsight test max (not usable) | mean7=0.80 ridge=0.05 shape=0.05 spo=0.10 |  |  | 43,565 | 13,480 | 97.79 |  | +121 |  |  |
| G3_m7_ridge_shape_spo_step0.05 | lossless | spearman(selection, test) over grid | 0.148 |  |  |  |  |  |  |  |  |  |
| G3_m7_ridge_shape_spo_step0.05 | lossy | point | mean7=0.15 ridge=0.05 shape=0.45 spo=0.35 | 98.07 | 97.18 | 39,008 | 11,089 | 96.70 | +67 | +68 | [-0.16, 2.31] | 503/1771 |
| G3_m7_ridge_shape_spo_step0.05 | lossy | smoothed | mean7=0.15 ridge=0.00 shape=0.50 spo=0.35 | 97.97 | 97.18 | 38,988 | 11,089 | 96.70 | +47 | +68 | [-0.16, 2.32] | 492/1771 |
| G3_m7_ridge_shape_spo_step0.05 | lossy | hindsight test max (not usable) | mean7=0.50 ridge=0.00 shape=0.05 spo=0.45 |  |  | 38,965 | 11,166 | 97.37 |  | +145 |  |  |
| G3_m7_ridge_shape_spo_step0.05 | lossy | spearman(selection, test) over grid | 0.253 |  |  |  |  |  |  |  |  |  |
