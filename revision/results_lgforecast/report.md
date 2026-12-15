# LG-ACO with four levels of traffic information

Runs: 1080; instances per method: 90. Statistics as in Table VII (seed-averaged, paired over instances, bootstrap 95 % interval, Wilcoxon, unadjusted).

## Mean realised cost (GBP) and vehicles

| Method | n = 20 | n = 50 | n = 100 | vehicles n = 100 (LDV / MDV) | late routes (all) |
|---|---|---|---|---|---|
| LG-ACO (static) | 237.8 | 434.3 | 774.5 | 0.6 / 5.4 | 0.00 (mean per instance 0.000) |
| LG-ACO (profile) | 237.0 | 435.0 | 774.1 | 0.6 / 5.4 | 0.00 (mean per instance 0.000) |
| LG-ACO | 237.8 | 435.3 | 775.0 | 0.6 / 5.4 | 0.33 (mean per instance 0.004) |
| LG-ACO (oracle) | 236.5 | 435.1 | 773.5 | 0.6 / 5.4 | 0.33 (mean per instance 0.004) |

## Paired differences in realised cost (%), first vs second; TD-ACO counterpart for comparison

| Comparison | n = 20 | n = 50 | n = 100 | All | TD-ACO counterpart (All) |
|---|---|---|---|---|---|
| TCFMu forecast vs static speeds | -0.0 [-0.4, +0.3] p=0.831 (14/1/15) | +0.2 [-0.1, +0.6] p=0.205 (12/0/18) | +0.1 [-0.3, +0.4] p=0.935 (18/0/12) | +0.1 [-0.1, +0.3] p=0.720 (44/1/45) | -0.4 [-0.7, +0.0] p=0.062 |
| TCFMu forecast vs historical profile | +0.3 [-0.0, +0.7] p=0.104 (10/2/18) | +0.1 [-0.3, +0.4] p=0.685 (13/0/17) | +0.1 [-0.1, +0.4] p=0.440 (15/0/15) | +0.2 [-0.0, +0.3] p=0.134 (38/2/50) | -0.3 [-0.7, +0.1] p=0.145 |
| realised speeds vs TCFMu forecast | -0.5 [-1.3, +0.1] p=0.084 (21/0/9) | -0.0 [-0.4, +0.4] p=0.952 (14/0/16) | -0.2 [-0.5, +0.1] p=0.339 (19/0/11) | -0.2 [-0.5, +0.0] p=0.106 (54/0/36) | -0.1 [-0.4, +0.3] p=0.877 |

## Paired differences per outcome, pooled over sizes (%)

| Comparison | cost | km | hours | fuel | nveh | delay_h | slow_share | kmh |
|---|---|---|---|---|---|---|---|---|
| TCFMu forecast vs static speeds | +0.1 [-0.1, +0.3] p=0.720 | +0.0 [-0.4, +0.5] p=0.681 | +0.0 [-0.3, +0.4] p=0.920 | +0.1 [-0.3, +0.5] p=0.754 | +0.0 [+0.0, +0.0] p=n/a | -0.2 [-1.4, +1.1] p=0.730 | -0.2 [-2.3, +1.9] p=0.188 | -0.0 [-0.2, +0.2] p=0.290 |
| TCFMu forecast vs historical profile | +0.2 [-0.0, +0.3] p=0.134 | +0.0 [-0.4, +0.4] p=0.861 | +0.2 [-0.1, +0.5] p=0.093 | +0.3 [-0.1, +0.7] p=0.155 | -0.1 [-0.3, +0.0] p=n/a | +1.0 [+0.1, +1.9] p=0.035 | +1.2 [-0.6, +3.3] p=0.597 | -0.3 [-0.5, -0.1] p=<0.001 |
| realised speeds vs TCFMu forecast | -0.2 [-0.5, +0.0] p=0.106 | +0.1 [-0.4, +0.6] p=0.424 | -0.4 [-0.8, -0.0] p=0.020 | -0.1 [-0.5, +0.3] p=0.534 | -0.4 [-1.1, +0.0] p=n/a | -6.2 [-8.1, -4.6] p=<0.001 | -7.2 [-10.0, -4.4] p=<0.001 | +0.7 [+0.4, +0.9] p=<0.001 |

## Realised minus planned cost (% of planned cost), mean over instances

| Method | n = 20 | n = 50 | n = 100 | All |
|---|---|---|---|---|
| LG-ACO (static) | -2.73 | -2.88 | -2.44 | -2.69 |
| LG-ACO (profile) | -2.32 | -2.50 | -2.01 | -2.28 |
| LG-ACO | -1.05 | -1.36 | -0.99 | -1.13 |
| LG-ACO (oracle) | +0.02 | -0.03 | -0.04 | -0.02 |
