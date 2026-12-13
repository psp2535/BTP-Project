# Validation pilot report: stronger-baseline experiment (E1)

Generated from `results_strongbl/` (pilot outputs). Frozen configuration written 2026-12-09 12:44:33.

All numbers come from the **21 validation instances** (development days Feb 2–4, cross-fitted TCFMu forecasts, `cache/val_pool.pkl`). Planning cost = exact time-dependent, load-dependent objective (`strongbl.tdeval`, identical to the colony's planning cost). 'Realized (dev-day)' = execution under the realized speeds of the development day by the paper's executor; it is **descriptive only and was not used for any selection**.

## 1. Frozen settings and selection rationale

| Setting | Frozen value | Rule (fixed in advance) | Evidence on validation |
|---|---|---|---|
| TD-LS neighbourhood K | 10 | K = 10 unless K = 20 changes the mean LS cost by ≥ 0.1 % | mean change K=10→20: +0.0272 % |
| TD-LS operators (order) | two_opt, or_opt, relocate, swap, two_opt_star, reassign, merge, split, eliminate | design document | — |
| PyVRP time aggregation | mean8 | lowest mean (PyVRP + TD-LS planning cost) / (greedy planning cost) among aggregations with all 21 plans feasible | slot0: 0.7247 (21/21 feasible); mean17: 0.7264 (21/21 feasible); mean8: 0.7243 (21/21 feasible) |
| PyVRP starting margin | 0.0 | smallest margin with ≥ 95 % TD-feasible plans at first solve | slot0: {'0.0': 0.952, '0.025': 1.0, '0.05': 1.0, '0.075': 1.0, '0.1': 1.0}; mean17: {'0.0': 1.0, '0.025': 1.0, '0.05': 1.0, '0.075': 1.0, '0.1': 1.0}; mean8: {'0.0': 0.952, '0.025': 1.0, '0.05': 1.0, '0.075': 1.0, '0.1': 1.0} |
| Margin escalation | [0.0, 0.025, 0.05, 0.075, 0.1] | on a TD-infeasible plan the next margin is tried | — |
| PyVRP iterations (budget-matched) | {'20': 900, '50': 1300, '100': 2800} | median wall-clock of LG-ACO + TD-LS per size / median PyVRP s per iteration, rounded to 100 | target s {'20': 1.97, '50': 6.9, '100': 19.73}; ms/iteration {'20': 2.096, '50': 5.501, '100': 7.162} |
| PyVRP long reference (R5) | {'20': 9000, '50': 13000, '100': 28000} | 10 × budget-matched | — |
| PyVRP solver parameters | package defaults (0.14.1) | not tuned | — |
| Optional arm O2 (LS in every colony iteration) | not run | run only if median TD-LS call at n = 100 < 0.3 s | median 1.41 s |
| Colony seeds / PyVRP seeds | [0, 1, 2] / [0, 1, 2] | design | — |
| LG-ACO strength κ, network | 0.5, `cache/policy_gnn_s0.pt` | unchanged from the paper | sha256 d2b413288a143ed5… |

## 2. Results on all 21 validation instances (planning cost, GBP; mean over seeds; before → after TD-LS)

| Instance | n | Greedy NN | TD-ACO | TD-ACO-CA | LG-ACO | PyVRP |
|---|---|---|---|---|---|---|
| d0_evening_n100_D4_s200 | 100 | 1128.30 → **818.82** | 964.74 → **825.81** | 869.78 → **793.37** | 797.06 → **775.14** | 774.00 → **768.61** |
| d0_evening_n20_D4_s200 | 20 | 308.54 → **286.20** | 266.58 → **263.15** | 265.65 → **264.32** | 266.99 → **266.62** | 262.74 → **260.79** |
| d0_evening_n50_D4_s200 | 50 | 677.60 → **468.62** | 523.30 → **471.68** | 478.61 → **457.27** | 477.18 → **458.61** | 459.04 → **456.69** |
| d1_evening_n100_D4_s200 | 100 | 1143.97 → **849.62** | 1005.68 → **892.51** | 884.37 → **831.73** | 811.30 → **791.88** | 817.01 → **810.20** |
| d1_evening_n20_D4_s200 | 20 | 307.66 → **251.09** | 233.03 → **230.33** | 231.58 → **230.51** | 232.81 → **230.97** | 230.16 → **230.14** |
| d1_evening_n50_D4_s200 | 50 | 658.64 → **523.94** | 535.96 → **479.62** | 483.42 → **465.15** | 483.11 → **462.06** | 459.52 → **455.49** |
| d1_midday_n100_D4_s200 | 100 | 1169.12 → **895.51** | 1033.18 → **848.88** | 918.67 → **832.66** | 848.44 → **816.82** | 815.13 → **810.19** |
| d1_midday_n20_D4_s200 | 20 | 328.28 → **266.71** | 265.58 → **260.34** | 260.58 → **260.12** | 262.56 → **261.74** | 260.73 → **259.23** |
| d1_midday_n50_D4_s200 | 50 | 591.74 → **480.89** | 484.88 → **460.09** | 464.31 → **439.94** | 442.60 → **434.35** | 430.29 → **428.40** |
| d1_morning_n100_D4_s200 | 100 | 1021.76 → **827.58** | 889.41 → **781.09** | 835.11 → **775.13** | 763.82 → **738.95** | 744.95 → **735.02** |
| d1_morning_n20_D4_s200 | 20 | 317.82 → **303.87** | 260.88 → **254.14** | 253.31 → **253.20** | 258.08 → **257.21** | 254.95 → **254.26** |
| d1_morning_n50_D4_s200 | 50 | 590.57 → **453.29** | 508.21 → **474.03** | 467.68 → **446.75** | 469.07 → **450.70** | 444.23 → **436.86** |
| d2_evening_n100_D4_s200 | 100 | 1041.00 → **816.60** | 952.64 → **792.36** | 858.57 → **798.36** | 796.81 → **772.13** | 759.40 → **754.09** |
| d2_evening_n20_D4_s200 | 20 | 306.91 → **223.33** | 226.28 → **223.48** | 227.45 → **222.52** | 227.87 → **223.13** | 223.14 → **221.43** |
| d2_evening_n50_D4_s200 | 50 | 689.42 → **464.91** | 499.96 → **460.54** | 470.30 → **447.75** | 460.66 → **448.07** | 452.19 → **450.26** |
| d2_midday_n100_D4_s200 | 100 | 1107.79 → **794.51** | 971.98 → **795.39** | 850.26 → **778.44** | 805.52 → **771.19** | 775.01 → **768.33** |
| d2_midday_n20_D4_s200 | 20 | 306.27 → **258.26** | 269.42 → **259.44** | 260.91 → **259.08** | 265.68 → **264.64** | 260.98 → **258.83** |
| d2_midday_n50_D4_s200 | 50 | 658.15 → **474.61** | 523.14 → **475.35** | 494.33 → **465.36** | 465.42 → **446.06** | 448.21 → **443.35** |
| d2_morning_n100_D4_s200 | 100 | 1086.46 → **803.80** | 1014.27 → **813.20** | 894.01 → **815.63** | 813.20 → **775.99** | 788.40 → **781.29** |
| d2_morning_n20_D4_s200 | 20 | 317.05 → **226.57** | 231.36 → **224.57** | 230.70 → **226.19** | 222.47 → **219.81** | 220.78 → **220.14** |
| d2_morning_n50_D4_s200 | 50 | 674.52 → **500.93** | 520.40 → **459.72** | 481.00 → **462.08** | 457.20 → **447.63** | 459.04 → **454.00** |

Lowest mean planning cost after TD-LS (instances): PyVRP: 14, LG-ACO: 4, TD-ACO-CA: 2, Greedy NN: 1

## 3–4. All arms before and after TD-LS, by size (means over instances of seed means)

Planning cost and the outcomes of the plan under the forecast; fuel and CO₂ are CMEM **estimates**. Realized (dev-day) is descriptive.

**n = 20**

| Arm | Stage | Planning cost | Distance km | Duration h | Fuel L (est.) | CO₂ kg (est.) | Vehicles | Light | Medium | Depots used | Realized cost (dev-day) | Late routes (dev-day, total) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | before | 313.22 | 263.3 | 12.42 | 64.2 | 172.5 | 3.00 | 3.00 | 0.00 | 3.00 | 316.12 | 0 |
| Greedy NN | after | 259.43 | 199.5 | 9.87 | 54.5 | 146.6 | 2.14 | 1.29 | 0.86 | 2.14 | 261.42 | 0 |
| TD-ACO | before | 250.45 | 187.8 | 9.41 | 53.1 | 142.8 | 2.00 | 1.00 | 1.00 | 1.86 | 251.84 | 2 |
| TD-ACO | after | 245.06 | 181.3 | 9.09 | 51.1 | 137.3 | 2.00 | 1.00 | 1.00 | 1.86 | 246.52 | 0 |
| TD-ACO-CA | before | 247.17 | 183.6 | 9.21 | 51.9 | 139.5 | 2.00 | 1.00 | 1.00 | 1.95 | 248.53 | 1 |
| TD-ACO-CA | after | 245.14 | 180.8 | 9.09 | 51.1 | 137.5 | 2.00 | 1.00 | 1.00 | 1.95 | 246.67 | 0 |
| LG-ACO | before | 248.07 | 180.3 | 9.20 | 52.6 | 141.5 | 2.00 | 1.00 | 1.00 | 1.95 | 249.56 | 3 |
| LG-ACO | after | 246.30 | 179.5 | 9.12 | 51.8 | 139.2 | 2.00 | 1.00 | 1.00 | 1.95 | 247.97 | 5 |
| PyVRP | before | 244.78 | 177.6 | 9.04 | 51.1 | 137.6 | 2.00 | 1.00 | 1.00 | 1.86 | 245.68 | 0 |
| PyVRP | after | 243.55 | 177.5 | 9.00 | 50.5 | 135.8 | 2.00 | 1.00 | 1.00 | 1.86 | 244.60 | 0 |

**n = 50**

| Arm | Stage | Planning cost | Distance km | Duration h | Fuel L (est.) | CO₂ kg (est.) | Vehicles | Light | Medium | Depots used | Realized cost (dev-day) | Late routes (dev-day, total) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | before | 648.66 | 501.2 | 24.64 | 131.5 | 353.7 | 5.71 | 4.00 | 1.71 | 4.00 | 653.97 | 1 |
| Greedy NN | after | 481.03 | 347.5 | 18.50 | 103.4 | 278.1 | 3.43 | 0.86 | 2.57 | 3.14 | 484.33 | 1 |
| TD-ACO | before | 513.69 | 384.4 | 20.03 | 109.0 | 293.0 | 4.05 | 2.19 | 1.86 | 3.19 | 517.43 | 2 |
| TD-ACO | after | 468.72 | 332.1 | 17.88 | 96.2 | 258.7 | 3.62 | 1.33 | 2.29 | 3.05 | 472.53 | 0 |
| TD-ACO-CA | before | 477.09 | 350.9 | 18.67 | 105.2 | 282.9 | 3.10 | 0.19 | 2.90 | 3.00 | 481.39 | 3 |
| TD-ACO-CA | after | 454.90 | 322.5 | 17.38 | 96.7 | 260.0 | 3.10 | 0.19 | 2.90 | 3.00 | 459.45 | 0 |
| LG-ACO | before | 465.03 | 334.0 | 17.99 | 102.0 | 274.4 | 3.00 | 0.00 | 3.00 | 3.00 | 468.58 | 0 |
| LG-ACO | after | 449.64 | 315.9 | 17.17 | 95.7 | 257.3 | 3.00 | 0.00 | 3.00 | 3.00 | 453.93 | 0 |
| PyVRP | before | 450.36 | 310.4 | 17.00 | 95.6 | 257.0 | 3.10 | 0.19 | 2.90 | 3.05 | 453.73 | 0 |
| PyVRP | after | 446.43 | 309.4 | 16.91 | 93.3 | 250.9 | 3.10 | 0.19 | 2.90 | 3.05 | 450.68 | 0 |

**n = 100**

| Arm | Stage | Planning cost | Distance km | Duration h | Fuel L (est.) | CO₂ kg (est.) | Vehicles | Light | Medium | Depots used | Realized cost (dev-day) | Late routes (dev-day, total) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | before | 1099.77 | 779.1 | 39.81 | 206.0 | 554.1 | 10.71 | 8.00 | 2.71 | 4.00 | 1106.12 | 1 |
| Greedy NN | after | 829.49 | 524.5 | 29.79 | 158.2 | 425.5 | 6.43 | 0.71 | 5.71 | 4.00 | 835.23 | 0 |
| TD-ACO | before | 975.99 | 685.2 | 36.57 | 192.3 | 517.2 | 8.57 | 5.29 | 3.29 | 3.86 | 981.28 | 3 |
| TD-ACO | after | 821.32 | 515.2 | 29.60 | 154.8 | 416.3 | 6.57 | 1.29 | 5.29 | 3.90 | 826.22 | 0 |
| TD-ACO-CA | before | 872.97 | 593.3 | 32.98 | 178.2 | 479.1 | 6.24 | 0.62 | 5.62 | 3.86 | 879.37 | 0 |
| TD-ACO-CA | after | 803.62 | 502.7 | 29.08 | 151.5 | 407.3 | 6.19 | 0.52 | 5.67 | 3.86 | 808.75 | 0 |
| LG-ACO | before | 805.17 | 499.1 | 29.08 | 153.4 | 412.5 | 6.14 | 0.43 | 5.71 | 3.90 | 809.66 | 0 |
| LG-ACO | after | 777.44 | 467.0 | 27.57 | 142.1 | 382.1 | 6.14 | 0.43 | 5.71 | 3.90 | 782.48 | 0 |
| PyVRP | before | 781.99 | 461.5 | 27.55 | 142.3 | 382.6 | 6.33 | 0.81 | 5.52 | 4.00 | 785.92 | 0 |
| PyVRP | after | 775.39 | 459.6 | 27.38 | 138.5 | 372.5 | 6.33 | 0.81 | 5.52 | 4.00 | 779.56 | 0 |

### Effect of TD-LS per arm (planning cost, mean of instance-level % change; min / max over instances)

| Arm | n = 20 | n = 50 | n = 100 |
|---|---|---|---|
| Greedy NN | -17.17 % (-28.54 / -4.39) | -25.64 % (-32.56 / -18.73) | -24.49 % (-28.28 / -19.00) |
| TD-ACO | -2.13 % (-3.70 / -1.16) | -8.70 % (-11.66 / -5.11) | -15.78 % (-19.82 / -11.25) |
| TD-ACO-CA | -0.86 % (-2.17 / -0.04) | -4.65 % (-5.86 / -3.78) | -7.93 % (-9.36 / -5.95) |
| LG-ACO | -0.75 % (-2.08 / -0.14) | -3.29 % (-4.36 / -1.86) | -3.44 % (-4.58 / -2.39) |
| PyVRP | -0.50 % (-0.82 / -0.01) | -0.87 % (-1.66 / -0.43) | -0.85 % (-1.33 / -0.61) |

### Gap to LG-ACO before and after TD-LS (planning cost, mean of instance-level % difference of the arm to LG-ACO)

Descriptive only (21 validation instances; no test).

| Arm | n | before TD-LS | after TD-LS (arm + TD-LS vs LG-ACO + TD-LS) | arm better than LG-ACO after TD-LS (instances) |
|---|---|---|---|---|
| Greedy NN | 20 | +26.91 % | +5.26 % | 1/7 |
| Greedy NN | 50 | +39.51 % | +6.99 % | 0/7 |
| Greedy NN | 100 | +36.56 % | +6.70 % | 0/7 |
| TD-ACO | 20 | +0.98 % | -0.42 % | 5/7 |
| TD-ACO | 50 | +10.47 % | +4.26 % | 0/7 |
| TD-ACO | 100 | +21.17 % | +5.63 % | 0/7 |
| TD-ACO-CA | 20 | -0.27 % | -0.39 % | 6/7 |
| TD-ACO-CA | 50 | +2.64 % | +1.18 % | 3/7 |
| TD-ACO-CA | 100 | +8.43 % | +3.38 % | 0/7 |
| PyVRP | 20 | -1.32 % | -1.06 % | 6/7 |
| PyVRP | 50 | -3.13 % | -0.71 % | 5/7 |
| PyVRP | 100 | -2.87 % | -0.27 % | 5/7 |

### Same comparison on the realized (dev-day) cost (descriptive)

| Arm | n | before | after |
|---|---|---|---|
| Greedy NN | 20 | +27.35 % | +5.36 % |
| Greedy NN | 50 | +39.60 % | +6.71 % |
| Greedy NN | 100 | +36.56 % | +6.74 % |
| TD-ACO | 20 | +0.93 % | -0.51 % |
| TD-ACO | 50 | +10.43 % | +4.11 % |
| TD-ACO | 100 | +21.15 % | +5.57 % |
| TD-ACO-CA | 20 | -0.33 % | -0.42 % |
| TD-ACO-CA | 50 | +2.79 % | +1.23 % |
| TD-ACO-CA | 100 | +8.62 % | +3.38 % |
| PyVRP | 20 | -1.56 % | -1.30 % |
| PyVRP | 50 | -3.14 % | -0.71 % |
| PyVRP | 100 | -2.93 % | -0.38 % |

## 5. Depot and vehicle-class allocation changes made by TD-LS

Share of customers whose depot or vehicle class changed between the start plan and the TD-LS result; applied moves per neighbourhood (sum over runs).

| Arm | n | depot changed | class changed | vehicles before → after | light before → after | medium before → after |
|---|---|---|---|---|---|---|
| Greedy NN | 20 | 36.4 % | 52.9 % | 3.00 → 2.14 | 3.00 → 1.29 | 0.00 → 0.86 |
| Greedy NN | 50 | 38.6 % | 63.4 % | 5.71 → 3.43 | 4.00 → 0.86 | 1.71 → 2.57 |
| Greedy NN | 100 | 21.0 % | 68.7 % | 10.71 → 6.43 | 8.00 → 0.71 | 2.71 → 5.71 |
| TD-ACO | 20 | 0.7 % | 0.7 % | 2.00 → 2.00 | 1.00 → 1.00 | 1.00 → 1.00 |
| TD-ACO | 50 | 18.5 % | 18.5 % | 4.05 → 3.62 | 2.19 → 1.33 | 1.86 → 2.29 |
| TD-ACO | 100 | 18.9 % | 38.3 % | 8.57 → 6.57 | 5.29 → 1.29 | 3.29 → 5.29 |
| TD-ACO-CA | 20 | 0.7 % | 0.7 % | 2.00 → 2.00 | 1.00 → 1.00 | 1.00 → 1.00 |
| TD-ACO-CA | 50 | 7.9 % | 0.4 % | 3.10 → 3.10 | 0.19 → 0.19 | 2.90 → 2.90 |
| TD-ACO-CA | 100 | 11.6 % | 2.2 % | 6.24 → 6.19 | 0.62 → 0.52 | 5.62 → 5.67 |
| LG-ACO | 20 | 0.0 % | 0.7 % | 2.00 → 2.00 | 1.00 → 1.00 | 1.00 → 1.00 |
| LG-ACO | 50 | 3.5 % | 0.0 % | 3.00 → 3.00 | 0.00 → 0.00 | 3.00 → 3.00 |
| LG-ACO | 100 | 1.9 % | 0.4 % | 6.14 → 6.14 | 0.43 → 0.43 | 5.71 → 5.71 |
| PyVRP | 20 | 0.0 % | 0.0 % | 2.00 → 2.00 | 1.00 → 1.00 | 1.00 → 1.00 |
| PyVRP | 50 | 0.3 % | 0.1 % | 3.10 → 3.10 | 0.19 → 0.19 | 2.90 → 2.90 |
| PyVRP | 100 | 0.5 % | 0.0 % | 6.33 → 6.33 | 0.81 → 0.81 | 5.52 → 5.52 |

Applied TD-LS moves by neighbourhood (colony and greedy starts, frozen K, all seeds):

| Start | two_opt | or_opt | relocate | swap | two_opt_star | reassign | merge | split | eliminate |
|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | 664 | 112 | 325 | 27 | 20 | 0 | 39 | 0 | 3 |
| LG-ACO | 621 | 128 | 87 | 5 | 2 | 0 | 0 | 0 | 0 |
| TD-ACO | 1424 | 209 | 460 | 56 | 16 | 16 | 51 | 0 | 0 |
| TD-ACO-CA | 960 | 164 | 273 | 33 | 3 | 6 | 1 | 0 | 0 |

## 6. Feasibility

* Colony and greedy plans (before and after TD-LS): 0 infeasible of 420 (capacity, duration ≤ 8 h under the forecast, vehicle-group limits, every customer once).
* PyVRP grid: 315/315 solutions feasible for PyVRP's static model; 313/315 feasible under the exact time-dependent evaluation.
* TD-feasible share of PyVRP plans at the first solve, by aggregation and margin:

| Aggregation | margin 0.0 | margin 0.025 | margin 0.05 | margin 0.075 | margin 0.1 |
|---|---|---|---|---|---|
| mean17 | 100 % | 100 % | 100 % | 100 % | 100 % |
| mean8 | 95 % | 100 % | 100 % | 100 % | 100 % |
| slot0 | 95 % | 100 % | 100 % | 100 % | 100 % |

* Selected configuration (mean8, start margin 0.0), seeds [0, 1, 2]: 63/63 plans TD-feasible after escalation; escalations needed: 3.
* Realized late routes on the development days (descriptive): Greedy NN: 2 → 1, TD-ACO: 7 → 0, TD-ACO-CA: 4 → 0, LG-ACO: 3 → 5, PyVRP: 0 → 0 (before → after TD-LS, summed over runs).

## 7. Runtime (seconds, medians per size; 4 parallel single-threaded workers)

Hardware: 12th Gen Intel(R) Core(TM) i7-1250U (10 cores / 12 threads), 15.7 GB RAM, Windows-11-10.0.26300-SP0; Python 3.14.4, NumPy 2.4.6, PyVRP 0.14.1. Tensor construction is shared by all arms and not included (the validation tensors were precomputed).

| Arm | n | inference | colony / PyVRP search | TD-LS | total wall | total CPU | TD-LS moves |
|---|---|---|---|---|---|---|---|
| Greedy NN | 20 | 0.000 | 0.01 | 0.29 | 0.30 | 0.28 | 22 |
| Greedy NN | 50 | 0.000 | 0.03 | 1.07 | 1.10 | 1.02 | 56 |
| Greedy NN | 100 | 0.000 | 0.05 | 2.76 | 2.80 | 2.61 | 97 |
| TD-ACO | 20 | 0.000 | 1.79 | 0.07 | 1.85 | 1.78 | 3 |
| TD-ACO | 50 | 0.000 | 6.64 | 0.59 | 7.10 | 6.78 | 26 |
| TD-ACO | 100 | 0.000 | 19.73 | 2.18 | 21.93 | 20.64 | 73 |
| TD-ACO-CA | 20 | 0.000 | 1.96 | 0.06 | 2.03 | 1.97 | 1 |
| TD-ACO-CA | 50 | 0.000 | 6.72 | 0.42 | 7.16 | 6.62 | 16 |
| TD-ACO-CA | 100 | 0.000 | 20.30 | 1.51 | 21.83 | 20.52 | 48 |
| LG-ACO | 20 | 0.004 | 1.88 | 0.07 | 1.97 | 1.84 | 2 |
| LG-ACO | 50 | 0.010 | 6.62 | 0.35 | 6.90 | 6.64 | 14 |
| LG-ACO | 100 | 0.033 | 18.57 | 0.76 | 19.73 | 19.12 | 23 |
| PyVRP | 20 | 0.000 | 0.38 | 0.04 | 0.43 | 0.41 | 2 |
| PyVRP | 50 | 0.000 | 1.44 | 0.12 | 1.55 | 1.50 | 4 |
| PyVRP | 100 | 0.000 | 3.55 | 0.34 | 3.86 | 3.69 | 8 |

Timing repeatability (3 sequential repetitions, 1 worker, seed 0):

| Instance | n | LG-ACO + TD-LS wall s (mean ± sd) | CPU s | PyVRP solve wall s (mean ± sd) | CPU s |
|---|---|---|---|---|---|
| d0_evening_n100_D4_s200 | 100 | 11.99 ± 0.78 | 10.84 | 3.81 ± 1.65 | 3.29 |
| d0_evening_n20_D4_s200 | 20 | 1.20 ± 0.57 | 1.07 | 0.39 ± 0.19 | 0.31 |
| d0_evening_n50_D4_s200 | 50 | 4.44 ± 1.31 | 3.74 | 1.22 ± 0.06 | 1.04 |

## 8. PyVRP: static approximation and exact evaluation

PyVRP solves a **static** model: travel times and arc costs averaged over the departure slots of the chosen aggregation, fuel priced at **half load**, integer costs (10⁻⁴ GBP). It is not an exact solver for our problem. Each PyVRP plan was re-scored with the exact time-dependent, load-dependent evaluator.

| Aggregation | n | static objective vs exact planning cost of the same plan (mean %, min / max) | exact cost before → after TD-LS (feasible plans) |
|---|---|---|---|
| mean17 | 20 | +0.39 % (-1.29 / +1.94) | 244.66 → 243.51 |
| mean17 | 50 | +0.07 % (-1.60 / +2.44) | 452.59 → 447.74 |
| mean17 | 100 | -0.04 % (-1.30 / +1.56) | 781.86 → 774.75 |
| mean8 | 20 | +0.40 % (-0.81 / +1.89) | 244.24 → 243.07 |
| mean8 | 50 | +0.10 % (-2.17 / +1.37) | 452.40 → 446.95 |
| mean8 | 100 | -0.12 % (-1.05 / +0.51) | 782.38 → 775.23 |
| slot0 | 20 | -0.14 % (-2.81 / +1.68) | 244.14 → 243.06 |
| slot0 | 50 | -0.80 % (-4.40 / +1.17) | 453.99 → 448.51 |
| slot0 | 100 | -0.71 % (-3.23 / +0.84) | 784.39 → 775.77 |

## 9. Seed variability and sensitivity

Mean within-instance coefficient of variation of the planning cost over seeds (%):

| Arm | Stage | n = 20 | n = 50 | n = 100 |
|---|---|---|---|---|
| Greedy NN | after | – | – | – |
| Greedy NN | before | – | – | – |
| LG-ACO | after | 0.63 | 0.77 | 0.72 |
| LG-ACO | before | 0.76 | 1.29 | 0.80 |
| PyVRP | after | 0.01 | 0.86 | 0.78 |
| PyVRP | before | 0.08 | 0.86 | 0.94 |
| TD-ACO | after | 0.67 | 2.16 | 2.42 |
| TD-ACO | before | 1.03 | 1.68 | 1.69 |
| TD-ACO-CA | after | 1.00 | 1.81 | 1.56 |
| TD-ACO-CA | before | 0.88 | 1.72 | 1.45 |

Sensitivity of the TD-LS result to K (planning cost after TD-LS, K = 20 vs K = 10):

| Start | n = 20 | n = 50 | n = 100 |
|---|---|---|---|
| Greedy NN | -1.034 % | -0.945 % | -0.204 % |
| LG-ACO | +0.000 % | +0.000 % | -0.041 % |
| TD-ACO | -0.032 % | -0.054 % | +0.968 % |
| TD-ACO-CA | +0.000 % | -0.046 % | +0.204 % |

Sensitivity of PyVRP + TD-LS to the aggregation (mean ratio to the greedy planning cost; lower is better) and to the budget (selected aggregation and margin, seed 0):

| Variant | n = 20 | n = 50 | n = 100 | all |
|---|---|---|---|---|
| aggregation slot0 (start margin 0.0) | 0.7777 | 0.6890 | 0.7073 | 0.7247 |
| aggregation mean17 (start margin 0.0) | 0.7776 | 0.6947 | 0.7070 | 0.7264 |
| aggregation mean8 (start margin 0.0) | 0.7777 | 0.6866 | 0.7085 | 0.7243 |
| budget x0.5 (iterations [400, 600, 1400]) | 0.7783 | 0.6941 | 0.7133 | 0.7286 |
| budget x2.0 (iterations [1800, 2600, 5600]) | 0.7776 | 0.6844 | 0.6985 | 0.7202 |
| budget ×1 (selected) | 0.7777 | 0.6866 | 0.7085 | 0.7243 |

Determinism of PyVRP (identical routes and cost on repeat, 3 instances): True.

## 10. No test-instance information in the selection

* Instances: the 21 validation instances of `cache/val_pool.pkl` (days [0, 1, 2], instance seed 200); asserted in this report. No test day (Feb 5–8), test instance or test-day forecast was loaded by the pilot (`scripts/20a_strong_pilot.py` reads only `val_pool.pkl`, `policy_gnn_s0.pt` and `embedding.npz`).
* Selection criteria use planning costs under the cross-fitted development-day forecasts only. The development-day realized speeds were used in this report for description, after the configuration had been frozen.
* The trained network, κ = 0.5 and all colony parameters are unchanged from the paper.
* The only contact with test instances so far was the reproduction check (step 2: three test instances, colony re-runs compared with `results/benchmark.csv`), which involves no new method and no setting of this experiment.

