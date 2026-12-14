# Validation pilot report: stronger-baseline experiment (E1)

Generated from `results_strongbl/` (pilot outputs). Frozen configuration written 2026-12-09 14:02:06.

All numbers come from the **21 validation instances** (development days Feb 2–4, cross-fitted TCFMu forecasts, `cache/val_pool.pkl`). Planning cost = exact time-dependent, load-dependent objective (`strongbl.tdeval`, identical to the colony's planning cost). 'Realized (dev-day)' = execution under the realized speeds of the development day by the paper's executor; it is **descriptive only and was not used for any selection**.

**Pilot version 2.** Pilot v1 (archived in `results_strongbl/pilot_v1_superseded/`) under-budgeted PyVRP by about 5× (its wall-clock speed probe ran under CPU contention on unpinned cores of a hybrid CPU and ignored PyVRP's fixed start-up cost), which favoured LG-ACO. In v2 every worker is pinned to its own efficiency core, the PyVRP budget is calibrated by paired measurements (LG-ACO + TD-LS and PyVRP back to back in the same process), the realized budget is verified by a second paired run for every size and aggregation, and the whole pilot was re-run (colony costs are deterministic and identical to v1; their timings are new).

## 1. Frozen settings and selection rationale

| Setting | Frozen value | Rule (fixed in advance) | Evidence on validation |
|---|---|---|---|
| TD-LS neighbourhood K | 10 | K = 10 unless K = 20 changes the mean LS cost by ≥ 0.1 % | mean change K=10→20: +0.0272 % |
| TD-LS operators (order) | two_opt, or_opt, relocate, swap, two_opt_star, reassign, merge, split, eliminate | design document | — |
| PyVRP time aggregation | mean17 | lowest mean (PyVRP + TD-LS planning cost) / (greedy planning cost) among aggregations with all 21 plans feasible | slot0: 0.7201 (21/21 feasible); mean17: 0.7197 (21/21 feasible); mean8: 0.7206 (21/21 feasible) |
| PyVRP starting margin | 0.0 | smallest margin with ≥ 95 % TD-feasible plans at first solve | slot0: {'0.0': 0.952, '0.025': 1.0, '0.05': 1.0, '0.075': 1.0, '0.1': 1.0}; mean17: {'0.0': 1.0, '0.025': 1.0, '0.05': 1.0, '0.075': 1.0, '0.1': 1.0}; mean8: {'0.0': 0.952, '0.025': 1.0, '0.05': 1.0, '0.075': 1.0, '0.1': 1.0} |
| Margin escalation | [0.0, 0.025, 0.05, 0.075, 0.1] | on a TD-infeasible plan the next margin is tried | — |
| PyVRP iterations (budget-matched) | {'20': 4000, '50': 5600, '100': 15600} | paired calibration: per instance (LG-ACO + TD-LS CPU − a) / b with PyVRP CPU = a + b · iterations (1,000 and 8,000 iterations, 2 repetitions); per size the median, rounded to 100 | see §1a; paired verification passed (§1b) |
| PyVRP long reference (R5) | {'20': 40000, '50': 56000, '100': 156000} | 10 × budget-matched | — |
| PyVRP solver parameters | package defaults (0.14.1) | not tuned | — |
| Optional arm O2 (LS in every colony iteration) | not run | run only if median TD-LS call at n = 100 < 0.3 s | median 1.63 s |
| Colony seeds / PyVRP seeds | [0, 1, 2] / [0, 1, 2] | design | — |
| LG-ACO strength κ, network | 0.5, `cache/policy_gnn_s0.pt` | unchanged from the paper | sha256 d2b413288a143ed5… |

### 1a. PyVRP budget calibration (paired, pinned; validation instances)

Workers pinned to efficiency cores [8, 9, 10, 11] (logical CPUs 0–3 are the two hyper-threaded performance cores, 4–11 efficiency cores of about half the speed; measured). On each instance, in one process: LG-ACO (seed 0) + TD-LS and PyVRP (mean17, margin 0, seed 0) at 1,000 and 8,000 iterations, twice in alternating order. PyVRP CPU is build + solve (`process_time`), so the fixed start-up cost a (model building, initial solution) is part of the fit and of the budget.

| n | LG-ACO + TD-LS CPU s (median; min–max) | wall s (median) | PyVRP fixed a s (median; min–max) | b ms/iteration (median; min–max) | matched iterations per instance (min / median / max) | frozen iterations | wall / CPU (median; max) |
|---|---|---|---|---|---|---|---|
| 20 | 1.66; 1.62–1.82 | 1.71 | 0.035; -0.027–0.066 | 0.397; 0.386–0.415 | 3914 / 4025 / 4441 | 4000 | 1.04; 1.12 |
| 50 | 6.04; 5.88–6.27 | 6.21 | 0.115; 0.017–0.174 | 1.066; 0.990–1.107 | 5223 / 5616 / 5964 | 5600 | 1.03; 1.06 |
| 100 | 18.23; 17.66–18.86 | 19.13 | 0.269; 0.214–0.405 | 1.176; 1.067–1.217 | 14711 / 15635 / 16619 | 15600 | 1.05; 1.10 |

Repeatability of the LG-ACO + TD-LS CPU time between the two calibration repetitions: median CV 2.0 %, max 12.1 %.

### 1b. Paired budget verification (±15 % criterion)

On each instance, in one pinned process: LG-ACO + TD-LS, PyVRP at the frozen iterations for every aggregation (at its starting margin), LG-ACO + TD-LS again (the mean of the two LG-ACO runs is the reference). Ratio = PyVRP CPU (build + solve) / LG-ACO + TD-LS CPU. Criterion: the median ratio of every size and aggregation within 0.85–1.15.

| n | aggregation | median ratio CPU (min–max over instances) | median ratio wall | LG-ACO + TD-LS CPU s | PyVRP CPU s | within ±15 % |
|---|---|---|---|---|---|---|
| 20 | mean17 (selected) | 0.997 (0.847–1.203) | 1.001 | 2.07 | 2.17 | yes |
| 20 | mean8 | 1.017 (0.740–1.316) | 0.971 | 2.07 | 2.08 | yes |
| 20 | slot0 | 1.014 (0.582–1.283) | 0.992 | 2.07 | 2.08 | yes |
| 50 | mean17 (selected) | 1.048 (0.958–1.531) | 1.052 | 7.73 | 8.22 | yes |
| 50 | mean8 | 0.994 (0.861–1.160) | 0.995 | 7.73 | 7.72 | yes |
| 50 | slot0 | 1.034 (0.961–1.450) | 1.043 | 7.73 | 7.98 | yes |
| 100 | mean17 (selected) | 1.030 (0.940–1.278) | 0.978 | 22.40 | 24.83 | yes |
| 100 | mean8 | 1.065 (0.814–1.216) | 1.019 | 22.40 | 23.97 | yes |
| 100 | slot0 | 1.050 (0.933–1.274) | 0.974 | 22.40 | 23.64 | yes |

Verification result: **passed**. Budget accounting: the PyVRP arm then also receives TD-LS (and, on a TD-infeasible plan, further margin attempts), all of which is added to its reported time; PyVRP + TD-LS therefore uses slightly *more* computation than LG-ACO + TD-LS (by its TD-LS time; §7), i.e. the matching errs in favour of the baseline. The x0.5 / x2 / x10 budgets are deliberate sensitivity variants and are not matched.

## 2. Results on all 21 validation instances (planning cost, GBP; mean over seeds; before → after TD-LS)

| Instance | n | Greedy NN | TD-ACO | TD-ACO-CA | LG-ACO | PyVRP |
|---|---|---|---|---|---|---|
| d0_evening_n100_D4_s200 | 100 | 1128.30 → **818.82** | 964.74 → **825.81** | 869.78 → **793.37** | 797.06 → **775.14** | 766.03 → **759.90** |
| d0_evening_n20_D4_s200 | 20 | 308.54 → **286.20** | 266.58 → **263.15** | 265.65 → **264.32** | 266.99 → **266.62** | 263.14 → **260.59** |
| d0_evening_n50_D4_s200 | 50 | 677.60 → **468.62** | 523.30 → **471.68** | 478.61 → **457.27** | 477.18 → **458.61** | 454.09 → **451.66** |
| d1_evening_n100_D4_s200 | 100 | 1143.97 → **849.62** | 1005.68 → **892.51** | 884.37 → **831.73** | 811.30 → **791.88** | 803.45 → **800.07** |
| d1_evening_n20_D4_s200 | 20 | 307.66 → **251.09** | 233.03 → **230.33** | 231.58 → **230.51** | 232.81 → **230.97** | 230.16 → **230.14** |
| d1_evening_n50_D4_s200 | 50 | 658.64 → **523.94** | 535.96 → **479.62** | 483.42 → **465.15** | 483.11 → **462.06** | 457.10 → **454.87** |
| d1_midday_n100_D4_s200 | 100 | 1169.12 → **895.51** | 1033.18 → **848.88** | 918.67 → **832.66** | 848.44 → **816.82** | 807.15 → **802.35** |
| d1_midday_n20_D4_s200 | 20 | 328.28 → **266.71** | 265.58 → **260.34** | 260.58 → **260.12** | 262.56 → **261.74** | 259.22 → **258.80** |
| d1_midday_n50_D4_s200 | 50 | 591.74 → **480.89** | 484.88 → **460.09** | 464.31 → **439.94** | 442.60 → **434.35** | 431.78 → **427.87** |
| d1_morning_n100_D4_s200 | 100 | 1021.76 → **827.58** | 889.41 → **781.09** | 835.11 → **775.13** | 763.82 → **738.95** | 733.72 → **726.20** |
| d1_morning_n20_D4_s200 | 20 | 317.82 → **303.87** | 260.88 → **254.14** | 253.31 → **253.20** | 258.08 → **257.21** | 254.26 → **254.26** |
| d1_morning_n50_D4_s200 | 50 | 590.57 → **453.29** | 508.21 → **474.03** | 467.68 → **446.75** | 469.07 → **450.70** | 449.95 → **438.68** |
| d2_evening_n100_D4_s200 | 100 | 1041.00 → **816.60** | 952.64 → **792.36** | 858.57 → **798.36** | 796.81 → **772.13** | 757.89 → **752.51** |
| d2_evening_n20_D4_s200 | 20 | 306.91 → **223.33** | 226.28 → **223.48** | 227.45 → **222.52** | 227.87 → **223.13** | 221.75 → **221.60** |
| d2_evening_n50_D4_s200 | 50 | 689.42 → **464.91** | 499.96 → **460.54** | 470.30 → **447.75** | 460.66 → **448.07** | 454.88 → **453.02** |
| d2_midday_n100_D4_s200 | 100 | 1107.79 → **794.51** | 971.98 → **795.39** | 850.26 → **778.44** | 805.52 → **771.19** | 766.89 → **762.32** |
| d2_midday_n20_D4_s200 | 20 | 306.27 → **258.26** | 269.42 → **259.44** | 260.91 → **259.08** | 265.68 → **264.64** | 260.91 → **259.12** |
| d2_midday_n50_D4_s200 | 50 | 658.15 → **474.61** | 523.14 → **475.35** | 494.33 → **465.36** | 465.42 → **446.06** | 440.21 → **437.25** |
| d2_morning_n100_D4_s200 | 100 | 1086.46 → **803.80** | 1014.27 → **813.20** | 894.01 → **815.63** | 813.20 → **775.99** | 771.41 → **762.76** |
| d2_morning_n20_D4_s200 | 20 | 317.05 → **226.57** | 231.36 → **224.57** | 230.70 → **226.19** | 222.47 → **219.81** | 222.23 → **220.14** |
| d2_morning_n50_D4_s200 | 50 | 674.52 → **500.93** | 520.40 → **459.72** | 481.00 → **462.08** | 457.20 → **447.63** | 459.92 → **452.87** |

Lowest mean planning cost after TD-LS (instances): PyVRP: 15, LG-ACO: 3, TD-ACO-CA: 2, Greedy NN: 1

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
| PyVRP | before | 244.53 | 177.3 | 9.03 | 51.0 | 137.2 | 2.00 | 1.00 | 1.00 | 1.86 | 246.20 | 0 |
| PyVRP | after | 243.52 | 176.5 | 9.02 | 50.4 | 135.5 | 2.00 | 1.00 | 1.00 | 1.86 | 244.86 | 0 |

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
| PyVRP | before | 449.71 | 310.3 | 16.99 | 95.9 | 258.0 | 3.05 | 0.10 | 2.95 | 3.00 | 453.67 | 0 |
| PyVRP | after | 445.18 | 309.6 | 16.87 | 93.4 | 251.1 | 3.05 | 0.10 | 2.95 | 3.00 | 449.92 | 0 |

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
| PyVRP | before | 772.36 | 450.6 | 27.12 | 140.2 | 377.1 | 6.19 | 0.52 | 5.67 | 3.95 | 775.86 | 0 |
| PyVRP | after | 766.59 | 450.2 | 27.01 | 136.7 | 367.6 | 6.19 | 0.52 | 5.67 | 3.95 | 769.54 | 0 |

### Effect of TD-LS per arm (planning cost, mean of instance-level % change; min / max over instances)

| Arm | n = 20 | n = 50 | n = 100 |
|---|---|---|---|
| Greedy NN | -17.17 % (-28.54 / -4.39) | -25.64 % (-32.56 / -18.73) | -24.49 % (-28.28 / -19.00) |
| TD-ACO | -2.13 % (-3.70 / -1.16) | -8.70 % (-11.66 / -5.11) | -15.78 % (-19.82 / -11.25) |
| TD-ACO-CA | -0.86 % (-2.17 / -0.04) | -4.65 % (-5.86 / -3.78) | -7.93 % (-9.36 / -5.95) |
| LG-ACO | -0.75 % (-2.08 / -0.14) | -3.29 % (-4.36 / -1.86) | -3.44 % (-4.58 / -2.39) |
| PyVRP | -0.41 % (-0.97 / +0.00) | -1.01 % (-2.50 / -0.41) | -0.75 % (-1.12 / -0.42) |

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
| PyVRP | 20 | -1.42 % | -1.07 % | 6/7 |
| PyVRP | 50 | -3.26 % | -0.99 % | 5/7 |
| PyVRP | 100 | -4.07 % | -1.40 % | 6/7 |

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
| PyVRP | 20 | -1.36 % | -1.21 % |
| PyVRP | 50 | -3.14 % | -0.88 % |
| PyVRP | 100 | -4.18 % | -1.66 % |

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
| PyVRP | 50 | 0.3 % | 0.0 % | 3.05 → 3.05 | 0.10 → 0.10 | 2.95 → 2.95 |
| PyVRP | 100 | 0.0 % | 0.0 % | 6.19 → 6.19 | 0.52 → 0.52 | 5.67 → 5.67 |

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

* Selected configuration (mean17, start margin 0.0), seeds [0, 1, 2]: 63/63 plans TD-feasible after escalation; escalations needed: 0.
* Realized late routes on the development days (descriptive): Greedy NN: 2 → 1, TD-ACO: 7 → 0, TD-ACO-CA: 4 → 0, LG-ACO: 3 → 5, PyVRP: 0 → 0 (before → after TD-LS, summed over runs).

## 7. Runtime (seconds, medians per size; CPU / wall; 4 parallel single-threaded workers, each pinned to its own efficiency core)

Hardware: 12th Gen Intel(R) Core(TM) i7-1250U (10 cores / 12 threads; 2 performance + 8 efficiency cores), 15.7 GB RAM, Windows-11-10.0.26300-SP0, Windows 'Balanced' power plan, laptop in interactive use; Python 3.14.4, NumPy 2.4.6, PyTorch 2.12.0, PyVRP 0.14.1. Tensor construction is shared by all arms and not included (the validation tensors were precomputed). Colony / greedy timings from phase 1, PyVRP from the grid (selected configuration, including all margin attempts) and its seed runs; the paired comparison of §1b is the authoritative like-for-like budget comparison.

| Arm | n | inference CPU / wall | colony or PyVRP search CPU / wall | TD-LS CPU / wall | total CPU / wall | TD-LS moves |
|---|---|---|---|---|---|---|
| Greedy NN | 20 | 0.000 / 0.000 | 0.02 / 0.01 | 0.30 / 0.29 | 0.31 / 0.30 | 22 |
| Greedy NN | 50 | 0.000 / 0.000 | 0.03 / 0.03 | 0.98 / 1.27 | 1.02 / 1.32 | 56 |
| Greedy NN | 100 | 0.000 / 0.000 | 0.05 / 0.05 | 2.72 / 2.84 | 2.77 / 2.89 | 97 |
| TD-ACO | 20 | 0.000 / 0.000 | 2.28 / 2.61 | 0.08 / 0.10 | 2.38 / 2.67 | 3 |
| TD-ACO | 50 | 0.000 / 0.000 | 6.91 / 8.11 | 0.61 / 0.68 | 7.84 / 8.92 | 26 |
| TD-ACO | 100 | 0.000 / 0.000 | 21.77 / 24.73 | 2.33 / 2.56 | 24.09 / 26.43 | 73 |
| TD-ACO-CA | 20 | 0.000 / 0.000 | 2.30 / 2.68 | 0.08 / 0.08 | 2.38 / 2.82 | 1 |
| TD-ACO-CA | 50 | 0.000 / 0.000 | 8.42 / 8.72 | 0.55 / 0.60 | 8.92 / 9.24 | 16 |
| TD-ACO-CA | 100 | 0.000 / 0.000 | 22.25 / 23.33 | 1.64 / 1.76 | 23.75 / 25.52 | 48 |
| LG-ACO | 20 | 0.000 / 0.005 | 1.72 / 1.94 | 0.06 / 0.07 | 1.78 / 1.99 | 2 |
| LG-ACO | 50 | 0.016 / 0.014 | 8.00 / 8.63 | 0.34 / 0.37 | 8.36 / 9.03 | 14 |
| LG-ACO | 100 | 0.031 / 0.039 | 20.78 / 24.79 | 0.84 / 0.97 | 21.45 / 25.73 | 23 |
| PyVRP | 20 | 0.000 / 0.000 | 1.75 / 1.84 | 0.08 / 0.07 | 1.83 / 1.94 | 2 |
| PyVRP | 50 | 0.000 / 0.000 | 7.67 / 8.56 | 0.17 / 0.19 | 7.80 / 8.88 | 4 |
| PyVRP | 100 | 0.000 / 0.000 | 24.84 / 26.84 | 0.41 / 0.43 | 25.25 / 27.42 | 7 |

TD-LS is the same procedure for every start (K = 10, the nine neighbourhoods in the frozen order, best improvement, VND restarted after every improving move, stop at a local optimum, safety cap 100,000 moves): no time limit, so its stopping rule does not depend on the arm. Runs that hit the move cap: 0. Its time is counted in the total of every arm in the same way (total = inference + search + TD-LS).

Timing repeatability (3 sequential repetitions, 1 worker pinned to an efficiency core, seed 0; PyVRP = build + solve):

| Instance | n | LG-ACO + TD-LS wall s (mean ± sd) | CPU s | PyVRP solve wall s (mean ± sd) | CPU s |
|---|---|---|---|---|---|
| d0_evening_n100_D4_s200 | 100 | 33.09 ± 1.17 | 24.90 | 38.54 ± 5.27 | 28.21 |
| d0_evening_n20_D4_s200 | 20 | 2.59 ± 0.69 | 2.00 | 2.80 ± 0.76 | 2.21 |
| d0_evening_n50_D4_s200 | 50 | 11.00 ± 3.04 | 8.59 | 11.57 ± 4.18 | 8.58 |

## 8. PyVRP: static approximation and exact evaluation

PyVRP solves a **static** model: travel times and arc costs averaged over the departure slots of the chosen aggregation, fuel priced at **half load**, integer costs (10⁻⁴ GBP). It is not an exact solver for our problem. Each PyVRP plan was re-scored with the exact time-dependent, load-dependent evaluator.

*Best solution retained.* PyVRP 0.14.1 (`IteratedLocalSearch.run`) keeps a global `best` that is replaced only when a candidate has a strictly lower `CostEvaluator.cost`, which equals the integer maximum (9.22·10¹⁸) for every infeasible solution (checked directly); after the exhaustive search on a new best, the result replaces `best` only if it is feasible. `Result.best` is therefore the best *feasible* solution found during the whole search (under the static model; restarts start from it), and the wrapper uses `Result.best` and records its feasibility.

| Aggregation | n | static objective vs exact planning cost of the same plan (mean %, min / max) | exact cost before → after TD-LS (feasible plans) |
|---|---|---|---|
| mean17 | 20 | +0.43 % (-1.29 / +1.94) | 244.53 → 243.50 |
| mean17 | 50 | +0.10 % (-1.39 / +2.44) | 447.34 → 443.51 |
| mean17 | 100 | -0.02 % (-1.12 / +1.06) | 772.58 → 767.53 |
| mean8 | 20 | +0.39 % (-0.37 / +2.14) | 244.24 → 243.07 |
| mean8 | 50 | +0.20 % (-2.17 / +1.09) | 448.47 → 444.45 |
| mean8 | 100 | +0.07 % (-0.83 / +0.86) | 772.78 → 768.32 |
| slot0 | 20 | -0.08 % (-2.81 / +1.68) | 243.89 → 243.00 |
| slot0 | 50 | -0.92 % (-4.13 / +1.00) | 449.91 → 444.11 |
| slot0 | 100 | -0.60 % (-2.42 / +0.70) | 774.02 → 768.16 |

## 9. Seed variability and sensitivity

Mean within-instance coefficient of variation of the planning cost over seeds (%):

| Arm | Stage | n = 20 | n = 50 | n = 100 |
|---|---|---|---|---|
| Greedy NN | after | deterministic (one run) | – | – |
| Greedy NN | before | deterministic (one run) | – | – |
| LG-ACO | after | 0.63 | 0.77 | 0.72 |
| LG-ACO | before | 0.76 | 1.29 | 0.80 |
| PyVRP | after | 0.00 | 0.73 | 0.62 |
| PyVRP | before | 0.00 | 0.79 | 0.66 |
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
| aggregation slot0 (start margin 0.0) | 0.7777 | 0.6855 | 0.6971 | 0.7201 |
| aggregation mean17 (start margin 0.0) | 0.7776 | 0.6842 | 0.6973 | 0.7197 |
| aggregation mean8 (start margin 0.0) | 0.7776 | 0.6858 | 0.6983 | 0.7206 |
| budget x0.5 (iterations [2000, 2800, 7800]) | 0.7776 | 0.6868 | 0.7017 | 0.7220 |
| budget x2.0 (iterations [8000, 11200, 31200]) | 0.7776 | 0.6834 | 0.6966 | 0.7192 |
| budget ×1 (selected) | 0.7776 | 0.6842 | 0.6973 | 0.7197 |

Determinism of PyVRP (identical routes and cost on repeat, 3 instances): True.

## 10. No test-instance information in the selection

* Instances: the 21 validation instances of `cache/val_pool.pkl` (days [0, 1, 2], instance seed 200); asserted in this report. No test day (Feb 5–8), test instance or test-day forecast was loaded by the pilot (`scripts/20a_strong_pilot.py` reads only `val_pool.pkl`, `policy_gnn_s0.pt` and `embedding.npz`).
* Selection criteria use planning costs under the cross-fitted development-day forecasts only. The development-day realized speeds were used in this report for description, after the configuration had been frozen.
* The trained network, κ = 0.5 and all colony parameters are unchanged from the paper.
* The PyVRP budget (phase 2 calibration, phase 3d verification), the time aggregation and the starting margin (phase 3) were determined on these validation instances only; the test script reads them from `frozen_config.json` and changes nothing.
* The only contact with test instances so far was the reproduction check (step 2: three test instances, colony re-runs compared with `results/benchmark.csv`), which involves no new method and no setting of this experiment; no PyVRP or TD-LS run has been made on a test instance.

## 11. Effect of the corrected budget on PyVRP (pilot v1 vs v2, validation)

v1: iterations {'20': 900, '50': 1300, '100': 2800}, aggregation mean8, start margin 0.0; v2: iterations {'20': 4000, '50': 5600, '100': 15600}, aggregation mean17, start margin 0.0.

| n | PyVRP CPU s per solve v1 → v2 (median) | PyVRP planning cost v1 → v2 | PyVRP + TD-LS v1 → v2 | gap of PyVRP + TD-LS to LG-ACO + TD-LS v1 → v2 | instances where PyVRP + TD-LS < LG-ACO + TD-LS v1 → v2 |
|---|---|---|---|---|---|
| 20 | 0.38 → 1.67 | 244.78 → 244.53 | 243.55 → 243.52 | -1.06 % → -1.07 % | 6/7 → 6/7 |
| 50 | 1.47 → 6.69 | 450.36 → 449.71 | 446.43 → 445.18 | -0.71 % → -0.99 % | 5/7 → 5/7 |
| 100 | 3.47 → 23.14 | 781.99 → 772.36 | 775.39 → 766.59 | -0.27 % → -1.40 % | 5/7 → 6/7 |

## 12. Preservation of superseded and original results

* Tracked source, results and cache files (`revision/results`, `lgaco`, `cache`, `scripts`, `tests`): no modifications (git status clean; new files are untracked additions).
* Manuscript, supplement and response letter (`revision/paper`, git-ignored; 35 .tex/.bib/table/figure/response files): none modified since this experiment started (file modification times vs. the first output of this experiment, `repro.csv`).
* `revision/cache` (validation pool, windows, network weights): none modified since this experiment started.
* Superseded pilot outputs preserved in `results_strongbl/pilot_v1_superseded/` (18 entries: `README.txt`, `frozen_config.json`, `pilot_cache`, `pilot_cache_v2a_stopped`, `pilot_determinism.csv`, `pilot_grid.csv`, `pilot_instances.csv`, `pilot_metrics.csv`, `pilot_plans.pkl`, `pilot_pyvrp_extra.csv`, `pilot_pyvrp_speed.csv`, `pilot_pyvrp_speed_v2a_stopped.csv`, `pilot_report.md`, `pilot_runs.csv`, `pilot_summary.txt`, `pilot_timing_repeat.csv`, `pilot_v1.log`, `pilot_v2a_stopped.log`), with a README describing each defect.

