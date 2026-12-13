# Test report: stronger-baseline experiment (E1), 90 test instances

All numbers below are produced by `scripts/22_strong_report.py` from `results_strongbl/strong.csv` (every run of every method; nothing excluded) and `analysis_strong.json` (`scripts/21_strong_analysis.py`, written before the test run). Settings were frozen on the 21 validation instances (pilot v2) and not changed afterwards.

**Disclosures.**
* **PyVRP solves a static approximation**, not our problem: arc costs and travel times are averaged over the departure slots (mean17), fuel is priced at half load, costs are integers (10⁻⁴ GBP), route duration is limited by a shift of T_max·(1 − margin). Every PyVRP plan is re-scored and executed with the same exact time-dependent, load-dependent evaluator and executor as all other methods; infeasible plans trigger the margin escalation (all attempts are counted in its time).
* **PyVRP receives its own TD-LS phase after its matched search budget.** Its search budget was matched to the CPU time of LG-ACO + TD-LS (paired calibration on validation), so PyVRP + TD-LS uses slightly more computation than LG-ACO + TD-LS (§7).
* TD-LS is the same procedure for every start (frozen K, nine neighbourhoods, stop at a local optimum).
* Unit of analysis = test instance; seeds are averaged within an instance and never treated as independent observations. 95 % CIs: two-stage bootstrap (instances, then seeds within instance; 10,000 resamples). Tests: two-sided Wilcoxon signed-rank on instance-level relative differences. Holm correction over the six predeclared primary comparisons. Primary endpoint: realized cost (execution under the realized speeds of the test day).

## 1. Configuration, run and completeness

* Frozen configuration: `frozen_config.json` (pilot v2, written 2026-12-09 14:02:06); sha256 at test start 1FF7D19D7121E5B2…, now 1FF7D19D7121E5B2… → unchanged.
* Settings: K = 10; aggregation mean17, start margin 0.0, escalation [0.0, 0.025, 0.05, 0.075, 0.1]; PyVRP iterations {'20': 4000, '50': 5600, '100': 15600} (long reference {'20': 40000, '50': 56000, '100': 156000}); colony seeds [0, 1, 2] (ACO seed = 1000 × instance seed + s), PyVRP seeds [0, 1, 2]; κ = 0.5.
* Run 1: start 2026-12-09T15:02:26; end 2026-12-10T08:40:49; exit code 0 (wall time inflated by standby, §9b); re-run of the standby-affected instances: see §9b. 4 worker processes, each pinned to its own efficiency core [8, 9, 10, 11]; all methods of an instance run back to back in the same worker (paired execution).
* Hardware: 12th Gen Intel(R) Core(TM) i7-1250U, 15.7 GB RAM, Windows-11-10.0.26300-SP0; Python 3.14.4, NumPy 2.4.6, PyTorch 2.12.0, PyVRP 0.14.1.
* Test instances: 90 (n = 20: 30, n = 50: 30, n = 100: 30); 10 dispatch scenarios (test days Feb 5–8) × instance seeds 0–2 per size. Rows: 2520.

| Method | runs per instance | rows n = 20 / 50 / 100 | expected |
|---|---|---|---|
| Greedy NN | 1 | 30 / 30 / 30 | 30 each |
| Greedy NN + TD-LS | 1 | 30 / 30 / 30 | 30 each |
| TD-ACO | 3 | 90 / 90 / 90 | 90 each |
| TD-ACO + TD-LS | 3 | 90 / 90 / 90 | 90 each |
| TD-ACO-CA | 3 | 90 / 90 / 90 | 90 each |
| TD-ACO-CA + TD-LS | 3 | 90 / 90 / 90 | 90 each |
| LG-ACO | 3 | 90 / 90 / 90 | 90 each |
| LG-ACO + TD-LS | 3 | 90 / 90 / 90 | 90 each |
| PyVRP | 3 | 90 / 90 / 90 | 90 each |
| PyVRP + TD-LS | 3 | 90 / 90 / 90 | 90 each |
| PyVRP long | 1 | 30 / 30 / 30 | 30 each |
| PyVRP long + TD-LS | 1 | 30 / 30 / 30 | 30 each |

## 2. Feasibility under the exact evaluator

Plan feasibility = capacity, route duration ≤ 8 h under the forecast, vehicle-group availability, every customer served exactly once. Late routes / overtime = execution under the realized speeds (not a constraint violation of the plan).

| Method | n | plans feasible | all customers served | late routes (total, realized) | overtime min (total) |
|---|---|---|---|---|---|
| Greedy NN | 20 | 30/30 | 30/30 | 0 | 0.0 |
| Greedy NN | 50 | 30/30 | 30/30 | 0 | 0.0 |
| Greedy NN | 100 | 30/30 | 30/30 | 3 | 15.6 |
| Greedy NN + TD-LS | 20 | 30/30 | 30/30 | 0 | 0.0 |
| Greedy NN + TD-LS | 50 | 30/30 | 30/30 | 0 | 0.0 |
| Greedy NN + TD-LS | 100 | 30/30 | 30/30 | 1 | 2.3 |
| TD-ACO | 20 | 90/90 | 90/90 | 1 | 9.5 |
| TD-ACO | 50 | 90/90 | 90/90 | 2 | 5.7 |
| TD-ACO | 100 | 90/90 | 90/90 | 2 | 13.0 |
| TD-ACO + TD-LS | 20 | 90/90 | 90/90 | 0 | 0.0 |
| TD-ACO + TD-LS | 50 | 90/90 | 90/90 | 0 | 0.0 |
| TD-ACO + TD-LS | 100 | 90/90 | 90/90 | 1 | 20.4 |
| TD-ACO-CA | 20 | 90/90 | 90/90 | 0 | 0.0 |
| TD-ACO-CA | 50 | 90/90 | 90/90 | 1 | 6.6 |
| TD-ACO-CA | 100 | 90/90 | 90/90 | 2 | 6.9 |
| TD-ACO-CA + TD-LS | 20 | 90/90 | 90/90 | 0 | 0.0 |
| TD-ACO-CA + TD-LS | 50 | 90/90 | 90/90 | 0 | 0.0 |
| TD-ACO-CA + TD-LS | 100 | 90/90 | 90/90 | 0 | 0.0 |
| LG-ACO | 20 | 90/90 | 90/90 | 1 | 8.7 |
| LG-ACO | 50 | 90/90 | 90/90 | 0 | 0.0 |
| LG-ACO | 100 | 90/90 | 90/90 | 0 | 0.0 |
| LG-ACO + TD-LS | 20 | 90/90 | 90/90 | 3 | 29.1 |
| LG-ACO + TD-LS | 50 | 90/90 | 90/90 | 1 | 22.8 |
| LG-ACO + TD-LS | 100 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP | 20 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP | 50 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP | 100 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP + TD-LS | 20 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP + TD-LS | 50 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP + TD-LS | 100 | 90/90 | 90/90 | 0 | 0.0 |
| PyVRP long | 20 | 30/30 | 30/30 | 0 | 0.0 |
| PyVRP long | 50 | 30/30 | 30/30 | 0 | 0.0 |
| PyVRP long | 100 | 30/30 | 30/30 | 0 | 0.0 |
| PyVRP long + TD-LS | 20 | 30/30 | 30/30 | 0 | 0.0 |
| PyVRP long + TD-LS | 50 | 30/30 | 30/30 | 0 | 0.0 |
| PyVRP long + TD-LS | 100 | 30/30 | 30/30 | 0 | 0.0 |

PyVRP margin attempts per run (all PyVRP and PyVRP long runs): {1.0: 360}; runs without any TD-feasible plan: 0.

## 3. Primary comparisons (realized cost; LG-ACO + TD-LS vs each comparator; Holm over six)

Relative difference = 100 · (LG-ACO + TD-LS − comparator) / comparator, per instance, then averaged; **negative = LG-ACO + TD-LS cheaper**. W/T/L = instances where LG-ACO + TD-LS is cheaper / equal / dearer.

| Hyp. | n | comparator | mean diff % | 95 % CI (instance + seed bootstrap) | 95 % CI (scenario-cluster) | median % | Wilcoxon p | Holm p | W/T/L | instances |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 50 | TD-ACO + TD-LS | -5.19 | [-6.04, -4.27] | [-5.99, -4.41] | -5.49 | 1.86e-09 | 1.12e-08 | 30/0/0 | 30 (missing 0) |
| H1 | 100 | TD-ACO + TD-LS | -5.35 | [-6.28, -4.43] | [-6.33, -4.42] | -4.59 | 1.86e-09 | 1.12e-08 | 30/0/0 | 30 (missing 0) |
| H2 | 50 | TD-ACO-CA + TD-LS | -1.49 | [-2.05, -0.94] | [-1.83, -1.14] | -1.33 | 4.66e-08 | 4.66e-08 | 28/0/2 | 30 (missing 0) |
| H2 | 100 | TD-ACO-CA + TD-LS | -3.00 | [-3.63, -2.32] | [-3.45, -2.53] | -3.38 | 3.73e-09 | 1.12e-08 | 29/0/1 | 30 (missing 0) |
| H3 | 50 | PyVRP + TD-LS | +1.47 | [+0.98, +2.03] | [+1.08, +1.88] | +1.12 | 1.30e-08 | 2.61e-08 | 1/0/29 | 30 (missing 0) |
| H3 | 100 | PyVRP + TD-LS | +2.17 | [+1.76, +2.57] | [+1.89, +2.44] | +2.14 | 1.86e-09 | 1.12e-08 | 0/0/30 | 30 (missing 0) |

## 4. Outcomes by method and size (mean over instances of seed means)

Realized = execution under the test day's realized speeds (primary). Planning cost = exact objective under the TCFMu forecast. Fuel and CO₂ are CMEM estimates.

**n = 20**

| Method | Realized cost | Planning cost | Distance km | Duration h | Fuel L | CO₂ kg | Vehicles | Light | Medium | Late routes / run | seed CV % (realized) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | 293.28 | 296.71 | 262.0 | 11.37 | 62.8 | 168.9 | 2.77 | 2.77 | 0.00 | 0.00 | – |
| Greedy NN + TD-LS | 241.77 | 244.10 | 198.8 | 9.06 | 52.2 | 140.4 | 2.03 | 1.37 | 0.67 | 0.00 | – |
| TD-ACO | 236.02 | 238.56 | 192.4 | 8.75 | 51.4 | 138.3 | 1.97 | 1.27 | 0.70 | 0.01 | 1.44 |
| TD-ACO + TD-LS | 231.42 | 233.91 | 185.7 | 8.52 | 49.5 | 133.0 | 1.97 | 1.27 | 0.70 | 0.00 | 0.88 |
| TD-ACO-CA | 233.81 | 236.72 | 188.6 | 8.61 | 50.4 | 135.4 | 1.97 | 1.24 | 0.72 | 0.00 | 1.03 |
| TD-ACO-CA + TD-LS | 231.22 | 233.99 | 184.9 | 8.46 | 49.4 | 132.8 | 1.97 | 1.24 | 0.72 | 0.00 | 0.90 |
| LG-ACO | 237.76 | 240.28 | 189.8 | 8.70 | 51.8 | 139.2 | 1.97 | 1.18 | 0.79 | 0.01 | 0.80 |
| LG-ACO + TD-LS | 233.29 | 235.59 | 183.9 | 8.47 | 49.9 | 134.1 | 1.97 | 1.18 | 0.79 | 0.03 | 0.51 |
| PyVRP | 229.41 | 232.10 | 181.8 | 8.37 | 48.9 | 131.4 | 1.97 | 1.27 | 0.70 | 0.00 | 0.07 |
| PyVRP + TD-LS | 228.37 | 231.00 | 181.8 | 8.35 | 48.3 | 129.8 | 1.97 | 1.27 | 0.70 | 0.00 | 0.07 |
| PyVRP long | 229.33 | 231.98 | 181.7 | 8.37 | 48.8 | 131.2 | 1.97 | 1.27 | 0.70 | 0.00 | – |
| PyVRP long + TD-LS | 228.36 | 230.99 | 181.7 | 8.35 | 48.2 | 129.7 | 1.97 | 1.27 | 0.70 | 0.00 | – |

**n = 50**

| Method | Realized cost | Planning cost | Distance km | Duration h | Fuel L | CO₂ kg | Vehicles | Light | Medium | Late routes / run | seed CV % (realized) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | 583.87 | 591.07 | 448.5 | 21.19 | 115.4 | 310.2 | 5.47 | 4.00 | 1.47 | 0.00 | – |
| Greedy NN + TD-LS | 452.47 | 456.93 | 323.0 | 16.48 | 92.7 | 249.2 | 3.53 | 1.07 | 2.47 | 0.00 | – |
| TD-ACO | 484.42 | 490.56 | 362.1 | 17.92 | 100.4 | 270.0 | 4.00 | 2.07 | 1.93 | 0.02 | 1.87 |
| TD-ACO + TD-LS | 447.51 | 452.32 | 314.7 | 16.11 | 88.5 | 238.1 | 3.74 | 1.56 | 2.19 | 0.00 | 2.87 |
| TD-ACO-CA | 451.87 | 457.51 | 334.7 | 16.92 | 97.9 | 263.3 | 3.10 | 0.27 | 2.83 | 0.01 | 2.18 |
| TD-ACO-CA + TD-LS | 430.71 | 435.78 | 304.9 | 15.77 | 89.3 | 240.0 | 3.10 | 0.27 | 2.83 | 0.00 | 1.81 |
| LG-ACO | 435.26 | 441.29 | 310.3 | 15.96 | 92.0 | 247.5 | 3.07 | 0.20 | 2.87 | 0.00 | 1.06 |
| LG-ACO + TD-LS | 424.23 | 429.06 | 296.4 | 15.44 | 87.1 | 234.1 | 3.07 | 0.20 | 2.87 | 0.01 | 0.85 |
| PyVRP | 420.78 | 426.22 | 287.8 | 15.09 | 86.2 | 231.8 | 3.09 | 0.24 | 2.84 | 0.00 | 0.79 |
| PyVRP + TD-LS | 418.13 | 423.09 | 287.5 | 15.08 | 84.4 | 226.9 | 3.09 | 0.24 | 2.84 | 0.00 | 0.71 |
| PyVRP long | 417.93 | 423.06 | 284.3 | 15.02 | 85.0 | 228.5 | 3.07 | 0.20 | 2.87 | 0.00 | – |
| PyVRP long + TD-LS | 415.94 | 420.73 | 284.2 | 14.98 | 83.7 | 225.2 | 3.07 | 0.20 | 2.87 | 0.00 | – |

**n = 100**

| Method | Realized cost | Planning cost | Distance km | Duration h | Fuel L | CO₂ kg | Vehicles | Light | Medium | Late routes / run | seed CV % (realized) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy NN | 1061.64 | 1072.35 | 807.2 | 38.63 | 207.5 | 558.0 | 10.20 | 8.00 | 2.20 | 0.10 | – |
| Greedy NN + TD-LS | 791.32 | 797.67 | 509.5 | 27.71 | 149.2 | 401.2 | 6.33 | 0.90 | 5.43 | 0.03 | – |
| TD-ACO | 919.82 | 929.55 | 664.1 | 33.66 | 183.3 | 492.9 | 8.09 | 4.82 | 3.27 | 0.02 | 1.94 |
| TD-ACO + TD-LS | 793.34 | 800.60 | 516.5 | 28.00 | 149.1 | 400.9 | 6.66 | 1.97 | 4.69 | 0.01 | 2.22 |
| TD-ACO-CA | 838.36 | 847.33 | 590.9 | 30.91 | 173.2 | 465.7 | 6.09 | 0.74 | 5.34 | 0.02 | 1.50 |
| TD-ACO-CA + TD-LS | 773.76 | 780.73 | 500.9 | 27.41 | 147.2 | 395.8 | 6.07 | 0.70 | 5.37 | 0.00 | 1.91 |
| LG-ACO | 774.96 | 782.68 | 498.7 | 27.36 | 148.4 | 399.2 | 6.03 | 0.60 | 5.43 | 0.00 | 1.08 |
| LG-ACO + TD-LS | 750.39 | 756.96 | 466.1 | 26.09 | 138.1 | 371.4 | 6.03 | 0.60 | 5.43 | 0.00 | 1.00 |
| PyVRP | 739.43 | 746.60 | 446.8 | 25.35 | 134.4 | 361.5 | 6.08 | 0.74 | 5.33 | 0.00 | 0.48 |
| PyVRP + TD-LS | 734.55 | 741.63 | 446.5 | 25.27 | 131.4 | 353.3 | 6.08 | 0.74 | 5.33 | 0.00 | 0.50 |
| PyVRP long | 734.65 | 740.86 | 442.0 | 25.20 | 133.2 | 358.1 | 6.03 | 0.70 | 5.33 | 0.00 | – |
| PyVRP long + TD-LS | 729.49 | 736.52 | 441.9 | 25.08 | 130.1 | 350.0 | 6.03 | 0.70 | 5.33 | 0.00 | – |

## 5. Secondary comparisons (realized cost; unadjusted p-values)

Relative difference = 100 · (candidate − reference) / reference; negative = candidate cheaper.

| candidate | reference | n | mean diff % | 95 % CI | Wilcoxon p | W/T/L |
|---|---|---|---|---|---|---|
| LG-ACO + TD-LS | TD-ACO + TD-LS | 20 | +0.81 | [-0.10, +1.91] | 0.2941 | 14/1/15 |
| LG-ACO + TD-LS | TD-ACO + TD-LS | all | -3.24 | [-4.03, -2.43] | 1.32e-10 | 74/1/15 |
| LG-ACO + TD-LS | TD-ACO-CA + TD-LS | 20 | +0.88 | [-0.03, +1.97] | 0.1909 | 13/0/17 |
| LG-ACO + TD-LS | TD-ACO-CA + TD-LS | all | -1.20 | [-1.73, -0.64] | 5.03e-08 | 70/0/20 |
| LG-ACO + TD-LS | PyVRP + TD-LS | 20 | +2.13 | [+1.27, +3.18] | 4.92e-07 | 3/3/24 |
| LG-ACO + TD-LS | PyVRP + TD-LS | all | +1.92 | [+1.54, +2.33] | 1.49e-15 | 4/3/83 |
| LG-ACO | PyVRP + TD-LS | 20 | +4.16 | [+3.05, +5.32] | 1.86e-09 | 0/0/30 |
| LG-ACO | PyVRP + TD-LS | 50 | +4.11 | [+3.54, +4.74] | 1.86e-09 | 0/0/30 |
| LG-ACO | PyVRP + TD-LS | 100 | +5.51 | [+5.02, +6.01] | 1.86e-09 | 0/0/30 |
| LG-ACO | PyVRP | 20 | +3.69 | [+2.55, +4.88] | 6.15e-08 | 1/0/29 |
| LG-ACO | PyVRP | 50 | +3.46 | [+2.87, +4.09] | 1.86e-09 | 0/0/30 |
| LG-ACO | PyVRP | 100 | +4.81 | [+4.32, +5.31] | 1.86e-09 | 0/0/30 |
| LG-ACO + TD-LS | PyVRP long + TD-LS | 20 | +2.13 | [+1.28, +3.17] | 3.73e-07 | 3/3/24 |
| LG-ACO + TD-LS | PyVRP long + TD-LS | 50 | +2.00 | [+1.57, +2.47] | 1.86e-09 | 0/0/30 |
| LG-ACO + TD-LS | PyVRP long + TD-LS | 100 | +2.87 | [+2.48, +3.26] | 1.86e-09 | 0/0/30 |
| PyVRP + TD-LS | PyVRP long + TD-LS | 20 | +0.00 | [-0.09, +0.08] | – | 2/27/1 |
| PyVRP + TD-LS | PyVRP long + TD-LS | 50 | +0.52 | [+0.28, +0.80] | 4.57e-06 | 3/3/24 |
| PyVRP + TD-LS | PyVRP long + TD-LS | 100 | +0.69 | [+0.46, +0.96] | 2.61e-08 | 2/1/27 |
| LG-ACO + TD-LS | Greedy NN + TD-LS | 20 | -3.43 | [-5.19, -1.92] | 6.29e-05 | 25/0/5 |
| LG-ACO + TD-LS | Greedy NN + TD-LS | 50 | -6.09 | [-7.47, -4.78] | 5.59e-09 | 29/0/1 |
| LG-ACO + TD-LS | Greedy NN + TD-LS | 100 | -5.03 | [-6.22, -3.91] | 1.86e-09 | 30/0/0 |
| LG-ACO + TD-LS | LG-ACO | 20 | -1.91 | [-2.73, -1.23] | 3.73e-09 | 29/1/0 |
| LG-ACO + TD-LS | LG-ACO | 50 | -2.53 | [-2.93, -2.11] | 1.86e-09 | 30/0/0 |
| LG-ACO + TD-LS | LG-ACO | 100 | -3.16 | [-3.57, -2.75] | 1.86e-09 | 30/0/0 |
| TD-ACO + TD-LS | TD-ACO | 20 | -1.90 | [-2.50, -1.36] | 1.86e-09 | 30/0/0 |
| TD-ACO + TD-LS | TD-ACO | 50 | -7.55 | [-8.56, -6.54] | 1.86e-09 | 30/0/0 |
| TD-ACO + TD-LS | TD-ACO | 100 | -13.70 | [-14.75, -12.63] | 1.86e-09 | 30/0/0 |
| TD-ACO-CA + TD-LS | TD-ACO-CA | 20 | -1.12 | [-1.60, -0.67] | 3.73e-08 | 27/2/1 |
| TD-ACO-CA + TD-LS | TD-ACO-CA | 50 | -4.65 | [-5.30, -3.94] | 1.86e-09 | 30/0/0 |
| TD-ACO-CA + TD-LS | TD-ACO-CA | 100 | -7.67 | [-8.40, -6.89] | 1.86e-09 | 30/0/0 |
| PyVRP + TD-LS | PyVRP | 20 | -0.45 | [-0.69, -0.23] | 8.35e-04 | 20/4/6 |
| PyVRP + TD-LS | PyVRP | 50 | -0.63 | [-0.90, -0.36] | 1.86e-09 | 30/0/0 |
| PyVRP + TD-LS | PyVRP | 100 | -0.66 | [-0.84, -0.48] | 1.86e-09 | 30/0/0 |
| Greedy NN + TD-LS | Greedy NN | 20 | -17.10 | [-19.11, -15.09] | 1.86e-09 | 30/0/0 |
| Greedy NN + TD-LS | Greedy NN | 50 | -22.20 | [-24.00, -20.45] | 1.86e-09 | 30/0/0 |
| Greedy NN + TD-LS | Greedy NN | 100 | -25.38 | [-26.76, -23.84] | 1.86e-09 | 30/0/0 |
| LG-ACO | TD-ACO | 20 | +0.86 | [-0.41, +2.21] | 0.9032 | 18/0/12 |
| LG-ACO | TD-ACO | 50 | -10.09 | [-10.88, -9.22] | 1.86e-09 | 30/0/0 |
| LG-ACO | TD-ACO | 100 | -15.70 | [-16.35, -15.03] | 1.86e-09 | 30/0/0 |

## 6. Other outcomes of the primary pairs (pooled n = 50 and 100; secondary, unadjusted)

| pair | outcome | mean diff % | 95 % CI | Wilcoxon p | W/T/L |
|---|---|---|---|---|---|
| LG-ACO + TD-LS vs TD-ACO + TD-LS | cost | -5.27 | [-5.88, -4.61] | 1.63e-11 | 60/0/0 |
| LG-ACO + TD-LS vs TD-ACO + TD-LS | dist | -7.69 | [-8.85, -6.45] | 1.80e-11 | 59/0/1 |
| LG-ACO + TD-LS vs TD-ACO + TD-LS | dur | -5.41 | [-6.25, -4.50] | 1.71e-11 | 59/0/1 |
| LG-ACO + TD-LS vs TD-ACO + TD-LS | fuel | -4.46 | [-5.73, -3.08] | 4.15e-08 | 49/0/11 |
| LG-ACO + TD-LS vs TD-ACO + TD-LS | co2 | -4.46 | [-5.73, -3.08] | 4.15e-08 | 49/0/11 |
| LG-ACO + TD-LS vs TD-ACO + TD-LS | nveh | -13.16 | [-15.47, -10.43] | 9.12e-10 | 49/11/0 |
| LG-ACO + TD-LS vs TD-ACO + TD-LS | n_late | -100.00 | [–, –] | – | 1/0/0 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | cost | -2.24 | [-2.70, -1.76] | 3.13e-11 | 57/0/3 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | dist | -4.79 | [-5.78, -3.71] | 4.22e-11 | 56/0/4 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | dur | -3.43 | [-4.15, -2.67] | 3.64e-11 | 57/0/3 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | fuel | -4.28 | [-5.21, -3.25] | 2.01e-10 | 55/0/5 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | co2 | -4.28 | [-5.21, -3.25] | 2.01e-10 | 55/0/5 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | nveh | -0.75 | [-1.60, -0.09] | – | 5/55/0 |
| LG-ACO + TD-LS vs TD-ACO-CA + TD-LS | n_late | – | [–, –] | – | 0/0/0 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | cost | +1.82 | [+1.49, +2.17] | 1.99e-11 | 1/0/59 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | dist | +3.79 | [+3.16, +4.49] | 1.90e-11 | 1/0/59 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | dur | +2.83 | [+2.32, +3.38] | 2.44e-11 | 2/0/58 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | fuel | +4.18 | [+3.47, +4.93] | 1.90e-11 | 2/0/58 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | co2 | +4.18 | [+3.47, +4.93] | 1.90e-11 | 2/0/58 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | nveh | -0.68 | [-1.45, -0.09] | – | 5/55/0 |
| LG-ACO + TD-LS vs PyVRP + TD-LS | n_late | – | [–, –] | – | 0/0/0 |

(For late routes and vehicles the relative difference is undefined when the reference is 0; such instances are dropped from that row and counted in `missing` in `analysis_strong.json`.)

## 7. Runtime (seconds; medians over runs; CPU / wall)

Tensor construction (shared by all methods of an instance) is reported separately. Total = inference + search + TD-LS.

| Method | n | inference | search | TD-LS | total CPU / wall |
|---|---|---|---|---|---|
| Greedy NN | 20 | 0.000 / 0.000 | 0.02 / 0.01 | – / – | 0.02 / 0.01 |
| Greedy NN | 50 | 0.000 / 0.000 | 0.03 / 0.03 | – / – | 0.03 / 0.03 |
| Greedy NN | 100 | 0.000 / 0.000 | 0.06 / 0.06 | – / – | 0.06 / 0.06 |
| Greedy NN + TD-LS | 20 | 0.000 / 0.000 | 0.02 / 0.01 | 0.21 / 0.24 | 0.23 / 0.26 |
| Greedy NN + TD-LS | 50 | 0.000 / 0.000 | 0.03 / 0.03 | 0.96 / 1.03 | 0.99 / 1.06 |
| Greedy NN + TD-LS | 100 | 0.000 / 0.000 | 0.06 / 0.06 | 4.12 / 4.66 | 4.19 / 4.72 |
| TD-ACO | 20 | 0.000 / 0.000 | 2.27 / 2.45 | – / – | 2.27 / 2.45 |
| TD-ACO | 50 | 0.000 / 0.000 | 7.94 / 8.34 | – / – | 7.94 / 8.34 |
| TD-ACO | 100 | 0.000 / 0.000 | 24.48 / 25.90 | – / – | 24.48 / 25.90 |
| TD-ACO + TD-LS | 20 | 0.000 / 0.000 | 2.27 / 2.45 | 0.09 / 0.10 | 2.36 / 2.58 |
| TD-ACO + TD-LS | 50 | 0.000 / 0.000 | 7.94 / 8.34 | 0.51 / 0.53 | 8.48 / 8.95 |
| TD-ACO + TD-LS | 100 | 0.000 / 0.000 | 24.48 / 25.90 | 2.60 / 2.81 | 27.16 / 28.52 |
| TD-ACO-CA | 20 | 0.000 / 0.000 | 2.36 / 2.57 | – / – | 2.36 / 2.57 |
| TD-ACO-CA | 50 | 0.000 / 0.000 | 8.21 / 8.57 | – / – | 8.21 / 8.57 |
| TD-ACO-CA | 100 | 0.000 / 0.000 | 25.13 / 26.69 | – / – | 25.13 / 26.69 |
| TD-ACO-CA + TD-LS | 20 | 0.000 / 0.000 | 2.36 / 2.57 | 0.08 / 0.09 | 2.45 / 2.67 |
| TD-ACO-CA + TD-LS | 50 | 0.000 / 0.000 | 8.21 / 8.57 | 0.45 / 0.50 | 8.69 / 9.15 |
| TD-ACO-CA + TD-LS | 100 | 0.000 / 0.000 | 25.13 / 26.69 | 1.93 / 2.09 | 27.22 / 28.92 |
| LG-ACO | 20 | 0.000 / 0.005 | 2.26 / 2.42 | – / – | 2.27 / 2.43 |
| LG-ACO | 50 | 0.016 / 0.013 | 7.92 / 8.26 | – / – | 7.94 / 8.28 |
| LG-ACO | 100 | 0.047 / 0.044 | 24.84 / 26.19 | – / – | 24.89 / 26.23 |
| LG-ACO + TD-LS | 20 | 0.000 / 0.005 | 2.26 / 2.42 | 0.09 / 0.10 | 2.36 / 2.56 |
| LG-ACO + TD-LS | 50 | 0.016 / 0.013 | 7.92 / 8.26 | 0.30 / 0.30 | 8.25 / 8.62 |
| LG-ACO + TD-LS | 100 | 0.047 / 0.044 | 24.84 / 26.19 | 1.05 / 1.14 | 26.02 / 27.62 |
| PyVRP | 20 | 0.000 / 0.000 | 2.23 / 2.38 | – / – | 2.23 / 2.38 |
| PyVRP | 50 | 0.000 / 0.000 | 7.76 / 8.31 | – / – | 7.76 / 8.31 |
| PyVRP | 100 | 0.000 / 0.000 | 25.45 / 27.20 | – / – | 25.45 / 27.20 |
| PyVRP + TD-LS | 20 | 0.000 / 0.000 | 2.23 / 2.38 | 0.06 / 0.08 | 2.30 / 2.45 |
| PyVRP + TD-LS | 50 | 0.000 / 0.000 | 7.76 / 8.31 | 0.17 / 0.17 | 7.91 / 8.49 |
| PyVRP + TD-LS | 100 | 0.000 / 0.000 | 25.45 / 27.20 | 0.47 / 0.49 | 25.89 / 27.60 |
| PyVRP long | 20 | 0.000 / 0.000 | 23.57 / 25.78 | – / – | 23.57 / 25.78 |
| PyVRP long | 50 | 0.000 / 0.000 | 86.52 / 90.12 | – / – | 86.52 / 90.12 |
| PyVRP long | 100 | 0.000 / 0.000 | 276.19 / 293.17 | – / – | 276.19 / 293.17 |
| PyVRP long + TD-LS | 20 | 0.000 / 0.000 | 23.57 / 25.78 | 0.08 / 0.07 | 23.63 / 25.84 |
| PyVRP long + TD-LS | 50 | 0.000 / 0.000 | 86.52 / 90.12 | 0.17 / 0.17 | 86.72 / 90.28 |
| PyVRP long + TD-LS | 100 | 0.000 / 0.000 | 276.19 / 293.17 | 0.45 / 0.49 | 276.69 / 293.69 |

Tensor construction: median 1.43 s CPU / 1.53 s wall per instance.

Paired compute ratio on the test runs (reported only): PyVRP search (all margin attempts) / LG-ACO + TD-LS total, same instance and seed index, same worker; median over seeds per instance.

| n | median ratio CPU (min–max over instances) | instances within ±15 % | median ratio wall |
|---|---|---|---|
| 20 | 0.924 (0.684–1.720) | 24/30 | 0.927 |
| 50 | 0.997 (0.826–1.119) | 29/30 | 0.995 |
| 100 | 0.981 (0.888–1.176) | 29/30 | 0.986 |

## 8. PyVRP: static objective vs exact evaluation, own TD-LS, long budget

| method | n | static objective vs exact planning cost of the same plan, mean % (min / max) | margin used (counts) |
|---|---|---|---|
| PyVRP | 20 | +0.73 (-1.73 / +2.37) | {0.0: 90} |
| PyVRP | 50 | +0.28 (-1.55 / +1.86) | {0.0: 90} |
| PyVRP | 100 | +0.12 (-1.38 / +1.20) | {0.0: 90} |
| PyVRP long | 20 | +0.77 (-1.73 / +2.37) | {0.0: 30} |
| PyVRP long | 50 | +0.41 (-1.31 / +1.79) | {0.0: 30} |
| PyVRP long | 100 | +0.16 (-1.47 / +1.23) | {0.0: 30} |

Effect of PyVRP's own TD-LS and of a 10× budget: see §5 rows 'PyVRP + TD-LS vs PyVRP' and 'PyVRP + TD-LS vs PyVRP long + TD-LS'.

## 9. Reproduction of `results/benchmark.csv` by the colony re-runs

| method | runs | matched in benchmark.csv | max abs diff planning cost | max abs diff realized cost |
|---|---|---|---|---|
| Greedy NN | 90 | 90 | 4.55e-13 | 0.00e+00 |
| TD-ACO | 270 | 270 | 4.55e-13 | 0.00e+00 |
| TD-ACO-CA | 270 | 270 | 4.55e-13 | 0.00e+00 |
| LG-ACO | 270 | 270 | 3.41e-13 | 0.00e+00 |

## 9b. Standby interruption and re-run of the affected instances

During run 1 the laptop entered Windows Modern Standby (lid closed, idle timeout, battery-drain budget) 15:16–21:26 and 21:56–07:24. Suspended processes accumulate no CPU time, and the methods are deterministic, so costs, plans and CPU times are unaffected; wall-clock times of runs in progress are not. Rule fixed before the results were analysed: an instance is affected if any of its runs has wall − CPU > 300 s (all other instances ≤ 136 s). Affected: 8 instances (d3_evening_n100_s0, d3_evening_n50_s1, d3_midday_n100_s0, d3_midday_n50_s1, d3_morning_n100_s0, d4_midday_n50_s1, d4_morning_n100_s0, d4_morning_n50_s1); they were re-run with the identical frozen configuration (rerun of 8 standby-affected instances; start 2026-12-10T08:41:51; frozen_config.json sha256 1FF7D19D7121E5B2033E039AB260BC6B7AFAC26D787187B902F52B2F3D2527FB; end 2026-12-10T08:57:13; exit code 0). Run-1 outputs are preserved in `test_run1_standby_affected/`.

* Rows compared: 224 of 224 run-1 rows of the affected instances.
* max |re-run − run 1| plan_cost: 0.00e+00
* max |re-run − run 1| cost: 0.00e+00
* max |re-run − run 1| nveh: 0.00e+00
* max |re-run − run 1| fuel: 0.00e+00
* CPU total, re-run / run 1 (median over rows): 1.083; max wall − CPU in the re-run: 21 s.

PyVRP printed 2 `PenaltyBoundWarning` messages (its internal penalty parameter reached its bound during the search); every final PyVRP solution was feasible for its static model and under the exact evaluator (§2).

## 10. Integrity

* Frozen configuration unchanged during the test run: yes (sha256).
* Tracked source and original results (`results`, `lgaco`, `cache`, `scripts`, `tests`): no modifications.
* Manuscript, supplement, response letter, tables and figures (35 files): none modified since this experiment started.
* Every run is in `strong.csv` (per instance, method and seed, with CPU and wall timings and the worker core); final routes in `strong_routes.pkl`; per-instance raw results in `test_cache/`; logs in `logs/test*.log`. No run was excluded; infeasible or failed runs are listed in §2 and enter the comparisons as missing instances (counts in §3).

