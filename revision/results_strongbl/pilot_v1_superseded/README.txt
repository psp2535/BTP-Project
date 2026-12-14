Pilot v1 (superseded, kept for transparency; do not use).
Defect: PyVRP budget calibration. The 1,000-iteration wall-clock speed probe (phase 2, from the
first, crashed pilot attempt) ran under CPU contention (wall = 2.3-4.6 x CPU) and ignored PyVRP's
fixed start-up cost. The budget-matched iterations (900/1300/2800) therefore gave PyVRP about
0.39/1.5/3.4 s instead of the LG-ACO + TD-LS target 1.97/6.9/19.7 s, i.e. about one fifth of its
budget, and the aggregation/margin were selected at that budget. This favoured LG-ACO.
Pilot v2 recalibrates on CPU time with a two-point fit and checks the realized budget.
Phase-1 results (colonies, greedy, TD-LS; pilot_runs.csv) do not depend on the budget and are reused.

Pilot v2a (stopped during phase 3, 2026-12-09; do not use).
The CPU-time calibration (unpinned, 4 workers) was still affected by contention: wall/CPU up to 5.9,
and CPU per iteration 1.5-1.9 ms on contended vs 0.77-1.06 ms on clean n = 100 runs. Cause: the
i7-1250U is a hybrid CPU (logical CPUs 0-3 performance cores, 4-11 efficiency cores at about half
speed), so unpinned CPU time depends on the core type, and the laptop was in interactive use.
Files: pilot_v2a_stopped.log, pilot_pyvrp_speed_v2a_stopped.csv, pilot_cache_v2a_stopped/.
Pilot v2 (final): every worker pinned to its own efficiency core; paired calibration and paired
budget verification (LG-ACO + TD-LS and PyVRP back to back in the same pinned process).
pilot_runs.csv here = phase-1 results of v1 (unpinned timings; costs are deterministic and reproduced).
