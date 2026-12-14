"""Constants of the stronger-baseline experiment.

Candidate values are fixed here in advance; the validation pilot
(scripts/20a_strong_pilot.py) selects among them using the 21 validation
instances only and writes the frozen choice to results_strongbl/frozen_config.json.
The test run (scripts/20_strong_baselines.py) reads only the frozen file.
"""

# ---- local search
K_CANDIDATES = (10, 20)          # granular neighbourhood sizes; K = 10 unless K = 20 changes the mean cost by >= 0.1 %
K_RULE_THRESHOLD = 0.1           # percent

# ---- PyVRP static approximation
AGG_CANDIDATES = ("slot0", "mean17", "mean8")
MARGINS = (0.0, 0.025, 0.05, 0.075, 0.10)   # shift_duration = T_max (1 - margin); escalation order on infeasibility
FEASIBLE_SHARE = 0.95            # smallest starting margin with >= 95 % TD-feasible validation plans at first solve
# PyVRP budget calibration.  Pilot v1 used one 1,000-iteration wall-clock probe; that probe ran under CPU
# contention (wall = 2.3-4.6 x CPU), on unpinned cores of a hybrid CPU, and ignored PyVRP's fixed start-up
# cost, so it under-budgeted PyVRP by about 5x.  v2: paired calibration in pinned workers - on every
# validation instance LG-ACO + TD-LS and PyVRP at two iteration counts run back to back in the same process
# (CALIB_REPS times, alternating order); PyVRP CPU (build + solve) = a + b * iterations; instance iterations
# = (LG-ACO + TD-LS CPU - a) / b; per size the median, rounded to 100.  A paired verification run then checks
# the median ratio PyVRP CPU / LG-ACO + TD-LS CPU for every size and aggregation.
PV_CALIB_ITERS = (1000, 8000)
CALIB_REPS = 2
PV_BUDGET_TOLERANCE = 0.15       # |median paired ratio - 1| above this for any size/aggregation = failure
PV_LONG_FACTOR = 10              # long-budget reference R5 = 10 x the budget-matched iterations
PV_MIN_ITERS = 100

# ---- seeds
COLONY_SEEDS = (0, 1, 2)         # ACO seeds (convention of 06_benchmark: 1000 * instance seed + s)
PYVRP_SEEDS = (0, 1, 2)

# ---- optional arm O2 (local search inside every colony iteration)
O2_MAX_LS_SECONDS_N100 = 0.3     # run O2 only if the median LS call at n = 100 is below this (design document)

# ---- sizes
SIZES = (20, 50, 100)
