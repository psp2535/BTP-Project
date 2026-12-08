"""Central configuration for the revised experiments.

Every constant used by the paper lives here so that the manuscript tables can be
checked against a single file.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------- paths
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REV_DIR = os.path.dirname(PKG_DIR)
REPO_DIR = os.path.dirname(REV_DIR)
RAW_DIR = os.path.join(REPO_DIR, "release", "taxi_log_2008_by_id")
CACHE_DIR = os.path.join(REV_DIR, "cache")
RESULTS_DIR = os.path.join(REV_DIR, "results")
FIG_DIR = os.path.join(REV_DIR, "figures")

# --------------------------------------------------------------------------- study area
# Same bounding box and 30 x 30 partition as the original pipeline.
BBOX = (39.5, 116.0, 40.3, 116.8)  # min_lat, min_lon, max_lat, max_lon
N_ROWS, N_COLS = 30, 30

# --------------------------------------------------------------------------- calendar
# T-Drive spans 2008-02-02 13:30 .. 2008-02-08 17:39 (Beijing local time).
DAYS = ["2008-02-02", "2008-02-03", "2008-02-04", "2008-02-05",
        "2008-02-06", "2008-02-07", "2008-02-08"]
N_DAYS, N_HOURS = len(DAYS), 24
# Rolling-origin protocol: models that are trained once (GNN embedding, learned
# heuristic) only see DEV_DAYS; every traffic statistic and the TCFMu forecaster
# used on a test day are fitted on the days strictly before that day.
DEV_DAYS = [0, 1, 2]        # Feb 2 (from 13:30), Feb 3, Feb 4
TEST_DAYS = [3, 4, 5, 6]    # Feb 5, Feb 6, Feb 7, Feb 8 (until 17:39)
# dispatch scenarios (day index, issue hour): the fleet leaves at the end of the
# issue hour, i.e. at 08:00, 12:00 or 16:00.  Feb 8 is observed until 17:00, so
# only the morning dispatch has a complete realised 8 h window.
DISPATCH_ISSUE_HOURS = {"morning": 7, "midday": 11, "evening": 15}
TEST_SCENARIOS = [(d, p) for d in (3, 4, 5) for p in ("morning", "midday", "evening")] + [(6, "morning")]
DEV_SCENARIOS = [(0, "evening"), (1, "morning"), (1, "midday"), (1, "evening"),
                 (2, "morning"), (2, "midday"), (2, "evening")]
LAST_VALID_ABS_HOUR = 6 * 24 + 16   # last fully observed hour: Feb 8, 16:00-17:00
FIRST_VALID_ABS_HOUR = 14           # first fully observed hour: Feb 2, 14:00-15:00

# --------------------------------------------------------------------------- trajectory cleaning
MIN_DT_S, MAX_DT_S = 20.0, 600.0     # admissible gap between consecutive fixes
MIN_SPEED_KMH, MAX_SPEED_KMH = 2.0, 120.0  # drop parked taxis and GPS jumps
MIN_OBS_CELL_HOUR = 5                # segments needed for a cell-hour speed estimate
ACTIVE_MIN_COVERAGE = 0.80           # share of daytime cell-hours that must be observed
DAYTIME_HOURS = list(range(6, 23))   # hours used for the coverage criterion

# --------------------------------------------------------------------------- congestion states
# Speed performance index r = v / v_ff with v_ff the 95th percentile of the
# hourly space-mean speeds of a cell on the training days.
FF_PERCENTILE = 95.0
CONG_THRESHOLDS = (0.60, 0.80)   # r < 0.60 congested, 0.60 <= r < 0.80 moderate, else free flow
CLASS_NAMES = ["FreeFlow", "Moderate", "Congested"]  # class ids 0, 1, 2
MAX_HORIZON = 8                  # forecast horizons 1..8 h

# --------------------------------------------------------------------------- vehicles (CMEM)
# All values below were copied from Koc, Bektas, Jabali & Laporte, "The fleet
# size and mix pollution-routing problem", Transp. Res. Part B 70 (2014)
# 239-254 (Table 1: common parameters, Table 2: vehicle-specific parameters),
# checked against the CIRRELT-2014-26 working-paper version.
CMEM_COMMON = dict(
    xi=1.0,          # fuel-to-air mass ratio
    g=9.81,          # gravitational constant (m/s^2)
    rho=1.2041,      # air density (kg/m^3)
    c_r=0.01,        # coefficient of rolling resistance
    eta=0.45,        # efficiency parameter for diesel engines
    kappa=44.0,      # heating value of a typical diesel fuel (kJ/g)
    psi=737.0,       # conversion factor (g/s to L/s)
    accel=0.0,       # acceleration (m/s^2)
    grade=0.0,       # road angle (rad)
)
VEHICLE_CLASSES = {
    # light duty (L)
    "LDV": dict(curb_kg=4672.0, cap_kg=2585.0, fixed=41.68, k=0.25, N=39.0, V=2.77,
                c_d=0.6, A=9.0, n_tf=0.40),
    # medium duty (M)
    "MDV": dict(curb_kg=6328.0, cap_kg=5080.0, fixed=59.90, k=0.20, N=33.0, V=5.00,
                c_d=0.6, A=9.0, n_tf=0.45),
}
CLASS_ORDER = ["LDV", "MDV"]
# Tank-to-wheel emission factor for diesel: 10,180 g CO2 per US gallon (U.S. EPA,
# "Greenhouse Gas Emissions from a Typical Passenger Vehicle", EPA-420-F-18-008)
# = 2.689 kg CO2 per litre. Emissions are always reported as model-derived estimates.
CO2_KG_PER_L = 10.180 / 3.785411784

# --------------------------------------------------------------------------- objective
C_FUEL = 1.4             # fuel and CO2 emissions cost (GBP/L), Koc et al. Table 1
C_DRIVER = 0.0022        # driver wage (GBP/s), Koc et al. Table 1
SERVICE_S = 300.0        # service time per customer (s)
T_MAX_S = 8 * 3600.0     # maximum route duration (s)
UNSERVED_PENALTY = 1.0e4 # objective penalty per unserved customer

# --------------------------------------------------------------------------- time-dependent tensors
SLOT_S = 1800.0          # departure-time sampling of terminal-to-terminal profiles
N_SLOTS = int(T_MAX_S / SLOT_S) + 1   # 17 samples cover the 8 h horizon

# --------------------------------------------------------------------------- ACO defaults
# beta, q0, rho, tau_min and the update rule were selected by the grid study of
# scripts/02_tune_aco.py on development-day instances (results/tune_aco_a.csv).
ACO = dict(n_ants=20, n_iters=100, alpha=1.0, beta=4.0, q0=0.5,
           rho=0.2, xi=0.1, tau0=1.0, tau_min=0.02, bsf_every=1, update="mmas", deposit=2.0)
# strength of the learned visibility correction at inference (phi is multiplied by it);
# selected on the 21 validation instances among {0.25, 0.5, 0.75, 1.0} (results/val_policy_gnn_s0_m*.csv)
LG_STRENGTH = 0.5

FLEET_SLACK = 1.5       # fleet capacity = FLEET_SLACK x total demand (split over depots and classes)
DEMAND_RANGE = (50.0, 500.0)   # customer demand (kg), uniform

SEED = 20260
