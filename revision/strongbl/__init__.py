"""Stronger-baseline experiment (E1) for the revised T-ITS manuscript.

This package is separate from `lgaco/` and only *reads* it: no existing source,
data or result file is modified.  All outputs go to `revision/results_strongbl/`.

Modules
-------
common       loading of the shared context and exact replication of the
             benchmark's instance/planner/seed conventions (scripts/06_benchmark.py)
tdeval       exact planning-cost evaluator of a fleet plan (the colony's own accounting)
tdls         fleet-level, time-dependent local search (variable neighbourhood descent)
pyvrp_model  static approximation of an instance for PyVRP 0.14.1 and back-conversion
"""
