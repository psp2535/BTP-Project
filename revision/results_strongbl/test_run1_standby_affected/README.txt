Test run 1 (2026-12-09 15:02 - 2026-12-10 08:40), complete: 90 instances, 2,520 rows (strong_run1.csv).
The laptop entered Windows Modern Standby (lid / idle timeout / battery-drain budget) 15:16-21:26 and
21:56-07:24. Runs in progress were suspended; their CPU time and all costs and plans are unaffected,
but their wall-clock times include the standby.
Rule (stated before the results were analysed): an instance is standby-affected if any of its runs has
wall - CPU > 300 s (all other instances: <= 136 s). Affected: 8 instances (test_cache/ here).
Action: only these 8 instances were re-run with the identical frozen configuration, to obtain valid
wall-clock times; the re-run must reproduce the plans and costs exactly (checked in the test report).
strong.csv in the parent folder = run 1 with the 8 instances replaced by their re-runs.
Nothing else was changed or excluded.
