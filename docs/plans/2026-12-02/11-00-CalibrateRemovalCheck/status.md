Status: active

## Done
- Part 1 rule written and committed before computing (2 Dec).
- Part 1: lead passes for GRU-D (ff) and GRU add-back, not for GRU (ff), ODE-RNN (opposite sign),
  GRU-D/ODE-RNN add-back. Disagrees with Δmask across architectures.
- Part 2 (GRU, 60 runs): truth 0 -> 0.165 (ff all); Δmask ff 0.006 -> 0.069, add-back
  0.050 -> 0.135; M2 about 0 at every strength; lead detects (saturates from s = 1.5); snapshot
  reference leaks a draw-count habit (0.095 rule-off loss at s = 2).
  Results: results/rq2_redesign/README.md, planted_calibration.csv.

## Next
- Optional: same plant for GRU-D and ODE-RNN (120 runs) to calibrate the lead across
  architectures; sepsis plant to calibrate thinning (not defined for mortality).
- Group: M2 reported as a check that cannot detect a planted habit.
