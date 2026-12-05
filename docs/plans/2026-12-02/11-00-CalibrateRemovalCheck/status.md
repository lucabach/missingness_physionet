Status: active

## Done
- Part 1 rule written and committed before computing (2 Dec).
- Part 1: lead passes for GRU-D (ff) and GRU add-back, not for GRU (ff), ODE-RNN (opposite sign),
  GRU-D/ODE-RNN add-back. Disagrees with Δmask across architectures.
- Part 2 (GRU, 60 runs): truth 0 -> 0.165 (ff all); Δmask ff 0.006 -> 0.069, add-back
  0.050 -> 0.135; M2 about 0 at every strength; lead detects (saturates from s = 1.5); snapshot
  reference leaks a draw-count habit (0.095 rule-off loss at s = 2).
  Results: results/rq2_redesign/README.md, planted_calibration.csv.

- GRU-D and ODE-RNN plant (120 runs): same as GRU. Lead, Δmask track the habit, M2 ≈ 0.
- Sepsis plant (GRU, 60 runs): M4 thinning tracks the habit (ff 0.014 -> 0.057, add-back
  0.018 -> 0.069; truth -0.003 -> 0.154); values models lose nothing under thinning; real GRU
  M4 0.015 equals the s = 1 level. Results: README, planted_calibration_sepsis.csv.

## Next
- Group: M2 reported as a check that cannot detect a planted habit.
