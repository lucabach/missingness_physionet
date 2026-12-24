Status: done

## Done

- 24 Dec: plan and rules written before the runs.
- 24 Dec: E14 (15 runs of E12, thinned validation predictions): label-free threshold recovers
  about two thirds of the alarm loss; recalibration fixes O/E but overshoots the alarm. E14.1
  fails for both fixes, E14.2 holds for recalibration. `results/recalibration/README.md`.
- 24 Dec: E13 (56 runs: seeds 3-7 for five models, Transformer without clock, GRU with clock,
  seeds 0-7): E13.1 holds (Transformer smallest in 7 of 8 seeds, intervals exclude 0 against each),
  E13.2 and E13.3 fail (the clock is not the reason), E13.4 holds.
  `results/architecture_evidence/README.md`.
- D33 drafted (proposed).

## Next

- For the group: confirm D33. Open, not run: why the Transformer shifts less (attention
  averaging, learning rate); recalibration fitted on pre-onset hours.
