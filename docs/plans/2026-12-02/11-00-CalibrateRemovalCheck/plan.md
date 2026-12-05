# Follow-ups to the removal-check calibration (teammate preview, 30 Nov - 2 Dec)

Luca chose on 2 Dec: (1) test the calibration's remaining lead on our GRU, GRU-D and ODE-RNN,
(2) then calibrate our main RQ2 measures (add-back Δmask, thinning) on a planted habit.

Background: the teammate's calibration plants a habit (whole draws deleted more often in
survivors, 5 strengths) and finds that M2 (state-dependent vs random removal) stays at about 0
even when the habit is worth 0.17 AUROC. Their remaining lead: under random removal the
predicted odds of death fall further as the habit gets stronger.

## Part 1: lead test, rule fixed before looking (written 2 Dec, before any number was computed)

- Data: PhysioNet 2012 mortality, `test` split, existing checkpoints and perturbed predictions.
  No training.
- Odds shift of a model: O = mean over test patients of [logit(p_clean) − logit(p_removed)],
  i.e. how far the predicted log-odds of death fall when observations are removed.
- Lead statistic: L = O(model) − O(reference), seeds 0-2 pooled (mean of the three seeds),
  paired patient bootstrap, 1000 draws, percentile 95% interval.
- Pairs (model vs reference):
  - forward-fill `all` vs forward-fill `values` (the teammate's comparison),
  - forward-fill `all` vs snapshot `values` (pattern-free reference, D29),
  - add-back `all` vs snapshot `values`.
- Primary setting: random removal p = 0.10. Secondary: p = 0.05, 0.15 and whole-busy-hour
  random removal p = 0.20-0.50.
- Rule: the lead "shows pattern use" for a model if, against the pattern-free reference, L > 0
  with the interval above 0 at p = 0.10, and L has the same sign at p = 0.05 and 0.15.
  Anything else is reported as "not shown". No threshold on size, because we have no planted
  calibration of L yet; part 2 provides it.
- Also reported: O for each model alone, and the same for patients who died / survived.

## Part 2: planted-habit calibration of add-back Δmask and thinning

- Rebuild the planted habit from the teammate's description (their code is on no branch):
  delete whole draws (all variables at one hour) with a higher rate in survivors, 5 strengths,
  strength 1 = no habit, train and test sets both planted.
- Train per strength: snapshot `values`, add-back `all` (and forward-fill `all`/`values`) for
  GRU, 3 seeds; the other architectures only if GRU passes.
- Pass: add-back Δmask and the thinning loss grow with strength and are about 0 at strength 1;
  L from part 1 is computed on the same runs.
