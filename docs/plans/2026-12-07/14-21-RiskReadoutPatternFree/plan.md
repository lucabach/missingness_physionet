# Risk readout with a pattern-free reference, and three checks on Luca's RQ2 work

*Created 7 Dec 2026 (Matteo asked for it: "run the readout on the add-back strategy, and the
other leads that build on what Luca did"). Rules below were committed before any run of this
plan. A preview for the group: nothing here becomes a decision without a D-number (Luca owns D29
and L3).*

## Where this starts

- Our readout T (plan `2026-11-28/17-16-RemovalCheckCalibration/`, section 10): the change of
  predicted log-odds under 10% random removal, forward-fill `all` minus forward-fill `values`.
  Confirmed on 72 runs; real models below a planted habit worth 0.005–0.017 AUROC.
- Luca's lead L (plan `2026-12-02/11-00-CalibrateRemovalCheck/`, PR #10) is the same quantity
  with the opposite sign, also for the pair add-back `all` − snapshot `values`. On the real
  models: GRU +0.098 (passes his rule), GRU-D −0.006, ODE-RNN +0.012. On his whole-draw plant
  it saturates from s = 1.5 and he has no strength between 1 and 1.25, so it gives no size.
- So the readout in the add-back view exists, but without a fine ruler, and on another plant.
  The forward-fill `values` reference sees most of the pattern (leak audit), so a reading against
  a pattern-free reference is the cleaner one. And the two references disagree on the real GRU
  (−6% against forward fill, no shift against snapshot).

## Part A: the readout in the add-back view, with our fine ruler (72 new runs)

**Runs.** GRU, GRU-D, ODE-RNN × {snapshot `values`, add-back `all`} × training seeds 3, 4, 5 ×
{`busy_draws` at s = 1, 1.1, 1.25 with planting seed 10; real records}. Same conditions as the
72 forward-fill runs of section 10, which are reused (folder `/runs/confirm`). Snapshot widths are
fixed to those of the real training data (8 variables: HR at 4 h; BUN, Creatinine, HCO3, HCT, Na,
Platelets, WBC at 24 h), so every strength sees the same view. Each run: clean test, random
removal p = 0.05, 0.10, 0.15 (seed 1), rule off (seed 1, planted runs), and for add-back `all`
the channel arm: random removal p = 0.10 (seed 1) applied to m and δ only, x clean.
The 36 forward-fill `all` runs of section 10 get the same channel evaluation (no training).

**Readouts** (Δ = logit(perturbed) − logit(clean) per test patient, p clipped to [1e-6, 1 − 1e-6];
mean over patients and over the three seeds; 95% percentile interval of 1000 patient draws):

- **T_ab** = Δ(add-back `all`) − Δ(snapshot `values`), random removal 10%.
- **C_ab** = Δ(add-back `all`), channel arm (only m and δ change; snapshot x is untouched, so no
  value information is lost and no reference is needed).
- **C_ff** = Δ(forward-fill `all`), channel arm. Caveat: x still changes where a test was removed
  while m says "not measured" (Luca's caveat).

**Rule, applied to each readout separately** (the same as section 10, rules 1–4):

1. *Detected at s*: the interval of the excess over s = 1 (paired over patients) lies below 0, and
   the three seeds separate completely (largest seed at s below smallest seed at s = 1).
2. *Control quiet* (T_ab only): bounds and seeds of s = 1 within ±0.10. C_ab and C_ff have no
   reference, so their s = 1 level is the reaction to the natural pattern; it is reported.
3. **Passes** if detected at s = 1.25 in all three models (and rule 2 for T_ab). Otherwise that
   readout is dropped.
4. *Bound*, only if it passes: s* = the smallest of {1.1, 1.25} that is detected, with every larger
   strength detected, and the real model's largest |bound or seed| below the smallest |bound or
   seed| at s* (0 if those do not share a sign). Then "the real model reacts less than a model with
   a planted habit of strength s*, worth x AUROC", x = rule-off loss of the model minus its
   reference in the same view (add-back `all` − snapshot `values` for T_ab and C_ab; forward-fill
   `all` − `values` for C_ff).

**Reported, not decisive:** p = 0.05 and 0.15; the pair forward-fill `all` − snapshot `values` on the
real seeds 3–5 (Luca's pair, for the GRU disagreement); the s = 1 levels of C.

**What a pass would and would not show.** C_ab passing would answer Sarah's thinning objection for
the readout: the risk moves although no value was removed. Still a change of risk, not of accuracy;
any test counts, not busy hours only; mortality only; GRU-D's snapshot `values` is a plain GRU.

## Part B: does M2 see the habit at 35–50% removal? (evaluation only)

Luca ran whole-busy-hour removal at 35–50% on the real models only (M2 ≈ 0). On the planted runs
M2 was only tried up to 30%. **Runs:** the 72 grid runs of section 8 (`busy_draws`, s = 1, 1.25,
1.5, 2, seeds 0–2, all three models, `all` and `values`), whole busy hours, state vs random, p =
0.35, 0.40, 0.45, 0.50, removal seed 0. **Rule:** M2 at rate p *sees the habit* if at s = 2 its
interval lies above 0 in all three models. Report the smallest such p, or "blind up to 50%".

## Part C: does Δmask track our busy-hour habit? (no new runs)

Luca showed Δmask tracks his whole-draw plant. On our busy-hour plant it was never computed.
M1 = AUROC(`all`) − AUROC(`values`) on the planted test set, per strength, the same 72 grid runs.
**Rule:** it *tracks* if the means rise with s (1 < 1.25 < 1.5 < 2) in all three models and the
interval at s = 2 lies above the point value at s = 1.

## Part D: sepsis, the risk and the calibration under thinning (rules fixed 7 Dec, before any run)

*Matteo asked for it on 7 Dec after reading part A.* Thinning hospital-1 test patients to hospital-2
rates is the main RQ2 measure (same patients, only the measurement changes). AUROC (M4) cannot see a
shift that hits every patient alike; the predicted risk and the calibration can.

**Runs (36, PhysioNet 2019, Reyna et al. 2020).** GRU, GRU-D, ODE-RNN × {forward-fill `all`,
forward-fill `values`, snapshot `values`, add-back `all`} × seeds 0, 1, 2, tuned configs, trained on
hospital 1 (D11), tested on hospitals 1 and 2. Snapshot widths from the coverage rule on the
training data (no plant here). Folder `/runs/sepsis`. Evaluations: thinning seeds 0–2 (D14) for every
run; for forward-fill `all` also the channel arms (pattern only, values only), for add-back `all` the
pattern arm, seeds 0–2.

**Readouts, hospital-1 test patients, all hours** (pre-onset hours reported). Per patient: the mean
over its hours of logit(thinned) − logit(clean), averaged over the three thinning seeds; then the mean
over patients and the three training seeds; 95% interval from 1000 patient draws.

- S_ff = Δ(forward-fill `all`) − Δ(forward-fill `values`)
- C_ff = Δ(forward-fill `all`, pattern arm); V_ff = Δ(forward-fill `all`, values arm)
- C_ab = Δ(add-back `all`, pattern arm)
- T_ab = Δ(add-back `all`) − Δ(snapshot `values`)

**Calibration** (all hours; pre-onset reported): calibration-in-the-large CITL = mean predicted risk −
observed rate, and the Brier score, for each run on hospital 1, thinned hospital 1 and hospital 2.
K_thin = [CITL(thinned) − CITL(clean)] of forward-fill `all` minus the same of forward-fill `values`
(paired over hospital-1 patients). K_h2 = [CITL(hospital 2) − CITL(hospital 1)], `all` minus `values`
(the two hospitals bootstrapped independently, D23). The same pairs for add-back `all` − snapshot
`values` are reported.

**Rules.**

1. *Thinning moves the predicted risk through the pattern* if, in all three models, the interval of
   C_ff excludes 0 with the same sign in every model, and |C_ff| ≥ 2 |V_ff| (point values).
2. *The same in the pattern-free view* if C_ab's interval excludes 0 with that sign in all three models.
3. *Thinning costs calibration through the pattern* if K_thin's interval excludes 0 with the same sign
   in all three models.
4. K_h2 (transfer, RQ3) is exploratory: reported with its interval, no verdict.
5. No size bound: there is no planted sepsis ruler yet. If rule 1 or 3 holds, a ruler (planted
   sepsis runs) is the next step.

**What it would not show.** The sepsis label is computed from labs (SOFA), so measurement and label
are linked by construction; mortality stays the cleaner contrast. A change of risk or calibration,
not of ranking. Channel-arm caveat as in part A for forward fill.

## Also open

Repeat Luca's 40–50% removal draws at hospital 1 (his hint at 50%); a sepsis ruler (rule 5).

## Cost and where things live

Modal, workspace `andreasback2390` (24.7 USD left on 7 Dec), app `missingness-calibration`, volume
`missingness-runs` (`/runs/confirm` for A, `/runs/outputs` for B and C). The 72 runs of section 10 cost
1.23 USD; estimate for A–C together: 3 to 3.5 USD. Smoke test first (one 1-epoch add-back run with
the channel arm). Commands: `scripts/modal_runs.py` entrypoints `readout_smoke`, `readout`,
`channel_ff`, `hours_high`, `measures`, `readout_results`, and for part D `sepsis_smoke`, `sepsis`,
`sepsis_results`. Analysis: `scripts/readout_confirm.py`, `scripts/planted_checks.py`,
`scripts/sepsis_readout.py`. Part D estimate: 3 to 5 USD (sepsis runs are larger; CPU, 8 GiB).
