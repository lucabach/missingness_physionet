# Calibrate the removal check: how large a busy-hour effect can M2 see? (L3)

> **Changed 30 Nov, before any M2 on a busy-hour run.** Section 8 replaces the planted rule, the
> x axis and the grid of steps 1, 3, 4, 6 and 7. The reading of the first pilot ("mostly counts",
> "timing-off loss") is withdrawn: the rule left a deletion trace that timing off keeps.

*Created 28 Nov 2026 (Matteo + agent) from section 7.1 of Matteo's meeting prep, checked against
`main` after PR #8, the 26 Nov meeting log (`docs/log/ta_feedback.md`, items 9–10, open item L3)
and Luca's D29 branch (`claude/project-thread-jyusky`). Proposed, not a decision: L3 is Luca's
item, so agree first on who runs it; the planted rule needs a D-number before any training run.*

## 1. Problem

M2 (the extra loss of `all` over `values` under state-dependent removal, against random removal
of the same number of values per variable) is about 0 on the real models: 0 of 18 mortality and 3
of 36 sepsis intervals exclude 0, with no trend in p (`results/cloud_retrain_2026-11-24/`). Two
readings fit this, and today we cannot tell them apart:

1. the models are not sensitive to the busy-hour measurements, or
2. the check cannot see that kind of sensitivity.

Why the check could be blind:

- A removed busy-hour extra is usually a repeat, so forward fill puts back almost the same value.
- The rest of the cue stays: the normal tests of that hour, the other busy hours, the gaps
  around them.
- Abnormal values carry the same warning as the extra tests.
- The `values` reference also sees most of the pattern (D29 leak audit: 81% of mortality
  measurements show up as a change of x), so it absorbs part of any effect.
- The intervals are about as wide as the effects we look for: M2 half-widths are 0.002–0.008
  for mortality and 0.005–0.015 for sepsis before onset.

The planted habit (E5) does not settle this. Its runs were only evaluated with the rule switched
off: `scripts/evaluate_runs.py` schedules only `planted_off` for planted runs, and
`results/runs.csv` has no removal rows for them. E5 shows that the models learn a habit and that
switching it off detects it. It does not show that M2 would.

## 2. Goal

Two statements for the report (RQ2), per model and removal rule:

1. **Equivalence:** M2 lies within ±δ, a margin fixed in advance, or else the largest effect
   the interval allows.
2. **Detection power:** "The removal check detects a planted busy-hour sensitivity of X AUROC.
   On the real models it finds nothing, so a real sensitivity of this kind is most likely
   smaller than X."

## 3. Steps

### Step 0 · The largest effect the current intervals allow (no compute)

Largest upper 95% bound of M2 in `results/cloud_retrain_2026-11-24/measures.csv` (mortality: all
stays; sepsis: hours before onset):

| Test set | extras (D5), 5–15% | whole busy hours (D27), 20–30% |
| --- | --- | --- |
| mortality | 0.008 | 0.011 |
| sepsis, hospital 1 | 0.018 | 0.025 |
| sepsis, hospital 2 | 0.018 | 0.021 |

Proposed margin: δ = 0.01 AUROC, about the size of the whole mortality Δmask (+0.004 to
+0.012). Asking for the 95% interval to lie inside ±δ is stricter than a 5% equivalence test
(which uses the 90% interval). Today only the mortality extras rule passes. A margin means little
until we know what the check can detect, which is what steps 1–7 measure.

### Step 1 · Code (one PR, tests on synthetic data)

1. **Planted busy-hour rule** in `perturb/planted.py`, with the config
   `planted: {rule: busy_extras, q1, q0}` next to the existing HR rule. Busy hours and extras
   are defined as in D5 (`state_dependent_candidates`). Each extra is kept with probability
   q1 = 0.8 if the patient died and q0 = q1 / s otherwise, in train, validation and test alike,
   as in E5. Run names: `..._plantedBusy-q0.8-s<s>_seed<k>`. Removal only (invariants 1–3).
2. **Two "off" conditions** for these runs (test time):
   - *rule off*: every patient keeps each extra at the same overall rate. This removes all the
     planted information.
   - *timing off*: per patient, the same number of values of each variable as the rule
     deleted, but taken at random hours (D16 matching). This keeps the planted difference in
     counts and removes only *where* the deletions are.

   M2 is blind to counts by design (its random removal is matched per variable), so its
   calibration uses the timing-off loss.
3. **Evaluation of planted runs:** for this rule, `scripts/evaluate_runs.py` schedules rule off,
   timing off and the standard removal (D5 at 0.05 / 0.10 / 0.15, D27 at 0.20 / 0.25 / 0.30,
   removal seed 0), applied to the planted test set the model was trained for. An opt-in flag
   also runs removal on the old HR runs (step 2).
4. **Measures:** `scripts/measures.py` computes M2 per strength for planted runs, and M3
   `loss_off` and `timing_off` for `all`, `values` and all − values.
5. **Modal runner** `scripts/modal_runs.py` (section 5).

Gate: `ruff check . && ruff format --check . && pytest` pass, and the group agrees on the rule
(D-number) before step 3.

### Step 2 · Specificity: removal on the existing planted-HR runs (no training)

Run the removal check on the 24 GRU runs of E5 / D24 (HR rule, q1 = 0.8; checkpoints in Matteo's
`outputs/`). That habit is not tied to busy hours, and random removal takes as many HR values as
state-dependent removal does. So M2 should stay near 0 even at s = 1.2, where switching the rule
off costs 0.10–0.14. A result near 0 shows that M2 tests busy-hour timing only, and guards against
reading "M2 ≈ 0" as "the models ignore the pattern". GRU-D and ODE-RNN only if Giulio still has
their checkpoints.

**Result (28 Nov, `results/removal_calibration/`):** with the extras rule, M2 stays within
±0.004 at every strength (1 of 12 intervals excludes 0, at chance level). With whole busy hours
at 30% and s = 1.2 it is negative (−0.011), one interval of 12; the reason was not tested.

### Step 3 · Pilot: choose the strengths

The extras are many (about 20% of a mortality patient's values, `results/removal_shares.csv`),
but their number varies a lot between patients, so the E5 strengths (1.05–1.2) need not give
the same effect here. Pilot: GRU `all` and `values`, seed 0, s ∈ {1.1, 1.25, 1.5, 2} (8 runs).
Choose three strengths whose timing-off loss for `all` falls near 0.005, 0.02 and 0.05 (the
range of the real Δmask and of E5), without saturation (test AUROC far below 0.99). Choose from
M3 only: M2 is not computed on the pilot. Write the grid into the D-entry before step 4.

**Result (28 Nov, withdrawn 30 Nov, see section 8):** rule-off loss of `all` 0.006, 0.099, 0.204,
0.246 and timing-off loss 0.000, 0.020, 0.026, 0.028 at s = 1.1, 1.25, 1.5, 2.

### Step 4 · Training grid

GRU, GRU-D and ODE-RNN (frozen tuned mortality configs) × `all`, `values` × s ∈ {1, 1.1, 1.25,
1.5} × seeds 0–2 = **72 runs**. The 6 GRU seed-0 pilot runs at 1.1, 1.25 and 1.5 count towards
them, so 66 are new (about 2 USD). s = 1 is the control: the same 20% of extras deleted for
everyone.

### Step 5 · Evaluation (test time, no training)

Every step-4 run gets rule off, timing off, extras removal (D5 at 0.05 / 0.10 / 0.15) and whole
busy hours (D27 at 0.20 / 0.25 / 0.30). These can be added later from the saved checkpoints,
without retraining:

- D29's channel version, if D29 is accepted: `--channel pattern` on the `all` runs (x from the
  planted test set, m and delta from the removed one), which needs no `values` reference. Check
  that it uses the planted test set as the clean one.
- Any rule that L2 adds (remove all busy hours, or flatten every hour to the median count).

### Step 6 · Analysis → `results/removal_calibration/`

Per model, rule and p:

- x = M3 `timing_off` (all − values) for each strength; y = M2 with its 95% interval.
- **Detection threshold X:** the x of the smallest strength from which every M2 interval lies
  above 0 (or "not detected up to the largest x"). The primary level is p = 0.10 for the extras
  rule (D17).
- **Slope β** of M2 on x across strengths (least squares through 0, with an interval from the
  same patient bootstrap draws). The real models' upper bound from step 0, divided by β, is the
  largest busy-hour sensitivity the real result rules out.
- Checks: M2 near 0 at s = 1 (as for the real models). M3 `loss_off` and `timing_off` are
  reported for `all` and `values` separately, so a `values` model that learns the rule through
  forward fill shows up.
- Figure: M2 against x, one panel per model and one line per rule, with the real models' M2
  intervals as a horizontal band.

### Step 7 · A less circular cross-check (after step 6, optional)

Steps 1–6 plant the habit into the very measurements that the extras check removes, which is the
easiest case for the check. Step 5 already tests the extras-planted runs with whole-hour removal.
The other direction needs new runs: plant on whole busy hours (`rule: busy_hours`, each busy hour
kept whole with probability q1 or q0) and test with the extras rule. GRU, control and the middle
strength: 12 runs. GRU-D and ODE-RNN (24 more runs) only if the GRU result differs from step 6.

### Step 8 · Write-up

The step-0 table and the step-6 sentence go into `docs/current/conclusions.md` with the limits
below, and the work ledger gets a `done` line.

## 4. Fixed in advance

| Item | Choice |
| --- | --- |
| Interval | 95% paired patient bootstrap, mean over seeds 0–2, as for every M2 |
| Detected | the interval lies above 0 |
| Primary level | extras rule at p = 0.10 (D17); the other levels and D27 are reported too |
| Margin δ | 0.01 AUROC (to agree) |
| Strength grid | from the pilot's M3 only |

## 5. Compute and storage

- **CPU containers on Modal.** The mortality models are small (hidden size 128, batch 64, at
  most 30 epochs; the GRU took about 4 s per epoch on a 14-core laptop CPU, 18 Nov), so GPUs buy
  little, and heavy work does not run on a laptop. One container per run (4 cores, 4 GiB), all
  in parallel. The student cluster (`docs/current/cluster.md`, never set up) is not needed at
  this size.
- **Cost:** about 90 training runs (8 pilot, 66 more for the grid, 12 cross-check) at about
  6 minutes each with their evaluation: about 9 container-hours, about 2 USD. With step 2, the
  measures and a smoke test: about 3 USD. Budget: 6 USD. Real costs from `modal billing report`
  go into a spend table in `docs/current/cluster.md`.
- **Storage: one Modal volume, `missingness-runs`.** Code, configs, splits and the processed
  mortality data (7 MB) go into the image. The run folders (config, normalizer, checkpoint,
  predictions: a few MB each, well under 1 GB in all) go to the volume, and the evaluation and
  `scripts/measures.py` (about 20 minutes per model on a laptop) run on Modal next to them.
  Volume storage is free up to 1 TiB a month; the credit pays only for compute. Small results
  come back into `results/`, and the run folders are copied to `outputs/` on the laptop
  (`modal volume get`). Later evaluations (D29 channel, L2 rules) need no retraining. When the
  project ends, the checkpoints worth keeping go to a private Hugging Face bucket and the volume
  is deleted. Nothing patient-level goes into git (data rules).
- **Smoke test first:** one run with `train.epochs=1` on Modal, then the pilot.

## 6. Limits to state with the result

1. It calibrates the check for one kind of habit: one that lives in busy hours and is tied to
   the outcome by a fixed rule. A habit that sits elsewhere (which variables, the time of day,
   test panels) can go unseen; step 2 shows this directly.
2. The planted rule is clean. Real busy hours go with the patient's state, which the values also
   show, so a real effect of the same size may be harder to see.
3. Mortality only. Sepsis intervals are about twice as wide and the sepsis label is built from
   labs (SOFA), so the sepsis threshold is likely higher. A sepsis version would take another 72
   runs.
4. One planting seed, one removal seed and three model seeds, as for the other measures.
5. M2 compares two arms with equal counts per variable, so it cannot see sensitivity to *how
   many* tests a patient gets; thinning is the check for that.

## 7. Open for the group

- Who runs it: L3 is Luca's item, and this is Matteo's proposal for its detection-power part.
- The margin δ = 0.01.
- The planted rule and the pilot procedure, as a D-entry (draft below).
- D29's channel version joins step 5 once D29 is decided.

### Draft D-entry (next free number, once agreed)

> Calibration of the removal check (L3). On mortality, keep each extra measurement of a busy
> hour (D5 definition) with probability q1 = 0.8 for patients who died and q0 = q1 / s for the
> others, in train, validation and test. Rule off: the same keep rate for everyone. Timing off:
> the same per-variable counts, deleted at random hours. GRU, GRU-D, ODE-RNN × `all`, `values` ×
> s ∈ {1, 1.1, 1.25, 1.5} (from a GRU pilot, chosen on M3 only) × seeds 0–2. Evaluate rule off, timing
> off and the standard removal (D5 at 5–15%, D27 at 20–30%, removal seed 0). Report the detection
> threshold and the slope of M2 on the timing-off loss, per model and rule. Margin for "no
> effect": ±0.01 AUROC. Reason: M2 ≈ 0 on the real models cannot be read as no sensitivity
> without knowing what the check can detect (Sarah, 26 Nov, item 9).

## 8. Design from 30 Nov (replaces steps 1, 3, 4, 6, 7 where they differ)

**Planted rule `busy_draws`.** In each busy hour (D5 definition), everything that is not routine for
the patient (variables seen in at most half of their measured hours) is kept or dropped *together*,
with probability 0.8 if the patient died and 0.8 / s otherwise, in train, validation and test. It
looks like a draw that was not ordered. Trace check without a model
(`scripts/planted_trace.py`, `results/removal_calibration/planted_trace.csv`): trace AUROC at s = 2
is 0.585, against 0.952 for `busy_extras`.

**Effect size (x axis):** M3 `loss_off`, all − values: how much AUROC the model loses when the
planted habit is switched off. Timing off is not used. **Response (y axis):** M2, all − values.

**Pilot:** GRU, `all` and `values`, seed 0, s ∈ {1.1, 1.25, 1.5, 2}, rule off only, no M2.

**Gate, fixed before the pilot.** Run the grid only if (a) the rule-off loss of `all` − `values`
rises with s and is above 0 (interval) at two strengths or more, (b) test AUROC of `all` stays
below 0.98, (c) trace AUROC is at most 0.60 at every strength used. Grid strengths: the control 1
and the pilot strengths that pass (b), at most four.

**Gate result (30 Nov, GRU, seed 0): passed.** Rule-off loss all − values +0.001 [−0.005, +0.007],
+0.035 [+0.024, +0.046], +0.110 [+0.092, +0.130], +0.177 [+0.153, +0.204] at s = 1.1, 1.25, 1.5, 2;
test AUROC of `all` at most 0.959; trace AUROC at most 0.585. All four strengths pass (b).
The `values` model loses 0.054 at s = 2, so it learns part of the habit through forward fill.

**Grid:** 3 models × `all`, `values` × s ∈ {1, 1.1, 1.25, 1.5, 2} × seeds 0–2 = 90 runs (8 from the
pilot), with rule off and the removal check.

**Reading, fixed before M2 is seen.** Detected = M2 interval above 0. Primary: extras at p = 0.10;
the other five settings are reported. X = the smallest rule-off loss from which every larger
strength is also detected; "not detected up to x_max" otherwise. With 6 settings × 3 models × the
strengths, about one interval in 20 excludes 0 by chance: single hits are not read.

**Known in advance:** the random arm also takes 66–71% of its values from busy hours
(`arm_overlap.csv`), so M2 is expected to be small even for a real busy-hour sensitivity.

**Result (30 Nov):** the check does not detect the planted habit: no threshold X in the primary
setting for any model, although the habit is worth 0.17 to 0.18 AUROC at s = 2. Numbers and page:
`results/removal_calibration/README.md`, `report.html`. Goal 2 of this plan (the "smaller than X"
sentence) cannot be met with this check. Step 7 (cross-check) is not run. Proposed next, not
decided: keep "the check cannot decide" in the report, and test on the saved checkpoints a check
that removes whole draws or compares busy with calm hours, and D29's channel version.

## 9. Risk shift: a second readout of the saved runs (1 Dec)

*Fixed on 1 Dec, before any number of this section was computed. Agreed with Matteo, proposed to
the group.*

**Why AUROC sees nothing.** Switching the planted habit off costs 0.21 to 0.23 AUROC at s = 2,
but removing 10% of the values from busy hours costs the `all` models at most 0.007, and the arms
cannot differ by more. A count of draws per stay, without any model, tells died from survived at
AUROC 0.794 on the planted test set. It stays 0.794 when 25% of each patient's draws are removed
(0.791 at 50%, 0.782 at 75%, 0.728 at 90%) and drops only when the habit is switched off (0.567)
or when draws are capped at 6 per patient (0.550). Removing the same share from everyone leaves
the order of patients, and AUROC only looks at order. The planted habit is mostly a count, and M2
keeps counts equal by design (section 6, limit 5). Not shown: that the networks use the draw
count itself.

**Readout.** Per patient and setting, the logit of the prediction after random removal minus the
logit after state-dependent removal (p clipped to [1e-6, 1 - 1e-6]). Positive: removing busy-hour
tests lowers the predicted risk more than removing the same tests at random. With
(a, v) = (`all`, `values`) runs of the same seed:

> R = mean over patients of [logit(random) - logit(state)]_all - [same]_values

averaged over seeds 0 to 2, 95% percentile interval from 1000 bootstrap draws over patients.
Secondary only (they can cancel or mix): the absolute version, |logit clean - logit state| minus
|logit clean - logit random|, and `all` without the reference.

**Excess.** R(s) - R(1) on the `busy_draws` runs, where s = 1 is the control that also deletes
draws. **Detected** = the interval of the excess lies above 0. Primary setting: extras at 10%.
The other five settings are reported. The x axis is the rule-off loss, as before; X is the
smallest one from which every larger strength is detected.

**Specificity (GRU, planted-HR runs, primary setting).** The excess R(s) - R(1) at s = 1.05, 1.1
and 1.2 has an interval that includes 0.

**Usable** if the excess is detected in all three models at s = 1.25, 1.5 and 2 (the habit is worth
about 0.035 AUROC and more there) and the specificity holds. Otherwise the readout is not used, and
the next step is a cap on draws with D29's channel version. Real models: R of the GRU mortality
runs, reported but with no pass or fail. Changing M2 to this readout is a group decision, not part
of this step.

**Result (1 Dec):** not usable. In the primary setting the excess is above 0 for no model at any of
s = 1.25, 1.5, 2 (the rule wanted all three); specificity holds. What it measures is small because
both arms move the risk alike: at s = 2 both lower the `all` models' log-odds by about 1.0 to 1.1
(10% removed). Numbers: `results/removal_calibration/README.md`, 1 Dec section. A readout of one
arm only (the plain shift) sees every planted strength, down to 1.1, but was chosen after looking.
By the rule the next step is the cap on draws with D29's channel version; the alternative is a
fresh, pre-registered test of the plain shift. Neither is run yet. The script for the draw counts
is `scripts/draw_counts.py`; the one-arm numbers are the `random_shift` rows of `shift.csv`.

## 10. Test of the lead: the shift under random removal alone (2 Dec)

*Rule fixed and committed on 2 Dec before any run of this section was started. Matteo asked for the
test on 2 Dec. Proposed to the group; a preview until it has a D-number.*

**What was seen already.** The lead (section 9, result) was picked after looking at the 90 planted
runs, so those runs cannot confirm it. This section repeats it on runs nobody has seen.

**New runs (72, Modal CPU).** GRU, GRU-D, ODE-RNN x `all`, `values` x training seeds 3, 4, 5 x
{rule `busy_draws` at s = 1, 1.1, 1.25 with planting seed 10; real records without a planted rule}.
Removal seed 1, rule-off seed 1. The run folders go to `/runs/confirm` in the volume
`missingness-runs`, apart from all earlier runs.
*Not new:* the patients. The test split is the same, so this tests the method, not the population.

**Measure.** For a trained pair (`all`, `values`) of one seed,

> T = mean over test patients of [logit(random removal) - logit(clean)]_all - [same]_values

at p = 0.10 (p clipped to [1e-6, 1 - 1e-6]). T of a model is the mean over its three seeds, with the
95% percentile interval of 1000 bootstrap draws over patients. "Clean" and "random" use the records
the model was trained for (planted or real). Excess E(s) = T(s) - T(1), paired over patients.

**Rule.**

1. *Detected at s* (per model): the interval of E(s) lies below 0 **and** the three seeds separate
   completely (the largest of the three T(s) is below the smallest of the three T(1)). The second
   part is there because the interval knows nothing about training noise.
2. *Control quiet* (per model): the interval of T(1) and all three seeds' T(1) lie within +-0.10.
3. **Confirmed** if (1) holds at s = 1.25 and (2) holds, in all three models. Otherwise the lead is
   dropped. s = 1.1 is reported per model and does not decide.
4. *Real models, only if confirmed.* B = the largest absolute value among the interval bounds and the
   three seeds of T(real). L(s) = the smallest absolute value among the interval bounds and the three
   seeds of T(s). s* = the smallest s in {1.1, 1.25} that is detected, with every larger s detected,
   and B < L(s). If s* exists: "the model responds less to losing 10% of its tests than a model with a
   planted habit of strength s*, which is worth x AUROC" (x = M3 loss_off, all - values, these runs).
   If not: no such sentence for that model.

Reported, not decisive: p = 0.05 and 0.15, `all` and `values` apart, the absolute movement
|logit(random) - logit(clean)|, the per-seed values.

**What a pass would not show.** T is a change of predicted risk, not a loss of accuracy. It reacts
to any habit in how often tests are done, not to busy hours only. It is a signed mean, so effects of
opposite sign in different patients or variables cancel. The planted habit is a count of draws; a real
habit of another kind can be missed. `values` for GRU-D is a plain GRU. Mortality only.

**Estimate:** 72 runs at about 0.02 USD each, 1 to 2 USD, in `andreasback2390` (the volume is there).

**Result (2 Dec): confirmed by the rule.** Detected at s = 1.25 in all three models, controls within
+-0.10. At 1.1: GRU and GRU-D found, ODE-RNN missed. Real models react a little (same sign in every
seed): GRU -0.060, GRU-D -0.069, ODE-RNN +0.034 log-odds, less than s* = 1.1 / 1.1 / 1.25, worth
0.010 / 0.005 / 0.017 AUROC. Numbers: `results/removal_calibration/README.md`, 2 Dec section. Open for
the group: whether this readout replaces M2 for RQ2 (needs a D-number).
