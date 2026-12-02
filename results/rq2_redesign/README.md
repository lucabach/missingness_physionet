# RQ2 redesign, mortality results (D29, proposed)

28 Nov 2026. 72 runs on PhysioNet 2012 mortality (Silva et al. 2012; Goldberger et al. 2000):
GRU, GRU-D, ODE-RNN × {`all`, `values`, `pattern` with forward fill; `pattern` decoded;
`values` and `all` snapshot} × seeds 0–2, with the tuned configurations. These were trained
in the cloud container, not on the cluster, so the forward-fill rows here are a re-run of the
same protocol and are kept apart from `results/runs.csv` and `results/measures.csv`.

```bash
python scripts/collect_results.py --out results/rq2_redesign/runs.csv
python scripts/measures.py --out results/rq2_redesign/measures.csv
```

Values are the mean over three seeds of test AUROC (subset `all`). The 95% intervals come from
the paired patient bootstrap in `measures.csv`. For GRU-D the `values` variant is a plain GRU.

## Clean test AUROC

| Model | all | values | pattern | pattern decoded | values snapshot | all snapshot |
| --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.870 | 0.861 | 0.770 | 0.760 | 0.777 | 0.770 |
| GRU-D | 0.870 | 0.860 | 0.758 | 0.758 | 0.776 | 0.776 |
| ODE-RNN | 0.863 | 0.859 | 0.736 | 0.712 | 0.774 | 0.774 |

## What it shows

1. **The pattern is almost fully decodable from forward-filled x.** A `pattern` model fed
   only m and delta rebuilt from x loses 0.011 (GRU), 0.000 (GRU-D) and 0.024 (ODE-RNN)
   AUROC against the true mask (`M1_decoded_gap`; every interval includes 0). So the
   forward-fill `values` model can see the pattern, as the leak audit predicted.
2. **The snapshot view removes the pattern's usefulness.** `all_snapshot − values_snapshot`
   (M1 in view `snapshot`) is −0.007 [−0.016, 0.001] (GRU), 0.000 [−0.010, 0.009] (GRU-D) and
   0.000 [−0.005, 0.006] (ODE-RNN). Adding m and delta does not help once every patient
   shares the schedule. The gate (within the L3 margin) passes for any margin of 0.01 or
   more; the margin itself is still open.
3. **The price is large.** The snapshot keeps 8 of 37 variables and costs 0.08–0.10 AUROC.
   So the upper end of the Δmask bound (`M1_bound_snapshot`, about 0.09 for all three models)
   is mostly information loss. The informative bound is therefore Δmask between 0.005–0.010
   (forward fill, lower end) and about 0.09. The snapshot does not narrow it in a useful
   way for mortality.
4. **No sensitivity to state-dependent removal through the pattern inputs.** Channel
   intervention on the forward-fill `all` models (pattern inputs from the removed data,
   values clean), `M2_channel_pattern`: between −0.001 and +0.004 for all models and rates.
   The one interval above 0 is GRU-D at p = 0.1 (+0.004 [0.001, 0.007]). The forward-fill M2
   is also about 0 everywhere (−0.002 to +0.003).
5. **`M2_ref_snapshot` should not be read as pattern sensitivity.** At p = 0.15 it is
   +0.010 to +0.016 (intervals exclude 0 for GRU-D and ODE-RNN). This comes from the
   reference, not from the `all` model: the snapshot models lose *less* under
   state-dependent removal than under random removal (random − state ≈ −0.008 to −0.012),
   whereas the forward-fill models lose about the same under both (+0.003 to +0.005). A
   likely reason is that state-dependent removal hits hours with many measurements, where a
   bin usually keeps another value, while random removal more often empties a sparse bin.
   The snapshot reference therefore reacts differently to *information* loss, and that
   difference enters M2. The channel intervention (point 4) has no such reference problem.

## Variant with 90% coverage (`snapshot-cov90`, 18 runs)

With `min_coverage` 0.90 instead of 0.95 the snapshot keeps 12 of 37 variables (adds
Glucose, K, Mg and Urine). It barely helps: the `values` snapshot reaches 0.777 (GRU), 0.778
(GRU-D) and 0.775 (ODE-RNN), against 0.776–0.777 with 95% coverage. The check still holds
(`all − values` in view `snapshot-cov90`: −0.000, +0.004, −0.002; all intervals include 0).
The bound (about 0.09) and `M2_ref_snapshot-cov90` (+0.013 to +0.015 at p = 0.15) are
unchanged. So the snapshot's information cost for mortality comes from the 4 h / 24 h bins,
not from the coverage cut. A narrower bin would be the lever, not more variables.

## Sepsis (54 runs, PhysioNet 2019; Reyna et al. 2020)

The models are trained on hospital 1 and tested on both hospitals. These are the same six variants × 3 models × 3 seeds as
for mortality. Thinning is to the hospital 2 rates (as in the main protocol). AUROC over all hours
(`subset all`). The pre-onset subsets are in `measures.csv` and point the same way.

Clean test AUROC (mean of 3 seeds), hospital 1 / hospital 2:

| Model | all | values | pattern | pattern decoded | values snapshot | all snapshot |
| --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.765 / 0.717 | 0.730 / 0.710 | 0.727 / 0.686 | 0.702 / 0.665 | 0.682 / 0.590 | 0.693 / 0.606 |
| GRU-D | 0.767 / 0.707 | 0.728 / 0.712 | 0.733 / 0.686 | 0.702 / 0.682 | 0.681 / 0.587 | 0.685 / 0.593 |
| ODE-RNN | 0.767 / 0.723 | 0.719 / 0.696 | 0.727 / 0.694 | 0.699 / 0.671 | 0.684 / 0.613 | 0.694 / 0.616 |

1. **The leak is partial for sepsis.** The mask rebuilt from x loses 0.024–0.030 AUROC at
   hospital 1 (`M1_decoded_gap`, all intervals above 0) and 0.004–0.023 at hospital 2. Many
   sepsis measurements repeat the carried value exactly (leak audit: 85–88% visible), so
   forward fill hides more of the pattern here than for mortality. Δmask with forward fill
   (0.035–0.048 at hospital 1) is still a lower bound, but probably not a far one.
2. **Snapshot check:** `all − values` in the snapshot view is 0.004–0.011 at hospital 1
   and 0.003–0.016 at hospital 2. Every interval includes 0, but the GRU values are close
   to or above 0.01. Whether the gate passes depends on the L3 margin. The empty bins
   (2.0% hospital 1, 8.2% hospital 2) are the remaining pattern.
3. **The snapshot is again expensive.** It costs about 0.05 AUROC at hospital 1 and 0.12 at
   hospital 2, so the upper end of the bound (`M1_bound_snapshot`, 0.08–0.13) is not
   informative.
4. **Thinning works through the pattern inputs (main new result).** The forward-fill
   `all` model under thinning, with only its m and delta thinned and the values kept
   (`M4_thinning_channel_pattern`), loses 0.023 [0.011, 0.036] (GRU), 0.022 [0.011, 0.034]
   (GRU-D) and 0.019 [0.008, 0.031] (ODE-RNN). With only the values thinned
   (`M4_thinning_channel_values`) it loses −0.000 to 0.002. In the pattern arm no value is
   lost, so this loss is not information loss, which answers Sarah's thinning objection for
   this arm. It matches the forward-fill M4 (0.015–0.019) in size. Caveat: in the pattern
   arm x still changes at the removed hours while m says "not measured", a combination
   never seen in training (Hooker et al. 2019). So read it as "sensitivity through the
   explicit pattern inputs", and it may overstate what a consistent change would do.
5. **State-dependent vs random removal:** small. `M2_channel_pattern` is 0.000–0.004 at
   p ≤ 0.10 and 0.004–0.009 at p = 0.15 (above 0 at hospital 1 for GRU-D and ODE-RNN). The
   forward-fill M2 is only above 0 for GRU-D at p = 0.15 (0.011 [0.003, 0.020]).
   `M2_ref_snapshot` is −0.008 to +0.009 with every interval including 0. For sepsis, unlike
   mortality, it shows no reference artefact.
6. **Transfer (RQ3, exploratory).** `M4_transfer` (Δmask at hospital 1 − at hospital 2) is
   0.021–0.044 with forward fill and −0.005 to 0.007 in the snapshot view. That is expected,
   since the snapshot Δmask is about 0 at both hospitals.

## Summary across both tasks

- Forward fill leaks most of the pattern: almost all of it for mortality, a large part for
  sepsis. Δmask and M2 against the forward-fill `values` model are lower bounds.
- A common schedule (snapshot) removes the pattern's usefulness, but at 4 h / 24 h bins it
  costs 0.05–0.12 AUROC. So it is a check, not a usable reference for the size of Δmask.
- The channel intervention needs no reference model. It shows that the thinning loss of
  the `all` sepsis models comes through m and delta (≈0.02 AUROC), while for mortality and
  for state-dependent removal the pattern channel matters little.
- Open for the group: confirm D29, set the L3 margin (decides the sepsis snapshot gate),
  and decide whether the channel arms go into the report as the main M2/M4 variant.

## Differences between models (`model_contrasts.csv`)

`scripts/model_contrasts.py` tests measure(model 2) − measure(model 1) for each pair of models,
with one paired patient bootstrap over both models' prediction files (same test patients,
independent seeds; forward-fill runs). Positive means the first-named model is more
sensitive. 51 contrasts at subset `all`, AUROC; pre-onset subsets are in the file.

```bash
python scripts/model_contrasts.py --out results/rq2_redesign/model_contrasts.csv
```

- **Thinning (sepsis, hospital 1): no difference.** `M4_thinning` and
  `M4_thinning_channel_pattern` differ by at most 0.004 between any two models, every
  interval includes 0. All three architectures lose about the same through m and delta.
- **Δmask: no difference** except ODE-RNN − GRU-D at hospital 2 (+0.033 [0.004, 0.059]).
- **State-dependent vs random removal: GRU-D is slightly more sensitive.** 5 of the 6
  intervals that exclude 0 involve GRU-D, all in the direction "GRU-D more sensitive":
  mortality `M2_channel_pattern` p = 0.1 (GRU-D − GRU +0.004 [0.001, 0.007]; ODE-RNN − GRU-D
  −0.005 [−0.008, −0.002]) and sepsis hospital 1 p = 0.15 (`M2_channel_pattern` GRU-D − GRU
  +0.005 [0.001, 0.010], ODE-RNN − GRU-D −0.005 [−0.010, −0.001]; `M2_state_vs_random`
  GRU-D − GRU +0.006 [0.001, 0.012]). The differences are about 0.005 AUROC, at hospital 2
  they point the same way but include 0, and with 51 uncorrected tests about 2–3 would
  exclude 0 by chance. Read it as a weak, consistent hint (GRU-D feeds m and delta into its
  decay, so a pattern shift moves its state more directly), not as an established ranking.

## Narrower bins (`snapshot-w2`, `snapshot-w1`, 72 runs)

Vitals binned at 2 h or 1 h instead of 4 h, labs still 24 h, coverage cut 0.90 (mortality) and
0.88 (sepsis) so that some vitals survive the narrower bins. Kept: mortality 11 variables (HR
plus 10 labs) for both widths; sepsis 15 at 2 h (HR, O2Sat, MAP, Resp + 11 labs) and 14 at
1 h (no O2Sat). Same three models × `values`/`all` × 3 seeds.

Clean test AUROC of the `values` snapshot (mean of 3 seeds), 4 h / 2 h / 1 h:

| Model | mortality | sepsis hospital 1 | sepsis hospital 2 |
| --- | --- | --- | --- |
| GRU | 0.777 / 0.768 / 0.768 | 0.682 / 0.698 / 0.700 | 0.590 / 0.592 / 0.598 |
| GRU-D | 0.776 / 0.766 / 0.766 | 0.681 / 0.696 / 0.707 | 0.587 / 0.587 / 0.599 |
| ODE-RNN | 0.774 / 0.773 / 0.772 | 0.684 / 0.684 / 0.689 | 0.613 / 0.600 / 0.599 |

- **Narrower bins do not recover the information.** Mortality does not change at all, and sepsis
  hospital 1 gains at most 0.02. The bound `M1_bound_snapshot` stays at about 0.09–0.10
  (mortality), 0.06–0.08 (hospital 1) and 0.11–0.12 (hospital 2). The cost comes from the
  24 h lab bins and the variables that the coverage cut drops, not from the vital-sign bin width.
- **The check mostly still holds but gets weaker.** `all − values` in the narrow views is
  −0.009 to +0.014 at mortality and hospital 1. Two intervals exclude 0: ODE-RNN 1 h at
  hospital 1 (+0.014 [0.003, 0.026]) and GRU 2 h at hospital 2 (+0.026 [0.007, 0.046]).
  Narrower bins leave more bins empty, so more pattern comes back.
- **`M2_ref_snapshot` at p = 0.15** is +0.004 to +0.014 in both narrow views. Every interval
  includes 0, and the mortality reference artefact of the 4 h view is smaller.
- **For differences between models (RQ2),** the narrow views do not separate the three models
  either. No model's check or bound stands apart from the others beyond seed noise.
- Conclusion: the bin width is not the lever. A common schedule costs about 0.06–0.12 AUROC at
  any width tried, so the snapshot stays a check. The channel intervention stays the usable
  measure.

## Adding the pattern back (`snapshot-addback`, 18 runs)

The `all` models get the 4 h / 24 h snapshot values in x, plus the **true hourly m and delta
of every variable**, including those that the coverage cut hides
(`features=snapshot data.snapshot.pattern=hourly data.snapshot.tag=addback`). x is the same
for every measurement pattern, so the pattern can only enter through m and delta, and no
value can leak through them. The reference is the snapshot `values` model, which is pattern-free.
So `M1_addback` is a Δmask with no forward-fill leak, and `M2_addback` / `M4_thinning_addback`
are M2 and M4 against a pattern-free reference. Caveat for GRU-D: it decays its (snapshot)
input whenever the hourly mask says "not measured", so its input decay works a bit
differently from forward fill.

Clean test AUROC (mean of 3 seeds), snapshot values → add-back:

| Model | mortality | sepsis hospital 1 | sepsis hospital 2 |
| --- | --- | --- | --- |
| GRU | 0.777 → 0.819 | 0.682 → 0.757 | 0.590 → 0.682 |
| GRU-D | 0.776 → 0.819 | 0.681 → 0.746 | 0.587 → 0.685 |
| ODE-RNN | 0.774 → 0.817 | 0.684 → 0.750 | 0.613 → 0.670 |

- **The pattern carries a lot once the values cannot carry it.** `M1_addback` is +0.042
  [0.022, 0.061] (GRU), +0.043 (GRU-D) and +0.043 (ODE-RNN) for mortality, and +0.065 to
  +0.074 at hospital 1 (pre-onset 0.052–0.062). All intervals exclude 0. Compare the
  forward-fill Δmask of 0.005–0.010 (mortality) and 0.035–0.048 (hospital 1). Read it as the
  value of the pattern *given coarse values*. Part of it stands in for value information that
  the snapshot drops, for example a variable measured often because it is abnormal. So it
  bounds Δmask from above, as the forward-fill Δmask bounds it from below.
- **Thinning against a pattern-free reference.** `M4_thinning_addback` is 0.027 [0.009, 0.043]
  (GRU), 0.026 [0.009, 0.043] (GRU-D) and 0.035 [0.017, 0.054] (ODE-RNN). The channel arm with
  only m and delta thinned loses 0.031–0.037 (all above 0). With only the values thinned it
  loses 0.001–0.005. These are the clearest thinning results so far: the loss comes from the
  pattern channel, and the reference cannot see the pattern.
- **State-dependent vs random removal stays small.** `M2_addback` is −0.008 to +0.011, and only
  ODE-RNN at hospital 2, p = 0.15 is above 0 (+0.011 [0.004, 0.018]). The channel arms are
  −0.006 to +0.006.
- **Differences between models** (`model_contrasts_addback.csv`, same 51 contrasts as above):
  3 of 51 exclude 0, which is about the chance level. Two of them are GRU-D more sensitive than
  ODE-RNN to state-dependent removal for mortality (p = 0.1, about 0.008), the same direction
  as with forward fill. The third is a smaller Δmask for ODE-RNN than GRU-D at hospital 2
  (−0.040). Thinning sensitivity does not differ between the models; ODE-RNN is 0.006–0.009
  higher, but every interval includes 0.
- So for RQ2: all three architectures are sensitive to measurement changes through the
  pattern (thinning, about 0.03 AUROC with a pattern-free reference) and hardly to
  state-dependent removal. The architecture makes little difference.

## Stronger state-dependent removal: whole busy hours at 35–50% (30 Nov)

Sarah (26 Nov) suggested removal above 30%. We added p = 0.35, 0.40, 0.45 and 0.50 to the
whole-busy-hour removal (D27, already at 0.20–0.30) and evaluated four model types for each
architecture, 3 seeds each: forward-fill `all` and `values`, the pattern-free snapshot `values`
model and the add-back `all` model. Evaluation only, no retraining; one removal draw (seed 0)
per rate, as for the other M2 rows.

- **Achieved removal.** On target up to 45% (mortality 0.349/0.398/0.445/0.488; hospital 1
  0.348/0.395/0.438/0.475). Hospital 2 runs out of busy-hour candidates: 0.336/0.375/0.406/0.429.
- **Raw gap, random − state** (`removal_gap_hours.csv`, seeds pooled, paired patient
  bootstrap, 500 draws). Every model, the pattern-free one included, stays within −0.02 and
  +0.03 AUROC. The gap does not grow with the rate, and its sign often flips between
  neighbouring rates. Hospital 1 at 0.45 is −0.000 to −0.009 for every model, and at 0.50 the
  add-back model is +0.015 to +0.023. The pattern-free snapshot model shows gaps of the same
  size (+0.019 at hospital 2, p = 0.45, GRU and GRU-D), although it cannot see the pattern. So
  a gap of this size can come from information loss or from the single removal draw. It does
  not show sensitivity to the pattern.
- **M2 (all − reference) at 35–50%**, 36 checks per reference (3 models × 3 test sets × 4
  rates), counting the intervals that exclude 0 (about 2 expected by chance):
  - `M2_state_vs_random_hours` (forward-fill values reference): 8 of 36. These are hospital 1 at
    0.50 for all three models (+0.013 to +0.026), hospital 2 at 0.35–0.45 (GRU, GRU-D, +0.016 to
    +0.021) and mortality ODE-RNN at 0.50 (−0.006).
  - `M2_ref_snapshot_hours` (pattern-free reference): 2 of 36 (GRU-D hospital 1 0.50, +0.018;
    GRU hospital 2 0.40, +0.025).
  - `M2_addback_hours` (add-back model vs pattern-free reference): 5 of 36. These are hospital 1
    at 0.50 for all three (+0.014 to +0.031) and at 0.40 for GRU and GRU-D (+0.015).
- **Reading.** Hospital 1 at p = 0.50 is the one place where all three architectures agree, and
  the add-back model loses more under state-dependent than random removal (+0.014 to +0.031)
  while its pattern-free reference does not. But at 0.45 the same measure is −0.005 to +0.004,
  and no trend leads up to 0.50. With one removal draw per rate the intervals cover only the
  test patients, not the draw. We would not report it as an effect before repeating the removal
  with draws 1 and 2 at 0.40–0.50.
- So, as with 5–30%: even when half of the measurements are taken out of the busy hours, the
  models are hardly more sensitive to state-dependent than to matched random removal.

## Calibration on a planted habit, and the odds-shift lead (2 Dec)

Follow-up to a teammate's calibration preview, which found that M2 misses a planted habit
worth about 0.17 AUROC. Plan and the rule fixed before looking:
`docs/plans/2026-12-02/11-00-CalibrateRemovalCheck/`.

**Lead test on the real models** (`odds_shift.csv`, `scripts/odds_shift.py`). L is the fall in
predicted log-odds of death under random removal (p = 0.10), model minus reference, seeds
averaged, paired patient bootstrap. Against the pattern-free snapshot values reference:

| Model | forward-fill all | add-back all |
| --- | --- | --- |
| GRU | −0.007 [−0.025, 0.012] | +0.098 [0.079, 0.116] |
| GRU-D | +0.045 [0.021, 0.068] | −0.006 [−0.026, 0.015] |
| ODE-RNN | −0.061 [−0.081, −0.044] | +0.012 [−0.001, 0.025] |

By the pre-set rule, GRU-D (forward fill) and the GRU add-back model show pattern use; the
others do not. ODE-RNN even raises its predicted risk when observations are removed. The three
add-back models have the same Δmask (0.042–0.043), so the lead and Δmask disagree across
architectures on real data.

**Planted habit** (`planted_calibration.csv`, `scripts/planted_calibration.py`). Whole lab draws
(all 22 lab variables at one hour) are deleted with probability 0.2 for patients who died and
1 − 0.8/s for survivors, s = 1 (same rate for everyone, no habit), 1.25, 1.5, 1.75, 2, in
train, validation and test. GRU, 4 views, 3 seeds: 60 runs. The truth is the AUROC loss when
the habit is switched off at test time (same deletion rate for everyone).

| s | truth: rule-off loss, ff all | Δmask ff | Δmask add-back | M2 ff (p 0.1) | M2 add-back | lead ff | lead add-back |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | +0.002 | +0.006 | +0.050 | −0.001 | −0.001 | −0.012 | +0.067 |
| 1.25 | +0.029 | +0.018 | +0.069 | +0.003 | −0.002 | +0.258 | +0.420 |
| 1.5 | +0.074 | +0.041 | +0.099 | −0.002 | +0.004 | +0.457 | +0.480 |
| 1.75 | +0.127 | +0.060 | +0.123 | +0.002 | +0.001 | +0.450 | +0.636 |
| 2 | +0.165 | +0.069 | +0.135 | +0.001 | +0.007 | +0.458 | +0.595 |

(Rule-off loss of the add-back model: −0.002, 0.051, 0.109, 0.186, 0.230.)

- **M2 is blind to the habit** at every strength, for both pairs: every interval includes 0.
  This reproduces the teammate's finding with our own plant and our pattern-free reference.
- **Δmask tracks the habit.** Forward fill: 0.006 → 0.069, about 0 without the habit, all
  intervals above 0 from s = 1.25. Add-back: 0.050 → 0.135. It rises by 0.085 over the range;
  the 0.050 offset at s = 1 is the pattern standing in for value information (see above). Both
  are smaller than the truth (lower bound, as expected).
- **The lead detects the habit** and is about 0 without it in forward fill (−0.012), but it
  saturates from s = 1.5 on, so it tells presence, not size.
- **The channel pattern arm under random removal** grows only from 0 to 0.009–0.011: it
  detects the habit at s ≥ 1.5 but is too weak to rank real models.
- **The references are not fully blind to a draw-count habit.** The snapshot values model loses
  0.095 at s = 2 when the habit is switched off (forward-fill values: 0.046), because a 24 h lab
  bin with no draw left is empty. Δmask therefore underestimates a habit in draw counts.

So for RQ2: report Δmask (both references) and thinning as the measures of sensitivity to
measurement changes, report M2 as a check that cannot detect even a strong habit, and the lead
only as a yes/no signal.

**Same plant for GRU-D and ODE-RNN** (120 runs, same file, column `model`). The picture is the
same in all three architectures:

| Model | truth ff all, s 1 → 2 | Δmask ff | Δmask add-back | M2 (both pairs) | lead ff | lead add-back |
| --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.002 → 0.165 | 0.006 → 0.069 | 0.050 → 0.135 | ≈ 0 | −0.012 → 0.458 | 0.067 → 0.595 |
| GRU-D | 0.002 → 0.165 | 0.010 → 0.067 | 0.049 → 0.134 | ≈ 0 | −0.008 → 0.403 | 0.012 → 0.591 |
| ODE-RNN | −0.002 → 0.153 | 0.008 → 0.075 | 0.044 → 0.120 | ≈ 0 | −0.016 → 0.421 | 0.029 → 0.376 |

The lead detects the habit in every architecture (from s = 1.25 for GRU and GRU-D, s = 1.5 for
ODE-RNN) and is about 0 without it. So the small or negative leads on the real data (GRU-D
+0.045, ODE-RNN −0.061 in forward fill) are not a blind spot of one architecture; on this
scale they mean no habit as strong as s = 1.25.

## Thinning calibrated on a planted habit, sepsis (2 Dec)

`planted_calibration_sepsis.csv`, `scripts/planted_calibration_sepsis.py` (bootstrap 300).
The same whole-lab-draw plant on PhysioNet 2019 (Reyna et al. 2020): the 25 lab variables of
one hour are kept with probability 0.8 for patients who develop sepsis and 0.8/s for the
others, in both hospitals. GRU, 4 views, 3 seeds: 60 runs. Hospital 1 test set, thinned to
hospital 2's rates (3 thinning seeds); truth = loss when the habit is switched off.

All hours (pre-onset hours give the same pattern, about 15% smaller):

| s | truth ff all | thinning loss ff all | values | M4 ff | M4 add-back | Δmask ff | channel pattern thinning ff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | −0.003 | +0.010 | −0.004 | +0.014 | +0.018 | +0.035 | +0.018 |
| 1.25 | +0.025 | +0.022 | −0.010 | +0.032 | +0.029 | +0.043 | +0.032 |
| 1.5 | +0.070 | +0.036 | −0.004 | +0.040 | +0.043 | +0.055 | +0.048 |
| 1.75 | +0.122 | +0.053 | −0.007 | +0.060 | +0.055 | +0.082 | +0.066 |
| 2 | +0.154 | +0.056 | −0.002 | +0.057 | +0.069 | +0.091 | +0.066 |

- **M4 thinning tracks the habit**, unlike M2: it rises by about 0.045 (ff) and 0.050 (add-back)
  while the truth rises by 0.157, and all its intervals are above 0. It is a lower bound of
  about a third of the truth and saturates a little at s = 2 in forward fill.
- **The offset at s = 1** (M4 0.014–0.018, Δmask 0.035) is the real sepsis measurement pattern,
  which is there without any plant. The real-data GRU M4 (0.015, `measures.csv`) sits at
  exactly this level, so it reads as "the natural pattern", below a planted s = 1.25 habit.
- **The values-only models lose nothing under thinning** (−0.010 to +0.012), so in this plant
  the thinning loss of the `all` model is about the pattern, not lost values. On real data,
  thinning also removes value information (TA rule); this plant only shows that M4 can see a
  pattern habit when there is one.
- **Channel pattern thinning** (thin only m and delta) gives about the same numbers as M4, a
  second, model-only route to the same answer.
