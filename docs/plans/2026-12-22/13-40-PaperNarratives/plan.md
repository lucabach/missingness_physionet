# Five paper narratives (N1-N6), and how to choose between them

*Kind: plan for the report (Luca, 22 Dec 2026, drafted with an agent). Built only from results
in `docs/current/conclusions.md` and the `results/` folders as of the 22 Dec integration branch;
anything not yet run is marked **missing**. Statuses, D32 and the RQ2 measure are still
proposals until the group agrees.*

## What we found, and who did it

In one sentence: our models can read a hospital's testing habits, but they barely need them to
rank patients; what changes when the habits change is the risk number itself, and none of the
usual checks or fixes handle that well.

### The idea behind the project

In an ICU, doctors order more tests for patients who look sicker. So the *timing* of tests says
something about the patient, separately from the test results. A model can learn this habit.
That may help at the hospital it was trained in, and hurt at a hospital that tests differently.
We ask how much the habit is worth, how models react when it changes, and whether that explains
losses at another hospital.

We use two tasks: predicting sepsis hour by hour (PhysioNet 2019, two hospital systems) and
predicting death from the first 48 hours (PhysioNet 2012). We train five kinds of neural network
on both.

### Words used below

| Word | Plain meaning |
| --- | --- |
| Values | The test results themselves (heart rate 110, creatinine 2.1). |
| Pattern | When and how often each variable was measured, ignoring the results. The model gets it as two inputs: the mask m (was it measured this hour, yes or no) and the gap δ (hours since it was last measured). |
| values / pattern / all model | The same network trained on the values only, the pattern only, or both. Comparing them shows what the pattern adds. |
| AUROC | How well a model ranks patients: 0.5 is a coin flip, 1.0 is perfect. It says nothing about whether the risk numbers are right. |
| Predicted risk | The probability the model outputs, for example "12% chance of sepsis". Alarms are set on this number. |
| Thinning | Deleting some of a patient's measurements so that each variable is measured as often as at the other hospital. We delete only; we never add or change a value. |
| Hospital 1 and 2 | The two hospital systems in the sepsis data. Models are trained at hospital 1. |
| Removal check (M2) | The usual test: delete 10% of measurements either from the patient's busiest hours (where the habit lives) or at random, and see if the busy-hour deletion hurts AUROC more. |
| Planted habit | Fake data where we built in a testing habit of known strength, so we know the right answer. We use it to test our tests. |
| E2, E7, … | Our experiment names, listed in `docs/current/labels.md`. |

### The six findings

**1. The pattern is useful on its own, but adds little to the values.** A model that sees only
*when* things were measured, never a result, already does well: it gets 65-73% of the way from a
coin flip to the full model for mortality, and 83-88% for sepsis. But adding the pattern to a
model that already has the values gains little: at most +0.012 AUROC for mortality and +0.03 to
+0.05 for sepsis. Part of the reason is that the values already give the timing away: when a
value changes, a new test was taken. *(E2, E6)*

**2. When a hospital tests less, AUROC hardly moves, but the risk numbers drop.** We took
hospital-1 patients and thinned their measurements to hospital 2's rates. We changed only the
"when" inputs; the model still read the original results. The ranking got only a little worse
(AUROC down 0.02), but the predicted risk of sepsis fell by 9-30%: models that were calibrated
now predict 9-44% less risk than actually occurs (E12). An alarm set to catch 80% of
patients before sepsis now caught only 67-73%. The cause is the gap δ: the models read "no test
for a long time" as "the patient is fine". *(E7, E9)*

**3. The usual check cannot see a testing habit.** The removal check found nothing for all five
models. To see if that means anything, we planted a strong habit (worth 0.17 AUROC) and ran the
check again: it still found nothing. So "the check found nothing" does not mean "the model does
not use the habit". A different readout, the change in predicted risk, does detect planted
habits, even weak ones. Measured that way, the real models react less than a model with a
planted habit worth 0.005-0.026 AUROC. *(E3, E7)*

**4. The type of network changes how much it reacts, not how much it gains.** All five networks
gain about the same from the pattern. But when the pattern is thinned, the Transformer's risk
falls only 4-12% (mean 7%) across 8 training runs, while the others fall 16-25% on average; it
is the smallest in 7 of 8 runs. We had predicted the opposite for the Transformer and the TCN,
and wrote that down before the runs; those predictions failed. Our guess for why (its built-in
clock) was also wrong: without the clock it still shifts little. *(D31, E9, E13)*

**5. Training the habit away also removes what it was good for.** We tried two training fixes.
Deleting random measurements during training did not stop the risk from dropping. A loss that
forces the same risk with and without thinning did stop it, but the model lost most of the
pattern's benefit and got worse at hospital 2. *(E8, E10)*

**6. Training on data that looks like hospital 2 does not help at hospital 2** (Parthiv, PR #18).
Parthiv thinned the hospital-1 training data to hospital 2's rates before training. The rates got
much closer (the average gap went from 4.9 to 1.7 percentage points), but AUROC at hospital 2
stayed the same (0.694 against 0.698). He also showed why thinning is only an approximation: it
matches how often each test is done, not which tests are done together. At both hospitals Hct is
measured together with Hgb 98% of the time; after thinning only 47%. *(E11)*

**The weak part: other-hospital losses.** Models that use the pattern lose a bit more when thinned
(+0.015 to +0.026 AUROC). At the real hospital 2 the differences are mostly within noise, and with
only five networks we cannot say that networks that gain more also lose more. One variable, EtCO2,
was never measured at hospital 1 and reached the models unscaled at hospital 2, which explains
part of one model's failure there.

### Who did what

| Person | What they did |
| --- | --- |
| Matteo | Most of the work since late November: tested the removal check with planted habits and built the risk readout (finding 3); the hospital-2 thinning results and the alarm numbers (finding 2); ran the Transformer and TCN through the full protocol (finding 4); both training fixes (finding 5); the GRU runs, the protocol document and the findings overview. |
| Giulio | Built GRU-D, ODE-RNN, Transformer, TCN and LSTM, and ran GRU-D and ODE-RNN through the protocol. |
| Luca | Data, simple baselines, the cut at ICU hour 59, the busy-hour removal, the check on the variables the sepsis label is built from, and the leak audit showing that values give the timing away (finding 1); wrote the predictions for finding 4. |
| Parthiv | Training on data thinned to hospital 2's rates, and the diagnostics of what thinning does and does not match (finding 6). |

All results are in `docs/current/conclusions.md` and the `results/` folders on main.

---

## Narrative N1: "Values or Habits?", the proposal's three questions

**Research question.** The three RQs in the D32 wording: how much the pattern carries on its
own and adds (RQ1); how predictions change when only the measurement process changes (RQ2);
whether models that gain more also shift more, and at the other hospital (RQ3, exploratory).

**Story.** ICU models can learn the hospital's testing habits. We measure how much the habit
carries, how models react when it changes, and whether that goes with transfer loss, on two
tasks and five architectures. The answer is a nuanced "usable, little added, risk moves,
transfer link unclear".

**Draft abstract.** In intensive care data, whether and when a variable is measured depends on
how sick the patient looks. Models can exploit this measurement pattern, and may then break when
another hospital tests differently. We study causal hourly sepsis prediction (PhysioNet 2019, two
hospital systems) and in-hospital mortality (PhysioNet 2012) with GRU, GRU-D, ODE-RNN,
Transformer and TCN models. The pattern alone recovers 65-88% of the full model's discrimination
but adds at most 0.05 AUROC to the values. When only the measurement pattern of the same patients
is thinned to the other hospital's rates, AUROC drops by about 0.02 while predicted risk falls by
up to 30% and alarms are missed. Models that gain more from the pattern do not clearly shift
more, and the transfer losses are mostly within noise.

**Sections and the material that exists.**
1. Intro, related work (informative missingness: Che et al. GRU-D, Le Morvan et al. 2021).
2. Setup: tasks, hour-59 cut, input variants, protocol (`docs/current/protocol.md`).
3. RQ1: E2 table for 5 models (`results/measures.csv`, `results/extension_models/five_models.csv`), leak audit (E6).
4. RQ2: M2 null + its calibration (E3, E7), risk readout, sepsis thinning, alarms (E9.4).
5. RQ3: M4, gain vs shift figure (`gain_vs_shift.png`).
6. Discussion, limits (SOFA link, Δmask lower bound, n = 5).

**Missing.** Nothing essential. Parthiv's P1/P3 (better RQ3 plots) would strengthen section 5.

**Strengths.** Matches the proposal and Sarah's expectations; uses everyone's work; little new
running. **Risks.** Three questions in a few pages means each gets a thin treatment; RQ3 is the
weakest result and sits at the end where readers remember it; the headline is diffuse.

---

## Narrative N2: "AUROC hides it": measurement shift moves risk and alarms, not rankings

**Research question.** When only the measurement process changes, for the same patients with
the same values, what happens to a model's ranking, its predicted risk and its alarms, and
through which input?

**Story.** Everyone evaluates robustness to missingness with AUROC. We show that AUROC barely
moves while the quantities a clinician sees (risk scores, alarms at a fixed threshold) move a lot,
and the mechanism: models read a long wait since the last test as good health (δ, not m).

**Draft abstract.** Deep sequence models for ICU early warning take as input not only measured
values but also when they were measured. We ask what happens to their predictions when only the
measurement process changes. Using PhysioNet 2019 sepsis prediction, we thin the test pattern of
hospital-1 patients to the testing rates of a second hospital while keeping every value, and feed
the perturbed pattern through a channel that leaves the values untouched. Across five
architectures AUROC falls by only 0.020-0.027, yet the predicted odds of sepsis fall by 9-30%,
and observed ÷ predicted risk rises from about 1 to 1.1-1.8: calibrated models start to
under-predict. An alarm set on validation data to catch 80% of pre-sepsis hours misses 7-11
points more, with almost no gain in precision, while the Brier score does not move. The
time-since-last-measurement inputs, not the mask, carry the fall. Rank metrics, and even the
Brier score, understate the sensitivity of clinical risk models to measurement changes.

**Sections and material.**
1. Intro: robustness is measured with AUROC; clinicians use thresholds.
2. Setup: channel arm (D29), thinning to hospital-2 rates, readouts C_ff, calibration, alarms.
3. Result 1: AUROC vs calibration vs alarms, five models: one table from E12
   (`results/metrics_beyond_auroc/`: O/E, sensitivity and PPV at a validation threshold, the
   2019 utility, Brier), with E7's odds and E9.4's alarms.
4. Result 2: mechanism, δ vs m (E9.2), which variables (blood gases), where in the risk range (E7).
5. Result 3: size against a planted ruler (at most a habit worth 0.006-0.016 AUROC).
6. Mortality as the cleaner contrast (C_ff smaller, E7 part A), and E12's second finding: the
   same mortality AUROC (0.864-0.873) hides O/E from 0.81 to 1.56.
7. Discussion: what it means for deployment; limits (SOFA, values kept is an idealisation).

**Missing.** (i) Drafted 24 Dec as D33 (proposed): C_ff, O/E and alarm sensitivity as the RQ2
readouts beside AUROC; the group confirms. (ii) Done: E12 gives
calibration and alarm precision for all five models (24 Dec); the challenge utility falls in all
five but its interval excludes 0 in only 2. (iii) Done 24 Dec (E14): a label-free threshold
re-set on unlabelled records at the new rates recovers about two thirds of the alarm loss (7-11
→ 3-4 points); full recalibration fixes O/E but overshoots the alarm (more alarms, lower PPV). (iv) Wording: Parthiv's diagnostics
(E11) show that thinning keeps the rates but breaks the panels (Hct with Hgb 97.9% to 47.4%), so
the setup must say "thinned to hospital-2 rates", never "measured like hospital 2".

**Strengths.** Clearest single message, practical, positive finding, strong numbers with
intervals above 0 in every seed. **Risks.** Sepsis label is built from labs (SOFA), so the
measurement-label link is partly by construction; thinning to another hospital's rates is
synthetic; Sarah asked for a deep-learning focus and this is more evaluation than DL.

---

## Narrative N3: "Checking the check": a missingness-sensitivity test that cannot see a habit

**Research question.** Can the standard removal test detect a model's sensitivity to the
measurement pattern, and what readout can?

**Story.** A null result (M2 = 0 for five models) is only worth something if the test could have
seen an effect. We plant testing habits of known strength, show the standard test is blind even
to a habit worth 0.17 AUROC, explain why (both arms move risk alike; whole lab draws), and
replace it by a readout with a ruler that detects habits worth 0.005 AUROC and bounds the real
models.

**Draft abstract.** A common way to test whether a clinical model exploits informative
missingness is to remove observations where the patient's state suggests they would be taken,
and compare against random removal. We calibrate this test by planting measurement habits of
known strength into the training data of five sequence architectures on PhysioNet 2012
mortality and 2019 sepsis. The removal test stays within its noise even for a habit worth 0.17
AUROC, so its null on real models is uninformative. A readout of the change in predicted log-odds
when only the mask and time-gap inputs are perturbed detects habits worth 0.005-0.026 AUROC and
shows that all real models react less than such a habit. We recommend reporting robustness
checks together with a planted-effect ruler.

**Sections and material.**
1. Intro: null results in robustness need power.
2. The removal test M2 (D5, D16, D27) and its null on 5 models (E3).
3. Planting habits (E5, busy-draw plant, whole lab draws) and the calibration (`results/removal_calibration/`, `results/rq2_redesign/`).
4. Why it is blind (`draw_counts.py`: both arms remove alike).
5. The risk readout with a ruler; detection and the bound for real models (E7, `extension_models/` part A).
6. Same on sepsis (ruler 0.006-0.016).
7. Recommendations.

**Missing.** L3 margin or the decision to replace "no effect" by the ruler's bound (needs a
D-number). One planting seed and one habit type is a stated limit; a second habit (another
variable group) would help, **not run**.

**Strengths.** Turns our biggest negative into the contribution; very defensible; general
lesson; mostly done (Matteo + Luca). **Risks.** Methodological, less "deep learning"; the planted
habits are artificial; a reviewer may ask why the test was ever expected to work.

---

## Narrative N4: "Gaining without depending": five architectures and their sensitivity to measurement changes

**Research question.** Does the architecture (recurrence, decay of GRU-D, continuous time of
ODE-RNN, attention, convolution window) change how much a model gains from the pattern and how
much it shifts when the pattern changes?

**Story.** This is the deep-learning paper Sarah asked for: why should each model be more or
less sensitive? All five gain alike, but they react differently to a shifted pattern; the
Transformer is the most accurate and shifts least, in 7 of 8 training seeds. We wrote predictions
before the runs (H1-H4) and report which failed.

**Draft abstract.** Models built for irregular clinical time series encode the measurement
process in different ways: GRU-D decays toward the mean with time since measurement, ODE-RNN
evolves its state in continuous time, a causal Transformer attends over all past hours with an
explicit clock, and a TCN sees a finite window. We compare these five architectures with a GRU
on PhysioNet 2012 mortality and 2019 sepsis under one tuning and evaluation protocol. All gain
similarly from the measurement pattern (Δmask +0.03 to +0.05 on sepsis), and all pick up a
planted habit. Yet when the pattern alone is thinned to another hospital's rates, the
Transformer's predicted odds fall by 4-12% across eight training seeds (mean 7%), against means
of 16-25% for the other four; it is the least sensitive in 7 of 8 seeds, with seed-level
intervals excluding zero against each. Pre-registered predictions that the Transformer and TCN
would be most sensitive failed, and so did our explanation: removing the Transformer's hour
encoding leaves its shift small, and giving a GRU the hour does not reduce its shift. Gaining
from the pattern does not imply depending on it, and the architecture matters in a way that
current explanations do not capture.

**Sections and material.**
1. Intro: inductive biases for irregular sampling.
2. Models, how each sees m and δ (D25, D26, D30), protocol.
3. Gain: E2 across 5 models (`five_models.csv`).
4. Shift: C_ff per model on 8 seeds (E13, `results/architecture_evidence/`), mechanism δ vs m
   per model (E9.2, E13).
5. Pre-registered H1-H4 and outcomes (D31).
6. Gain vs shift figure (rho -0.50, n = 5, exploratory).
7. Clock ablation (E13): the clock is not the reason. Discussion: remaining hypotheses (attention
   averages over many past hours; it reacts less to δ and its mask part partly cancels).

**Missing.** (i) Done 24 Dec (E13): the clock ablation ran and refuted the clock explanation;
the "why" is still open (an attention ablation was not run). (ii) Done 24 Dec (E13): 8 seeds per
model; the Transformer claim holds by the pre-registered rule E13.1. Which model shifts most
still depends on the seed (ODE-RNN or TCN). (iii) LSTM stays a pilot.

**Strengths.** Squarely deep learning; uses Giulio's models and Matteo's runs; honest
pre-registration story. **Risks.** n = 5 architectures, overlapping Δmask intervals, a claim
that rests on one model; the "why" is open (the clock is ruled out).

---

## Narrative N5: "Can we train the habit away?" augmentation, invariance and thinned training

**Research question.** Can training make a model's predictions invariant to the measurement
pattern, and what does that cost in-hospital and at another hospital?

**Story.** If the shift is a problem, the deep-learning answer is to train it away. Random
removal augmentation does not; an invariance loss does, but takes the useful information with it
and does not help at the hospital that tests differently. The pattern's gain and its risk come
together: there is a trade-off curve, not a free lunch.

**Draft abstract.** Models for ICU early warning gain from when variables are measured, but their
risk estimates shift when another hospital tests differently. We test three training-time
remedies on PhysioNet 2019 sepsis with five architectures. Random-removal augmentation leaves the
shift intact at no cost. An invariance loss that asks for the same risk on a record and on its
thinned copy removes the shift (at most 8% left at weight 10), but costs 0.009-0.033 AUROC at the
training hospital, keeps only 13-70% of the pattern's gain, and lowers AUROC at the second
hospital in every model. Training the GRU on records thinned to the second hospital's per-variable rates narrows the rate
gap from 4.9 to 1.7 points but leaves second-hospital AUROC unchanged (−0.004 [−0.017, +0.008]).
Invariance to the measurement pattern is bought with the information the pattern carries.

**Sections and material.**
1. Intro: the gain-sensitivity trade-off (Sarah's project description).
2. The shift to be removed (short version of narrative N2).
3. Augmentation E8 (`results/removal_calibration/`).
4. Invariance loss E10, weights 1/10/100, rules E10.1-E10.3 (`results/invariance_training/`).
5. Thinned training E11 (Parthiv, `results/observation_shift/`): marginal vs uniform vs recorded,
   and why it cannot work fully (joint panels, counts per hour); targeted augmentation E8b
   (**missing**).
6. Trade-off plot: shift left vs gain kept vs hospital-2 AUROC.
7. Discussion: domain adaptation under missingness shift (Zhou et al. 2023, from Parthiv's
   E11) and why removal-only matching cannot supply what hospital 2 measures more.

**Missing.** E8b (about a day on Modal); E11 on the other four models and more thinning draws
(E11 is GRU only, one draw; about a day); the trade-off plot (from existing tables, an hour).

**Strengths.** Most "deep learning" of all (a training method); clear negative with rules fixed
in advance; now three remedies with results (E8, E10, E11) and Parthiv's work at its centre.
**Risks.** E11 is one model and one draw; one invariance design; a negative method paper needs the story of narrative N2 first, so it is longer to tell.

---

## Also possible: narrative N6, "Does sensitivity predict transfer?" (RQ3 first)

The proposal's original hook. Result: M4 thinning is positive (+0.015 to +0.026), M4 transfer is
mostly noise, rho -0.50 with n = 5, and part of the TCN collapse is the EtCO2 artefact. Too weak
to lead a paper; better as a section of N1 or N4.

---

## Guide: choices and trade-offs

### First choice: what is the one sentence a reader keeps?

| | Headline | Evidence | DL focus (Sarah) | Fits proposal | Work left | Main risk |
| --- | --- | --- | --- | --- | --- | --- |
| N1 | usable, little added, risk moves, no clear transfer link | broad, all solid but each thin | medium | best | writing only | diffuse; weakest result (RQ3) last |
| N2 | AUROC hides the shift; alarms miss | strongest single effect, every seed; E12 metrics, E14 fix | low-medium | RQ2 reworded | group OK on D33 | SOFA link; evaluation, not DL |
| N3 | the standard check is blind; use a ruler | very strong, rules fixed before | low | RQ2 method | D-number for the margin | artificial habits; methods paper |
| N4 | gain without dependence across 5 architectures | high for "the Transformer shifts least" (8 seeds, E13.1); the "why" is open | high | RQ1-RQ3 per model | writing; optional attention ablation | rests on the Transformer alone |
| N5 | training it away costs the information | three negatives (E8, E10, E11) | highest | new angle | E8b, E11 on 4 more models (1 day each), plot | E11 is GRU only, one draw |

### What I would pick

**N2 as the spine, with N4 as the deep-learning section and N3 as the method behind it.** Concretely:
RQ1 short (pattern usable, adds little, Δmask a lower bound), RQ2 as N2 (AUROC vs risk vs alarms,
δ is the channel), the M2 blindness from N3 as one figure that justifies the readout, and N4's
five-architecture comparison with the Transformer result and failed predictions as the DL
answer. E10 and E11 go in as one paragraph of negatives ("training it away costs the information;
matching the other hospital's rates does not help"), and Parthiv's panel diagnostic goes into the
setup as the limit of thinning.
That is most of N1's content but with a clear headline, and it needs no new runs.

If the group wants a pure deep-learning paper instead, choose **N4 + N5** and budget two days of
Modal for the time-encoding ablation and E11 on the other four models.

### Decisions this needs from the group (in this order)

1. **D32**, the reworded RQs: N2, N3, N4 all assume them.
2. **D33**, the risk readout as the RQ2 measure, M2 as the check that cannot see a habit.
3. **L3** margin, or say "at most a habit worth X AUROC" (N3's wording works without L3).
4. **EtCO2 at hospital 2** (E9.3): restate hospital-2 numbers without it, or note it. Matters
   for N1, N4, N6.
5. **Open runs**: E8b and E11 on more models (needed for N5 only), time-encoding ablation (N4 only),
   recalibration (N2, optional).
6. **E11's status**: "report, as a negative" (proposed); and whether Parthiv's P1 (per-model RQ3)
   is still coming.
7. **Sepsis caveat**: lead with mortality anywhere a claim needs the cleaner contrast.
