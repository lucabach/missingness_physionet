# Research questions

*Kind: living (rewrite in place when the wording changes; the old wording stays in the table
below). Map of all docs: [docs/README.md](../README.md). Last update: 2026-12-15 (Matteo).*

The wording in force is the proposal's. A rewording is **proposed** (D32, Matteo, 15 Dec) and
needs the group's OK, then Sarah's. Sarah said on 26 Nov that we may adapt the research questions
to what we found, and asked us to call the pattern "usable" rather than "redundant" (meeting
notes in PR #9, `docs/log/ta_feedback.md` on that branch).

## In force and proposed

| | In force (proposal, 6 Nov) | Proposed (D32, 15 Dec) | What changes |
| --- | --- | --- | --- |
| **RQ1** | Under causal prediction, how much predictive information do measurement patterns carry beyond the values, and how much does each trained model actually use them? | How much predictive information does the measurement pattern carry on its own, and how much does it add to the values, for each architecture? | "On its own" and "adds" are asked separately: the pattern is **usable** (alone it gets 73–91% of the way from chance to the full model) but adds little on top of the values (Δmask +0.01 to +0.04). "Actually use them" is dropped: it overlapped with RQ2, and "use" is close to "reliance". |
| **RQ2** | How does each model's **performance** change when only the observation process changes, with patients and values held fixed? | When only the measurement process changes, for the same patients with the same values, how do each model's **predictions** change: their ranking (AUROC), their predicted risk and their calibration? | "Performance" (read as AUROC) becomes three readouts. Findings so far: the ranking barely moves, while predicted risk and calibration do (sepsis thinning: odds of sepsis −13% to −25%, through m and δ). "Values held fixed" stays: the channel arm (D29: only m and δ perturbed, values clean) is exactly that. |
| **RQ3** (exploratory) | Is stronger **reliance** on measurement patterns associated with a larger loss at the other hospital, and how much of that loss does an observation-only change reproduce? | Do architectures that gain more from the pattern also shift more when it changes, and does this show at the other hospital? | "Reliance" is gone (Sarah, 6 Nov). The comparison across models becomes gain against shift, the trade-off in Sarah's project description ("modelling informative missingness may improve in-distribution prediction while increasing sensitivity"). With three similar recurrent models there is no spread; the Transformer and TCN (D31) would add two points. The hospital-2 part stays exploratory. |

`docs/reference/project_overview.md` has a slightly different RQ1 ("…and how sensitive is each
trained model to changes in them?"); the proposal PDF has the wording above.

## Which measures answer which question (proposed)

| Question | Measures |
| --- | --- |
| RQ1 | M1 (Δmask, S); the snapshot bound (D29) |
| RQ2 | the risk readout in the channel arm (change of predicted log-odds, `all` − reference) with the planted-habit ruler; calibration under thinning; M3; M2, which is reported as a check that cannot see even a habit worth 0.17 AUROC |
| RQ3 | Δmask against the risk shift under thinning, one point per architecture; M4 thinning and transfer |

## Note on labels

Until now the team used "RQ2" for the busy-hour removal check (M2). In the proposal, RQ2 is
about any change of the observation process with patients and values held fixed. Under the
proposed wording M2 is one RQ2 method among several.
