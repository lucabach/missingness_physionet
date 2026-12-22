# Plan: Transformer and TCN through the full protocol

Created 5 Dec 2026 (Luca). Owner of the runs: Giulio. Decision: D31 (proposed). The
step-by-step guide is [handoff.md](handoff.md); progress is in [status.md](status.md).

## Goal

Run two non-recurrent models, the causal **Transformer** and the causal **TCN**, through the
same protocol as GRU, GRU-D and ODE-RNN (study plan, section 4): tuning (D20), the information
ablation (RQ1), removal (RQ2), thinning and transfer (RQ3), the planted pattern (E5) and the
25-variable contrast. Both models already exist (Giulio, PR #11, D30 pilot); this plan turns
the pilot into results.

## Why these two, and why now

All three core models are recurrent, and they behave alike: no model-vs-model differences in
Δmask or thinning, M2 ≈ 0 for every model (`docs/current/conclusions.md`,
`results/rq2_redesign/`). Sarah asked us to say *why* a model should be more or less
sensitive to measurement changes (26 Nov, `docs/log/ta_feedback.md`). Two models that store
the past differently let us ask whether the low sensitivity is a property of recurrence or of
the data.

- **Transformer** (Vaswani et al. 2017): one causal self-attention layer over the hourly grid.
  Every hour can look back at every earlier mask entry and gap directly, instead of through a
  compressed hidden state. If any model picks up a measurement habit, it should be this one.
  It is also a standard baseline in the PhysioNet 2012 benchmarks (Horn et al. 2020; Zhang et
  al. 2022).
- **TCN** (Bai et al. 2018): five residual causal convolutions, dilations 1–16, a 63-hour
  receptive field. Its filters read local windows of the mask, so it should react most to
  removing the extra measurements of busy hours. TCNs have been used for PhysioNet 2019
  sepsis (Moor et al. 2019, MGP-TCN).

The **LSTM** of the D30 pilot stays a pilot only: it is recurrent and would test nothing the
GRU does not.

Rejected: SeFT, mTAN and Raindrop read observations as a set, so the presence of a value *is*
the pattern and there is no `values` variant (breaks RQ1/RQ2); Latent ODE overlaps ODE-RNN;
Neural CDE was judged too much by Sarah (D1).

## Predictions, written before the runs

Write the results against these, positive or negative (Sarah: report both).

| ID | Model | Prediction | Measure that tests it |
| --- | --- | --- | --- |
| H1 | Transformer | Δmask at least as large as the GRU's | M1, model contrast vs GRU |
| H2 | Transformer | M2 > 0 at p = 0.10 (state-dependent removal costs the `all` model more than random) | M2 |
| H3 | TCN | the largest M2 of all five models, and the largest M4 thinning loss | M2, M4 thinning |
| H4 | both | the `values` variant ignores a planted habit; the `all` variant picks it up and loses it when switched off, as for the GRU | M3 |

If H2 and H3 fail as well, the conclusion is "no architecture we tested is sensitive to
state-dependent removal", which is stronger than the current three-RNN null. The equivalence
margin for calling it "no effect" is L3 (open, Luca).

## Scope and cost

Per model, exactly the GRU's matrix: 16 tuning runs, 18 ablation runs (2 tasks × 3 inputs ×
3 seeds), 24 planted-pattern runs, 6 runs on the 25 variables = **64 runs**, 128 for both,
plus the standard evaluation. Not in scope: sepsis trained on hospital 2, the SOFA check
(D28) and the RQ2 channel and snapshot views (D29, PR #10); add them only after the core
results, if time is left.

Estimate: the 104 GRU runs of week 2 took about 7 hours on a 14-core laptop CPU; the pilot
needed 7–12 epochs per run, like the core models. Expect about 5–8 hours of compute per model
on a laptop (less on the cluster) and about 3–4 person-days for both, including analysis.

## Steps

1. Tune both models on both tasks; pick and commit the tuned configs (gate below).
2. Train the 48 remaining runs per model.
3. Standard evaluation (removal p 0.05/0.10/0.15, thinning, rule off) and whole-busy-hour
   removal (D27).
4. `results/runs.csv`, `results/measures.csv`; model contrasts against the GRU.
5. Extend `docs/current/conclusions.md` with a section per model that answers H1–H4.

**Gate after step 1:** the tuned `all` model must reach validation AUROC within 0.01 of the
GRU at the common pilot grid point (`results/validation_models.csv`): at least **0.865** for
mortality and **0.726** for sepsis (hospital 1, all eligible hours). If one does not, stop
and tell the group before training the rest: a weak model makes its sensitivity numbers hard
to read.

## References (keys to add to `references.bib` if missing)

Vaswani et al. 2017, Attention is all you need. Bai, Kolter, Koltun 2018, An empirical
evaluation of generic convolutional and recurrent networks for sequence modeling. Moor et al.
2019, Early recognition of sepsis with Gaussian process temporal convolutional networks and
dynamic time warping. Horn et al. 2020 (SeFT); Zhang et al. 2022 (Raindrop).
