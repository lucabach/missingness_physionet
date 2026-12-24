# Labels: every short name, where it is defined, what is free

*Kind: living (add a row in the same commit that introduces a label). Map of all docs:
[docs/README.md](../README.md). Last update: 2026-12-23 (E12).*

People and agents make up short names as they go (D24, E5, H3, C_ff, part D). This file is the
one place that lists them, so a new name never means two things (CLAUDE.md: "Never reuse a letter
or label for two different things").

**Before you name anything** (a decision, experiment, prediction, rule, readout, open item):

1. Look it up here. Take the next free number of an existing family, or a prefix no row uses.
2. Add or update its row in the same commit, with the file that defines it.
3. Where an old log already uses a clashing name (logs are append-only), always qualify it in new
   text: "plan P2", "Parthiv's P2".

## Families in use

| Label | What it is | Defined in | Next free / note |
| --- | --- | --- | --- |
| RQ1–RQ3 | research questions | proposal; `docs/current/research_questions.md` (D32 rewording, proposed) | – |
| D1–D33 | decisions that change results | `docs/log/decisions.md` | **D34** |
| Q1–Q10 | open questions to the group | `docs/log/decisions.md`, "Open questions" | **Q11** |
| E1–E6 | experiment families: E1 week-1 check, E2 information ablation, E3 removal, E4 thinning and transfer, E5 planted pattern, E6 pattern-blind reference (D29, Luca) | `docs/current/experiments.md`; E5 also in the study plan (`docs/plans/2026-11-13/17-03-StudyPlanTwoTasks/`) | – |
| E7 | calibration of the removal check and the risk readout with its planted ruler (Matteo): mortality, sepsis, and since 16 Dec on Transformer and TCN | `docs/current/experiments.md` (branch `matteo/removal-calibration`); plans `2026-11-28/17-16-RemovalCheckCalibration`, `2026-12-07/14-21-RiskReadoutPatternFree`, `2026-12-15/16-47-ConsolidateRq2Architectures` | – |
| E8 | training with random removal (augmentation): rules E8.1–E8.3, targeted variant E8b (proposed) | plan `2026-12-15/16-47-ConsolidateRq2Architectures`, branch `matteo/rq2-architectures` | On 15-16 Dec first called E2, then E7 (both clashed); the work ledger and commit messages keep those names |
| E9 | four checks on the sepsis runs without training: E9.1 C_ff per seed, E9.2 mask and gaps apart (Cm_ff, Cg_ff), E9.3 hospital 2 without EtCO2 (`drop_unseen`), E9.4 missed alarms at a fixed threshold | plan `2026-12-17/18-40-RiskChecksAndInvarianceTraining`, branch `matteo/risk-checks` | – |
| E10 | invariance training: a loss that asks for the same risk when only m and δ are thinned (weights 1, 10, 100); rules E10.1-E10.3 | same plan | E11 next |
| E11 | training-time thinning (Parthiv's P2): GRU trained on hospital-1 records thinned to hospital 2's per-variable rates (marginal, after Zhou et al. 2023) or by the same budget uniformly, against recorded training | `results/observation_shift/README.md` (PR #18) | E12 next |
| E12 | metrics beyond AUROC: O/E, calibration slope, Brier, log loss, alarm sensitivity and PPV at a validation threshold, 2019 utility, 2012 Event 1 and H; rules E12.1-E12.4 | plan `2026-12-23/21-30-MetricsBeyondAuroc` | E13 next |
| E13 | firmer architecture evidence: seeds 3-7 for five models, Transformer without hour encoding, GRU with the hour; rules E13.1-E13.4 | plan `2026-12-24/12-40-ArchitectureEvidenceAndRecalibration` | E14 next |
| E14 | does recalibration (label-free threshold, logistic recalibration on thinned validation) undo the alarm loss; rules E14.1-E14.3 | same plan | **E15** |
| N1–N6 | paper narratives: N1 the proposal's three RQs, N2 AUROC hides the shift, N3 the removal check is blind, N4 five architectures, N5 training the habit away, N6 RQ3 first | plan `2026-12-22/13-40-PaperNarratives` | **N7** |
| M1–M4 | the four measures (Δmask, removal, planted, thinning/transfer) | `docs/current/protocol.md`, section 6 | – |
| S, Δmask | information scores: pattern share, AUROC gain from adding mask and gaps | `CLAUDE.md`, `docs/current/protocol.md` | not to be confused with the readout S_ff below |
| plan P1–P9 | problems found in the data checks, with their fixes | study plan `2026-11-13/17-03-StudyPlanTwoTasks`, section 1 | **clashes** with Parthiv's P1–P4: write "plan P2" |
| Parthiv's P1–P4 | open items from the 26 Nov meeting (P2: train on thinned data; P3: better thinning plots) | `docs/log/ta_feedback.md`, "Results meeting" | write "Parthiv's P2" |
| L1–L3 | Luca's open items from 26 Nov (L1 pattern-free reference, L2 removal above 30%, L3 the "no effect" margin) | `docs/log/ta_feedback.md` | L3 still open |
| T1–T4 | group items from 26 Nov (slides, expectations per model, RQ reframing, ...) | `docs/log/ta_feedback.md` | **clashes** with Luca's week-2 tasks T1–T4 (`docs/log/handoff_week_02_phase0_luca.md`) and with the readout T: qualify |
| H1–H4 | predictions for Transformer and TCN, written before the runs | plan `2026-12-05/14-30-ExtensionModels` (PR #12) | answered 16 Dec: `results/extension_models/README.md` |
| T, C_ff, V_ff, S_ff, C_ab, T_ab | risk readouts: change of predicted log-odds when part of the inputs is removed (T `all` − reference; C only m and δ perturbed; V only the values; S `all` − `values` under full thinning; `_ff` forward fill, `_ab` add-back) | `results/removal_calibration/README.md` (branch `matteo/removal-calibration`) | say "readout T"; S_ff is not the share S |
| Cm_ff, Cg_ff | C_ff split in two: only the mask m thinned (Cm_ff), only the gaps δ thinned (Cg_ff); values clean | plan `2026-12-17/18-40-RiskChecksAndInvarianceTraining` (E9.2) | – |
| K_thin, K_h2 | calibration contrasts: extra change of mean predicted risk of `all` over `values` (thinned; hospital 2) | `results/removal_calibration/README.md`, part D | – |
| R1, R2; R5.1, R5.2 | rules fixed before a run: group thinning (step 2); planted sepsis ruler (step 5) | plan `2026-12-15/16-47-ConsolidateRq2Architectures` | local to that plan |
| part A–D | parts of plan `2026-12-07/14-21-RiskReadoutPatternFree` (A mortality readouts, B–C M2 and Δmask on the busy-hour plant, D sepsis under thinning) | that plan | always "part D of plan 2026-12-07" in other files |
| section 8–10 | sections of plan `2026-11-28/17-16-RemovalCheckCalibration` (8 the design from 30 Nov with its strength grid, 9 the risk shift readout, 10 its test on 72 new runs) | that plan (branch `matteo/removal-calibration`) | not the study plan's sections 1–9: say "section 10 of plan 2026-11-28" |
| step 1, 2, ... | steps of one plan | each plan | always with the plan's name |
| s, q0, q1 | planted habit: strength s = q1/q0; keep probabilities of the planted variable | D21, D24 | – |
| hospital 1, hospital 2 | PhysioNet 2019 systems (challenge sets A and B) | `CLAUDE.md` | never A/B |
| `values`, `pattern`, `all` | input variants | `src/missingness/models/inputs.py` | – |
| forward fill, snapshot, add-back, decoded | views of the inputs (D29) | `src/missingness/data/views.py` | – |
