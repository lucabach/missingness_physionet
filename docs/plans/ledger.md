# Plans

*Kind: living (update when a plan starts or ends). Map of all docs: [docs/README.md](../README.md).*

Index of the plans in this folder. The work ledger (who did what) is `docs/log/work_ledger.md`.

## Active
- [2026-11-13 Study plan: same analysis on sepsis and mortality](2026-11-13/17-03-StudyPlanTwoTasks/) — problems found in the data checks with their fixes, one protocol for both tasks, order of the training runs.
- [2026-11-18 Week 2 close: protocol, all GRU runs on CPU, handoff to Giulio](2026-11-18/23-11-Week2GruRunsAndHandoff/) — freeze the protocol (`protocol-v1`), run every GRU run on CPU, first conclusions, questions for Sarah, clean week-3 handoff.
- [2026-11-28 Calibrate the removal check (L3): planted busy-hour rule](2026-11-28/17-16-RemovalCheckCalibration/) — how large a busy-hour sensitivity M2 can detect, and the margin for "no effect"; proposed (Matteo), to agree with Luca.
- [2026-11-28 RQ2 redesign: a reference model that cannot see the pattern](2026-11-28/15-50-RQ2PatternFreeReference/) — leak audit, channel intervention, common-schedule (snapshot) view (L1, D29 proposed).
- [2026-12-02 Calibrate the removal check: odds-shift lead and planted habit](2026-12-02/11-00-CalibrateRemovalCheck/) — lead test on GRU, GRU-D, ODE-RNN with the rule fixed in advance, then planted-habit calibration of add-back Δmask and thinning.
- [2026-12-15 Consolidate RQ2, then other architectures and pattern augmentation](2026-12-15/16-47-ConsolidateRq2Architectures/) — steps 2-5 done (group thinning, E8, sepsis ruler, D31 and E7 on Transformer and TCN, H1-H4 answered); next: the written RQ2 answer (Matteo).
- [2026-12-17 E9 checks without training, E10 invariance training](2026-12-17/18-40-RiskChecksAndInvarianceTraining/) — per-seed order, mask vs gaps, hospital 2 without EtCO2, missed alarms; a loss that asks for the same risk when only the pattern thins.
- [2026-12-22 Paper narratives: five drafts and how to choose](2026-12-22/13-40-PaperNarratives/) — five storylines (N1-N5) built from the findings overview, what each still needs, a suggested pick and the decisions it needs.

## Noteworthy finished
- [2026-12-24 E13 and E14: firmer evidence for N4, a simple fix for N2](2026-12-24/12-40-ArchitectureEvidenceAndRecalibration/) — done 24 Dec: the Transformer shifts least on 8 seeds (E13.1 holds), not because of its clock; a label-free threshold re-set recovers two thirds of the alarm loss.
- [2026-12-23 E12: metrics beyond AUROC](2026-12-23/21-30-MetricsBeyondAuroc/) — calibration, alarm precision and the challenges' own scores under thinning, done 24 Dec: risk numbers and alarm sensitivity move under thinning while AUROC and Brier barely do; same mortality AUROC hides O/E 0.81-1.56.
- [2026-12-05 Transformer and TCN through the full protocol](2026-12-05/14-30-ExtensionModels/) — done 16 Dec, run by Matteo on Modal (see the 2026-12-15 plan), predictions H1–H4 written first (D31, proposed).
- [2026-12-07 Risk readout with a pattern-free reference](2026-12-07/14-21-RiskReadoutPatternFree/) — done 7 Dec: the channel risk readout detects weak planted habits and bounds the real models (mortality); M2 blind up to 50%; Δmask tracks at half size; sepsis thinning lowers predicted risk 13-25% through the pattern and costs calibration (Matteo, preview).
