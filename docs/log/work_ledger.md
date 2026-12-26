# Work ledger

*Kind: log (append one line per piece of work). Map of all docs: [docs/README.md](../README.md).*

One line per piece of work: who did it, on which branch, and what came out of it. It lets us
see what the four of us (and our agents) are working on without reading every branch. It is an
index, not a report: details go in the PR, `docs/decisions.md`, `docs/handoffs/` or `results/`.

## Rules

1. **Look before you start.** Run `bash scripts/ledger.sh` (it lists the lines of all
   branches, not only yours) and check whether someone is already on your topic. If so, talk
   to them before you start.
2. **One line per piece of work**, added at the bottom before you push. A piece of work is
   one topic on one branch, however many commits or agent sessions it took. Never one line
   per commit.
3. **`start`, `done`, `dropped`.** Work that is finished at its first push gets a single
   `done` line. Longer work gets a `start` line at its first push and a `done` or `dropped`
   line when it ends.
4. **Write the outcome.** A `done` line says what was found or built, not what was tried:
   "non-septic records end at ICU hour 59", not "looked at record lengths". At most 25 words,
   plus one pointer in `where` (PR, decision number or file).
5. **Append only.** Never edit, reorder or delete a pushed line, yours or anyone else's. To
   correct a line, add a new one.
6. **Merging.** `.gitattributes` sets `merge=union` for this file, so a merge keeps the lines
   of both branches without a conflict. If GitHub still reports a conflict here, run
   `git merge origin/main` on your branch (this resolves it) and push. When two branches
   worked on the same topic, whoever unites them adds one `merged` line with the joint
   conclusion and which version was kept.
7. **Size.** If the table has more than 60 lines at a Sunday handoff, the week's owner moves
   the lines older than two weeks to `docs/ledger_archive.md`. Nobody else removes lines.

Columns: `who` is the teammate's first name, with `+agent` if an AI agent did most of the
work. `area` is one of `data`, `perturb`, `models`, `baselines`, `eval`, `runs`, `analysis`,
`docs`, `infra`.

## Ledger

| date | who | branch | area | status | what | where |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-13 | matteo+agent | matteo/ledger | docs | done | Work ledger with union merge, and `scripts/ledger.sh` to list the lines of all branches | this file |
| 2026-11-13 | matteo+agent | (private probe repo) | analysis | start | Check of the proposal against the 2019 and 2012 data: non-septic records end at ICU hour 59, at most 10 positive hours per patient; report follows | – |
| 2026-11-13 | matteo+agent | matteo/study-design | docs | done | Why two tasks (label and cohort caveats of the sepsis data) and a proposed study plan: 10 problems with fixes, one protocol, run order | `docs/study_design.md`, `docs/plans/` |
| 2026-11-17 | luca+agent | luca_branchmann | data | done | Phase 0 + gate: cut at hour 59 kills the clock (time-only 0.71→0.58); after it pattern-only 0.70 vs values 0.72 (sepsis, hospital 1) | D15–D19, `docs/handoffs/week-02.md` |
| 2026-11-18 | matteo+agent | matteo/protocol-v1 | runs | start | Protocol frozen as `protocol-v1` (D20–D23); all GRU runs on CPU. Baseline fix: the hospital-2 drop of gradient boosting was early-stopping leakage | D20–D23, `docs/plans/2026-11-18/` |
| 2026-11-19 | matteo+agent | matteo/protocol-v1 | runs | done | All 104 GRU runs on CPU: pattern mostly redundant, no removal sensitivity (M2 ≈ 0), planted pattern redesigned and found, more transfer loss with pattern | `docs/current/conclusions.md` |
| 2026-11-20 | matteo+agent | matteo/handoff-figures | docs | done | Week-2 handoff shows the four GRU findings with one figure each; `scripts/plot_findings.py --model <m>` draws the same for GRU-D and ODE-RNN | `docs/log/handoff_week_02.md` |
| 2026-11-20 | giulio+agent | giulio/week3 | models | start | Implemented GRU-D and ODE-RNN for the three input variants in the shared training pipeline | D25–D26 |
| 2026-11-20 | giulio+agent | giulio/week3 | runs | done | Both deep models completed eight configurations per task and the full 96-run post-tuning matrix | D25–D26 |
| 2026-11-24 | luca+agent | claude/project-thread-uxhuch | perturb | start | Whole-busy-hour removal (state vs matched random) at 20/25/30% for all three models; code and test in, runs pending | D27 (proposed) |
| 2026-11-24 | luca+agent | claude/project-thread-uxhuch | runs | done | Cloud retrain of the 36 core runs reproduces the week-3 measures; whole-busy-hour removal at 20/25/30% gives M2 ≈ 0 (2 of 18 sepsis checks significant, no trend) | D27 (proposed), `results/cloud_retrain_2026-11-24/` |
| 2026-11-26 | luca+agent | claude/project-thread-td20j4 | runs | done | SOFA check for GRU, GRU-D, ODE-RNN (63 runs): hiding the SOFA pattern costs +0.009 to +0.015 before onset at hospital 1; beyond random draws only for GRU-D (both hospitals) and GRU (hospital 2) | D28 (proposed), `results/sofa_check_neural/` |
| 2026-11-28 | matteo+agent | matteo/removal-calibration | analysis | start | Calibrating the removal check (L3): a planted busy-hour habit worth 0.17–0.18 AUROC gives M2 of 0.004–0.005; the check cannot see it (preview, 90 runs) | `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/` |
| 2026-12-01 | matteo+agent | matteo/removal-calibration | analysis | start | A second readout of the saved planted runs (how far the predicted risk moves, no training) fails its own rule; both removal arms move risk alike, which is why M2 misses a planted habit. One-arm shift sees every planted strength but was chosen afterwards (preview) | `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/` |
| 2026-12-02 | matteo+agent | matteo/removal-calibration | runs | start | The one-arm risk shift passes a rule fixed beforehand on 72 new runs: planted habits of 0.005 to 0.017 AUROC are seen that M2 missed at 0.17; real models respond weakly (6%, 7% and 3% of odds), below a planted habit worth 0.010 / 0.005 / 0.017 (preview) | `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/` section 10 |
| 2026-12-07 | matteo+agent | matteo/removal-calibration | docs | done | CLAUDE.md: every published page (claude.ai artifact) has an up-to-date source file in the repo, committed with its row in `docs/current/pages.md`; its findings also in the topic README | `CLAUDE.md`, `docs/current/pages.md` |
| 2026-12-07 | matteo+agent | matteo/removal-calibration | docs | done | Page for the group: what Luca ran for RQ2 (PR #10) and what the calibration ran, Δmask with its three views, the risk readout, a proposed RQ2 answer (not a decision) | `results/removal_calibration/rq2_luca_and_us.html`, `docs/current/pages.md` |
| 2026-11-28 | luca+agent | claude/project-thread-jyusky | analysis | start | RQ2 pattern-blind reference (L1): built and tested; forward fill shows 81–88% of measurements to the values model, and the mortality pattern rebuilt from x alone reaches 0.757 vs 0.770 (GRU, seed 0); snapshot and channel runs pending | D29 (proposed), `docs/plans/2026-11-28/15-50-RQ2PatternFreeReference/` |
| 2026-11-30 | luca+agent | claude/project-thread-jyusky | runs | done | Whole-busy-hour removal at 35–50% (forward fill, pattern-free snapshot, add-back; 72 runs): random − state stays within −0.02 and +0.03 with no trend; only hospital 1 at p = 0.5 is consistent across models | D27/D29 (proposed), `results/rq2_redesign/` |
| 2026-12-02 | luca+agent | claude/project-thread-jyusky | runs | done | Removal-check calibration: planted whole-lab-draw habit (GRU, 60 runs): M2 ≈ 0 at every strength, Δmask tracks the habit (ff 0.006→0.069), odds-shift lead detects it but saturates; lead test on real models mixed across architectures | plan 2026-12-02/11-00-CalibrateRemovalCheck, `results/rq2_redesign/` |
| 2026-12-02 | luca+agent | claude/project-thread-jyusky | runs | done | Planted habit for GRU-D/ODE-RNN mortality (120 runs: lead and Δmask track the habit in every architecture, M2 ≈ 0) and sepsis GRU (60 runs: M4 thinning tracks the habit at about a third of the truth) | plan 2026-12-02/11-00-CalibrateRemovalCheck, `results/rq2_redesign/` |
| 2026-12-07 | matteo+agent | matteo/removal-calibration | plan | start | Plan with rules fixed before any run: the risk readout against the pattern-free reference (add-back) and in the channel arm, with the fine planted ruler; M2 at 35–50% on planted runs; Δmask on the busy-hour plant | `docs/plans/2026-12-07/14-21-RiskReadoutPatternFree/` |
| 2026-12-07 | matteo+agent | matteo/removal-calibration | runs | done | Plan 2026-12-07 parts A-D (108 runs, 108 evaluations, 3.9 USD): channel risk readout passes and bounds the real models below a planted habit of s = 1.1; M2 blind up to 50%; Δmask tracks at half size; sepsis thinning lowers predicted risk 13-25% through m and delta and costs calibration (preview) | `results/removal_calibration/README.md` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | models | start | Added a causal Transformer extension for the existing tuning and ablation experiments on both tasks | `configs/model/transformer.yaml` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | runs | start | Completed the first full-input Transformer tuning configuration for mortality and sepsis, seed 0, validation only | `docs/current/experiments.md` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | models | start | Added LSTM and causal TCN extensions for the matched six-model validation comparison | `configs/model/lstm.yaml`, `configs/model/tcn.yaml` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | runs | done | Compared LSTM and TCN with four existing architectures at a common grid point on both validation sets, including paired differences from the Transformer | D30, `results/validation_models.csv` |
| 2026-12-15 | matteo+agent | matteo/rq2-architectures | docs | start | Project state after reading all branches; RQ rewording proposed; plan for the RQ2 readouts on Transformer and TCN (E1) and pattern augmentation (E2); PR #11 merged into this branch, Transformer and TCN pass the channel-arm smoke | `docs/plans/2026-12-15/16-47-ConsolidateRq2Architectures/` |
| 2026-11-28 | matteo+agent | matteo/removal-calibration | analysis | start | Calibrating the removal check (L3): a planted busy-hour habit worth 0.17–0.18 AUROC gives M2 of 0.004–0.005; the check cannot see it (preview, 90 runs) | `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/` |
| 2026-12-01 | matteo+agent | matteo/removal-calibration | analysis | start | A second readout of the saved planted runs (how far the predicted risk moves, no training) fails its own rule; both removal arms move risk alike, which is why M2 misses a planted habit. One-arm shift sees every planted strength but was chosen afterwards (preview) | `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/` |
| 2026-12-02 | matteo+agent | matteo/removal-calibration | runs | start | The one-arm risk shift passes a rule fixed beforehand on 72 new runs: planted habits of 0.005 to 0.017 AUROC are seen that M2 missed at 0.17; real models respond weakly (6%, 7% and 3% of odds), below a planted habit worth 0.010 / 0.005 / 0.017 (preview) | `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/` section 10 |
| 2026-12-07 | matteo+agent | matteo/removal-calibration | docs | done | CLAUDE.md: every published page (claude.ai artifact) has an up-to-date source file in the repo, committed with its row in `docs/current/pages.md`; its findings also in the topic README | `CLAUDE.md`, `docs/current/pages.md` |
| 2026-12-15 | matteo+agent | matteo/docs-protocol | docs | done | The protocol in one place (`docs/current/protocol.md`: rules, the 64 runs per model, evaluation, measures, additions since protocol-v1, status per model); research questions in force and a proposed rewording side by side (D32, proposed); CLAUDE.md and the docs map brought up to date (extensions, stale conclusions, code map) | `docs/current/protocol.md`, `docs/current/research_questions.md` |
| 2026-12-16 | matteo+agent | matteo/rq2-architectures | results | done | D31 run on Modal for Transformer and TCN (128 runs) with E1 readouts; Luca's H1-H4 answered (H4 holds, H1-H3 not); five-model table and exploratory RQ3 figure | `results/extension_models/README.md` |
| 2026-11-26 | luca+agent | claude/project-thread-r09s4z | docs | done | Results meeting with Sarah logged and checked against the repo: corrections, positive/negative findings, open items with owners (Q10) | `docs/log/ta_feedback.md` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | models | start | Added a causal Transformer extension for the existing tuning and ablation experiments on both tasks | `configs/model/transformer.yaml` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | runs | start | Completed the first full-input Transformer tuning configuration for mortality and sepsis, seed 0, validation only | `docs/current/experiments.md` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | models | start | Added LSTM and causal TCN extensions for the matched six-model validation comparison | `configs/model/lstm.yaml`, `configs/model/tcn.yaml` |
| 2026-12-02 | giulio+agent | giulio/transformer-experiments | runs | done | Compared LSTM and TCN with four existing architectures at a common grid point on both validation sets, including paired differences from the Transformer | D30, `results/validation_models.csv` |
| 2026-12-16 | matteo+agent | matteo/labels | docs | done | One registry of every short name (D, E, M, H, P, L, T, Q, readouts, rules, plan parts) with its source, the next free number and the known clashes; CLAUDE.md points to it | `docs/current/labels.md` |
| 2026-12-16 | matteo+agent | matteo/rq2-architectures | docs | done | Status page: open branches and PRs, our RQ2 experiments, D31 and H1-H4 charts, labels, RQ status; D31 figures as images | `results/rq2_status/`, `results/extension_models/d31_*.png` |
| 2026-12-16 | matteo+agent | matteo/labels | docs | done | Findings overview: conclusions.md rewritten as one row per experiment (status report/support/dropped/open) for all five models and the decisions still needed; CLAUDE.md rule for naming experiments and recording results; results/README.md index of folders | `docs/current/conclusions.md` |
| 2026-12-16 | matteo+agent | matteo/rq2-architectures | docs | done | Overview page rebuilt (results/overview/, same link): findings most important first, map of sections, drops drawn going down; D31 images redrawn the same way | `results/overview/` |
| 2026-12-17 | matteo+agent | main | docs | done | Merged #9 (Luca, meeting notes) and #11 (Giulio, extension models; decisions.md: D29, D30, D32 kept in order) into main, then the organizational docs (labels.md, conclusions.md as the findings overview, CLAUDE.md rules, results/README.md); references to PR #9 and #11 updated | `docs/current/` |
| 2026-12-17 | matteo+agent | matteo/risk-checks | analysis | done | E9: C_ff per seed, mask vs gaps (new channels), hospital 2 without EtCO2 (new `drop_unseen`), alarms at a fixed threshold; E10 invariance training coded, smoke-tested and launched (45 runs); contributions page | `results/risk_checks/`, `results/contributions/`, plan 2026-12-17 |
| 2026-12-17 | matteo+agent | matteo/risk-checks | analysis | done | E10 invariance training, 45 runs: removes the shift but costs hospital-1 AUROC and the pattern's gain, hospital 2 worse; rules E10.1-E10.3: does not work. Contributions page v2 | `results/invariance_training/`, `results/contributions/` |
| 2026-12-17 | matteo+agent | matteo/risk-checks | docs | done | E10 explainer page (one patient, the GRU step by step, the pattern's worth over the values at both hospitals); contributions page links to it | `results/invariance_training/` |
| 2026-12-05 | luca+agent | claude/project-thread-as2so1 | docs | start | Plan, predictions H1–H4 and driver `slurm/run_extension.sh` for Transformer and TCN through the full protocol; runs handed to Giulio | D31 (proposed), `docs/plans/2026-12-05/14-30-ExtensionModels/` |
| 2026-12-22 | luca+agent | claude/project-thread-4t0fa2 | docs | start | Integration branch for main: Matteo's `risk-checks` (with `removal-calibration`, `rq2-architectures`, PR #14, #15) and Luca's D31 plan (PR #12, conflicts in decisions.md and plans ledger resolved, D31 before D32); five paper narratives (N1-N6) and a trade-off guide | `docs/plans/2026-12-22/13-40-PaperNarratives/` |
| 2026-12-22 | parthiv+agent | parthiv/thinning-distribution-matching | runs | done | Training-time thinning (Parthiv's P2, now E11): 9 GRU runs, recorded / uniform / marginal (Zhou et al. 2023); rate gap 4.9 → 1.7 points, no hospital-2 gain; co-observation and count diagnostics (line added by Luca at merge) | `results/observation_shift/`, PR #18 |
| 2026-12-22 | luca+agent | claude/project-thread-4t0fa2 | docs | done | Merged PR #18; E11 label, findings rows, results index; H1/H2 renamed hospital 1/2 in its READMEs; paper narratives updated with E11 | `docs/current/conclusions.md`, plan 2026-12-22/13-40-PaperNarratives |
| 2026-12-23 | luca+agent | claude/project-thread-4t0fa2 | plan | start | E12 metrics beyond AUROC: plan and rules E12.1-E12.4 before any number; retrain in the cloud container | plan 2026-12-23/21-30-MetricsBeyondAuroc |
| 2026-12-24 | luca+agent | claude/project-thread-4t0fa2 | runs | done | E12: 30 runs in the cloud container, calibration / alarm / challenge metrics; O/E +0.20 to +0.50 and alarm sensitivity −7 to −11 points under thinning of m and δ while AUROC −0.02 and Brier 0; mortality AUROC equal, O/E 0.81-1.56 | `results/metrics_beyond_auroc/` |
| 2026-12-24 | luca+agent | claude/project-thread-4t0fa2 | runs | done | E13 (56 sepsis runs: 8 seeds per model, Transformer without clock, GRU with clock) and E14 (label-free threshold and recalibration on thinned validation); D33 drafted (proposed) | `results/architecture_evidence/`, `results/recalibration/` |
| 2026-12-26 | luca+agent | claude/project-thread-4t0fa2 | report | done | Report draft (N2 spine, N4, N3) in `report/paper/`: ETH DL template, 2 figures, 10 references checked; E12 addendum: AUROC change intervals (all below 0) | `report/paper/`, `results/metrics_beyond_auroc/` |
