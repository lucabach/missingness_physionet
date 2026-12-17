# E9 checks without training, E10 invariance training (17 Dec 2026)

*Matteo, with an agent. Branch `matteo/risk-checks` (from `matteo/rq2-architectures`). Agreed
with Matteo on 17 Dec ("lead A and the invariance loss"). Labels from `docs/current/labels.md`.*

## Goal

Firm up the three findings the report would lead with (`docs/current/conclusions.md`, RQ2):
the predicted risk falls when only the measurement pattern thins; the removal check cannot see
it; how much the risk falls depends on the architecture (Transformer least, ODE-RNN most), not
on how much the model gains from the pattern. Then test one deep-learning remedy: a training
loss that asks the model to give the same risk when only the pattern is thinned.

## E9: four checks on the existing sepsis runs (no training)

Runs: part D of plan 2026-12-07 (forward fill `all` and `values`, snapshot `values`, add-back
`all`, seeds 0-2, trained at hospital 1), five models; for E9.3 also the D31 standard runs of
Transformer and TCN. Script `scripts/risk_checks.py`; output `results/risk_checks/`.

- **E9.1 per seed.** The C_ff of each training seed alone, with its 95% patient interval. The
  pooled intervals resample patients only, so they say nothing about the spread over seeds.
- **E9.2 mask and gaps.** Two new channel arms of the thinning: `--channel mask` (only m from
  the thinned records) and `--channel gaps` (only δ). Readouts **Cm_ff** and **Cg_ff** next to
  C_ff. The ODE-RNN reads m but not δ (`models/odernn.py`, hourly grid), so its Cg_ff must be
  exactly 0.
- **E9.3 hospital 2 without EtCO2.** Hospital 1 never measures EtCO2, so its normaliser falls
  back to mean 0, std 1: at hospital 2 the raw value (about 33 mmHg) reaches weights that never
  trained, in 16% of the hospital-2 test patients (485 of 3000; they are septic 2.4 times as
  often, 8.0% against 3.3%). New perturbation `drop_unseen` removes, at test time, every value of
  a variable the training records never contain. Compared: hospital-2 AUROC and
  calibration-in-the-large as recorded and after `drop_unseen`; M4 transfer both ways. This also
  checks the TCN `values` collapse at hospital 2 (AUROC 0.713 -> 0.565, D31).
- **E9.4 alarms.** Per run, the threshold that flags 80% of the positive pre-onset hours on the
  clean hospital-1 test set; then the share still flagged (sensitivity) and the share of all
  pre-onset hours flagged (alarm rate) under thinning (only m and δ; everything) and at
  hospital 2. Turns "the odds fall 9-30%" into missed alarms.

### Rules (fixed before the results, subset all hours unless said)

1. E9.1: the architecture finding is reported as robust only if, **in every seed**, the
   Transformer has the smallest |C_ff| and the ODE-RNN the largest, and every seed's interval
   lies below 0. Otherwise it is reported as "differs between architectures, order not stable
   over seeds".
2. E9.2: ODE-RNN Cg_ff must be 0 (else a bug, stop). For each model, the part with the larger
   |readout| is "where the shift comes through" (descriptive).
3. E9.3: if `drop_unseen` moves any hospital-2 pre-onset AUROC by more than 0.01 (mean of
   seeds), every hospital-2 number (M4 transfer, K_h2, the D31 transfer, RQ3) is re-stated with
   EtCO2 removed. Which version the report uses is a group decision (a D-number); the TCN
   collapse is not reported before this check.
4. E9.4: descriptive. Headline: change of sensitivity under thinning of m and δ only.

## E10: invariance training

Forward-fill `all`, five models, penalty weight w in {1, 10, 100}, seeds 0-2: 45 sepsis runs,
trained at hospital 1. w = 0 is part D's forward-fill `all` run (same config and seeds).

Loss = BCE on the clean record + w x mean over labelled hours of (logit(x, m, δ) -
logit(x, m', δ'))², where m', δ' come from a thinned copy of the same record and x stays clean
(as in C_ff). The copy is drawn fresh every epoch: each patient loses a share p ~ U(0, 0.3) of
its values at random (the removal of E8, not the hospital-2 rates, so the test thinning is not
seen in training). Gradient through both predictions. Config `train.consistency.weight`,
`train.consistency.p_max: 0.3`; run-name tag `_cons-w<w>`. Evaluation: thinning (seeds 0-2),
its pattern channel, `drop_unseen`.

E8 showed the model thinned records with their labels and did not reduce the shift; E10 instead
asks for the same answer on both copies.

Change after the smoke test, before any E10 run (17 Dec, 19:05): the grid was {0.1, 1, 10}. In
the 1-epoch GRU smoke run at w = 1 the penalty was 0.0008 against a loss of 0.10, about 1%, so
w = 0.1 and 1 would barely act. The grid is now {1, 10, 100} (weak to strong). Rules unchanged.

### Rules (fixed before the runs)

Per model, against w = 0, mean of seeds:

- **E10.1 shift shrinks:** |C_ff| at most half its value at w = 0.
- **E10.2 little cost:** hospital-1 pre-onset AUROC within 0.01 of w = 0.
- **E10.3 the gain stays:** `all` - `values` (hospital 1, pre-onset; `values` = part D's
  forward-fill `values` run) at least half its value at w = 0.
- **Reading:** invariance training "works" if one weight meets E10.1-E10.3 in every model.
  Otherwise the result is the trade-off curve (|C_ff| against hospital-1 AUROC per weight).
- Exploratory, no rule: hospital-2 AUROC and calibration (after `drop_unseen`) per weight.

## Steps

1. Code and tests (done in this plan's first commit): channels `mask`/`gaps`, perturbation
   `drop_unseen`, `train.consistency`, `scripts/risk_checks.py`, Modal entrypoints `e9`,
   `e9_results`, `e10_smoke`, `e10`.
2. Modal: `e9` in both workspaces (core models in andreasback2390, Transformer and TCN in
   blackdollar23); `e10_smoke`, then `e10` in both. Estimate 1 USD (E9) + 5 USD (E10).
3. `e9_results` per workspace, `python scripts/risk_checks.py --merge results/risk_checks`;
   README, conclusions rows.
4. E10 analysis script (`scripts/invariance_training.py`), results, README, conclusions rows.
5. Contributions page (`results/contributions/`), updated with E9 and E10.
