# E10: invariance training (training the testing habit away)

**RQ2, the deep-learning angle. Status: report, as a negative** (proposed, 17 Dec; the group
decides). Plan and rules, fixed before the runs:
`docs/plans/2026-12-17/18-40-RiskChecksAndInvarianceTraining/plan.md`.

**Headline.** A loss that asks for the same risk on a record and on its thinned copy removes the
fall of the predicted risk (at weight 1 it keeps 6-49% of it, at weight 10 at most 8%), but it
takes the pattern's useful information with it: hospital-1 AUROC drops by 0.009-0.033 at weight
1, the gain over the `values` model shrinks to 13-70% of its size, and hospital-2 AUROC gets
worse in every model. By the rules (E10.1-E10.3 in every model at one weight) it does not work.

## Design

Forward-fill `all`, five models, sepsis, trained at hospital 1, seeds 0-2; weight w in {1, 10,
100} (45 runs) against part D's runs (w = 0, same config and seeds). Loss = BCE on the clean
record + w x mean squared change of the logit when only m and δ come from a thinned copy (values
clean, as in the readout C_ff). The copy is drawn fresh each epoch: each patient loses a share
p ~ U(0, 0.3) of its values at random (the removal of E8), so the hospital-2 rates of the test
are never seen in training. Readouts: C_ff under thinning to hospital-2 rates (hospital-1 test
patients, all hours), hospital-1 AUROC before onset, the gain over part D's forward-fill
`values` runs (paired patient bootstrap), hospital-2 AUROC before onset and calibration with
EtCO2 removed (E9.3). Means of 3 seeds. Table: `e10_summary.csv`; rules: `e10_verdict.json`.

## Result

Against w = 0, per model:

| | C_ff left at w = 1 | hospital-1 AUROC, w = 1 | gain kept, w = 1 | hospital-2 AUROC, w = 1 | C_ff left at w = 10 |
| --- | --- | --- | --- | --- | --- |
| GRU | 37% | -0.009 | 70% | -0.014 | 4% |
| GRU-D | 20% | -0.011 | 56% | -0.007 | 3% |
| ODE-RNN | 6% | -0.033 | 13% | -0.016 | 0% |
| Transformer | 49% | -0.022 | 39% | -0.030 | 8% |
| TCN | 32% | -0.017 | 64% | -0.038 | 2% |

- **E10.1 holds** at every weight: the fall of the risk shrinks by half or more in every model,
  and is gone at w = 10 (C_ff within ±0.008 log-odds).
- **E10.2 fails** at every weight: only the GRU stays within 0.01 hospital-1 AUROC (at w = 1).
- **E10.3 fails** at every weight: the ODE-RNN and the Transformer keep less than half their
  gain at w = 1; at w = 10 no model keeps more than 27%.
- **"Works": no.** The GRU alone meets all three at w = 1.
- Hospital 2 (exploratory): AUROC is lower at every weight in every model (-0.007 to -0.038 at
  w = 1). Making the model ignore the testing pattern does not help it at the hospital that tests
  differently. Calibration-in-the-large at hospital 2 stays within 0.007.
- Reading: within one model, the shift under thinning and the AUROC the pattern adds are the same
  signal; training one away removes the other. Across models the link is looser (the
  Transformer gains as much as the others with a smaller shift, E9.1), so the architecture
  matters more than this training fix.
- E8 (random removal as augmentation) did not shrink the shift; E10 (asking for the same answer)
  does, at this cost.

## Rebuild

```bash
MODAL_PROFILE=andreasback2390 modal run --detach scripts/modal_runs.py::e10 --models "gru grud odernn"
MODAL_PROFILE=blackdollar23 modal run --detach scripts/modal_runs.py::e10 --models "transformer tcn"
MODAL_PROFILE=andreasback2390 modal run scripts/modal_runs.py::e10_results --part core --models "gru grud odernn"
MODAL_PROFILE=blackdollar23 modal run scripts/modal_runs.py::e10_results --part ext --models "transformer tcn"
python scripts/invariance_training.py --merge results/invariance_training
```

## Explainer page

[Training the testing habit away (E10)](https://claude.ai/artifact/LZpWVuhcAAhRxjqKSsqAVw)
(slug 9e72b6a0-c7f2-43d3-91a2-c330e8e74692, private until shared): one made-up patient and the
GRU step by step, the training step as a diagram with a worked example of the extra loss, then all
five models (the shift, what the pattern adds over the values at hospitals 1 and 2), why, and the
verdict. Rebuild: `python results/invariance_training/build_page.py` (template.html ->
index.html; numbers from `e10_summary.csv`, `e10_verdict.json` and `results/risk_checks/`).
