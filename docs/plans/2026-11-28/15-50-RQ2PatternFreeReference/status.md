Status: active

## Done (28 Nov)

- Option chosen by Luca: leak audit + channel intervention + snapshot view (D29, proposed).
- Code with tests on synthetic data: `preprocessing.decode_mask`, `snapshot_values`,
  `featurize(view=...)`; `data/views.py` (config `features`, snapshot widths resolved from the
  training records and saved in the run config); `eval/leak.py` and `scripts/leak_audit.py`;
  `evaluate.py --channel`, `scripts/evaluate_runs.py --channel`; new measures in
  `scripts/measures.py`; `view` column in `results/runs.csv` and `results/measures.csv`.

- Real data (28 Nov): snapshot widths set from the coverage table (vitals 4 h, labs 24 h);
  leak audit in `results/leak_audit/`: 81% (mortality), 85% / 88% (sepsis, hospitals 1 and 2)
  of measurements are visible as a change of x. Preview: GRU mortality pattern model 0.770 on
  the true mask vs 0.757 on the mask rebuilt from x (seed 0).

- Mortality, 54 runs (3 models x 6 variants x 3 seeds), evaluated incl. channel intervention
  (28 Nov, cloud): `results/rq2_redesign/`. Decoded gap 0.000-0.024 (pattern almost fully
  decodable from x); snapshot check passes (all_snapshot - values_snapshot within +-0.01) but
  the snapshot costs 0.08-0.10 AUROC; channel M2 about 0; M2_ref_snapshot is driven by the
  reference, not pattern sensitivity (see README).

- cov90 snapshot variant (18 mortality runs, 28 Nov): 12 of 37 variables, no gain.
- Sepsis, 54 runs, evaluated incl. thinning and channel (29 Nov): `results/rq2_redesign/`.
  Decoded gap 0.02-0.03 at hospital 1 (leak partial); snapshot check 0.004-0.016 (all CIs
  include 0, gate depends on L3); thinning only m and delta costs the `all` models
  0.019-0.023 AUROC, thinning only values about 0.

- Model-vs-model contrasts (29 Nov, `scripts/model_contrasts.py`): no differences in thinning or
  Δmask; weak hint that GRU-D is slightly more sensitive to state-dependent removal (~0.005).
- Narrow bins, 72 runs (29 Nov): 2 h and 1 h vital bins recover at most 0.02 AUROC; bin width is
  not the lever, snapshot stays a check.
- Add-back, 18 runs (29-30 Nov, view `snapshot-addback`): snapshot values + true hourly m/delta.
  Δmask vs pattern-free reference 0.042 (mortality), 0.065-0.074 (hospital 1); thinning 0.026-0.035,
  all above 0; M2 about 0; no clear model differences.
- Whole-busy-hour removal at 35/40/45/50% (30 Nov, evaluation of 72 runs): raw random − state gap
  within −0.02 and +0.03 for all models, pattern-free included, with no trend in the rate. Only
  hospital 1 at p = 0.5 is consistent (M2_addback +0.014 to +0.031, all 3 models), not at 0.45.
  Hospital 2 reaches only 43% at p = 0.5. See results/rq2_redesign/README.md.

## Next

1. Group confirms D29 and the widths.
2. Set the L3 margin (decides the sepsis snapshot gate).
3. Decide whether the channel arms become the main M2/M4 variant in the report; how
   M2_ref_snapshot is reported (mortality reference reacts to information loss).

## Blockers

- D29 needs the group's confirmation; the L3 margin is needed for the snapshot check.
