# Report draft (26 Dec 2026)

Narrative chosen by Luca on 26 Dec: **N2 as the spine** (AUROC hides the shift), **N4 as the
deep-learning section** (five architectures, eight seeds, clock ablation), **N3 as the method
behind it** (the removal check cannot see a planted habit; the risk readout can). Plan of the
narratives: `docs/plans/2026-12-22/13-40-PaperNarratives/plan.md`.

- `main.tex`: the paper, ETH DL 2026 template (`ethdl2026.sty`, `.bst` copied unchanged).
- `references.bib`: the proposal's bibliography (`docs/reference/references.bib`) plus 10 entries
  checked on the publishers' pages on 26 Dec (Le Morvan 2021, Van Calster 2019, Wong 2021,
  Finlayson 2021, Bai 2018, Cho 2014, Kingma 2015, Brier 1950, Cox 1958, Hosmer 1980) and the pages
  of Zhou 2023. Rubanova 2019 has no page range (the NeurIPS page gives none).
- `figures/`: drawn by `python scripts/paper_figures.py` from committed tables only.
- `main.pdf`: compiled in the cloud container (TeX Live 2023). Structure (Luca, 26 Dec): related
  work inside the introduction; data, models and the perturbation protocol under one Methods
  section; no contributions paragraph.

Build: upload this folder to Overleaf, or `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Every number comes from

| Section | Source |
| --- | --- |
| 2.1 Data | `data/README.md`, `docs/reference/study_design.md`, `splits/`, D15 |
| 3.1 RQ1 | `results/extension_models/five_models.csv`, `results/runs.csv`, `results/leak_audit/`, `results/sofa_check_neural/` |
| 3.2 removal check | `results/removal_calibration/README.md` (30 Nov, 1-2 Dec, 7 Dec, 16 Dec sections), `results/extension_models/README.md` |
| 3.3 risk and alarms | `results/metrics_beyond_auroc/` (with the 26 Dec AUROC addendum), `results/risk_checks/` (mask vs gaps), `results/removal_calibration/` (values only, groups, deciles), `results/recalibration/` |
| 3.4 architectures | `results/extension_models/` (H1-H4), `results/architecture_evidence/` |
| 4 training interventions | `results/removal_calibration/` (E8), `results/invariance_training/` (E10), `results/observation_shift/` (E11) |

## How the draft follows Sarah's feedback (`docs/log/ta_feedback.md`)

| Feedback | Where in the draft |
| --- | --- |
| "Sensitivity to measurement changes", not "reliance" | throughout; the alarm metric is called *recall* so "sensitivity" keeps one meaning |
| Same patients in recorded and thinned sets | Section 2.2, first paragraph |
| Thinning removes information too | Section 2.2 "Pattern channel only": values kept, only m and δ thinned; values-only thinning raises risk (3.3) |
| Cite PhysioNet, the datasets, SHAP/MIMIC when named | PhysioNet and both challenge papers cited in Section 2.1; SHAP and MIMIC are not named |
| Unique labels; hospital 1/2, not A/B | Section 2.1 names the two systems once (confirmed in Reyna et al. 2020, item T4) |
| Pattern is "usable" (RQ1 reframed) | Section 3.1 title and text |
| Quantify "no effect" | Section 3.2: bound in units of a planted habit, and "modest, not absent" |
| Deep-learning focus: say why each model should differ, before the results | Section 3.4: predictions written before the runs, and which failed |
| Report positive and negative findings | failed predictions (3.4), failed clock hypothesis, three training negatives (6), utility rule failed (3.3) |
| Data public for everyone | only PhysioNet 2019 and 2012 (open access); no MIMIC or eICU |
| Sepsis label partly built from measurements | Section 2.1 and limitation (1) |

## Open before submission

1. **Group OK on D32 (research questions) and D33 (risk readout, O/E and alarm recall as RQ2
   measures).** The draft uses both; both are still proposed in `docs/log/decisions.md`.
2. **Page limit** of the course report: not found in the repo or the course files here. The
   template allows 8 pages; the draft has about 5.5 pages of main text.
3. **Figures**: two; a third (planted-habit ruler) would replace Table 2 if space allows.
4. The hospital-2 results with EtCO2 (E9.3 decision 7 in `docs/current/conclusions.md`): the
   draft reports them as recorded with a note.
