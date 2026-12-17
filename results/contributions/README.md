# Page: Values or Habits?: our three contributions

**All RQs. Status: report draft** (Matteo, 17 Dec; for the group and Sarah). The project's three
claims in plain words, one chart each, then what did not work and what is still running:

1. When a hospital tests less, the risk score drops and alarms go quiet, while AUROC slips only
   a little (sepsis, hospital-1 patients thinned to hospital 2's test rates, values kept: odds
   -9% to -30%; an alarm set at 80% flags 67-73%; AUROC -0.020 to -0.027). Why: the models read
   a long wait since the last test as good health (E9.2).
2. The usual removal check (M2) cannot see a testing habit, even one worth 0.17-0.18 AUROC.
3. Gaining from the pattern does not have to mean depending on it: the Transformer gains as much
   as the others but its risk falls least, in every training seed (E9.1) and in mortality.

A deep-learning fix (E10, section 5): a loss that asks for the same risk on a thinned copy removes
the shift, but takes the pattern's useful information with it and does not help at hospital 2.
Found on the way: EtCO2 reached the models raw at hospital 2 (E9.3). Section 7: decisions for the
group.

The full overview of every result stays `results/overview/` (and `docs/current/conclusions.md`).

## Rebuild and publish

```bash
python results/contributions/build_data.py     # data.json + index.html from the results tables
```

`build_data.py` reuses the readers of `results/overview/build_data.py` and adds
`results/risk_checks/` (E9) and, once it exists, `results/invariance_training/` (E10). Published
to https://claude.ai/artifact/DM7VxPihSNPnZCeywcGYuZ (slug 63fc8b6b-84f3-4f55-97a4-deb6c227260c) (private until shared); row in `docs/current/pages.md`.
