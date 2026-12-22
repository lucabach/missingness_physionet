# Cluster notes

*Kind: living (fill in what actually worked). Map of all docs: [docs/README.md](../README.md).*

To be filled in by whoever sets up the cluster (week 2–3). Record what actually worked:

- Login host and how to get access:
- Partition / account and GPU request syntax (update `slurm/train.sbatch`):
- Where to put data (scratch path) → `export MISSINGNESS_DATA_DIR=...`
- Python setup on the cluster (module load, venv):
- Typical queue wait and run times:

## Modal (CPU containers, used since 28 Nov)

The student cluster is still not set up. The L3 calibration runs (E7) go to Modal instead,
on Matteo's workspaces (free Starter plan: 30 USD of compute credit per workspace and month;
volume storage free up to 1 TiB). No GPU: the mortality models are small.

- **Runner:** `scripts/modal_runs.py`. The image has CPU torch 2.15 and the package versions of
  our `.venv`; code, configs, splits and `data/processed/physionet2012` ship with it.
- **Run folders:** volume `missingness-runs`, mounted at `/runs` (`/runs/outputs` =
  `MISSINGNESS_OUTPUT_DIR`). Copy down with `modal volume get missingness-runs /outputs/<run>
  outputs/`. Delete the volume when the project ends.
- **Speed:** mortality GRU about 7 s per epoch on 4 cores (laptop, 14 cores: about 4 s).
- **Commit:** each run records the laptop's commit through `MISSINGNESS_GIT_COMMIT`.

Spend (cost from `modal billing report`, not estimates):

| Date | Workspace | What | Resources | Cost (USD) |
| --- | --- | --- | --- | --- |
| 2026-11-28 | andreasback2390 | L3: smoke test, removal on 24 planted-HR GRU runs, 8 pilot GRU runs, measures | 4 cores / 4 GiB per run, 8 cores for measures | 0.43 |
| 2026-11-30 | andreasback2390 | L3: second pilot, 90 grid runs with the removal check, measures | same | 1.80 (report at 14:37, can lag) |
