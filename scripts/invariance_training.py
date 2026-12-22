"""E10 (plan 2026-12-17): invariance training, read against the part-D runs (weight 0).

    python scripts/invariance_training.py --outputs <sepsis runs> --models gru grud odernn \
        --out <folder>
    python scripts/invariance_training.py --merge results/invariance_training
    # on Modal: modal run scripts/modal_runs.py::e10_results (once per workspace), then --merge

Per model and penalty weight w (0 = part D's forward-fill `all` runs; seeds 0-2):

- C_ff: change of predicted log-odds when only m and delta are thinned to hospital-2 rates
  (hospital-1 test patients, all hours), as in ``sepsis_readout``;
- hospital-1 AUROC before onset, and the gain over part D's forward-fill `values` runs (paired
  patient bootstrap);
- hospital 2 (EtCO2 removed, E9.3): AUROC before onset and calibration-in-the-large.

Rules E10.1-E10.3 (plan, fixed before the runs), per model against w = 0, means of seeds:
E10.1 |C_ff| at most half; E10.2 hospital-1 AUROC within 0.01; E10.3 the gain at least half.
"It works" if one weight meets all three in every model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.eval.metrics import auroc
from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepsis_readout as sr  # noqa: E402
from measures import contrast, load_pred  # noqa: E402

SEEDS = (0, 1, 2)
WEIGHTS = (0.0, 1.0, 10.0, 100.0)
H1, H2 = "test_hospital1", "test_hospital2"
DROP = "drop_unseen_seed0"
N_BOOT = 1000
OUT = REPO_ROOT / "results" / "invariance_training"


def run_dir(outputs: Path, model: str, w: float, seed: int) -> Path:
    tag = "" if w == 0 else f"_cons-w{w:g}"
    return outputs / f"physionet2019_{model}_all{tag}_seed{seed}"


def c_ff(runs: list[Path], subset: str) -> dict:
    x = sum(sr.patient_moves(r, "pattern", subset) for r in runs) / len(runs)
    t, lo, hi = sr.boot_mean(x.to_numpy())
    return {"t": t, "lo": lo, "hi": hi}


def mean_auroc(frames: list[pd.DataFrame], subset: str) -> float:
    vals = []
    for f in frames:
        k = sr.subset_mask(f, subset)
        vals.append(auroc(f["label"][k], f["score"][k]))
    return float(np.mean(vals))


def summary_rows(outputs: Path, models: list[str]) -> list[dict]:
    rows = []
    for m in models:
        values = [sr.run_dir(outputs, m, "ff_values", k) for k in SEEDS]
        for w in WEIGHTS:
            runs = [run_dir(outputs, m, w, k) for k in SEEDS]
            if not all((r / "predictions").exists() for r in runs):
                continue
            c = c_ff(runs, "all")
            h1 = [load_pred(r, H1) for r in runs]
            n = len(SEEDS)
            frames = h1 + [load_pred(r, H1) for r in values]
            gain = {s: res for s, _, res, _ in contrast(
                frames, [1 / n] * n + [-1 / n] * n, "hourly", ["auroc"], N_BOOT, 0)}  # fmt: skip
            row = {"model": m, "weight": w, "c_ff": c["t"], "c_ff_lo": c["lo"],
                   "c_ff_hi": c["hi"], "auroc_h1": mean_auroc(h1, "pre_onset"),
                   "gain": gain["pre_onset"]["value"], "gain_lo": gain["pre_onset"]["lo"],
                   "gain_hi": gain["pre_onset"]["hi"]}  # fmt: skip
            h2 = [load_pred(r, H2, DROP) for r in runs]
            if all(f is not None for f in h2):
                row["auroc_h2"] = mean_auroc(h2, "pre_onset")
                row["citl_h2"] = float(np.mean([(f["score"] - f["label"]).mean() for f in h2]))
            rows.append(row)
    return rows


def verdict(table: pd.DataFrame) -> dict:
    """Rules E10.1-E10.3 per weight; "works" if one weight meets all three in every model."""
    base = table[table["weight"] == 0].set_index("model")
    out: dict = {}
    for w in sorted(set(table["weight"]) - {0.0}):
        t = table[table["weight"] == w].set_index("model")
        models = [m for m in t.index if m in base.index]
        r1 = all(abs(t.loc[m, "c_ff"]) <= 0.5 * abs(base.loc[m, "c_ff"]) for m in models)
        r2 = all(t.loc[m, "auroc_h1"] >= base.loc[m, "auroc_h1"] - 0.01 for m in models)
        r3 = all(t.loc[m, "gain"] >= 0.5 * base.loc[m, "gain"] for m in models)
        out[f"w={w:g}"] = {"E10.1_shift_halved": r1, "E10.2_little_cost": r2,
                           "E10.3_gain_kept": r3, "models": models}  # fmt: skip
    out["works"] = any(v["E10.1_shift_halved"] and v["E10.2_little_cost"]
                       and v["E10.3_gain_kept"] for v in out.values())  # fmt: skip
    return out


def merge(folder: Path) -> None:
    parts = sorted((folder / "parts").glob("*/e10_summary.csv"))
    table = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    table.round(5).to_csv(folder / "e10_summary.csv", index=False)
    v = verdict(table)
    (folder / "e10_verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    print(table.round(4).to_string(index=False))
    print(json.dumps(v, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "sepsis")
    ap.add_argument("--models", nargs="+", default=list(sr.MODELS))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--merge", type=Path, help="merge parts/*/ of this folder and stop")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(args.outputs, args.models)
    pd.DataFrame(rows).round(5).to_csv(args.out / "e10_summary.csv", index=False)
    print(f"-> {args.out / 'e10_summary.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
