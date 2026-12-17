"""Plan 2026-12-15, step 3 (E8): does training with random removal shrink the risk shift?

    python scripts/sepsis_augment.py --outputs <folder with part D's and the E8 runs> --out <folder>
    # on Modal: modal run scripts/modal_runs.py::aug_results

Compares the augmented sepsis runs (``train.augment.p_max=0.3``, run names ``..._aug-r0.3_...``)
with part D's unaugmented runs of the same models, seeds and test sets. Readouts as part D
(``sepsis_readout.py``): C_ff, V_ff, S_ff and the calibration contrasts K_thin and K_h2; AUROC
on hospital 1 (pre-onset), thinned hospital 1 and hospital 2; epochs trained. Applies rules
E8.1-E8.3 of the plan (committed before the runs). Writes ``sepsis_augment.csv`` and
``sepsis_augment_verdict.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepsis_readout as sr  # noqa: E402

AUG = "_aug-r0.3"
sr.VIEWS.update({"aug_all": ("all", AUG), "aug_values": ("values", AUG)})
ARMS = {"none": ("ff_all", "ff_values"), "aug": ("aug_all", "aug_values")}


def readouts(outputs: Path, model: str, arm: str, subset: str) -> dict:
    a, v = ARMS[arm]
    return {
        "C_ff": sr.readout(outputs, model, (a, "pattern", None), subset),
        "V_ff": sr.readout(outputs, model, (a, "values", None), subset),
        "S_ff": sr.readout(outputs, model, (a, None, v), subset),
    }


def aurocs(outputs: Path, model: str, variant: str, subset: str = "pre_onset") -> dict:
    """Mean over seeds of AUROC on hospital 1, thinned hospital 1 (mean of thinning seeds) and
    hospital 2, and the epochs trained."""
    h1, thin, h2, epochs = [], [], [], []
    for k in sr.SEEDS:
        run = sr.run_dir(outputs, model, variant, k)
        m = json.loads((run / "metrics.json").read_text())
        h1.append(m[sr.H1][f"{subset}/auroc"]["value"])
        h2.append(m[sr.H2][f"{subset}/auroc"]["value"])
        epochs.append(m["epochs"])
        for t in sr.THIN_SEEDS:
            p = json.loads((run / "perturbed" / f"thin_seed{t}.json").read_text())
            thin.append(p[sr.H1_THIN][f"{subset}/auroc"]["value"])
    return {"h1": float(np.mean(h1)), "thin": float(np.mean(thin)), "h2": float(np.mean(h2)),
            "epochs": float(np.mean(epochs))}  # fmt: skip


def verdict(r: dict, auc: dict, k: dict) -> dict:
    """E8.1-E8.3, all three models; ``r[arm][model]``, ``auc[arm][model]``, ``k[arm][model]``."""
    e1 = all(abs(r["aug"][m]["C_ff"]["t"]) <= 0.5 * abs(r["none"][m]["C_ff"]["t"])
             for m in sr.MODELS)  # fmt: skip
    e2 = all(auc["aug"][m]["h1"] >= auc["none"][m]["h1"] - 0.01 for m in sr.MODELS)
    e3 = all(abs(k["aug"][m]["value"]) <= 0.5 * abs(k["none"][m]["value"]) for m in sr.MODELS)
    return {"E8.1_shift_shrinks": bool(e1), "E8.2_little_cost": bool(e2),
            "E8.3_calibration": bool(e3), "reduces_the_shift": bool(e1 and e2)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "sepsis")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "removal_calibration")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, r, auc, k = [], {}, {}, {}
    for arm, (a, v) in ARMS.items():
        r[arm], auc[arm], k[arm] = {}, {}, {}
        for m in sr.MODELS:
            r[arm][m] = readouts(args.outputs, m, arm, "all")
            auc[arm][m] = {"all": aurocs(args.outputs, m, a), "values": aurocs(args.outputs, m, v)}
            k[arm][m] = sr.k_contrast(args.outputs, m, (a, v), "thin", "all")
            kh2 = sr.k_contrast(args.outputs, m, (a, v), "h2", "all")
            cal = sr.calibration(args.outputs, m, a, "all")
            row = {"arm": arm, "model": m}
            for name, c in r[arm][m].items():
                row |= {name: c["t"], f"{name}_lo": c["lo"], f"{name}_hi": c["hi"]}
            for var in ("all", "values"):
                row |= {f"auroc_{var}_{key}": val for key, val in auc[arm][m][var].items()}
            row |= {"M4_thin": (auc[arm][m]["all"]["h1"] - auc[arm][m]["all"]["thin"])
                    - (auc[arm][m]["values"]["h1"] - auc[arm][m]["values"]["thin"]),
                    "M4_transfer": (auc[arm][m]["all"]["h1"] - auc[arm][m]["all"]["h2"])
                    - (auc[arm][m]["values"]["h1"] - auc[arm][m]["values"]["h2"])}  # fmt: skip
            row |= {"K_thin": k[arm][m]["value"], "K_thin_lo": k[arm][m]["lo"],
                    "K_thin_hi": k[arm][m]["hi"], "K_h2": kh2["value"], "K_h2_lo": kh2["lo"],
                    "K_h2_hi": kh2["hi"]}  # fmt: skip
            row |= {f"citl_{name}": c["citl"] for name, c in cal.items()}
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "sepsis_augment.csv", index=False)
    v = verdict(r, {arm: {m: auc[arm][m]["all"] for m in sr.MODELS} for arm in ARMS}, k)
    (args.out / "sepsis_augment_verdict.json").write_text(json.dumps(v, indent=2))
    print(table.to_string(index=False))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
