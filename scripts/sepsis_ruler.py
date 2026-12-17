"""Plan 2026-12-15, step 5: a planted sepsis habit as a ruler for the risk shift under thinning.

    python scripts/sepsis_ruler.py --outputs <folder with part D's and the ruler's runs> --out <dir>
    # on Modal: modal run scripts/modal_runs.py::ruler_results

Plant: whole lab draws kept with q1 = 0.8 for patients who develop sepsis and 0.8/s for the
others (run names ``..._plantedlabs-q0.8-s<s>_...``). Readout C_ff: change of predicted log-odds
when only m and delta of the (planted) hospital-1 test set are thinned to the (planted)
hospital 2's rates, per patient, as part D. Worth: rule-off AUROC loss, `all` - `values`,
hospital 1, all hours. Applies rules R5.1 and R5.2 of the plan (committed before the runs).
Writes ``sepsis_ruler.csv`` and ``sepsis_ruler_verdict.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.eval import bootstrap_contrast
from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepsis_readout as sr  # noqa: E402
from measures import load_pred  # noqa: E402

STRENGTHS = (1.0, 1.1, 1.25, 1.5)


def planted_dir(outputs: Path, model: str, inputs: str, s: float, seed: int) -> Path:
    return outputs / f"physionet2019_{model}_{inputs}_plantedlabs-q0.8-s{s:.3g}_seed{seed}"


def c_ff(outputs: Path, model: str, s: float) -> pd.Series:
    """Per patient C_ff of the planted `all` runs, mean of training seeds."""
    a = [sr.patient_moves(planted_dir(outputs, model, "all", s, k), "pattern", "all")
         for k in sr.SEEDS]  # fmt: skip
    return sum(a) / len(a)


def worth(outputs: Path, model: str, s: float) -> dict:
    """Rule-off AUROC loss on hospital 1 (all hours), `all` - `values`, mean over seeds."""
    frames, weights = [], []
    for inputs, sign in (("all", 1), ("values", -1)):
        for k in sr.SEEDS:
            run = planted_dir(outputs, model, inputs, s, k)
            frames += [load_pred(run, sr.H1),
                       load_pred(run, f"{sr.H1}_rule_off", "planted_off_seed0")]  # fmt: skip
            weights += [sign / len(sr.SEEDS), -sign / len(sr.SEEDS)]
    ref = frames[0]
    assert all(f[["patient_id", "hour", "label"]].equals(ref[["patient_id", "hour", "label"]])
               for f in frames)  # fmt: skip
    scores = [f["score"].to_numpy() for f in frames]
    res = bootstrap_contrast(
        ref["label"].to_numpy(), scores, weights, ref["patient_id"].to_numpy(), "auroc", n_boot=300
    )
    return {k: res[k] for k in ("value", "lo", "hi")}


def verdict(cells: dict, excess: dict, real: dict) -> dict:
    """R5.1 and R5.2. ``cells[m][s]``, ``excess[m][s]`` (vs s = 1) and ``real[m]``: t, lo, hi."""
    out = {"models": {}}
    works = True
    for m in cells:
        means = [cells[m][s]["t"] for s in STRENGTHS]
        ok = all(excess[m][s]["hi"] < 0 for s in (1.25, 1.5)) and all(
            b < a for a, b in zip(means, means[1:], strict=False)
        )
        works &= ok
        out["models"][m] = {"R5.1": bool(ok)}
    out["R5.1_ruler_works"] = bool(works)
    for m in cells:
        s_star = None
        if works:
            for s in STRENGTHS:
                if cells[m][s]["hi"] <= real[m]["t"]:
                    s_star = s
                    break
        out["models"][m]["s_star"] = (
            s_star if s_star is not None else ("beyond 1.5" if works else None)
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "sepsis")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "removal_calibration")
    args = ap.parse_args()
    rows, cells, excess, real = [], {}, {}, {}
    for m in sr.MODELS:
        cells[m], excess[m] = {}, {}
        real[m] = sr.readout(args.outputs, m, sr.READOUTS["C_ff"], "all")
        rows.append({"model": m, "strength": "real"} | real[m])
        control = c_ff(args.outputs, m, 1.0)
        for s in STRENGTHS:
            x = c_ff(args.outputs, m, s)
            t, lo, hi = sr.boot_mean(x.to_numpy())
            e, elo, ehi = sr.boot_mean((x - control.reindex(x.index)).to_numpy())
            cells[m][s] = {"t": t, "lo": lo, "hi": hi}
            excess[m][s] = {"t": e, "lo": elo, "hi": ehi}
            w = worth(args.outputs, m, s)
            rows.append({"model": m, "strength": s, "t": t, "lo": lo, "hi": hi, "excess": e,
                         "excess_lo": elo, "excess_hi": ehi, "worth": w["value"],
                         "worth_lo": w["lo"], "worth_hi": w["hi"]})  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(args.out / "sepsis_ruler.csv", index=False)
    v = verdict(cells, excess, real)
    (args.out / "sepsis_ruler_verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
