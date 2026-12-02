"""Calibrate the RQ2 measures on a planted habit (whole lab draws, mortality, GRU).

For each habit strength s (1 = no habit) this reports, seeds averaged, with a paired patient
bootstrap over the test patients:

- truth: AUROC loss when the habit is switched off (``planted_off``) for each view;
- dmask_ff (forward-fill all − values) and dmask_addback (add-back all − snapshot values);
- m2: (random − state) for the model minus the same for its reference, p = 0.10;
- chpattern_random: AUROC loss of the `all` model when random removal hits only m and delta;
- lead: fall in predicted log-odds under random removal, model minus reference (odds_shift.py).

A measure that works should be about 0 at s = 1 and grow with s, as the truth does.
Plan: docs/plans/2026-12-02/11-00-CalibrateRemovalCheck/.

    python scripts/planted_calibration.py --out results/rq2_redesign/planted_calibration.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from measures import load_pred
from odds_shift import logit

from missingness.eval import bootstrap_contrast
from missingness.paths import OUTPUT_DIR, REPO_ROOT

STRENGTHS = ("1", "1.25", "1.5", "1.75", "2")
VIEWS = {
    "ff_all": "all",
    "ff_values": "values",
    "snap_values": "values_snapshot",
    "addback_all": "all_snapshot-addback",
}
PAIRS = {"ff": ("ff_all", "ff_values"), "addback": ("addback_all", "snap_values")}
P = 0.1


def runs(outputs: Path, model: str, view: str, s: str) -> list[Path]:
    return [
        outputs / f"physionet2012_{model}_{VIEWS[view]}_plantedlabs-q0.8-s{s}_seed{k}"
        for k in range(3)
    ]


def frames(rs: list[Path], tag: str | None, test_set: str = "test") -> list[pd.DataFrame]:
    return [load_pred(r, test_set, tag) for r in rs]


def auroc_contrast(groups: list[list[pd.DataFrame]], signs: list[float], n_boot: int) -> dict:
    """sum_k signs[k] * mean-over-seeds AUROC(groups[k]), paired patient bootstrap."""
    ref = groups[0][0]
    scores, weights = [], []
    for g, sign in zip(groups, signs, strict=True):
        for f in g:
            assert f["patient_id"].equals(ref["patient_id"])
            scores.append(f["score"].to_numpy())
            weights.append(sign / len(g))
    y, pid = ref["label"].to_numpy(), ref["patient_id"].to_numpy()
    res = bootstrap_contrast(y, scores, weights, pid, "auroc", n_boot)
    return {k: res[k] for k in ("value", "lo", "hi")}


def odds(clean: list[pd.DataFrame], removed: list[pd.DataFrame]) -> np.ndarray:
    return np.mean(
        [
            logit(c["score"].to_numpy()) - logit(r["score"].to_numpy())
            for c, r in zip(clean, removed, strict=True)
        ],
        axis=0,
    )


def boot_mean(v: np.ndarray, n_boot: int) -> dict:
    rng = np.random.default_rng(0)
    draws = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"value": float(v.mean()), "lo": float(lo), "hi": float(hi)}


def rows(outputs: Path, model: str, n_boot: int) -> list[dict]:
    out = []
    for s in STRENGTHS:
        rs = {v: runs(outputs, model, v, s) for v in VIEWS}
        clean = {v: frames(r, None) for v, r in rs.items()}
        rand = {v: frames(r, f"random_p{P}_seed0") for v, r in rs.items()}
        state = {v: frames(r, f"state_p{P}_seed0") for v, r in rs.items()}
        off = {v: frames(r, "planted_off_seed0", "test_rule_off") for v, r in rs.items()}

        def add(measure: str, what: str, res: dict, s: str = s) -> None:
            out.append(dict(model=model, strength=float(s), measure=measure, what=what, **res))

        for v in VIEWS:
            add("auroc", v, auroc_contrast([clean[v]], [1], n_boot))
            add("truth_rule_off_loss", v, auroc_contrast([clean[v], off[v]], [1, -1], n_boot))
        for name, (a, b) in PAIRS.items():
            add("dmask", name, auroc_contrast([clean[a], clean[b]], [1, -1], n_boot))
            add(
                "truth_rule_off_loss_diff",
                name,
                auroc_contrast([clean[a], off[a], clean[b], off[b]], [1, -1, -1, 1], n_boot),
            )
            add(
                "m2",
                name,
                auroc_contrast([rand[a], state[a], rand[b], state[b]], [1, -1, -1, 1], n_boot),
            )
            lead = odds(clean[a], rand[a]) - odds(clean[b], rand[b])
            add("lead", name, boot_mean(lead, n_boot))
            ch = frames(rs[a], f"random_p{P}_chpattern_seed0")
            add("chpattern_random_loss", a, auroc_contrast([clean[a], ch], [1, -1], n_boot))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "planted_calibration.csv")
    ap.add_argument("--model", default="gru")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    table = pd.DataFrame(rows(args.outputs, args.model, args.n_boot)).round(4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"{len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
