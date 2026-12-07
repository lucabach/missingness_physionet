"""Calibrate thinning (M4) on a planted habit: whole lab draws, sepsis, GRU, hospital 1.

The habit keeps a lab draw with probability q1 = 0.8 for patients who develop sepsis and
q0 = 0.8 / s for the others (s = 1 is no habit). For each strength, seeds averaged, with a
paired patient bootstrap over the hospital-1 test patients, on all hours and pre-onset hours:

- auroc: clean AUROC of each view;
- truth_rule_off_loss: AUROC loss when the habit is switched off (``planted_off``);
- dmask: forward-fill all − values, and add-back all − snapshot values;
- thinning_loss: recorded − thinned (hospital 1 thinned to hospital 2's rates) for each view;
- m4: thinning loss of the model minus that of its reference (ff and add-back pairs);
- chpattern_thinning_loss: thinning applied to m and delta only, for the `all` views.

A measure that works should be about 0 at s = 1 and grow with s, as the truth does. The
habit is planted in both hospitals, so thinning to hospital 2's rates keeps its direction.

    cd scripts && python planted_calibration_sepsis.py \
        --out ../results/rq2_redesign/planted_calibration_sepsis.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from measures import contrast, load_pred

from missingness.paths import OUTPUT_DIR, REPO_ROOT

STRENGTHS = ("1", "1.25", "1.5", "1.75", "2")
VIEWS = {
    "ff_all": "all",
    "ff_values": "values",
    "snap_values": "values_snapshot",
    "addback_all": "all_snapshot-addback",
}
PAIRS = {"ff": ("ff_all", "ff_values"), "addback": ("addback_all", "snap_values")}
TS = "test_hospital1"
SEEDS = (0, 1, 2)


def runs(outputs: Path, view: str, s: str) -> list[Path]:
    return [
        outputs / f"physionet2019_gru_{VIEWS[view]}_plantedlabs-q0.8-s{s}_seed{k}" for k in SEEDS
    ]


def rows(outputs: Path, n_boot: int) -> list[dict]:
    out = []
    for s in STRENGTHS:
        rs = {v: runs(outputs, v, s) for v in VIEWS}
        # Each run is paired with each of the three thinning (and rule-off) seeds.
        clean = {v: [load_pred(r, TS) for r in rs[v] for _ in SEEDS] for v in VIEWS}
        thin = {
            v: [load_pred(r, f"{TS}_thinned", f"thin_seed{t}") for r in rs[v] for t in SEEDS]
            for v in VIEWS
        }
        off = {
            v: [
                load_pred(r, f"{TS}_rule_off", f"planted_off_seed{t}") for r in rs[v] for t in SEEDS
            ]
            for v in VIEWS
        }

        def add(measure: str, what: str, groups: list, signs: list, s: str = s) -> None:
            frames = [f for g in groups for f in g]
            weights = [sign / len(g) for g, sign in zip(groups, signs, strict=True) for _ in g]
            for subset, _, res, _ in contrast(frames, weights, "hourly", ["auroc"], n_boot):
                if subset == "pre_onset_excl_positive_at_start":
                    continue
                out.append(
                    dict(
                        strength=float(s),
                        measure=measure,
                        what=what,
                        subset=subset,
                        **{k: res[k] for k in ("value", "lo", "hi")},
                    )
                )

        for v in VIEWS:
            add("auroc", v, [clean[v]], [1])
            add("truth_rule_off_loss", v, [clean[v], off[v]], [1, -1])
            add("thinning_loss", v, [clean[v], thin[v]], [1, -1])
        for name, (a, b) in PAIRS.items():
            add("dmask", name, [clean[a], clean[b]], [1, -1])
            add("m4", name, [clean[a], thin[a], clean[b], thin[b]], [1, -1, -1, 1])
            ch = [
                load_pred(r, f"{TS}_thinned", f"thin_chpattern_seed{t}")
                for r in rs[a]
                for t in SEEDS
            ]
            add("chpattern_thinning_loss", a, [clean[a], ch], [1, -1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / "planted_calibration_sepsis.csv"
    )
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    table = pd.DataFrame(rows(args.outputs, args.n_boot)).round(4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"{len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
