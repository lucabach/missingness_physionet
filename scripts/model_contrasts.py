"""Model-vs-model contrasts of the RQ2 measures (D29, proposed).

``measures.py`` tests each model's measure against 0. This script tests the difference
between two models, e.g. M2 of GRU-D minus M2 of GRU. Both models are scored on the same
test patients, so one paired patient bootstrap covers both (``bootstrap_contrast``): each
resample draws the same patients for every prediction file of both models. Seeds of the two
models are independent; each model's measure is the mean over its seeds, as in measures.py.

    python scripts/model_contrasts.py --out results/rq2_redesign/model_contrasts.csv
    python scripts/model_contrasts.py --view addback \
        --out results/rq2_redesign/model_contrasts_addback.csv

``--view addback``: the same measures with the add-back model (snapshot values + true hourly
pattern) as ``all`` and the snapshot values model as the pattern-free reference.
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measures import TASK_OF, contrast, load_pred, runs_index  # noqa: E402

from missingness.paths import OUTPUT_DIR  # noqa: E402
from missingness.results import write_table  # noqa: E402

MODELS = ("gru", "grud", "odernn")


def measure_groups(by: dict, name: str, ts: str, p: float | None):
    """Prediction groups and signs of one measure for one model (forward-fill runs).

    ``by[inputs]`` lists the run folders by seed. Returns None if a file is missing.
    """
    a, v = by.get("all", []), by.get("values", [])
    thin = [f"thin_seed{t}" for t in (0, 1, 2)]
    thin_ch = [f"thin_chpattern_seed{t}" for t in (0, 1, 2)]
    if name == "M1_delta_mask":
        groups, signs = [[load_pred(r, ts) for r in a], [load_pred(r, ts) for r in v]], [1, -1]
    elif name == "M2_state_vs_random":
        tags = [f"random_p{p}_seed0", f"state_p{p}_seed0"]
        groups = [[load_pred(r, ts, t) for r in runs] for runs in (a, v) for t in tags]
        signs = [1, -1, -1, 1]
    elif name == "M2_channel_pattern":
        tags = [f"random_p{p}_chpattern_seed0", f"state_p{p}_chpattern_seed0"]
        groups, signs = [[load_pred(r, ts, t) for r in a] for t in tags], [1, -1]
    elif name == "M4_thinning":
        groups = []
        for runs in (a, v):
            groups += [
                [load_pred(r, ts) for r in runs for _ in thin],
                [load_pred(r, f"{ts}_thinned", t) for r in runs for t in thin],
            ]
        signs = [1, -1, -1, 1]
    elif name == "M4_thinning_channel_pattern":
        groups = [
            [load_pred(r, ts) for r in a for _ in thin_ch],
            [load_pred(r, f"{ts}_thinned", t) for r in a for t in thin_ch],
        ]
        signs = [1, -1]
    else:
        raise ValueError(name)
    if not a or any(f is None for g in groups for f in g):
        return None
    return groups, signs


def model_contrast(first, second, kind: str, metrics, n_boot: int):
    """Yield (subset, metric, result) for measure(first) - measure(second), paired over patients.

    ``first`` and ``second`` are (groups, signs) from ``measure_groups``; positive means the
    first model is more sensitive.
    """
    frames, weights = [], []
    for (groups, signs), sign in ((first, 1), (second, -1)):
        n = len(groups[0])
        frames += [f for g in groups for f in g]
        weights += [sign * s / n for s in signs for _ in range(n)]
    for subset, metric, res, _ in contrast(frames, weights, kind, metrics, n_boot):
        yield subset, metric, res


def specs(task: str):
    """(measure, test set, p) to compare for a task."""
    out = []
    test_sets = ["test_hospital1", "test_hospital2"] if task == "sepsis" else ["test"]
    for ts in test_sets:
        out.append(("M1_delta_mask", ts, None))
        for p in (0.1, 0.15):
            out += [("M2_state_vs_random", ts, p), ("M2_channel_pattern", ts, p)]
    if task == "sepsis":
        out += [("M4_thinning", "test_hospital1", None)]
        out += [("M4_thinning_channel_pattern", "test_hospital1", None)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["mortality", "sepsis"])
    ap.add_argument("--metrics", nargs="+", default=["auroc"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--view", choices=["forward_fill", "addback"], default="forward_fill")
    args = ap.parse_args()

    idx = runs_index(args.outputs, list(MODELS))
    idx = idx[idx["strength"].isna()]
    if args.view == "forward_fill":
        idx = idx[idx["view"] == "forward_fill"]
    else:
        keep = ((idx["view"] == "snapshot-addback") & (idx["inputs"] == "all")) | (
            (idx["view"] == "snapshot") & (idx["inputs"] == "values")
        )
        idx = idx[keep]
    idx["task_name"] = idx["task"].map(TASK_OF)
    rows = []
    for task in args.tasks:
        sel = idx[idx["task_name"] == task]
        by = {
            m: {i: list(d.sort_values("seed")["path"]) for i, d in g.groupby("inputs")}
            for m, g in sel.groupby("model")
        }
        for name, ts, p in specs(task):
            parts = {m: measure_groups(by[m], name, ts, p) for m in MODELS if m in by}
            for m1, m2 in combinations(MODELS, 2):
                if parts.get(m1) is None or parts.get(m2) is None:
                    continue
                kind = "stay" if task == "mortality" else "hourly"
                for subset, metric, res in model_contrast(
                    parts[m2], parts[m1], kind, args.metrics, args.n_boot
                ):
                    rows.append(
                        {"measure": name, "view": args.view, "task": task}
                        | {"contrast": f"{m2}-{m1}"}
                        | {"setting": "" if p is None else f"p={p}", "test_set": ts}
                        | {"subset": subset, "metric": metric}
                        | {k: round(res[k], 4) for k in ("value", "lo", "hi")}
                    )
                print(f"{task} {name} {ts} {p} {m2}-{m1}", flush=True)
    write_table(pd.DataFrame(rows), args.out)


if __name__ == "__main__":
    main()
