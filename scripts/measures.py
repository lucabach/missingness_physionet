"""The primary measures M1–M4 (study plan, section 4) from the saved predictions of all runs.

    python scripts/measures.py                       # -> results/measures.csv
    python scripts/measures.py --models grud odernn  # only these; other models' rows stay
    python scripts/measures.py --models gru --metrics auroc auprc

Every measure is a difference of AUROCs, averaged over the seeds, with a 95% interval from a
paired patient bootstrap: each draw resamples the patients once and scores every model and
seed on them (``eval.bootstrap_contrast``). The interval reflects the test patients; the
spread over seeds is in ``seed_values``.

Measures (AUROC differences; a positive value means what the name says):

- M1 Δmask: all − values on the clean test set; S (pattern share) next to it when pattern
  runs exist.
- M2: (random − state) for all minus (random − state) for values, per removal fraction p: the
  extra loss under state-dependent removal that the pattern inputs add. With whole busy hours
  (D27) the same measure is ``M2_state_vs_random_hours`` at p 0.2, 0.25, 0.3.
- M3 gain: rule on at strength s minus rule on at strength 1, per input variant (E5).
- M3 loss_off: rule on minus rule off at strength s, per input variant, and all minus values.
  Each design of the rule (column ``planted_q1``: 1.0 for D21, 0.8 for D24) is kept apart.
- M3 timing_off (busy-hour rules, L3): rule on minus timing off (same counts, random hours),
  as M3 loss_off. Busy-hour rules are kept apart from the E5 rule (column ``planted_rule``).
- M2 on planted runs (L3 calibration, after ``evaluate_runs.py --calibration``): M2 per
  strength, setting ``s=<s> p=<p>``.
- M4 thinning: (recorded − thinned) for all minus the same for values, hospital-1 test set.
- M4 transfer: (hospital 1 − hospital 2) for all minus the same for values; the two test sets
  are independent samples, so their bootstrap draws are resampled separately.

Only runs with the same seeds for all variants of a measure are combined. Rows of all
prediction files of a measure must match (same patients, hours, labels); this is checked.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from missingness.eval import bootstrap_contrast, information_share
from missingness.eval.metrics import METRICS
from missingness.experiment import eval_subsets
from missingness.paths import OUTPUT_DIR, REPO_ROOT
from missingness.results import write_table

TASK_OF = {"hourly": "sepsis", "stay": "mortality"}


def runs_index(outputs: Path, models: list[str] | None) -> pd.DataFrame:
    rows = []
    for cfg_path in sorted(outputs.glob("*/config.yaml")):
        run = cfg_path.parent
        if run.name.startswith("tune_") or not (run / "metrics.json").exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        if models and cfg["model"]["name"] not in models:
            continue
        pl = cfg.get("planted") or {}
        rows.append(
            {
                "path": run,
                "data_tag": cfg["data"].get("tag", cfg["data"]["name"]),
                "task": cfg["data"]["task"],
                "model": cfg["model"]["name"],
                "inputs": cfg["inputs"],
                "seed": cfg["seed"],
                "strength": round(pl["q1"] / pl["q0"], 3) if pl else None,
                "q1": pl.get("q1"),
                "rule": (pl.get("rule") or "variable") if pl else None,
            }
        )
    return pd.DataFrame(rows)


M2_SETTINGS = [("M2_state_vs_random", "", p) for p in (0.05, 0.1, 0.15)] + [
    ("M2_state_vs_random_hours", "_hours", p) for p in (0.2, 0.25, 0.3)
]


def m2_rows(a: list, v: list, key: dict, prefix: str, test_sets: list, task: str, add) -> None:
    """M2 for the `all` runs ``a`` and `values` runs ``v`` (same seeds), setting prefix + p."""
    for name, suffix, p in M2_SETTINGS:
        for ts in test_sets:
            tags = [f"random{suffix}_p{p}_seed0", f"state{suffix}_p{p}_seed0"]
            groups = [[load_pred(r, ts, t) for r in runs] for runs in (a, v) for t in tags]
            if any(f is None for grp in groups for f in grp):
                continue
            add(name, key, f"{prefix}p={p}", ts, groups, [1, -1, -1, 1], task)


def load_pred(run: Path, test_set: str, tag: str | None = None) -> pd.DataFrame | None:
    """Clean predictions (tag None) or perturbed ones, sorted by patient and hour."""
    folder = run / "predictions" if tag is None else run / "perturbed" / tag
    f = folder / f"{test_set}.parquet"
    if not f.exists():
        return None
    return pd.read_parquet(f).sort_values(["patient_id", "hour"]).reset_index(drop=True)


def contrast(frames, weights, task, metrics, n_boot, seed=0, keep_draws=False):
    """Yield (subset, metric, result, masks) for sum_k w_k metric(frame_k), paired over patients."""
    ref = frames[0]
    for f in frames[1:]:
        same = f[["patient_id", "hour", "label"]].equals(ref[["patient_id", "hour", "label"]])
        assert same, "prediction files of one measure do not have the same rows"
    masks = eval_subsets(ref, task)
    for subset, keep in masks.items():
        y, pid = ref["label"].to_numpy()[keep], ref["patient_id"].to_numpy()[keep]
        scores = [f["score"].to_numpy()[keep] for f in frames]
        for metric in metrics:
            res = bootstrap_contrast(
                y, scores, weights, pid, metric, n_boot, seed=seed, keep_draws=keep_draws
            )
            yield subset, metric, res, masks


def mean_metric(frames, keep, metric) -> list[float]:
    """Metric of each frame on the rows ``keep`` (all frames have the same rows)."""
    fn = METRICS[metric]
    return [fn(f["label"].to_numpy()[keep], f["score"].to_numpy()[keep]) for f in frames]


def seed_values(groups: list[list[pd.DataFrame]], signs, keep, metric) -> list[float]:
    """The measure per seed: groups[k][i] is frame k of seed i."""
    n = len(groups[0])
    vals = [mean_metric([g[i] for g in groups], keep, metric) for i in range(n)]
    return [round(float(np.dot(signs, v)), 4) for v in vals]


def m3_rows(paths: dict, key: dict, ts: str, task: str, add) -> None:
    """M3 (E5) on test set ``ts``; ``paths[(inputs, strength)][seed]`` = run folder."""
    for inp in ("all", "values"):
        if (inp, 1.0) not in paths:
            continue
        for s in sorted(k[1] for k in paths if k[0] == inp and k[1] != 1.0):
            seeds = sorted(set(paths[(inp, s)]) & set(paths[(inp, 1.0)]))
            on = [load_pred(paths[(inp, s)][i], ts) for i in seeds]
            base = [load_pred(paths[(inp, 1.0)][i], ts) for i in seeds]
            add("M3_gain", key | {"inputs": inp}, f"s={s}", ts, [on, base], [1, -1], task)
    offs = [
        ("M3_loss_off", "planted_off_seed0", "_rule_off"),
        ("M3_timing_off", "planted_timing_off_seed0", "_timing_off"),  # busy-hour rules only
    ]
    for s in sorted({k[1] for k in paths}):
        for measure, tag, suffix in offs:
            per = {}
            for inp in ("all", "values"):
                runs = paths.get((inp, s), {})
                on = [load_pred(runs[i], ts) for i in sorted(runs)]
                off = [load_pred(runs[i], f"{ts}{suffix}", tag) for i in sorted(runs)]
                if not runs or any(f is None for f in on + off):
                    continue
                per[inp] = (sorted(runs), on, off)
                add(measure, key | {"inputs": inp}, f"s={s}", ts, [on, off], [1, -1], task)
            if {"all", "values"} <= set(per) and per["all"][0] == per["values"][0]:
                groups = [*per["all"][1:], *per["values"][1:]]
                add(measure, key | {"inputs": "all-values"}, f"s={s}", ts, groups,
                    [1, -1, -1, 1], task)  # fmt: skip


def measure_rows(idx: pd.DataFrame, metrics: list[str], n_boot: int) -> list[dict]:
    rows = []

    def add(name, key, setting, test_set, groups, signs, task, extra=None):
        n = len(groups[0])
        frames = [f for g in groups for f in g]
        weights = [s / n for s in signs for _ in range(n)]
        for subset, metric, res, masks in contrast(frames, weights, task, metrics, n_boot):
            rows.append(
                {"measure": name, **key, "setting": setting, "test_set": test_set}
                | {"subset": subset, "metric": metric, "n_seeds": n}
                | {k: round(res[k], 4) for k in ("value", "lo", "hi")}
                | {"seed_values": seed_values(groups, signs, masks[subset], metric)}
                | (extra or {})
            )

    plain = idx[idx["strength"].isna()]
    for (data_tag, model, task), g in plain.groupby(["data_tag", "model", "task"]):
        key = {"task": TASK_OF[task], "data_tag": data_tag, "model": model}
        by = {inp: d.set_index("seed")["path"] for inp, d in g.groupby("inputs")}
        if not {"all", "values"} <= set(by):
            continue
        seeds = sorted(set(by["all"].index) & set(by["values"].index))
        if not seeds:
            continue
        a, v = [by["all"][s] for s in seeds], [by["values"][s] for s in seeds]
        test_sets = [f.stem for f in sorted((a[0] / "predictions").glob("*.parquet"))]
        print(f"{data_tag} {model}: seeds {seeds}")

        for ts in test_sets:  # M1
            ga, gv = [load_pred(r, ts) for r in a], [load_pred(r, ts) for r in v]
            extra = {}
            if "pattern" in by and set(seeds) <= set(by["pattern"].index):
                gp = [load_pred(by["pattern"][s], ts) for s in seeds]
                rows_all = np.ones(len(ga[0]), dtype=bool)
                pa = np.mean(mean_metric(gp, rows_all, "auroc"))
                aa = np.mean(mean_metric(ga, rows_all, "auroc"))
                extra = {"S_all_rows": round(information_share(pa, aa), 3)}
            add("M1_delta_mask", key, "", ts, [ga, gv], [1, -1], task, extra)

        m2_rows(a, v, key, "", test_sets, task, add)  # M2

        if "test_hospital2" in test_sets:  # M4
            thin = [f"thin_seed{t}" for t in (0, 1, 2)]
            groups = []
            for runs in (a, v):
                clean = [load_pred(r, "test_hospital1") for r in runs for _ in thin]
                thinned = [load_pred(r, "test_hospital1_thinned", t) for r in runs for t in thin]
                groups += [clean, thinned]
            if not any(f is None for grp in groups for f in grp):
                add("M4_thinning", key, "", "test_hospital1", groups, [1, -1, -1, 1], task)
            draws = {}
            for ts in ("test_hospital1", "test_hospital2"):
                frames = [load_pred(r, ts) for r in a] + [load_pred(r, ts) for r in v]
                n = len(a)
                w = [1 / n] * n + [-1 / n] * n
                seed = 0 if ts == "test_hospital1" else 1  # independent resamples
                for subset, metric, res, _ in contrast(
                    frames, w, task, metrics, n_boot, seed, True
                ):
                    draws[(ts, subset, metric)] = res
            for (ts, subset, metric), r1 in draws.items():
                if ts != "test_hospital1":
                    continue
                r2 = draws[("test_hospital2", subset, metric)]
                m = min(len(r1["draws"]), len(r2["draws"]))
                d = r1["draws"][:m] - r2["draws"][:m]
                lo, hi = np.quantile(d, [0.025, 0.975])
                rows.append(
                    {"measure": "M4_transfer", **key, "setting": "", "test_set": "h1-h2"}
                    | {"subset": subset, "metric": metric, "n_seeds": len(a)}
                    | {"value": round(r1["value"] - r2["value"], 4)}
                    | {"lo": round(float(lo), 4), "hi": round(float(hi), 4)}
                )

    # M3, one design at a time: the rule (E5 variable or busy-hour, L3) and q1 (D21 1, D24 0.8)
    planted = idx[idx["strength"].notna()]
    design = ["data_tag", "model", "task", "rule", "q1"]
    for (data_tag, model, task, rule, q1), g in planted.groupby(design):
        key = {"task": TASK_OF[task], "data_tag": data_tag, "model": model, "planted_q1": q1}
        if rule != "variable":
            key["planted_rule"] = rule
        paths = defaultdict(dict)
        for _, r in g.iterrows():
            paths[(r["inputs"], r["strength"])][r["seed"]] = r["path"]
        first = g["path"].iloc[0] / "predictions"
        test_sets = [f.stem for f in sorted(first.glob("*.parquet"))]
        for ts in test_sets:
            m3_rows(paths, key, ts, task, add)
        for s in sorted({k[1] for k in paths}):  # M2 per strength (L3 calibration)
            a_runs, v_runs = paths.get(("all", s), {}), paths.get(("values", s), {})
            seeds = sorted(set(a_runs) & set(v_runs))
            if seeds:
                a, v = [a_runs[i] for i in seeds], [v_runs[i] for i in seeds]
                m2_rows(a, v, key, f"s={s} ", test_sets, task, add)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "measures.csv")
    ap.add_argument(
        "--models", nargs="*", help="only these models; the other models' rows in --out stay"
    )
    ap.add_argument("--metrics", nargs="+", default=["auroc"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    idx = runs_index(args.outputs, args.models)
    if idx.empty:
        raise SystemExit(f"no finished runs in {args.outputs}")
    table = pd.DataFrame(measure_rows(idx, args.metrics, args.n_boot))
    write_table(table, args.out, args.models)
    print(f"{len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
