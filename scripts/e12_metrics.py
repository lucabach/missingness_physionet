"""E12 (plan 2026-12-23/21-30-MetricsBeyondAuroc): metrics beyond AUROC for the forward-fill runs.

    python scripts/e12_metrics.py --task sepsis [--outputs outputs] [--models gru ...]
    python scripts/e12_metrics.py --task mortality

Per model, mean over training seeds 0-2 (and over the three thinning or removal draws):
O/E, Brier, log loss and calibration slope (all hours), sensitivity / PPV / alarm rate at a
threshold set on the validation set (pre-onset hours), AUROC, and the challenge scores (2019 utility; 2012 Event 1 and H).
Settings: sepsis ``hospital1`` (clean), ``thinned_pattern`` (only m and delta thinned to
hospital-2 rates, values clean), ``thinned_all``, ``hospital2``; mortality ``clean``,
``removed_pattern`` (10% random removal through m and delta only) and ``removed_all``.
A thinned or removed setting also gets its paired change against the clean one: the same test
patients resampled 1000 times. Calibration slope and H are not additive over patients, so they
get point values and the spread over training seeds only.

Writes results/metrics_beyond_auroc/<task>_metrics.csv and <task>_changes.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.eval import pre_onset_mask
from missingness.eval.calibration import (
    EPS,
    best_event1_threshold,
    best_utility_threshold,
    calibration_slope,
    hosmer_lemeshow_h,
    threshold_for_sensitivity,
    utility_parts,
)
from missingness.eval.metrics import auroc
from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measures import load_pred  # noqa: E402

MODELS = ("gru", "grud", "odernn", "transformer", "tcn")
SEEDS = (0, 1, 2)
DRAWS = (0, 1, 2)
N_BOOT = 1000
OUT = REPO_ROOT / "results" / "metrics_beyond_auroc"
TASKS = {
    "sepsis": {
        "data": "physionet2019",
        "clean": ("hospital1", "test_hospital1", None),
        "perturbed": {
            "thinned_pattern": ("test_hospital1_thinned", "thin_chpattern_seed{d}"),
            "thinned_all": ("test_hospital1_thinned", "thin_seed{d}"),
        },
        "other": {"hospital2": ("test_hospital2", None)},
        "sensitivity": 0.80,
    },
    "mortality": {
        "data": "physionet2012",
        "clean": ("clean", "test", None),
        "perturbed": {
            "removed_pattern": ("test", "random_p0.1_chpattern_seed{d}"),
            "removed_all": ("test", "random_p0.1_seed{d}"),
        },
        "other": {},
        "sensitivity": 0.50,
    },
}
ADDITIVE = ("oe", "brier", "log_loss", "sensitivity", "ppv", "alarm_rate", "utility")


def find_pred(run: Path, test_set: str, tag: str | None) -> pd.DataFrame | None:
    """Predictions of one setting (perturbed sets keep their test-set name)."""
    return load_pred(run, test_set, tag)


def scored_rows(frame: pd.DataFrame, task: str) -> np.ndarray:
    """Rows scored by the threshold and calibration metrics: pre-onset hours (sepsis, D18)."""
    if task == "sepsis":
        return pre_onset_mask(
            frame["patient_id"].to_numpy(), frame["hour"].to_numpy(), frame["label"].to_numpy()
        )
    return np.ones(len(frame), dtype=bool)


def thresholds(val: pd.DataFrame, task: str) -> dict[str, float]:
    """Thresholds chosen on the validation predictions of one run, then fixed."""
    keep = scored_rows(val, task)
    y, p = val["label"].to_numpy()[keep], val["score"].to_numpy()[keep]
    out = {"tau": threshold_for_sensitivity(y, p, TASKS[task]["sensitivity"])}
    if task == "sepsis":
        out["tau_u"] = best_utility_threshold(
            val["patient_id"].to_numpy(), val["hour"].to_numpy(),
            val["label"].to_numpy(), val["score"].to_numpy(),
        )  # fmt: skip
    else:
        out["tau_e1"] = best_event1_threshold(y, p)
    return out


def patient_sums(frame: pd.DataFrame, task: str, th: dict[str, float]) -> pd.DataFrame:
    """Per patient: the sums every additive metric is built from. Calibration sums use every
    scored hour (the pre-onset subset drops positive hours after onset, which would bias O/E
    by construction); alarm sums use the pre-onset hours (sepsis, D18)."""
    pid = frame["patient_id"].to_numpy()
    y, p = frame["label"].to_numpy().astype(float), frame["score"].to_numpy()
    q = np.clip(p, EPS, 1 - EPS)
    keep = scored_rows(frame, task)
    flag = (p >= th["tau"]) & keep
    g = pd.DataFrame({
        "pid": pid, "y": y, "p": p, "sq": (p - y) ** 2,
        "ll": -(y * np.log(q) + (1 - y) * np.log(1 - q)), "n": 1.0,
        "pos": ((y > 0) & keep).astype(float), "tp": (flag & (y > 0)).astype(float),
        "flag": flag.astype(float), "n_alarm": keep.astype(float),
    }).groupby("pid").sum()  # fmt: skip
    if task == "sepsis":
        parts = utility_parts(
            pid, frame["hour"].to_numpy(), frame["label"].to_numpy(),
            (p >= th["tau_u"]).astype(float),
        )  # fmt: skip
        u = pd.DataFrame({k: parts[k] for k in ("obs", "best", "none")}, index=parts["patient_id"])
        g = g.join(u, how="outer").fillna(0.0)
    return g.sort_index()


def from_sums(s: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Additive metrics from (resampled) column sums; works on scalars or arrays of draws."""
    out = {
        "oe": s["y"] / np.maximum(s["p"], EPS),
        "brier": s["sq"] / s["n"],
        "log_loss": s["ll"] / s["n"],
        "sensitivity": s["tp"] / np.maximum(s["pos"], EPS),
        "ppv": s["tp"] / np.maximum(s["flag"], EPS),
        "alarm_rate": s["flag"] / s["n_alarm"],
    }
    if "obs" in s:
        out["utility"] = (s["obs"] - s["none"]) / (s["best"] - s["none"])
    return out


def point(frame: pd.DataFrame, task: str, th: dict[str, float]) -> dict[str, float]:
    """All metrics of one prediction set."""
    g = patient_sums(frame, task, th)
    m = {k: float(v) for k, v in from_sums({c: g[c].sum() for c in g.columns}).items()}
    y_all, p_all = frame["label"].to_numpy(), frame["score"].to_numpy()
    m["slope"] = calibration_slope(y_all, p_all)
    keep = scored_rows(frame, task)
    y, p = y_all[keep], p_all[keep]
    m["auroc"] = auroc(y, p)
    if task == "mortality":
        m["hl_h"] = hosmer_lemeshow_h(y, p)
        flag = p >= th["tau_e1"]
        tp = float((flag & (y > 0)).sum())
        m["event1"] = min(tp / max(y.sum(), EPS), tp / max(flag.sum(), EPS))
    return m


def boot_weights(n: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """(n_boot, n) counts of each patient in each resample."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(float)


def paired_change(clean: list[pd.DataFrame], pert: list[pd.DataFrame], w: np.ndarray) -> dict:
    """Mean over perturbed sets minus mean over clean sets, with a 95% patient interval."""

    def mean_metrics(sums: list[pd.DataFrame]) -> dict[str, np.ndarray]:
        per = [from_sums({c: w @ g[c].to_numpy() for c in g.columns}) for g in sums]
        return {k: np.mean([d[k] for d in per], axis=0) for k in per[0]}

    a, b = mean_metrics(pert), mean_metrics(clean)
    out = {}
    for k in a:
        d = a[k] - b[k]
        lo, hi = np.nanquantile(d, [0.025, 0.975])
        out[k] = (float(lo), float(hi))
    return out


def model_rows(outputs: Path, task: str, model: str) -> tuple[list[dict], list[dict]]:
    cfg = TASKS[task]
    runs = [outputs / f"{cfg['data']}_{model}_all_seed{k}" for k in SEEDS]
    if not all((r / "predictions" / "val.parquet").exists() for r in runs):
        return [], []
    ths = [thresholds(pd.read_parquet(r / "predictions" / "val.parquet"), task) for r in runs]
    name, test_set, _ = cfg["clean"]
    settings: dict[str, list[tuple[int, pd.DataFrame]]] = {
        name: [(i, load_pred(r, test_set)) for i, r in enumerate(runs)]
    }
    for s, (ts, tag) in cfg["perturbed"].items():
        settings[s] = [(i, find_pred(r, ts, tag.format(d=d))) for i, r in enumerate(runs)
                       for d in DRAWS]  # fmt: skip
    for s, (ts, _) in cfg["other"].items():
        settings[s] = [(i, load_pred(r, ts)) for i, r in enumerate(runs)]
    metric_rows, change_rows = [], []
    for s, frames in settings.items():
        if any(f is None for _, f in frames):
            continue
        pts = [point(f, task, ths[i]) for i, f in frames]
        per_seed = {k: [np.mean([p[k] for (i, _), p in zip(frames, pts, strict=True) if i == j])
                        for j in range(len(SEEDS))] for k in pts[0]}  # fmt: skip
        row = {"model": model, "setting": s}
        for k, v in per_seed.items():
            row[k] = float(np.mean(v))
            row[f"{k}_seed_min"], row[f"{k}_seed_max"] = float(min(v)), float(max(v))
        metric_rows.append(row)
    clean_frames = settings[name]
    base = next(r for r in metric_rows if r["setting"] == name)
    sums_clean = [patient_sums(f, task, ths[i]) for i, f in clean_frames]
    w = boot_weights(len(sums_clean[0]))
    for s in cfg["perturbed"]:
        frames = settings[s]
        if any(f is None for _, f in frames):
            continue
        sums_pert = [patient_sums(f, task, ths[i]) for i, f in frames]
        assert all((g.index == sums_clean[0].index).all() for g in sums_pert)
        ci = paired_change(sums_clean, sums_pert, w)
        row = next(r for r in metric_rows if r["setting"] == s)
        for k in ADDITIVE:
            if k in ci:
                change_rows.append({"model": model, "setting": s, "metric": k,
                                    "clean": base[k], "perturbed": row[k],
                                    "change": row[k] - base[k], "lo": ci[k][0],
                                    "hi": ci[k][1]})  # fmt: skip
        for k in ("auroc", "slope", "hl_h", "event1"):
            if k in row:
                change_rows.append({"model": model, "setting": s, "metric": k,
                                    "clean": base[k], "perturbed": row[k],
                                    "change": row[k] - base[k], "lo": np.nan,
                                    "hi": np.nan})  # fmt: skip
    return metric_rows, change_rows


def verdict(changes: pd.DataFrame) -> dict:
    """Rules E12.1-E12.3 (sepsis, only m and delta thinned), as fixed in the plan."""
    c = changes[changes["setting"] == "thinned_pattern"].set_index(["model", "metric"])
    models = sorted(set(c.index.get_level_values(0)))

    def count(metric: str, sign: int) -> int:
        return sum(
            int((c.loc[(m, metric), "lo"] > 0) if sign > 0 else (c.loc[(m, metric), "hi"] < 0))
            for m in models
        )

    ppv_up = [m for m in models if c.loc[(m, "ppv"), "change"] > 0.01]
    return {
        "n_models": len(models),
        "E12.1_oe_up": count("oe", +1),
        "E12.1_holds": count("oe", +1) >= 4,
        "E12.2_sensitivity_down": count("sensitivity", -1),
        "E12.2_ppv_up_more_than_0.01": ppv_up,
        "E12.2_holds": count("sensitivity", -1) >= 4 and not ppv_up,
        "E12.3_utility_down": count("utility", -1),
        "E12.3_holds": count("utility", -1) >= 4,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=tuple(TASKS), required=True)
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    metrics, changes = [], []
    for m in args.models:
        a, b = model_rows(args.outputs, args.task, m)
        metrics += a
        changes += b
        print(f"{m}: {len(a)} settings")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.out / f"{args.task}_metrics.csv", index=False)
    ch = pd.DataFrame(changes)
    ch.to_csv(args.out / f"{args.task}_changes.csv", index=False)
    if args.task == "sepsis" and len(ch):
        import json

        (args.out / "sepsis_verdict.json").write_text(json.dumps(verdict(ch), indent=2) + "\n")


if __name__ == "__main__":
    main()
