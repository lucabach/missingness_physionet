"""Risk shift under removal (L3, plan section 9): how far the predicted risk moves, not AUROC.

    MISSINGNESS_OUTPUT_DIR=<folder with the run folders> python scripts/risk_shift.py
                                    # -> results/removal_calibration/{shift,shift_summary}.csv
    python scripts/risk_shift.py --outputs <folder> --out <folder>

For every removal setting the readout is R, the mean over patients of

    [logit(random) - logit(state)] of the `all` model - the same of the `values` model,

averaged over the seeds, with a 95% percentile interval from a bootstrap over patients. Positive:
removing busy-hour tests lowers the predicted risk more than removing the same tests at random.
AUROC only compares patients, so a shift that hits every patient alike is invisible to M2.
The rule (detected, X, usable) is fixed in the plan, section 9, before this script was run.

The planted runs must have predictions with the removal check (``evaluate_runs.py
--calibration``). Real mortality runs (no planted block) are included when present.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measures import load_pred, runs_index  # noqa: E402

OUT = REPO_ROOT / "results" / "removal_calibration"
# (removal, p) -> tag suffix of the perturbed predictions
SETTINGS = [("extras", p, "") for p in (0.05, 0.1, 0.15)] + [
    ("whole_hours", p, "_hours") for p in (0.2, 0.25, 0.3)
]
PRIMARY = ("extras", 0.1)
N_BOOT = 1000
# (readout name, column of patient_terms); only "signed" decides anything (plan section 9)
READOUTS = [(c, c) for c in ("signed", "absolute", "state_shift", "random_shift")]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def patient_terms(clean, random, state) -> pd.DataFrame:
    """Per patient (one row each): the signed shift and the absolute-movement difference, plus each
    arm's own shift from the clean prediction (exploratory, not part of the fixed rule)."""
    ids = clean["patient_id"]
    assert ids.is_unique and ids.equals(random["patient_id"]) and ids.equals(state["patient_id"])
    c, r, s = (logit(f["score"].to_numpy()) for f in (clean, random, state))
    return pd.DataFrame(
        {
            "signed": r - s,
            "absolute": np.abs(c - s) - np.abs(c - r),
            "state_shift": s - c,  # exploratory (1 Dec, after the result): each arm on its own
            "random_shift": r - c,
        },
        index=ids.to_numpy(),
    )


def run_terms(run: Path, suffix: str, p: float) -> pd.DataFrame | None:
    tags = [None, f"random{suffix}_p{p}_seed0", f"state{suffix}_p{p}_seed0"]
    frames = [load_pred(run, "test", t) for t in tags]
    return None if any(f is None for f in frames) else patient_terms(*frames)


def mean_boot(x: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Mean over patients, percentile interval from resampling patients."""
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def contrast_terms(all_runs: list[Path], val_runs: list[Path], suffix: str, p: float) -> dict:
    """Per-patient terms (mean over seeds): `all`, `values` and their difference; {} if missing."""
    out: dict[str, pd.DataFrame] = {}
    parts = []
    for a, v in zip(all_runs, val_runs, strict=True):
        ta, tv = run_terms(a, suffix, p), run_terms(v, suffix, p)
        if ta is None or tv is None:
            return {}
        parts.append((ta, tv))
    n = len(parts)
    out["all"] = sum(a for a, _ in parts) / n
    out["values"] = sum(v for _, v in parts) / n
    out["all-values"] = sum(a - v for a, v in parts) / n
    return out


def collect(outputs: Path) -> pd.DataFrame:
    """One row per (model, rule, strength, removal, p, readout): R with its interval.

    ``rule`` is busy_draws, HR or none (real); ``excess`` is R(s) - R(1) (same patients, paired).
    """
    runs = runs_index(outputs, None)
    runs = runs[(runs["task"] == "stay") & runs["inputs"].isin(["all", "values"])].copy()
    runs["rule"] = runs["rule"].fillna("none").replace({"variable": "HR"})
    runs = runs[runs["rule"].isin(["busy_draws", "HR", "none"])]
    runs = runs[runs["data_tag"] == "physionet2012"]
    # The design with q1 = 0.8 only (D24); the first E5 design (q1 = 1) stays apart.
    runs = runs[(runs["rule"] == "none") | (runs["q1"].round(3) == 0.8)]
    rows = []
    for (model, rule), g in runs.groupby(["model", "rule"]):
        ladder: dict[tuple, dict] = {}
        for strength, h in g.groupby(g["strength"].fillna(0)):
            a = h[h["inputs"] == "all"].set_index("seed")["path"].to_dict()
            v = h[h["inputs"] == "values"].set_index("seed")["path"].to_dict()
            seeds = sorted(set(a) & set(v))
            if not seeds:
                continue
            for removal, p, suffix in SETTINGS:
                terms = contrast_terms([a[s] for s in seeds], [v[s] for s in seeds], suffix, p)
                if terms:
                    ladder[(strength, removal, p)] = terms | {"n_seeds": len(seeds)}
        for (strength, removal, p), terms in ladder.items():
            base = ladder.get((1.0, removal, p))
            for readout, col in READOUTS:
                for inputs in ("all", "values", "all-values"):
                    x = terms[inputs][col].to_numpy()
                    val, lo, hi = mean_boot(x)
                    row = {"model": model, "rule": rule, "strength": strength, "removal": removal}
                    row |= {"p": p, "readout": readout, "inputs": inputs}
                    row |= {"n_seeds": terms["n_seeds"], "r": val, "r_lo": lo, "r_hi": hi}
                    if base is not None and rule != "none" and strength != 1.0:
                        xb = base[inputs][col]
                        d = (terms[inputs][col] - xb.reindex(terms[inputs].index)).to_numpy()
                        e, elo, ehi = mean_boot(d)
                        row |= {"excess": e, "excess_lo": elo, "excess_hi": ehi}
                    rows.append(row)
    return pd.DataFrame(rows)


def summary(shift: pd.DataFrame, x_axis: pd.DataFrame) -> pd.DataFrame:
    """Detection threshold X per model and setting, for the primary readout (signed, all-values)."""
    d = shift[
        (shift["rule"] == "busy_draws")
        & (shift["readout"] == "signed")
        & (shift["inputs"] == "all-values")
        & (shift["strength"] > 1)
    ].copy()
    d["detected"] = d["excess_lo"] > 0
    d = d.join(x_axis, on=["model", "strength"])
    rows = []
    for (model, removal, p), g in d.groupby(["model", "removal", "p"]):
        g = g.sort_values("strength")
        x = None
        for i in range(len(g)):
            if g["detected"].iloc[i:].all():
                x = float(g["x"].iloc[i])
                break
        rows.append(
            {"model": model, "removal": removal, "p": p, "threshold_x": x}
            | {"x_max": float(g["x"].max()), "n_detected": int(g["detected"].sum())}
            | {"primary": (removal, p) == PRIMARY}
        )
    return pd.DataFrame(rows)


def x_axis(measures: pd.DataFrame) -> pd.DataFrame:
    m = measures[(measures["planted_rule"] == "busy_draws") & (measures["metric"] == "auroc")]
    m = m[(m["measure"] == "M3_loss_off") & (m["inputs"] == "all-values")].copy()
    m["strength"] = m["setting"].str.extract(r"s=([\d.]+)", expand=False).astype(float)
    return m.set_index(["model", "strength"])["value"].rename("x").to_frame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    shift = collect(args.outputs)
    shift.round(5).to_csv(args.out / "shift.csv", index=False)
    summ = summary(shift, x_axis(pd.read_csv(OUT / "measures.csv")))
    summ.to_csv(args.out / "shift_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
