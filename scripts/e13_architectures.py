"""E13: seed-level evidence for the architecture comparison (N4) and the clock ablation.

    python scripts/e13_architectures.py [--outputs outputs]

Per run (sepsis, trained at hospital 1, forward fill `all`): C_ff, the mean over patients of the
change of the logit when only m and delta are thinned to hospital-2 rates (thinning seeds 0-2,
all hours, as E9.1), and the clean hospital-1 AUROC before onset. Comparisons between arms use
the training seeds as the unit: 95% intervals from 10,000 bootstrap resamples of the seeds of each
arm. Arms: the five models (seeds 0-7), the Transformer without its hour encoding and the GRU
with the hour as an input (seeds 0-7). For the ablations and their base models, seeds 0-2 also
get the mask-only and gap-only channels (Cm_ff, Cg_ff, as E9.2) where they exist.
Rules E13.1-E13.4: plan `docs/plans/2026-12-24/12-40-ArchitectureEvidenceAndRecalibration/`.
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

MODELS = ("gru", "grud", "odernn", "transformer", "tcn")
ARMS = {m: (m, "") for m in MODELS} | {
    "transformer_noclock": ("transformer", "_noclock"),
    "gru_clock": ("gru", "_clock"),
}
SEEDS = tuple(range(8))
N_BOOT = 10_000
OUT = REPO_ROOT / "results" / "architecture_evidence"


def run_dir(outputs: Path, arm: str, seed: int) -> Path:
    model, tag = ARMS[arm]
    return outputs / f"physionet2019_{model}_all{tag}_seed{seed}"


def has_channel(run: Path, channel: str) -> bool:
    return all((run / "perturbed" / f"thin_ch{channel}_seed{t}.json").exists() for t in (0, 1, 2))


def run_row(run: Path, arm: str, seed: int) -> dict:
    clean = sr.load_pred(run, sr.H1)
    keep = sr.subset_mask(clean, "pre_onset")
    row = {
        "arm": arm, "seed": seed,
        "auroc_pre_onset": auroc(clean["label"].to_numpy()[keep], clean["score"].to_numpy()[keep]),
    }  # fmt: skip
    for name, channel in (("C_ff", "pattern"), ("Cm_ff", "mask"), ("Cg_ff", "gaps")):
        if has_channel(run, channel):
            row[name] = float(sr.patient_moves(run, channel, "all").mean())
    return row


def seed_boot_diff(a: np.ndarray, b: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """mean(a) - mean(b), 95% interval from resampling the seeds of each arm independently."""
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(axis=1)
    db = b[rng.integers(0, len(b), size=(N_BOOT, len(b)))].mean(axis=1)
    lo, hi = np.quantile(da - db, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def arm_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, g in runs.groupby("arm", sort=False):
        c = g["C_ff"].to_numpy()
        rows.append({
            "arm": arm, "n_seeds": len(g), "C_ff_mean": c.mean(), "C_ff_sd": c.std(ddof=1),
            "odds_change_mean": float(np.exp(c.mean()) - 1),
            "C_ff_min": c.min(), "C_ff_max": c.max(),
            "auroc_pre_onset": g["auroc_pre_onset"].mean(),
        })  # fmt: skip
    return pd.DataFrame(rows)


def contrasts(runs: pd.DataFrame) -> pd.DataFrame:
    """|C_ff| differences with seed-level intervals."""
    mag = {a: g["C_ff"].abs().to_numpy() for a, g in runs.groupby("arm")}
    auc = {a: g["auroc_pre_onset"].to_numpy() for a, g in runs.groupby("arm")}
    pairs = [(m, "transformer", "E13.1") for m in MODELS if m != "transformer"]
    pairs += [("transformer_noclock", "transformer", "E13.2"), ("gru", "gru_clock", "E13.3")]
    rows = []
    for a, b, rule in pairs:
        if a in mag and b in mag:
            t, lo, hi = seed_boot_diff(mag[a], mag[b])
            ta, la, ha = seed_boot_diff(auc[a], auc[b])
            rows.append({
                "rule": rule, "first": a, "second": b, "abs_C_ff_diff": t, "lo": lo, "hi": hi,
                "auroc_diff": ta, "auroc_lo": la, "auroc_hi": ha,
            })  # fmt: skip
    return pd.DataFrame(rows)


def verdict(runs: pd.DataFrame, con: pd.DataFrame) -> dict:
    base = runs[runs["arm"].isin(MODELS)].pivot(index="seed", columns="arm", values="C_ff").abs()
    base = base.dropna()
    smallest = (base.idxmin(axis=1) == "transformer").sum()
    e131 = con[con["rule"] == "E13.1"]
    out = {
        "seeds_with_all_five": int(len(base)),
        "seeds_transformer_smallest": int(smallest),
        "largest_per_seed": base.idxmax(axis=1).to_dict(),
        "E13.1": bool(smallest >= len(base) - 1 and len(e131) == 4 and (e131["lo"] > 0).all()),
    }
    for rule in ("E13.2", "E13.3"):
        r = con[con["rule"] == rule]
        out[rule] = bool(len(r) == 1 and r["lo"].iloc[0] > 0)
    summ = arm_summary(runs).set_index("arm")["auroc_pre_onset"]
    out["E13.4_auroc_cost"] = {
        abl: float(summ.get(base, np.nan) - summ.get(abl, np.nan))
        for abl, base in (("transformer_noclock", "transformer"), ("gru_clock", "gru"))
    }
    out["E13.4"] = bool(all(v <= 0.02 for v in out["E13.4_auroc_cost"].values()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()
    rows = []
    for arm in ARMS:
        for k in SEEDS:
            run = run_dir(args.outputs, arm, k)
            if has_channel(run, "pattern"):
                rows.append(run_row(run, arm, k))
    runs = pd.DataFrame(rows)
    con = contrasts(runs)
    OUT.mkdir(parents=True, exist_ok=True)
    runs.round(5).to_csv(OUT / "e13_runs.csv", index=False)
    arm_summary(runs).round(5).to_csv(OUT / "e13_arms.csv", index=False)
    con.round(5).to_csv(OUT / "e13_contrasts.csv", index=False)
    v = verdict(runs, con)
    (OUT / "e13_verdict.json").write_text(json.dumps(v, indent=2))
    print(arm_summary(runs).round(4).to_string())
    print(con.round(4).to_string())
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
