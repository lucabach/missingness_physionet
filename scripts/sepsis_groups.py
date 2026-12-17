"""Plan 2026-12-15, step 2: which tests drive the sepsis risk drop, and where in the risk range.

    python scripts/sepsis_groups.py --outputs <folder with part D's runs> --out <folder>
    # on Modal: modal run scripts/modal_runs.py::groups_results

2.1 Group thinning. C_ff(G): the change of predicted log-odds when only the pattern inputs of
the variables in group G are thinned (``thin_<group>_chpattern``), computed as part D's C_ff.
Partitions: the 9 variables whose hospital rates differ more than threefold against the other
25; the 8 vital signs against the 26 labs. Next to it: each group's share of the values the
full thinning removes, and the readings R1 and R2 of the plan (rules committed before the runs).

2.2 Calibration by risk decile (no verdict). Hospital-1 hours in deciles of the clean predicted
risk; per decile the mean clean and thinned prediction and the observed rate. Also the usual
reliability curve, by deciles of each condition's own prediction.

Writes ``sepsis_groups.csv``, ``sepsis_groups_verdict.json``, ``sepsis_deciles.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepsis_readout as sr  # noqa: E402
from measures import load_pred  # noqa: E402

PARTITIONS = {"ratediff": ("thin_ratediff", "thin_comparable"),
              "vitals": ("thin_vitals", "thin_labs")}  # fmt: skip
N_BINS = 10


def group_moves(run: Path, perturb: str, subset: str) -> pd.Series:
    """Per patient: mean over its hours of logit(group-thinned pattern) - logit(clean), mean of
    thinning seeds."""
    clean = load_pred(run, sr.H1)
    keep = sr.subset_mask(clean, subset)
    per_seed = []
    for t in sr.THIN_SEEDS:
        thin = load_pred(run, sr.H1_THIN, f"{perturb}_chpattern_seed{t}")
        assert thin[["patient_id", "hour"]].equals(clean[["patient_id", "hour"]])
        d = sr.logit(thin["score"].to_numpy()) - sr.logit(clean["score"].to_numpy())
        per_seed.append(pd.Series(d[keep]).groupby(clean["patient_id"].to_numpy()[keep]).mean())
    return sum(per_seed) / len(per_seed)


def group_readout(outputs: Path, model: str, perturb: str, subset: str) -> dict:
    a = [group_moves(sr.run_dir(outputs, model, "ff_all", k), perturb, subset) for k in sr.SEEDS]
    t, lo, hi = sr.boot_mean((sum(a) / len(a)).to_numpy())
    return {"t": t, "lo": lo, "hi": hi}


def removal_shares(outputs: Path) -> dict[str, float]:
    """Share of the values the full thinning removes that falls in each group (seeds 0-2)."""
    from missingness.experiment import load_data
    from missingness.perturb import group_columns, measurement_rates, thin_to_rates

    run = sr.run_dir(outputs, sr.MODELS[0], "ff_all", sr.SEEDS[0])
    cfg = yaml.safe_load((run / "config.yaml").read_text())  # the resolved config of the run
    sets = load_data(cfg)
    src, tgt = sets["test_hospital1"], sets["test_hospital2"]
    variables = cfg["data"]["variables"]
    removed = np.zeros(len(variables))
    for t in sr.THIN_SEEDS:
        thinned = thin_to_rates(src, measurement_rates(tgt), seed=t)
        for o, p in zip(src, thinned, strict=True):
            removed += (~np.isnan(o.values) & np.isnan(p.values)).sum(axis=0)
    total = removed.sum()
    return {g: float(removed[group_columns(g, variables)].sum() / total)
            for pair in PARTITIONS.values() for g in pair}  # fmt: skip


def readings(cells: dict, shares: dict) -> dict:
    """R1 and R2 of the plan per group, all-hours cells; a reading holds in all three models."""
    out = {}
    for g, h in PARTITIONS.values():
        for this, other in ((g, h), (h, g)):
            r1, r2, eff = True, True, {}
            for m in sr.MODELS:
                a, b = cells[(m, this, "all")]["t"], cells[(m, other, "all")]["t"]
                share = a / (a + b) if a + b != 0 else float("nan")
                eff[m] = share
                r1 &= cells[(m, this, "all")]["hi"] < 0 and share > 0.5
                r2 &= share > shares[this]
            out[this] = {"R1_mostly_this_group": bool(r1), "R2_more_per_removed_test": bool(r2),
                         "effect_share": eff, "removal_share": shares[this]}  # fmt: skip
    return out


def deciles(outputs: Path, model: str, variant: str) -> pd.DataFrame:
    """Hospital-1 hours, all hours. By clean decile: mean clean and thinned risk, observed rate.
    By own decile: the reliability curve of the clean and the thinned predictions."""
    rows = []
    for k in sr.SEEDS:
        run = sr.run_dir(outputs, model, variant, k)
        clean = load_pred(run, sr.H1)
        thin = np.mean([load_pred(run, sr.H1_THIN, f"thin_seed{t}")["score"].to_numpy()
                        for t in sr.THIN_SEEDS], axis=0)  # fmt: skip
        f = pd.DataFrame({"clean": clean["score"], "thin": thin, "label": clean["label"]})
        f["bin"] = pd.qcut(f["clean"].rank(method="first"), N_BINS, labels=False)
        g = f.groupby("bin").agg(clean=("clean", "mean"), thin=("thin", "mean"),
                                 observed=("label", "mean"), n=("label", "size"))  # fmt: skip
        rows.append(g.assign(kind="by_clean_decile", seed=k))
        for cond in ("clean", "thin"):
            b = pd.qcut(f[cond].rank(method="first"), N_BINS, labels=False).rename("bin")
            g = f.groupby(b).agg(predicted=(cond, "mean"), observed=("label", "mean"),
                                 n=("label", "size"))  # fmt: skip
            rows.append(g.assign(kind=f"reliability_{cond}", seed=k))
    out = pd.concat(rows).reset_index()
    num = [c for c in ("clean", "thin", "observed", "predicted", "n") if c in out]
    return (
        out.groupby(["kind", "bin"])[num].mean().reset_index().assign(model=model, variant=variant)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "sepsis")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "removal_calibration")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    shares = removal_shares(args.outputs)
    cells, rows = {}, []
    for m in sr.MODELS:
        for subset in ("all", "pre_onset"):
            full = sr.readout(args.outputs, m, sr.READOUTS["C_ff"], subset)
            rows.append({"model": m, "group": "full", "subset": subset, **full})
            for pair in PARTITIONS.values():
                for g in pair:
                    c = group_readout(args.outputs, m, g, subset)
                    cells[(m, g, subset)] = c
                    rows.append({"model": m, "group": g, "subset": subset, **c,
                                 "removal_share": shares[g]})  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "sepsis_groups.csv", index=False)
    verdict = readings(cells, shares)
    (args.out / "sepsis_groups_verdict.json").write_text(json.dumps(verdict, indent=2))
    dec = pd.concat([deciles(args.outputs, m, v) for m in sr.MODELS
                     for v in ("ff_all", "ff_values")])  # fmt: skip
    dec.to_csv(args.out / "sepsis_deciles.csv", index=False)
    print(table.to_string(index=False))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
