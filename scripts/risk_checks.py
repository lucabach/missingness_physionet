"""E9 (plan 2026-12-17): four checks on the sepsis results that need no new training.

    python scripts/risk_checks.py --outputs <part-D sepsis runs> --models gru grud odernn \
        --out <folder> [--std-outputs <D31 standard runs>]
    python scripts/risk_checks.py --merge results/risk_checks   # parts/*/ -> tables + verdict
    # on Modal: modal run scripts/modal_runs.py::e9_results (once per workspace), then --merge

The runs are those of part D of plan 2026-12-07 (forward fill `all` and `values`, snapshot
`values`, add-back `all`; seeds 0-2; trained at hospital 1). Rules fixed before the results:
`docs/plans/2026-12-17/18-40-RiskChecksAndInvarianceTraining/plan.md`.

- E9.1 per seed: C_ff and S_ff of each training seed alone (95% patient interval), so the
  order of the five models can be checked seed by seed.
- E9.2 mask and gaps: Cm_ff (only m from the thinned records) and Cg_ff (only delta), next to
  C_ff (both). The ODE-RNN does not read delta, so its Cg_ff must be 0: a built-in check.
- E9.3 hospital 2 without the variables hospital 1 never measures (EtCO2): AUROC and
  calibration-in-the-large at hospital 2 as recorded and after ``drop_unseen``; the transfer
  gap (hospital 1 - hospital 2) of `all` minus `values` (M4 transfer) both ways.
- E9.4 alarms: per run, the threshold that flags 80% of the positive pre-onset hours of the
  clean hospital-1 test set; the share still flagged (sensitivity) and the share of all
  pre-onset hours flagged (alarm rate) under thinning (only m and delta; everything) and at
  hospital 2. Next to it (``e9_ranking``): the AUROC change under the same thinnings, paired over
  patients, so the risk shift and the ranking are read on one perturbation.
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
from measures import contrast, load_pred  # noqa: E402

SEEDS = (0, 1, 2)
THIN_SEEDS = (0, 1, 2)
H1, H1_THIN, H2 = "test_hospital1", "test_hospital1_thinned", "test_hospital2"
DROP = "drop_unseen_seed0"
SENSITIVITY = 0.80
N_BOOT = 1000
OUT = REPO_ROOT / "results" / "risk_checks"
TABLES = ("e9_seeds", "e9_channels", "e9_h2", "e9_transfer", "e9_alarms", "e9_ranking")


def subset_mask(frame: pd.DataFrame, subset: str) -> np.ndarray:
    return sr.subset_mask(frame, subset)


# ---- E9.1 and E9.2 -------------------------------------------------------------------------


def seed_rows(outputs: Path, models: list[str]) -> list[dict]:
    """C_ff and S_ff per training seed."""
    rows = []
    for m in models:
        for subset in ("all", "pre_onset"):
            for k in SEEDS:
                a = sr.run_dir(outputs, m, "ff_all", k)
                c = sr.patient_moves(a, "pattern", subset).to_numpy()
                v = sr.patient_moves(sr.run_dir(outputs, m, "ff_values", k), None, subset)
                s = (sr.patient_moves(a, None, subset) - v).to_numpy()
                for name, x in (("C_ff", c), ("S_ff", s)):
                    t, lo, hi = sr.boot_mean(x)
                    rows.append({"readout": name, "model": m, "subset": subset, "seed": k,
                                 "t": t, "lo": lo, "hi": hi})  # fmt: skip
    return rows


def channel_rows(outputs: Path, models: list[str]) -> list[dict]:
    """C_ff, Cm_ff and Cg_ff, mean of the training seeds (as ``sepsis_readout.readout``)."""
    rows = []
    for m in models:
        for subset in ("all", "pre_onset"):
            for name, channel in (("C_ff", "pattern"), ("Cm_ff", "mask"), ("Cg_ff", "gaps")):
                res = sr.readout(outputs, m, ("ff_all", channel, None), subset)
                rows.append({"readout": name, "model": m, "subset": subset} | res)
    return rows


# ---- E9.3 ----------------------------------------------------------------------------------


def h2_rows(outputs: Path, models: list[str], variants: dict[str, str]) -> list[dict]:
    """Per model, variant and seed: hospital-1 AUROC, hospital-2 AUROC and CITL, as recorded
    and after drop_unseen. ``variants``: label -> run-name part after the model."""
    rows = []
    for m in models:
        for label, part in variants.items():
            for k in SEEDS:
                run = outputs / f"physionet2019_{m}_{part}_seed{k}"
                if not (run / "predictions").exists():
                    continue
                h1 = load_pred(run, H1)
                for which, frame in (("recorded", load_pred(run, H2)),
                                     ("drop_unseen", load_pred(run, H2, DROP))):  # fmt: skip
                    if frame is None:
                        continue
                    for subset in ("all", "pre_onset"):
                        k1, k2 = subset_mask(h1, subset), subset_mask(frame, subset)
                        rows.append({
                            "model": m, "variant": label, "seed": k, "h2": which,
                            "subset": subset,
                            "auroc_h1": auroc(h1["label"][k1], h1["score"][k1]),
                            "auroc_h2": auroc(frame["label"][k2], frame["score"][k2]),
                            "citl_h2": float((frame["score"][k2] - frame["label"][k2]).mean()),
                        })  # fmt: skip
    return rows


def transfer_rows(outputs: Path, models: list[str], pair: tuple[str, str], label: str) -> list:
    """M4 transfer, (h1 - h2) for `all` minus the same for `values`, mean of seeds, with
    hospital 2 as recorded and after drop_unseen. ``pair``: run-name parts of all and values."""
    rows = []
    for m in models:
        runs = [[outputs / f"physionet2019_{m}_{p}_seed{k}" for k in SEEDS] for p in pair]
        if not all((r / "predictions").exists() for rs in runs for r in rs):
            continue
        n = len(SEEDS)
        w = [1 / n] * n + [-1 / n] * n
        h1 = {(s, met): res for s, met, res, _ in contrast(
            [load_pred(r, H1) for rs in runs for r in rs], w, "hourly", ["auroc"], N_BOOT, 0,
            True)}  # fmt: skip
        for which, tag in (("recorded", None), ("drop_unseen", DROP)):
            frames = [load_pred(r, H2, tag) for rs in runs for r in rs]
            if any(f is None for f in frames):
                continue
            for subset, met, r2, _ in contrast(frames, w, "hourly", ["auroc"], N_BOOT, 1, True):
                r1 = h1[(subset, met)]
                d = r1["draws"][: len(r2["draws"])] - r2["draws"][: len(r1["draws"])]
                lo, hi = np.quantile(d, [0.025, 0.975])
                rows.append({"model": m, "runs": label, "h2": which, "subset": subset,
                             "value": r1["value"] - r2["value"], "lo": float(lo),
                             "hi": float(hi)})  # fmt: skip
    return rows


# ---- E9.4 ----------------------------------------------------------------------------------


def alarm_counts(frame: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Per patient, pre-onset hours only: positive hours, positive hours flagged, hours,
    hours flagged."""
    keep = subset_mask(frame, "pre_onset")
    f = frame[keep]
    flag = (f["score"] >= tau).to_numpy()
    pos = (f["label"] > 0).to_numpy()
    g = pd.DataFrame({"pid": f["patient_id"].to_numpy(), "pos": pos, "hit": flag & pos,
                      "n": 1, "flag": flag})  # fmt: skip
    return g.groupby("pid").sum()


def threshold(frame: pd.DataFrame, sensitivity: float = SENSITIVITY) -> float:
    """Score above which ``sensitivity`` of the positive pre-onset hours lie."""
    keep = subset_mask(frame, "pre_onset") & (frame["label"] > 0).to_numpy()
    return float(np.quantile(frame["score"][keep], 1 - sensitivity))


def ratio_boot(num: np.ndarray, den: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """Value and 95% patient interval of sum(num) / sum(den)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    draws = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def alarm_rows(outputs: Path, models: list[str]) -> list[dict]:
    """E9.4 for the forward-fill `all` and `values` runs."""
    rows = []
    for m in models:
        for variant in ("ff_all", "ff_values"):
            settings: dict[str, list[pd.DataFrame]] = {}
            for k in SEEDS:
                run = sr.run_dir(outputs, m, variant, k)
                clean = load_pred(run, H1)
                tau = threshold(clean)
                todo = {"hospital1": [clean],
                        "thinned_all": [load_pred(run, H1_THIN, f"thin_seed{t}")
                                        for t in THIN_SEEDS],
                        "hospital2": [load_pred(run, H2)],
                        "hospital2_drop_unseen": [load_pred(run, H2, DROP)]}  # fmt: skip
                if variant == "ff_all":
                    todo["thinned_pattern"] = [
                        load_pred(run, H1_THIN, f"thin_chpattern_seed{t}") for t in THIN_SEEDS
                    ]
                for name, frames in todo.items():
                    if any(f is None for f in frames):
                        continue
                    c = sum(alarm_counts(f, tau) for f in frames) / len(frames)
                    settings.setdefault(name, []).append(c)
            base = sum(settings["hospital1"]) / len(SEEDS)
            for name, per_seed in settings.items():
                if len(per_seed) != len(SEEDS):
                    continue
                c = sum(per_seed) / len(SEEDS)
                sens = ratio_boot(c["hit"].to_numpy(), c["pos"].to_numpy())
                rate = ratio_boot(c["flag"].to_numpy(), c["n"].to_numpy())
                row = {"model": m, "variant": variant, "setting": name,
                       "sensitivity": sens[0], "sens_lo": sens[1], "sens_hi": sens[2],
                       "alarm_rate": rate[0], "rate_lo": rate[1], "rate_hi": rate[2]}  # fmt: skip
                if name.startswith("thinned"):  # paired: same patients as hospital 1
                    d = (c["hit"] - base["hit"]).to_numpy()
                    dv, dlo, dhi = ratio_boot(d, base["pos"].to_numpy())
                    row |= {"d_sens": dv, "d_lo": dlo, "d_hi": dhi}
                rows.append(row)
    return rows


def ranking_rows(outputs: Path, models: list[str]) -> list[dict]:
    """AUROC change (thinned - clean), forward-fill `all`, mean of training and thinning seeds,
    paired patient bootstrap: only m and delta thinned, and everything thinned."""
    rows = []
    n = len(SEEDS) * len(THIN_SEEDS)
    for m in models:
        runs = [sr.run_dir(outputs, m, "ff_all", k) for k in SEEDS]
        clean = [load_pred(r, H1) for r in runs]
        for name, tag in (("thinned_pattern", "thin_chpattern"), ("thinned_all", "thin")):
            thin = [load_pred(r, H1_THIN, f"{tag}_seed{t}") for r in runs for t in THIN_SEEDS]
            if any(f is None for f in thin):
                continue
            w = [1 / n] * n + [-1 / len(SEEDS)] * len(SEEDS)
            for subset, _, res, _ in contrast(thin + clean, w, "hourly", ["auroc"], N_BOOT, 0):
                cell = {"d_auroc": res["value"], "lo": res["lo"], "hi": res["hi"]}
                rows.append({"model": m, "setting": name, "subset": subset} | cell)
    return rows


# ---- verdict -------------------------------------------------------------------------------


def verdict(seeds: pd.DataFrame, channels: pd.DataFrame, h2: pd.DataFrame) -> dict:
    """Readings fixed in plan 2026-12-17, section "Rules", on the subset ``all``."""
    out: dict = {}
    s = seeds[(seeds["readout"] == "C_ff") & (seeds["subset"] == "all")]
    order_ok, below_zero = True, bool((s["hi"] < 0).all())
    for _, g in s.groupby("seed"):
        mag = g.set_index("model")["t"].abs()
        if {"transformer", "odernn"} <= set(mag.index):
            order_ok &= bool(mag.idxmin() == "transformer" and mag.idxmax() == "odernn")
    out["E9.1_order_holds_in_every_seed"] = order_ok
    out["E9.1_every_seed_below_zero"] = below_zero

    c = channels[channels["subset"] == "all"].pivot(index="model", columns="readout", values="t")
    if "odernn" in c.index:
        out["E9.2_odernn_gaps_zero"] = bool(abs(c.loc["odernn", "Cg_ff"]) < 1e-9)
    out["E9.2_larger_part"] = {
        m: ("mask" if abs(r["Cm_ff"]) >= abs(r["Cg_ff"]) else "gaps") for m, r in c.iterrows()
    }
    pre = h2[(h2["subset"] == "pre_onset")]
    mean = pre.groupby(["model", "variant", "h2"])["auroc_h2"].mean().unstack("h2")
    moved = (mean["drop_unseen"] - mean["recorded"]).dropna()
    out["E9.3_etco2_moves_auroc"] = bool((moved.abs() > 0.01).any())
    out["E9.3_auroc_change"] = {f"{m} {v}": round(float(x), 3) for (m, v), x in moved.items()}
    return out


def merge(folder: Path) -> None:
    """Concatenate parts/<workspace>/ into the tables of ``folder``; write the verdict."""
    tables = {}
    for name in TABLES:
        parts = sorted((folder / "parts").glob(f"*/{name}.csv"))
        if parts:
            tables[name] = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
            tables[name].round(5).to_csv(folder / f"{name}.csv", index=False)
            print(f"-> {folder / name}.csv ({len(tables[name])} rows)")
    v = verdict(tables["e9_seeds"], tables["e9_channels"], tables["e9_h2"])
    (folder / "e9_verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    print(json.dumps(v, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "sepsis")
    ap.add_argument("--std-outputs", type=Path, help="D31 standard runs (values/pattern/all)")
    ap.add_argument("--models", nargs="+", default=list(sr.MODELS))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--merge", type=Path, help="merge parts/*/ of this folder and stop")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge)
        return
    models = args.models
    tables = {
        "e9_seeds": seed_rows(args.outputs, models),
        "e9_channels": channel_rows(args.outputs, models),
        "e9_alarms": alarm_rows(args.outputs, models),
        "e9_ranking": ranking_rows(args.outputs, models),
    }
    variants = {"ff_all": "all", "ff_values": "values", "snap_values": "values_snapshot",
                "addback_all": "all_snapshot-addback"}  # fmt: skip
    h2 = [r | {"runs": "part_d"} for r in h2_rows(args.outputs, models, variants)]
    transfer = transfer_rows(args.outputs, models, ("all", "values"), "part_d")
    if args.std_outputs:
        std = {"all": "all", "values": "values", "pattern": "pattern"}
        h2 += [r | {"runs": "d31"} for r in h2_rows(args.std_outputs, models, std)]
        transfer += transfer_rows(args.std_outputs, models, ("all", "values"), "d31")
    tables["e9_h2"], tables["e9_transfer"] = h2, transfer
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).round(5).to_csv(args.out / f"{name}.csv", index=False)
        print(f"-> {args.out / name}.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
