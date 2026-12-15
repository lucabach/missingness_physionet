"""Part D of plan 2026-12-07: sepsis, the predicted risk and the calibration under thinning.

    python scripts/sepsis_readout.py --outputs <folder with the 36 sepsis runs> --out <folder>
    # on Modal: modal run scripts/modal_runs.py::sepsis_results

Risk readouts on hospital-1 test patients (per patient: mean over its hours of logit(thinned) -
logit(clean), averaged over thinning seeds 0-2; then over patients and training seeds 0-2):
S_ff, C_ff, V_ff, C_ab, T_ab. Calibration: calibration-in-the-large (mean risk - observed rate)
and Brier on hospital 1, thinned hospital 1 and hospital 2; K_thin and K_h2 (`all` - reference).
Writes ``sepsis_readout.csv``, ``sepsis_calibration.csv``, ``sepsis_verdict.json``. The rules
were committed before the runs; this script only applies them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.eval import pre_onset_mask
from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measures import load_pred  # noqa: E402
from risk_shift import logit  # noqa: E402

MODELS = ("gru", "grud", "odernn")
SEEDS = (0, 1, 2)
THIN_SEEDS = (0, 1, 2)
N_BOOT = 1000
VIEWS = {  # variant -> (inputs, view tag in the run name)
    "ff_all": ("all", ""),
    "ff_values": ("values", ""),
    "snap_values": ("values", "_snapshot"),
    "addback_all": ("all", "_snapshot-addback"),
}
# readout -> (variant, channel or None, reference variant or None)
READOUTS = {
    "S_ff": ("ff_all", None, "ff_values"),
    "C_ff": ("ff_all", "pattern", None),
    "V_ff": ("ff_all", "values", None),
    "C_ab": ("addback_all", "pattern", None),
    "T_ab": ("addback_all", None, "snap_values"),
}
H1, H1_THIN, H2 = "test_hospital1", "test_hospital1_thinned", "test_hospital2"


def run_dir(outputs: Path, model: str, variant: str, seed: int) -> Path:
    inputs, view = VIEWS[variant]
    return outputs / f"physionet2019_{model}_{inputs}{view}_seed{seed}"


def subset_mask(frame: pd.DataFrame, subset: str) -> np.ndarray:
    if subset == "all":
        return np.ones(len(frame), dtype=bool)
    return pre_onset_mask(frame["patient_id"], frame["hour"], frame["label"])


def patient_moves(run: Path, channel: str | None, subset: str) -> pd.Series:
    """Per patient: mean over its hours of logit(thinned) - logit(clean), mean of thinning seeds."""
    clean = load_pred(run, H1)
    keep = subset_mask(clean, subset)
    ch = f"_ch{channel}" if channel else ""
    per_seed = []
    for t in THIN_SEEDS:
        thin = load_pred(run, H1_THIN, f"thin{ch}_seed{t}")
        assert thin[["patient_id", "hour"]].equals(clean[["patient_id", "hour"]])
        d = logit(thin["score"].to_numpy()) - logit(clean["score"].to_numpy())
        per_seed.append(pd.Series(d[keep]).groupby(clean["patient_id"].to_numpy()[keep]).mean())
    return sum(per_seed) / len(per_seed)


def boot_mean(x: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def readout(outputs: Path, model: str, spec: tuple, subset: str) -> dict:
    variant, channel, ref = spec
    a = [patient_moves(run_dir(outputs, model, variant, k), channel, subset) for k in SEEDS]
    if ref is None:
        x = sum(a) / len(a)
    else:
        v = [patient_moves(run_dir(outputs, model, ref, k), None, subset) for k in SEEDS]
        x = sum(a) / len(a) - sum(v) / len(v)
    t, lo, hi = boot_mean(x.to_numpy())
    return {"t": t, "lo": lo, "hi": hi}


def calibration_terms(frame: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Per patient: sum of (risk - label), sum of squared error and the number of hours."""
    f = frame[subset_mask(frame, subset)]
    err = f["score"] - f["label"]
    g = pd.DataFrame({"pid": f["patient_id"], "e": err, "e2": err**2, "n": 1.0})
    return g.groupby("pid").sum()


def citl_draws(terms: list[pd.DataFrame], weights: list[float], n_boot: int, seed: int):
    """Value and bootstrap draws of sum_k w_k CITL_k; all terms share one set of patients."""
    idx = terms[0].index
    e = np.stack([t.loc[idx, "e"].to_numpy() for t in terms])
    n = np.stack([t.loc[idx, "n"].to_numpy() for t in terms])
    w = np.asarray(weights)[:, None]
    value = float((w[:, 0] * e.sum(axis=1) / n.sum(axis=1)).sum())
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        draws[b] = float((w[:, 0] * e[:, pick].sum(axis=1) / n[:, pick].sum(axis=1)).sum())
    return value, draws


def calibration(outputs: Path, model: str, variant: str, subset: str) -> dict:
    """CITL and Brier on hospital 1, thinned hospital 1 (mean of thinning seeds) and hospital 2,
    mean over training seeds."""
    out = {}
    for name, tags in (
        (H1, [None]),
        (H1_THIN, [f"thin_seed{t}" for t in THIN_SEEDS]),
        (H2, [None]),
    ):
        cit, bri = [], []
        for k in SEEDS:
            run = run_dir(outputs, model, variant, k)
            src = H1 if name == H1 else name
            for tag in tags:
                f = load_pred(run, src, tag)
                m = subset_mask(f, subset)
                cit.append(float((f["score"][m] - f["label"][m]).mean()))
                bri.append(float(((f["score"][m] - f["label"][m]) ** 2).mean()))
        out[name] = {"citl": float(np.mean(cit)), "brier": float(np.mean(bri))}
    return out


def k_contrast(outputs: Path, model: str, pair: tuple[str, str], which: str, subset: str) -> dict:
    """K_thin (paired, hospital-1 patients) or K_h2 (hospitals bootstrapped apart), model - ref."""

    def frames(variant: str, test_set: str, tag: str | None) -> list[pd.DataFrame]:
        return [calibration_terms(load_pred(run_dir(outputs, model, variant, k), test_set, tag),
                                  subset) for k in SEEDS]  # fmt: skip

    a, r = pair
    s = 1 / len(SEEDS)
    if which == "thin":
        terms, weights = [], []
        for variant, sign in ((a, 1), (r, -1)):
            for t in THIN_SEEDS:
                thin = frames(variant, H1_THIN, f"thin_seed{t}")
                terms += thin
                weights += [sign * s / len(THIN_SEEDS)] * len(thin)
            clean = frames(variant, H1, None)
            terms += clean
            weights += [-sign * s] * len(clean)
        value, draws = citl_draws(terms, weights, N_BOOT, 0)
    else:
        parts = []
        for test_set, sign, seed in ((H2, 1, 1), (H1, -1, 0)):
            terms = frames(a, test_set, None) + frames(r, test_set, None)
            weights = [sign * s] * len(SEEDS) + [-sign * s] * len(SEEDS)
            parts.append(citl_draws(terms, weights, N_BOOT, seed))
        value = parts[0][0] + parts[1][0]
        draws = parts[0][1] + parts[1][1]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"value": value, "lo": float(lo), "hi": float(hi)}


def excludes_zero_same_sign(cells: list[dict], key_lo: str = "lo", key_hi: str = "hi") -> bool:
    signs = set()
    for c in cells:
        if c[key_lo] > 0:
            signs.add(1)
        elif c[key_hi] < 0:
            signs.add(-1)
        else:
            return False
    return len(signs) == 1


def verdict(r: dict, k: dict) -> dict:
    """Rules 1-3 of part D; ``r[readout][model]`` and ``k[name][model]`` are all-hours cells."""
    c_ff = [r["C_ff"][m] for m in MODELS]
    rule1 = excludes_zero_same_sign(c_ff) and all(
        abs(r["C_ff"][m]["t"]) >= 2 * abs(r["V_ff"][m]["t"]) for m in MODELS
    )
    sign = np.sign(c_ff[0]["t"])
    c_ab = [r["C_ab"][m] for m in MODELS]
    rule2 = excludes_zero_same_sign(c_ab) and np.sign(c_ab[0]["t"]) == sign
    rule3 = excludes_zero_same_sign([k["K_thin"][m] for m in MODELS])
    return {"rule1_pattern": rule1, "rule2_pattern_free": bool(rule2), "rule3_calibration": rule3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "sepsis")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "removal_calibration")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="models to read")
    ap.add_argument("--suffix", default="", help="added to every output file name")
    args = ap.parse_args()
    globals()["MODELS"] = tuple(args.models)
    rows, cal_rows, primary, kprim = [], [], {}, {}
    for subset in ("all", "pre_onset"):
        for name, spec in READOUTS.items():
            for m in MODELS:
                res = readout(args.outputs, m, spec, subset)
                rows.append({"readout": name, "model": m, "subset": subset} | res)
                if subset == "all":
                    primary.setdefault(name, {})[m] = res
        for m in MODELS:
            for variant in VIEWS:
                for test_set, c in calibration(args.outputs, m, variant, subset).items():
                    cal_rows.append({"model": m, "variant": variant, "subset": subset,
                                     "test_set": test_set} | c)  # fmt: skip
            for pair, label in (
                (("ff_all", "ff_values"), ""),
                (("addback_all", "snap_values"), "_ab"),
            ):
                for which in ("thin", "h2"):
                    res = k_contrast(args.outputs, m, pair, which, subset)
                    name = f"K_{which}{label}"
                    rows.append({"readout": name, "model": m, "subset": subset,
                                 "t": res["value"], "lo": res["lo"], "hi": res["hi"]})  # fmt: skip
                    if subset == "all":
                        kprim.setdefault(name, {})[m] = res
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(args.out / f"sepsis_readout{args.suffix}.csv", index=False)
    pd.DataFrame(cal_rows).round(5).to_csv(
        args.out / f"sepsis_calibration{args.suffix}.csv", index=False
    )
    v = verdict(primary, kprim)
    (args.out / f"sepsis_verdict{args.suffix}.json").write_text(json.dumps(v, indent=2) + "\n")
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
