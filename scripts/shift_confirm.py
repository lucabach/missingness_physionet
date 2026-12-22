"""Test of the one-arm risk shift on new runs (L3): the rule of the plan, section 10.

    python scripts/shift_confirm.py --outputs <folder with the 72 run folders> --out <folder>
    # on Modal: modal run scripts/modal_runs.py::confirm_results

T of a run pair = mean over test patients of [logit(random removal) - logit(clean)] of the `all`
model minus the same of the `values` model. Writes ``confirm.csv`` (T per model, condition and
removal share, with interval and seeds), ``confirm_off.csv`` (what the habit is worth: rule-off
loss, all - values) and ``confirm_verdict.json`` (the rule, applied). The rule was committed before
the runs existed; this script only applies it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.eval import bootstrap_contrast
from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measures import load_pred  # noqa: E402
from risk_shift import logit, mean_boot  # noqa: E402

MODELS = ("gru", "grud", "odernn")
SEEDS = (3, 4, 5)
STRENGTHS = (1.0, 1.1, 1.25)
SHARES = (0.05, 0.1, 0.15)
P, REMOVAL_SEED = 0.1, 1  # primary removal share, removal and rule-off seed
QUIET = 0.10


def run_dir(
    outputs: Path, model: str, inputs: str, strength: float | None, seed: int, view: str = ""
) -> Path:
    """Run folder; ``view`` is '' (forward fill), '_snapshot' or '_snapshot-addback' (D29)."""
    planted = "" if strength is None else f"_plantedBusyDraws-q0.8-s{strength:.3g}"
    return outputs / f"physionet2012_{model}_{inputs}{view}{planted}_seed{seed}"


def moves(run: Path, p: float, channel: str | None = None) -> pd.Series:
    """logit(random removal) - logit(clean), per test patient; ``channel`` 'pattern' = only m
    and delta saw the removal (D29 channel arm)."""
    ch = f"_ch{channel}" if channel else ""
    clean = load_pred(run, "test")
    rand = load_pred(run, "test", f"random_p{p}{ch}_seed{REMOVAL_SEED}")
    assert clean["patient_id"].is_unique and clean["patient_id"].equals(rand["patient_id"])
    return pd.Series(
        logit(rand["score"].to_numpy()) - logit(clean["score"].to_numpy()),
        index=clean["patient_id"],
    )


def shifts(all_: list[pd.Series], values: list[pd.Series]) -> dict:
    """T with its interval and seeds, from the per-patient moves of the seeds' run pairs."""
    diff = [a - v for a, v in zip(all_, values, strict=True)]
    x = sum(diff) / len(diff)
    t, lo, hi = mean_boot(x.to_numpy())
    absolute = [a.abs() - v.abs() for a, v in zip(all_, values, strict=True)]
    return {
        "x": x,
        "t": t,
        "lo": lo,
        "hi": hi,
        "seeds": [float(d.mean()) for d in diff],
        "all": float(np.mean([a.mean() for a in all_])),
        "values": float(np.mean([v.mean() for v in values])),
        "absolute": float(np.mean([d.mean() for d in absolute])),
    }


def detected(planted: dict, control: dict) -> dict:
    """Rule 1: the excess interval lies below 0 and the seeds separate completely."""
    e, lo, hi = mean_boot((planted["x"] - control["x"].reindex(planted["x"].index)).to_numpy())
    separate = max(planted["seeds"]) < min(control["seeds"])
    out = {"excess": e, "lo": lo, "hi": hi, "seeds_separate": separate}
    return out | {"detected": hi < 0 and separate}


def quiet(control: dict) -> bool:
    """Rule 2."""
    return all(abs(v) <= QUIET for v in (control["lo"], control["hi"], *control["seeds"]))


def largest(s: dict) -> float:
    return max(abs(v) for v in (s["lo"], s["hi"], *s["seeds"]))


def smallest(s: dict) -> float:
    """Smallest absolute value among bounds and seeds; 0 if they do not share one sign."""
    v = [s["lo"], s["hi"], *s["seeds"]]
    return min(abs(q) for q in v) if max(v) < 0 or min(v) > 0 else 0.0


def verdict(t: dict, worth: dict, need_quiet: bool = True) -> dict:
    """Rules 1 to 4. ``t[model][condition]`` = shifts(); conditions are the strengths and 'real'.
    ``need_quiet`` False drops rule 2 (a readout without a reference, e.g. the channel arm)."""
    out: dict = {"models": {}}
    for m, c in t.items():
        det = {s: detected(c[s], c[1.0]) for s in STRENGTHS[1:]}
        out["models"][m] = {"detected": {str(s): d for s, d in det.items()}, "quiet": quiet(c[1.0])}
    ok = out["models"].values()
    out["confirmed"] = all(
        v["detected"]["1.25"]["detected"] and (v["quiet"] or not need_quiet) for v in ok
    )
    for m, c in t.items():
        v = out["models"][m]
        v["B"], v["L"] = largest(c["real"]), {str(s): smallest(c[s]) for s in STRENGTHS[1:]}
        v["s_star"] = None
        if out["confirmed"]:
            for i, s in enumerate(STRENGTHS[1:]):
                larger = STRENGTHS[1:][i:]
                if (
                    all(v["detected"][str(q)]["detected"] for q in larger)
                    and v["B"] < v["L"][str(s)]
                ):
                    v["s_star"], v["worth"] = s, worth[m][s]
                    break
    return out


FF_PAIR = (("all", ""), ("values", ""))


def rule_off(outputs: Path, model: str, strength: float, pair: tuple = FF_PAIR) -> dict:
    """M3 loss_off, model - reference (``pair`` of (inputs, view)): the AUROC the habit is worth,
    mean over the seeds."""
    frames, weights = [], []
    for (inputs, view), sign in zip(pair, (1, -1), strict=True):
        for k in SEEDS:
            run = run_dir(outputs, model, inputs, strength, k, view)
            off = load_pred(run, "test_rule_off", f"planted_off_seed{REMOVAL_SEED}")
            frames += [load_pred(run, "test"), off]
            weights += [sign / len(SEEDS), -sign / len(SEEDS)]
    ref = frames[0]
    assert all(f[["patient_id", "label"]].equals(ref[["patient_id", "label"]]) for f in frames)
    res = bootstrap_contrast(
        ref["label"].to_numpy(), [f["score"].to_numpy() for f in frames], weights,
        ref["patient_id"].to_numpy(), "auroc",
    )  # fmt: skip
    return {k: res[k] for k in ("value", "lo", "hi")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "confirm")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "removal_calibration")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="models to read")
    ap.add_argument("--suffix", default="", help="added to every output file name")
    args = ap.parse_args()
    globals()["MODELS"] = tuple(args.models)
    rows, off_rows, primary, worth = [], [], {}, {}
    for m in MODELS:
        primary[m], worth[m] = {}, {}
        for s in (*STRENGTHS, None):
            for p in SHARES:
                a, v = (
                    [moves(run_dir(args.outputs, m, i, s, k), p) for k in SEEDS]
                    for i in ("all", "values")
                )
                r = shifts(a, v)
                if p == P:
                    primary[m]["real" if s is None else s] = r
                row = {"model": m, "strength": "real" if s is None else s, "p": p}
                row |= {k: r[k] for k in ("t", "lo", "hi", "all", "values", "absolute")}
                rows.append(row | {f"seed{k}": q for k, q in zip(SEEDS, r["seeds"], strict=True)})
            if s is not None:
                worth[m][s] = rule_off(args.outputs, m, s)
                off_rows.append({"model": m, "strength": s} | worth[m][s])
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(args.out / f"confirm{args.suffix}.csv", index=False)
    pd.DataFrame(off_rows).round(5).to_csv(args.out / f"confirm_off{args.suffix}.csv", index=False)
    result = verdict(primary, worth)
    (args.out / f"confirm_verdict{args.suffix}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
