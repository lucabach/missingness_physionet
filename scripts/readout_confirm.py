"""Risk readout against a pattern-free reference and in the channel arm (plan 2026-12-07, part A).

    python scripts/readout_confirm.py --outputs <section-10 and part-A runs> --out <folder>
    # on Modal: modal run scripts/modal_runs.py::readout_results

Readouts (Δ = logit(perturbed) - logit(clean) per test patient, mean over three seeds):

- T_ab: Δ(add-back `all`) - Δ(snapshot `values`), random removal;
- C_ab: Δ(add-back `all`), random removal of m and delta only (no reference);
- C_ff: Δ(forward-fill `all`), the same channel arm.

Writes ``readout_confirm.csv`` (every readout, model, condition and share), ``readout_off.csv``
(what the habit is worth in each view), ``readout_verdict.json`` (rules 1-4 of the plan, applied
per readout). The rules were committed before the runs; this script only applies them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from missingness.paths import OUTPUT_DIR, REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shift_confirm as sc  # noqa: E402

SNAP, ADDBACK = "_snapshot", "_snapshot-addback"
AB_PAIR = (("all", ADDBACK), ("values", SNAP))
CONDITIONS = (*sc.STRENGTHS, None)  # None = real records
# readout -> (model run (inputs, view), reference or None, channel, shares, rule 2, worth pair)
READOUTS = {
    "T_ab": (("all", ADDBACK), ("values", SNAP), None, sc.SHARES, True, AB_PAIR),
    "C_ab": (("all", ADDBACK), None, "pattern", (sc.P,), False, AB_PAIR),
    "C_ff": (("all", ""), None, "pattern", (sc.P,), False, sc.FF_PAIR),
}


def zeros_like(series: list[pd.Series]) -> list[pd.Series]:
    """A reference that never moves: the readout of the model alone."""
    return [pd.Series(0.0, index=s.index) for s in series]


def readout(outputs: Path, model: str, cond, spec: tuple, p: float) -> dict:
    """shifts() of one readout for one model and condition (strength or None for real)."""
    (inp, view), ref, channel, *_ = spec
    a = [sc.moves(sc.run_dir(outputs, model, inp, cond, k, view), p, channel) for k in sc.SEEDS]
    if ref is None:
        v = zeros_like(a)
    else:
        v = [sc.moves(sc.run_dir(outputs, model, ref[0], cond, k, ref[1]), p) for k in sc.SEEDS]
    return sc.shifts(a, v)


def luca_pair(outputs: Path, model: str) -> dict:
    """Reported only: forward-fill `all` - snapshot `values` on the real runs, p = 0.10."""
    a = [sc.moves(sc.run_dir(outputs, model, "all", None, k), sc.P) for k in sc.SEEDS]
    v = [sc.moves(sc.run_dir(outputs, model, "values", None, k, SNAP), sc.P) for k in sc.SEEDS]
    return sc.shifts(a, v)


def row(name: str, model: str, cond, p: float, r: dict) -> dict:
    out = {"readout": name, "model": model, "strength": "real" if cond is None else cond, "p": p}
    out |= {k: r[k] for k in ("t", "lo", "hi", "all", "values", "absolute")}
    return out | {f"seed{k}": q for k, q in zip(sc.SEEDS, r["seeds"], strict=True)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR / "confirm")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "removal_calibration")
    ap.add_argument("--models", nargs="+", default=list(sc.MODELS), help="models to read")
    ap.add_argument("--suffix", default="", help="added to every output file name")
    args = ap.parse_args()
    sc.MODELS = tuple(args.models)
    rows, off_rows, verdicts = [], [], {}
    for name, spec in READOUTS.items():
        shares, need_quiet, pair = spec[3], spec[4], spec[5]
        primary, worth = {}, {}
        for m in sc.MODELS:
            primary[m], worth[m] = {}, {}
            for cond in CONDITIONS:
                for p in shares:
                    r = readout(args.outputs, m, cond, spec, p)
                    rows.append(row(name, m, cond, p, r))
                    if p == sc.P:
                        primary[m]["real" if cond is None else cond] = r
                if cond is not None:
                    worth[m][cond] = sc.rule_off(args.outputs, m, cond, pair)
                    key = {"readout": name, "model": m, "strength": cond}
                    off_rows.append(key | worth[m][cond])
        verdicts[name] = sc.verdict(primary, worth, need_quiet=need_quiet)
    for m in sc.MODELS:
        rows.append(row("ff_all-snap_values", m, None, sc.P, luca_pair(args.outputs, m)))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(args.out / f"readout_confirm{args.suffix}.csv", index=False)
    pd.DataFrame(off_rows).round(5).to_csv(args.out / f"readout_off{args.suffix}.csv", index=False)
    (args.out / f"readout_verdict{args.suffix}.json").write_text(
        json.dumps(verdicts, indent=2) + "\n"
    )
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
