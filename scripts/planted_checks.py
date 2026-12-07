"""Parts B and C of plan 2026-12-07 on the busy-hour planted runs, from ``measures.csv``.

    python scripts/planted_checks.py   # reads and writes results/removal_calibration/

B: M2 with whole busy hours at p = 0.35-0.50 "sees the habit" at p if, at s = 2, its interval lies
above 0 in all three models. C: Δmask (M1 on the planted test set) "tracks" the habit if its means
rise with s (1 < 1.25 < 1.5 < 2) in all three models and the interval at s = 2 lies above the value
at s = 1. The rules were committed before the runs; this script only applies them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from missingness.paths import REPO_ROOT

MODELS = ("gru", "grud", "odernn")
STRENGTHS = (1.0, 1.25, 1.5, 2.0)
HIGH_P = (0.35, 0.4, 0.45, 0.5)


def _rows(table: pd.DataFrame, measure: str) -> pd.DataFrame:
    t = table[(table["measure"] == measure) & (table["planted_rule"] == "busy_draws")]
    return t[(t["subset"] == "all") & (t["metric"] == "auroc") & (t["test_set"] == "test")]


def m2_high(table: pd.DataFrame) -> dict:
    t = _rows(table, "M2_state_vs_random_hours")
    out: dict = {"p": {}}
    for p in HIGH_P:
        cells = {}
        for m in MODELS:
            r = t[(t["model"] == m) & (t["setting"] == f"s=2.0 p={p}")]
            cells[m] = None if r.empty else r.iloc[0][["value", "lo", "hi"]].to_dict()
        sees = all(c is not None and c["lo"] > 0 for c in cells.values())
        out["p"][str(p)] = {"s2": cells, "sees": sees}
    seen = [p for p in HIGH_P if out["p"][str(p)]["sees"]]
    out["smallest_p"] = seen[0] if seen else None
    return out


def dmask(table: pd.DataFrame) -> dict:
    t = _rows(table, "M1_delta_mask")
    out: dict = {"models": {}}
    for m in MODELS:
        vals = {}
        for s in STRENGTHS:
            r = t[(t["model"] == m) & (t["setting"] == f"s={s}")]
            cols = ["value", "lo", "hi", "n_seeds"]
            vals[str(s)] = None if r.empty else r.iloc[0][cols].to_dict()
        ok = all(v is not None for v in vals.values())
        means = [vals[str(s)]["value"] for s in STRENGTHS] if ok else []
        rises = ok and all(a < b for a, b in zip(means, means[1:], strict=False))
        above = ok and vals["2.0"]["lo"] > vals["1.0"]["value"]
        out["models"][m] = {"by_strength": vals, "rises": rises, "s2_above_s1": above}
    out["tracks"] = all(v["rises"] and v["s2_above_s1"] for v in out["models"].values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    folder = REPO_ROOT / "results" / "removal_calibration"
    ap.add_argument("--measures", type=Path, default=folder / "measures.csv")
    ap.add_argument("--out", type=Path, default=folder / "planted_checks.json")
    args = ap.parse_args()
    table = pd.read_csv(args.measures)
    result = {"B_m2_high": m2_high(table), "C_dmask": dmask(table)}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
