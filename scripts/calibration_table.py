"""Calibration of the removal check (L3): M2 against the size of the planted habit, per model.

    python scripts/calibration_table.py   # results/removal_calibration/{calibration,thresholds}.csv

Reads results/removal_calibration/measures.csv (rule ``busy_draws``) and, for comparison, the real
models' M2 in results/cloud_retrain_2026-11-24/measures.csv. The reading is the one fixed in the
plan (section 8) before M2 was seen: detected = the 95% interval of M2 lies above 0; the
threshold X is the smallest rule-off loss (M3 loss_off, all - values) from which every larger
strength is detected too. Primary setting: extras at p = 0.10.
"""

from __future__ import annotations

import pandas as pd

from missingness.paths import REPO_ROOT

OUT = REPO_ROOT / "results" / "removal_calibration"
REAL = REPO_ROOT / "results" / "cloud_retrain_2026-11-24" / "measures.csv"
RULES = {"M2_state_vs_random": "extras", "M2_state_vs_random_hours": "whole_hours"}


def calibration(m: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    m = m[(m["planted_rule"] == "busy_draws") & (m["metric"] == "auroc")].copy()
    m["strength"] = m["setting"].str.extract(r"s=([\d.]+)", expand=False).astype(float)
    x = m[(m["measure"] == "M3_loss_off") & (m["inputs"] == "all-values")]
    x = x.set_index(["model", "strength"])[["value", "lo", "hi"]].add_prefix("loss_off_")
    y = m[m["measure"].isin(RULES)].copy()
    y["p"] = y["setting"].str.extract(r"p=([\d.]+)", expand=False).astype(float)
    y["removal"] = y["measure"].map(RULES)
    y = y.rename(columns={"value": "m2", "lo": "m2_lo", "hi": "m2_hi"})
    keep = ["model", "strength", "removal", "p", "n_seeds", "m2", "m2_lo", "m2_hi"]
    out = y[keep].join(x, on=["model", "strength"])
    r = real[(real["task"] == "mortality") & (real["metric"] == "auroc")]
    r = r[r["measure"].isin(RULES) & (r["subset"] == "all")].copy()
    r["p"] = r["setting"].str.extract(r"p=([\d.]+)", expand=False).astype(float)
    r["removal"] = r["measure"].map(RULES)
    r = r.set_index(["model", "removal", "p"])[["value", "lo", "hi"]].add_prefix("real_m2_")
    out = out.join(r, on=["model", "removal", "p"])
    out["detected"] = out["m2_lo"] > 0
    return out.sort_values(["model", "removal", "p", "strength"]).reset_index(drop=True)


def thresholds(cal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, removal, p), g in cal[cal["strength"] > 1].groupby(["model", "removal", "p"]):
        g = g.sort_values("strength")
        x = None
        for i in range(len(g)):
            if g["detected"].iloc[i:].all():
                x = float(g["loss_off_value"].iloc[i])
                break
        rows.append(
            {"model": model, "removal": removal, "p": p, "threshold_x": x}
            | {"x_max": float(g["loss_off_value"].max()), "n_detected": int(g["detected"].sum())}
            | {"primary": removal == "extras" and p == 0.1}
        )
    return pd.DataFrame(rows)


def main() -> None:
    cal = calibration(pd.read_csv(OUT / "measures.csv"), pd.read_csv(REAL))
    cal.to_csv(OUT / "calibration.csv", index=False)
    thr = thresholds(cal)
    thr.to_csv(OUT / "thresholds.csv", index=False)
    print(thr.to_string(index=False))


if __name__ == "__main__":
    main()
