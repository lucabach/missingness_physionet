"""Put the numbers of results/removal_calibration/*.csv into its report.html (Swiss-style page).

python scripts/calibration_table.py && python scripts/calibration_report.py
"""

from __future__ import annotations

import json
import re

import pandas as pd

from missingness.paths import REPO_ROOT

OUT = REPO_ROOT / "results" / "removal_calibration"
CAL = {"model": "model", "removal": "removal", "p": "p", "strength": "s", "m2": "m2"} | {
    "m2_lo": "lo", "m2_hi": "hi", "loss_off_value": "x", "loss_off_lo": "xlo",
    "loss_off_hi": "xhi", "real_m2_value": "r", "real_m2_lo": "rlo", "real_m2_hi": "rhi",
}  # fmt: skip


def main() -> None:
    cal = pd.read_csv(OUT / "calibration.csv")[list(CAL)].rename(columns=CAL).round(4)
    overlap = pd.read_csv(OUT / "arm_overlap.csv").rename(
        columns={"state_in_busy_hours": "state", "random_in_busy_hours": "random"}
    )
    trace = pd.read_csv(OUT / "planted_trace.csv").rename(
        columns={"strength": "s", "trace_auroc": "trace", "habit_auroc": "habit"}
    )
    runs = pd.read_csv(OUT / "runs.csv")
    runs = runs[(runs["planted_rule"] == "busy_draws") & (runs["inputs"] == "all")]
    runs = runs[(runs["metric"] == "auroc") & (runs["planted_strength"].round(2) == 2)]
    names = {"none": "on", "planted_off_seed0": "off", "state_p0.1_seed0": "state"}
    names["random_p0.1_seed0"] = "rand"
    arms = runs[runs["perturb"].isin(names)].groupby(["model", "perturb"])["value"].mean()
    table = arms.unstack().rename(columns=names).round(4)
    shift = pd.read_csv(OUT / "shift.csv")
    shift = shift[(shift["removal"] == "extras") & (shift["p"] == 0.1)]
    shift = shift[shift["readout"].isin(["state_shift", "random_shift"])]
    shift = shift[shift["inputs"].isin(["all", "values"]) & (shift["rule"] != "HR")]
    shift = shift.assign(arm=shift["readout"].str.removesuffix("_shift"))
    shift = shift.rename(columns={"strength": "s", "inputs": "i", "r_lo": "lo", "r_hi": "hi"})
    shift = shift[["model", "rule", "s", "i", "arm", "r", "lo", "hi"]].round(4)
    draws = pd.read_csv(OUT / "draw_counts.csv")[["condition", "auroc_of_draw_count"]]
    draws.columns = ["c", "a"]
    conf = pd.read_csv(OUT / "confirm.csv", dtype={"strength": str})
    conf = conf[conf["p"] == 0.1].assign(strength=lambda d: d["strength"].str.removesuffix(".0"))
    conf = conf[["model", "strength", "t", "lo", "hi", "seed3", "seed4", "seed5"]].round(4)
    verdict = json.loads((OUT / "confirm_verdict.json").read_text())
    data = {
        "confirm": conf.to_dict("records"),
        "verdict": verdict,
        "cal": cal.to_dict("records"),
        "shift": shift.to_dict("records"),
        "draws": draws.to_dict("records"),
        "overlap": overlap.to_dict("records"),
        "trace": trace.to_dict("records"),
        "arms": table.to_dict("index"),
    }
    page = OUT / "report.html"
    body = re.sub(
        r"/\*DATA\*/.*?/\*END\*/",
        lambda _: f"/*DATA*/{json.dumps(data)}/*END*/",
        page.read_text(),
        count=1,
        flags=re.DOTALL,
    )
    page.write_text(body)


if __name__ == "__main__":
    main()
