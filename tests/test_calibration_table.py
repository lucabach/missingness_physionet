import importlib.util

import pandas as pd

from missingness import paths

spec = importlib.util.spec_from_file_location(
    "calibration_table", paths.REPO_ROOT / "scripts" / "calibration_table.py"
)
calibration_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration_table)


def test_threshold_needs_every_larger_strength_detected():
    base = {"model": "gru", "removal": "extras", "p": 0.1}
    rows = [
        base | {"strength": s, "loss_off_value": x, "detected": d}
        for s, x, d in [(1.0, 0, True), (1.1, 0.01, True), (1.25, 0.03, False), (1.5, 0.1, True)]
    ]
    t = calibration_table.thresholds(pd.DataFrame(rows)).iloc[0]
    assert t["threshold_x"] == 0.1 and t["n_detected"] == 2  # 1.1 is a lone hit, 1 the control
    rows[-1]["detected"] = False
    assert pd.isna(calibration_table.thresholds(pd.DataFrame(rows)).iloc[0]["threshold_x"])
