"""E12 scoring script on fake prediction files: lower risk after thinning raises O/E."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e12_metrics as e12  # noqa: E402


def _frame(rng, n_pat=300, hours=30, shift=0.0):
    rows = []
    for i in range(n_pat):
        septic = i % 5 == 0
        lab = np.zeros(hours)
        if septic:
            lab[20:] = 1
        base = np.where(np.arange(hours) >= 14, 0.3, 0.02) if septic else np.full(hours, 0.03)
        score = np.clip(base * np.exp(rng.normal(0, 0.3, hours)) * np.exp(shift), 1e-4, 0.99)
        rows.append(pd.DataFrame({"patient_id": f"p{i:04d}", "hour": np.arange(hours),
                                  "label": lab, "score": score}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def test_thinned_lower_risk_raises_oe_and_lowers_sensitivity(tmp_path):
    rng = np.random.default_rng(0)
    for k in e12.SEEDS:
        run = tmp_path / f"physionet2019_gru_all_seed{k}"
        (run / "predictions").mkdir(parents=True)
        _frame(rng).to_parquet(run / "predictions" / "val.parquet")
        clean = _frame(np.random.default_rng(10 + k))
        clean.to_parquet(run / "predictions" / "test_hospital1.parquet")
        clean.to_parquet(run / "predictions" / "test_hospital2.parquet")
        for d in e12.DRAWS:
            for tag in (f"thin_chpattern_seed{d}", f"thin_seed{d}"):
                (run / "perturbed" / tag).mkdir(parents=True)
                thin = clean.copy()
                thin["score"] = clean["score"] * 0.7
                thin.to_parquet(run / "perturbed" / tag / "test_hospital1_thinned.parquet")
    metrics, changes = e12.model_rows(tmp_path, "sepsis", "gru")
    assert {r["setting"] for r in metrics} == {"hospital1", "thinned_pattern", "thinned_all",
                                               "hospital2"}  # fmt: skip
    ch = pd.DataFrame(changes).set_index(["setting", "metric"])
    oe = ch.loc[("thinned_pattern", "oe")]
    assert oe["change"] > 0 and oe["lo"] > 0
    sens = ch.loc[("thinned_pattern", "sensitivity")]
    assert sens["change"] < 0 and sens["hi"] < 0
    assert abs(ch.loc[("thinned_pattern", "auroc"), "change"]) < 1e-9  # same order
    v = e12.verdict(pd.DataFrame(changes))
    assert v["E12.1_oe_up"] == 1 and v["n_models"] == 1
