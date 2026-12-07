import sys

import numpy as np
import pandas as pd

from missingness import paths

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import sepsis_readout as sr  # noqa: E402


def _write(run, folder, name, frame):
    d = run / folder
    d.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(d / f"{name}.parquet", index=False)


def _frame(scores, n_pat=40, hours=5, seed=0):
    rng = np.random.default_rng(seed)
    pid = np.repeat([f"p{i}" for i in range(n_pat)], hours)
    hour = np.tile(np.arange(hours), n_pat)
    label = (rng.random(n_pat * hours) < 0.1).astype(int)
    return pd.DataFrame({"patient_id": pid, "hour": hour, "label": label, "score": scores})


def _runs(tmp_path, shift_all=-0.5, shift_values=0.0):
    """Fake runs of one model: thinning lowers the `all` model's logit by ``shift_all``."""
    n = 40 * 5
    base = np.full(n, 0.2)
    for variant, shift in (("ff_all", shift_all), ("ff_values", shift_values)):
        for k in sr.SEEDS:
            run = sr.run_dir(tmp_path, "gru", variant, k)
            _write(run, "predictions", sr.H1, _frame(base))
            _write(run, "predictions", sr.H2, _frame(base, seed=1))
            odds = 0.25 * np.exp(shift)
            thinned = _frame(np.full(n, odds / (1 + odds)))
            for t in sr.THIN_SEEDS:
                for ch in ("", "_chpattern", "_chvalues"):
                    _write(run, f"perturbed/thin{ch}_seed{t}", sr.H1_THIN, thinned)


def test_patient_moves_recovers_the_planted_logit_change(tmp_path):
    _runs(tmp_path)
    moves = sr.patient_moves(sr.run_dir(tmp_path, "gru", "ff_all", 0), "pattern", "all")
    assert np.allclose(moves.to_numpy(), -0.5)
    r = sr.readout(tmp_path, "gru", sr.READOUTS["S_ff"], "all")
    assert abs(r["t"] + 0.5) < 1e-9


def test_k_thin_is_the_extra_drop_of_mean_risk_of_all_over_values(tmp_path):
    _runs(tmp_path)
    k = sr.k_contrast(tmp_path, "gru", ("ff_all", "ff_values"), "thin", "all")
    odds = 0.25 * np.exp(-0.5)
    assert abs(k["value"] - (odds / (1 + odds) - 0.2)) < 1e-9
    assert k["lo"] <= k["value"] <= k["hi"]
    h2 = sr.k_contrast(tmp_path, "gru", ("ff_all", "ff_values"), "h2", "all")
    assert abs(h2["value"]) < 1e-9


def _cell(t, w=0.01):
    return {"t": t, "lo": t - w, "hi": t + w, "value": t}


def test_verdict_needs_the_same_sign_everywhere_and_a_small_values_arm():
    r = {
        "C_ff": {m: _cell(-0.1) for m in sr.MODELS},
        "V_ff": {m: _cell(-0.01) for m in sr.MODELS},
        "C_ab": {m: _cell(-0.08) for m in sr.MODELS},
    }
    k = {"K_thin": {m: _cell(-0.005, 0.002) for m in sr.MODELS}}
    assert all(sr.verdict(r, k).values())
    r["V_ff"]["grud"] = _cell(-0.06)
    assert not sr.verdict(r, k)["rule1_pattern"]
    r["C_ab"]["odernn"] = _cell(0.05)
    assert not sr.verdict(r, k)["rule2_pattern_free"]
