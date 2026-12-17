import sys

import numpy as np
import pandas as pd

from missingness import paths

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import shift_confirm as sc  # noqa: E402


def _cell(t, spread=0.005, n=400, seed=0):
    """Moves of three run pairs whose T is about ``t`` (seeds differ by ``spread``)."""
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(n)]
    noise = rng.normal(0, 0.1, n)
    a = [pd.Series(t + k * spread + noise, index=ids) for k in (-1, 0, 1)]
    return sc.shifts(a, [pd.Series(np.zeros(n), index=ids)] * 3)


def _models(real=-0.02, t125=-0.3, control=0.0, t110=-0.1):
    c = {1.0: _cell(control), 1.1: _cell(t110), 1.25: _cell(t125), "real": _cell(real)}
    return {m: c for m in sc.MODELS}


WORTH = {m: {s: {"value": 0.01, "lo": 0.0, "hi": 0.02} for s in sc.STRENGTHS} for m in sc.MODELS}


def test_a_clear_habit_confirms_and_bounds_a_quiet_real_model():
    v = sc.verdict(_models(), WORTH)
    assert v["confirmed"]
    assert all(x["s_star"] == 1.1 for x in v["models"].values())


def test_one_model_without_detection_drops_the_lead_and_every_sentence():
    t = _models()
    t["odernn"] = t["odernn"] | {1.25: _cell(0.0)}
    v = sc.verdict(t, WORTH)
    assert not v["confirmed"]
    assert all(x["s_star"] is None for x in v["models"].values())


def test_a_loud_control_is_not_confirmed():
    assert not sc.verdict(_models(control=0.2, t125=-0.3), WORTH)["confirmed"]


def test_overlapping_seeds_are_not_detected_even_if_the_interval_excludes_zero():
    d = sc.detected(_cell(-0.03, spread=0.05), _cell(0.0, spread=0.05))
    assert d["hi"] < 0 and not d["seeds_separate"] and not d["detected"]


def test_a_real_model_that_moves_as_much_as_the_weak_habit_gets_the_stronger_bound():
    v = sc.verdict(_models(real=-0.1), WORTH)["models"]["gru"]
    assert v["s_star"] == 1.25
    assert sc.verdict(_models(real=-0.5), WORTH)["models"]["gru"]["s_star"] is None


def test_smallest_is_zero_when_the_signs_differ():
    assert sc.smallest({"lo": -0.01, "hi": 0.02, "seeds": [0.01]}) == 0.0


def test_a_readout_without_reference_passes_with_a_loud_control_when_rule_2_is_dropped():
    t = _models(control=-0.2, t125=-0.6, t110=-0.4)
    assert not sc.verdict(t, WORTH)["confirmed"]
    assert sc.verdict(t, WORTH, need_quiet=False)["confirmed"]


def test_run_dir_names_the_view_before_the_planted_rule():
    d = sc.run_dir(paths.REPO_ROOT, "gru", "all", 1.1, 3, "_snapshot-addback")
    assert d.name == "physionet2012_gru_all_snapshot-addback_plantedBusyDraws-q0.8-s1.1_seed3"
