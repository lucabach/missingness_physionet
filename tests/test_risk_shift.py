import sys

import numpy as np
import pandas as pd

from missingness import paths

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import risk_shift  # noqa: E402


def _frames(n=50):
    rng = np.random.default_rng(0)
    ids = [f"p{i}" for i in range(n)]
    clean = pd.DataFrame({"patient_id": ids, "score": rng.uniform(0.1, 0.9, n)})
    lg = risk_shift.logit(clean["score"])
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    state = clean.assign(score=sig(lg - 0.5))  # state removal lowers every risk by 0.5
    random = clean.assign(score=sig(lg - 0.1))
    return clean, random, state


def test_signed_shift_recovers_a_shift_that_auroc_cannot_see():
    t = risk_shift.patient_terms(*_frames())
    assert np.allclose(t["signed"], 0.4, atol=1e-6)  # random is 0.4 above state for everyone
    assert np.allclose(t["absolute"], 0.4, atol=1e-6)  # |−0.5| − |−0.1|


def test_mean_boot_interval_contains_the_mean_and_shrinks_to_a_constant():
    v, lo, hi = risk_shift.mean_boot(np.full(40, 0.4))
    assert v == lo == hi == 0.4
    x = np.random.default_rng(1).normal(0, 1, 400)
    v, lo, hi = risk_shift.mean_boot(x)
    assert lo < v < hi


def test_summary_needs_every_larger_strength():
    base = {"model": "gru", "rule": "busy_draws", "removal": "extras", "p": 0.1}
    base |= {"readout": "signed", "inputs": "all-values"}
    shift = pd.DataFrame(
        [
            base | {"strength": s, "excess_lo": lo}
            for s, lo in [(1.1, 0.1), (1.25, -0.1), (1.5, 0.1), (2.0, 0.1)]
        ]
    )
    idx = pd.MultiIndex.from_product([["gru"], [1.1, 1.25, 1.5, 2.0]], names=["model", "strength"])
    ax = pd.DataFrame({"x": [0.01, 0.03, 0.1, 0.2]}, index=idx)
    assert risk_shift.summary(shift, ax)["threshold_x"].iloc[0] == 0.1  # 1.5, as 1.25 fails
