"""The weighted AUROC of the E12 addendum equals sklearn's AUROC on the expanded rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e12_auroc_ci import weighted_auroc  # noqa: E402


def test_weighted_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.round(rng.random(200), 1)  # many ties
    w = rng.integers(0, 3, size=(4, 200)).astype(float)
    got = weighted_auroc(y, p, w)
    for b in range(4):
        idx = np.repeat(np.arange(200), w[b].astype(int))
        assert np.isclose(got[b], roc_auc_score(y[idx], p[idx]))
    assert np.isclose(weighted_auroc(y, p, np.ones((1, 200)))[0], roc_auc_score(y, p))
