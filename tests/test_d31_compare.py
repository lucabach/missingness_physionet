import sys

import numpy as np
import pandas as pd

from missingness import paths

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import d31_compare as dc  # noqa: E402


def test_spearman_exact_p():
    x = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    rho, p = dc.spearman(x, -x)
    assert abs(rho + 1) < 1e-9
    assert abs(p - 2 / 120) < 1e-9  # only the two perfect orderings are as extreme
    rho, p = dc.spearman(x, np.array([0.3, 0.1, 0.5, 0.2, 0.4]))
    assert -1 < rho < 1 and 0 < p <= 1


def _table(rows: dict) -> pd.DataFrame:
    """A five_models-shaped table: rows[label] = {model: (value, lo, hi)}."""
    out = [
        {"row": label, "model": m, "value": v, "lo": lo, "hi": hi}
        for label, per in rows.items()
        for m, (v, lo, hi) in per.items()
    ]
    return pd.DataFrame(out)


def test_verdict_reads_each_prediction():
    flat = {m: (0.0, -0.01, 0.01) for m in dc.MODELS}
    rows = {
        "M1 mortality": flat | {"transformer": (0.02, 0.01, 0.03), "gru": (0.01, 0.0, 0.02)},
        "M1 sepsis h1 pre-onset": flat
        | {"transformer": (0.01, 0.0, 0.02), "gru": (0.03, 0.01, 0.05)},  # fmt: skip
        "M2 mortality p0.1": flat | {"transformer": (0.01, 0.002, 0.02), "tcn": (0.02, 0, 0.03)},
        "M2 sepsis h1 p0.1": flat | {"tcn": (0.02, 0.01, 0.03)},
        "M2 sepsis h1 pre-onset p0.1": flat,
        "M4 thinning h1": flat | {"grud": (0.03, 0.01, 0.04)},
        "M4 thinning h1 pre-onset": flat | {"tcn": (0.03, 0.01, 0.04)},
    }
    for m in ("gru", "transformer", "tcn"):
        for s in dc.STRENGTHS:
            rows.setdefault(f"M3_gain values {s}", {})[m] = (0.0, -0.001, 0.001)
            rows.setdefault(f"M3_gain all {s}", {})[m] = (0.02, 0.01, 0.03)
            rows.setdefault(f"M3_loss_off all {s}", {})[m] = (0.03, 0.02, 0.04)
    v = dc.verdict(_table(rows))
    assert v["H1"]["M1 mortality"]["holds"] and not v["H1"]["holds"]  # sepsis fails
    assert v["H2"]["holds"]  # the mortality interval is above 0
    assert not v["H3"]["holds"] and v["H3"]["M4 thinning h1"]["largest"] == "grud"
    assert v["H4"]["holds"]
