import sys

import pandas as pd

from missingness import paths

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import planted_checks as pc  # noqa: E402


def _table(m2_lo=0.01, dm=(0.0, 0.02, 0.04, 0.06), dm_lo2=0.03):
    rows = []
    base = {"planted_rule": "busy_draws", "subset": "all", "metric": "auroc", "test_set": "test"}
    for m in pc.MODELS:
        for p in pc.HIGH_P:
            rows.append(base | {"measure": "M2_state_vs_random_hours", "model": m,
                                "setting": f"s=2.0 p={p}", "value": m2_lo + 0.01,
                                "lo": m2_lo, "hi": m2_lo + 0.02})  # fmt: skip
        for s, v in zip(pc.STRENGTHS, dm, strict=True):
            lo = dm_lo2 if s == 2.0 else v - 0.01
            rows.append(base | {"measure": "M1_delta_mask", "model": m, "setting": f"s={s}",
                                "value": v, "lo": lo, "hi": v + 0.01, "n_seeds": 3})  # fmt: skip
    return pd.DataFrame(rows)


def test_m2_above_zero_everywhere_sees_the_habit_at_the_lowest_rate():
    assert pc.m2_high(_table())["smallest_p"] == 0.35
    assert pc.m2_high(_table(m2_lo=-0.01))["smallest_p"] is None


def test_dmask_tracks_only_if_it_rises_and_clears_the_control():
    assert pc.dmask(_table())["tracks"]
    assert not pc.dmask(_table(dm=(0.0, 0.03, 0.02, 0.06)))["tracks"]
    assert not pc.dmask(_table(dm_lo2=-0.001))["tracks"]
