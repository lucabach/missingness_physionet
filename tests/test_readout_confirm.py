import sys

import numpy as np
import pandas as pd

from missingness import paths
from missingness.config import load_config
from missingness.data.views import feature_kwargs, resolve_snapshot
from missingness.train import run_name

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import readout_confirm as rc  # noqa: E402


def test_zeros_like_keeps_the_patients():
    s = [pd.Series([0.3, -0.1], index=["a", "b"])]
    z = rc.zeros_like(s)
    assert z[0].index.equals(s[0].index) and (z[0] == 0).all()


def test_fixed_snapshot_widths_from_the_command_line_skip_the_coverage_rule():
    experiment = paths.REPO_ROOT / "configs" / "experiment" / "mortality_gru.yaml"
    over = ["features=snapshot", "data.snapshot.pattern=hourly", "data.snapshot.tag=addback"]
    names = load_config(experiment, over)["data"]["variables"]
    widths = ", ".join(f"{v}: {4 if v == 'HR' else 0}" for v in names)
    cfg = load_config(experiment, [*over, f"data.snapshot.widths={{{widths}}}"])
    assert resolve_snapshot(cfg, train_records=[]) is cfg  # widths given: nothing recomputed
    kw = feature_kwargs(cfg)
    assert np.count_nonzero(kw["snapshot_widths"]) == 1 and kw["snapshot_pattern"] == "hourly"
    assert run_name(cfg) == "physionet2012_gru_all_snapshot-addback_seed0"
