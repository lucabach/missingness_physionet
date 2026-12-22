"""E9 and E10 (plan 2026-12-17): mask/gaps channels, drop_unseen, invariance training, tables."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from missingness import paths, train
from missingness.config import load_config
from missingness.data.dataset import TimeSeriesDataset, collate
from missingness.data.preprocessing import Normalizer
from missingness.data.synthetic import make_synthetic
from missingness.evaluate import evaluate_run, result_tag
from missingness.models import build_model
from missingness.perturb import check_only_removed, drop_variables, unseen_columns

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import risk_checks as rc  # noqa: E402

NAN = np.nan


@pytest.fixture
def records():
    return make_synthetic(n_patients=20, seed=4, sources=("hospital1",))


def _halved(records):
    return [r.with_values(np.where(np.arange(len(r.hours))[:, None] % 2 == 0, r.values, NAN))
            for r in records]  # fmt: skip


def test_mask_and_gaps_channels_take_one_input_each(records):
    norm, thinned = Normalizer.fit(records), _halved(records)
    check_only_removed(records, thinned)
    clean = TimeSeriesDataset(records, norm, "hourly")
    other = TimeSeriesDataset(thinned, norm, "hourly")
    mask = TimeSeriesDataset(records, norm, "hourly", pattern_records=thinned, pattern_keys=("m",))
    gaps = TimeSeriesDataset(
        records, norm, "hourly", pattern_records=thinned, pattern_keys=("delta",)
    )
    for i in range(3):
        np.testing.assert_array_equal(mask[i]["x"], clean[i]["x"])
        np.testing.assert_array_equal(mask[i]["m"], other[i]["m"])
        np.testing.assert_array_equal(mask[i]["delta"], clean[i]["delta"])
        np.testing.assert_array_equal(gaps[i]["m"], clean[i]["m"])
        np.testing.assert_array_equal(gaps[i]["delta"], other[i]["delta"])


def test_paired_dataset_keeps_the_clean_pattern_and_pads_the_thinned_one(records):
    norm, thinned = Normalizer.fit(records), _halved(records)
    paired = TimeSeriesDataset(
        records, norm, "hourly", pattern_records=thinned, pattern_as_alt=True
    )
    clean = TimeSeriesDataset(records, norm, "hourly")
    other = TimeSeriesDataset(thinned, norm, "hourly")
    np.testing.assert_array_equal(paired[0]["m"], clean[0]["m"])
    np.testing.assert_array_equal(paired[0]["m_alt"], other[0]["m"])
    batch = collate([paired[i] for i in range(4)])
    assert batch["m_alt"].shape == batch["m"].shape == batch["delta_alt"].shape


def test_unseen_columns_are_dropped_from_test_records_only_by_removal(records):
    train_recs = [r.with_values(np.where(np.arange(r.values.shape[1]) == 1, NAN, r.values))
                  for r in records]  # fmt: skip
    cols = unseen_columns(train_recs)
    assert list(cols) == [1]
    dropped = drop_variables(records, cols)
    check_only_removed(records, dropped)
    assert all(np.isnan(r.values[:, 1]).all() for r in dropped)
    assert result_tag("drop_unseen", None, 0) == "drop_unseen_seed0"


def test_invariance_penalty_is_zero_for_a_values_model_and_positive_for_all(records):
    norm, thinned = Normalizer.fit(records), _halved(records)
    ds = TimeSeriesDataset(records, norm, "hourly", pattern_records=thinned, pattern_as_alt=True)
    batch = collate([ds[i] for i in range(6)])
    d, s = records[0].values.shape[1], len(records[0].static)
    torch.manual_seed(0)
    for inputs, zero in (("values", True), ("all", False)):
        model = build_model({"name": "gru", "hidden_size": 8}, d, s, inputs)
        pen = train.consistency_penalty(model, batch, model(batch)).item()
        assert (pen == 0) == zero, (inputs, pen)


def test_invariance_training_runs_tags_the_run_and_evaluates_new_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "OUTPUT_DIR", tmp_path)
    smoke = paths.CONFIG_DIR / "experiment" / "smoke.yaml"
    over = ["train.epochs=1", "eval.n_boot=20", "train.consistency.weight=1",
            "train.consistency.p_max=0.3"]  # fmt: skip
    cfg = load_config(smoke, over)
    assert train.run_name(cfg) == "synthetic_gru_all_cons-w1_seed0"
    train.train(cfg)
    run = tmp_path / "synthetic_gru_all_cons-w1_seed0"
    assert (run / "metrics.json").exists()
    with pytest.raises(SystemExit):
        train.train(load_config(smoke, [*over, "train.augment.p_max=0.3"]))
    evaluate_run(run, [("thin", None, 0)], channel="mask")
    evaluate_run(run, [("thin", None, 0)], channel="gaps")
    evaluate_run(run, [("drop_unseen", None, 0)])
    for tag in ("thin_chmask_seed0", "thin_chgaps_seed0", "drop_unseen_seed0"):
        assert (run / "perturbed" / f"{tag}.json").exists(), tag
    assert "dropped_columns" in json.loads((run / "perturbed" / "drop_unseen_seed0.json")
                                           .read_text())  # fmt: skip


def _frame(scores, labels, n_pat=40, hours=5):
    pid = np.repeat([f"p{i}" for i in range(n_pat)], hours)
    hour = np.tile(np.arange(hours), n_pat)
    return pd.DataFrame({"patient_id": pid, "hour": hour, "label": labels, "score": scores})


def test_alarm_threshold_flags_the_chosen_share_and_a_lower_risk_flags_fewer():
    rng = np.random.default_rng(0)
    n = 40 * 5
    labels = np.zeros(n, dtype=int)
    labels[np.arange(0, n, 5)[:12] + 4] = 1  # last hour positive: onset 6 h later, all kept
    scores = rng.random(n) * 0.5 + labels * 0.4
    clean = _frame(scores, labels)
    tau = rc.threshold(clean, 0.8)
    c = rc.alarm_counts(clean, tau)
    assert abs(c["hit"].sum() / c["pos"].sum() - 0.8) < 0.1
    lower = rc.alarm_counts(_frame(scores * 0.7, labels), tau)
    assert lower["hit"].sum() < c["hit"].sum()
    v, lo, hi = rc.ratio_boot((lower["hit"] - c["hit"]).to_numpy(), c["pos"].to_numpy())
    assert v < 0 and lo <= v <= hi


def test_verdict_reads_the_order_the_gaps_check_and_the_etco2_change():
    rows = []
    for seed in (0, 1, 2):
        for m, t in (("gru", -0.17), ("odernn", -0.36), ("transformer", -0.10)):
            rows.append({"readout": "C_ff", "model": m, "subset": "all", "seed": seed,
                         "t": t, "lo": t - 0.02, "hi": t + 0.02})  # fmt: skip
    seeds = pd.DataFrame(rows)
    channels = pd.DataFrame([
        {"readout": r, "model": m, "subset": "all", "t": t}
        for m, vals in (("gru", (-0.17, -0.12, -0.05)), ("odernn", (-0.36, -0.36, 0.0)),
                        ("transformer", (-0.10, -0.02, -0.08)))
        for r, t in zip(("C_ff", "Cm_ff", "Cg_ff"), vals, strict=True)
    ])  # fmt: skip
    h2 = pd.DataFrame([
        {"model": "tcn", "variant": "ff_values", "seed": 0, "h2": w, "subset": "pre_onset",
         "auroc_h2": a}
        for w, a in (("recorded", 0.56), ("drop_unseen", 0.69))
    ])  # fmt: skip
    v = rc.verdict(seeds, channels, h2)
    assert v["E9.1_order_holds_in_every_seed"] and v["E9.1_every_seed_below_zero"]
    assert v["E9.2_odernn_gaps_zero"]
    assert v["E9.2_larger_part"] == {"gru": "mask", "odernn": "mask", "transformer": "gaps"}
    assert v["E9.3_etco2_moves_auroc"] and v["E9.3_auroc_change"]["tcn ff_values"] == 0.13
    swapped = seeds.assign(t=np.where(seeds["model"] == "gru", -0.05, seeds["t"]))
    assert not rc.verdict(swapped, channels, h2)["E9.1_order_holds_in_every_seed"]


def _fake_runs(root, model="gru"):
    """Part-D style run folders with predictions: thinning lowers the `all` model's scores."""
    rng = np.random.default_rng(1)
    n_pat, hours = 60, 5
    labels = np.zeros(n_pat * hours, dtype=int)
    labels[np.arange(0, n_pat * hours, hours)[:15] + 4] = 1
    for part, shift in (("all", -0.3), ("values", 0.0)):
        for k in (0, 1, 2):
            run = root / f"physionet2019_{model}_{part}_seed{k}"
            base = rng.random(len(labels)) * 0.3 + labels * 0.4
            frames = {("predictions", "test_hospital1"): base,
                      ("predictions", "test_hospital2"): base * 0.9,
                      ("perturbed/drop_unseen_seed0", "test_hospital2"): base * 0.95}  # fmt: skip
            for t in (0, 1, 2):
                for ch in ("", "_chpattern", "_chmask", "_chgaps"):
                    frames[(f"perturbed/thin{ch}_seed{t}", "test_hospital1_thinned")] = (
                        base * np.exp(shift) + rng.random(len(labels)) * 0.01
                    )
            for (folder, name), score in frames.items():
                d = run / folder
                d.mkdir(parents=True, exist_ok=True)
                _frame(np.clip(score, 1e-4, 1 - 1e-4), labels, n_pat, hours).to_parquet(
                    d / f"{name}.parquet", index=False
                )


def test_risk_checks_script_writes_every_table_and_merges(tmp_path, monkeypatch):
    _fake_runs(tmp_path / "runs")
    out = tmp_path / "out" / "parts" / "core"
    argv = ["risk_checks.py", "--outputs", str(tmp_path / "runs"), "--models", "gru",
            "--out", str(out)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(rc, "N_BOOT", 50)
    monkeypatch.setattr(rc.sr, "N_BOOT", 50)
    rc.main()
    for name in rc.TABLES:
        assert (out / f"{name}.csv").exists(), name
    rank = pd.read_csv(out / "e9_ranking.csv")
    assert set(rank["setting"]) == {"thinned_pattern", "thinned_all"}
    seeds = pd.read_csv(out / "e9_seeds.csv")
    assert (seeds.query("readout == 'C_ff'")["t"] < 0).all()
    alarms = pd.read_csv(out / "e9_alarms.csv").set_index(["variant", "setting"])
    assert alarms.loc[("ff_all", "thinned_pattern"), "d_sens"] < 0
    monkeypatch.setattr(sys, "argv", ["risk_checks.py", "--merge", str(tmp_path / "out")])
    rc.main()
    v = json.loads((tmp_path / "out" / "e9_verdict.json").read_text())
    assert v["E9.1_every_seed_below_zero"] and "E9.3_auroc_change" in v


def test_invariance_summary_reads_weights_and_the_verdict_needs_all_three_rules(tmp_path):
    import invariance_training as it

    _fake_runs(tmp_path)
    for k in (0, 1, 2):  # a weight-10 run whose thinning moves the risk less
        src = tmp_path / f"physionet2019_gru_all_seed{k}"
        dst = it.run_dir(tmp_path, "gru", 10.0, k)
        for f in src.rglob("*.parquet"):
            frame = pd.read_parquet(f)
            if "thin" in f.parent.name:
                clean = pd.read_parquet(src / "predictions" / "test_hospital1.parquet")
                frame["score"] = clean["score"] * 0.95
            out = dst / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(out, index=False)
    it.N_BOOT = 50
    table = pd.DataFrame(it.summary_rows(tmp_path, ["gru"]))
    assert list(table["weight"]) == [0.0, 10.0]
    assert abs(table.loc[1, "c_ff"]) < 0.5 * abs(table.loc[0, "c_ff"])
    assert "auroc_h2" in table
    v = it.verdict(table)
    assert v["w=10"]["E10.1_shift_halved"] and v["works"] == (
        v["w=10"]["E10.2_little_cost"] and v["w=10"]["E10.3_gain_kept"]
    )
