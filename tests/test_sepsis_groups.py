import sys

import numpy as np
import pandas as pd

from missingness import paths
from missingness.data.synthetic import make_synthetic
from missingness.perturb import (
    augment_removal,
    check_only_removed,
    group_columns,
    measurement_rates,
    restrict_to,
    thin_to_rates,
)

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
import sepsis_groups as sg  # noqa: E402
import sepsis_readout as sr  # noqa: E402

VARS_2019 = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3",
             "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
             "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
             "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
             "Fibrinogen", "Platelets"]  # fmt: skip


def test_group_columns_split_the_34_variables_into_two_halves():
    rd = group_columns("thin_ratediff", VARS_2019)
    comp = group_columns("thin_comparable", VARS_2019)
    vit, lab = group_columns("thin_vitals", VARS_2019), group_columns("thin_labs", VARS_2019)
    assert (len(rd), len(comp), len(vit), len(lab)) == (9, 25, 8, 26)
    assert sorted([*rd, *comp]) == list(range(34)) == sorted([*vit, *lab])


def test_the_two_groups_of_a_partition_add_up_to_the_full_thinning():
    src = make_synthetic(n_patients=30, seed=2, sources=("hospital1",))
    tgt = make_synthetic(n_patients=30, seed=3, sources=("hospital2",))
    full = thin_to_rates(src, measurement_rates(tgt) * 0.5, seed=1)
    cols = np.array([0, 2])
    a = restrict_to(src, full, cols)
    b = restrict_to(src, full, np.setdiff1d(np.arange(5), cols))
    check_only_removed(src, a)
    for o, f, x, y in zip(src, full, a, b, strict=True):
        gone = ~np.isnan(o.values) & np.isnan(f.values)
        gone_a = ~np.isnan(o.values) & np.isnan(x.values)
        gone_b = ~np.isnan(o.values) & np.isnan(y.values)
        assert not (gone_a & gone_b).any() and ((gone_a | gone_b) == gone).all()
        assert not gone_a[:, [1, 3, 4]].any()


def test_augment_removal_only_removes_is_seeded_and_changes_with_the_epoch(records):
    a = augment_removal(records, 0.3, [0, 1])
    check_only_removed(records, a)
    same = augment_removal(records, 0.3, [0, 1])
    other = augment_removal(records, 0.3, [0, 2])
    n = lambda rs: sum(int(np.isnan(r.values).sum()) for r in rs)  # noqa: E731
    assert n(a) == n(same) and n(a) != n(other)
    kept = 1 - (n(a) - n(records)) / sum(int((~np.isnan(r.values)).sum()) for r in records)
    assert 0.8 < kept < 0.95  # mean share removed is p_max / 2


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


def _thinned(shift, n):
    odds = 0.25 * np.exp(shift)
    return _frame(np.full(n, odds / (1 + odds)))


def test_group_readout_and_readings(tmp_path):
    """ratediff moves the logit by -0.4, comparable by -0.1: R1 holds for ratediff only."""
    n = 40 * 5
    moves = {"thin_ratediff": -0.4, "thin_comparable": -0.1, "thin_vitals": -0.05,
             "thin_labs": -0.45}  # fmt: skip
    for m in sr.MODELS:
        for k in sr.SEEDS:
            run = sr.run_dir(tmp_path, m, "ff_all", k)
            _write(run, "predictions", sr.H1, _frame(np.full(n, 0.2)))
            for t in sr.THIN_SEEDS:
                for g, s in moves.items():
                    _write(run, f"perturbed/{g}_chpattern_seed{t}", sr.H1_THIN, _thinned(s, n))
    cells = {(m, g, "all"): sg.group_readout(tmp_path, m, g, "all")
             for m in sr.MODELS for g in moves}  # fmt: skip
    assert abs(cells[("gru", "thin_ratediff", "all")]["t"] + 0.4) < 1e-9
    shares = {"thin_ratediff": 0.6, "thin_comparable": 0.4, "thin_vitals": 0.05, "thin_labs": 0.95}
    v = sg.readings(cells, shares)
    assert v["thin_ratediff"]["R1_mostly_this_group"]
    assert v["thin_ratediff"]["R2_more_per_removed_test"]  # 0.8 of the effect, 0.6 of removals
    assert not v["thin_comparable"]["R1_mostly_this_group"]
    assert v["thin_labs"]["R1_mostly_this_group"]  # 0.9 of the effect
    assert not v["thin_labs"]["R2_more_per_removed_test"]  # but 0.95 of the removals


def test_deciles_put_every_hour_in_a_bin_once(tmp_path):
    n = 40 * 5
    rng = np.random.default_rng(0)
    for k in sr.SEEDS:
        run = sr.run_dir(tmp_path, "gru", "ff_all", k)
        score = rng.uniform(0.01, 0.5, n)
        _write(run, "predictions", sr.H1, _frame(score))
        for t in sr.THIN_SEEDS:
            _write(run, f"perturbed/thin_seed{t}", sr.H1_THIN, _frame(score * 0.8))
    d = sg.deciles(tmp_path, "gru", "ff_all")
    by = d[d["kind"] == "by_clean_decile"]
    assert len(by) == sg.N_BINS and abs(by["n"].sum() - n) < 1e-9
    assert np.allclose(by["thin"], by["clean"] * 0.8)
    assert set(d["kind"]) == {"by_clean_decile", "reliability_clean", "reliability_thin"}


def test_training_with_augmentation_runs_and_tags_the_run(tmp_path, monkeypatch):
    from missingness import train
    from missingness.config import load_config

    monkeypatch.setattr(train, "OUTPUT_DIR", tmp_path)
    smoke = paths.CONFIG_DIR / "experiment" / "smoke.yaml"
    cfg = load_config(smoke, ["train.epochs=2", "eval.n_boot=20", "train.augment.p_max=0.3"])
    assert train.run_name(cfg) == "synthetic_gru_all_aug-r0.3_seed0"
    train.train(cfg)
    assert (tmp_path / "synthetic_gru_all_aug-r0.3_seed0" / "metrics.json").exists()


def test_augment_verdict_needs_every_model_to_halve_the_shift_at_small_cost():
    import sepsis_augment as sa

    def arm(c, auc, k):
        return ({m: {"C_ff": {"t": c}} for m in sr.MODELS}, {m: {"h1": auc} for m in sr.MODELS},
                {m: {"value": k} for m in sr.MODELS})  # fmt: skip

    none, aug = arm(-0.20, 0.758, -0.003), arm(-0.08, 0.752, -0.001)
    v = sa.verdict(*({"none": a, "aug": b} for a, b in zip(none, aug, strict=True)))
    assert v == {"E2.1_shift_shrinks": True, "E2.2_little_cost": True,
                 "E2.3_calibration": True, "reduces_the_shift": True}  # fmt: skip
    costly = arm(-0.08, 0.740, -0.001)
    v = sa.verdict(*({"none": a, "aug": b} for a, b in zip(none, costly, strict=True)))
    assert v["E2.1_shift_shrinks"] and not v["reduces_the_shift"]
    assert sr.run_dir(paths.REPO_ROOT, "gru", "aug_all", 0).name == (
        "physionet2019_gru_all_aug-r0.3_seed0"
    )


def test_ruler_verdict_places_the_real_model_at_the_first_strength_that_moves_as_much():
    import sepsis_ruler as ru

    def cell(t):
        return {"t": t, "lo": t - 0.01, "hi": t + 0.01}

    means = {1.0: -0.10, 1.1: -0.15, 1.25: -0.22, 1.5: -0.35}
    cells = {m: {s: cell(t) for s, t in means.items()} for m in sr.MODELS}
    excess = {m: {s: cell(t - means[1.0]) for s, t in means.items()} for m in sr.MODELS}
    real = {"gru": cell(-0.20), "grud": cell(-0.12), "odernn": cell(-0.50)}
    v = ru.verdict(cells, excess, real)
    assert v["R5.1_ruler_works"]
    assert v["models"]["gru"]["s_star"] == 1.25  # -0.22 + 0.01 <= -0.20
    assert v["models"]["grud"]["s_star"] == 1.1
    assert v["models"]["odernn"]["s_star"] == "beyond 1.5"
    flat = {m: {s: cell(-0.10) for s in means} for m in sr.MODELS}
    v = ru.verdict(flat, {m: {s: cell(0.0) for s in means} for m in sr.MODELS}, real)
    assert not v["R5.1_ruler_works"] and v["models"]["gru"]["s_star"] is None
