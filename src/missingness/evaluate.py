"""Re-evaluate a trained run on perturbed test sets (no retraining).

    python -m missingness.evaluate outputs/<run> --perturb random --p 0.10
    python -m missingness.evaluate outputs/<run> --perturb random state --p 0.05 0.10 0.15
    python -m missingness.evaluate outputs/<run> --perturb random_hours state_hours --p 0.2 0.25 0.3
    python -m missingness.evaluate outputs/<run> --perturb thin --seed 0 1 2   # sepsis only
    python -m missingness.evaluate outputs/<run> --perturb planted_off         # E5 runs only
    python -m missingness.evaluate outputs/<run> --perturb planted_timing_off  # busy-hour rules
    python -m missingness.evaluate outputs/<run> --perturb random state --channel pattern

``random`` and ``state`` remove the same number of values per patient (paired_removal).
``random_hours`` and ``state_hours`` do the same with whole busy hours as the state-dependent
candidates (D27); random removal is again matched per variable.
Random removal takes the same count per variable as state-dependent removal (D16).
On a planted run, removal is applied to the test sets as trained (rule on).
``thin`` thins test_hospital1 to the measurement rates of test_hospital2. ``thin_ratediff``,
``thin_comparable``, ``thin_vitals`` and ``thin_labs`` keep that thinning (same seed, same
draws) for one group of variables only (plan 2026-12-15, step 2; groups in
``perturb.thinning.THIN_GROUPS``).
``planted_off`` (runs trained with a ``planted`` rule, E5): the rule switched off, i.e. the
same share of the planted variable (or of the busy-hour units) deleted for every patient.
``planted_timing_off`` (busy-hour rules, L3): per patient, as many values of each variable as
the rule deleted, taken at random hours instead (``perturb.planted_timing_off``).

All combinations of the given perturbations, fractions and seeds are evaluated with one load
of the data and the model. Each writes outputs/<run>/perturbed/<tag>_seed<seed>.json and the
predictions next to it, in perturbed/<tag>_seed<seed>/<test set>.parquet (the paired
measures M2 and M4 are computed from these). Existing results are skipped unless --force.
The standard evaluation of every run is ``scripts/evaluate_runs.py``.

``--channel`` (channel intervention, D29 proposed; `all` runs only) feeds the model mixed
inputs: ``pattern`` keeps x from the clean test set and takes m and delta from the perturbed
one, so the model meets the new pattern without losing any value; ``values`` does the
opposite. ``mask`` and ``gaps`` (E9) take only m, or only delta, from the perturbed set, so the
pattern's effect splits into its two inputs. Tags get ``_ch<channel>``, e.g.
``state_p0.1_chpattern_seed0``. Runs trained on another view (``features: snapshot`` or
``decoded``) are evaluated in that same view.

``drop_unseen`` (E9) removes, from every test set, all values of the variables the run's
training records never contain (EtCO2 in PhysioNet 2019: hospital 1 never measures it, so its
normaliser falls back to mean 0, std 1 and hospital-2 values reach the model raw, through
weights that never trained). Tag ``drop_unseen_seed0``; the test sets keep their names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from missingness.data.preprocessing import Normalizer
from missingness.data.records import PatientRecord
from missingness.data.views import feature_kwargs
from missingness.experiment import (
    load_data,
    predict,
    score_predictions,
    with_pattern_drop,
    with_planted,
)
from missingness.models import build_model
from missingness.perturb import (
    THIN_GROUPS,
    apply_rule_off,
    check_only_removed,
    drop_variables,
    group_columns,
    measurement_rates,
    paired_removal,
    planted_timing_off,
    restrict_to,
    thin_to_rates,
    unseen_columns,
)
from missingness.utils import get_device

PLANTED_PERTURBS = ("planted_off", "planted_timing_off")
THIN_PERTURBS = ("thin", *THIN_GROUPS)
FIXED_PERTURBS = ("drop_unseen",)  # no fraction, no randomness (E9)
PERTURBS = (
    "random", "state", "random_hours", "state_hours",
    *THIN_PERTURBS, *PLANTED_PERTURBS, *FIXED_PERTURBS,
)  # fmt: skip
REMOVAL_PERTURBS = ("random", "state", "random_hours", "state_hours")
PLANTED_SUFFIX = {"planted_off": "_rule_off", "planted_timing_off": "_timing_off"}
CHANNELS = ("pattern", "values", "mask", "gaps")
CHANNEL_KEYS = {"pattern": ("m", "delta"), "mask": ("m",), "gaps": ("delta",)}


def result_tag(perturb: str, p: float | None, seed: int, channel: str | None = None) -> str:
    """File stem of one evaluation, e.g. ``state_p0.1_seed0``, ``thin_seed2`` or
    ``state_p0.1_chpattern_seed0`` (channel intervention)."""
    named = (*THIN_PERTURBS, *PLANTED_PERTURBS, *FIXED_PERTURBS)
    base = perturb if perturb in named else f"{perturb}_p{p}"
    ch = f"_ch{channel}" if channel else ""
    return f"{base}{ch}_seed{seed}"


def clean_name(perturbed_name: str) -> str:
    """Test set a perturbed set was made from (``test_hospital1_thinned`` -> ``test_hospital1``)."""
    return perturbed_name.removesuffix("_thinned")


def perturb_sets(
    cfg: dict,
    tests: dict[str, list[PatientRecord]],
    clean: dict[str, list[PatientRecord]] | None,
    perturb: str,
    p: float | None,
    seed: int,
    cache: dict | None = None,
    unseen: np.ndarray | None = None,
) -> tuple[dict[str, list[PatientRecord]], dict]:
    """Perturbed test sets for one evaluation, each checked with ``check_only_removed``.

    ``tests`` are the run's test sets as trained (planted rule on for E5 runs); ``clean`` are
    the same sets without the planted rule (only needed for ``planted_off`` and
    ``planted_timing_off``). ``cache`` keeps the paired removal of a (p, seed), so random and
    state-dependent share one computation. ``unseen``: the columns ``drop_unseen`` removes.
    """
    extra: dict = {}
    if perturb == "drop_unseen":
        if unseen is None:
            raise SystemExit("drop_unseen needs the run's training records")
        out = {}
        for name, recs in tests.items():
            out[name] = drop_variables(recs, unseen)
            check_only_removed(recs, out[name])
        extra["dropped_columns"] = [int(c) for c in unseen]
        return out, extra
    if perturb in PLANTED_PERTURBS:
        pl = cfg.get("planted")
        if not pl or clean is None:
            raise SystemExit(f"{perturb} needs a run trained with a `planted` block (E5)")
        out = {}
        for name, recs in clean.items():
            if perturb == "planted_off":
                off = apply_rule_off(pl, recs, cfg["data"].get("variables", []), seed=seed)
            else:
                off = planted_timing_off(recs, tests[name], seed=seed)
            check_only_removed(recs, off)
            out[f"{name}{PLANTED_SUFFIX[perturb]}"] = off
        return out, extra
    if perturb in THIN_PERTURBS:
        src, tgt = tests["test_hospital1"], tests["test_hospital2"]
        thinned = thin_to_rates(src, measurement_rates(tgt), seed=seed)
        if perturb != "thin":  # group thinning: the same draws, one group of variables only
            thinned = restrict_to(src, thinned, group_columns(perturb, cfg["data"]["variables"]))
        check_only_removed(src, thinned)
        return {"test_hospital1_thinned": thinned}, extra
    out = {}
    cache = {} if cache is None else cache
    whole_hours = perturb.endswith("_hours")
    for name, records in tests.items():
        key = (name, p, seed, whole_hours)
        if key not in cache:
            cache[key] = paired_removal(records, p, seed=seed, whole_hours=whole_hours)
        rand, state, achieved = cache[key]
        chosen = rand if perturb.startswith("random") else state
        check_only_removed(records, chosen)
        out[name] = chosen
        extra[f"{name}/achieved_fraction"] = achieved
    return out, extra


def evaluate_run(
    run_dir: Path,
    jobs: list[tuple[str, float | None, int]],
    force: bool = False,
    channel: str | None = None,
) -> list[Path]:
    """Evaluate one trained run under each (perturb, p, seed) in ``jobs``; return the files.

    ``channel`` (``pattern`` or ``values``): channel intervention, see the module docstring.
    """

    def tag(job: tuple) -> str:
        return result_tag(*job, channel=channel)

    todo = [j for j in jobs if force or not (run_dir / "perturbed" / f"{tag(j)}.json").exists()]
    if not todo:
        return []
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if channel is not None:
        if channel not in CHANNELS:
            raise SystemExit(f"--channel must be one of {CHANNELS}")
        if cfg["inputs"] != "all":
            raise SystemExit("--channel needs a run with inputs=all (values and pattern inputs)")
        if any(perturb in PLANTED_PERTURBS for perturb, _, _ in todo):
            raise SystemExit("--channel is not defined for the planted perturbations")
    features = feature_kwargs(cfg)
    task = cfg["data"]["task"]
    device = get_device()
    norm = Normalizer.from_dict(json.loads((run_dir / "normalizer.json").read_text()))
    model = build_model(cfg["model"], len(norm.mean), len(norm.static_mean), cfg["inputs"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
    model = with_pattern_drop(model.to(device), cfg)

    # One load. For E5 runs, ``clean`` is without the planted rule (for planted_off) and
    # ``tests`` with it, rebuilt exactly as in training.
    planted = bool(cfg.get("planted"))
    everything = load_data(cfg, apply_planted=False)
    clean = {k: v for k, v in everything.items() if k.startswith("test")}
    tests = clean
    if planted:
        tests = {k: v for k, v in with_planted(cfg, everything).items() if k.startswith("test")}

    unseen = unseen_columns(everything["train"]) if "train" in everything else None
    written, cache = [], {}
    for perturb, p, seed in todo:
        sets, results = perturb_sets(
            cfg, tests, clean if planted else None, perturb, p, seed, cache, unseen
        )
        results = {"perturb": perturb, "p": p, "seed": seed, "channel": channel} | results
        pred_dir = run_dir / "perturbed" / tag((perturb, p, seed))
        pred_dir.mkdir(parents=True, exist_ok=True)
        for name, records in sets.items():
            x_records, pattern_records, keys = records, None, ("m", "delta")
            if channel in CHANNEL_KEYS:  # clean values, perturbed pattern (or one part of it)
                x_records, pattern_records = tests[clean_name(name)], records
                keys = CHANNEL_KEYS[channel]
            elif channel == "values":  # perturbed values, clean pattern
                pattern_records = tests[clean_name(name)]
            pred = predict(
                model, x_records, norm, task, device, features=features,
                pattern_records=pattern_records, pattern_keys=keys,
            )  # fmt: skip
            pred.to_parquet(pred_dir / f"{name}.parquet", index=False)
            results[name] = score_predictions(pred, task, n_boot=cfg["eval"]["n_boot"])
        out = run_dir / "perturbed" / f"{tag((perturb, p, seed))}.json"
        out.write_text(json.dumps(results, indent=2))
        print(f"done -> {out}")
        written.append(out)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--perturb", choices=PERTURBS, nargs="+", required=True)
    ap.add_argument("--p", type=float, nargs="+", default=[0.10], help="fractions removed, D17")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--force", action="store_true", help="redo evaluations that exist")
    ap.add_argument(
        "--channel", choices=CHANNELS, help="channel intervention on an `all` run (D29)"
    )
    args = ap.parse_args()
    jobs = []
    for perturb in args.perturb:
        ps = args.p if perturb in REMOVAL_PERTURBS else [None]
        seeds = [0] if perturb in FIXED_PERTURBS else args.seed
        jobs += [(perturb, p, s) for p in ps for s in seeds]
    evaluate_run(args.run_dir, jobs, force=args.force, channel=args.channel)


if __name__ == "__main__":
    main()
