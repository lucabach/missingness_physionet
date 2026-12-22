"""Train one model on one input variant and evaluate it on every test set.

    python -m missingness.train configs/experiment/sepsis_gru.yaml seed=1 inputs=pattern
For training-time thinning comparisons, set training_thinning.condition to recorded, uniform or
marginal.

Writes to outputs/<run_name>/:
    config.yaml        fully resolved config + git commit (reproduce the run from this alone)
    normalizer.json    training statistics
    model.pt           best checkpoint (by validation AUROC)
    metrics.json       AUROC/AUPRC with 95% CIs per test set
    predictions/       per-step predictions per test set (parquet)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from missingness.config import load_config, save_config
from missingness.data.preprocessing import Normalizer
from missingness.data.views import feature_kwargs, feature_tag, resolve_snapshot
from missingness.eval.metrics import auroc
from missingness.experiment import (
    load_data,
    make_loader,
    predict,
    score_predictions,
    to_device,
    with_pattern_drop,
)
from missingness.models import build_model
from missingness.observation_shift.training_thinning import fit_training_thinning
from missingness.paths import OUTPUT_DIR
from missingness.perturb import augment_removal, check_only_removed
from missingness.perturb.thinning import apply_keep_probabilities
from missingness.utils import get_device, git_commit, set_seed

# planted.rule -> run name
RULE_TAGS = {"busy_extras": "Busy", "busy_hours": "BusyHours", "busy_draws": "BusyDraws"}


def planted_tag(cfg: dict) -> str:
    """'' for a normal run; '_planted<variable or name>[-q<q1>]-s<q1/q0>' for an E5 run.

    q1 appears only when it is not 1 (D21 used q1 = 1, D24 uses q1 = 0.8), so the two designs
    never share a run folder. Busy-hour rules (L3) put ``Busy`` or ``BusyHours`` in place of
    the variable.
    """
    pl = cfg.get("planted")
    if not pl:
        return ""
    q1 = "" if pl["q1"] == 1 else f"-q{pl['q1']:.3g}"
    rule = pl.get("rule") or "variable"
    # busy-hour rules have a fixed tag; a list of variables (whole draws) needs a name
    what = RULE_TAGS.get(rule) or pl.get("name", pl["variable"])
    return f"_planted{what}{q1}-s{pl['q1'] / pl['q0']:.3g}"


def pattern_drop_tag(cfg: dict) -> str:
    """'' for a normal run; '_nopattern-<tag>' when the SOFA check hides some variables' pattern."""
    if not cfg.get("pattern_drop"):
        return ""
    return f"_nopattern-{cfg.get('pattern_drop_tag') or '-'.join(cfg['pattern_drop'])}"


def augment_tag(cfg: dict) -> str:
    """'' for a normal run; '_aug-r<p_max>' when training records lose a random share each epoch
    (``train.augment``, plan 2026-12-15, E8)."""
    aug = cfg["train"].get("augment")
    return f"_aug-r{aug['p_max']:g}" if aug else ""


def consistency_tag(cfg: dict) -> str:
    """'' for a normal run; '_cons-w<weight>' for invariance training (``train.consistency``,
    E10)."""
    cons = cfg["train"].get("consistency")
    return f"_cons-w{cons['weight']:g}" if cons else ""


def consistency_penalty(model: nn.Module, batch: dict, logits: torch.Tensor) -> torch.Tensor:
    """E10: mean squared change of the logit when only m and delta come from the thinned copy
    (``m_alt``, ``delta_alt``; values clean, as in the risk readout C_ff), over labelled steps.
    The gradient flows through both predictions."""
    alt = model({**batch, "m": batch["m_alt"], "delta": batch["delta_alt"]})
    gap = (logits - alt) ** 2
    return (gap * batch["label_mask"]).sum() / batch["label_mask"].sum()


def run_name(cfg: dict) -> str:
    """Keep upstream run names and a separate namespace for fixed training thinning."""
    custom = cfg.get("run_name")
    thinning_options = cfg.get("training_thinning")
    if custom and not thinning_options:
        return custom
    if thinning_options and (cfg["train"].get("augment") or cfg["train"].get("consistency")):
        raise ValueError(
            "training_thinning cannot be combined with train.augment (E8) "
            "or train.consistency (E10)"
        )
    base = custom or (
        f"{cfg['data'].get('tag', cfg['data']['name'])}_{cfg['model']['name']}"
        f"_{cfg['inputs']}{feature_tag(cfg)}{planted_tag(cfg)}{pattern_drop_tag(cfg)}"
    )
    if thinning_options:
        condition = thinning_options.get("condition")
        if condition not in ("recorded", "uniform", "marginal"):
            raise ValueError("training_thinning.condition must be recorded, uniform or marginal")
        base += f"_thinning-{condition}-thin{thinning_options.get('seed', 0)}"
    else:
        base += f"{augment_tag(cfg)}{consistency_tag(cfg)}"
    return f"{base}_seed{cfg['seed']}"


def train(cfg: dict) -> dict:
    tcfg = cfg["train"]
    augment = tcfg.get("augment")
    consistency = tcfg.get("consistency")
    # Training-time thinning is opt-in and restricted to the hospital-1 sepsis protocol.
    thinning_options = cfg.get("training_thinning")
    if thinning_options and (
        cfg["data"]["name"] != "physionet2019"
        or cfg["data"].get("train_source") != "hospital1"
        or cfg["data"].get("max_hour") != 59
        or cfg["model"]["name"] != "gru"
        or cfg.get("features", "forward_fill") != "forward_fill"
        or cfg.get("planted")
        or cfg.get("pattern_drop")
    ):
        raise ValueError(
            "Training thinning requires the hospital-1 sepsis GRU at hour 59 with forward fill"
        )

    # Never reuse a training-thinning run directory, even if an earlier run did not finish.
    out_dir = OUTPUT_DIR / run_name(cfg)
    if augment and consistency:
        raise SystemExit("train.augment (E8) and train.consistency (E10) are separate designs")
    out_dir.mkdir(parents=True, exist_ok=not thinning_options)

    # Initialize the model run independently of the thinning RNG. Legacy runs write an
    # initial config here; thinning comparisons wait to record the fitted policy.
    set_seed(cfg["seed"])
    device = get_device()
    task = cfg["data"]["task"]
    cfg["git_commit"] = git_commit()
    if not thinning_options:
        save_config(cfg, out_dir / "config.yaml")

    # Keep a reference to the recorded training cohort for policy fitting and normalization.
    sets = load_data(cfg)
    recorded_train = sets["train"]
    resolve_snapshot(cfg, recorded_train)  # snapshot view: widths from the training records
    if thinning_options:
        thinning_policy = fit_training_thinning(cfg, recorded_train)
        cfg["training_thinning"] = thinning_policy

        # Thin only the training inputs, before the loader rebuilds derived features.
        # The recorded arm and validation records are not perturbed.
        if thinning_policy["condition"] != "recorded":
            sets["train"] = apply_keep_probabilities(
                recorded_train,
                np.asarray(thinning_policy["train_keep_probabilities"]),
                thinning_policy["seed"],
            )
            check_only_removed(recorded_train, sets["train"])

        # Measure the realized budget on the records actually passed to the loader.
        observed_before = sum(record.n_observed for record in recorded_train)
        observed_after = sum(record.n_observed for record in sets["train"])
        thinning_policy.update(
            train_observed_before=observed_before,
            train_observed_after=observed_after,
            realized_train_removal_fraction=(observed_before - observed_after) / observed_before,
        )

    # Save the resolved settings and fit the same normalization on recorded data in every arm.
    save_config(cfg, out_dir / "config.yaml")
    features = feature_kwargs(cfg)
    norm = Normalizer.fit(recorded_train)
    (out_dir / "normalizer.json").write_text(json.dumps(norm.to_dict()))
    n_vars, n_static = len(norm.mean), len(norm.static_mean)

    # Set up the existing model, optimizer and training loader.
    model = build_model(cfg["model"], n_vars, n_static, cfg["inputs"]).to(device)
    model = with_pattern_drop(model, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    train_loader = make_loader(
        sets["train"], norm, task, tcfg["batch_size"], shuffle=True, features=features
    )

    # Keep the ordinary optimization loop and select the checkpoint on recorded validation AUROC.
    best, patience = -1.0, 0
    for epoch in range(tcfg["epochs"]):
        if augment:  # E8: a fresh random share of each training patient's values is removed
            records = augment_removal(sets["train"], augment["p_max"], [cfg["seed"], epoch])
            check_only_removed(sets["train"], records)
            train_loader = make_loader(
                records, norm, task, tcfg["batch_size"], shuffle=True, features=features
            )
        if consistency:  # E10: a fresh thinned copy whose pattern must not move the logit
            thinned = augment_removal(sets["train"], consistency["p_max"], [cfg["seed"], epoch, 10])
            check_only_removed(sets["train"], thinned)
            train_loader = make_loader(
                sets["train"], norm, task, tcfg["batch_size"], shuffle=True,
                features=features, pattern_records=thinned, pattern_as_alt=True,
            )  # fmt: skip
        model.train()
        t0, total, total_pen = time.time(), 0.0, 0.0
        for batch in train_loader:
            batch = to_device(batch, device)
            logits = model(batch)
            loss = loss_fn(logits, batch["labels"])
            loss = (loss * batch["label_mask"]).sum() / batch["label_mask"].sum()
            if consistency:
                pen = consistency_penalty(model, batch, logits)
                total_pen += pen.item()
                loss = loss + consistency["weight"] * pen
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            total += loss.item()

        val = predict(model, sets["val"], norm, task, device, features=features)
        val_auroc = auroc(val["label"], val["score"])
        pen = f"  penalty {total_pen / len(train_loader):.4f}" if consistency else ""
        print(
            f"epoch {epoch:3d}  loss {total / len(train_loader):.4f}{pen}  "
            f"val_auroc {val_auroc:.4f}  ({time.time() - t0:.0f}s)"
        )
        if val_auroc > best:
            best, patience = val_auroc, 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            patience += 1
            if patience >= tcfg["patience"]:
                break

    # Restore the validation-selected checkpoint before evaluating any test condition.
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device, weights_only=True))
    metrics = {"val_auroc": best, "epochs": epoch + 1}
    (out_dir / "predictions").mkdir(exist_ok=True)

    # Add the same frozen marginal stress mask for every training condition, without refitting.
    if thinning_options and cfg["eval"].get("test", True):
        source_test = sets["test_hospital1"]
        test_seed = thinning_policy["test_seed"]
        thinned_test = apply_keep_probabilities(
            source_test, np.asarray(thinning_policy["marginal_keep_probabilities"]), test_seed
        )
        check_only_removed(source_test, thinned_test)
        sets[f"test_hospital1_frozen_thin_seed{test_seed}"] = thinned_test

    # Keep the standard prediction and metric outputs. Validation-only runs skip test scoring.
    for name, records in sets.items():
        if not name.startswith("test") or not cfg["eval"].get("test", True):
            continue
        pred = predict(model, records, norm, task, device, features=features)
        pred.to_parquet(out_dir / "predictions" / f"{name}.parquet", index=False)
        metrics[name] = score_predictions(pred, task, n_boot=cfg["eval"]["n_boot"])

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done -> {out_dir}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment", help="path to configs/experiment/*.yaml")
    parser.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    parser.add_argument("--skip-done", action="store_true", help="skip if metrics.json exists")
    args = parser.parse_args()
    cfg = load_config(args.experiment, args.overrides)
    if args.skip_done and (OUTPUT_DIR / run_name(cfg) / "metrics.json").exists():
        print(f"skip {run_name(cfg)} (done)")
        return
    train(cfg)


if __name__ == "__main__":
    main()
