"""Interface checks every registered model must pass (CLAUDE.md, invariant 5).

For each model and input variant: one logit per hour, shape (B, T), and causality: the logit
at hour t does not change when the record is changed after hour t. The variant must also
matter: `values` must not react to a change of the mask alone, `pattern` must not react to a
change of the values alone.
"""

from __future__ import annotations

import pytest
import torch

from missingness.data.dataset import TimeSeriesDataset, collate
from missingness.data.preprocessing import Normalizer
from missingness.data.synthetic import make_synthetic
from missingness.models import MODELS, build_model
from missingness.models.inputs import INPUT_VARIANTS

T_CUT = 6


def _cfg(name: str) -> dict:
    import yaml

    from missingness.paths import CONFIG_DIR

    return yaml.safe_load((CONFIG_DIR / "model" / f"{name}.yaml").read_text())


def _batch(records):
    ds = TimeSeriesDataset(records, Normalizer.fit(records), task="hourly")
    return collate([ds[i] for i in range(len(ds))])


def _cases():
    for name in sorted(MODELS):
        for inputs in INPUT_VARIANTS:
            yield pytest.param(name, inputs, id=f"{name}-{inputs}")


@pytest.mark.parametrize(("name", "inputs"), list(_cases()))
def test_model_shape_and_causality(name, inputs):
    torch.manual_seed(0)
    records = make_synthetic(n_patients=6, n_vars=4, n_static=2, seed=3)
    batch = _batch(records)
    model = build_model(_cfg(name), n_vars=4, n_static=2, inputs=inputs).eval()
    with torch.no_grad():
        out = model(batch)
    B, T = batch["x"].shape[:2]
    assert out.shape == (B, T)
    assert torch.isfinite(out).all()

    later = {k: v.clone() for k, v in batch.items() if torch.is_tensor(v)}
    later["patient_id"] = batch["patient_id"]
    later["x"][:, T_CUT + 1 :] += 3.0
    later["m"][:, T_CUT + 1 :] = 1.0 - later["m"][:, T_CUT + 1 :]
    later["delta"][:, T_CUT + 1 :] += 2.0
    with torch.no_grad():
        out_later = model(later)
    assert torch.allclose(out[:, : T_CUT + 1], out_later[:, : T_CUT + 1], atol=1e-5), (
        "the logit at hour t must only use the record up to hour t"
    )


@pytest.mark.parametrize(("name", "inputs"), list(_cases()))
def test_model_ignores_what_its_variant_hides(name, inputs):
    if inputs == "all":
        pytest.skip("`all` sees everything")
    torch.manual_seed(0)
    records = make_synthetic(n_patients=6, n_vars=4, n_static=2, seed=4)
    batch = _batch(records)
    model = build_model(_cfg(name), n_vars=4, n_static=2, inputs=inputs).eval()
    changed = dict(batch)
    if inputs == "values":  # mask and gaps hidden
        changed["m"] = 1.0 - batch["m"]
        changed["delta"] = batch["delta"] + 5.0
    else:  # pattern: values and static covariates hidden
        changed["x"] = batch["x"] + 3.0
        changed["static"] = batch["static"] + 3.0
    with torch.no_grad():
        assert torch.allclose(model(batch), model(changed), atol=1e-5)


@pytest.mark.parametrize("name", ["grud", "odernn"])
def test_time_dynamics_receive_training_gradients(name):
    """A plain GRU could pass the shape and causality checks without learning any decay/drift."""
    torch.manual_seed(4)
    batch = _batch(make_synthetic(n_patients=4, n_vars=4, n_static=2, seed=5))
    model = build_model(_cfg(name), n_vars=4, n_static=2, inputs="all")
    model(batch)[batch["label_mask"]].sum().backward()
    params = (
        [model.hidden_decay.weight, model.input_scale]
        if name == "grud"
        else list(model.drift.parameters())
    )
    for param in params:
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


@pytest.mark.parametrize("name", sorted(MODELS))
def test_pattern_drop_hides_the_pattern_of_the_named_variables_only(name):
    """SOFA check: with pattern_drop, the mask and gaps of the named variables no longer matter;
    those of the other variables still do."""
    from missingness.experiment import with_pattern_drop

    torch.manual_seed(0)
    records = make_synthetic(n_patients=8, task="hourly", seed=0)
    batch = _batch(records)
    n_vars, n_static = batch["x"].shape[-1], batch["static"].shape[-1]
    cfg = {"pattern_drop": ["v0"], "data": {"variables": [f"v{d}" for d in range(n_vars)]}}
    model = with_pattern_drop(build_model(_cfg(name), n_vars, n_static, "all"), cfg).eval()

    def changed(d: int) -> bool:
        other = dict(batch)
        other["m"], other["delta"] = batch["m"].clone(), batch["delta"].clone()
        other["m"][..., d] = 1 - other["m"][..., d]
        other["delta"][..., d] = other["delta"][..., d] + 3.0
        with torch.no_grad():
            return not torch.allclose(model(batch), model(other))

    assert not changed(0)
    assert changed(1)


def test_transformer_training_logits_match_truncated_prefix():
    """Exercise causal attention in training mode too, including its backward pass."""
    torch.manual_seed(3)
    batch = _batch(make_synthetic(n_patients=4, n_vars=4, n_static=2, seed=5))
    model = build_model(_cfg("transformer"), n_vars=4, n_static=2, inputs="all")
    prefix = dict(batch)
    for key in ("x", "m", "delta", "hours"):
        prefix[key] = batch[key][:, :T_CUT]
    logits = model(batch)
    torch.testing.assert_close(logits[:, :T_CUT], model(prefix))
    logits[batch["label_mask"]].sum().backward()
    grad = model.encoder.layers[0].self_attn.in_proj_weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize(("name", "clock"), [("transformer", False), ("gru", True)])
def test_clock_ablation(name, clock):
    """E13: the Transformer without its hour encoding and the GRU with the hour as an input stay
    causal, and the clock flag decides whether shifting the hours changes the output."""
    torch.manual_seed(0)
    batch = _batch(make_synthetic(n_patients=4, n_vars=3, n_static=2, seed=1))
    model = build_model(_cfg(name) | {"clock": clock}, n_vars=3, n_static=2, inputs="all").eval()
    shifted = dict(batch, hours=batch["hours"] + 5.0)
    later = dict(batch, x=batch["x"].clone())
    later["x"][:, T_CUT + 1 :] += 3.0
    with torch.no_grad():
        out, out_shift, out_later = model(batch), model(shifted), model(later)
    assert out.shape == batch["x"].shape[:2]
    assert torch.allclose(out[:, : T_CUT + 1], out_later[:, : T_CUT + 1], atol=1e-5)
    assert torch.allclose(out, out_shift, atol=1e-6) != (name == "gru")
