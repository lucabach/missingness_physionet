"""Causal Transformer for hourly ICU records (Vaswani et al., 2017)."""

from __future__ import annotations

import math

import torch
from torch import nn

from missingness.models.inputs import build_inputs, n_features


class CausalTransformer(nn.Module):
    def __init__(
        self,
        n_vars: int,
        n_static: int,
        inputs: str = "all",
        hidden_size: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.0,
        clock: bool = True,
    ):
        super().__init__()
        self.inputs = inputs
        self.clock = clock  # False: no hour encoding (E13 ablation), only the causal order
        self.project = nn.Linear(n_features(n_vars, n_static, inputs), hidden_size)
        frequencies = torch.exp(-math.log(10000) * torch.arange(0, hidden_size, 2) / hidden_size)
        self.register_buffer("frequencies", frequencies)
        layer = nn.TransformerEncoderLayer(
            hidden_size,
            num_heads,
            dim_feedforward=4 * hidden_size,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, batch: dict) -> torch.Tensor:
        """Add hourly position encodings and predict from the observed prefix at each step."""
        hidden = self.project(build_inputs(batch, self.inputs))
        if self.clock:
            angles = batch["hours"].unsqueeze(-1) * self.frequencies
            position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
            hidden = hidden + position[..., : hidden.size(-1)]
        # All padding is on the right, so the causal mask also hides it from every real hour.
        steps = hidden.size(1)
        future = torch.ones(steps, steps, dtype=torch.bool, device=hidden.device).triu(1)
        encoded = self.encoder(hidden, mask=future, is_causal=True)
        return self.head(encoded).squeeze(-1)
