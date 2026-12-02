"""Unidirectional LSTM on the shared hourly input variants."""

import torch
from torch import nn

from missingness.models.inputs import build_inputs, n_features


class LSTMModel(nn.Module):
    def __init__(self, n_vars: int, n_static: int, inputs: str = "all", hidden_size: int = 64):
        super().__init__()
        self.inputs = inputs
        self.lstm = nn.LSTM(n_features(n_vars, n_static, inputs), hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, batch: dict) -> torch.Tensor:
        hidden, _ = self.lstm(build_inputs(batch, self.inputs))
        return self.head(hidden).squeeze(-1)
