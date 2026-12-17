"""Residual temporal convolutions with exponentially increasing dilation on the hourly grid."""

import torch
from torch import nn
from torch.nn import functional as F

from missingness.models.inputs import build_inputs, n_features


class TemporalConvNet(nn.Module):
    def __init__(
        self,
        n_vars: int,
        n_static: int,
        inputs: str = "all",
        hidden_size: int = 64,
        num_layers: int = 5,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.inputs = inputs
        self.project = nn.Linear(n_features(n_vars, n_static, inputs), hidden_size)
        self.convs = nn.ModuleList(
            nn.Conv1d(hidden_size, hidden_size, kernel_size, dilation=2**i)
            for i in range(num_layers)
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, batch: dict) -> torch.Tensor:
        hidden = self.project(build_inputs(batch, self.inputs)).transpose(1, 2)
        for conv in self.convs:
            history = conv.dilation[0] * (conv.kernel_size[0] - 1)
            update = conv(F.pad(hidden, (history, 0)))
            hidden = hidden + F.relu(update)
        return self.head(hidden.transpose(1, 2)).squeeze(-1)
