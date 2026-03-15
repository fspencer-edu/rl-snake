from __future__ import annotations

import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, input_dim: int = 14, hidden1: int = 128, hidden2: int = 128, output_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_dim),
        )

    def forward(self, x):
        return self.net(x)