from __future__ import annotations

import math

import torch
from torch import nn


def _dqn_uniform_bound(num_input_units: int) -> float:
    return math.sqrt(1.0 / float(num_input_units))


def _init_linear(layer: nn.Linear) -> None:
    bound = _dqn_uniform_bound(layer.in_features)
    nn.init.uniform_(layer.weight, -bound, bound)
    if layer.bias is not None:
        nn.init.uniform_(layer.bias, -bound, bound)


def _init_conv(layer: nn.Conv2d) -> None:
    kernel_h, kernel_w = layer.kernel_size
    bound = _dqn_uniform_bound(layer.in_channels * kernel_h * kernel_w)
    nn.init.uniform_(layer.weight, -bound, bound)
    if layer.bias is not None:
        nn.init.uniform_(layer.bias, -bound, bound)


class SharedBiasLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))

        bound = _dqn_uniform_bound(in_features)
        nn.init.uniform_(self.linear.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.bias


class AtariQNetwork(nn.Module):
    def __init__(self, num_actions: int, use_layernorm: bool = False) -> None:
        super().__init__()
        self.use_layernorm = use_layernorm

        self.conv1 = nn.Conv2d(in_channels=4, out_channels=32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = SharedBiasLinear(512, num_actions)

        _init_conv(self.conv1)
        _init_conv(self.conv2)
        _init_conv(self.conv3)
        _init_linear(self.fc1)

        if use_layernorm:
            self.ln1 = nn.LayerNorm((32, 20, 20))
            self.ln2 = nn.LayerNorm((64, 9, 9))
            self.ln3 = nn.LayerNorm((64, 7, 7))
            self.ln4 = nn.LayerNorm(512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0

        x = self.conv1(x)
        if self.use_layernorm:
            x = self.ln1(x)
        x = self.relu(x)

        x = self.conv2(x)
        if self.use_layernorm:
            x = self.ln2(x)
        x = self.relu(x)

        x = self.conv3(x)
        if self.use_layernorm:
            x = self.ln3(x)
        x = self.relu(x)

        x = self.flatten(x)
        x = self.fc1(x)
        if self.use_layernorm:
            x = self.ln4(x)
        x = self.relu(x)
        return self.fc2(x)