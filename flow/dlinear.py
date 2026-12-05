# -*- coding: utf-8 -*-
"""DLinear baseline (Zeng et al., AAAI 2023) for FLOW Table I comparison."""

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """Moving average block to highlight the trend of a time series."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, :1].repeat(1, pad_left)
        end = x[:, -1:].repeat(1, pad_right)
        x_pad = torch.cat([front, x, end], dim=1)
        return self.avg(x_pad.unsqueeze(1)).squeeze(1)


class DLinear(nn.Module):
    """Decomposition-Linear model: trend Linear + seasonal Linear (with per-window RevIN)."""

    def __init__(self, l_hist: int = 96, horizon: int = 24, kernel_size: int = 25, use_revin: bool = True):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size=kernel_size)
        self.linear_seasonal = nn.Linear(l_hist, horizon)
        self.linear_trend = nn.Linear(l_hist, horizon)
        self.use_revin = use_revin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            mu = x.mean(dim=1, keepdim=True)
            sigma = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
            x_in = (x - mu) / sigma
        else:
            mu, sigma = 0.0, 1.0
            x_in = x

        trend = self.moving_avg(x_in)
        seasonal = x_in - trend
        out = self.linear_seasonal(seasonal) + self.linear_trend(trend)
        return out * sigma + mu
