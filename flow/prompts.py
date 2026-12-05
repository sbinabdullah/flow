# -*- coding: utf-8 -*-
"""Structured statistical prompt builder for FLOW (Section II-B)."""

from typing import List

import numpy as np
import torch


def build_structured_prompts(
    x_batch: torch.Tensor,
    dataset_name: str = 'Milano',
    traffic_type: str = 'net',
    l_hist: int = 96,
    horizon: int = 24,
) -> List[str]:
    """Construct structured prompts P = [P_data | P_task | P_stats] per sample.

    Note: The FLOW paper describes the three prompt components (Dataset Description,
    Task Description, and Input Statistical Features: min/max/median/trend/periodicity)
    without publishing the verbatim template string. This compact template keeps
    prompt length ~45-55 tokens for efficient edge/MPS fine-tuning.
    """
    arr = x_batch.detach().cpu().numpy()
    mins = arr.min(axis=1)
    maxs = arr.max(axis=1)
    meds = np.median(arr, axis=1)

    # Trend: compare recent 24h mean vs earliest 24h mean
    span = min(24, arr.shape[1] // 2)
    early_mean = arr[:, :span].mean(axis=1)
    late_mean = arr[:, -span:].mean(axis=1)
    deltas = late_mean - early_mean

    # Periodicity: lag-24h autocorrelation when window >= 48
    if arr.shape[1] >= 48:
        a = arr[:, :-24] - arr[:, :-24].mean(axis=1, keepdims=True)
        b = arr[:, 24:] - arr[:, 24:].mean(axis=1, keepdims=True)
        denom = (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)) + 1e-8
        lag24_corr = (a * b).sum(axis=1) / denom
    else:
        lag24_corr = np.zeros(arr.shape[0], dtype=np.float32)

    prompts: List[str] = []
    for i in range(arr.shape[0]):
        trend_dir = 'upward' if deltas[i] >= 0 else 'downward'
        period_str = 'strong 24h' if lag24_corr[i] >= 0.35 else 'weak 24h'
        prompt = (
            f'[DATA] Region: {dataset_name}; Traffic: {traffic_type}; Hourly cellular volume. '
            f'[TASK] Predict next {horizon}h from past {l_hist}h. '
            f'[STATS] min={mins[i]:.2f}, max={maxs[i]:.2f}, median={meds[i]:.2f}, '
            f'trend={trend_dir} ({deltas[i]:+.2f}), periodicity={period_str} ({lag24_corr[i]:.2f}).'
        )
        prompts.append(prompt)
    return prompts
