# -*- coding: utf-8 -*-
"""Modal Alignment Layer for FLOW (Section II-B).

Converts raw time-series windows X in R^{B x L_hist} into LLM-compatible
temporal token embeddings E_ts in R^{B x P_n x d_llm}:
  1. Per-window Z-score normalization (returns mu, sigma for output denorm)
  2. Overlapping sliding-window patching with boundary replication
  3. Multi-channel 1D convolution across adjacent patches
  4. Linear projection to LLM hidden dimension d_llm
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_num_patches(l_hist: int, patch_len: int, stride: int) -> Tuple[int, int]:
    """Return (num_patches, right_pad) with boundary replication when needed."""
    if patch_len <= 0 or stride <= 0:
        raise ValueError(f'patch_len and stride must be positive, got {patch_len}, {stride}')
    if l_hist <= patch_len:
        return 1, patch_len - l_hist
    rem = (l_hist - patch_len) % stride
    right_pad = 0 if rem == 0 else (stride - rem)
    num_patches = ((l_hist + right_pad - patch_len) // stride) + 1
    return num_patches, right_pad


class ModalAlignmentLayer(nn.Module):
    """Per-window normalization -> overlapping patches -> Conv1d -> Linear(d_model, d_llm)."""

    def __init__(
        self,
        l_hist: int = 96,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        d_llm: int = 768,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.l_hist = l_hist
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.d_llm = d_llm
        self.num_patches, self.right_pad = compute_num_patches(l_hist, patch_len, stride)

        pad = kernel_size // 2
        self.conv = nn.Conv1d(
            in_channels=patch_len,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=pad,
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_llm)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Tensor of shape (B, L_hist).

        Returns:
            e_ts: (B, P_n, d_llm)
            mu: (B, 1) per-window mean
            sigma: (B, 1) per-window std (clamped >= 1e-5)
        """
        if x.ndim != 2:
            raise ValueError(f'Expected 2D tensor (B, L_hist), got {tuple(x.shape)}')

        mu = x.mean(dim=1, keepdim=True)
        sigma = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        x_norm = (x - mu) / sigma

        if self.right_pad > 0:
            # Boundary replication padding (Section II-B)
            x_padded = F.pad(x_norm.unsqueeze(1), (0, self.right_pad), mode='replicate').squeeze(1)
        else:
            x_padded = x_norm

        # (B, P_n, L_patch)
        x_patch = x_padded.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # Treat each patch's L_patch values as channels and convolve across P_n patches
        h = self.conv(x_patch.transpose(1, 2)).transpose(1, 2)  # (B, P_n, d_model)
        h = self.dropout(self.act(h))
        e_ts = self.proj(h)  # (B, P_n, d_llm)
        return e_ts, mu, sigma
