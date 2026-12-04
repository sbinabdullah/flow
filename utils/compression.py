# -*- coding: utf-8 -*-
"""Gradient compression, parameter vectorization, and correlation-driven aggregation.

Implements the compression and server-side personalized aggregation primitives
from FedGCC (Zhang et al., IEEE TCCN 2025):
  - Top-gamma magnitude sparsification phi(.)
  - Pairwise Pearson gradient correlation matrix rho (Eqs. 8-9)
  - Three personalized aggregation rules:
      1) k-relevant (Eq. 11)
      2) delta-threshold (Eq. 12)
      3) all-correlated / softmax-weighted (Eqs. 13-14)
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def flatten_params(model: nn.Module, trainable_only: bool = False) -> torch.Tensor:
    """Flatten model parameters into a detached 1D float32 tensor on the model's device."""
    params = [
        p.detach().reshape(-1)
        for p in model.parameters()
        if (not trainable_only) or p.requires_grad
    ]
    if not params:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(params).clone()


def load_flat_params_(model: nn.Module, flat: torch.Tensor, trainable_only: bool = False) -> None:
    """Copy a 1D parameter vector back into a model in-place."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            if trainable_only and not p.requires_grad:
                continue
            n = p.numel()
            p.copy_(flat[offset:offset + n].view_as(p).to(device=p.device, dtype=p.dtype))
            offset += n
    if offset != flat.numel():
        raise ValueError(f'Parameter count mismatch: loaded {offset}, expected {flat.numel()}')


def top_k_sparsify(vec: torch.Tensor, ratio: float) -> Tuple[torch.Tensor, int]:
    """Top-gamma magnitude sparsifier phi(g).

    Keeps the top floor(gamma * d) entries by absolute magnitude (at least 1)
    and zeros out the rest. Returns (sparse_tensor, nnz).
    """
    if ratio <= 0.0 or ratio > 1.0:
        raise ValueError(f'Compression ratio gamma must be in (0, 1], got {ratio}')
    d = vec.numel()
    if ratio >= 1.0 or d == 0:
        return vec.clone(), d

    k = max(1, min(d, int(d * ratio)))
    _, top_idx = torch.topk(vec.abs(), k, sorted=False)
    out = torch.zeros_like(vec)
    out[top_idx] = vec[top_idx]
    return out, k


def pearson_correlation_matrix(grads: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute pairwise Pearson correlation matrix rho (Eqs. 8-9).

    Args:
        grads: Tensor of shape (M, d) containing M client gradient vectors.
        eps: Numerical stabilizer when a client gradient has near-zero variance.

    Returns:
        Correlation matrix of shape (M, M) with diagonal entries equal to 1.0.
    """
    if grads.ndim != 2:
        raise ValueError(f'Expected 2D tensor (M, d), got shape {tuple(grads.shape)}')
    m = grads.shape[0]
    centered = grads - grads.mean(dim=1, keepdim=True)
    norms = torch.linalg.norm(centered, dim=1, keepdim=True)

    valid = (norms.squeeze(1) > eps)
    normalized = torch.zeros_like(centered)
    if valid.any():
        normalized[valid] = centered[valid] / norms[valid]

    corr = torch.matmul(normalized, normalized.T)
    corr = torch.clamp(corr, -1.0, 1.0)
    corr.fill_diagonal_(1.0)
    return corr


def correlation_aggregate(
    client_grads: List[torch.Tensor],
    strategy: str = 'k-relevant',
    k: int = 4,
    delta: float = 0.5,
    normalize_weights: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute personalized correlation-driven gradients and global mean (Eqs. 10-15).

    Args:
        client_grads: List of M flattened compressed gradients phi(g_t^m).
        strategy: One of {'k-relevant', 'delta-threshold', 'all-correlated', 'mean'}.
        k: Number of most correlated clients for 'k-relevant' (includes self).
        delta: Correlation threshold for 'delta-threshold'.
        normalize_weights: If True, average selected neighbors in k-relevant and
            delta-threshold so effective step size matches all-correlated and FedAvg.

    Returns:
        (global_grad, corr_matrix):
            global_grad: Aggregated gradient g_t = (1/M) * sum_m phi_tilde(g_t^m)
            corr_matrix: Pairwise Pearson correlation matrix rho of shape (M, M)
    """
    if not client_grads:
        raise ValueError('client_grads must be non-empty')

    stacked = torch.stack(client_grads, dim=0)  # (M, d)
    m = stacked.shape[0]
    corr = pearson_correlation_matrix(stacked)  # (M, M)

    if strategy == 'mean':
        return stacked.mean(dim=0), corr

    if strategy == 'k-relevant':
        k_eff = max(1, min(m, int(k)))
        _, topk_idx = torch.topk(corr, k=k_eff, dim=1, largest=True)
        weights = torch.zeros_like(corr)
        weights.scatter_(1, topk_idx, 1.0)
        if normalize_weights:
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    elif strategy == 'delta-threshold':
        weights = (corr >= delta).to(dtype=stacked.dtype)
        # Diagonal of corr is 1.0, ensure self is always included even if delta > 1
        eye = torch.eye(m, device=corr.device, dtype=stacked.dtype)
        weights = torch.maximum(weights, eye)
        if normalize_weights:
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    elif strategy == 'all-correlated':
        weights = F.softmax(corr, dim=1)
    else:
        raise ValueError(
            f"Unknown aggregation strategy '{strategy}'. "
            "Choose from {'k-relevant', 'delta-threshold', 'all-correlated', 'mean'}."
        )

    personalized = torch.matmul(weights, stacked)  # (M, d)
    global_grad = personalized.mean(dim=0)
    return global_grad, corr
