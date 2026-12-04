# -*- coding: utf-8 -*-
"""Unified evaluation metrics, communication byte accounting, and JSON run logging."""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn import metrics

BYTES_PER_MB = 1024 * 1024


def model_num_params(model, trainable_only: bool = False) -> int:
    """Count total (or trainable-only) scalar parameters in a PyTorch model."""
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def model_size_bytes(model, trainable_only: bool = False, bytes_per_param: int = 4) -> int:
    """Return dense parameter payload size in bytes (default float32 = 4 bytes)."""
    return model_num_params(model, trainable_only=trainable_only) * bytes_per_param


@dataclass
class CommTracker:
    """Tracks client-server communication volume in bytes and megabytes (MiB)."""

    uplink_bytes: int = 0
    downlink_bytes: int = 0
    aux_bytes: int = 0
    round_history: List[Dict[str, float]] = field(default_factory=list)

    def record_dense_upload(
        self,
        num_params: int,
        num_clients: int = 1,
        bytes_per_param: int = 4,
    ) -> None:
        self.uplink_bytes += int(num_params) * int(num_clients) * int(bytes_per_param)

    def record_sparse_upload(
        self,
        nnz: Union[int, Iterable[int]],
        value_bytes: int = 4,
        index_bytes: int = 4,
    ) -> None:
        """Record top-k sparse gradient uploads (value + index per non-zero entry)."""
        if isinstance(nnz, (int, np.integer)):
            total_nnz = int(nnz)
        else:
            total_nnz = sum(int(x) for x in nnz)
        self.uplink_bytes += total_nnz * (int(value_bytes) + int(index_bytes))

    def record_downlink(
        self,
        num_params: int,
        num_clients: int = 1,
        bytes_per_param: int = 4,
    ) -> None:
        self.downlink_bytes += int(num_params) * int(num_clients) * int(bytes_per_param)

    def record_aux(self, num_bytes: int) -> None:
        """Record auxiliary transfers (e.g., FedDA warm-up augmentation data)."""
        self.aux_bytes += int(num_bytes)

    @property
    def total_bytes(self) -> int:
        return self.uplink_bytes + self.downlink_bytes + self.aux_bytes

    @property
    def uplink_plus_aux_bytes(self) -> int:
        return self.uplink_bytes + self.aux_bytes

    def snapshot(self) -> Dict[str, float]:
        return {
            'uplink_mb': self.uplink_bytes / BYTES_PER_MB,
            'downlink_mb': self.downlink_bytes / BYTES_PER_MB,
            'aux_mb': self.aux_bytes / BYTES_PER_MB,
            'uplink_plus_aux_mb': self.uplink_plus_aux_bytes / BYTES_PER_MB,
            'total_mb': self.total_bytes / BYTES_PER_MB,
        }

    def end_round(self) -> Dict[str, float]:
        snap = self.snapshot()
        self.round_history.append(snap)
        return snap

    def summary(self) -> Dict[str, Union[int, float]]:
        snap = self.snapshot()
        return {
            'uplink_bytes': self.uplink_bytes,
            'downlink_bytes': self.downlink_bytes,
            'aux_bytes': self.aux_bytes,
            'total_bytes': self.total_bytes,
            **snap,
        }


def evaluate_predictions(
    pred: Union[Dict[Any, np.ndarray], pd.DataFrame, np.ndarray],
    truth: Union[Dict[Any, np.ndarray], pd.DataFrame, np.ndarray],
    nrmse: Optional[float] = None,
) -> Dict[str, float]:
    """Compute MSE, RMSE, MAE, R2, and mean per-cell NRMSE."""
    if isinstance(pred, dict) and isinstance(truth, dict):
        if nrmse is None:
            per_cell = []
            for key in pred.keys():
                y_t = np.asarray(truth[key]).ravel()
                y_p = np.asarray(pred[key]).ravel()
                denom = float(np.max(y_t) - np.min(y_t))
                if denom > 0:
                    per_cell.append(float(np.sqrt(metrics.mean_squared_error(y_t, y_p))) / denom)
            nrmse = float(np.mean(per_cell)) if per_cell else 0.0
        y_pred = pd.DataFrame.from_dict(pred).values.ravel()
        y_true = pd.DataFrame.from_dict(truth).values.ravel()
    elif isinstance(pred, pd.DataFrame) and isinstance(truth, pd.DataFrame):
        y_pred = pred.values.ravel()
        y_true = truth.values.ravel()
        if nrmse is None:
            denom = float(np.max(y_true) - np.min(y_true))
            nrmse = float(np.sqrt(metrics.mean_squared_error(y_true, y_pred))) / denom if denom > 0 else 0.0
    else:
        y_pred = np.asarray(pred).ravel()
        y_true = np.asarray(truth).ravel()
        if nrmse is None:
            denom = float(np.max(y_true) - np.min(y_true))
            nrmse = float(np.sqrt(metrics.mean_squared_error(y_true, y_pred))) / denom if denom > 0 else 0.0

    mse = float(metrics.mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(metrics.mean_absolute_error(y_true, y_pred))
    r2 = float(metrics.r2_score(y_true, y_pred))

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'nrmse': float(nrmse),
        'r2': r2,
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def save_run_result(
    path: str,
    algorithm: str,
    args: Any,
    device: str,
    metrics_dict: Dict[str, float],
    comm_summary: Dict[str, Union[int, float]],
    history: Optional[Dict[str, Any]] = None,
    runtime_sec: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Persist structured experiment results as formatted JSON."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    config = vars(args) if hasattr(args, '__dict__') else dict(args)
    payload: Dict[str, Any] = {
        'algorithm': algorithm,
        'device': device,
        'runtime_sec': None if runtime_sec is None else round(float(runtime_sec), 3),
        'config': _json_safe(config),
        'metrics': _json_safe(metrics_dict),
        'comm': _json_safe(comm_summary),
        'history': _json_safe(history or {}),
    }
    if extra:
        payload['extra'] = _json_safe(extra)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    return path
