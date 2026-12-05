# -*- coding: utf-8 -*-
"""Data loading and chronological sliding-window splits for FLOW."""

import os
import random
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd


def load_flow_dataset(
    file_name: str = 'milano.h5',
    traffic_type: str = 'net',
    num_bs: int = 50,
    l_hist: int = 96,
    horizon: int = 24,
    test_days: int = 7,
    data_frac: float = 1.0,
    seed: int = 1,
    dataset_dir: str = 'dataset',
) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], Dict[int, Tuple[np.ndarray, np.ndarray]], List[int]]:
    """Load hourly Milano/Trento HDF5 data and build per-BS (X, Y) splits for FLOW.

    Matches Section III-A of the FLOW paper:
      - Randomly sample 50 base stations (seeded)
      - Chronological split: last 7 days (168 hours) held out as test set
      - Historical lookback L_hist = 96 hours, forecast horizon F = 24 hours
      - Standardize per base station using training period mean/std only
      - Optional few-shot training fraction (e.g. data_frac = 0.05 or 0.10)
    """
    path = os.path.join(os.getcwd(), dataset_dir, file_name)
    with h5py.File(path, 'r') as f:
        idx = f['idx'][()]
        cell = f['cell'][()]
        raw_data = f[traffic_type][()][:, cell - 1]

    df = pd.DataFrame(raw_data, index=pd.to_datetime(idx.ravel(), unit='s'), columns=cell)
    df.fillna(0, inplace=True)

    rng = random.Random(seed)
    selected_cells = sorted(rng.sample(list(cell), min(num_bs, len(cell))))
    df_cells = df[selected_cells]

    test_hours = test_days * 24
    train_cut = len(df_cells) - test_hours

    train_slice = df_cells.iloc[:train_cut]
    mean = train_slice.mean()
    std = train_slice.std().replace(0, 1.0)
    norm_df = (df_cells - mean) / std

    train_by_cell: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    test_by_cell: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for col in selected_cells:
        series = norm_df[col].values.astype(np.float32)

        # Training windows: both input and target lie strictly inside [0, train_cut)
        x_tr, y_tr = [], []
        for t in range(l_hist, train_cut - horizon + 1):
            x_tr.append(series[t - l_hist:t])
            y_tr.append(series[t:t + horizon])

        x_tr_arr = np.asarray(x_tr, dtype=np.float32)
        y_tr_arr = np.asarray(y_tr, dtype=np.float32)

        if 0.0 < data_frac < 1.0:
            n_keep = max(1, int(len(x_tr_arr) * data_frac))
            # Keep the most recent fraction before the test week (chronological few-shot)
            x_tr_arr = x_tr_arr[-n_keep:]
            y_tr_arr = y_tr_arr[-n_keep:]

        # Test windows: target lies inside [train_cut, len(series))
        x_te, y_te = [], []
        for t in range(train_cut, len(series) - horizon + 1):
            x_te.append(series[t - l_hist:t])
            y_te.append(series[t:t + horizon])

        train_by_cell[int(col)] = (x_tr_arr, y_tr_arr)
        test_by_cell[int(col)] = (
            np.asarray(x_te, dtype=np.float32),
            np.asarray(y_te, dtype=np.float32),
        )

    return train_by_cell, test_by_cell, [int(c) for c in selected_cells]
