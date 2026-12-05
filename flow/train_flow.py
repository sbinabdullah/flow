#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Federated training and evaluation script for FLOW (GPT-2 / BERT + LoRA) and DLinear.

Supports:
  - Standard FLOW federated gradient averaging (Section II-C, Eqs. 6-7)
  - Optional FedGCC gradient compression + error feedback + correlation aggregation
    on FLOW's trainable LoRA/alignment/head parameters (--gamma < 1.0, --agg ...)
  - DLinear baseline under the exact same 50-BS split (--backbone dlinear)
  - Few-shot experiments (--data_frac 0.05 / 0.10)
"""

import argparse
import contextlib
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from flow.dataset import load_flow_dataset
from flow.dlinear import DLinear
from flow.model import FLOWModel
from utils.compression import (
    correlation_aggregate,
    flatten_params,
    load_flat_params_,
    top_k_sparsify,
)
from utils.metrics import CommTracker, evaluate_predictions, save_run_result
from utils.misc import get_device


def parse_args():
    parser = argparse.ArgumentParser(description='FLOW: Federated Large Model for Wireless Traffic Prediction')
    # Dataset
    parser.add_argument('--file', type=str, default='milano.h5', help='HDF5 dataset file in dataset/')
    parser.add_argument('--type', type=str, default='net', choices=['net', 'sms', 'call'])
    parser.add_argument('--bs', type=int, default=50, help='Number of sampled base stations (paper: 50)')
    parser.add_argument('--l_hist', type=int, default=96, help='Historical lookback window (paper: 96h)')
    parser.add_argument('--horizon', type=int, default=24, help='Forecast horizon (paper: 24h)')
    parser.add_argument('--test_days', type=int, default=7, help='Test holdout days (paper: 7)')
    parser.add_argument('--data_frac', type=float, default=1.0, help='Training data fraction (e.g. 0.05, 0.10, 1.0)')

    # Model & Modal Alignment (documented defaults for paper-omitted hyperparams)
    parser.add_argument('--backbone', type=str, default='gpt2', choices=['gpt2', 'bert', 'dlinear', 'mock'])
    parser.add_argument('--patch_len', type=int, default=16, help='Patch length L_patch')
    parser.add_argument('--stride', type=int, default=8, help='Patch stride s')
    parser.add_argument('--d_model', type=int, default=128, help='Conv1d channel dim d_model')
    parser.add_argument('--lora_r', type=int, default=16, help='LoRA rank r (paper: 16)')
    parser.add_argument('--lora_alpha', type=int, default=32, help='LoRA scaling alpha (paper: 32)')
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--no_lora', action='store_true', help='Freeze backbone without LoRA (ablation)')
    parser.add_argument('--no_prompt', action='store_true', help='Disable structured prompt (ablation)')
    parser.add_argument('--num_llm_layers', type=int, default=None,
                        help='Optional layer truncation for quick debugging (None = full backbone)')

    # Federated training (Section III-A defaults: Milano 10x5, Trento 20x10, bs=32)
    parser.add_argument('--rounds', type=int, default=None,
                        help='Communication rounds (default: 10 for Milano, 20 for Trento)')
    parser.add_argument('--local_batches', type=int, default=None,
                        help='Local training batches per round S (default: 5 for Milano, 10 for Trento)')
    parser.add_argument('--batch_size', type=int, default=32, help='Local mini-batch size (paper: 32)')
    parser.add_argument('--client_frac', type=float, default=1.0,
                        help='Fraction of clients participating per round (1.0 = all 50)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Local AdamW learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--eta_global', type=float, default=1.0, help='Server learning rate eta_global (Eq. 7)')
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--dlinear_epochs', type=int, default=20,
                        help='Epochs per client for distributed DLinear baseline (paper: 20)')

    # Optional FedGCC compression on trainable adapters (for Phase 4A: FLOW + FedGCC)
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='Top-gamma compression ratio on uploaded gradients (1.0 = uncompressed FLOW)')
    parser.add_argument('--agg', type=str, default='mean',
                        choices=['mean', 'k-relevant', 'delta-threshold', 'all-correlated'],
                        help='Server aggregation rule (mean = standard FLOW; others = FedGCC correlation)')
    parser.add_argument('--k', type=int, default=4, help='k for k-relevant aggregation')
    parser.add_argument('--delta', type=float, default=0.5, help='delta for delta-threshold aggregation')
    parser.add_argument('--no_error_feedback', action='store_true')

    # Runtime & logging
    parser.add_argument('--gpu', dest='gpu', action='store_true')
    parser.add_argument('--no_gpu', dest='gpu', action='store_false')
    parser.set_defaults(gpu=True)
    parser.add_argument('--amp', dest='amp', action='store_true',
                        help='Use bfloat16 autocast on MPS/CUDA for faster LLM forward passes')
    parser.add_argument('--no_amp', dest='amp', action='store_false')
    parser.set_defaults(amp=True)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--result_json', type=str, default='')
    return parser.parse_args()


def resolve_schedule(args) -> Tuple[int, int]:
    is_trento = 'trento' in args.file.lower()
    rounds = args.rounds if args.rounds is not None else (20 if is_trento else 10)
    local_batches = args.local_batches if args.local_batches is not None else (10 if is_trento else 5)
    return rounds, local_batches


def _autocast_ctx(device: str, use_amp: bool):
    if use_amp and device in ('mps', 'cuda'):
        return torch.amp.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    test_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    selected_cells,
    device: str,
    use_amp: bool = False,
    test_prompts: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    batch_size: int = 64,
) -> Dict[str, float]:
    model.eval()
    pred_dict, truth_dict = {}, {}
    for cell in selected_cells:
        x_te, y_te = test_tensors[cell]
        p_ids, p_mask = test_prompts[cell] if test_prompts is not None else (None, None)
        preds = []
        for start in range(0, x_te.shape[0], batch_size):
            xb = x_te[start:start + batch_size]
            with _autocast_ctx(device, use_amp):
                if p_ids is not None:
                    out = model(xb, prompt_ids=p_ids[start:start + batch_size],
                                prompt_mask=p_mask[start:start + batch_size])
                else:
                    out = model(xb)
            preds.append(out.float().detach().cpu().numpy())
        pred_dict[cell] = np.concatenate(preds, axis=0).ravel()
        truth_dict[cell] = y_te.detach().cpu().numpy().ravel()
    return evaluate_predictions(pred_dict, truth_dict)


def run_dlinear_distributed(args, train_tensors, test_tensors, selected_cells, device: str):
    """Distributed DLinear baseline: each client trains independently for 20 epochs (Section III-B)."""
    start_time = time.time()
    criterion = nn.MSELoss().to(device)
    pred_dict, truth_dict = {}, {}
    rng = np.random.default_rng(args.seed)

    sample_model = DLinear(l_hist=args.l_hist, horizon=args.horizon).to(device)
    n_params = sum(p.numel() for p in sample_model.parameters())

    for cell in selected_cells:
        model = DLinear(l_hist=args.l_hist, horizon=args.horizon).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        x_tr, y_tr = train_tensors[cell]
        n = x_tr.shape[0]
        bs = min(args.batch_size, n)

        model.train()
        for _ in range(args.dlinear_epochs):
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            x_te, y_te = test_tensors[cell]
            pred_dict[cell] = model(x_te).detach().cpu().numpy().ravel()
            truth_dict[cell] = y_te.detach().cpu().numpy().ravel()

    eval_metrics = evaluate_predictions(pred_dict, truth_dict)
    comm_summary = CommTracker().summary()
    runtime_sec = time.time() - start_time

    if args.result_json:
        save_run_result(
            path=args.result_json,
            algorithm='DLinear(Isolated)',
            args=args,
            device=device,
            metrics_dict=eval_metrics,
            comm_summary=comm_summary,
            history={},
            runtime_sec=runtime_sec,
            extra={'total_params': n_params, 'trainable_params': n_params},
        )

    print(
        f'DLinear File: {args.file} Type: {args.type} frac: {args.data_frac} '
        f'MSE: {eval_metrics["mse"]:.4f} RMSE: {eval_metrics["rmse"]:.4f} '
        f'MAE: {eval_metrics["mae"]:.4f} R2: {eval_metrics["r2"]:.4f} '
        f'Time: {runtime_sec:.1f}s'
    )


def run_flow(args):
    start_time = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = get_device(args)
    rounds, local_batches = resolve_schedule(args)
    args.rounds = rounds
    args.local_batches = local_batches

    train_np, test_np, selected_cells = load_flow_dataset(
        file_name=args.file,
        traffic_type=args.type,
        num_bs=args.bs,
        l_hist=args.l_hist,
        horizon=args.horizon,
        test_days=args.test_days,
        data_frac=args.data_frac,
        seed=args.seed,
    )

    train_tensors = {
        c: (
            torch.from_numpy(train_np[c][0]).float().to(device),
            torch.from_numpy(train_np[c][1]).float().to(device),
        )
        for c in selected_cells
    }
    test_tensors = {
        c: (
            torch.from_numpy(test_np[c][0]).float().to(device),
            torch.from_numpy(test_np[c][1]).float().to(device),
        )
        for c in selected_cells
    }

    if args.backbone == 'dlinear':
        run_dlinear_distributed(args, train_tensors, test_tensors, selected_cells, device)
        return

    dataset_label = 'Trento' if 'trento' in args.file.lower() else 'Milano'
    model = FLOWModel(
        backbone=args.backbone,
        l_hist=args.l_hist,
        horizon=args.horizon,
        patch_len=args.patch_len,
        stride=args.stride,
        d_model=args.d_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_lora=not args.no_lora,
        use_prompt=not args.no_prompt,
        dataset_name=dataset_label,
        traffic_type=args.type,
        num_llm_layers=args.num_llm_layers,
    ).to(device)

    p_summary = model.param_summary()
    n_trainable = int(p_summary['trainable_params'])
    w_global = flatten_params(model, trainable_only=True)
    criterion = nn.MSELoss().to(device)

    use_amp = bool(args.amp and device in ('mps', 'cuda'))
    train_prompts: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    test_prompts: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    if model.use_prompt:
        train_prompts = {
            c: tuple(t.to(device) for t in model.precompute_prompt_tokens(train_tensors[c][0]))
            for c in selected_cells
        }
        test_prompts = {
            c: tuple(t.to(device) for t in model.precompute_prompt_tokens(test_tensors[c][0]))
            for c in selected_cells
        }

    use_ef = (args.gamma < 1.0) and (not args.no_error_feedback)
    e_state = {c: torch.zeros_like(w_global) for c in selected_cells} if use_ef else {}

    comm = CommTracker()
    round_losses = []
    m_sample = max(1, int(round(args.client_frac * len(selected_cells))))

    print(
        f'Starting FLOW({args.backbone.upper()}) on {args.file} ({args.type}) | '
        f'device={device} amp={use_amp} | trainable={n_trainable:,}/{int(p_summary["total_params"]):,} '
        f'({p_summary["trainable_pct"]:.2f}%) | rounds={rounds} x {local_batches} batches | '
        f'gamma={args.gamma} agg={args.agg}',
        flush=True,
    )

    for r in range(rounds):
        r_start = time.time()
        sampled_cells = (
            selected_cells if m_sample >= len(selected_cells)
            else random.sample(selected_cells, m_sample)
        )
        comm.record_downlink(n_trainable, num_clients=len(sampled_cells))

        client_grads = []
        client_losses = []
        nnz_list = []

        for cell in sampled_cells:
            load_flat_params_(model, w_global, trainable_only=True)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

            x_tr, y_tr = train_tensors[cell]
            p_ids, p_mask = train_prompts[cell] if train_prompts is not None else (None, None)
            n_samples = x_tr.shape[0]
            bs = min(args.batch_size, n_samples)

            model.train()
            batch_losses = []
            for _ in range(local_batches):
                idx = rng.integers(0, n_samples, size=bs)
                opt.zero_grad(set_to_none=True)
                with _autocast_ctx(device, use_amp):
                    if p_ids is not None:
                        pred = model(x_tr[idx], prompt_ids=p_ids[idx], prompt_mask=p_mask[idx])
                    else:
                        pred = model(x_tr[idx])
                    loss = criterion(pred.float(), y_tr[idx])
                loss.backward()
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                opt.step()
                batch_losses.append(float(loss.item()))

            w_local = flatten_params(model, trainable_only=True)
            # Equivalent average gradient (Eq. 6)
            g_k = (w_global - w_local) / args.eta_global

            if args.gamma < 1.0:
                u_k = (e_state[cell] + g_k) if use_ef else g_k
                q_k, nnz = top_k_sparsify(u_k, args.gamma)
                if use_ef:
                    e_state[cell] = u_k - q_k
                client_grads.append(q_k)
                nnz_list.append(nnz)
            else:
                client_grads.append(g_k)

            client_losses.append(float(np.mean(batch_losses)))

        if args.gamma >= 1.0:
            comm.record_dense_upload(n_trainable, num_clients=len(sampled_cells))
        else:
            comm.record_sparse_upload(nnz_list, value_bytes=4, index_bytes=4)
        comm.end_round()

        # Server aggregation (Eq. 7 for mean; FedGCC correlation if agg != mean)
        g_global, _ = correlation_aggregate(
            client_grads,
            strategy=args.agg,
            k=args.k,
            delta=args.delta,
        )
        w_global = w_global - args.eta_global * g_global

        mean_loss = float(np.mean(client_losses))
        round_losses.append(mean_loss)
        print(
            f'  Round {r + 1:02d}/{rounds:02d} | train_mse={mean_loss:.4f} | '
            f'uplink={comm.snapshot()["uplink_mb"]:.2f} MB | {time.time() - r_start:.1f}s',
            flush=True,
        )

    load_flat_params_(model, w_global, trainable_only=True)
    eval_metrics = evaluate_model(
        model, test_tensors, selected_cells, device=device, use_amp=use_amp, test_prompts=test_prompts
    )
    comm_summary = comm.summary()
    runtime_sec = time.time() - start_time

    algo_name = f'FLOW({args.backbone.upper()})'
    if args.gamma < 1.0 or args.agg != 'mean':
        algo_name += f'+FedGCC(g={args.gamma},{args.agg})'

    if args.result_json:
        save_run_result(
            path=args.result_json,
            algorithm=algo_name,
            args=args,
            device=device,
            metrics_dict=eval_metrics,
            comm_summary=comm_summary,
            history={
                'round_loss': round_losses,
                'comm_rounds': comm.round_history,
            },
            runtime_sec=runtime_sec,
            extra=p_summary,
        )

    print(
        f'{algo_name} File: {args.file} Type: {args.type} frac: {args.data_frac} '
        f'patch: {args.patch_len}/{args.stride} MSE: {eval_metrics["mse"]:.4f} '
        f'RMSE: {eval_metrics["rmse"]:.4f} MAE: {eval_metrics["mae"]:.4f} '
        f'R2: {eval_metrics["r2"]:.4f} UplinkMB: {comm_summary["uplink_mb"]:.2f} '
        f'Time: {runtime_sec:.1f}s'
    )


if __name__ == '__main__':
    run_flow(parse_args())
