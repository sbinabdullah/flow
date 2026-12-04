# -*- coding: utf-8 -*-
"""FedGCC: Gradient Compression and Correlation-Driven Federated Learning.

Implements Algorithm 1 and Section IV-V of:
  C. Zhang, H. Zhang, S. Dang, B. Shihada, and M.-S. Alouini,
  "Gradient Compression and Correlation Driven Federated Learning for
  Wireless Traffic Prediction," IEEE Trans. Cogn. Commun. Netw. (TCCN), 2025.

Supports:
  - Both 3-layer TrafficMLP (paper default, p=6 -> 128 -> 128 -> 1) and
    FedDA's Dual-Stream LSTM (--model mlp|lstm)
  - Top-gamma magnitude gradient sparsification (--gamma)
  - Error feedback (Eq. 6) and gradient tracking (Eq. 7)
  - All three correlation-driven server aggregation strategies:
      k-relevant (Eq. 11), delta-threshold (Eq. 12), all-correlated (Eqs. 13-14),
      plus 'mean' (FedCOMGATE / compressed FedAvg ablation)
"""

import argparse
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from utils.compression import (
    correlation_aggregate,
    flatten_params,
    load_flat_params_,
    top_k_sparsify,
)
from utils.metrics import (
    CommTracker,
    evaluate_predictions,
    model_num_params,
    save_run_result,
)
from utils.misc import get_data, get_device, process_isolated, process_sliding_window
from utils.models import LSTM, TrafficMLP


def parse_args():
    parser = argparse.ArgumentParser(
        description='FedGCC: Gradient Compression and Correlation-Driven FL for Wireless Traffic Prediction'
    )
    # Dataset & sliding window parameters
    parser.add_argument('--file', type=str, default='milano.h5', help='HDF5 dataset file in dataset/')
    parser.add_argument('--type', type=str, default='net', help='Traffic type: net, sms, or call')
    parser.add_argument('--bs', type=int, default=100, help='Number of sampled base stations (clients)')
    parser.add_argument('--test_days', type=int, default=7, help='Days held out for testing (default 7 = last week)')
    parser.add_argument('--val_days', type=int, default=0, help='Validation days (for LSTM loader compatibility)')
    parser.add_argument('--window_size', type=int, default=6, help='MLP sliding window length p (paper default: 6)')
    parser.add_argument('--close_size', type=int, default=3, help='LSTM closeness window size')
    parser.add_argument('--period_size', type=int, default=3, help='LSTM periodicity window size')
    parser.add_argument('--out_dim', type=int, default=1, help='Prediction horizon steps')

    # Model parameters
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'lstm'],
                        help='Local model architecture (mlp matches FedGCC paper; lstm matches FedDA)')
    parser.add_argument('--input_dim', type=int, default=1, help='Input feature dim for LSTM')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden layer width (128 for MLP, 64 for LSTM)')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of LSTM layers')

    # FL & FedGCC hyperparameters (Section V-C defaults)
    parser.add_argument('--rounds', type=int, default=200, help='Total communication rounds T')
    parser.add_argument('--frac', type=float, default=0.1, help='Fraction of clients sampled per round')
    parser.add_argument('--tau', type=int, default=5, help='Number of local SGD steps per round')
    parser.add_argument('--local_bs', type=int, default=20, help='Local mini-batch size b')
    parser.add_argument('--lr', type=float, default=0.1, help='Initial local learning rate epsilon')
    parser.add_argument('--lr_gamma', type=float, default=0.1, help='LR decay factor at milestones')
    parser.add_argument('--milestones', type=int, nargs='*', default=[100, 150],
                        help='Communication rounds where local LR decays by lr_gamma')
    parser.add_argument('--server_lr', type=float, default=1.0, help='Server learning rate eta')
    parser.add_argument('--grad_clip', type=float, default=5.0,
                        help='Max L2 norm for local gradient clipping (0 disables)')

    # Compression & correlation aggregation
    parser.add_argument('--gamma', type=float, default=0.01,
                        help='Top-gamma gradient compression ratio in (0, 1]')
    parser.add_argument('--agg', type=str, default='k-relevant',
                        choices=['k-relevant', 'delta-threshold', 'all-correlated', 'mean'],
                        help='Correlation-driven server aggregation strategy')
    parser.add_argument('--k', type=int, default=4, help='Number of correlated clients for k-relevant')
    parser.add_argument('--delta', type=float, default=0.5, help='Threshold for delta-threshold')
    parser.add_argument('--no_error_feedback', action='store_true', help='Disable error feedback e_t^m')
    parser.add_argument('--no_grad_tracking', action='store_true', help='Disable gradient tracking h_t^m')

    # Runtime & logging
    parser.add_argument('--gpu', dest='gpu', action='store_true', help='Use GPU (CUDA/MPS) when available')
    parser.add_argument('--no_gpu', dest='gpu', action='store_false', help='Force CPU execution')
    parser.set_defaults(gpu=True)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--directory', type=str, default='results/fedgcc/', help='Output directory')
    parser.add_argument('--result_json', type=str, default='', help='Optional path to save structured JSON log')
    return parser.parse_args()


def build_model(args, device: str) -> nn.Module:
    if args.model == 'mlp':
        return TrafficMLP(input_dim=args.window_size, hidden_dim=args.hidden_dim, out_dim=args.out_dim).to(device)
    return LSTM(args).to(device)


def lr_for_round(base_lr: float, round_idx: int, milestones, lr_gamma: float) -> float:
    decays = sum(1 for m in (milestones or []) if round_idx >= m)
    return base_lr * (lr_gamma ** decays)


def _flatten_grads(model: nn.Module) -> torch.Tensor:
    grads = []
    for p in model.parameters():
        if p.grad is None:
            grads.append(torch.zeros_like(p).reshape(-1))
        else:
            grads.append(p.grad.detach().reshape(-1))
    return torch.cat(grads)


def local_fedgcc_steps(
    model: nn.Module,
    w_global: torch.Tensor,
    client_data: Tuple[torch.Tensor, ...],
    model_type: str,
    tau: int,
    local_bs: int,
    eps: float,
    h_client: torch.Tensor,
    use_grad_tracking: bool,
    grad_clip: float,
    rng: np.random.Generator,
    criterion: nn.Module,
) -> Tuple[torch.Tensor, float]:
    """Execute tau local SGD steps with optional gradient tracking h_t^m.

    Returns:
        (accumulated_grad, mean_step_loss) where accumulated_grad = (w_global - w_tau) / eps
        stays in consistent gradient units across LR decay milestones.
    """
    load_flat_params_(model, w_global)
    model.train()
    w_curr = w_global.clone()
    n_samples = client_data[0].shape[0]
    bs = min(local_bs, n_samples)
    losses = []

    for _ in range(tau):
        idx = rng.integers(0, n_samples, size=bs)
        model.zero_grad(set_to_none=True)
        if model_type == 'mlp':
            x_b, y_b = client_data[0][idx], client_data[1][idx]
            pred = model(x_b)
        else:
            xc_b, xp_b, y_b = client_data[0][idx], client_data[1][idx], client_data[2][idx]
            pred = model(xc_b, xp_b)

        loss = criterion(pred, y_b)
        loss.backward()
        losses.append(float(loss.item()))

        grad = _flatten_grads(model)
        if use_grad_tracking:
            grad = grad - h_client
        if grad_clip > 0:
            gnorm = torch.linalg.norm(grad)
            if gnorm > grad_clip:
                grad = grad * (grad_clip / (gnorm + 1e-12))

        w_curr = w_curr - eps * grad
        load_flat_params_(model, w_curr)

    accumulated_grad = (w_global - w_curr) / eps
    return accumulated_grad, float(np.mean(losses))


@torch.no_grad()
def evaluate_fedgcc(
    model: nn.Module,
    test_tensors: Dict[int, Tuple[torch.Tensor, ...]],
    selected_cells,
    model_type: str,
) -> Dict[str, float]:
    model.eval()
    pred_dict, truth_dict = {}, {}
    for cell in selected_cells:
        if model_type == 'mlp':
            x_t, y_t = test_tensors[cell]
            out = model(x_t)
        else:
            xc_t, xp_t, y_t = test_tensors[cell]
            out = model(xc_t, xp_t)
        pred_dict[cell] = out.detach().cpu().numpy().ravel()
        truth_dict[cell] = y_t.detach().cpu().numpy().ravel()
    return evaluate_predictions(pred_dict, truth_dict)


def run_fedgcc(args):
    start_time = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    os.makedirs(args.directory, exist_ok=True)
    device = get_device(args)

    data, _, selected_cells, mean, std, _, _ = get_data(args)
    if args.model == 'mlp':
        train_np, test_np = process_sliding_window(
            data, window_size=args.window_size, test_days=args.test_days, out_dim=args.out_dim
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
    else:
        train_np, _, test_np = process_isolated(args, data)
        train_tensors = {
            c: tuple(torch.from_numpy(arr).float().to(device) for arr in train_np[c])
            for c in selected_cells
        }
        test_tensors = {
            c: tuple(torch.from_numpy(arr).float().to(device) for arr in test_np[c])
            for c in selected_cells
        }

    model = build_model(args, device)
    w_global = flatten_params(model)
    n_params = model_num_params(model)
    criterion = nn.MSELoss().to(device)

    use_ef = not args.no_error_feedback
    use_gt = not args.no_grad_tracking
    e_state = {c: torch.zeros_like(w_global) for c in selected_cells}
    h_state = {c: torch.zeros_like(w_global) for c in selected_cells}

    comm = CommTracker()
    round_losses = []
    mean_corr_history = []
    m_sample = max(int(args.frac * args.bs), 1)

    for r in range(args.rounds):
        eps = lr_for_round(args.lr, r, args.milestones, args.lr_gamma)
        sampled_cells = random.sample(selected_cells, m_sample)
        # Server broadcasts aggregated update / global state to sampled clients
        comm.record_downlink(n_params, num_clients=m_sample)

        compressed_grads = []
        step_losses = []
        nnz_list = []

        for cell in sampled_cells:
            g_m, loss_m = local_fedgcc_steps(
                model=model,
                w_global=w_global,
                client_data=train_tensors[cell],
                model_type=args.model,
                tau=args.tau,
                local_bs=args.local_bs,
                eps=eps,
                h_client=h_state[cell],
                use_grad_tracking=use_gt,
                grad_clip=args.grad_clip,
                rng=rng,
                criterion=criterion,
            )
            step_losses.append(loss_m)

            # Error feedback + Top-gamma magnitude sparsification (Eq. 6)
            u_m = (e_state[cell] + g_m) if use_ef else g_m
            q_m, nnz = top_k_sparsify(u_m, args.gamma)
            if use_ef:
                e_state[cell] = u_m - q_m

            compressed_grads.append(q_m)
            nnz_list.append(nnz)

        # Record exact uplink bytes: dense when gamma == 1.0, sparse (val+idx) otherwise
        if args.gamma >= 1.0:
            comm.record_dense_upload(n_params, num_clients=m_sample)
        else:
            comm.record_sparse_upload(nnz_list, value_bytes=4, index_bytes=4)
        comm.end_round()

        # Server correlation-driven personalized aggregation (Eqs. 8-15)
        g_global, corr = correlation_aggregate(
            compressed_grads,
            strategy=args.agg,
            k=args.k,
            delta=args.delta,
        )

        # Global model update (scaled by eps since g_m is in gradient units)
        w_global = w_global - (args.server_lr * eps) * g_global

        # Client gradient tracking update (Eq. 7)
        if use_gt:
            for cell, q_m in zip(sampled_cells, compressed_grads):
                h_state[cell] = h_state[cell] + (q_m - g_global) / float(args.tau)

        round_losses.append(float(np.mean(step_losses)))
        mean_corr_history.append(float(corr.mean().item()))

    load_flat_params_(model, w_global)
    eval_metrics = evaluate_fedgcc(model, test_tensors, selected_cells, args.model)
    comm_summary = comm.summary()
    runtime_sec = time.time() - start_time

    algo_name = f'FedGCC({args.agg})'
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
                'mean_corr': mean_corr_history,
                'comm_rounds': comm.round_history,
            },
            runtime_sec=runtime_sec,
            extra={'num_params': n_params},
        )

    print(
        f'{algo_name} Model: {args.model} File: {args.file} Type: {args.type} '
        f'gamma: {args.gamma} tau: {args.tau} k: {args.k} delta: {args.delta} '
        f'MSE: {eval_metrics["mse"]:.4f} RMSE: {eval_metrics["rmse"]:.4f} '
        f'MAE: {eval_metrics["mae"]:.4f} NRMSE: {eval_metrics["nrmse"]:.4f} '
        f'R2: {eval_metrics["r2"]:.4f} '
        f'UplinkMB: {comm_summary["uplink_mb"]:.3f} TotalMB: {comm_summary["total_mb"]:.3f} '
        f'Time: {runtime_sec:.1f}s'
    )


if __name__ == '__main__':
    run_fedgcc(parse_args())
