# -*- coding: utf-8 -*-
"""FedProx / FedAvg / FedAtt baseline runner on shared TrafficMLP or LSTM models.

Provides apples-to-apples baselines for FedGCC Table II comparisons using the
exact same TrafficMLP (p -> 128 -> 128 -> 1), 7-week/1-week split, tau local
SGD steps, LR milestones, and byte accounting.
"""

import argparse
import copy
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from fed_gcc_algo import build_model, evaluate_fedgcc, lr_for_round
from utils.compression import flatten_params, load_flat_params_
from utils.metrics import (
    CommTracker,
    model_num_params,
    save_run_result,
)
from utils.misc import average_weights_att, get_data, get_device, process_isolated, process_sliding_window


def parse_args():
    parser = argparse.ArgumentParser(description='FedProx / FedAvg / FedAtt baseline for FedGCC comparisons')
    parser.add_argument('--file', type=str, default='milano.h5')
    parser.add_argument('--type', type=str, default='net')
    parser.add_argument('--bs', type=int, default=100)
    parser.add_argument('--test_days', type=int, default=7)
    parser.add_argument('--val_days', type=int, default=0)
    parser.add_argument('--window_size', type=int, default=6)
    parser.add_argument('--close_size', type=int, default=3)
    parser.add_argument('--period_size', type=int, default=3)
    parser.add_argument('--out_dim', type=int, default=1)

    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'lstm'])
    parser.add_argument('--input_dim', type=int, default=1)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)

    parser.add_argument('--method', type=str, default='fedprox', choices=['fedavg', 'fedprox', 'fedatt'])
    parser.add_argument('--mu', type=float, default=0.01, help='FedProx proximal regularization strength')
    parser.add_argument('--epsilon', type=float, default=1.0, help='FedAtt aggregation stepsize')
    parser.add_argument('--rounds', type=int, default=200)
    parser.add_argument('--frac', type=float, default=0.1)
    parser.add_argument('--tau', type=int, default=5)
    parser.add_argument('--local_bs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--lr_gamma', type=float, default=0.1)
    parser.add_argument('--milestones', type=int, nargs='*', default=[100, 150])
    parser.add_argument('--grad_clip', type=float, default=5.0)

    parser.add_argument('--gpu', dest='gpu', action='store_true')
    parser.add_argument('--no_gpu', dest='gpu', action='store_false')
    parser.set_defaults(gpu=True)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--directory', type=str, default='results/fedgcc/')
    parser.add_argument('--result_json', type=str, default='')
    return parser.parse_args()


def local_prox_steps(
    model: nn.Module,
    w_global: torch.Tensor,
    client_data: Tuple[torch.Tensor, ...],
    model_type: str,
    tau: int,
    local_bs: int,
    lr: float,
    mu: float,
    grad_clip: float,
    rng: np.random.Generator,
    criterion: nn.Module,
) -> Tuple[torch.Tensor, float]:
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

        grads = [
            (torch.zeros_like(p) if p.grad is None else p.grad.detach()).reshape(-1)
            for p in model.parameters()
        ]
        grad = torch.cat(grads)
        if mu > 0.0:
            grad = grad + mu * (w_curr - w_global)
        if grad_clip > 0:
            gnorm = torch.linalg.norm(grad)
            if gnorm > grad_clip:
                grad = grad * (grad_clip / (gnorm + 1e-12))

        w_curr = w_curr - lr * grad
        load_flat_params_(model, w_curr)

    return w_curr, float(np.mean(losses))


def run_baseline(args):
    start_time = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    os.makedirs(args.directory, exist_ok=True)
    device = get_device(args)

    data, _, selected_cells, _, _, _, _ = get_data(args)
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

    mu = args.mu if args.method == 'fedprox' else 0.0
    comm = CommTracker()
    round_losses = []
    m_sample = max(int(args.frac * args.bs), 1)

    for r in range(args.rounds):
        lr = lr_for_round(args.lr, r, args.milestones, args.lr_gamma)
        sampled_cells = random.sample(selected_cells, m_sample)
        comm.record_downlink(n_params, num_clients=m_sample)

        local_vecs = []
        local_states = []
        step_losses = []

        for cell in sampled_cells:
            w_c, loss_c = local_prox_steps(
                model=model,
                w_global=w_global,
                client_data=train_tensors[cell],
                model_type=args.model,
                tau=args.tau,
                local_bs=args.local_bs,
                lr=lr,
                mu=mu,
                grad_clip=args.grad_clip,
                rng=rng,
                criterion=criterion,
            )
            local_vecs.append(w_c)
            if args.method == 'fedatt':
                local_states.append(copy.deepcopy(model.state_dict()))
            step_losses.append(loss_c)

        comm.record_dense_upload(n_params, num_clients=m_sample)
        comm.end_round()
        round_losses.append(float(np.mean(step_losses)))

        if args.method == 'fedatt':
            load_flat_params_(model, w_global)
            server_state = copy.deepcopy(model.state_dict())
            next_state = average_weights_att(local_states, server_state, epsilon=args.epsilon)
            model.load_state_dict(next_state)
            w_global = flatten_params(model)
        else:
            w_global = torch.stack(local_vecs, dim=0).mean(dim=0)

    load_flat_params_(model, w_global)
    eval_metrics = evaluate_fedgcc(model, test_tensors, selected_cells, args.model)
    comm_summary = comm.summary()
    runtime_sec = time.time() - start_time

    label = {
        'fedavg': 'FedAvg',
        'fedprox': f'FedProx(mu={args.mu})',
        'fedatt': 'FedAtt',
    }[args.method]

    if args.result_json:
        save_run_result(
            path=args.result_json,
            algorithm=label,
            args=args,
            device=device,
            metrics_dict=eval_metrics,
            comm_summary=comm_summary,
            history={
                'round_loss': round_losses,
                'comm_rounds': comm.round_history,
            },
            runtime_sec=runtime_sec,
            extra={'num_params': n_params},
        )

    print(
        f'{label} Model: {args.model} File: {args.file} Type: {args.type} '
        f'MSE: {eval_metrics["mse"]:.4f} RMSE: {eval_metrics["rmse"]:.4f} '
        f'MAE: {eval_metrics["mae"]:.4f} NRMSE: {eval_metrics["nrmse"]:.4f} '
        f'R2: {eval_metrics["r2"]:.4f} '
        f'UplinkMB: {comm_summary["uplink_mb"]:.3f} TotalMB: {comm_summary["total_mb"]:.3f} '
        f'Time: {runtime_sec:.1f}s'
    )


if __name__ == '__main__':
    run_baseline(parse_args())
