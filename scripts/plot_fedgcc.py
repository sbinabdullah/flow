#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Fig. 6 (convergence & communication) and Fig. 8 (sensitivity) plots for FedGCC."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def smooth(values, window: int = 5):
    arr = np.asarray(values, dtype=float)
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    padded = np.pad(arr, (window // 2, window - 1 - window // 2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def plot_convergence_and_comm(in_dir: Path, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    series_spec = [
        ('fedgcc_k-relevant_g0.01', r'FedGCC ($\gamma=0.01$)', '#2ca02c'),
        ('fedgcc_k-relevant_g0.05', r'FedGCC ($\gamma=0.05$)', '#1f77b4'),
        ('fedgcc_k-relevant_g0.1', r'FedGCC ($\gamma=0.10$)', '#ff7f0e'),
        ('fedavg', 'FedAvg (Dense)', '#d62728'),
    ]

    for row, (ds, ds_label) in enumerate([('milano', 'Milano'), ('trento', 'Trentino')]):
        ax_round = axes[row, 0]
        ax_mb = axes[row, 1]

        for suffix, label, color in series_spec:
            p = in_dir / f'{ds}_{suffix}.json'
            if not p.exists():
                continue
            d = load_json(p)
            losses = smooth(d['history']['round_loss'], window=5)
            rounds = np.arange(1, len(losses) + 1)
            uplink_mb = [r['uplink_mb'] for r in d['history']['comm_rounds']]

            ax_round.plot(rounds, losses, label=label, color=color, linewidth=1.8)
            ax_mb.plot(uplink_mb, losses, label=label, color=color, linewidth=1.8)

        ax_round.set_title(f'{ds_label}: Training Loss vs. Rounds')
        ax_round.set_xlabel('Communication Round')
        ax_round.set_ylabel('Average Local MSE Loss')
        ax_round.grid(True, alpha=0.3)
        ax_round.legend(fontsize=8)

        ax_mb.set_title(f'{ds_label}: Training Loss vs. Uplink Gradients (MB)')
        ax_mb.set_xlabel('Cumulative Uplink Transferred Gradients (MB)')
        ax_mb.set_ylabel('Average Local MSE Loss')
        ax_mb.set_xscale('log')
        ax_mb.grid(True, which='both', alpha=0.3)
        ax_mb.legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f'Saved {out_path}')


def plot_sensitivity(in_dir: Path, out_path: Path):
    sens_dir = in_dir / 'sensitivity'
    if not sens_dir.exists():
        print('Sensitivity directory not found; skipping Fig. 8 plot.')
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    aggs = [
        ('k-relevant', 'k-relevant', '#1f77b4', 'o'),
        ('delta-threshold', r'$\delta$-threshold', '#2ca02c', 's'),
        ('all-correlated', 'all-correlated', '#ff7f0e', '^'),
    ]

    # (a) RMSE vs compression ratio gamma
    ax = axes[0, 0]
    gammas = [0.01, 0.05, 0.1, 0.5, 1.0]
    for agg, label, color, marker in aggs:
        vals = [load_json(sens_dir / f'gamma_{agg}_{g}.json')['metrics']['rmse'] for g in gammas]
        ax.plot(gammas, vals, marker=marker, label=label, color=color)
    ax.set_xscale('log')
    ax.set_title('(a) RMSE vs. Compression Ratio')
    ax.set_xlabel(r'Compression Ratio ($\gamma$)')
    ax.set_ylabel('Test RMSE')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (b) RMSE vs k
    ax = axes[0, 1]
    ks = [1, 2, 3, 4, 5, 6]
    k_vals = [load_json(sens_dir / f'k_{k}.json')['metrics']['rmse'] for k in ks]
    ax.plot(ks, k_vals, marker='o', color='#1f77b4', label='k-relevant')
    ax.set_title('(b) RMSE vs. Aggregated Clients (k)')
    ax.set_xlabel('k')
    ax.set_ylabel('Test RMSE')
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (c) RMSE vs delta
    ax = axes[0, 2]
    deltas = [0.4, 0.5, 0.6, 0.7, 0.8]
    d_vals = [load_json(sens_dir / f'delta_{d}.json')['metrics']['rmse'] for d in deltas]
    ax.plot(deltas, d_vals, marker='s', color='#2ca02c', label=r'$\delta$-threshold')
    ax.set_title(r'(c) RMSE vs. Correlation Threshold ($\delta$)')
    ax.set_xlabel(r'Threshold ($\delta$)')
    ax.set_ylabel('Test RMSE')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Grouped bar charts for (d) window size p, (e) tau, (f) batch size
    bar_specs = [
        (axes[1, 0], '(d) RMSE vs. Input Window Size (p)', 'Window Size (p)', 'p', [3, 4, 5, 6, 7, 8]),
        (axes[1, 1], r'(e) RMSE vs. Local Updates ($\tau$)', r'Local Updates ($\tau$)', 'tau', [2, 4, 6, 8, 10]),
        (axes[1, 2], '(f) RMSE vs. Local Batch Size', 'Local Batch Size', 'bs', [10, 20, 30, 40, 50]),
    ]
    width = 0.25
    for ax, title, xlabel, prefix, xvals in bar_specs:
        x = np.arange(len(xvals))
        all_vals = []
        for i, (agg, label, color, _) in enumerate(aggs):
            vals = [load_json(sens_dir / f'{prefix}_{agg}_{v}.json')['metrics']['rmse'] for v in xvals]
            all_vals.extend(vals)
            ax.bar(x + (i - 1) * width, vals, width=width, label=label, color=color, alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Test RMSE')
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in xvals])
        ax.set_ylim(max(0.0, min(all_vals) * 0.85), max(all_vals) * 1.18)
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f'Saved {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot FedGCC convergence and sensitivity figures')
    parser.add_argument('--in_dir', type=str, default='results/fedgcc')
    parser.add_argument('--out_dir', type=str, default='results/fedgcc/figures')
    args = parser.parse_args()

    in_dir = REPO_ROOT / args.in_dir
    out_dir = REPO_ROOT / args.out_dir
    plot_convergence_and_comm(in_dir, out_dir / 'fedgcc_convergence_comm.png')
    plot_sensitivity(in_dir, out_dir / 'fedgcc_sensitivity.png')


if __name__ == '__main__':
    main()
