#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Phase 4A trade-off plots: MSE vs. Uplink MB & Round Convergence for FLOW + FedGCC."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def load(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description='Plot FLOW + FedGCC communication-accuracy trade-off')
    parser.add_argument('--in_dir', type=str, default='results/flow_fedgcc')
    parser.add_argument('--out_dir', type=str, default='results/flow_fedgcc/figures')
    parser.add_argument('--prefix', type=str, default='milano_bert')
    args = parser.parse_args()

    in_dir = REPO_ROOT / args.in_dir
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    p = args.prefix

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # --- Panel A: Test MSE vs. Cumulative Uplink Communication Cost (MB, log scale) ---
    ax = axes[0]

    # Curve 1: FLOW + FedGCC (k-relevant + EF)
    krel_files = [
        (0.01, f'{p}_krel_g0.01.json'),
        (0.05, f'{p}_krel_g0.05.json'),
        (0.10, f'{p}_krel_g0.1.json'),
        (1.00, f'{p}_krel_g1.0.json'),
    ]
    krel_x, krel_y, krel_labels = [], [], []
    for g, fname in krel_files:
        fp = in_dir / fname
        if fp.exists():
            d = load(fp)
            krel_x.append(d['comm']['uplink_mb'])
            krel_y.append(d['metrics']['mse'])
            krel_labels.append(f'{int(g * 100)}%')

    if krel_x:
        ax.plot(krel_x, krel_y, marker='o', linewidth=2.2, markersize=7,
                color='#1f77b4', label='FLOW + FedGCC (k-rel + EF)')
        for x_v, y_v, txt in zip(krel_x, krel_y, krel_labels):
            ax.annotate(txt, (x_v, y_v), textcoords='offset points', xytext=(0, 8),
                        ha='center', fontsize=8.5, color='#1f77b4', fontweight='bold')

    # Curve 2: FLOW + Top-k (mean + EF, no correlation)
    mean_files = [
        (0.01, f'{p}_mean_g0.01.json'),
        (0.10, f'{p}_mean_g0.1.json'),
        (1.00, f'{p}_dense_mean.json'),
    ]
    mean_x, mean_y = [], []
    for g, fname in mean_files:
        fp = in_dir / fname
        if fp.exists():
            d = load(fp)
            mean_x.append(d['comm']['uplink_mb'])
            mean_y.append(d['metrics']['mse'])
    if mean_x:
        ax.plot(mean_x, mean_y, marker='s', linestyle='--', linewidth=1.8, markersize=6,
                color='#ff7f0e', label='FLOW + Top-k (mean + EF)')

    # Point 3: Top-1% WITHOUT Error Feedback ablation
    noef_fp = in_dir / f'{p}_krel_g0.01_noef.json'
    if noef_fp.exists():
        d = load(noef_fp)
        ax.scatter([d['comm']['uplink_mb']], [d['metrics']['mse']],
                   marker='X', s=110, color='#d62728', zorder=5,
                   label='FLOW + FedGCC (1%, no EF)')

    # Horizontal reference line for standard dense FLOW
    dense_fp = in_dir / f'{p}_dense_mean.json'
    if dense_fp.exists():
        dense_mse = load(dense_fp)['metrics']['mse']
        ax.axhline(dense_mse, color='gray', linestyle=':', linewidth=1.2,
                   label=f'Dense FLOW Baseline ({dense_mse:.4f})')

    ax.set_xscale('log')
    ax.set_title('(a) Test MSE vs. Uplink Cost (LoRA + Alignment Gradients)')
    ax.set_xlabel('Cumulative Uplink Communication (MB, log scale)')
    ax.set_ylabel('Test MSE (Milano Net, 24h Forecast)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, loc='best')

    # --- Panel B: Training Loss vs. Cumulative Uplink MB across rounds ---
    ax2 = axes[1]
    curve_specs = [
        (f'{p}_krel_g0.01.json', r'FLOW + FedGCC ($\gamma=0.01$, 50x less)', '#2ca02c', '-'),
        (f'{p}_krel_g0.05.json', r'FLOW + FedGCC ($\gamma=0.05$, 10x less)', '#1f77b4', '-'),
        (f'{p}_krel_g0.1.json', r'FLOW + FedGCC ($\gamma=0.10$, 5x less)', '#ff7f0e', '-'),
        (f'{p}_dense_mean.json', 'FLOW Dense (100%, baseline)', '#d62728', '--'),
    ]
    for fname, label, color, ls in curve_specs:
        fp = in_dir / fname
        if not fp.exists():
            continue
        d = load(fp)
        losses = d['history']['round_loss']
        uplink = [r['uplink_mb'] for r in d['history']['comm_rounds']]
        ax2.plot(uplink, losses, marker='o', markersize=3.5, linewidth=1.8,
                 linestyle=ls, color=color, label=label)

    ax2.set_xscale('log')
    ax2.set_title('(b) Convergence vs. Cumulative Uplink (MB)')
    ax2.set_xlabel('Cumulative Uplink Communication (MB, log scale)')
    ax2.set_ylabel('Round Average Local MSE Loss')
    ax2.grid(True, which='both', alpha=0.3)
    ax2.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    out_path = out_dir / f'{p}_flow_fedgcc_tradeoff.png'
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
