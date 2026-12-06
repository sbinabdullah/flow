#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Phase 3 FLOW summary figure: Paper Table I comparison & component ablation."""

import argparse
import csv
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_csv_map(csv_path: Path) -> Dict[str, Dict[str, str]]:
    with open(csv_path, 'r', encoding='utf-8') as f:
        return {row['run']: row for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description='Plot FLOW benchmark reproduction and ablation results')
    parser.add_argument('--csv_path', type=str, default='benchmarks/phase3_flow_summary.csv')
    parser.add_argument('--out_path', type=str, default='assets/flow_benchmarks_ablation.png')
    args = parser.parse_args()

    rows = load_csv_map(REPO_ROOT / args.csv_path)
    out_path = REPO_ROOT / args.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # --- Panel (a): Milano Net Full 50-BS Reproduction vs. Paper Table I ---
    ax = axes[0]
    metrics_labels = ['GPT-2\nMSE', 'BERT\nMSE', 'GPT-2\nMAE', 'BERT\nMAE']
    paper_vals = [0.254, 0.238, 0.355, 0.343]
    repro_vals = [
        float(rows['gpt2_milano_net']['mse']),
        float(rows['bert_milano_net']['mse']),
        float(rows['gpt2_milano_net']['mae']),
        float(rows['bert_milano_net']['mae']),
    ]

    x = np.arange(len(metrics_labels))
    width = 0.34
    bars_paper = ax.bar(x - width / 2, paper_vals, width, label='Published Paper (Table I)', color='#9ecae1', edgecolor='#3182bd')
    bars_repro = ax.bar(x + width / 2, repro_vals, width, label='Our Reproduction (MPS)', color='#1f77b4')

    for bar in list(bars_paper) + list(bars_repro):
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', (bar.get_x() + bar.get_width() / 2, h),
                    textcoords='offset points', xytext=(0, 4), ha='center', fontsize=8)

    ax.set_title('(a) FLOW on Milano Net (50 BS, 96h → 24h) vs. Paper')
    ax.set_ylabel('Error (Lower is Better)')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0.0, max(paper_vals + repro_vals) * 1.20)
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=8.5, loc='upper left')

    # --- Panel (b): Hyperparameter & Component Ablation (Milano Net, FLOW BERT) ---
    ax2 = axes[1]
    ablation_specs = [
        ('ablation_ref_p16_s8', 'Ref (patch 16/8, lr 1e-3)', '#2ca02c'),
        ('ablation_lr5e-4', 'lr = 5e-4', '#1f77b4'),
        ('ablation_patch24_s8', 'patch 24/8', '#1f77b4'),
        ('ablation_patch8_s4', 'patch 8/4', '#1f77b4'),
        ('ablation_no_lora', 'No LoRA (frozen LLM)', '#d62728'),
        ('ablation_no_prompt', 'No Structured Prompt', '#d62728'),
    ]
    labels = [lbl for _, lbl, _ in ablation_specs]
    vals = [float(rows[key]['mse']) for key, _, _ in ablation_specs]
    colors = [c for _, _, c in ablation_specs]
    ref_mse = vals[0]

    y = np.arange(len(labels))
    bars = ax2.barh(y, vals, color=colors, alpha=0.88, height=0.6)
    ax2.axvline(ref_mse, color='#2ca02c', linestyle='--', linewidth=1.2, alpha=0.8)

    for bar, v in zip(bars, vals):
        pct = 100.0 * (v - ref_mse) / ref_mse
        tag = f'{v:.4f}' if abs(pct) < 0.05 else f'{v:.4f} ({pct:+.1f}%)'
        ax2.annotate(tag, (v, bar.get_y() + bar.get_height() / 2),
                     textcoords='offset points', xytext=(5, 0), va='center', fontsize=8)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_title('(b) FLOW(BERT) Ablation on Milano Net (client_frac=0.2)')
    ax2.set_xlabel('Test MSE (Lower is Better)')
    ax2.set_xlim(0.20, max(vals) * 1.18)
    ax2.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
