#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 4A: FLOW + FedGCC — Sparsification, Error Feedback & Correlation on LoRA Gradients.

Applies FedGCC's Top-gamma magnitude sparsification, error feedback, and
correlation-driven aggregation directly to FLOW's trainable parameters
(Modal Alignment + LoRA adapters + Output Head), measuring the MSE vs.
uplink communication cost frontier across gamma in {1.0, 0.1, 0.05, 0.01}.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: List[str], label: str) -> None:
    print(f'\n>>> Running {label} ...', flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def summarize(entries: List[Tuple[str, Path]], csv_path: Path) -> None:
    rows: List[Dict[str, object]] = []
    baseline_uplink = None

    for label, path in entries:
        if not path.exists():
            continue
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        cfg = d['config']
        m = d['metrics']
        c = d['comm']
        gamma = float(cfg.get('gamma', 1.0))
        agg = cfg.get('agg', 'mean')
        ef = (gamma < 1.0) and (not cfg.get('no_error_feedback', False))
        uplink_mb = float(c['uplink_mb'])
        if baseline_uplink is None and gamma >= 1.0:
            baseline_uplink = uplink_mb

        rows.append({
            'experiment': label,
            'dataset': Path(cfg['file']).stem,
            'backbone': cfg.get('backbone', 'bert'),
            'gamma': gamma,
            'agg': agg,
            'error_feedback': ef,
            'mse': m['mse'],
            'rmse': m['rmse'],
            'mae': m['mae'],
            'r2': m['r2'],
            'uplink_mb': uplink_mb,
            'compression_x': (baseline_uplink / uplink_mb) if (baseline_uplink and uplink_mb > 0) else 1.0,
            'runtime_sec': d['runtime_sec'],
        })

    if not rows:
        return

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print('\n=== Phase 4A: FLOW + FedGCC Trade-Off Summary ===')
    print('| Experiment | gamma | Agg | EF | MSE | MAE | R2 | Uplink (MB) | Savings |')
    print('| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |')
    for r in rows:
        ef_str = 'Yes' if r['error_feedback'] else ('N/A' if r['gamma'] >= 1.0 else 'No')
        print(
            f"| {r['experiment']} | {r['gamma']:.2f} | {r['agg']} | {ef_str} "
            f"| {r['mse']:.4f} | {r['mae']:.4f} | {r['r2']:.4f} "
            f"| {r['uplink_mb']:.2f} | {r['compression_x']:.1f}x |"
        )
    print(f'\nSaved summary CSV to {csv_path}')


def main():
    parser = argparse.ArgumentParser(description='Run Phase 4A FLOW + FedGCC trade-off experiments')
    parser.add_argument('--file', type=str, default='milano.h5')
    parser.add_argument('--type', type=str, default='net')
    parser.add_argument('--backbone', type=str, default='bert', choices=['bert', 'gpt2'])
    parser.add_argument('--client_frac', type=float, default=0.2)
    parser.add_argument('--k', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', type=str, default='mps', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--out_dir', type=str, default='results/flow_fedgcc')
    parser.add_argument('--skip_existing', action='store_true')
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = Path(args.file).stem
    py = sys.executable

    # Reuse identical Phase 3 dense baseline if matching config already exists
    dense_ref = REPO_ROOT / 'results' / 'flow' / 'ablation_ref_p16_s8.json'
    dense_target = out_dir / f'{ds}_{args.backbone}_dense_mean.json'
    if (
        not dense_target.exists()
        and dense_ref.exists()
        and ds == 'milano'
        and args.type == 'net'
        and args.backbone == 'bert'
        and abs(args.client_frac - 0.2) < 1e-6
        and args.seed == 1
    ):
        shutil.copy2(dense_ref, dense_target)
        print(f'Reused identical Phase 3 baseline -> {dense_target.name}')

    experiments = [
        # 1. Dense uncompressed baseline (100%)
        ('FLOW (Dense, mean)', f'{ds}_{args.backbone}_dense_mean.json',
         ['--gamma', '1.0', '--agg', 'mean']),
        # 2. FLOW + FedGCC (k-relevant + EF) across sparsity levels 100%, 10%, 5%, 1%
        ('FLOW + FedGCC (100%, k-rel)', f'{ds}_{args.backbone}_krel_g1.0.json',
         ['--gamma', '1.0', '--agg', 'k-relevant', '--k', str(args.k)]),
        ('FLOW + FedGCC (10%, k-rel+EF)', f'{ds}_{args.backbone}_krel_g0.1.json',
         ['--gamma', '0.1', '--agg', 'k-relevant', '--k', str(args.k)]),
        ('FLOW + FedGCC (5%, k-rel+EF)', f'{ds}_{args.backbone}_krel_g0.05.json',
         ['--gamma', '0.05', '--agg', 'k-relevant', '--k', str(args.k)]),
        ('FLOW + FedGCC (1%, k-rel+EF)', f'{ds}_{args.backbone}_krel_g0.01.json',
         ['--gamma', '0.01', '--agg', 'k-relevant', '--k', str(args.k)]),
        # 3. Sparsification + EF without correlation (agg=mean) at 10% and 1%
        ('FLOW + TopK (10%, mean+EF)', f'{ds}_{args.backbone}_mean_g0.1.json',
         ['--gamma', '0.1', '--agg', 'mean']),
        ('FLOW + TopK (1%, mean+EF)', f'{ds}_{args.backbone}_mean_g0.01.json',
         ['--gamma', '0.01', '--agg', 'mean']),
        # 4. Ablation: Top-1% WITHOUT Error Feedback
        ('FLOW + FedGCC (1%, k-rel, NO EF)', f'{ds}_{args.backbone}_krel_g0.01_noef.json',
         ['--gamma', '0.01', '--agg', 'k-relevant', '--k', str(args.k), '--no_error_feedback']),
    ]

    entries: List[Tuple[str, Path]] = []
    for label, fname, extra in experiments:
        jp = out_dir / fname
        entries.append((label, jp))
        if args.skip_existing and jp.exists():
            print(f'Skipping existing {fname}')
            continue
        cmd = [
            py, '-m', 'flow.train_flow',
            '--backbone', args.backbone,
            '--file', args.file,
            '--type', args.type,
            '--client_frac', str(args.client_frac),
            '--seed', str(args.seed),
            '--device', args.device,
            '--result_json', str(jp),
        ] + extra
        run_cmd(cmd, label)

    summarize(entries, out_dir / f'{ds}_{args.backbone}_tradeoff_summary.csv')


if __name__ == '__main__':
    main()
