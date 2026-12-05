#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run FLOW (GPT-2 / BERT + LoRA) and DLinear benchmarks, ablations, and few-shot sweeps."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent

# Published Table I MSE targets from Wang et al., IEEE ICCT 2025
PAPER_TABLE1_MSE = {
    ('DLinear(Isolated)', 'milano', 'call'): 0.360,
    ('DLinear(Isolated)', 'milano', 'net'): 0.480,
    ('DLinear(Isolated)', 'milano', 'sms'): 0.851,
    ('DLinear(Isolated)', 'trento', 'call'): 1.712,
    ('DLinear(Isolated)', 'trento', 'net'): 5.953,
    ('DLinear(Isolated)', 'trento', 'sms'): 4.935,
    ('FLOW(GPT2)', 'milano', 'call'): 0.192,
    ('FLOW(GPT2)', 'milano', 'net'): 0.254,
    ('FLOW(GPT2)', 'milano', 'sms'): 0.840,
    ('FLOW(GPT2)', 'trento', 'call'): 1.392,
    ('FLOW(GPT2)', 'trento', 'net'): 2.962,
    ('FLOW(GPT2)', 'trento', 'sms'): 4.108,
    ('FLOW(BERT)', 'milano', 'call'): 0.157,
    ('FLOW(BERT)', 'milano', 'net'): 0.238,
    ('FLOW(BERT)', 'milano', 'sms'): 0.845,
    ('FLOW(BERT)', 'trento', 'call'): 1.399,
    ('FLOW(BERT)', 'trento', 'net'): 2.902,
    ('FLOW(BERT)', 'trento', 'sms'): 4.083,
}


def run_one(cmd: List[str], label: str) -> None:
    print(f'\n>>> Running {label} ...', flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def load_summary_row(json_path: Path) -> Dict[str, object]:
    with open(json_path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    cfg = d['config']
    m = d['metrics']
    c = d['comm']
    ds = Path(cfg['file']).stem
    key = (d['algorithm'], ds, cfg['type'])
    return {
        'run': json_path.stem,
        'algorithm': d['algorithm'],
        'dataset': ds,
        'type': cfg['type'],
        'data_frac': cfg.get('data_frac', 1.0),
        'patch': f"{cfg.get('patch_len', '-')}/{cfg.get('stride', '-')}",
        'lr': cfg.get('lr', '-'),
        'mse': m['mse'],
        'paper_mse': PAPER_TABLE1_MSE.get(key, ''),
        'mae': m['mae'],
        'r2': m['r2'],
        'uplink_mb': c['uplink_mb'],
        'runtime_sec': d['runtime_sec'],
    }


def write_summary(paths: List[Path], csv_path: Path) -> None:
    rows = [load_summary_row(p) for p in paths if p.exists()]
    if not rows:
        return
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print('\n=== FLOW Benchmark Summary ===')
    print('| Run | Algorithm | Dataset | Type | Frac | MSE | Paper MSE | MAE | R2 | Uplink (MB) | Time (s) |')
    print('| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for r in rows:
        p_mse = f"{r['paper_mse']:.3f}" if isinstance(r['paper_mse'], float) else '-'
        print(
            f"| {r['run']} | {r['algorithm']} | {r['dataset']} | {r['type']} | {r['data_frac']:.2f} "
            f"| {r['mse']:.4f} | {p_mse} | {r['mae']:.4f} | {r['r2']:.4f} "
            f"| {r['uplink_mb']:.2f} | {r['runtime_sec']:.1f} |"
        )
    print(f'\nSaved summary CSV to {csv_path}')


def main():
    parser = argparse.ArgumentParser(description='Run FLOW benchmark, ablation, and few-shot suite')
    parser.add_argument('--files', nargs='+', default=['milano.h5', 'trento.h5'])
    parser.add_argument('--types', nargs='+', default=['call', 'net', 'sms'])
    parser.add_argument('--backbones', nargs='+', default=['dlinear', 'gpt2', 'bert'],
                        choices=['dlinear', 'gpt2', 'bert'])
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--client_frac', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out_dir', type=str, default='results/flow')
    parser.add_argument('--include_ablation', action='store_true')
    parser.add_argument('--include_fewshot', action='store_true')
    parser.add_argument('--skip_existing', action='store_true')
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    paths: List[Path] = []

    def maybe_run(label: str, extra_args: List[str], json_name: str):
        jp = out_dir / json_name
        paths.append(jp)
        if args.skip_existing and jp.exists():
            print(f'Skipping existing {jp.name}')
            return
        cmd = [
            py, '-m', 'flow.train_flow',
            '--seed', str(args.seed),
            '--device', args.device,
            '--result_json', str(jp),
        ] + extra_args
        run_one(cmd, label)

    # 1. Main Table I matrix
    for file_name in args.files:
        ds = Path(file_name).stem
        for traffic_type in args.types:
            for bb in args.backbones:
                extra = [
                    '--backbone', bb,
                    '--file', file_name,
                    '--type', traffic_type,
                    '--client_frac', str(args.client_frac),
                ]
                maybe_run(f'{bb} {ds} {traffic_type}', extra, f'{bb}_{ds}_{traffic_type}.json')

    # 2. Hyperparameter & component ablation on Milano Net (documents paper-omitted defaults)
    if args.include_ablation:
        ablation_cases = [
            ('ablation_patch8_s4', ['--backbone', 'bert', '--file', 'milano.h5', '--type', 'net',
                                    '--patch_len', '8', '--stride', '4', '--client_frac', str(args.client_frac)]),
            ('ablation_patch24_s8', ['--backbone', 'bert', '--file', 'milano.h5', '--type', 'net',
                                     '--patch_len', '24', '--stride', '8', '--client_frac', str(args.client_frac)]),
            ('ablation_lr5e-4', ['--backbone', 'bert', '--file', 'milano.h5', '--type', 'net',
                                 '--lr', '5e-4', '--client_frac', str(args.client_frac)]),
            ('ablation_lr1e-4', ['--backbone', 'bert', '--file', 'milano.h5', '--type', 'net',
                                 '--lr', '1e-4', '--client_frac', str(args.client_frac)]),
            ('ablation_no_prompt', ['--backbone', 'bert', '--file', 'milano.h5', '--type', 'net',
                                    '--no_prompt', '--client_frac', str(args.client_frac)]),
            ('ablation_no_lora', ['--backbone', 'bert', '--file', 'milano.h5', '--type', 'net',
                                  '--no_lora', '--client_frac', str(args.client_frac)]),
        ]
        for tag, extra in ablation_cases:
            maybe_run(tag, extra, f'{tag}.json')

    # 3. Few-shot learning check on Trento Net (5% and 10% training data, Table II)
    if args.include_fewshot:
        for frac in [0.05, 0.10]:
            for bb in ['dlinear', 'bert']:
                maybe_run(
                    f'fewshot_{bb}_trento_net_f{frac}',
                    ['--backbone', bb, '--file', 'trento.h5', '--type', 'net',
                     '--data_frac', str(frac), '--client_frac', str(args.client_frac)],
                    f'fewshot_{bb}_trento_net_f{frac}.json',
                )

    write_summary(paths, out_dir / 'flow_summary.csv')


if __name__ == '__main__':
    main()
