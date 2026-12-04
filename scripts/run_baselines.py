#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local experiment runner for FedAvg, FedAtt, and FedDA baselines.

Replaces the Slurm batch scripts (run_avg.sh, run_att.sh, run_milano.sh,
run_trento.sh) for local execution on macOS MPS, CUDA, or CPU, saving
structured JSON metrics per run and a combined CSV/Markdown summary table.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

ALGO_SCRIPT = {
    'fedavg': 'fed_avg_algo.py',
    'fedatt': 'fed_att_algo.py',
    'fedda': 'fed_dual_att.py',
}


def build_command(args, algo: str, file_name: str, traffic_type: str, result_json: Path) -> List[str]:
    script = str(REPO_ROOT / ALGO_SCRIPT[algo])
    cmd = [
        sys.executable,
        script,
        '--file', file_name,
        '--type', traffic_type,
        '--bs', str(args.bs),
        '--frac', str(args.frac),
        '--lr', str(args.lr),
        '--opt', args.opt,
        '--epochs', str(args.epochs),
        '--local_epoch', str(args.local_epoch),
        '--local_bs', str(args.local_bs),
        '--close_size', str(args.close_size),
        '--period_size', str(args.period_size),
        '--hidden_dim', str(args.hidden_dim),
        '--out_dim', str(args.out_dim),
        '--seed', str(args.seed),
        '--device', args.device,
        '--directory', str(Path(args.out_dir) / 'raw') + os.sep,
        '--result_json', str(result_json),
    ]
    if algo == 'fedda':
        cmd.extend([
            '--cluster', str(args.cluster),
            '--rho', str(args.rho),
            '--w_epoch', str(args.w_epoch),
            '--w_lr', str(args.w_lr),
            '--phi', str(args.phi),
        ])
    return cmd


def load_row(json_path: Path) -> Dict[str, object]:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    cfg = data['config']
    m = data['metrics']
    c = data['comm']
    return {
        'algorithm': data['algorithm'],
        'dataset': Path(cfg['file']).stem,
        'type': cfg['type'],
        'device': data['device'],
        'epochs': cfg['epochs'],
        'seed': cfg['seed'],
        'mse': m['mse'],
        'rmse': m['rmse'],
        'mae': m['mae'],
        'nrmse': m['nrmse'],
        'r2': m['r2'],
        'uplink_plus_aux_mb': c['uplink_plus_aux_mb'],
        'total_mb': c['total_mb'],
        'runtime_sec': data['runtime_sec'],
    }


def write_summary(rows: List[Dict[str, object]], csv_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print('\n=== Baseline Summary ===')
    header = (
        '| Algorithm | Dataset | Type | MSE | RMSE | MAE | NRMSE | R2 | '
        'Uplink+Aux (MB) | Total (MB) | Time (s) |'
    )
    sep = (
        '| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |'
    )
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| {r['algorithm']} | {r['dataset']} | {r['type']} "
            f"| {r['mse']:.4f} | {r['rmse']:.4f} | {r['mae']:.4f} "
            f"| {r['nrmse']:.4f} | {r['r2']:.4f} "
            f"| {r['uplink_plus_aux_mb']:.2f} | {r['total_mb']:.2f} | {r['runtime_sec']:.1f} |"
        )
    print(f'\nSaved CSV summary to {csv_path}')


def parse_args():
    parser = argparse.ArgumentParser(description='Run FedAvg, FedAtt, and FedDA baselines locally')
    parser.add_argument('--files', nargs='+', default=['milano.h5', 'trento.h5'])
    parser.add_argument('--types', nargs='+', default=['net', 'sms', 'call'])
    parser.add_argument('--algos', nargs='+', default=['fedavg', 'fedatt', 'fedda'],
                        choices=['fedavg', 'fedatt', 'fedda'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--w_epoch', type=int, default=150)
    parser.add_argument('--w_lr', type=float, default=1e-1)
    parser.add_argument('--cluster', type=int, default=16)
    parser.add_argument('--rho', type=float, default=0.2)
    parser.add_argument('--phi', type=float, default=1.0)
    parser.add_argument('--bs', type=int, default=100)
    parser.add_argument('--frac', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--opt', type=str, default='sgd')
    parser.add_argument('--local_epoch', type=int, default=1)
    parser.add_argument('--local_bs', type=int, default=20)
    parser.add_argument('--close_size', type=int, default=3)
    parser.add_argument('--period_size', type=int, default=3)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--out_dim', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--out_dir', type=str, default='results/baselines')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of concurrent experiment processes')
    parser.add_argument('--skip_existing', action='store_true',
                        help='Skip runs whose JSON output already exists')
    return parser.parse_args()


def _run_one(
    idx: int,
    total_runs: int,
    algo: str,
    file_name: str,
    traffic_type: str,
    cmd: List[str],
    workers: int,
) -> Tuple[int, str, str]:
    env = os.environ.copy()
    if workers > 1:
        threads = str(max(1, (os.cpu_count() or 4) // workers))
        env.setdefault('OMP_NUM_THREADS', threads)
        env.setdefault('MKL_NUM_THREADS', threads)
        env.setdefault('OPENBLAS_NUM_THREADS', threads)

    print(f'[{idx}/{total_runs}] Starting {algo.upper()} on {file_name} ({traffic_type}) ...', flush=True)
    if workers == 1:
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        return idx, f'{algo}:{file_name}:{traffic_type}', ''

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f'Run {algo} {file_name} ({traffic_type}) failed (exit {proc.returncode}):\n{proc.stdout}'
        )
    last_line = next((line.strip() for line in reversed(proc.stdout.splitlines()) if line.strip()), '')
    print(f'[{idx}/{total_runs}] Finished {algo.upper()} on {file_name} ({traffic_type}): {last_line}', flush=True)
    return idx, f'{algo}:{file_name}:{traffic_type}', last_line


def main():
    args = parse_args()
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    result_paths: List[Path] = []
    jobs = []
    total_runs = len(args.files) * len(args.types) * len(args.algos)
    idx = 0

    for file_name in args.files:
        dataset_stem = Path(file_name).stem
        for traffic_type in args.types:
            for algo in args.algos:
                idx += 1
                result_json = out_dir / f'{algo}_{dataset_stem}_{traffic_type}_seed{args.seed}.json'
                result_paths.append(result_json)

                if args.skip_existing and result_json.exists():
                    print(f'[{idx}/{total_runs}] Skipping existing {result_json.name}')
                    continue

                cmd = build_command(args, algo, file_name, traffic_type, result_json)
                jobs.append((idx, algo, file_name, traffic_type, cmd))

    if args.workers <= 1:
        for j_idx, algo, file_name, traffic_type, cmd in jobs:
            _run_one(j_idx, total_runs, algo, file_name, traffic_type, cmd, workers=1)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(_run_one, j_idx, total_runs, algo, file_name, traffic_type, cmd, args.workers)
                for j_idx, algo, file_name, traffic_type, cmd in jobs
            ]
            for fut in as_completed(futures):
                fut.result()

    rows = [load_row(p) for p in result_paths if p.exists()]
    write_summary(rows, out_dir / 'baselines_summary.csv')


if __name__ == '__main__':
    main()
