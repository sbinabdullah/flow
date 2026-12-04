#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the full FedGCC comparison table (Table II), ablation, and sensitivity sweeps (Fig. 6 & 8)."""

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


def _run_job(name: str, cmd: List[str], workers: int) -> Tuple[str, str]:
    env = os.environ.copy()
    if workers > 1:
        threads = str(max(1, (os.cpu_count() or 4) // workers))
        env.setdefault('OMP_NUM_THREADS', threads)
        env.setdefault('MKL_NUM_THREADS', threads)
        env.setdefault('OPENBLAS_NUM_THREADS', threads)

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'Job {name} failed (exit {proc.returncode}):\n{proc.stdout}')
    last_line = next((line.strip() for line in reversed(proc.stdout.splitlines()) if line.strip()), '')
    return name, last_line


def build_jobs(out_dir: Path, rounds: int, seed: int, device: str, include_sensitivity: bool):
    py = sys.executable
    fedgcc = str(REPO_ROOT / 'fed_gcc_algo.py')
    fedprox = str(REPO_ROOT / 'fed_prox_algo.py')

    jobs = []
    table2_paths: List[Path] = []

    def add_job(tag: str, cmd: List[str], json_path: Path, in_table2: bool = False):
        if in_table2:
            table2_paths.append(json_path)
        jobs.append((tag, cmd + ['--result_json', str(json_path)], json_path))

    # 1. Table II comparison & Fig. 6 convergence/communication curves on Milano & Trentino
    for file_name in ['milano.h5', 'trento.h5']:
        ds = Path(file_name).stem
        base_common = [
            '--file', file_name, '--type', 'net', '--model', 'mlp',
            '--rounds', str(rounds), '--seed', str(seed), '--device', device,
        ]

        # Baselines: FedAvg, FedProx (mu=0.01, 0.1, 1.0), FedAtt
        add_job(
            f'{ds}_fedavg',
            [py, fedprox, '--method', 'fedavg'] + base_common,
            out_dir / f'{ds}_fedavg.json',
            in_table2=True,
        )
        for mu in [0.01, 0.1, 1.0]:
            add_job(
                f'{ds}_fedprox_mu{mu}',
                [py, fedprox, '--method', 'fedprox', '--mu', str(mu)] + base_common,
                out_dir / f'{ds}_fedprox_mu{mu}.json',
                in_table2=True,
            )
        add_job(
            f'{ds}_fedatt',
            [py, fedprox, '--method', 'fedatt'] + base_common,
            out_dir / f'{ds}_fedatt.json',
            in_table2=True,
        )

        # Compressed FedAvg / FedCOMGATE-like baseline (agg=mean, gamma=0.01)
        add_job(
            f'{ds}_fedgcc_mean_g0.01',
            [py, fedgcc, '--agg', 'mean', '--gamma', '0.01'] + base_common,
            out_dir / f'{ds}_fedgcc_mean_g0.01.json',
            in_table2=True,
        )

        # FedGCC across all 3 correlation strategies at gamma=0.01 and gamma=0.1
        for gamma in [0.01, 0.1]:
            for agg in ['k-relevant', 'delta-threshold', 'all-correlated']:
                add_job(
                    f'{ds}_fedgcc_{agg}_g{gamma}',
                    [py, fedgcc, '--agg', agg, '--gamma', str(gamma), '--k', '4', '--delta', '0.5'] + base_common,
                    out_dir / f'{ds}_fedgcc_{agg}_g{gamma}.json',
                    in_table2=True,
                )

        # Extra compression ratios for Fig. 6 (gamma=0.05, 1.0 for k-relevant)
        for gamma in [0.05, 1.0]:
            add_job(
                f'{ds}_fedgcc_k-relevant_g{gamma}',
                [py, fedgcc, '--agg', 'k-relevant', '--gamma', str(gamma), '--k', '4'] + base_common,
                out_dir / f'{ds}_fedgcc_k-relevant_g{gamma}.json',
            )

    # 2. Ablation on Error Feedback & Gradient Tracking (Trentino, gamma=0.01)
    ablation_base = [
        py, fedgcc, '--file', 'trento.h5', '--type', 'net', '--model', 'mlp',
        '--agg', 'k-relevant', '--gamma', '0.01', '--k', '4',
        '--rounds', str(rounds), '--seed', str(seed), '--device', device,
    ]
    add_job(
        'trento_ablation_no_ef',
        ablation_base + ['--no_error_feedback'],
        out_dir / 'trento_ablation_no_ef.json',
    )
    add_job(
        'trento_ablation_no_gt',
        ablation_base + ['--no_grad_tracking'],
        out_dir / 'trento_ablation_no_gt.json',
    )
    add_job(
        'trento_ablation_no_ef_no_gt',
        ablation_base + ['--no_error_feedback', '--no_grad_tracking'],
        out_dir / 'trento_ablation_no_ef_no_gt.json',
    )

    if include_sensitivity:
        sens_dir = out_dir / 'sensitivity'
        sens_dir.mkdir(parents=True, exist_ok=True)
        t_base = [
            py, fedgcc, '--file', 'trento.h5', '--type', 'net', '--model', 'mlp',
            '--rounds', str(rounds), '--seed', str(seed), '--device', device,
        ]

        # (a) Compression ratio gamma across 3 aggregation strategies
        for agg in ['k-relevant', 'delta-threshold', 'all-correlated']:
            for gamma in [0.01, 0.05, 0.1, 0.5, 1.0]:
                add_job(
                    f'sens_gamma_{agg}_{gamma}',
                    t_base + ['--agg', agg, '--gamma', str(gamma), '--k', '4', '--delta', '0.5'],
                    sens_dir / f'gamma_{agg}_{gamma}.json',
                )

        # (b) k-relevant sweep (at gamma=0.1, per Section V-G2)
        for k_val in [1, 2, 3, 4, 5, 6]:
            add_job(
                f'sens_k_{k_val}',
                t_base + ['--agg', 'k-relevant', '--gamma', '0.1', '--k', str(k_val)],
                sens_dir / f'k_{k_val}.json',
            )

        # (c) delta-threshold sweep (at gamma=0.1, per Section V-G2)
        for d_val in [0.4, 0.5, 0.6, 0.7, 0.8]:
            add_job(
                f'sens_delta_{d_val}',
                t_base + ['--agg', 'delta-threshold', '--gamma', '0.1', '--delta', str(d_val)],
                sens_dir / f'delta_{d_val}.json',
            )

        # (d) Input window size p sweep
        for p_val in [3, 4, 5, 6, 7, 8]:
            for agg in ['k-relevant', 'delta-threshold', 'all-correlated']:
                add_job(
                    f'sens_p_{agg}_{p_val}',
                    t_base + ['--agg', agg, '--gamma', '0.1', '--window_size', str(p_val)],
                    sens_dir / f'p_{agg}_{p_val}.json',
                )

        # (e) Local updates tau sweep
        for tau_val in [2, 4, 6, 8, 10]:
            for agg in ['k-relevant', 'delta-threshold', 'all-correlated']:
                add_job(
                    f'sens_tau_{agg}_{tau_val}',
                    t_base + ['--agg', agg, '--gamma', '0.1', '--tau', str(tau_val)],
                    sens_dir / f'tau_{agg}_{tau_val}.json',
                )

        # (f) Local batch size sweep
        for bs_val in [10, 20, 30, 40, 50]:
            for agg in ['k-relevant', 'delta-threshold', 'all-correlated']:
                add_job(
                    f'sens_bs_{agg}_{bs_val}',
                    t_base + ['--agg', agg, '--gamma', '0.1', '--local_bs', str(bs_val)],
                    sens_dir / f'bs_{agg}_{bs_val}.json',
                )

    return jobs, table2_paths


def summarize_table2(table2_paths: List[Path], csv_path: Path) -> None:
    rows: List[Dict[str, object]] = []
    for p in table2_paths:
        if not p.exists():
            continue
        with open(p, 'r', encoding='utf-8') as f:
            d = json.load(f)
        cfg = d['config']
        m = d['metrics']
        c = d['comm']
        gamma = cfg.get('gamma', 1.0)
        rows.append({
            'dataset': Path(cfg['file']).stem,
            'algorithm': d['algorithm'],
            'gamma': gamma,
            'mse': m['mse'],
            'rmse': m['rmse'],
            'mae': m['mae'],
            'nrmse': m['nrmse'],
            'r2': m['r2'],
            'uplink_mb': c['uplink_mb'],
            'total_mb': c['total_mb'],
            'runtime_sec': d['runtime_sec'],
        })

    if not rows:
        return
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print('\n=== FedGCC vs. Baselines Summary (TrafficMLP, 200 Rounds) ===')
    print('| Dataset | Algorithm | gamma | MSE | RMSE | MAE | R2 | Uplink (MB) |')
    print('| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for r in rows:
        print(
            f"| {r['dataset']} | {r['algorithm']} | {r['gamma']:.2f} "
            f"| {r['mse']:.4f} | {r['rmse']:.4f} | {r['mae']:.4f} "
            f"| {r['r2']:.4f} | {r['uplink_mb']:.3f} |"
        )
    print(f'\nSaved summary CSV to {csv_path}')


def main():
    parser = argparse.ArgumentParser(description='Run full FedGCC benchmark and sensitivity suite')
    parser.add_argument('--rounds', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', type=str, default='cpu', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--out_dir', type=str, default='results/fedgcc')
    parser.add_argument('--skip_sensitivity', action='store_true')
    parser.add_argument('--skip_existing', action='store_true')
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, table2_paths = build_jobs(
        out_dir, rounds=args.rounds, seed=args.seed, device=args.device,
        include_sensitivity=not args.skip_sensitivity,
    )

    pending = [
        (tag, cmd) for tag, cmd, path in jobs
        if not (args.skip_existing and path.exists())
    ]
    print(f'Running {len(pending)}/{len(jobs)} jobs with {args.workers} workers ...', flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_job, tag, cmd, args.workers): tag for tag, cmd in pending}
        for fut in as_completed(futures):
            tag, line = fut.result()
            done += 1
            if done % 10 == 0 or done == len(pending):
                print(f'  [{done}/{len(pending)}] {tag}: {line}', flush=True)

    summarize_table2(table2_paths, out_dir / 'table2_summary.csv')


if __name__ == '__main__':
    main()
