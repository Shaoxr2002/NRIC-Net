"""Sequential NRIC budgets, ablations, and Q3A/Q4 review experiments.

Review order: N1 N2 N3 N4 R1_FIXED R2_WINDOW A1 A2 A3. N5 is the
existing full A0 reference and is deliberately not retrained by this suite.
Every selected run starts independently from encoder pretraining, unless
--continue_suite resumes that same run's own last.pth.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {
    'A0': 'building_bda_xbd_nric.yaml',
    'A1': 'building_bda_xbd_nric_a1.yaml',
    'A2': 'building_bda_xbd_nric_a2.yaml',
    'A3': 'building_bda_xbd_nric_a3.yaml',
    'C1': 'building_bda_xbd_nric_c1.yaml',
    'C2': 'building_bda_xbd_nric_c2.yaml',
    'N1': 'building_bda_xbd_nric_n1.yaml',
    'N2': 'building_bda_xbd_nric_n2.yaml',
    'N3': 'building_bda_xbd_nric_n3.yaml',
    'N4': 'building_bda_xbd_nric_n4.yaml',
    'R1_FIXED': 'building_bda_xbd_nric_r1_fixed.yaml',
    'R2_WINDOW': 'building_bda_xbd_nric_r2_window.yaml',
    'E_QUERY_ONLY': 'building_bda_xbd_nric_e_query_only.yaml',
    'E_KV_ONLY': 'building_bda_xbd_nric_e_kv_only.yaml',
}
ABLATIONS = ('A0', 'A1', 'A2', 'A3', 'C1', 'C2')
REVIEW_EXPERIMENTS = ('N1', 'N2', 'N3', 'N4', 'R1_FIXED', 'R2_WINDOW', 'A1', 'A2', 'A3')


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['budgets', 'ablations', 'review'], required=True)
    parser.add_argument('--iters', type=int, help='Independent training budget for ablations or review.')
    parser.add_argument('--experiments', nargs='+', choices=tuple(CONFIGS),
                        help='Optional subset in execution order. Review defaults to N1 N2 N3 N4 R1_FIXED R2_WINDOW A1 A2 A3; N5 reuses A0.')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--output_dir', type=Path)
    parser.add_argument('--train_dataset_path', default=str(ROOT / 'data/xBD/train'))
    parser.add_argument('--train_data_list_path', default=str(ROOT / 'data/xBD/train_set.txt'))
    parser.add_argument('--test_dataset_path', default=str(ROOT / 'data/xBD/test'))
    parser.add_argument('--test_data_list_path', default=str(ROOT / 'data/xBD/test_set.txt'))
    parser.add_argument('--encoder_pretrained_path', default=str(ROOT / 'pretrained_weight/vssm_tiny_0230_ckpt_epoch_262.pth'))
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--crop_size', type=int, default=512)
    parser.add_argument('--num_workers', type=int, default=6)
    parser.add_argument('--eval_num_workers', type=int, default=0)
    parser.add_argument('--proposal_threshold', type=float, default=None,
                        help='Optional common TRAIN/EVAL proposal threshold; otherwise retain each YAML value.')
    parser.add_argument('--device', default='0', help='Physical GPU exposed through CUDA_VISIBLE_DEVICES.')
    parser.add_argument('--continue_suite', action='store_true', help='Skip completed runs and resume interrupted runs from last.pth.')
    parser.add_argument('--dry_run', action='store_true', help='Print commands only; create no files and launch nothing.')
    return parser


def build_plan(args):
    import yaml

    if args.mode in ('ablations', 'review') and (args.iters is None or args.iters <= 0):
        raise ValueError('--mode ablations/review requires a positive --iters')
    if args.mode == 'budgets' and args.iters is not None:
        raise ValueError('Budget mode always runs three fresh experiments: 80000, 90000, 100000.')
    if args.mode == 'budgets' and args.experiments is not None:
        raise ValueError('--experiments is only available with --mode ablations or review')
    default_experiments = REVIEW_EXPERIMENTS if args.mode == 'review' else ABLATIONS
    selected = args.experiments if args.experiments is not None else default_experiments
    if len(set(selected)) != len(selected):
        raise ValueError('--experiments must not contain duplicates')
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('--seeds must not contain duplicates')
    if args.batch_size < 1 or args.crop_size < 1 or min(args.num_workers, args.eval_num_workers) < 0:
        raise ValueError('Invalid batch, crop or worker count')
    if args.proposal_threshold is not None and not 0 < args.proposal_threshold < 1:
        raise ValueError('--proposal_threshold must be between 0 and 1')
    default_directory = ('NRIC_Net_BUDGETS' if args.mode == 'budgets' else
                         f'NRIC_Net_REVIEW_Q3A_Q4_A1_A3_{args.iters // 1000}K' if args.mode == 'review' else
                         f'NRIC_Net_ABLATIONS_{args.iters // 1000}K')
    output = (args.output_dir or ROOT / 'changedetection/saved_models' /
              default_directory).resolve()
    experiments = [('A0', n) for n in (80000, 90000, 100000)] if args.mode == 'budgets' else [(a, args.iters) for a in selected]
    records = []
    for experiment, budget in experiments:
        for seed in args.seeds:
            config_path = ROOT / 'changedetection/configs/vssm1' / CONFIGS[experiment]
            with config_path.open(encoding='utf-8') as stream:
                config = yaml.safe_load(stream)
            threshold = (float(config['INFERENCE']['PROPOSAL_THRESHOLD']) if args.proposal_threshold is None
                         else args.proposal_threshold)
            threshold_tag = format(threshold, '.10f').rstrip('0').rstrip('.').replace('.', '')
            name = f'NRIC_Net_Tiny_{experiment}_{budget // 1000}K_P{threshold_tag}_S{seed}'
            command = [sys.executable, '-u', str(ROOT / 'changedetection/script/train_nric.py'),
                       '--cfg', str(config_path),
                       '--dataset', 'xBD', '--model_type', 'MambaBDA_Tiny',
                       '--batch_size', str(args.batch_size), '--crop_size', str(args.crop_size),
                       '--max_iters', str(budget), '--seed', str(seed),
                       '--num_workers', str(args.num_workers), '--eval_num_workers', str(args.eval_num_workers),
                       '--checkpoint_interval_iters', '5000', '--model_param_path', str(output), '--run_name', name]
            for field in ('train_dataset_path', 'train_data_list_path', 'test_dataset_path',
                          'test_data_list_path', 'encoder_pretrained_path'):
                command += ['--' + field, str(getattr(args, field))]
            if args.proposal_threshold is not None:
                command += ['--opts', 'INFERENCE.PROPOSAL_THRESHOLD', str(args.proposal_threshold)]
            records.append({'experiment': experiment, 'max_iters': budget, 'seed': seed,
                            'proposal_threshold': threshold,
                            'run_name': name, 'run_dir': str(output / name),
                            'command': command, 'status': 'planned'})
    return output, records


def write_results(output, records):
    (output / 'experiment_manifest.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    rows = []
    for record in records:
        row = {key: record[key] for key in ('experiment', 'max_iters', 'seed', 'run_name', 'status')}
        row['wall_seconds_this_launch'] = record.get('wall_seconds')
        path = Path(record['run_dir']) / 'training_summary.json'
        if record['status'] in ('completed', 'already_completed') and path.is_file():
            summary = json.loads(path.read_text(encoding='utf-8'))
            row.update({key: summary.get(key) for key in ('optimizer_updates', 'skipped_empty_crops', 'parameters', 'training_wall_seconds')})
            best = summary.get('best') or {}
            row['best_iteration'] = best.get('iteration')
            for prefix, metrics in (
                ('best_', best.get('results', {}).get('Validation', {})),
                ('last_', (summary.get('last') or {}).get('Validation', {})),
            ):
                row.update({prefix + key: value for key, value in metrics.items()})
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'experiment_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = get_parser().parse_args(argv)
    output, records = build_plan(args)
    if args.dry_run:
        for record in records:
            print(f"CUDA_VISIBLE_DEVICES={args.device} " + shlex.join(record['command']))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'experiment_manifest.json'
    if manifest.exists():
        if not args.continue_suite:
            raise FileExistsError(f'{output} already contains a suite; use a new directory or --continue_suite')
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        signature = lambda runs: [(r['run_name'], r['command']) for r in runs]
        # Only an unchanged prefix can be resumed/extended; never insert a fresh
        # A0 before already-recorded A1-A3 runs. Select that old subset explicitly.
        if signature(previous) != signature(records[:len(previous)]):
            raise ValueError('The existing suite is not an unchanged prefix of this plan; use a separate output_dir.')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, PYTHONUNBUFFERED='1')
    write_results(output, records)
    for record in records:
        run_dir = Path(record['run_dir'])
        summary = run_dir / 'training_summary.json'
        command = list(record['command'])
        if args.continue_suite and summary.exists() and json.loads(summary.read_text(encoding='utf-8')).get('status') == 'complete':
            record['status'] = 'already_completed'
            write_results(output, records)
            continue
        if args.continue_suite and (run_dir / 'last.pth').exists():
            command += ['--resume_training_path', str(run_dir / 'last.pth')]
        elif (run_dir / 'train_metrics.csv').exists():
            raise FileExistsError(f'{run_dir} has training data but no resumable last.pth')
        run_dir.mkdir(parents=True, exist_ok=True)
        record['status'] = 'running'
        record['executed_command'] = command
        write_results(output, records)
        print('\n' + shlex.join(command), flush=True)
        started = time.perf_counter()
        with (run_dir / 'console.log').open('a', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                record['status'] = 'interrupted'
                record['wall_seconds'] = time.perf_counter() - started
                write_results(output, records)
                raise
        record['wall_seconds'] = time.perf_counter() - started
        record['returncode'] = code
        record['status'] = 'completed' if code == 0 else 'failed'
        write_results(output, records)
        if code:
            raise RuntimeError(f"{record['run_name']} failed ({code}); see {run_dir / 'console.log'}")
    print(f'All selected runs completed. Summary: {output / "experiment_summary.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
