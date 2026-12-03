"""Adaptive-region reference-conditioned interaction on the existing trainer lifecycle.

Architecture/losses live in models/utils_func, not in the shared engine.
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from changedetection.datasets.building_damage_assessment_nric import (
    build_nric_loader, normalize_images,
)
from changedetection.engine.nric import NRICEngine
from changedetection.evaluation.evaluate_nric import evaluate_nric
from changedetection.logging_utils import format_log_block
from changedetection.utils_func.damage_loss_nric import nric_loss


def append_csv(path, row):
    path = Path(path)
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def upsert_validation(path, row):
    """A recovered pending validation replaces its iteration, not duplicates it."""
    path = Path(path)
    rows = []
    if path.exists():
        with path.open(newline='', encoding='utf-8') as stream:
            rows = [old for old in csv.DictReader(stream) if int(old['iteration']) != row['iteration']]
    rows.append(row)
    rows.sort(key=lambda item: int(item['iteration']))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)


class NRICTrainer(NRICEngine):
    task_name = 'nric'
    best_checkpoint_name = 'best_model.pth'
    latest_checkpoint_name = 'last.pth'

    def __init__(self, args):
        self._resume_payload = None
        self._phase = 'training'
        self._metric_sums = {}
        self._metric_count = 0
        self.skipped_empty_crops = 0
        self._elapsed_before_resume = 0.0
        self._validation_seconds = 0.0
        self._train_peak_allocated = 0
        self._train_peak_reserved = 0
        self._metric_start_iteration = 0
        self._run_started = None
        self._window_start = time.perf_counter()
        super().__init__(args)
        self.log_interval = int(self.config['TRAIN']['LOG_INTERVAL'])
        self.metric_interval = int(self.config['TRAIN']['METRICS_INTERVAL'])
        self.checkpoint_interval = int(args.checkpoint_interval_iters)
        self.validation_points = {int(x) for x in self.config['TRAIN']['VAL_MILESTONES']
                                  if 0 < int(x) <= self.total_iterations}
        self.validation_points.add(self.total_iterations)
        self.config['TRAIN']['VAL_MILESTONES'] = sorted(self.validation_points)
        Path(self.model_save_path, 'config.yaml').write_text(
            yaml.safe_dump(self.config, sort_keys=False), encoding='utf-8')
        Path(self.model_save_path, 'run_arguments.json').write_text(
            json.dumps(vars(args), indent=2, default=str), encoding='utf-8')

    def load_config(self, args):
        with Path(args.cfg).open(encoding='utf-8') as stream:
            config = yaml.safe_load(stream)
        options = list(args.opts or [])
        if len(options) % 2:
            raise ValueError('--opts requires KEY VALUE pairs')
        for key, value in zip(options[::2], options[1::2]):
            node = config
            fields = key.split('.')
            for field in fields[:-1]:
                node = node[field]
            node[fields[-1]] = yaml.safe_load(value)
        for attr, section, key in (
            ('max_iters', 'TRAIN', 'MAX_ITERS'), ('batch_size', 'TRAIN', 'BATCH_SIZE'),
            ('crop_size', 'TRAIN', 'CROP_SIZE'), ('learning_rate', 'TRAIN', 'LEARNING_RATE'),
            ('weight_decay', 'TRAIN', 'WEIGHT_DECAY'),
            ('checkpoint_interval_iters', 'TRAIN', 'CHECKPOINT_INTERVAL'),
            ('num_workers', 'DATA', 'NUM_WORKERS'), ('eval_num_workers', 'DATA', 'EVAL_NUM_WORKERS')):
            value = getattr(args, attr, None)
            if value is None:
                value = config[section][key]
                setattr(args, attr, value)
            else:
                config[section][key] = value
        # Match the late-validation window to each independent training budget.
        # Explicit CLI milestones remain authoritative for custom experiments.
        dense_start = {80000: 55000, 90000: 65000}.get(args.max_iters)
        if dense_start is not None and 'TRAIN.VAL_MILESTONES' not in options[::2]:
            earlier = [int(x) for x in config['TRAIN']['VAL_MILESTONES'] if int(x) < dense_start]
            config['TRAIN']['VAL_MILESTONES'] = sorted(
                set(earlier) | set(range(dense_start, args.max_iters + 1, 1000)))
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if args.resume_training_path:
            self._resume_payload = torch.load(args.resume_training_path, map_location='cpu', weights_only=False)
            if self._resume_payload['args_snapshot']['seed'] != args.seed:
                raise ValueError('Resume must retain --seed to preserve the dataset permutation and augmentation sequence.')
            previous = self._resume_payload['extra_state']['config']
            # Dataset expansion depends on max_iters: resume is not a new budget experiment.
            for section in ('MODEL', 'INFERENCE'):
                if previous[section] != config[section]:
                    raise ValueError(f'Resume must retain {section}; use a fresh run for an ablation.')
            for key in ('MAX_ITERS', 'BATCH_SIZE', 'CROP_SIZE', 'LEARNING_RATE', 'WEIGHT_DECAY', 'NORMAL_LOSS_WEIGHT'):
                if previous['TRAIN'][key] != config['TRAIN'][key]:
                    raise ValueError(f'Resume must retain TRAIN.{key}; start an independent run.')
            args.start_iter = int(self._resume_payload['iteration'])
        else:
            args.start_iter = 0
        return config

    def _resolve_model_checkpoint_path(self):
        return None  # fresh ImageNet initialization or strict full resume only

    def _resolve_resume_training_path(self):
        return self.args.resume_training_path

    def _resolve_model_save_path(self):
        if self.args.resume_training_path and not self.args.run_name:
            return str(Path(self.args.resume_training_path).resolve().parent)
        threshold_tag = format(float(self.config['INFERENCE']['PROPOSAL_THRESHOLD']), '.10f').rstrip('0').rstrip('.').replace('.', '')
        name = self.args.run_name or f'NRIC_Net_Tiny_{self.config["EXPERIMENT"]}_{self.total_iterations // 1000}K_P{threshold_tag}_S{self.args.seed}'
        path = Path(self.args.model_param_path) / name
        if not self.args.resume_training_path and (path / 'train_metrics.csv').exists():
            raise FileExistsError(f'{path} already contains training; use a new --run_name or --resume_training_path')
        return str(path)

    def build_train_loader(self):
        return build_nric_loader(self.args, training=True, max_iters=self.args.max_iters)

    def build_eval_loaders(self):
        return {'Validation': build_nric_loader(self.args, training=False, include_instances=False)}

    def build_model(self, config):
        from changedetection.models.NRICNet import build_nric_model
        pretrained = None if self._resume_payload is not None else self.args.encoder_pretrained_path
        return build_nric_model(config, pretrained=pretrained)

    def _resume_from_checkpoint(self):
        payload = self._resume_payload
        self.model.load_state_dict(payload['model'], strict=True)
        self.optimizer.load_state_dict(payload['optimizer'])
        self.start_iteration = self.current_iteration = int(payload['iteration'])
        self.best_score = payload.get('best_score')
        self.best_record = payload.get('best_record')
        self.last_eval_results = payload['extra_state'].get('last_eval_results')
        self.restore_extra_state(payload.get('extra_state', {}))
        self._resume_payload = None
        self.emit_log(f'RESUME nric | completed_iterations={self.start_iteration}')

    def train_step(self, batch):
        if not torch.any(batch['damage'] != 255):
            # Same empty-damage-crop rule as the official BDATrainer. Its
            # iterations count sampled batches, not only optimizer updates.
            self.skipped_empty_crops += 1
            # The shared engine continues on None. Preserve exact scheduled
            # checkpoints/validation even if their sampled crop is empty.
            self.periodic_iteration(self.current_iteration, self.total_iterations)
            if self.evaluation_due(self.current_iteration, self.total_iterations):
                self._run_evaluation(self.current_iteration, self.total_iterations)
            return None
        pre = normalize_images(batch['pre'], self.device)
        post = normalize_images(batch['post'], self.device)
        maps = batch['instance_map'].to(self.device, non_blocking=True)
        labels = [item.to(self.device, non_blocking=True) for item in batch['damage_by_id']]
        localization = batch['loc'].to(self.device, non_blocking=True)
        damage = batch['damage'].to(self.device, non_blocking=True)
        output = self.model(pre, post, maps, labels)
        loss, logs = nric_loss(output, localization, damage,
                                       self.config['TRAIN']['NORMAL_LOSS_WEIGHT'])
        logs['region_count'] = output['region_counts'].float().mean().detach()
        return {'loss': loss, 'log_items': logs}

    def format_train_log(self, iteration, total_iterations, log_items):
        return format_log_block('TRAIN', {key: log_items[key] for key in ('loc_loss', 'clf_loss')},
                                meta={'iter': f'{iteration}/{total_iterations}'})

    def after_train_step(self, iteration, total_iterations, step_output, observation):
        for key, value in step_output['log_items'].items():
            self._metric_sums[key] = self._metric_sums.get(key, 0.) + value.detach()
        self._metric_count += 1
        if iteration % self.metric_interval == 0 or iteration == total_iterations:
            self._flush_train_metrics(iteration)

    def _observe_training_memory(self):
        if self.device.type == 'cuda':
            self._train_peak_allocated = max(self._train_peak_allocated, torch.cuda.max_memory_allocated(self.device))
            self._train_peak_reserved = max(self._train_peak_reserved, torch.cuda.max_memory_reserved(self.device))

    def _flush_train_metrics(self, iteration):
        if not self._metric_count:
            return
        values = {key: float((value / self._metric_count).item())
                  for key, value in self._metric_sums.items()}
        elapsed = time.perf_counter() - self._window_start
        self._observe_training_memory()
        append_csv(Path(self.model_save_path) / 'train_metrics.csv', {
            'iteration': iteration, **values,
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'window_optimizer_updates': self._metric_count,
            'window_sampled_iterations': iteration - self._metric_start_iteration,
            'window_elapsed_seconds': elapsed,
            'seconds_per_optimizer_update': elapsed / self._metric_count,
            'skipped_empty_crops': self.skipped_empty_crops,
            'peak_cuda_gib': self._train_peak_allocated / 1024**3})
        self._metric_sums.clear()
        self._metric_count = 0
        self._metric_start_iteration = iteration
        self._window_start = time.perf_counter()

    def evaluation_due(self, iteration, total_iterations):
        return iteration in self.validation_points

    def periodic_iteration(self, iteration, total_iterations):
        if self.checkpoint_interval > 0 and iteration % self.checkpoint_interval == 0:
            self._phase = 'pending_eval' if self.evaluation_due(iteration, total_iterations) else 'training'
            self.save_checkpoint('last.pth', iteration, self.best_score, self.best_record)

    def before_evaluation(self, iteration, total_iterations):
        self._flush_train_metrics(iteration)
        self._observe_training_memory()
        self._evaluation_started = time.perf_counter()
        self._phase = 'pending_eval'
        if not self.checkpoint_interval or iteration % self.checkpoint_interval:
            self.save_checkpoint('last.pth', iteration, self.best_score, self.best_record)
        # No stale training gradients are needed by validation.
        self.optimizer.zero_grad(set_to_none=True)

    def evaluate_loader(self, split_name, data_loader):
        folder = Path(self.model_save_path) / 'validation' / f'iter_{self.current_iteration:06d}'
        report = evaluate_nric(self.model, data_loader, self.device, self.config, folder)
        return {key: value for key, value in report['pred'].items() if 'confusion' not in key}

    def selection_metric(self, eval_results):
        return eval_results['Validation']['score']

    def format_eval_result(self, split_name, iteration, total_iterations, metrics):
        return format_log_block(f'EVAL {split_name}', {
            'loc_F1': metrics['localization_f1'], 'clf_F1': metrics['damage_f1'],
            'oa_F1': metrics['score'],
            'sub_F1': [metrics[f'df1_{name}'] for name in ('no_damage', 'minor', 'major', 'destroyed')],
        }, meta={'iter': f'{iteration}/{total_iterations}'})

    def format_best_result(self, best_record):
        return self.format_eval_result('BEST Validation', best_record['iteration'],
                                       self.total_iterations, best_record['results']['Validation'])

    def after_evaluation(self, iteration, total_iterations, eval_results, score, is_best):
        upsert_validation(Path(self.model_save_path) / 'validation_metrics.csv', {
            'iteration': iteration, **eval_results['Validation'], 'is_best': int(is_best)})
        self._phase = 'training'
        now = time.perf_counter()
        self._validation_seconds += now - self._evaluation_started
        self._evaluation_started = now

    def after_evaluation_cycle(self, iteration, total_iterations, eval_results):
        self._validation_seconds += time.perf_counter() - self._evaluation_started
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        self._window_start = time.perf_counter()
        self._metric_start_iteration = iteration

    def _elapsed_wall(self):
        return self._elapsed_before_resume + (time.perf_counter() - self._run_started if self._run_started else 0.0)

    def checkpoint_extra_state(self, iteration, total_iterations):
        return {'architecture': 'nric', 'config': self.config, 'phase': self._phase,
                'last_eval_results': self.last_eval_results,
                'skipped_empty_crops': self.skipped_empty_crops,
                'training_wall_seconds': self._elapsed_wall(),
                'validation_wall_seconds': self._validation_seconds,
                'peak_cuda_allocated_bytes': self._train_peak_allocated,
                'peak_cuda_reserved_bytes': self._train_peak_reserved,
                'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                'rng_torch': torch.get_rng_state(),
                'rng_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    def restore_extra_state(self, extra_state):
        self._phase = extra_state.get('phase', 'training')
        self.skipped_empty_crops = int(extra_state.get('skipped_empty_crops', 0))
        self._elapsed_before_resume = float(extra_state.get('training_wall_seconds', 0.0))
        self._validation_seconds = float(extra_state.get('validation_wall_seconds', 0.0))
        self._train_peak_allocated = int(extra_state.get('peak_cuda_allocated_bytes', 0))
        self._train_peak_reserved = int(extra_state.get('peak_cuda_reserved_bytes', 0))
        if 'rng_torch' in extra_state:
            random.setstate(extra_state['rng_python'])
            np.random.set_state(extra_state['rng_numpy'])
            torch.set_rng_state(extra_state['rng_torch'])
            if torch.cuda.is_available() and extra_state.get('rng_cuda') is not None:
                torch.cuda.set_rng_state_all(extra_state['rng_cuda'])

    def pending_evaluation_iteration(self):
        return self.start_iteration if self._phase == 'pending_eval' else None

    def on_training_start(self, total_iterations):
        self.emit_log(f'[NRIC-Net] max_iters={total_iterations}; '
                      f'validation={sorted(self.validation_points)}; device={self.device}')
        self._window_start = time.perf_counter()
        self._run_started = self._window_start
        self._metric_start_iteration = self.start_iteration
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_training_end(self, total_iterations):
        self._flush_train_metrics(total_iterations)
        self._observe_training_memory()
        self._phase = 'complete'
        self.save_checkpoint('last.pth', total_iterations, self.best_score, self.best_record)
        summary = {'status': 'complete', 'iteration': total_iterations,
                   'best': self.best_record, 'last': self.last_eval_results,
                   'skipped_empty_crops': self.skipped_empty_crops,
                   'optimizer_updates': total_iterations - self.skipped_empty_crops,
                   'parameters': sum(p.numel() for p in self.model.parameters()),
                   'training_wall_seconds': self._elapsed_wall(),
                   'validation_wall_seconds': self._validation_seconds,
                   'timing_scope': 'Training lifecycle including data loading, checkpoint IO and validation; excludes program setup and time stopped between resumes.',
                   'peak_cuda_allocated_bytes': self._train_peak_allocated,
                   'peak_cuda_reserved_bytes': self._train_peak_reserved,
                   'memory_scope': 'Training segments only; allocator reservation can retain cache from preceding validation.',
                   'config': self.config}
        Path(self.model_save_path, 'training_summary.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
