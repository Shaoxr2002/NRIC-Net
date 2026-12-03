"""Lightweight NRIC-Net validation with the unchanged official BDA protocol."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from changedetection.datasets.building_damage_assessment_nric import normalize_images
from changedetection.evaluation.mambabda_protocol import MambaBDAAccumulator, METRIC_PROTOCOL

CLASSES = ('no_damage', 'minor', 'major', 'destroyed')


def detailed_metrics(accumulator):
    """Keep official score/F1; add PR and localization IoU from the same CMs."""
    result = accumulator.metrics()
    damage = accumulator.damage.astype(np.float64)
    damage_ious = []
    for index, name in enumerate(CLASSES, 1):
        result[f'precision_{name}'] = float(damage[index, index] / max(damage[:, index].sum(), 1))
        result[f'recall_{name}'] = float(damage[index, index] / max(damage[index].sum(), 1))
        union = damage[index].sum() + damage[:, index].sum() - damage[index, index]
        iou = float(damage[index, index] / max(union, 1))
        result[f'iou_{name}'] = iou
        damage_ious.append(iou)
    result['damage_macro_iou'] = float(np.mean(damage_ious))
    loc = accumulator.localization.astype(np.float64)
    tp, fp, fn = loc[1, 1], loc[0, 1], loc[1, 0]
    result.update(localization_precision=float(tp / max(tp + fp, 1)),
                  localization_recall=float(tp / max(tp + fn, 1)),
                  localization_iou=float(tp / max(tp + fp + fn, 1)))
    return result


def confusion_payload(accumulator):
    return dict(localization_confusion=accumulator.localization.tolist(),
                damage_confusion=accumulator.damage.tolist())


def count_statistics(values, noun):
    return dict(mean_per_scene=float(np.mean(values)) if values else 0.0,
                min_per_scene=min(values, default=0), max_per_scene=max(values, default=0),
                **{f'scenes_without_{noun}': sum(value == 0 for value in values)})


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate_nric(model, loader, device, config, output_dir=None):
    """Training validation only: no warmup, instance analysis or extra forwards."""
    model.eval()
    device = torch.device(device)
    folder = Path(output_dir) if output_dir is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    total = MambaBDAAccumulator()
    rows, proposals, regions = [], [], []
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for batch in loader:
        pre, post = normalize_images(batch['pre'], device), normalize_images(batch['post'], device)
        prepared = model.prepare_scene(pre, post)
        output = model.predict_damage(prepared)
        lp = prepared['loc_logits'].argmax(1).cpu().numpy()
        dp = output['damage_logits'].argmax(1).cpu().numpy()
        lt, dt = (batch[key].cpu().numpy() for key in ('localization_target', 'damage_target'))
        counts = output['proposal_counts'].cpu().tolist()
        region_counts = output['region_counts'].cpu().tolist()
        for index, name in enumerate(batch['name']):
            total.update(lp[index], dp[index], lt[index], dt[index])
            current = MambaBDAAccumulator()
            current.update(lp[index], dp[index], lt[index], dt[index])
            proposals.append(int(counts[index]))
            regions.append(int(region_counts[index]))
            rows.append(dict(scene=name, mode='pred', proposal_count=int(counts[index]),
                             region_count=int(region_counts[index]), **detailed_metrics(current)))
        del pre, post, prepared, output
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    report = dict(
        architecture='NRIC-Net', metric_protocol=METRIC_PROTOCOL,
        target_source=getattr(loader.dataset, 'target_source', 'unknown'),
        inference=dict(config['INFERENCE']), regions=dict(config['MODEL']['REGIONS']),
        ablation=dict(config['MODEL'].get('ABLATION', {})), scenes=len(rows),
        proposal_count=sum(proposals), proposal_statistics=count_statistics(proposals, 'proposals'),
        region_count=sum(regions), region_statistics=count_statistics(regions, 'regions'),
        total_time_seconds=elapsed,
        timing_scope='Validation loop includes loading, normalization/transfers, model/CC, CPU predictions and metrics; excludes output writing. Not isolated inference latency.',
        pred={**detailed_metrics(total), **confusion_payload(total)})
    if folder is not None:
        (folder / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        write_csv(folder / 'scene_metrics.csv', rows)
    return report


__all__ = ['evaluate_nric', 'detailed_metrics', 'confusion_payload', 'count_statistics', 'write_csv', 'CLASSES']
