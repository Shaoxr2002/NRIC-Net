"""Shared independent full-scene accuracy/performance evaluation.

Official ChangeMambaBDA and NRIC-Net use the same targets, scene order and
five-class metric denominator. GT instances are used only after inference.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import copy
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import re
import socket
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from changedetection.datasets.building_damage_assessment_nric import build_nric_loader, normalize_images
from changedetection.evaluation.mambabda_protocol import MambaBDAAccumulator, METRIC_PROTOCOL
from .evaluate_nric import CLASSES, confusion_payload, count_statistics, detailed_metrics, write_csv


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_state(checkpoint):
    """Only actual project formats; no key remapping or non-strict fallback."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError('Checkpoint must be model/state_dict mapping or a raw tensor state_dict')
    if 'model' in checkpoint:
        state, layout = checkpoint['model'], 'model'
    elif 'state_dict' in checkpoint:
        state, layout = checkpoint['state_dict'], 'state_dict'
    else:
        state, layout = checkpoint, 'raw_state_dict'
    if not isinstance(state, Mapping) or not state or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise TypeError('Selected checkpoint state is not a nonempty tensor state_dict')
    normalized = {}
    stripped = 0
    for key, value in state.items():
        name = key[7:] if key.startswith('module.') else key
        stripped += int(name != key)
        if name in normalized:
            raise ValueError(f'Duplicate state key after module. removal: {name}')
        normalized[name] = value
    return normalized, dict(layout=layout, module_prefix_keys=stripped, tensor_keys=len(normalized))


def remap_official_state(model, state):
    """Use the existing explicit decoder rename rules, retaining every tensor.

    Unlike the shared partial-loading utility, this never drops unknown or
    shape-mismatched keys and never fills missing tensors from initialization.
    The caller must still load the complete result with strict=True.
    """
    from changedetection.checkpoints import _resolve_legacy_checkpoint_key

    target_state, cache, mapped, renames = model.state_dict(), {}, {}, []
    for source, value in state.items():
        target = source if source in target_state else _resolve_legacy_checkpoint_key(source, target_state, cache)
        if target in mapped:
            raise ValueError(f'Official decoder rename collision at {target}; refusing ambiguous weights')
        mapped[target] = value
        if target != source:
            renames.append(dict(source=source, target=target))
    return mapped, renames


def event_name(scene):
    """xBD scene convention: disaster-name_00000000 -> disaster-name."""
    stem = Path(str(scene)).stem
    stem = re.sub(r'_(pre|post)_disaster$', '', stem)
    return re.sub(r'_\d+$', '', stem)


def flattened_confusion(accumulator):
    result = {}
    for prefix, matrix in (('loc_cm', accumulator.localization), ('damage_cm', accumulator.damage)):
        result.update({f'{prefix}_{i}_{j}': int(matrix[i, j])
                       for i in range(matrix.shape[0]) for j in range(matrix.shape[1])})
    return result


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return dict(count=0, mean=None, std=None, min=None, p10=None, p25=None,
                    p50=None, p75=None, p90=None, p95=None, max=None)
    quantiles = np.percentile(values, [10, 25, 50, 75, 90, 95])
    return dict(count=len(values), mean=float(values.mean()), std=float(values.std()),
                min=float(values.min()), **{f'p{q}': float(value) for q, value in
                    zip((10, 25, 50, 75, 90, 95), quantiles)}, max=float(values.max()))


def binary_auroc(scores, labels):
    """Exact tie-aware instance AUROC; label 1 is Minor, label 0 is no-damage."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    positive, negative = int((labels == 1).sum()), int((labels == 0).sum())
    if not positive or not negative:
        return None
    order = np.argsort(scores, kind='stable')
    ordered, target = scores[order], labels[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], len(ordered)]
    rank_sum = sum(float(target[start:end].sum()) * (start + 1 + end) / 2
                   for start, end in zip(starts, ends))
    return float((rank_sum - positive * (positive + 1) / 2) / (positive * negative))


def area_group(area, edges):
    index = int(np.searchsorted(edges, area, side='right'))
    return f"[{0 if index == 0 else edges[index - 1]},{'inf' if index == len(edges) else edges[index]})"


def instance_classification(rows):
    """Each static known GT building has one vote; predicted background is wrong."""
    matrix = np.zeros((5, 5), dtype=np.int64)
    for row in rows:
        matrix[row['damage_class'], row['majority_prediction']] += 1
    count = len(rows)
    metrics = dict(instances=count, accuracy=float(np.trace(matrix) / count) if count else None)
    scores, recalls = [], []
    for index, name in enumerate(CLASSES, 1):
        tp, true, pred = int(matrix[index, index]), int(matrix[index].sum()), int(matrix[:, index].sum())
        precision, recall = tp / pred if pred else 0.0, tp / true if true else 0.0
        f1 = 2 * tp / (true + pred) if true + pred else 0.0
        metrics.update({f'instances_{name}': true, f'precision_{name}': precision,
                        f'recall_{name}': recall, f'f1_{name}': f1})
        if true:
            scores.append(f1)
            recalls.append(recall)
    metrics.update(macro_f1_present_classes=float(np.mean(scores)) if scores else None,
                   balanced_accuracy_present_classes=float(np.mean(recalls)) if recalls else None,
                   minor_miss_rate=1 - metrics['recall_minor'] if metrics['instances_minor'] else None)
    return dict(metrics=metrics, confusion=matrix.tolist())


def instance_diagnostics(batch, prediction, prepared, edges, chunk_size):
    """CPU-only post-inference diagnostics; never expand masks over channels."""
    gt = batch['instance_map'][0].cpu().numpy().astype(np.int64)
    labels = batch['damage_by_id'][0].cpu().numpy()
    lt, dt = (batch[key][0].cpu().numpy() for key in ('localization_target', 'damage_target'))
    ids, areas = np.unique(gt[gt > 0], return_counts=True)
    keep = (labels[ids] >= 1) & (labels[ids] <= 4)
    ids, areas = ids[keep], areas[keep]
    if not len(ids):
        return []
    size = int(gt.max()) + 1
    support = gt > 0
    counts = np.bincount(gt[support] * 5 + prediction[support], minlength=size * 5).reshape(size, 5)
    agreement = support & (lt > 0) & (dt == labels[gt]) & (dt >= 1) & (dt <= 4)
    agreement_counts = np.bincount(gt[agreement], minlength=size)
    # Copies are made only after the timed forward and GPU peak-memory sample.
    q, mu = prepared['Q'].detach().float().cpu(), prepared['mu'].detach().float().cpu()
    residual = q - mu
    maps = [F.smooth_l1_loss(mu, q, reduction='none').mean(1)[0],
            residual.abs().mean(1)[0], residual.square().mean(1)[0]]
    if 'P' in prepared:
        p = prepared['P'].detach().float().cpu()
        maps.extend([F.smooth_l1_loss(p, q, reduction='none').mean(1)[0],
                     (q - p).square().mean(1)[0]])
        del p
    maps = torch.stack(maps).flatten(1)
    del q, mu, residual
    gt_tensor = torch.from_numpy(gt)
    height, width = prepared['Q'].shape[-2:]
    results = []
    for start in range(0, len(ids), chunk_size):
        group = ids[start:start + chunk_size]
        masks = gt_tensor[None] == torch.as_tensor(group)[:, None, None]
        coverage = F.adaptive_avg_pool2d(masks[:, None].float(), (height, width))[:, 0].flatten(1)
        del masks
        mass = coverage.sum(1)
        averages = ((coverage @ maps.T) / mass[:, None].clamp_min(1e-12)).numpy()
        for offset, (gid, values) in enumerate(zip(group, averages)):
            area = int(areas[start + offset])
            target = int(labels[gid])
            histogram = counts[gid]
            pred = int(histogram.argmax())  # 0 participates; deterministic smallest-label tie.
            row = dict(scene=batch['name'][0], event=event_name(batch['name'][0]), instance_id=int(gid),
                       damage_class=target, class_name=CLASSES[target - 1], area_pixels=area,
                       area_bin=area_group(area, edges), majority_prediction=pred, correct=int(pred == target),
                       majority_tied=int(np.count_nonzero(histogram == histogram.max()) > 1),
                       official_agreement_pixels=int(agreement_counts[gid]),
                       excluded_from_official_agreement_pixels=area - int(agreement_counts[gid]),
                       pixel_recall_on_static_footprint=float(histogram[target] / area),
                       predicted_background_pixels=int(histogram[0]), predicted_no_pixels=int(histogram[1]),
                       predicted_minor_pixels=int(histogram[2]), predicted_major_pixels=int(histogram[3]),
                       predicted_destroyed_pixels=int(histogram[4]),
                       normal_smooth_l1=float(values[0]), residual_mae=float(values[1]),
                       residual_rms=float(np.sqrt(values[2])),
                       identity_smooth_l1=float(values[3]) if len(values) > 3 else None,
                       identity_residual_rms=float(np.sqrt(values[4])) if len(values) > 3 else None)
            results.append(row)
    return results


def residual_report(rows):
    fields = ('normal_smooth_l1', 'residual_mae', 'residual_rms', 'identity_smooth_l1', 'identity_residual_rms')
    table = []
    for label, name in enumerate(CLASSES, 1):
        subset = [row for row in rows if row['damage_class'] == label]
        for field in fields:
            table.append(dict(damage_class=label, class_name=name, quantity=field,
                              **distribution([row[field] for row in subset if row[field] is not None])))
    paired = [row for row in rows if row['damage_class'] in (1, 2)]
    auc = {}
    for field in fields:
        valid = [row for row in paired if row[field] is not None]
        auc[field] = binary_auroc([row[field] for row in valid], [int(row['damage_class'] == 2) for row in valid])
    normal = [row for row in rows if row['damage_class'] == 1]
    return dict(distributions=table, no_vs_minor_auroc=auc,
                normal_instances=len(normal), minor_instances=sum(row['damage_class'] == 2 for row in rows),
                normal_prediction_smooth_l1_mean=float(np.mean([row['normal_smooth_l1'] for row in normal])) if normal else None,
                unit='One equally weighted known GT instance; full static footprint, coverage-weighted feature cells.',
                auroc_positive='Minor (class 2); a larger residual/error is a larger positive score.',
                caveat='Damaged-class residual reduction is not evidence of a better normal-state predictor. Static footprint overlap labels can differ from official pixel targets.')


def training_metadata(checkpoint_path):
    """Read observed records; never infer wall time by summing training averages."""
    folder = Path(checkpoint_path).parent
    summary_path, metrics_path = folder / 'training_summary.json', folder / 'train_metrics.csv'
    summary = json.loads(summary_path.read_text(encoding='utf-8-sig')) if summary_path.is_file() else None
    result = dict(summary_path=str(summary_path) if summary is not None else None,
                  metrics_path=str(metrics_path) if metrics_path.is_file() else None,
                  training_wall_seconds=None, peak_cuda_allocated_bytes=None, peak_cuda_reserved_bytes=None,
                  validation_wall_seconds=None, timing_scope=None, memory_scope=None,
                  logged_peak_cuda_gib=None, logged_rows=None, last_logged_iteration=None,
                  iteration=summary.get('iteration') if summary else None,
                  optimizer_updates=summary.get('optimizer_updates') if summary else None,
                  skipped_empty_crops=summary.get('skipped_empty_crops') if summary else None)
    if summary:
        for name in ('training_wall_seconds', 'validation_wall_seconds', 'peak_cuda_allocated_bytes',
                     'peak_cuda_reserved_bytes', 'timing_scope', 'memory_scope'):
            result[name] = summary.get(name)
    if metrics_path.is_file():
        result['logged_rows'] = 0
        with metrics_path.open(newline='', encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                result['logged_rows'] += 1
                if row.get('iteration'):
                    result['last_logged_iteration'] = int(row['iteration'])
                if row.get('peak_cuda_gib'):
                    value = float(row['peak_cuda_gib'])
                    result['logged_peak_cuda_gib'] = max(value, result['logged_peak_cuda_gib'] or 0)
    result['scope'] = ('Summary wall/peak fields are reported as recorded for the whole run, not necessarily only through this checkpoint. '
                       'CSV peak is the largest logged value and may include validation; missing values remain null. '
                       'seconds_per_iteration is not converted into training wall time.')
    return result


def machine_metadata(device):
    device = torch.device(device)
    gpu = None
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        gpu = dict(name=properties.name, total_memory_bytes=properties.total_memory,
                   compute_capability=[properties.major, properties.minor], device=str(device))
    return dict(hostname=socket.gethostname(), platform=platform.platform(), processor=platform.processor(),
                cpu_count=os.cpu_count(), python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=gpu, torch_num_threads=torch.get_num_threads(),
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


@torch.inference_mode()
def predict_raw_batch(model, batch, device, architecture):
    """No GT is passed to either model. Return CPU predictions and current features."""
    pre, post = normalize_images(batch['pre'], device), normalize_images(batch['post'], device)
    if architecture == 'nric':
        prepared = model.prepare_scene(pre, post)
        result = model.predict_damage(prepared)
        loc_logits, damage_logits = prepared['loc_logits'], result['damage_logits']
        proposals = int(result['proposal_counts'][0].cpu())
        regions = int(result['region_counts'][0].cpu())
    else:
        # Official ChangeMambaBDA.forward returns building first, damage second.
        loc_logits, damage_logits = model(pre, post)
        prepared, proposals, regions = None, None, None
    lp = loc_logits.argmax(1)[0].cpu().numpy()
    dp = damage_logits.argmax(1)[0].cpu().numpy()
    return lp, dp, prepared, proposals, regions


@torch.inference_mode()
def run_benchmark(model, loader, device, config, args, output, architecture, metadata):
    """One measured forward per full scene after warmup; no inference ablations."""
    device, output = torch.device(device), Path(output)
    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    wall_started = time.perf_counter()
    iterator = iter(loader)
    first = next(iterator)
    warmup_shape = list(first['pre'].shape)
    if len(first['name']) != 1:
        raise ValueError('Independent evaluation requires batch size 1 and original full scenes')
    for _ in range(args.warmup):
        warm = predict_raw_batch(model, first, device, architecture)
        del warm
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    stream = itertools.chain((first,), iterator)
    del first
    global_acc = MambaBDAAccumulator()
    events, scenes, instances, latencies, names = {}, [], [], [], []
    proposals, regions = [], []
    peak_allocated = peak_reserved = None
    for index, batch in enumerate(stream):
        if len(batch['name']) != 1 or batch['pre'].dtype != torch.uint8 or batch['post'].dtype != torch.uint8:
            raise ValueError('Benchmark input must be one raw uint8 full-scene pair already in host memory')
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        lp, dp, prepared, count, region_count = predict_raw_batch(model, batch, device, architecture)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        # Diagnostics below run on CPU; capture inference peaks before them.
        if device.type == 'cuda':
            peak_allocated = int(torch.cuda.max_memory_allocated(device))
            peak_reserved = int(torch.cuda.max_memory_reserved(device))
        name = batch['name'][0]
        names.append(name)
        event = event_name(name)
        lt, dt = (batch[key][0].cpu().numpy() for key in ('localization_target', 'damage_target'))
        global_acc.update(lp, dp, lt, dt)
        scene_acc = MambaBDAAccumulator()
        scene_acc.update(lp, dp, lt, dt)
        if event not in events:
            events[event] = dict(accumulator=MambaBDAAccumulator(), scenes=0, seconds=0.0)
        events[event]['accumulator'].update(lp, dp, lt, dt)
        events[event]['scenes'] += 1
        events[event]['seconds'] += elapsed
        scenes.append(dict(scene=name, event=event, height=int(dp.shape[0]), width=int(dp.shape[1]),
                           inference_seconds=elapsed, proposal_count=count, region_count=region_count,
                           **detailed_metrics(scene_acc), **flattened_confusion(scene_acc)))
        if architecture == 'nric':
            proposals.append(count)
            regions.append(region_count)
            instances.extend(instance_diagnostics(batch, dp, prepared, args.area_bins, args.instance_chunk))
        del prepared, lp, dp
        if (index + 1) % args.log_interval == 0:
            print(f'[{architecture}] {index + 1}/{len(loader)} scenes; score={global_acc.metrics()["score"]:.6f}', flush=True)
    event_rows = [dict(event=name, scenes=value['scenes'], mean_inference_seconds=value['seconds'] / value['scenes'],
                       **detailed_metrics(value['accumulator']), **flattened_confusion(value['accumulator']))
                  for name, value in sorted(events.items())]
    timing = distribution(latencies)
    timing.update(unit='seconds/scene', throughput_scenes_per_second=len(latencies) / sum(latencies),
                  measured_scenes=len(latencies), warmup_forwards=args.warmup, warmup_shape=warmup_shape,
                  scope=('Synchronized wall clock from raw uint8 host-memory pair: H2D and normalization, '
                         'all model operations (including predicted connected components for NRIC-Net), '
                         'independent dense argmax and transfer of predictions/counts to CPU. '
                         'Excludes data loading/I/O, metrics, GT instance/residual diagnostics and report writing.'),
                  precision='float32 inputs, no autocast; backend TF32 flags recorded in machine metadata')
    instance_summary, reference_summary, size_rows = None, None, []
    if architecture == 'nric':
        instance_summary = instance_classification(instances)
        instance_summary.update(unit='One vote per known static GT building; majority over all 5 dense labels.',
                                support='Full static GT footprint, not official-localization agreement pixels.',
                                tie_policy='Smallest class ID wins equal pixel counts, including 0.',
                                background_prediction='Counted as a wrong building classification; never dropped.')
        for bin_name in dict.fromkeys(area_group(value, args.area_bins) for value in [0, *args.area_bins]):
            subset = [row for row in instances if row['area_bin'] == bin_name]
            summary = instance_classification(subset)
            size_rows.append(dict(area_bin=bin_name, **summary['metrics'],
                                  **{f'cm_{i}_{j}': summary['confusion'][i][j] for i in range(5) for j in range(5)}))
        reference_summary = residual_report(instances)
        reference_summary['reference_mode'] = (
            'learned_mu=P+T(P)' if config.get('MODEL', {}).get('ABLATION', {}).get('LEARN_NORMAL_REFERENCE', True)
            else 'identity_mu=P (no learned normal-transition module)')
    report = dict(
        architecture='NRIC-Net' if architecture == 'nric' else 'ChangeMambaBDA',
        metric_protocol=METRIC_PROTOCOL, metadata=metadata, config=config, arguments=vars(args),
        machine=machine_metadata(device), target_source=getattr(loader.dataset, 'target_source', 'unknown'),
        scenes=len(names), full_dataset=len(names) == len(loader), scene_names=names,
        scene_order_sha256=hashlib.sha256('\n'.join(names).encode('utf-8')).hexdigest(),
        event_grouping='xBD disaster prefix after removing final numeric scene ID; report records every scene/event mapping.',
        parameters=dict(total=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)),
        flops=dict(value=None, reason='Not counted: custom selective-scan kernels require validated operation-specific counters.'),
        pred={**detailed_metrics(global_acc), **confusion_payload(global_acc)},
        events={name: dict(scenes=value['scenes'], **detailed_metrics(value['accumulator']),
                           **confusion_payload(value['accumulator'])) for name, value in sorted(events.items())},
        timing=timing,
        gpu_memory=dict(peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                        allocated_after_evaluation_bytes=int(torch.cuda.memory_allocated(device)) if device.type == 'cuda' else None,
                        reserved_after_evaluation_bytes=int(torch.cuda.memory_reserved(device)) if device.type == 'cuda' else None,
                        scope='PyTorch process allocator, reset after warmup, weights included. Warm allocator cache retained; CPU GT diagnostics do not allocate GPU tensors. Not whole-device memory.'),
        proposal_count=sum(proposals) if proposals else None,
        proposal_statistics=count_statistics(proposals, 'proposals') if proposals else None,
        region_count=sum(regions) if regions else None,
        region_statistics=count_statistics(regions, 'regions') if regions else None,
        mean_regions_per_proposal=sum(regions) / sum(proposals) if sum(proposals) else None,
        instance_classification=instance_summary, normal_reference=reference_summary,
        analysis_wall_seconds=time.perf_counter() - wall_started,
        notes=['Official damage metrics retain all five confusion rows on GT localization support, including damage-background row 0; no predicted localization gating.',
               'Global/event scores use pooled confusion counts, not means of scene scores. Scene metrics with absent classes remain official protocol values.',
               'GT instances/labels are statistics only and never enter either model.',
               'Instance metrics are a separate equal-building evaluation and are not interchangeable with official pixel metrics.',
               'Residual AUROC is a diagnostic on GT instances, not a calibrated classifier or an additional model output.',
               'Timing is full-scene batch-1 deployment work, not pure GPU-kernel latency. No TTA, threshold sweep or inference ablation.',
               'No claim of FLOPs or training memory/time is made when the relevant measurement is missing.'])
    write_csv(output / 'scene_metrics.csv', scenes)
    write_csv(output / 'event_metrics.csv', event_rows)
    if architecture == 'nric':
        write_csv(output / 'instance_metrics.csv', instances)
        write_csv(output / 'instance_size_metrics.csv', size_rows)
        write_csv(output / 'residual_distribution.csv', reference_summary['distributions'])
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(architecture=report['architecture'], scenes=report['scenes'], pred=report['pred'],
                          timing=report['timing'], gpu_memory=report['gpu_memory']), ensure_ascii=False, indent=2))
    return report


def get_parser(architecture):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--cfg', required=architecture == 'mambabda',
                        help='Explicit matching Tiny YAML for official baseline; NRIC defaults to checkpoint extra_state.config')
    parser.add_argument('--test_dataset_path', required=True)
    parser.add_argument('--test_data_list_path', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--eval_num_workers', type=int, default=0)
    parser.add_argument('--instance_chunk', type=int, default=16, help='CPU diagnostic mask chunk only; does not change model inference')
    parser.add_argument('--area_bins', type=int, nargs='+', default=[256, 1024, 4096, 16384])
    parser.add_argument('--log_interval', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    return parser


def main(architecture, argv=None):
    if architecture not in ('nric', 'mambabda'):
        raise ValueError('Architecture must be nric or mambabda')
    args = get_parser(architecture).parse_args(argv)
    if min(args.warmup, args.eval_num_workers) < 0 or min(args.instance_chunk, args.log_interval) < 1:
        raise ValueError('Invalid execution limits')
    if args.area_bins != sorted(set(args.area_bins)) or min(args.area_bins) < 1:
        raise ValueError('Area bins must be sorted positive unique pixel counts')
    output, checkpoint_path = Path(args.output_dir), Path(args.checkpoint)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {output}')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state, layout = checkpoint_state(checkpoint)
    if args.cfg:
        import yaml
        config = yaml.safe_load(Path(args.cfg).read_text(encoding='utf-8-sig'))
        config_source = str(Path(args.cfg).resolve())
    else:
        config = copy.deepcopy(checkpoint.get('extra_state', {}).get('config'))
        if config is None:
            raise ValueError('NRIC checkpoint has no extra_state.config; provide its matching --cfg')
        config_source = 'checkpoint.extra_state.config'
    if architecture == 'nric':
        from changedetection.models.NRICNet import build_nric_model
        model = build_nric_model(config, pretrained=None)
    else:
        from changedetection.models.ChangeMambaBDA import ChangeMambaBDA
        from changedetection.models.model_config_nric import get_vssm_kwargs
        model = ChangeMambaBDA(output_building=2, output_damage=5, pretrained=None, **get_vssm_kwargs(config))
    renames = []
    if architecture == 'mambabda':
        state, renames = remap_official_state(model, state)
    model.load_state_dict(state, strict=True)
    stat = checkpoint_path.stat()
    metadata = dict(checkpoint=dict(path=str(checkpoint_path.resolve()), sha256=file_sha256(checkpoint_path),
                         size_bytes=stat.st_size, mtime_utc=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                         iteration=checkpoint.get('iteration'), **layout,
                         strict_loading=True, legacy_renamed_keys=len(renames), legacy_key_mapping=renames,
                         key_mapping_policy=('Existing shared official decoder rename rules; no dropped or initialized weights'
                                             if architecture == 'mambabda' else 'No legacy remapping for NRIC-Net')),
                    config_source=config_source, config_file_sha256=file_sha256(args.cfg) if args.cfg else None,
                    model_class=f'{model.__class__.__module__}.{model.__class__.__name__}',
                    dataset_path=str(Path(args.test_dataset_path).resolve()),
                    data_list_path=str(Path(args.test_data_list_path).resolve()),
                    data_list_sha256=file_sha256(args.test_data_list_path),
                    training=training_metadata(checkpoint_path))
    del checkpoint, state
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    model.to(device).eval()
    args.batch_size, args.crop_size = 1, int(config.get('TRAIN', {}).get('CROP_SIZE', 512))
    loader = build_nric_loader(args, training=False, include_instances=architecture == 'nric')
    return run_benchmark(model, loader, device, config, args, output, architecture, metadata)


__all__ = ['get_parser', 'main', 'run_benchmark', 'checkpoint_state', 'remap_official_state', 'binary_auroc',
           'instance_classification', 'instance_diagnostics', 'detailed_metrics']
