"""One consolidated CPU-only release check, run after all files are generated.

Uses the real region/proposal/loss/evaluation code and a synthetic backbone.
This is not a CUDA, real-checkpoint accuracy, performance or full-training test.
All generated fixture/results files live in TemporaryDirectory.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
from contextlib import redirect_stdout
import importlib
import importlib.util
import io
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import types
from unittest.mock import patch

sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml


def package(name, root):
    value = types.ModuleType(name)
    value.__path__ = [str(root / Path(*name.split('.')))]
    sys.modules[name] = value
    parent, _, child = name.rpartition('.')
    if parent:
        setattr(sys.modules[parent], child, value)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def check_sources(root):
    count = 0
    # Only examine shipped source; the Linux installer creates a full
    # Python environment and package caches inside the repository root.
    roots = (root / 'changedetection', root / 'kernels', root / 'tools')
    for path in (p for base in roots for p in base.rglob('*.py')):
        if any(part in ('.git', '.venv', 'data', 'saved_models') for part in path.parts):
            continue
        source = path.read_text(encoding='utf-8-sig')
        tree = ast.parse(source, filename=str(path))
        compile(tree, str(path), 'exec')
        count += 1
        for node in ast.walk(tree):
            modules = [(node.module or '') + '.' + alias.name for alias in node.names] if isinstance(node, ast.ImportFrom) else (
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                assert not re.search(r'(?:^|[._])(nter|rci)(?:[._]|$)', module, re.IGNORECASE), (path, module)
    return count


def fixture(root, static=True, official_names=False):
    images, masks = root / 'images', root / 'masks'
    images.mkdir(parents=True)
    masks.mkdir()
    scene = 'toy_scene'
    yy, xx = np.indices((16, 20))
    image = np.stack(((xx * 7) % 255, (yy * 9) % 255, (xx + yy) * 3), -1).astype(np.uint8)
    loc = np.zeros((16, 20), np.uint8)
    loc[2:11, 2:16] = 1
    loc[0, 0] = 255
    damage = np.zeros_like(loc)
    damage[2:7, 2:8] = 1
    damage[7:11, 9:16] = 2
    damage[0, 0] = 255
    for phase, label in (('pre', loc), ('post', damage)):
        cv2.imwrite(str(images / f'{scene}_{phase}_disaster.png'), image)
        suffix = '_target' if official_names else ''
        cv2.imwrite(str(masks / f'{scene}_{phase}_disaster{suffix}.png'), label)
    ids = np.zeros_like(loc, dtype=np.uint16)
    ids[2:7, 2:8] = 1
    ids[7:11, 9:16] = 2
    if static:
        folder = root / 'nter_bda_static'
        (folder / 'instance_maps').mkdir(parents=True)
        cv2.imwrite(str(folder / 'instance_maps' / f'{scene}.png'), ids)
        (folder / 'instance_index.json').write_text(json.dumps(dict(schema_version=1,
            scenes={scene: dict(damage_by_id=[255, 0, 1])})), encoding='utf-8')
    listing = root / 'scenes.txt'
    listing.write_text(scene + '\n', encoding='utf-8')
    return listing, loc, damage, ids


def check_data(root, temporary):
    data = importlib.import_module('changedetection.datasets.building_damage_assessment_nric')
    listing, loc, damage, ids = fixture(temporary / 'data')
    dataset = data.NRICDataset(listing.parent, listing, training=False)
    row = dataset[0]
    assert row['pre'].dtype == torch.uint8 and row['instance_map'].dtype == torch.int32
    np.testing.assert_array_equal(row['localization_target'], loc)
    np.testing.assert_array_equal(row['damage_target'], damage)
    np.testing.assert_array_equal(row['instance_map'], ids)
    np.testing.assert_array_equal(row['damage_by_id'], [255, 1, 2])
    assert torch.all(row['damage'][row['damage_target'] == 0] == 255)
    normalized = data.normalize_images(row['pre'][None], 'cpu')
    expected = (row['pre'][None].float() - torch.tensor([123.675, 116.28, 103.53])[None, :, None, None])
    expected /= torch.tensor([58.395, 57.12, 57.375])[None, :, None, None]
    torch.testing.assert_close(normalized, expected)
    train = data.NRICDataset(listing.parent, listing, training=True, crop_size=8, max_iters=8, batch_size=2)
    assert len(train) == 16
    state, np_state = random.getstate(), np.random.get_state()
    first, second = train[3], train[3]
    assert random.getstate() == state
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), np_state))
    for key in ('pre', 'post', 'loc', 'damage', 'instance_map', 'damage_by_id'):
        assert torch.equal(first[key], second[key]), key
    args = types.SimpleNamespace(train_dataset_path=str(listing.parent), train_data_list_path=str(listing),
        batch_size=2, crop_size=8, seed=42, max_iters=8, start_iter=2, num_workers=0, pin_memory=False)
    loader = data.build_nric_loader(args)
    wanted = torch.randperm(16, generator=torch.Generator().manual_seed(42)).tolist()[4:]
    assert list(loader.sampler) == wanted and loader.nric_iteration_offset == 2
    assert next(iter(loader))['pre'].shape == (2, 3, 8, 8)
    plain, *_ = fixture(temporary / 'without_static', static=False, official_names=True)
    baseline = data.NRICDataset(plain.parent, plain, training=False, include_instances=False)
    assert baseline.mask_suffix == '_target' and dataset.mask_suffix == ''
    np.testing.assert_array_equal(baseline[0]['damage_target'], damage)
    assert 'instance_map' not in data.nric_collate([baseline[0]])
    try:
        data.NRICDataset(plain.parent, plain, training=False)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('Missing required static data must not silently fall back')
    prepare = load_file('nric_prepare_check', root / 'tools/prepare_xbd_nric.py')
    instances = [dict(instance_id=1, polygon=[[1, 1], [6, 1], [6, 6], [1, 6]], damage=3),
                 dict(instance_id=2, polygon=[[3, 3], [8, 3], [8, 8], [3, 8]], damage=0)]
    static = prepare.rasterize_instance_map(instances, 12, 12)
    buildings = [dict(polygon=np.asarray(row['polygon'])) for row in instances]
    seg = prepare.rasterize_seg(buildings, 12, 12)
    old_size = prepare.OFFICIAL_SIZE
    prepare.OFFICIAL_SIZE = 12
    try:
        loc2, damage2 = prepare.rasterize_official_targets(seg, instances, 12, 12)
    finally:
        prepare.OFFICIAL_SIZE = old_size
    assert static.dtype == np.uint16 and static[4, 4] == 2
    assert loc2[4, 4] == 1 and damage2[4, 4] == 4, 'Keep distinct static/benchmark overlap ownership'
    return data, dataset


REGION_VARIANTS = {
    'A0': dict(learn_normal_reference=True, region_context=True),
    'A1': dict(learn_normal_reference=False, region_context=True),
    'A2': dict(learn_normal_reference=True, region_context=False),
    'A3': dict(learn_normal_reference=False, region_context=False),
    'C1': dict(learn_normal_reference=True, region_context=True, region_aggregation='mean'),
    'C2': dict(learn_normal_reference=True, region_context=False, local_mlp_hidden=448),
}


def check_regions():
    interaction = importlib.import_module('changedetection.models.instance_regions_nric').NormalReferenceAdaptiveRegionInteraction
    for variant, options in REGION_VARIANTS.items():
        learn, context = options['learn_normal_reference'], options['region_context']
        layer = interaction(width=8, part_size=2, max_regions=8, heads=2, chunk_size=2,
                            query_chunk=7, **options).train()
        assert hasattr(layer, 'normal_transition') == learn
        for name in ('region_projection', 'attention_output'):
            assert hasattr(layer, name) == context, name
        for name in ('query_projection', 'key_value_projection'):
            assert hasattr(layer, name) == (context and variant != 'C1'), name
        assert hasattr(layer, 'value_projection') == (variant == 'C1')
        assert hasattr(layer, 'local_mlp') == (variant == 'C2')
        p = torch.randn(2, 8, 8, 10, requires_grad=True)
        q = torch.randn_like(p, requires_grad=True)
        s = torch.randn_like(p, requires_grad=True)
        maps = torch.zeros((2, 16, 20), dtype=torch.long)
        maps[0, 1:7, 1:8], maps[0, 8:14, 11:19] = 1, 2
        labels = [torch.tensor([255, 1, 2]), torch.tensor([255])]
        mu = layer.normal_reference(p)
        if learn:
            layer.normal_supervision(mu, q, maps, labels).backward()
            assert p.grad is None and q.grad is None, 'Normal loss must not update the encoder features'
            assert any(v.grad is not None and torch.count_nonzero(v.grad) > 0
                       for v in layer.normal_transition.parameters())
        else:
            torch.testing.assert_close(mu, p.detach())
            assert not any('normal_transition' in name for name, _ in layer.named_parameters())
        layer.zero_grad(set_to_none=True)
        mu = layer.normal_reference(p)
        result = layer(q, s, mu, maps)
        assert result['correction'].shape == (2, 128, 8, 10)
        assert torch.count_nonzero(result['correction']) == 0, 'All variants need zero-initial correction'
        assert result['proposal_counts'].tolist() == [2, 0]
        if not context:
            assert result['region_counts'].tolist() == [0, 0]
        nn.init.normal_(layer.output_projection.weight, std=0.1)
        result = layer(q, s, mu, maps)
        result['correction'].square().mean().backward()
        assert q.grad is not None and torch.isfinite(q.grad).all() and torch.count_nonzero(q.grad) > 0
        assert s.grad is not None and torch.isfinite(s.grad).all()
        assert torch.count_nonzero(result['correction'][1]) == 0
        assert p.grad is None
        if learn:
            assert all(v.grad is None for v in layer.normal_transition.parameters()), 'Classification must detach normal reference'
        empty = layer(q.detach(), s.detach(), mu.detach(), maps * 0)
        assert torch.count_nonzero(empty['correction']) == 0 and empty['proposal_counts'].sum() == 0
        for name, parameter in layer.named_parameters():
            if not name.startswith('normal_transition.'):
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), (variant, name)
                assert torch.count_nonzero(parameter.grad) > 0, (variant, name)


def check_control_parameters():
    interaction = importlib.import_module('changedetection.models.instance_regions_nric').NormalReferenceAdaptiveRegionInteraction
    branches = {}
    for variant in ('A0', 'C1', 'C2'):
        layer = interaction(width=128, heads=4, **REGION_VARIANTS[variant])
        branch_names = ('region_projection', 'query_projection', 'key_value_projection',
                        'value_projection', 'attention_output', 'local_mlp', 'output_projection')
        branches[variant] = sum(parameter.numel() for name, parameter in layer.named_parameters()
                                if name.split('.')[0] in branch_names)
        if variant == 'C2':
            assert layer.local_mlp_hidden == 448
            assert isinstance(layer.local_mlp[0], nn.Conv2d) and isinstance(layer.local_mlp[1], nn.SiLU)
            assert isinstance(layer.local_mlp[2], nn.Conv2d)
            assert layer.local_mlp[0].kernel_size == layer.local_mlp[2].kernel_size == (1, 1)
            assert layer.local_mlp[0].bias is not None and layer.local_mlp[2].bias is not None
            assert layer.output_projection.in_features == 128
        else:
            assert layer.output_projection.in_features == 256
        assert torch.count_nonzero(layer.output_projection.weight) == 0
    assert branches == {'A0': 132096, 'C1': 99072, 'C2': 131648}, branches


def control_inputs():
    q, s, mu = (torch.randn(2, 8, 8, 10) for _ in range(3))
    maps = torch.zeros((2, 16, 20), dtype=torch.long)
    maps[0, 1:8, 1:9], maps[0, 9:16, 13:20], maps[0, 0, 19] = 1, 2, 3
    maps[1, 0:3, 0:4], maps[1, 7:16, 5:16] = 1, 2
    return q, s, mu, maps


def mean_reference(layer, q, s, mu, maps):
    """Unchunked per-instance reference for sum_j mass_j * V_j / sum_j mass_j."""
    reference = mu.detach()
    residual = q - reference
    evidence = layer.evidence_projection(torch.cat((reference, residual, residual.abs()), 1))
    local_maps = layer.local_fusion(torch.cat((s, evidence), 1))
    height, width = q.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')
    xy = torch.stack((xx, yy), -1).reshape(-1, 2).to(q)
    outputs, counts = [], []
    unequal_mass, has_padding, weighting_matters = False, False, False
    for scene in range(q.shape[0]):
        local = local_maps[scene].permute(1, 2, 0).reshape(-1, layer.width)
        descriptors = torch.cat((torch.cat((evidence[scene], s[scene]), 0).permute(1, 2, 0)
                                 .reshape(-1, 2 * layer.width), xy), -1)
        numerator = q.new_zeros((height * width, 128))
        denominator = q.new_zeros((height * width,))
        region_count = 0
        for instance_id in torch.unique(maps[scene]):
            if instance_id <= 0:
                continue
            coverage = F.adaptive_avg_pool2d((maps[scene] == instance_id)[None, None].float(),
                                            (height, width))[:, 0]
            tokens, valid, _, _, mass = layer._regions(coverage, descriptors)
            torch.testing.assert_close(mass.sum(), coverage.sum())
            assert torch.equal(valid, mass > 0)
            values = layer.value_projection(F.layer_norm(tokens, (layer.width,)))[0]
            positive_mass = mass[0, valid[0]]
            unequal_mass |= torch.unique(positive_mass).numel() > 1
            has_padding |= (~valid).any().item()
            pooled = sum(values[j] * mass[0, j] for j in range(layer.max_regions) if valid[0, j]) / mass.sum()
            uniform = values[valid[0]].mean(0)
            weighting_matters |= not torch.allclose(pooled, uniform, atol=1e-6, rtol=1e-5)
            context = layer.attention_output(pooled)
            correction = layer.output_projection(torch.cat((local, context.expand_as(local)), -1))
            weights = coverage.flatten()
            numerator = numerator + correction * weights[:, None]
            denominator = denominator + weights
            region_count += int(valid.sum())
        output = numerator / denominator.clamp_min(torch.finfo(q.dtype).tiny)[:, None]
        outputs.append(output.reshape(height, width, 128).permute(2, 0, 1))
        counts.append(region_count)
    assert unequal_mass and has_padding and weighting_matters, 'Fixture must distinguish weighted pooling from uniform/padded pooling'
    return torch.stack(outputs), torch.tensor(counts)


def check_control_math():
    interaction = importlib.import_module('changedetection.models.instance_regions_nric').NormalReferenceAdaptiveRegionInteraction
    q, s, mu, maps = control_inputs()
    for variant in ('C1', 'C2'):
        layer = interaction(width=8, heads=2, part_size=2, max_regions=8, chunk_size=2,
                            query_chunk=3, **REGION_VARIANTS[variant]).eval()
        nn.init.normal_(layer.output_projection.weight, std=0.1)
        with torch.no_grad():
            result = layer(q, s, mu, maps)
            assert result['proposal_counts'].tolist() == [3, 2]
            if variant == 'C1':
                expected, counts = mean_reference(layer, q, s, mu, maps)
                torch.testing.assert_close(result['correction'], expected, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(result['region_counts'], counts)
                original_regions = layer._regions

                def poison_padding(*args):
                    tokens, valid, edges, weights, mass = original_regions(*args)
                    noise = torch.arange(layer.width).to(tokens) * 1000 + 999
                    return torch.where(valid[..., None], tokens, noise), valid, edges, weights, mass

                with patch.object(layer, '_regions', side_effect=poison_padding):
                    padded = layer(q, s, mu, maps)
                torch.testing.assert_close(padded['correction'], result['correction'], atol=0, rtol=0)
            else:
                residual = q - mu
                evidence = layer.evidence_projection(torch.cat((mu, residual, residual.abs()), 1))
                local = layer.local_fusion(torch.cat((s, evidence), 1))
                enhanced = local + layer.local_mlp(local)
                expected = layer.output_projection(enhanced.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                occupied = F.adaptive_avg_pool2d((maps > 0)[:, None].float(), q.shape[-2:]) > 0
                torch.testing.assert_close(result['correction'], expected * occupied, atol=0, rtol=0)
                assert torch.count_nonzero(result['region_counts']) == 0
                altered_q = q.clone()
                altered_q[0, :, 1, 1] += 10
                altered = layer(altered_q, s, mu, maps)['correction']
                difference = altered - result['correction']
                assert torch.count_nonzero(difference[0, :, 1, 1]) > 0
                difference[0, :, 1, 1] = 0
                assert torch.count_nonzero(difference) == 0, 'C2 must remain pointwise'

            # Different proposal and scene content cannot enter an instance's context.
            first = F.adaptive_avg_pool2d((maps[0] == 1)[None, None].float(), q.shape[-2:])[0, 0] > 0
            other = F.adaptive_avg_pool2d((maps[0] == 2)[None, None].float(), q.shape[-2:])[0, 0] > 0
            assert not (first & other).any()
            changed = [tensor.clone() for tensor in (q, s, mu)]
            for tensor in changed:
                tensor[0, :, other] += 7
            isolated = layer(*changed, maps)['correction']
            torch.testing.assert_close(isolated[0, :, first], result['correction'][0, :, first], atol=0, rtol=0)
            torch.testing.assert_close(isolated[1], result['correction'][1], atol=0, rtol=0)
            for empty_maps in (maps * 0, torch.stack((maps[0], maps[1] * 0))):
                empty = layer(q, s, mu, empty_maps)
                assert torch.count_nonzero(empty['correction'][1]) == 0
                assert empty['proposal_counts'][1] == empty['region_counts'][1] == 0
        layer.train()
        differentiable = [tensor.detach().clone().requires_grad_() for tensor in (q, s, mu)]
        forward = layer(*differentiable, maps)['correction']
        forward[0, :, first].square().mean().backward()
        for tensor in differentiable[:2]:
            assert torch.isfinite(tensor.grad).all() and torch.count_nonzero(tensor.grad[0, :, first]) > 0
            assert torch.count_nonzero(tensor.grad[0, :, ~first]) == 0
            assert torch.count_nonzero(tensor.grad[1]) == 0
        assert differentiable[2].grad is None, 'Classification must detach normal reference'


def check_legacy_regions(path):
    if path is None:
        return 'not_requested'
    legacy = load_file('legacy_region_comparison', path).NormalReferenceAdaptiveRegionInteraction
    current = importlib.import_module('changedetection.models.instance_regions_nric').NormalReferenceAdaptiveRegionInteraction
    for variant in ('A0', 'A1', 'A2', 'A3'):
        options = dict(width=8, heads=2, part_size=2, max_regions=8, chunk_size=2,
                       query_chunk=3, **REGION_VARIANTS[variant])
        with torch.random.fork_rng():
            torch.manual_seed(71)
            old = legacy(**options).train()
            torch.manual_seed(71)
            new = current(**options).train()
        assert list(old.state_dict()) == list(new.state_dict()), variant
        for name, value in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[name], value, atol=0, rtol=0)
        nn.init.normal_(old.output_projection.weight, std=0.1)
        new.load_state_dict(old.state_dict(), strict=True)
        q, s, mu, maps = control_inputs()
        for proposals in (maps, maps * 0):
            old_result, new_result = old(q, s, mu, proposals), new(q, s, mu, proposals)
            for key in old_result:
                torch.testing.assert_close(new_result[key], old_result[key], atol=0, rtol=0)
        pairs = [[tensor.detach().clone().requires_grad_() for tensor in (q, s, mu)] for _ in range(2)]
        for layer, values in zip((old, new), pairs):
            layer(*values, maps)['correction'].square().mean().backward()
        for name, parameter in old.named_parameters():
            actual = dict(new.named_parameters())[name].grad
            if parameter.grad is None:
                assert actual is None, (variant, name)
            else:
                torch.testing.assert_close(actual, parameter.grad, atol=0, rtol=0)
        for left, right in zip(*pairs):
            if left.grad is None:
                assert right.grad is None
            else:
                torch.testing.assert_close(right.grad, left.grad, atol=0, rtol=0)
    return 'A0-A3_state_initialization_outputs_gradients_exact'


class FakeBackbone(nn.Module):
    dims, channel_first = [8, 16, 32, 64], True

    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(3, c, 1) for c in self.dims)

    def forward(self, x):
        return [project(F.adaptive_avg_pool2d(x, shape)) for project, shape in
                zip(self.projections, ((4, 5), (2, 3), (1, 2), (1, 1)))]


class FakeBuildingDecoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.project = nn.Conv2d(8, 128, 1)

    def forward(self, pre):
        return self.project(pre[0])


class FakeDamageDecoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.project = nn.Conv2d(16, 128, 1)

    def forward(self, pre, post):
        return self.project(torch.cat((pre[0], post[0]), 1))


def synthetic_model():
    # Only official backbone/decoder factories are replaced; all NRIC code is real.
    builders = types.ModuleType('changedetection.models.builders')
    builders.build_backbone = lambda **kwargs: FakeBackbone()
    builders.build_head = lambda out_channels: nn.Conv2d(128, out_channels, 1)
    builders.resolve_decoder_components = lambda kwargs: (None, None, None, {})
    builders.resize_to_input = lambda x, image: F.interpolate(x, image.shape[-2:], mode='bilinear', align_corners=False)
    sys.modules[builders.__name__] = builders
    for name, cls in (('ChangeDecoder', FakeDamageDecoder), ('SemanticDecoder', FakeBuildingDecoder)):
        stub = types.ModuleType('changedetection.models.' + name)
        setattr(stub, name, cls)
        sys.modules[stub.__name__] = stub
    wrapper = importlib.import_module('changedetection.models.NRICNet')
    config = dict(MODEL=dict(REGIONS=dict(WIDTH=8, PART_SIZE=2, MAX_REGIONS=8, HEADS=2,
                  CHUNK_SIZE=2, QUERY_CHUNK=7)), TRAIN=dict(CROP_SIZE=16),
                  INFERENCE=dict(PROPOSAL_THRESHOLD=0.0025, MIN_INSTANCE_AREA=1, CONNECTIVITY=8))
    model = wrapper.build_nric_model(config).eval()
    with torch.no_grad():
        model.aux_clf.weight.zero_()
        model.aux_clf.bias.copy_(torch.tensor([0.0, 1.0]))
    return model, config


def check_wrapper(model, config):
    pre, post = torch.randn(1, 3, 16, 20), torch.randn(1, 3, 16, 20)
    gt = torch.zeros((1, 16, 20), dtype=torch.long)
    gt[:, 2:6, 3:8] = 1
    model.train()
    with torch.no_grad():
        prepared = model.prepare_scene(pre, post)
        out = model.predict_damage(prepared)
        dense = F.interpolate(model.main_clf(prepared['S_raw']), (16, 20), mode='bilinear', align_corners=False)
        torch.testing.assert_close(out['damage_logits'], dense, atol=0, rtol=0)
    actual_maps = []
    handle = model.instance_interaction.register_forward_pre_hook(
        lambda module, inputs: actual_maps.append(inputs[3].detach().clone()))
    try:
        result = model(pre, post, gt, [torch.tensor([255, 1])])
    finally:
        handle.remove()
    assert len(actual_maps) == 1 and torch.all(actual_maps[0] == 1)
    assert not torch.equal(actual_maps[0], gt), 'GT must not replace localization proposals in training'
    loss = result['damage_logits'].square().mean() + result['loc_logits'].square().mean() + result['normal_loss']
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    model.eval()
    actual_maps.clear()
    handle = model.instance_interaction.register_forward_pre_hook(
        lambda module, inputs: actual_maps.append(inputs[3].detach().clone()))
    try:
        with torch.no_grad():
            inferred = model(pre, post)
            with_gt = model(pre, post, gt, [torch.tensor([255, 1])])
    finally:
        handle.remove()
    assert len(actual_maps) == 2 and all(torch.all(candidate == 1) for candidate in actual_maps)
    assert all(not torch.equal(candidate, gt) for candidate in actual_maps), 'Inference must not use GT proposals'
    torch.testing.assert_close(inferred['damage_logits'], with_gt['damage_logits'], atol=0, rtol=0)


def check_control_wrappers(root):
    wrapper = importlib.import_module('changedetection.models.NRICNet')
    for variant in ('C1', 'C2'):
        config = yaml.safe_load((root / 'changedetection/configs/vssm1' /
            f'building_bda_xbd_nric_{variant.lower()}.yaml').read_text(encoding='utf-8-sig'))
        config['MODEL']['REGIONS'].update(WIDTH=8, PART_SIZE=2, MAX_REGIONS=8, HEADS=2,
                                          CHUNK_SIZE=2, QUERY_CHUNK=7)
        config['TRAIN']['CROP_SIZE'] = 16
        model = wrapper.build_nric_model(config).eval()
        branch = model.instance_interaction
        assert branch.learn_normal_reference
        assert branch.region_context == (variant == 'C1')
        assert branch.region_aggregation == ('mean' if variant == 'C1' else 'attention')
        assert branch.local_mlp_hidden == (448 if variant == 'C2' else 0)
        with torch.no_grad():
            model.aux_clf.weight.zero_()
            model.aux_clf.bias.copy_(torch.tensor([0.0, 1.0]))
        check_wrapper(model, config)
        nn.init.normal_(model.instance_interaction.output_projection.weight, std=0.1)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = wrapper.build_nric_model(config).eval()
        restored.load_state_dict(torch.load(buffer, map_location='cpu', weights_only=True), strict=True)
        pre, post = torch.randn(2, 3, 16, 20), torch.randn(2, 3, 16, 20)
        with torch.no_grad():
            expected, actual = model(pre, post), restored(pre, post)
        assert expected.keys() == actual.keys()
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


class TinyLoader:
    def __init__(self, batches, dataset):
        self.batches, self.dataset = batches, dataset

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


class FakeOfficial(nn.Module):
    def __init__(self, nric):
        super().__init__()
        self.core = nric

    def forward(self, pre, post):
        prepared = self.core.prepare_scene(pre, post)
        damage = F.interpolate(self.core.main_clf(prepared['S_raw']), pre.shape[-2:],
                               mode='bilinear', align_corners=False)
        return prepared['loc_logits'], damage


def check_evaluation(model, config, data, dataset, temporary):
    evaluation = importlib.import_module('changedetection.evaluation.evaluate_nric')
    performance = importlib.import_module('changedetection.evaluation.performance_nric')
    batch = data.nric_collate([dataset[0]])
    loader = TinyLoader([batch], dataset)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    with torch.no_grad():
        pre = data.normalize_images(batch['pre'], 'cpu')
        post = data.normalize_images(batch['post'], 'cpu')
        prepared = model.prepare_scene(pre, post)
        logits = F.interpolate(model.main_clf(prepared['S_raw']), pre.shape[-2:], mode='bilinear', align_corners=False)
        lp = prepared['loc_logits'][0].argmax(0).numpy()
        dp = logits[0].argmax(0).numpy()
    lt, dt = (batch[key][0].numpy() for key in ('localization_target', 'damage_target'))
    valid = (lt >= 0) & (lt < 2)
    loc = np.bincount(2 * lt[valid] + lp[valid], minlength=4).reshape(2, 2)
    valid = (lt > 0) & (dt >= 0) & (dt < 5)
    damage = np.bincount(5 * dt[valid] + dp[valid], minlength=25).reshape(5, 5)
    with patch.object(model, 'prepare_scene', wraps=model.prepare_scene) as prepare:
        report = evaluation.evaluate_nric(model, loader, 'cpu', config, temporary / 'validation')
        assert prepare.call_count == 1
    assert report['scenes'] == 1
    np.testing.assert_array_equal(report['pred']['localization_confusion'], loc)
    np.testing.assert_array_equal(report['pred']['damage_confusion'], damage)
    assert damage[0].sum() > 0
    args = types.SimpleNamespace(warmup=1, area_bins=[32, 128], instance_chunk=2, log_interval=1000)
    with redirect_stdout(io.StringIO()), patch.object(model, 'prepare_scene', wraps=model.prepare_scene) as prepare:
        measured = performance.run_benchmark(model, loader, 'cpu', config, args,
            temporary / 'benchmark', 'nric', dict(source='synthetic'))
        assert prepare.call_count == 2, 'One warmup plus one measured forward only'
    assert measured['scenes'] == 1 and measured['full_dataset']
    assert measured['timing']['measured_scenes'] == 1
    assert measured['gpu_memory']['peak_allocated_bytes'] is None
    assert measured['flops']['value'] is None
    assert measured['instance_classification']['metrics']['instances'] == 2
    plain = {key: value for key, value in batch.items() if key not in ('instance_map', 'damage_by_id')}
    with redirect_stdout(io.StringIO()):
        official = performance.run_benchmark(FakeOfficial(model), TinyLoader([plain], dataset), 'cpu',
            config, args, temporary / 'official_benchmark', 'mambabda', dict(source='synthetic'))
    for result in (measured, official):
        np.testing.assert_array_equal(result['pred']['localization_confusion'], loc)
        np.testing.assert_array_equal(result['pred']['damage_confusion'], damage)
    assert official['instance_classification'] is None and official['normal_reference'] is None
    assert official['proposal_count'] is None
    state = {'module.weight': torch.tensor([1.0])}
    for wrapped in (state, {'model': state}, {'state_dict': state}):
        normalized, info = performance.checkpoint_state(wrapped)
        assert list(normalized) == ['weight'] and info['module_prefix_keys'] == 1
    assert performance.binary_auroc([1., 1.], [0, 1]) == 0.5
    assert performance.binary_auroc([0., 1.], [0, 1]) == 1.0
    classification = performance.instance_classification([
        dict(damage_class=2, majority_prediction=0), dict(damage_class=2, majority_prediction=2)])
    assert classification['metrics']['accuracy'] == classification['metrics']['recall_minor'] == 0.5
    for name, value in model.state_dict().items():
        assert torch.equal(value, original[name]), name


def check_configs_runner(root, temporary):
    configs = {}
    for name, suffix in (('A0', ''), ('A1', '_a1'), ('A2', '_a2'), ('A3', '_a3'), ('C1', '_c1'), ('C2', '_c2')):
        config = yaml.safe_load((root / f'changedetection/configs/vssm1/building_bda_xbd_nric{suffix}.yaml').read_text(encoding='utf-8-sig'))
        configs[name] = config
        assert config['INFERENCE'] == dict(PROPOSAL_THRESHOLD=0.0025, MIN_INSTANCE_AREA=1, CONNECTIVITY=8)
        assert config['MODEL']['REGIONS']['MAX_REGIONS'] == 64
        assert config['TRAIN']['LEARNING_RATE'] == 0.0001 and config['DATA']['NUM_WORKERS'] == 6
    flags = {(c['MODEL']['ABLATION']['LEARN_NORMAL_REFERENCE'], c['MODEL']['ABLATION']['REGION_CONTEXT'])
             for c in configs.values()}
    assert flags == {(True, True), (True, False), (False, True), (False, False)}
    assert configs['C1']['MODEL']['REGIONS']['AGGREGATION'] == 'mean'
    assert configs['C1']['MODEL']['ABLATION'] == dict(LEARN_NORMAL_REFERENCE=True, REGION_CONTEXT=True)
    assert configs['C2']['MODEL']['ABLATION'] == dict(LEARN_NORMAL_REFERENCE=True, REGION_CONTEXT=False, LOCAL_MLP_HIDDEN=448)
    for name in ('C1', 'C2'):
        comparable = copy.deepcopy(configs[name])
        comparable['EXPERIMENT'] = configs['A0']['EXPERIMENT']
        comparable['MODEL']['REGIONS'].pop('AGGREGATION', None)
        comparable['MODEL']['ABLATION'].pop('LOCAL_MLP_HIDDEN', None)
        comparable['MODEL']['ABLATION']['REGION_CONTEXT'] = True
        assert comparable == configs['A0'], f'{name} changed non-control hyperparameters'
    runner = importlib.import_module('changedetection.script.run_nric_experiments')
    budgets = runner.get_parser().parse_args(['--mode', 'budgets', '--dry_run', '--output_dir', str(temporary / 'dry_budgets')])
    path, plan = runner.build_plan(budgets)
    assert [r['max_iters'] for r in plan] == [80000, 90000, 100000]
    assert len({r['run_dir'] for r in plan}) == 3
    assert all('--resume_training_path' not in r['command'] for r in plan)
    selected = runner.get_parser().parse_args(['--mode', 'ablations', '--iters', '100000', '--dry_run'])
    _, ablations = runner.build_plan(selected)
    assert [r['experiment'] for r in ablations] == ['A0', 'A1', 'A2', 'A3', 'C1', 'C2']
    assert len({r['run_dir'] for r in ablations}) == 6
    assert all(r['max_iters'] == 100000 and '--resume_training_path' not in r['command'] for r in ablations)
    subset = runner.get_parser().parse_args(['--mode', 'ablations', '--iters', '80000',
                                           '--experiments', 'C1', 'C2', '--seeds', '42', '43'])
    _, controls = runner.build_plan(subset)
    assert [(r['experiment'], r['seed']) for r in controls] == [('C1', 42), ('C1', 43), ('C2', 42), ('C2', 43)]
    for values in (['--mode', 'budgets', '--experiments', 'C1'],
                   ['--mode', 'ablations', '--iters', '90000', '--experiments', 'C1', 'C1']):
        try:
            runner.build_plan(runner.get_parser().parse_args(values))
        except ValueError:
            pass
        else:
            raise AssertionError('Runner accepted invalid experiment selection')
    with redirect_stdout(io.StringIO()):
        assert runner.main(['--mode', 'budgets', '--dry_run', '--output_dir', str(path)]) == 0
    assert not path.exists(), 'Dry run must create no experiment output'
    check_runner_orchestration(runner, temporary)


def check_runner_orchestration(runner, temporary):
    """Exercise process order/failure/resume without launching any subprocess."""
    launched, failure = [], [None]

    def fake_process(command, **kwargs):
        assert kwargs['cwd'] == runner.ROOT
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '0'
        assert kwargs['env']['PYTHONUNBUFFERED'] == '1'
        name = command[command.index('--run_name') + 1]
        experiment = name.split('_')[3]
        launched.append((experiment, list(command)))
        run_dir = Path(command[command.index('--model_param_path') + 1]) / name
        code = 17 if experiment == failure[0] else 0
        if code:
            (run_dir / 'last.pth').write_bytes(b'synthetic checkpoint marker; never loaded')
        else:
            (run_dir / 'training_summary.json').write_text(json.dumps({'status': 'complete'}), encoding='utf-8')
        return types.SimpleNamespace(stdout=iter(['synthetic CPU-only process\n']), wait=lambda: code)

    common = ['--mode', 'ablations', '--iters', '100000']
    output = temporary / 'mock_suite'
    argv = common + ['--output_dir', str(output)]
    with patch.object(runner.subprocess, 'Popen', side_effect=fake_process), redirect_stdout(io.StringIO()):
        failure[0] = 'C1'
        try:
            runner.main(argv)
        except RuntimeError as error:
            assert 'failed (17)' in str(error)
        else:
            raise AssertionError('Failed suite must stop')
        assert [row[0] for row in launched] == ['A0', 'A1', 'A2', 'A3', 'C1']
        records = json.loads((output / 'experiment_manifest.json').read_text(encoding='utf-8'))
        assert [row['status'] for row in records] == ['completed'] * 4 + ['failed', 'planned']
        assert all('--resume_training_path' not in command for _, command in launched)
        launched.clear()
        failure[0] = None
        assert runner.main(argv + ['--continue_suite']) == 0
        assert [row[0] for row in launched] == ['C1', 'C2']
        assert '--resume_training_path' in launched[0][1] and '--resume_training_path' not in launched[1][1]
        resumed = Path(launched[0][1][launched[0][1].index('--resume_training_path') + 1])
        assert resumed.name == 'last.pth' and resumed.parent.name == records[4]['run_name']
        records = json.loads((output / 'experiment_manifest.json').read_text(encoding='utf-8'))
        assert [row['status'] for row in records] == ['already_completed'] * 4 + ['completed'] * 2
        launched.clear()
        assert runner.main(argv + ['--continue_suite']) == 0 and not launched

        # Legacy suites require explicit old selections and unchanged budget/commands.
        extension = ['--mode', 'ablations', '--iters', '90000',
                     '--output_dir', str(temporary / 'mock_extension')]
        assert runner.main(extension + ['--experiments', 'A1', 'A2', 'A3']) == 0
        assert [row[0] for row in launched] == ['A1', 'A2', 'A3']
        launched.clear()
        manifest = temporary / 'mock_extension' / 'experiment_manifest.json'
        previous = manifest.read_bytes()
        try:
            runner.main(extension + ['--continue_suite'])
        except ValueError as error:
            assert 'unchanged prefix' in str(error)
        else:
            raise AssertionError('Six-run default accepted a legacy suite without initial A0')
        assert not launched and manifest.read_bytes() == previous
        legacy_selection = ['--experiments', 'A1', 'A2', 'A3', 'C1', 'C2']
        assert runner.main(extension + legacy_selection + ['--continue_suite']) == 0
        assert [row[0] for row in launched] == ['C1', 'C2']
        launched.clear()
        previous = manifest.read_bytes()
        try:
            runner.main(extension + ['--continue_suite'])
        except ValueError as error:
            assert 'unchanged prefix' in str(error)
        else:
            raise AssertionError('Six-run default accepted a completed legacy five-run suite')
        assert not launched and manifest.read_bytes() == previous
        assert runner.main(extension + legacy_selection + ['--continue_suite']) == 0 and not launched
        try:
            runner.main(extension + legacy_selection + ['--continue_suite', '--batch_size', '2'])
        except ValueError as error:
            assert 'unchanged prefix' in str(error)
        else:
            raise AssertionError('Continue suite accepted changed common commands')
        assert not launched


def check_trainer_lifecycle(root, temporary, data, dataset):
    """Three sampled CPU steps, including an empty crop and pending-eval resume."""
    # NRIC overrides these two official entry points; an accidental call fails.
    def official_not_used(*args, **kwargs):
        raise AssertionError('NRIC called an unrelated official config/data entry point')
    sys.modules['changedetection.datasets'].build_eval_loader = official_not_used
    for suffix in ('.tasks', '.engine', '.configs'):
        package('changedetection' + suffix, root)
    config_stub = types.ModuleType('changedetection.configs.config')
    config_stub.get_config = official_not_used
    sys.modules[config_stub.__name__] = config_stub
    task = importlib.import_module('changedetection.tasks.nric')
    cli = importlib.import_module('changedetection.script.train_nric')
    wrapper = importlib.import_module('changedetection.models.NRICNet')
    baseline_config = root / 'changedetection/configs/vssm1/building_bda_xbd_nric.yaml'
    for budget, dense_start, count in ((80000, 55000, 29), (90000, 65000, 30), (100000, 75000, 32)):
        schedule_args = cli.get_parser().parse_args(['--cfg', str(baseline_config), '--max_iters', str(budget), '--cpu'])
        schedule = task.NRICTrainer.load_config(types.SimpleNamespace(), schedule_args)['TRAIN']['VAL_MILESTONES']
        assert len(schedule) == count and schedule[-1] == budget
        assert all(point in schedule for point in range(dense_start, budget + 1, 1000))
    schedule_args = cli.get_parser().parse_args(['--cfg', str(baseline_config), '--max_iters', '80000',
        '--cpu', '--opts', 'TRAIN.VAL_MILESTONES', '[5000, 80000]'])
    assert task.NRICTrainer.load_config(types.SimpleNamespace(), schedule_args)['TRAIN']['VAL_MILESTONES'] == [5000, 80000]
    config = yaml.safe_load((root / 'changedetection/configs/vssm1/building_bda_xbd_nric.yaml').read_text(encoding='utf-8-sig'))
    config['MODEL']['REGIONS'].update(WIDTH=8, PART_SIZE=2, MAX_REGIONS=8, HEADS=2, CHUNK_SIZE=2, QUERY_CHUNK=7)
    config['TRAIN'].update(MAX_ITERS=3, BATCH_SIZE=1, CROP_SIZE=16,
                           VAL_MILESTONES=[1, 2, 3], LOG_INTERVAL=1, METRICS_INTERVAL=1, CHECKPOINT_INTERVAL=1)
    config['DATA'].update(NUM_WORKERS=0, EVAL_NUM_WORKERS=0)
    cfg = temporary / 'trainer_fixture.yaml'
    cfg.write_text(yaml.safe_dump(config), encoding='utf-8')
    batches = [data.nric_collate([dataset[0]]) for _ in range(3)]
    batches[1]['damage'].fill_(255)
    events = []

    class OffsetLoader(TinyLoader):
        def __init__(self, values, offset=0, training=False):
            super().__init__(values, dataset)
            self.nric_iteration_offset, self.training = offset, training

        def __iter__(self):
            for step, batch in enumerate(self.batches, self.nric_iteration_offset + 1):
                if self.training:
                    events.append(('train', step))
                yield batch

    def loader(args, *, training=True, max_iters=None, include_instances=True):
        if training:
            assert include_instances
            return OffsetLoader(batches[args.start_iter:], args.start_iter, True)
        assert not include_instances
        return OffsetLoader([batches[0]])

    def evaluate(model, loader, device, config, folder):
        iteration = int(Path(folder).name.split('_')[-1])
        events.append(('eval', iteration))
        return {'pred': dict(score={1: 0.6, 2: 0.55, 3: 0.7}[iteration], localization_f1=0.8,
                            damage_f1=0.6, df1_no_damage=0.8, df1_minor=0.5, df1_major=0.6, df1_destroyed=0.7)}

    def args_for(name, resume=None, seed=42):
        args = cli.get_parser().parse_args(['--cfg', str(cfg), '--model_param_path', str(temporary / 'training'),
                                            '--run_name', name, '--seed', str(seed), '--cpu'])
        args.cuda, args.resume_training_path = False, str(resume) if resume else None
        return args

    with patch.object(task, 'build_nric_loader', side_effect=loader), \
            patch.object(task.NRICTrainer, 'build_model', lambda self, cfg: wrapper.build_nric_model(cfg)), \
            patch.object(task.NRICTrainer, 'emit_log', lambda *args: None), redirect_stdout(io.StringIO()):
        with patch.object(task, 'evaluate_nric', side_effect=evaluate):
            whole = task.NRICTrainer(args_for('complete'))
            whole.use_progress_bar = False
            whole.training()
        assert whole.current_iteration == 3 and whole.skipped_empty_crops == 1
        folder = Path(whole.model_save_path)
        last = torch.load(folder / 'last.pth', map_location='cpu', weights_only=False)
        best = torch.load(folder / 'best_model.pth', map_location='cpu', weights_only=False)
        assert last['iteration'] == best['iteration'] == 3
        assert last['extra_state']['phase'] == 'complete' and last['best_score'] == 0.7
        summary = json.loads((folder / 'training_summary.json').read_text(encoding='utf-8'))
        assert summary['optimizer_updates'] == 2 and summary['skipped_empty_crops'] == 1
        assert events == [('train', 1), ('eval', 1), ('train', 2), ('eval', 2), ('train', 3), ('eval', 3)]
        events.clear()
        with patch.object(task, 'evaluate_nric', side_effect=RuntimeError('synthetic validation interruption')):
            interrupted = task.NRICTrainer(args_for('resume'))
            interrupted.use_progress_bar = False
            try:
                interrupted.training()
            except RuntimeError as error:
                assert str(error) == 'synthetic validation interruption'
            else:
                raise AssertionError('Expected interrupted validation')
        resume_path = Path(interrupted.model_save_path) / 'last.pth'
        pending = torch.load(resume_path, map_location='cpu', weights_only=False)
        assert pending['iteration'] == 1 and pending['extra_state']['phase'] == 'pending_eval'
        events.clear()
        with patch.object(task, 'evaluate_nric', side_effect=evaluate):
            resumed = task.NRICTrainer(args_for('resume', resume_path))
            resumed.use_progress_bar = False
            assert resumed.start_iteration == resumed.train_loader.nric_iteration_offset == 1
            resumed.training()
        assert events == [('eval', 1), ('train', 2), ('eval', 2), ('train', 3), ('eval', 3)]
        for name, value in whole.model.state_dict().items():
            torch.testing.assert_close(resumed.model.state_dict()[name], value, atol=0, rtol=0)
        with (Path(resumed.model_save_path) / 'validation_metrics.csv').open(newline='', encoding='utf-8') as stream:
            assert [int(row['iteration']) for row in csv.DictReader(stream)] == [1, 2, 3]
        try:
            task.NRICTrainer(args_for('bad_seed', resume_path, seed=43))
        except ValueError as error:
            assert '--seed' in str(error)
        else:
            raise AssertionError('Seed-changing resume was accepted')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project_root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--legacy_regions', type=Path, help='Optional pre-control instance_regions_nric.py for exact A0-A3 regression checks.')
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    ast_count = check_sources(root)
    for suffix in ('', '.models', '.datasets', '.evaluation', '.script', '.utils_func'):
        package('changedetection' + suffix, root)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='nric_release_cpu_') as name:
        temporary = Path(name)
        data, dataset = check_data(root, temporary)
        check_regions()
        check_control_parameters()
        check_control_math()
        legacy_status = check_legacy_regions(args.legacy_regions)
        model, config = synthetic_model()
        check_wrapper(model, config)
        check_control_wrappers(root)
        check_evaluation(model, config, data, dataset, temporary)
        check_configs_runner(root, temporary)
        check_trainer_lifecycle(root, temporary, data, dataset)
    print(json.dumps(dict(status='passed', python_files=ast_count, device='cpu',
        variants=list(REGION_VARIANTS), legacy_comparison=legacy_status,
        limitations='Synthetic CPU fixtures only; no CUDA/checkpoint/full training or timing validation.'), indent=2))


if __name__ == '__main__':
    main()
