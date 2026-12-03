"""Compact NRIC data; workers never generate predicted proposals.

Run tools/prepare_xbd_nric.py once before using this loader. Augmentation
uses the official crop criterion and flip/rotation distribution. Evaluation
keeps the original scene size and reads independent benchmark targets. GT
instance maps supervise only normal regression. The model extracts predicted
components from its own localization for both training and evaluation.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from changedetection.datasets.common import expand_data_list
from changedetection.datasets.imutils import _sample_crop_box


def _read(path, *, color=False):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if color:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image[:, :, 0] if image.ndim == 3 else image


def _tensor(array, dtype=None):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=dtype))


def normalize_images(images, device):
    """Apply official ImageNet RGB normalization after compact uint8 transfer."""
    device = torch.device(device)
    values = images.to(device=device, dtype=torch.float32, non_blocking=device.type == 'cuda')
    mean = values.new_tensor((123.675, 116.28, 103.53)).view(1, 3, 1, 1)
    std = values.new_tensor((58.395, 57.12, 57.375)).view(1, 3, 1, 1)
    return values.sub_(mean).div_(std)


def _augment(pre, post, loc, damage, instance_map, crop):
    """Official geometry, with separate background padding for instance IDs."""
    height, width = loc.shape
    target_h, target_w = max(crop, height), max(crop, width)
    pad_y = int(np.random.randint(target_h - height + 1))
    pad_x = int(np.random.randint(target_w - width + 1))
    arrays = [pre, post, loc, damage, instance_map]
    if target_h != height or target_w != width:
        padded = []
        for array, fill in zip(arrays, (0, 0, 255, 255, 0)):
            shape = (target_h, target_w, *array.shape[2:])
            value = np.full(shape, fill, dtype=array.dtype)
            value[pad_y:pad_y + height, pad_x:pad_x + width] = array
            padded.append(value)
        arrays = padded
    y0, y1, x0, x1 = _sample_crop_box(arrays[2], crop)
    arrays = [array[y0:y1, x0:x1] for array in arrays]
    if random.random() > 0.5:
        arrays = [np.fliplr(array) for array in arrays]
    if random.random() > 0.5:
        arrays = [np.flipud(array) for array in arrays]
    turns = random.randrange(3) + 1
    return [np.rot90(array, turns) for array in arrays]


class NRICDataset(Dataset):
    """Read static maps, never expand N x H x W masks in loader workers.

    ``damage_by_id`` uses official class IDs 1..4 (255 means unclassified),
    unlike the stored index's internal 0..3 labels. Pixel supervision comes
    from benchmark masks/targets, including their polygon-overlap ordering.
    Instance IDs retain the static map's ownership at overlaps and are used
    only for instance extraction and normal-instance supervision/diagnostics.
    Ground-truth maps are not inference input.
    """

    def __init__(self, root, list_path=None, *, scene_names=None, crop_size=512,
                 training=True, max_iters=None, batch_size=1, seed=42,
                 include_instances=True):
        self.root = Path(root)
        self.training = bool(training)
        self.include_instances = bool(include_instances)
        if self.training and not self.include_instances:
            raise ValueError("Training requires static instances for normal supervision")
        self.crop_size = int(crop_size)
        self.seed = int(seed)
        if scene_names is None:
            with Path(list_path).open(encoding='utf-8') as handle:
                scene_names = [line.strip() for line in handle if line.strip()]
        if not scene_names:
            raise ValueError('the scene list is empty')
        self.scenes = expand_data_list(list(scene_names),
                                      max_iters=max_iters if training else None,
                                      batch_size=batch_size)
        # Keep the existing on-disk schema/folder; model renaming needs no re-prepare.
        if self.include_instances:
            static = self.root / 'nter_bda_static'
            with (static / 'instance_index.json').open(encoding='utf-8') as handle:
                index = json.load(handle)
            if index.get('schema_version') != 1:
                raise ValueError('unsupported static instance index schema; prepare the dataset again')
            self.map_dir = static / 'instance_maps'
            self.damage_tables = {}
            for name in dict.fromkeys(self.scenes):
                labels = np.asarray(index['scenes'][name]['damage_by_id'], dtype=np.int64)
                if labels.ndim != 1 or labels.size == 0 or labels[0] != 255:
                    raise ValueError(f'invalid ID-to-damage table: {name}')
                if not np.isin(labels, (0, 1, 2, 3, 255)).all():
                    raise ValueError(f'damage labels must be 0..3/255: {name}')
                self.damage_tables[name] = np.where(labels == 255, 255, labels + 1)
        self.image_source = 'images_pre' if (self.root / 'images_pre').is_dir() else 'images'
        if (self.root / 'masks').is_dir():
            self.target_source = 'mambabda_masks'
            # Resolve a directory-wide naming format ONCE, not target semantics.
            # Official ChangeMamba uses *_disaster_target.png; existing prepared
            # mirrors may use *_disaster.png. Never mix formats per scene.
            prefix, first = self.root / 'masks', self.scenes[0]
            official = [prefix / f'{first}_{time}_disaster_target.png' for time in ('pre', 'post')]
            compact = [prefix / f'{first}_{time}_disaster.png' for time in ('pre', 'post')]
            if all(path.is_file() for path in official):
                self.mask_suffix = '_target'
            elif all(path.is_file() for path in compact):
                self.mask_suffix = ''
            else:
                raise FileNotFoundError(f'No complete pre/post target pair in {prefix} for {first}')
        else:
            self.target_source = 'prepared_targets'
            with (self.root / 'targets' / 'id_map.json').open(encoding='utf-8') as handle:
                metadata = json.load(handle)
            self.target_ids, self.target_tag = metadata['ids'], metadata['tag']

    def __len__(self):
        return len(self.scenes)

    def _targets(self, name):
        if self.target_source == 'mambabda_masks':
            prefix = self.root / 'masks'
            paths = [prefix / f'{name}_{time}_disaster{self.mask_suffix}.png' for time in ('pre', 'post')]
        else:
            prefix = self.root / 'targets'
            image_id = self.target_ids[name]
            paths = [prefix / f'{self.target_tag}_{kind}_{image_id}_target.png'
                     for kind in ('localization', 'damage')]
        return [_read(path) for path in paths]

    def __getitem__(self, index):
        name = self.scenes[index]
        if self.image_source == 'images_pre':
            pre_path = self.root / 'images_pre' / f'{name}.png'
            post_path = self.root / 'images_post' / f'{name}.png'
        else:
            pre_path = self.root / 'images' / f'{name}_pre_disaster.png'
            post_path = self.root / 'images' / f'{name}_post_disaster.png'
        pre, post = _read(pre_path, color=True), _read(post_path, color=True)
        loc, raw_damage = self._targets(name)
        # Ignore background in the pixel loss exactly as the official trainer;
        # evaluation below retains untouched zero/ignore targets separately.
        damage = raw_damage.copy()
        damage[damage == 0] = 255
        if self.include_instances:
            instance_map = _read(self.map_dir / f'{name}.png')
            if instance_map.dtype != np.uint16 or instance_map.ndim != 2:
                raise ValueError(f'instance map must be uint16 [H,W]: {name}')
            by_id = self.damage_tables[name]
        if self.training:
            # Expanded indices have different crops; resuming needs no replay.
            python_state, numpy_state = random.getstate(), np.random.get_state()
            random.seed(self.seed + index)
            np.random.seed((self.seed + index) % (2 ** 32))
            try:
                pre, post, loc, damage, instance_map = _augment(
                    pre, post, loc, damage, instance_map, self.crop_size)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        item = {
            'pre': _tensor(pre.transpose(2, 0, 1)),
            'post': _tensor(post.transpose(2, 0, 1)),
            'loc': _tensor(loc, np.int64),
            'damage': _tensor(damage, np.int64),
            'name': name,
        }
        if self.include_instances:
            item['instance_map'] = _tensor(instance_map, np.int32)
            item['damage_by_id'] = _tensor(by_id)
        if not self.training:
            # Preserve official 0/255 semantics independently of training labels.
            item['localization_target'] = item['loc']
            item['damage_target'] = _tensor(raw_damage, np.int64)
        return item


def nric_collate(items):
    keys = ['pre', 'post', 'loc', 'damage']
    if 'instance_map' in items[0]:
        keys.append('instance_map')
    result = {key: torch.stack([item[key] for item in items]) for key in keys}
    if 'instance_map' in items[0]:
        result['damage_by_id'] = [item['damage_by_id'] for item in items]
    result['name'] = [item['name'] for item in items]
    if 'localization_target' in items[0]:
        for key in ('localization_target', 'damage_target'):
            result[key] = torch.stack([item[key] for item in items])
    return result


def _seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def build_nric_loader(args, *, training=True, max_iters=None, include_instances=True):
    """CLI namespace adapter; evaluation always uses one complete scene."""
    prefix = 'train' if training else 'test'
    batch_size = int(args.batch_size) if training else 1
    seed = int(getattr(args, 'seed', 42))
    dataset = NRICDataset(
        getattr(args, f'{prefix}_dataset_path'),
        getattr(args, f'{prefix}_data_list_path'),
        crop_size=int(args.crop_size), training=training,
        max_iters=(args.max_iters if max_iters is None else max_iters) if training else None,
        batch_size=batch_size, seed=seed, include_instances=include_instances,
    )
    workers = getattr(args, 'num_workers' if training else 'eval_num_workers', 0)
    workers = int(workers or 0)
    generator = torch.Generator().manual_seed(seed)
    start_iter = int(getattr(args, 'start_iter', 0)) if training else 0
    sampler = None
    if training:
        if start_iter < 0 or start_iter * batch_size > len(dataset):
            raise ValueError('start_iter is outside the training iteration budget')
        sampler = torch.randperm(len(dataset), generator=generator).tolist()
        sampler = sampler[start_iter * batch_size:]
    kwargs = {'prefetch_factor': int(getattr(args, 'prefetch_factor', 2))} if workers else {}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, sampler=sampler,
                        num_workers=workers, pin_memory=bool(getattr(args, 'pin_memory', True)),
                        drop_last=False, collate_fn=nric_collate,
                        worker_init_fn=_seed_worker, generator=generator,
                        persistent_workers=workers > 0, **kwargs)
    loader.nric_iteration_offset = start_iter
    return loader
