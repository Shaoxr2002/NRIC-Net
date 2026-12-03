"""Prepare official xBD train/test directories for NRIC-Net once.

Input: <xbd_root>/<split>/{images,labels} in the original xBD layout.
Output: <out_root>/<split>/{images_pre,images_post,targets,nter_bda_static},
plus <out_root>/<split>_set.txt. Existing prepared data need not be regenerated.
The physical folder name nter_bda_static is a retained data-format name, not a
model dependency. Static uint16 maps/index keep schema version 1 exactly.

Localization uses pre-disaster polygons. Damage targets rasterize classified
post-disaster polygons in damage-label order (0=background, 1..4=classes).
Static instance maps use original post-polygon order, last polygon wins;
index labels remain internal 0..3 with sentinel255 at ID0. Unclassified post
polygons are dropped exactly as in previously prepared training data. These
ordering rules deliberately remain distinct; do not rewrite existing labels.

Usage:
  python tools/prepare_xbd_nric.py --xbd_root /path/to/raw/xBD \\\n      --out_root /path/to/NRIC-Net/data/xBD
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


DAMAGE_LABEL_MAP = {
    'no-damage': 0,
    'minor-damage': 1,
    'major-damage': 2,
    'destroyed': 3,
    'un-classified': 4,
}

NUM_DAMAGE_CLASSES = 4          # 0-3 有效, 4(un-classified) 丢弃
OFFICIAL_SIZE = 1024            # 官方 metrics 强制 1024x1024
STATIC_SCHEMA_VERSION = 1
BACKGROUND_ID = 0
MAX_INSTANCE_ID = np.iinfo(np.uint16).max


# ----------------------------------------------------------------------
def sanitize_id(scene: str) -> str:
    """场景名映射到真值文件名中的 img_id；保留已有映射规则。"""
    s = scene.replace('_', '-')
    return ''.join(c if (c.isalnum() or c == '-') else '-' for c in s)


def parse_xbd_json(json_path: Path):
    """保持既有栅格语义：解析外环 polygon，不处理 holes。"""
    with open(json_path) as f:
        data = json.load(f)
    out = []
    for feat in data.get('features', {}).get('xy', []):
        props = feat.get('properties', {})
        sub_type = props.get('subtype')
        damage = DAMAGE_LABEL_MAP.get(sub_type) if sub_type else None
        wkt = feat.get('wkt', '')
        if not wkt.startswith('POLYGON'):
            continue
        try:
            inner = wkt[wkt.index('((') + 2: wkt.rindex('))')]
            outer = inner.split('), (')[0]
            pts = [tuple(map(float, p.strip().split())) for p in outer.split(',')]
            poly = np.array(pts, dtype=np.float32)
            if len(poly) < 3:
                continue
        except Exception:
            continue
        out.append({'polygon': poly, 'damage': damage})
    return out


def rasterize_seg(buildings, H, W) -> np.ndarray:
    """0/1 建筑掩码 (训练分割头用, 含 un-classified)。"""
    canvas = np.zeros((H, W), dtype=np.uint8)
    for b in buildings:
        cv2.fillPoly(canvas, [b['polygon'].astype(np.int32)], 1)
    return canvas


def rasterize_instance_map(instances, H, W) -> np.ndarray:
    """把有效 post 建筑一次性栅格化为紧凑的 uint16 实例 ID 图。"""
    if len(instances) > MAX_INSTANCE_ID:
        raise ValueError(
            f'单场景实例数 {len(instances)} 超过 uint16 上限 '
            f'{MAX_INSTANCE_ID}'
        )
    canvas = np.zeros((H, W), dtype=np.uint16)
    for instance in instances:
        polygon = np.asarray(instance['polygon'], dtype=np.float32).astype(np.int32)
        cv2.fillPoly(
            canvas,
            [polygon.reshape(-1, 1, 2)],
            int(instance['instance_id']),
        )
    return canvas


def _to_official_size(arr: np.ndarray) -> np.ndarray:
    """保证 1024x1024 uint8 (xBD 本就是 1024, 通常 no-op)。"""
    if arr.shape[:2] != (OFFICIAL_SIZE, OFFICIAL_SIZE):
        arr = cv2.resize(arr, (OFFICIAL_SIZE, OFFICIAL_SIZE),
                         interpolation=cv2.INTER_NEAREST)
    return arr.astype(np.uint8)


def rasterize_official_targets(localization_mask, instances, H, W):
    """
    按 ChangeMamba/xView2 数据口径栅格化官方格式真值:
      damage PNG       : 0=背景, 1-4=损毁等级 (= 内部标签 + 1)
      localization PNG : pre-disaster 建筑掩码
    """
    dmg = np.zeros((H, W), dtype=np.uint8)
    for b in sorted(instances, key=lambda x: x['damage']):
        poly = np.array(b['polygon'], dtype=np.float32).astype(np.int32)
        cv2.fillPoly(dmg, [poly.reshape(-1, 1, 2)], int(b['damage']) + 1)
    loc = (np.asarray(localization_mask) > 0).astype(np.uint8)
    return _to_official_size(loc), _to_official_size(dmg)


# ----------------------------------------------------------------------
def process_split(src_root: Path, dst_root: Path, split: str, tag: str):
    img_dir = src_root / split / 'images'
    lbl_dir = src_root / split / 'labels'
    if not img_dir.exists():
        print(f'[跳过] {split} 不存在 ({img_dir})')
        return

    out = dst_root / split
    for sub in ('images_pre', 'images_post', 'targets'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    targ_dir = out / 'targets'
    static_dir = out / 'nter_bda_static'
    instance_map_dir = static_dir / 'instance_maps'
    instance_map_dir.mkdir(parents=True, exist_ok=True)

    scenes = sorted(
        p.name.replace('_pre_disaster.png', '')
        for p in img_dir.glob('*_pre_disaster.png')
    )
    print(f'[{split}] 共发现 {len(scenes)} 个场景')

    processed_scenes = []
    id_map = {}                       # scene -> img_id
    seen_ids = {}                     # img_id -> scene  (碰撞检测)
    n_dropped_buildings = 0
    n_id_collisions = 0
    n_static_instances = 0
    static_scene_index = {}

    for scene in tqdm(scenes, desc=split):
        pre_img_p = img_dir / f'{scene}_pre_disaster.png'
        post_img_p = img_dir / f'{scene}_post_disaster.png'
        pre_lbl_p = lbl_dir / f'{scene}_pre_disaster.json'
        post_lbl_p = lbl_dir / f'{scene}_post_disaster.json'

        if not (pre_img_p.exists() and post_img_p.exists()
                and pre_lbl_p.exists() and post_lbl_p.exists()):
            continue

        pre_img = cv2.imread(str(pre_img_p))
        post_img = cv2.imread(str(post_img_p))
        if pre_img is None or post_img is None:
            tqdm.write(f'[{split}] 读图失败,跳过 {scene}')
            continue
        H, W = pre_img.shape[:2]

        # ---- img_id 及碰撞检测 ----
        img_id = sanitize_id(scene)
        if img_id in seen_ids:
            n_id_collisions += 1
            suffix = 1
            while f'{img_id}-dup{suffix}' in seen_ids:
                suffix += 1
            img_id = f'{img_id}-dup{suffix}'
            tqdm.write(f'[{split}] img_id 碰撞, {scene} -> {img_id}')
        seen_ids[img_id] = scene
        id_map[scene] = img_id

        cv2.imwrite(str(out / 'images_pre' / f'{scene}.png'), pre_img)
        cv2.imwrite(str(out / 'images_post' / f'{scene}.png'), post_img)

        # ---- pre 建筑 0/1 掩码，用于正式定位真值 ----
        pre_buildings = parse_xbd_json(pre_lbl_p)
        seg = rasterize_seg(pre_buildings, H, W)

        # ---- instances: post 建筑 {polygon, damage 0-3} ----
        post_buildings = parse_xbd_json(post_lbl_p)
        instances = []
        for b in post_buildings:
            d = b['damage']
            if d is None or d >= NUM_DAMAGE_CLASSES:      # 丢弃 un-classified
                n_dropped_buildings += 1
                continue
            instances.append({
                'instance_id': len(instances) + 1,
                'polygon': b['polygon'].tolist(),
                'damage': int(d),
            })

        # ---- NRIC-Net 静态监督: 训练时不再逐实例解析/栅格化 polygon ----
        instance_map = rasterize_instance_map(instances, H, W)
        map_path = instance_map_dir / f'{scene}.png'
        if not cv2.imwrite(str(map_path), instance_map):
            raise OSError(f'写入 NRIC-Net instance map 失败: {map_path}')
        static_scene_index[scene] = {
            'shape': [int(H), int(W)],
            # 下标即 instance_id；0 是背景哨兵，不属于损毁类别。
            'damage_by_id': [255] + [int(item['damage']) for item in instances],
        }
        n_static_instances += len(instances)

        # ---- xview2 官方格式真值 PNG ----
        loc_png, dmg_png = rasterize_official_targets(seg, instances, H, W)
        cv2.imwrite(
            str(targ_dir / f'{tag}_localization_{img_id}_target.png'), loc_png)
        cv2.imwrite(
            str(targ_dir / f'{tag}_damage_{img_id}_target.png'), dmg_png)

        processed_scenes.append(scene)

    # ---- 场景列表 txt ----
    list_path = dst_root / f'{split}_set.txt'
    with open(list_path, 'w') as f:
        for s in processed_scenes:
            f.write(s + '\n')

    # ---- id_map.json: 训练 evaluate() 读取, 保证两端 img_id / tag 一致 ----
    with open(targ_dir / 'id_map.json', 'w') as f:
        json.dump({'tag': tag, 'ids': id_map}, f, indent=2)

    # 单个 split 只写两个紧凑索引文件；不做逐文件 hash 或重复栅格检查。
    with open(static_dir / 'instance_index.json', 'w') as f:
        json.dump(
            {
                'schema_version': STATIC_SCHEMA_VERSION,
                'scenes': static_scene_index,
            },
            f,
            separators=(',', ':'),
        )
    with open(static_dir / 'manifest.json', 'w') as f:
        json.dump(
            {
                'schema_version': STATIC_SCHEMA_VERSION,
                'source_dataset': 'xBD',
                'source_split': split,
                'instance_map_dtype': 'uint16',
                'background_id': BACKGROUND_ID,
                'valid_damage_labels': list(range(NUM_DAMAGE_CLASSES)),
                'unclassified_policy': 'drop',
                'overlap_policy': 'last_polygon_wins',
                'scene_count': len(processed_scenes),
                'instance_count': n_static_instances,
            },
            f,
            indent=2,
        )

    print(f'[{split}] 处理完成: 场景 {len(processed_scenes)} 个, '
          f'丢弃 un-classified/None 建筑 {n_dropped_buildings} 个'
          + (f', img_id 碰撞 {n_id_collisions} 次' if n_id_collisions else ''))
    print(f'[{split}] 列表: {list_path}')
    print(f'[{split}] 官方真值目录: {targ_dir}  (tag="{tag}")')
    print(f'[{split}] NRIC-Net 静态监督: {static_dir}')


# ----------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            '把 xBD 原始数据一次性转成本项目格式，并产出 xView2 官方真值与 '
            'NRIC-Net 静态实例监督'
        ),
    )
    parser.add_argument('--xbd_root', required=True)
    parser.add_argument('--out_root', required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'test'],
                        help="要处理的划分, 默认 ['train', 'test']")
    parser.add_argument('--tag', default='test', choices=['test', 'hold'],
                        help="官方文件名里的 test_hold 段, 必须是 'test' 或 'hold'")
    args = parser.parse_args()

    if 'holdout' in args.splits:
        print('[警告] holdout 已弃用, 自动忽略')
        args.splits = [s for s in args.splits if s != 'holdout']

    for split in args.splits:
        process_split(Path(args.xbd_root), Path(args.out_root), split, args.tag)
    print('全部完成。')
