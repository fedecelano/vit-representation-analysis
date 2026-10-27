#!/usr/bin/env python3
"""Validate GQA region-feature shards and report post-crop class coverage (CPU-only).

Does not modify input files. Usage: python scripts/validate_gqa_region_features.py
  --dataset-dir ~/thesis/data/gqa_probing_5k
  --regions-dir ~/thesis/outputs/gqa_probing_5k/regions_visibility50
  --output ~/thesis/outputs/gqa_probing_5k/region_validation_report.json
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

SPLITS = ('train', 'val', 'test')
EXPECTED_IMAGES = {'train': 3000, 'val': 1000, 'test': 1000}
EXPECTED_CATEGORIES = {'person', 'body_part', 'wearable', 'vehicle', 'vehicle_part',
                       'animal', 'vegetation', 'building', 'building_part',
                       'urban_infrastructure', 'furniture', 'container',
                       'sports_equipment', 'natural_element'}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def validate_split(dataset_dir: Path, region_root: Path, split: str, check_hashes: bool):
    graph_path = dataset_dir / 'annotations' / f'{split}_sceneGraphs.json'
    graph = json.loads(graph_path.read_text(encoding='utf-8'))
    out_dir = region_root / split
    cfg_path = out_dir / 'run_config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    threshold = float(cfg['visibility_threshold'])
    if cfg['split'] != split or cfg['pooling'] != 'patch_intersection_area_weighted_mean':
        raise ValueError(f'{split}: unexpected run configuration')
    if cfg['layers'] != ['L0'] + [f'L{i}' for i in range(1, 13)] + ['Final']:
        raise ValueError(f'{split}: unexpected layer order')
    if cfg['patch_size'] != 14 or cfg['prefix_tokens'] != 1:
        raise ValueError(f'{split}: unexpected token geometry')

    indices = sorted(out_dir.glob('shard_*.json'))
    tensors = sorted(out_dir.glob('shard_*.safetensors'))
    if not indices:
        raise ValueError(f'{split}: no region indices')
    expected_filenames = [f'shard_{i:06d}' for i in range(len(indices))]
    if [p.stem for p in indices] != expected_filenames or [p.stem for p in tensors] != expected_filenames:
        raise ValueError(f'{split}: missing, unexpected, or orphan shards')

    expected_objects = {(str(i), str(o)) for i, scene in graph.items() for o in scene['objects']}
    graph_categories = {str(scene['objects'][oid]['name']) for scene in graph.values() for oid in scene['objects']}
    if not graph_categories.issubset(EXPECTED_CATEGORIES):
        raise ValueError(f'{split}: unrecognized categories in scene graph: {graph_categories - EXPECTED_CATEGORIES}')
    seen_objects, seen_images = set(), set()
    categories, attributes, excluded_categories = Counter(), Counter(), Counter()
    visible_fraction_min = math.inf
    count = 0
    for i, (index_path, tensor_path) in enumerate(zip(indices, tensors)):
        idx = json.loads(index_path.read_text(encoding='utf-8'))
        objects = idx['objects']
        image_ids = list(map(str, idx['image_ids']))
        if len(image_ids) != len(set(image_ids)) or seen_images.intersection(image_ids):
            raise ValueError(f'{split} shard {i}: duplicate image IDs')
        unknown = set(image_ids) - set(map(str, graph))
        if unknown:
            raise ValueError(f'{split} shard {i}: unknown images {list(unknown)[:3]}')
        seen_images.update(image_ids)
        if check_hashes and file_sha256(tensor_path) != idx['sha256']:
            raise ValueError(f'{split} shard {i}: invalid SHA-256')
        if len(objects) == 0:
            # SafeTensors supports empty first dimension, check metadata and shape anyway.
            pass
        with safe_open(tensor_path, framework='pt', device='cpu') as f:
            if list(f.keys()) != ['object_features']:
                raise ValueError(f'{split} shard {i}: unexpected tensor keys')
            shape = tuple(f.get_slice('object_features').get_shape())
            if shape != (len(objects), 14, 768):
                raise ValueError(f'{split} shard {i}: shape {shape}, expected {(len(objects), 14, 768)}')
            data = f.get_tensor('object_features')
            if data.dtype != torch.float16 or not torch.isfinite(data).all().item():
                raise ValueError(f'{split} shard {i}: wrong dtype or nonfinite features')
        shard_images = set(image_ids)
        for item in objects:
            image_id, object_id = str(item['image_id']), str(item['object_id'])
            key = (image_id, object_id)
            if image_id not in shard_images or key in seen_objects or key not in expected_objects:
                raise ValueError(f'{split} shard {i}: incorrect or duplicate object reference {key}')
            scene_obj = graph[image_id]['objects'][object_id]
            if item['category'] != scene_obj['name']:
                raise ValueError(f'{split} shard {i}: category mismatch {key}')
            original_attrs = sorted(set(map(str, scene_obj.get('attributes', []))))
            if item['attributes'] != original_attrs:
                raise ValueError(f'{split} shard {i}: attribute mismatch {key}')
            vis = float(item['visible_fraction'])
            if not math.isfinite(vis) or not (0 <= vis <= 1) or vis + 1.1e-8 < threshold:
                raise ValueError(f'{split} shard {i}: bad visibility {key}: {vis}')
            box = item['visible_bbox_xyxy']
            if len(box) != 4 or any(not math.isfinite(float(v)) for v in box):
                raise ValueError(f'{split} shard {i}: invalid coordinates {key}')
            x1, y1, x2, y2 = map(float, box)
            if not (0 <= x1 < x2 <= 336 and 0 <= y1 < y2 <= 336):
                raise ValueError(f'{split} shard {i}: box outside crop {key}')
            area = (x2 - x1) * (y2 - y1)
            if not math.isclose(area, float(item['visible_area_px']), rel_tol=1e-4, abs_tol=1e-3):
                raise ValueError(f'{split} shard {i}: incorrect area {key}')
            visible_fraction_min = min(visible_fraction_min, vis)
            seen_objects.add(key)
            categories[item['category']] += 1
            attributes.update(original_attrs)
        count += len(objects)
        if (i + 1) % 25 == 0 or i + 1 == len(indices):
            print(f'{split}: validated {i+1}/{len(indices)} shards; {count} objects', flush=True)

    expected_image_ids = set(map(str, graph))
    if seen_images != expected_image_ids or len(seen_images) != EXPECTED_IMAGES[split]:
        raise ValueError(f'{split}: incomplete image coverage')
    for image_id, object_id in expected_objects - seen_objects:
        excluded_categories[graph[image_id]['objects'][object_id]['name']] += 1
    missing = expected_objects - seen_objects
    return {
        'images': len(seen_images), 'shards': len(indices),
        'all_objects': len(expected_objects), 'kept_objects': count,
        'excluded_objects': len(missing),
        'retention_percent': round(100 * count / len(expected_objects), 3),
        'minimum_stored_visibility': None if count == 0 else visible_fraction_min,
        'visibility_threshold': threshold,
        'by_category': {name: {'original': categories[name] + excluded_categories[name],
                               'kept': categories[name], 'excluded': excluded_categories[name],
                               'retention_percent': round(100*categories[name]/(categories[name]+excluded_categories[name]), 2)
                               if categories[name]+excluded_categories[name] else 0}
                        for name in sorted(EXPECTED_CATEGORIES)},
        'attribute_annotations_on_kept_objects': dict(sorted(attributes.items())),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--regions-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--skip-hashes', action='store_true', help='Faster metadata-only integrity checks; default verifies SHA-256')
    args = p.parse_args()
    report = {'method': 'GQA regional features validation, category coverage after visibility filter', 'splits': {}}
    image_sets, object_sets = {}, {}
    for split in SPLITS:
        print(f'Validating {split}...', flush=True)
        report['splits'][split] = validate_split(args.dataset_dir, args.regions_dir, split, not args.skip_hashes)
        item = report['splits'][split]
        print(f'{split}: {item["kept_objects"]}/{item["all_objects"]} objects ({item["retention_percent"]}%)', flush=True)
        image_sets[split] = set(json.loads((args.dataset_dir / 'annotations' / f'{split}_sceneGraphs.json').read_text()))
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if image_sets[a] & image_sets[b]:
                raise ValueError(f'Image leakage between {a} and {b}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Validation passed; report: {args.output}', flush=True)
    print('\nCategory counts (train / val / test):')
    for category in sorted(EXPECTED_CATEGORIES):
        print(f'{category:24s} ' + ' / '.join(str(report['splits'][s]['by_category'][category]['kept']) for s in SPLITS))

if __name__ == '__main__':
    main()
