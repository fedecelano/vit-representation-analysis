#!/usr/bin/env python3
"""Audit GQA object visibility after the *recorded* SteerViT Resize+CenterCrop.

CPU only: reads scene graphs and per-image shard JSON, never feature tensors.
Does not filter annotations or modify any existing extraction output.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

SPLITS = ('train', 'val', 'test')
BINS = ('invisible', '(0,.25)', '[.25,.5)', '[.5,.75)', '[.75,1)', 'full')


def read_json(path: Path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def visible_bin(r):
    if r <= 0: return 'invisible'
    if r < .25: return '(0,.25)'
    if r < .5: return '[.25,.5)'
    if r < .75: return '[.5,.75)'
    if r < 1 - 1e-9: return '[.75,1)'
    return 'full'


def summary(counter: Counter):
    n = sum(counter.values())
    return {'total': n, 'counts': {b: counter[b] for b in BINS},
            'percent': {b: round(100 * counter[b] / n, 3) if n else 0 for b in BINS}}


def geometry_index(output_dir: Path, split: str):
    root = output_dir / split
    cfg = read_json(root / 'run_config.json')
    if cfg.get('split') != split:
        raise ValueError(f'Split mismatch in {root}/run_config.json')
    if cfg.get('num_images') is None:
        raise ValueError(f'Missing num_images in {root}')
    if cfg.get('image_size') != [336, 336]:
        raise ValueError(f'Unexpected model input resolution in {root}: {cfg.get("image_size")}')
    if 'Resize' not in cfg.get('transform', '') or 'CenterCrop' not in cfg.get('transform', ''):
        raise ValueError(f'Unexpected transform in {root}')
    shards = sorted(root.glob('shard_*.json'))
    if not shards:
        raise FileNotFoundError(f'No shard indices in {root}')
    result = {}
    for i, index_path in enumerate(shards):
        if index_path.name != f'shard_{i:06d}.json':
            raise ValueError(f'Gap in shard indices: {index_path}')
        idx = read_json(index_path)
        ids, geos = idx['image_ids'], idx['geometry']
        if len(ids) != len(geos):
            raise ValueError(f'ID/geometry length mismatch in {index_path}')
        for image_id, geo in zip(ids, geos):
            image_id = str(image_id)
            if image_id in result:
                raise ValueError(f'Duplicate image ID: {split}/{image_id}')
            required = ('original_width', 'original_height', 'resized_width',
                        'resized_height', 'crop_left', 'crop_top')
            if any(k not in geo for k in required):
                raise ValueError(f'Missing geometry fields: {split}/{image_id}')
            vals = [geo[k] for k in required]
            if any(type(v) is not int for v in vals):
                raise ValueError(f'Geometry should be integers: {split}/{image_id}')
            ow, oh, rw, rh, cx, cy = vals
            if min(ow, oh, rw, rh) <= 0 or cx < 0 or cy < 0 or cx + 336 > rw or cy + 336 > rh:
                raise ValueError(f'Impossible resize/crop geometry: {split}/{image_id}')
            result[image_id] = geo
    if len(result) != cfg['num_images']:
        raise ValueError(f'Incomplete indices in {root}: {len(result)}/{cfg["num_images"]}')
    return result


def rectangle(obj, geo):
    """GQA xywh originals -> resized xyxy -> crop intersection; float geometry."""
    coords = [obj.get(k) for k in ('x', 'y', 'w', 'h')]
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in coords):
        return None
    x, y, w, h = coords
    if w <= 0 or h <= 0:
        return None
    sx = geo['resized_width'] / geo['original_width']
    sy = geo['resized_height'] / geo['original_height']
    left = x * sx - geo['crop_left']
    top = y * sy - geo['crop_top']
    right = (x + w) * sx - geo['crop_left']
    bottom = (y + h) * sy - geo['crop_top']
    clipped = (max(0., min(336., left)), max(0., min(336., top)),
               max(0., min(336., right)), max(0., min(336., bottom)))
    area = (right - left) * (bottom - top)
    remaining = max(0., clipped[2] - clipped[0]) * max(0., clipped[3] - clipped[1])
    ratio = max(0., min(1., remaining / area))
    return {'visible_fraction': ratio, 'visible_area_px': remaining,
            'visible_bbox_xyxy': clipped}


def relation_targets(objects):
    """Yield source-target pairs, counting each directed GQA annotation once."""
    for source_id, source in objects.items():
        for rel in source.get('relations', []):
            target = rel.get('object')
            if target is not None:
                yield str(source_id), str(target), str(rel.get('name', ''))


def analyze_split(dataset_dir, output_dir, split):
    graphs = read_json(dataset_dir / 'annotations' / f'{split}_sceneGraphs.json')
    geometry = geometry_index(output_dir, split)
    if set(map(str, graphs)) != set(geometry):
        missing_geo = sorted(set(map(str, graphs)) - set(geometry))[:5]
        missing_graph = sorted(set(geometry) - set(map(str, graphs)))[:5]
        raise ValueError(f'Split {split}: image ID mismatch: missing geometry {missing_geo}, missing graphs {missing_graph}')
    global_counts = Counter()
    categories = defaultdict(Counter)
    attributes = defaultdict(Counter)
    relations = defaultdict(Counter)
    survival_counts = Counter()
    visibility = {}
    invalid = []
    size_counts = Counter()
    for image_id, graph in graphs.items():
        image_id = str(image_id)
        geo = geometry[image_id]
        if (int(graph['width']), int(graph['height'])) != (geo['original_width'], geo['original_height']):
            raise ValueError(f'Original dimensions mismatch: {split}/{image_id}')
        objects = {str(k): v for k, v in graph['objects'].items()}
        per_image = {}
        for object_id, obj in objects.items():
            box = rectangle(obj, geo)
            if box is None:
                invalid.append([image_id, object_id])
                continue
            r = box['visible_fraction']
            per_image[object_id] = r
            b = visible_bin(r)
            global_counts[b] += 1
            categories[str(obj.get('name', '<unnamed>'))][b] += 1
            for attr in set(map(str, obj.get('attributes', []))):
                attributes[attr][b] += 1
            if r > 0:
                size_counts['visible_bbox_area_lt_one_patch'] += (box['visible_area_px'] < 14 * 14)
                size_counts['visible_bbox_area_ge_one_patch'] += (box['visible_area_px'] >= 14 * 14)
        visibility[image_id] = per_image
        for source_id, target_id, label in relation_targets(objects):
            survival_counts['relation_annotations'] += 1
            if source_id not in per_image or target_id not in per_image:
                survival_counts['relations_invalid_endpoint'] += 1
                continue
            a, b = per_image[source_id], per_image[target_id]
            if a > 0 and b > 0:
                survival_counts['both_visible'] += 1
                relations[label]['both_visible'] += 1
            elif a == 0 and b == 0:
                survival_counts['both_invisible'] += 1
                relations[label]['both_invisible'] += 1
            else:
                survival_counts['one_visible'] += 1
                relations[label]['one_visible'] += 1
    return {
        'split': split, 'images': len(graphs),
        'object_visibility': summary(global_counts),
        'object_by_category': {k: summary(v) for k,v in sorted(categories.items())},
        'attribute_labels_by_name': {k: summary(v) for k,v in sorted(attributes.items())},
        'relations': dict(survival_counts),
        'relation_by_name': {k: dict(v) for k,v in sorted(relations.items())},
        'visible_object_size': dict(size_counts),
        'invalid_bbox_count': len(invalid), 'invalid_bbox_examples': invalid[:20],
        'note': 'Visible means any positive box intersection; no eligibility threshold is applied. Attribute counts may include multiple labels per object. Relations are directed annotations, including inverse duplicates.'
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', required=True, type=Path)
    parser.add_argument('--features-dir', required=True, type=Path,
                        help='Root containing train/, val/, test/ extraction outputs')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    results = {'method': 'GQA xywh -> scaled using stored resized/original dimensions -> subtract stored center-crop offset -> clip to [0,336]^2',
               'splits': {}}
    for split in SPLITS:
        report = analyze_split(args.dataset_dir, args.features_dir, split)
        results['splits'][split] = report
        s = report['object_visibility']
        print(f'{split}: images={report["images"]}, objects={s["total"]}, '
              f'full={s["counts"]["full"]}, partial={s["total"]-s["counts"]["full"]-s["counts"]["invisible"]}, '
              f'invisible={s["counts"]["invisible"]}, relations_both_visible={report["relations"].get("both_visible",0)}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f'Output exists; choose a fresh path: {args.output}')
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Report saved to {args.output}')

if __name__ == '__main__':
    main()
