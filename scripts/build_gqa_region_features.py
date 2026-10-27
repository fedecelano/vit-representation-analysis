#!/usr/bin/env python3
"""Create GQA object-level area-weighted features from precomputed dense shards.

CPU only. One region shard per input dense shard; restart skips fully validated
output shards. Never edits dense features or scene graphs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
import torch
from safetensors.torch import load_file, save_file, safe_open

from representation_analysis.extraction.region_pooling import transform_gqa_box, pool_objects


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(args):
    dataset_dir = args.dataset_dir.expanduser().resolve()
    dense_dir = args.dense_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == dense_dir or output_dir.is_relative_to(dense_dir):
        raise ValueError('Regional output must not be within dense input directory')
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs = json.loads((dataset_dir / 'annotations' / f'{args.split}_sceneGraphs.json').read_text(encoding='utf-8'))
    source_cfg = json.loads((dense_dir / 'run_config.json').read_text(encoding='utf-8'))
    if source_cfg['split'] != args.split or source_cfg['num_images'] != len(graphs):
        raise ValueError('Dense run_config and GQA scene graph split/count mismatch')
    if source_cfg['image_size'] != [336, 336] or source_cfg['patch_size'] != 14:
        raise ValueError('Unexpected dense image geometry')
    if source_cfg['layer_names'] != ['L0'] + [f'L{i}' for i in range(1,13)] + ['Final']:
        raise ValueError('Unexpected layer order')
    if source_cfg['num_tokens'] != 577 or source_cfg['embedding_dim'] != 768:
        raise ValueError('Unexpected token/embedding dimensions')
    indices = sorted(dense_dir.glob('shard_*.json'))
    if not indices:
        raise ValueError('No dense shard indices')

    cfg = {'version': 1, 'split': args.split, 'dataset_dir': str(dataset_dir),
           'dense_dir': str(dense_dir), 'dense_config_sha256': digest(dense_dir / 'run_config.json'),
           'visibility_threshold': args.min_visibility, 'pooling': 'patch_intersection_area_weighted_mean',
           'output_dtype': 'float16', 'layers': source_cfg['layer_names'],
           'patch_size': 14, 'prefix_tokens': 1}
    out_cfg = output_dir / 'run_config.json'
    if out_cfg.exists():
        if json.loads(out_cfg.read_text(encoding='utf-8')) != cfg:
            raise ValueError('Output config differs: refusing to mix experiments')
    elif any(output_dir.iterdir()):
        raise ValueError('Non-empty output without configuration')
    else:
        atomic_json(out_cfg, cfg)

    counts = Counter()
    seen_images = set()
    for j, src_index in enumerate(indices):
        if src_index.name != f'shard_{j:06d}.json':
            raise ValueError(f'Missing input shard before {src_index.name}')
        idx = json.loads(src_index.read_text(encoding='utf-8'))
        image_ids, geos = idx['image_ids'], idx['geometry']
        if len(image_ids) != len(geos):
            raise ValueError(f'Geometry/ID count mismatch: {src_index}')
        if any(str(i) in seen_images for i in image_ids):
            raise ValueError('Duplicate image ID across shards')
        seen_images.update(map(str, image_ids))
        tensor_input = dense_dir / idx['shard']
        dest_tensor = output_dir / f'shard_{j:06d}.safetensors'
        dest_index = output_dir / f'shard_{j:06d}.json'
        source_hash = idx.get('sha256')
        if not source_hash:
            raise ValueError('Missing source shard SHA-256')
        if dest_index.exists():
            existing = json.loads(dest_index.read_text(encoding='utf-8'))
            if (not dest_tensor.exists() or existing.get('source_sha256') != source_hash or
                    existing.get('source_index_sha256') != digest(src_index) or
                    existing.get('sha256') != digest(dest_tensor)):
                raise ValueError(f'Invalid existing regional shard {j}; refusing to overwrite')
            with safe_open(dest_tensor, framework='pt', device='cpu') as f:
                shape = f.get_slice('object_features').get_shape()
                if tuple(shape) != (len(existing['objects']), 14, 768):
                    raise ValueError(f'Invalid cached regional tensor shape: {j}')
            counts['reused_shards'] += 1
            counts['kept_objects'] += len(existing['objects'])
            counts['images'] += len(image_ids)
            print(f'Reused shard {j}: {len(existing["objects"])} objects', flush=True)
            continue
        if dest_tensor.exists():
            # A crash after committing tensor but before index: safe to replace orphan.
            dest_tensor.unlink()
        if not tensor_input.is_file() or digest(tensor_input) != source_hash:
            raise ValueError(f'Missing/corrupted dense input: {tensor_input}')
        dense = load_file(str(tensor_input), device='cpu')['visual_features']
        if tuple(dense.shape) != (len(image_ids), 14, 577, 768):
            raise ValueError(f'Invalid input dense tensor shape: {tensor_input}')
        features, records = [], []
        for i, (image_id, geo) in enumerate(zip(image_ids, geos)):
            image_id = str(image_id)
            if image_id not in graphs:
                raise ValueError(f'Missing scene graph: {image_id}')
            graph = graphs[image_id]
            if [graph['width'], graph['height']] != [geo['original_width'], geo['original_height']]:
                raise ValueError(f'Geometry mismatch: {image_id}')
            boxes, object_meta = [], []
            for object_id, obj in graph['objects'].items():
                box, vis, area = transform_gqa_box(obj, geo)
                counts['all_objects'] += 1
                if vis + 1e-10 < args.min_visibility or area <= 0:
                    counts['filtered_objects'] += 1
                    continue
                boxes.append(box)
                object_meta.append({'image_id': image_id, 'object_id': str(object_id),
                                    'category': str(obj.get('name', '')),
                                    'attributes': sorted(set(map(str, obj.get('attributes', [])))),
                                    'visible_fraction': round(vis, 8), 'visible_bbox_xyxy': list(box),
                                    'visible_area_px': round(area, 6)})
            if boxes:
                feat = pool_objects(dense[i], boxes)
                if not torch.isfinite(feat).all():
                    raise ValueError(f'Nonfinite pooled features: {image_id}')
                features.append(feat.to(torch.float16))
                records.extend(object_meta)
        tensor = (torch.cat(features, 0) if features
                  else torch.empty((0, 14, 768), dtype=torch.float16)).contiguous()
        tmp = dest_tensor.with_name(dest_tensor.stem + '.tmp.safetensors')
        try:
            save_file({'object_features': tensor}, str(tmp))
            os.replace(tmp, dest_tensor)
            atomic_json(dest_index, {'source_shard': idx['shard'],
                                     'source_sha256': source_hash,
                                     'source_index_sha256': digest(src_index),
                                     'sha256': digest(dest_tensor),
                                     'image_ids': image_ids, 'objects': records})
        finally:
            tmp.unlink(missing_ok=True)
        counts['new_shards'] += 1
        counts['kept_objects'] += len(records)
        counts['images'] += len(image_ids)
        print(f'Committed region shard {j}: {len(records)} objects', flush=True)
    if seen_images != set(map(str, graphs)):
        raise ValueError('Missing/extra images in dense shards')
    print('Completed:', json.dumps(dict(counts), sort_keys=True), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', required=True, type=Path)
    p.add_argument('--dense-dir', required=True, type=Path, help='Path to dense train/val/test split directory')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    p.add_argument('--min-visibility', type=float, default=0.5)
    a = p.parse_args()
    if not (0 <= a.min_visibility <= 1):
        p.error('--min-visibility must be in [0,1]')
    main(a)
