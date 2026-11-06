#!/usr/bin/env python3
"""Compact, resumable GQA attention analysis for frozen DINOv2 steering research.

Tasks: object self-attention and directed subject-to-object attention ONLY.
No attribute extraction, annotation matching, metrics, figures, or files.

Top-level output: 3 PNG figures and 2 CSV files. Per-image compressed checkpoints
are kept under cache/ to resume interrupted jobs without rerunning the backbone.

Measurements are descriptive (not causal): patch-conditional attention mass,
area enrichment, normalized attention entropy, and attention to CLS.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLOCKS = tuple(range(1, 13))
RELATIONS = ('behind', 'in', 'in front of', 'near', 'on', 'to the left of', 'to the right of')
METRICS = ('mass', 'enrichment', 'entropy', 'cls_mass')
LABELS = ('object self',) + RELATIONS
CACHE_VERSION = 1
PATCH_PIXELS = 14 * 14


def load_eligible(root: Path) -> dict:
    result = collections.defaultdict(dict)
    files = sorted(root.glob('shard_*.json'))
    if not files:
        raise FileNotFoundError(f'No region index shard_*.json at {root}')
    for filename in files:
        for record in json.loads(filename.read_text(encoding='utf-8'))['objects']:
            image_id, oid = str(record['image_id']), str(record['object_id'])
            if oid in result[image_id]:
                raise ValueError(f'Duplicate region: {image_id}/{oid}')
            result[image_id][oid] = record
    return result


def inspect_blocks(trunk):
    blocks = []
    for idx, block in enumerate(trunk.blocks, 1):
        attn = getattr(block, 'attn', None)
        if attn is None or not hasattr(attn, 'qkv') or not hasattr(attn, 'num_heads'):
            raise RuntimeError(f'Unsupported attention module in block {idx}')
        if getattr(attn, 'rel_pos_bias', None) is not None or getattr(attn, 'attn_bias', None) is not None:
            raise RuntimeError(f'Attention bias not supported in block {idx}')
        blocks.append(attn)
    if len(blocks) != 12:
        raise RuntimeError(f'Expected 12 blocks, got {len(blocks)}')
    return blocks


class Capture:
    def __init__(self, blocks):
        self.blocks, self.qkvs, self.handles = blocks, {}, []

    def __enter__(self):
        for idx, attn in enumerate(self.blocks, 1):
            def hook(_module, _inputs, output, index=idx):
                # No N x N matrices are retained. Each per-block QKV is ~5.3 MB CPU.
                self.qkvs[index] = output.detach().float().cpu()
            self.handles.append(attn.qkv.register_forward_hook(hook))
        return self

    def __exit__(self, *_args):
        for handle in self.handles:
            handle.remove()
        self.qkvs.clear()


def attention_for_queries(raw, attn, patch_indices):
    import torch
    if raw.ndim != 3 or tuple(raw.shape[:2]) != (1, 577):
        raise RuntimeError(f'Unexpected QKV tensor shape: {tuple(raw.shape)}')
    heads = int(attn.num_heads)
    if raw.shape[-1] % (3 * heads):
        raise RuntimeError('Unexpected QKV embedding dimension')
    dim = raw.shape[-1] // (3 * heads)
    qkv = raw.reshape(577, 3, heads, dim).permute(1, 2, 0, 3)
    q, k = qkv[0], qkv[1]
    for kind, name in (('q', 'q_norm'), ('k', 'k_norm')):
        norm = getattr(attn, name, None)
        if norm is not None and not isinstance(norm, torch.nn.Identity):
            parameter = next(norm.parameters(), None)
            if parameter is None:
                raise RuntimeError(f'Unsupported parameterless {name}')
            if kind == 'q':
                q = norm(q.to(parameter.device)).float().cpu()
            else:
                k = norm(k.to(parameter.device)).float().cpu()
    logits = (q[:, patch_indices + 1] @ k.transpose(-1, -2)) * float(getattr(attn, 'scale', dim ** -.5))
    return torch.softmax(logits, dim=-1)


def metrics_for_query(attention, source_weights, destination_weights):
    """Return 4xH values: mass, enrichment, entropy, cls_mass.

    q-patch overlap uses pixel area as query pooling weights; destination
    overlap is fractional patch area, hence /196. Patch mass is conditioned
    on non-CLS destination tokens (separate cls_mass).
    """
    import torch
    weight = source_weights.to(device=attention.device, dtype=attention.dtype)
    weight /= weight.sum()
    pooled = torch.einsum('q,hqk->hk', weight, attention)
    cls_mass = pooled[:, 0]
    p = pooled[:, 1:]
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    dest = (destination_weights.to(device=p.device, dtype=p.dtype) / PATCH_PIXELS).clamp(0, 1)
    mass = (p * dest[None, :]).sum(-1)
    area = dest.mean().clamp_min(1e-12)
    enrichment = mass / area
    entropy = -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(576)
    result = np.stack([x.numpy() for x in (mass, enrichment, entropy, cls_mass)], axis=-1)
    if not np.all(np.isfinite(result)) or not np.all((result[:, [0, 2, 3]] >= -1e-5) & (result[:, [0, 2, 3]] <= 1+1e-5)):
        raise ValueError(f'Invalid attention results {result}')
    return result


def calculate_image(item, graph, records, model, blocks, capture, device):
    import torch
    from representation_analysis.extraction.region_pooling import patch_overlap_weights

    objects = {}
    annotations = graph.get('objects', {})
    for oid, record in sorted(records.items()):
        if oid not in annotations:
            raise RuntimeError(f'Object missing in GQA annotation: {item["image_id"]}/{oid}')
        weight = np.asarray(patch_overlap_weights(record['visible_bbox_xyxy']), dtype=np.float32).reshape(-1)
        if weight.shape != (576,) or not np.isfinite(weight).all():
            raise ValueError(f'Invalid patch overlap weights for {oid}')
        if weight.sum() > 0:
            objects[oid] = (record, torch.from_numpy(weight))

    relations = []
    seen = set()
    for subject in sorted(objects):
        for rel in annotations[subject].get('relations', []):
            target, label = str(rel['object']), str(rel['name'])
            key = (subject, target, label)
            if subject != target and target in objects and label in RELATIONS and key not in seen:
                relations.append(key)
                seen.add(key)
    obj_ids = list(objects)
    obj_categories = [str(objects[oid][0]['category']) for oid in obj_ids]
    rel_labels = [r[2] for r in relations]
    # [num_instances, 12 blocks, 12 heads, 4 metrics]
    obj_values = np.zeros((len(obj_ids), 12, 12, 4), dtype=np.float32)
    rel_values = np.zeros((len(relations), 12, 12, 4), dtype=np.float32)
    if not obj_ids:
        return obj_values, rel_values, obj_categories, rel_labels

    needed = torch.unique(torch.cat([torch.nonzero(objects[oid][1] > 0).flatten() for oid in obj_ids])).long()
    lookup = {int(p): idx for idx, p in enumerate(needed.tolist())}
    queries = {}
    for oid in obj_ids:
        weights = objects[oid][1]
        selected = torch.nonzero(weights > 0).flatten().tolist()
        queries[oid] = (torch.tensor([lookup[i] for i in selected], dtype=torch.long), weights[selected])

    capture.qkvs.clear()
    _ = model(item['image'].unsqueeze(0).to(device), texts=None)
    if set(capture.qkvs) != set(BLOCKS):
        raise RuntimeError(f'Incomplete QKV capture: {sorted(capture.qkvs)}')

    for block in BLOCKS:
        attention = attention_for_queries(capture.qkvs.pop(block), blocks[block-1], needed)
        if attention.shape[0] != 12:
            raise RuntimeError(f'Expected 12 heads, got {attention.shape[0]}')
        for idx, oid in enumerate(obj_ids):
            local, qweights = queries[oid]
            obj_values[idx, block-1] = metrics_for_query(attention[:, local], qweights, objects[oid][1])
        for idx, (subject, target, _label) in enumerate(relations):
            local, qweights = queries[subject]
            rel_values[idx, block-1] = metrics_for_query(attention[:, local], qweights, objects[target][1])
    return obj_values, rel_values, obj_categories, rel_labels


def checkpoint_path(cache_dir, image_id):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', image_id):
        raise ValueError(f'Unsafe image id: {image_id}')
    return cache_dir / f'{image_id}.npz'


def save_image(path, obj, rel, categories, labels):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, object_values=obj, relation_values=rel,
                            object_categories=np.asarray(categories, dtype='U128'),
                            relation_labels=np.asarray(labels, dtype='U128'),
                            cache_version=np.asarray(CACHE_VERSION, dtype=np.int32))
    os.replace(tmp, path)


def write_csv(path, headers, records):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temp, path)


def bootstrap_ci(data, iterations, rng):
    n = len(data)
    if n < 2 or iterations <= 0:
        return (float('nan'), float('nan'))
    # Bounded memory: at most 128 bootstrap resamples in any sub-batch.
    samples = []
    for start in range(0, iterations, 128):
        count = min(128, iterations-start)
        indices = rng.integers(0, n, size=(count, n))
        samples.append(data[indices].mean(axis=1))
    return tuple(float(x) for x in np.percentile(np.concatenate(samples), [2.5, 97.5]))


def summarize(cache_dir, output_dir, n_bootstrap, seed, min_relation_support):
    shard_files = sorted(cache_dir.glob('*.npz'))
    if not shard_files:
        raise RuntimeError('No completed image checkpoints')
    # A label -> per-image 12x12x4 metric tensor; every image counts equally.
    groups = collections.defaultdict(list)
    support_images = collections.Counter()
    support_records = collections.Counter()
    category_images = collections.Counter()
    category_records = collections.Counter()

    for path in shard_files:
        with np.load(path, allow_pickle=False) as z:
            if int(z['cache_version']) != CACHE_VERSION:
                raise ValueError(f'Unsupported cache version at {path}')
            obj, rel = z['object_values'], z['relation_values']
            cats, rels = z['object_categories'].tolist(), z['relation_labels'].tolist()
        if obj.shape != (len(cats), 12, 12, 4) or rel.shape != (len(rels), 12, 12, 4):
            raise ValueError(f'Invalid cached arrays: {path}')
        if len(obj):
            groups['object self'].append(obj.mean(axis=0, dtype=np.float64))
            support_images['object self'] += 1
            support_records['object self'] += len(obj)
        for cat in set(cats):
            category_images[cat] += 1
            category_records[cat] += cats.count(cat)
        for relation in RELATIONS:
            idx = [i for i, x in enumerate(rels) if x == relation]
            if idx:
                groups[relation].append(rel[idx].mean(axis=0, dtype=np.float64))
                support_images[relation] += 1
                support_records[relation] += len(idx)

    rng = np.random.default_rng(seed)
    summary = []
    layer_values = {}
    for label in LABELS:
        if not groups[label]:
            continue
        per_image = np.stack(groups[label])  # [images,block,head,metric]
        means = per_image.mean(axis=0)
        across_heads = per_image.mean(axis=2)
        layer_values[label] = across_heads.mean(axis=0)
        for b in range(12):
            for h in range(13):
                if h == 0:
                    v = across_heads[:, b, :]
                    avg = v.mean(axis=0)
                else:
                    avg = means[b, h-1, :]
                row = {'group': 'object' if label == 'object self' else 'relation',
                       'label': label, 'block': b+1, 'head': 'all' if h == 0 else h,
                       'num_images': int(support_images[label]),
                       'num_records': int(support_records[label])}
                for mi, name in enumerate(METRICS):
                    row[f'mean_{name}'] = float(avg[mi])
                    if h == 0:
                        low, high = bootstrap_ci(v[:, mi], n_bootstrap, rng)
                    else:
                        low, high = float('nan'), float('nan')
                    row[f'ci_low_{name}'] = low
                    row[f'ci_high_{name}'] = high
                summary.append(row)
    fields = ['group','label','block','head','num_images','num_records']
    for name in METRICS:
        fields += [f'mean_{name}', f'ci_low_{name}', f'ci_high_{name}']
    write_csv(output_dir/'attention_summary.csv', fields, summary)

    supports = [{'group': 'object','label': 'ALL','num_images': support_images['object self'],
                 'num_records': support_records['object self']}]
    supports += [{'group': 'category','label': cat,'num_images': category_images[cat],
                  'num_records': category_records[cat]} for cat in sorted(category_records)]
    supports += [{'group': 'relation','label': rel,'num_images': support_images[rel],
                  'num_records': support_records[rel]} for rel in RELATIONS]
    write_csv(output_dir/'class_support.csv', ['group','label','num_images','num_records'], supports)
    make_plots(summary, layer_values, means_for_object=groups['object self'],
               supports=support_records, min_relation_support=min_relation_support, output_dir=output_dir)
    print(f'Analyzed {len(shard_files)} images; {support_records["object self"]} objects; '
          f'{sum(support_records[r] for r in RELATIONS)} directed relations.', flush=True)
    print(f'Final deliverables: {output_dir}/01_object_attention.png, '
          '02_head_layer_heatmap.png, 03_object_relation_comparison.png, '
          'attention_summary.csv, class_support.csv', flush=True)


def make_plots(summary, layer_values, means_for_object, supports, min_relation_support, output_dir):
    def rows(metric):
        return sorted((r for r in summary if r['label'] == 'object self' and r['head'] == 'all'),
                      key=lambda x: x['block'])
    x = np.arange(1, 13)
    base = rows('mass')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (metric, title) in zip(axes, [('mass','Object self-attention mass'),
                                         ('enrichment','Area-normalized enrichment'),
                                         ('entropy','Attention entropy')]):
        ys = [r[f'mean_{metric}'] for r in base]
        lows = [r[f'ci_low_{metric}'] for r in base]
        highs = [r[f'ci_high_{metric}'] for r in base]
        ax.plot(x, ys, '-o', linewidth=1.8, markersize=4)
        ax.fill_between(x, lows, highs, alpha=.16)
        ax.set(title=title, xlabel='Transformer block', xticks=x)
        ax.grid(axis='y', alpha=.2)
        if metric in ('mass','entropy'): ax.set_ylim(0, 1)
        if metric == 'enrichment': ax.axhline(1, color='gray', linestyle='--', linewidth=1)
    fig.suptitle('Frozen DINOv2: object attention across blocks (95% image-bootstrap CI)')
    fig.tight_layout()
    fig.savefig(output_dir/'01_object_attention.png', dpi=180)
    plt.close(fig)

    # Mean over objects within each image, then equal weight to each image.
    a = np.stack(means_for_object).mean(axis=0)[:, :, 1]  # enrichment [12 blocks, 12 heads]
    heat = np.log2(np.maximum(a, 1e-8)).T
    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(heat, aspect='auto', interpolation='nearest', cmap='coolwarm', vmin=-3,
                      vmax=max(3, float(np.nanmax(np.abs(heat)))))
    ax.set_xticks(np.arange(12), x)
    ax.set_yticks(np.arange(12), np.arange(1, 13))
    ax.set(xlabel='Transformer block', ylabel='Attention head',
           title='Object self-attention enrichment by head and block (log2 scale)')
    fig.colorbar(image, ax=ax, label='log2(attention enrichment); 0 = uniform baseline')
    fig.tight_layout()
    fig.savefig(output_dir/'02_head_layer_heatmap.png', dpi=180)
    plt.close(fig)

    # Compare geometry-normalized attentions; never imply these are task performance.
    ordered = ['object self'] + list(RELATIONS)
    matrix = np.full((len(ordered), 12), np.nan)
    labels = []
    for i, label in enumerate(ordered):
        n = supports[label]
        sufficient = label == 'object self' or n >= min_relation_support
        if sufficient and label in layer_values:
            matrix[i] = np.log2(np.maximum(layer_values[label][:, 1], 1e-8))
        labels.append(f'{label} (n={n})' + ('' if sufficient else ' [low n]'))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    masked = np.ma.masked_invalid(matrix)
    cm = plt.get_cmap('coolwarm').copy()
    cm.set_bad('#dddddd')
    vmax = max(3., float(np.max(np.abs(masked.compressed()))) if masked.count() else 3.)
    image = ax.imshow(masked, aspect='auto', cmap=cm, vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(12), x)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set(xlabel='Transformer block', title='Object vs directed relation attention (log2 area enrichment)')
    fig.colorbar(image, ax=ax, label='log2(area enrichment); 0 = uniform baseline')
    fig.text(.5, .015, f'Gray rows: fewer than {min_relation_support} observations; descriptive attention, not probing accuracy',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(output_dir/'03_object_relation_comparison.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', required=True, type=Path)
    parser.add_argument('--regions-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--checkpoint', default='steervit_dinov2_base.pth')
    parser.add_argument('--split', choices=('train','val','test'), default='test')
    parser.add_argument('--max-images', type=int, default=0, help='0 means all eligible images')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--min-relation-support', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--aggregate-only', action='store_true', help='Rebuild summary and PNGs from cached results, CPU only')
    args = parser.parse_args()
    if args.max_images < 0 or args.bootstrap < 0 or args.min_relation_support < 1:
        parser.error('max-images/bootstrap must be >=0; min-relation-support must be >=1')
    output = args.output_dir.expanduser().resolve()
    cache = output/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    config = {'cache_version': CACHE_VERSION, 'split': args.split,
              'checkpoint': args.checkpoint,
              'dataset_dir': str(args.dataset_dir.expanduser().resolve()),
              'regions_dir': str(args.regions_dir.expanduser().resolve()),
              'patch_size': 14, 'image_size': 336, 'visibility_threshold': 0.5,
              'tasks': ['objects','relations'], 'metrics': list(METRICS),
              'conditioning': 'normalize destination attention over visual patches excluding CLS',
              'aggregation': 'within image then across images; bootstrap resamples images',
              'selection': 'all eligible object regions and all directed eligible relations',
              'inverse_relation_caution': 'inverse directional pairs are correlated'}
    cfg = cache/'config.json'
    if cfg.exists():
        existing = json.loads(cfg.read_text(encoding='utf-8'))
        if existing != config:
            raise ValueError(f'Incompatible cached run settings at {cfg}: use a new output directory')
    else:
        cfg.write_text(json.dumps(config, indent=2), encoding='utf-8')

    if not args.aggregate_only:
        import torch
        from steervit import SteerViT
        from representation_analysis.data.gqa_dataset import GQAImageDataset
        graphs = json.loads((args.dataset_dir/'annotations'/f'{args.split}_sceneGraphs.json').read_text(encoding='utf-8'))
        eligible = load_eligible(args.regions_dir)
        model = SteerViT.from_pretrained(args.checkpoint, device=args.device)
        model.eval().requires_grad_(False)
        if tuple(model.image_size) != (336,336) or model.patch_size != 14 or model.num_img_tokens != 577:
            raise RuntimeError('Expected DINOv2 ViT-B/14 at 336 resolution')
        dataset = GQAImageDataset(args.dataset_dir, args.split, model.get_transforms())
        blocks = inspect_blocks(model.vision_model.trunk)
        processed = 0
        with Capture(blocks) as capture, torch.inference_mode():
            for item in dataset:
                image_id = str(item['image_id'])
                if image_id not in eligible:
                    continue
                path = checkpoint_path(cache, image_id)
                if path.exists():
                    # Validate cache (prevents counting half-written files).
                    with np.load(path, allow_pickle=False) as z:
                        if int(z['cache_version']) != CACHE_VERSION:
                            raise ValueError(f'Incompatible checkpoint: {path}')
                    processed += 1
                else:
                    if image_id not in graphs:
                        raise RuntimeError(f'Missing graph for {image_id}')
                    ob, rel, cat, rel_name = calculate_image(item, graphs[image_id], eligible[image_id],
                                                             model, blocks, capture, args.device)
                    save_image(path, ob, rel, cat, rel_name)
                    processed += 1
                    print(f'Image {processed}: {image_id} | objects={len(cat)} relations={len(rel_name)}', flush=True)
                if args.max_images and processed >= args.max_images:
                    break
        print(f'Processed or reused {processed} eligible images.', flush=True)
    summarize(cache, output, args.bootstrap, args.seed, args.min_relation_support)


if __name__ == '__main__':
    main()
