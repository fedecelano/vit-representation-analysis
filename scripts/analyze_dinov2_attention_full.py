#!/usr/bin/env python3
"""Complete GQA test attention audit: object, attribute (no shape), and relation.

Stream per-head CSV rows after each image, retaining per-image means for clustered
bootstrap intervals. Uses original GQA attribute values with the original taxonomy
and, optionally, the exact attribute classes retained by linear probing.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from steervit import SteerViT
from representation_analysis.data.gqa_dataset import GQAImageDataset
from representation_analysis.extraction.region_pooling import patch_overlap_weights

BLOCKS = tuple(range(1, 13))
FAMILIES = ('color', 'material', 'dimensions', 'action')
FIELDS = ('mass', 'enrichment', 'entropy', 'cls_mass')
OBJ_FIELDS = ['image_id', 'object_id', 'category', 'block', 'head', *FIELDS]
REL_FIELDS = ['image_id', 'subject_id', 'object_id', 'relation', 'block', 'head', *FIELDS]
ATTR_FIELDS = ['image_id', 'object_id', 'family', 'value', 'block', 'head', *FIELDS]
SUMMARY_FIELDS = ['kind', 'group', 'block', 'num_images', 'num_instances',
                  *[f'mean_{f}' for f in FIELDS],
                  *[f'ci_low_{f}' for f in FIELDS],
                  *[f'ci_high_{f}' for f in FIELDS]]


def load_region_index(root):
    grouped = collections.defaultdict(dict)
    shards = sorted(root.glob('shard_*.json'))
    if not shards:
        raise FileNotFoundError(f'No shard indexes under {root}')
    for path in shards:
        for rec in json.loads(path.read_text(encoding='utf-8'))['objects']:
            grouped[str(rec['image_id'])][str(rec['object_id'])] = rec
    return grouped


def inspect_blocks(trunk):
    blocks = []
    for idx, block in enumerate(trunk.blocks, 1):
        attn = getattr(block, 'attn', None)
        if attn is None or not hasattr(attn, 'qkv') or not hasattr(attn, 'num_heads'):
            raise RuntimeError(f'Unsupported attention at block {idx}')
        if getattr(attn, 'rel_pos_bias', None) is not None or getattr(attn, 'attn_bias', None) is not None:
            raise RuntimeError(f'Attention bias requires special handling: block {idx}')
        blocks.append(attn)
    if len(blocks) != 12:
        raise RuntimeError(f'Expected 12 blocks, found {len(blocks)}')
    return blocks


class Capture:
    def __init__(self, blocks):
        self.blocks, self.qkvs, self.hooks = blocks, {}, []

    def __enter__(self):
        for index, attn in enumerate(self.blocks, 1):
            def hook(_module, _args, output, idx=index):
                self.qkvs[idx] = output.detach().float().cpu()
            self.hooks.append(attn.qkv.register_forward_hook(hook))
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()
        self.qkvs.clear()


def attention_for_queries(raw, attn, patch_indices):
    if raw.ndim != 3 or tuple(raw.shape[:2]) != (1, 577):
        raise RuntimeError(f'Unexpected qkv shape: {tuple(raw.shape)}')
    nh = int(attn.num_heads)
    if raw.shape[-1] % (3 * nh):
        raise RuntimeError('Invalid qkv channels')
    dim = raw.shape[-1] // (3 * nh)
    qkv = raw.reshape(577, 3, nh, dim).permute(1, 2, 0, 3)
    q, k = qkv[0], qkv[1]
    for name, value in (('q_norm', q), ('k_norm', k)):
        norm = getattr(attn, name, None)
        if norm is not None and not isinstance(norm, torch.nn.Identity):
            param = next(norm.parameters(), None)
            if param is None:
                raise RuntimeError(f'Unsupported parameter-free {name}')
            transformed = norm(value.to(param.device)).float().cpu()
            if name == 'q_norm':
                q = transformed
            else:
                k = transformed
    logits = (q[:, patch_indices + 1] @ k.transpose(-1, -2)) * float(getattr(attn, 'scale', dim ** -0.5))
    return torch.softmax(logits, dim=-1)


def measure(attention_rows, query_weights, target_weights):
    w = query_weights.float()
    w = w / w.sum()
    attended = torch.einsum('q,hqk->hk', w, attention_rows)
    cls_mass = attended[:, 0]
    patch = attended[:, 1:]
    conditional = patch / patch.sum(-1, keepdim=True).clamp_min(1e-12)
    # patch_overlap_weights outputs pixel^2; normalize to fractional coverage.
    target = target_weights.float() / 196.0
    if torch.any(target < -1e-7) or torch.any(target > 1 + 1e-5):
        raise ValueError('Invalid fractional patch coverage')
    mass = (conditional * target[None]).sum(-1)
    area = target.mean().clamp_min(1e-12)
    enrichment = mass / area
    entropy = -(conditional * conditional.clamp_min(1e-12).log()).sum(-1) / np.log(576)
    if torch.any(mass < -1e-5) or torch.any(mass > 1.00001):
        raise ValueError('Target attention mass outside [0,1]')
    return np.stack([t.numpy() for t in (mass, enrichment, entropy, cls_mass)], axis=-1)


def make_attribute_labels(graph_obj, mapping, selected):
    by_family = collections.defaultdict(set)
    for raw in graph_obj.get('original_attributes', []):
        family = mapping.get(raw)
        if family in FAMILIES:
            by_family[family].add(raw)
    # The probing experiment removed multi-valued families before choosing labels.
    return [(family, next(iter(values))) for family, values in by_family.items()
            if len(values) == 1 and (selected is None or next(iter(values)) in selected[family])]


def plot_output(summary, output):
    for kind, filename, columns, ylabel in [
        ('object', 'object_attention_metrics_by_block.png',
         ['mean_mass', 'mean_enrichment', 'mean_entropy'], ['Self-attention mass', 'Area-normalized enrichment', 'Patch entropy']),
        ('relation', 'relation_attention_metrics_by_block.png',
         ['mean_mass', 'mean_enrichment'], ['Subject-to-object mass', 'Area-normalized enrichment']),
        ('attribute', 'attribute_attention_metrics_by_block.png',
         ['mean_mass', 'mean_enrichment'], ['Object self-attention mass', 'Area-normalized enrichment'])
    ]:
        rows = [r for r in summary if r['kind'] == kind]
        if not rows:
            continue
        groups = ['all'] if kind == 'object' else sorted({r['group'] for r in rows})
        if kind == 'attribute':
            groups = [f for f in FAMILIES if f in groups]
        fig, axes = plt.subplots(1, len(columns), figsize=(6 * len(columns), 4.6), squeeze=False)
        for ax, field, label in zip(axes.flat, columns, ylabel):
            for group in groups:
                ix = {int(r['block']): r for r in rows if r['group'] == group}
                ax.plot(BLOCKS, [ix[b][field] if b in ix else np.nan for b in BLOCKS],
                        marker='o', ms=3, lw=1.8, label=group)
            ax.set(xlabel='Transformer block', ylabel=label, xticks=BLOCKS)
            if field == 'mean_mass':
                ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=.22)
        if kind != 'object':
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=min(4, len(groups)), frameon=False)
            fig.subplots_adjust(bottom=.27, top=.88, wspace=.25)
        else:
            fig.tight_layout()
        fig.suptitle(f'GQA {kind} attention — complete evaluation split', y=.99)
        fig.savefig(output / filename, dpi=185, bbox_inches='tight')
        plt.close(fig)
    # Detailed attribute-value plot, one row for each family, class/value curves.
    rows = [r for r in summary if r['kind'] == 'attribute_value']
    if rows:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
        for ax, family in zip(axes.flat, FAMILIES):
            grouped = collections.defaultdict(dict)
            for r in rows:
                if r['group'].startswith(family + '::'):
                    grouped[r['group'].split('::', 1)[1]][int(r['block'])] = r
            for value, d in sorted(grouped.items()):
                ax.plot(BLOCKS, [d[b]['mean_mass'] if b in d else np.nan for b in BLOCKS],
                        marker='.', lw=1.2, label=value)
            ax.set(title=family.title(), xticks=BLOCKS, ylim=(0, 1),
                   xlabel='Transformer block', ylabel='Self-attention mass')
            ax.grid(axis='y', alpha=.2)
            ax.legend(fontsize=7, ncol=2)
        fig.suptitle('Object self-attention by attribute value (single-label, probing taxonomy)')
        fig.tight_layout()
        fig.savefig(output / 'attribute_value_attention_by_block.png', dpi=190)
        plt.close(fig)


def add_sample(store, kind, group, block, image_id, metrics):
    key = (kind, group, block)
    bucket = store[key].get(image_id)
    if bucket is None:
        store[key][image_id] = [np.asarray(metrics, dtype=np.float64).copy(), 1]
    else:
        bucket[0] += metrics
        bucket[1] += 1


def summarise(store, bootstrap, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for (kind, group, block), image_buckets in sorted(store.items()):
        image_means = np.stack([sums / n for sums, n in image_buckets.values()])
        # Each row is [heads averaged, records averaged] for a single image.
        means = np.mean(image_means, axis=0)
        nimg = len(image_means)
        if bootstrap and nimg >= 2:
            indexes = rng.integers(0, nimg, size=(bootstrap, nimg))
            boot = image_means[indexes].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        else:
            lo, hi = np.full(4, np.nan), np.full(4, np.nan)
        row = dict(kind=kind, group=group, block=block, num_images=nimg,
                   num_instances=sum(n for _sums, n in image_buckets.values()))
        for k, val, low, high in zip(FIELDS, means, lo, hi):
            row[f'mean_{k}'] = float(val)
            row[f'ci_low_{k}'] = float(low)
            row[f'ci_high_{k}'] = float(high)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', required=True, type=Path)
    p.add_argument('--regions-dir', required=True, type=Path, help='.../regions_visibility50/test')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--attribute-map', required=True, type=Path)
    p.add_argument('--attribute-audit', type=Path, help='class_selection_audit.json from attribute probing; recommended')
    p.add_argument('--checkpoint', default='steervit_dinov2_base.pth')
    p.add_argument('--split', choices=('train','val','test'), default='test')
    p.add_argument('--max-images', type=int, default=0, help='0 = all eligible images')
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if a.max_images < 0 or a.bootstrap < 0:
        p.error('max-images and bootstrap must be >=0')
    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    mapping_config = json.loads(a.attribute_map.expanduser().read_text())
    mapping = mapping_config['merge']
    selected = None
    if a.attribute_audit:
        aud = json.loads(a.attribute_audit.expanduser().read_text())
        selected = {f: set(aud[f]['selected_classes']) for f in FAMILIES}
    dsroot = a.dataset_dir.expanduser().resolve()
    graphs = json.loads((dsroot / 'annotations' / f'{a.split}_sceneGraphs.json').read_text())
    eligible = load_region_index(a.regions_dir.expanduser().resolve())
    model = SteerViT.from_pretrained(a.checkpoint, device=a.device)
    model.eval().requires_grad_(False)
    if tuple(model.image_size) != (336,336) or model.patch_size != 14 or model.num_img_tokens != 577:
        raise RuntimeError('Expected 336x336 ViT-B/14 with 577 tokens')
    dataset = GQAImageDataset(dsroot, a.split, model.get_transforms())
    blocks = inspect_blocks(model.vision_model.trunk)
    store = collections.defaultdict(lambda: collections.defaultdict(list))
    class_counts = collections.defaultdict(set)
    counts = collections.Counter()
    manifest = []
    with (out / 'object_attention_per_head.csv').open('w', newline='') as fo, \
         (out / 'relation_attention_per_head.csv').open('w', newline='') as fr, \
         (out / 'attribute_attention_per_head.csv').open('w', newline='') as fa, \
         Capture(blocks) as cap, torch.inference_mode():
        ow, rw, aw = csv.DictWriter(fo, OBJ_FIELDS), csv.DictWriter(fr, REL_FIELDS), csv.DictWriter(fa, ATTR_FIELDS)
        for w in (ow, rw, aw):
            w.writeheader()
        for item in dataset:
            image_id = str(item['image_id'])
            if image_id not in eligible:
                continue
            recs = eligible[image_id]
            objects = {}
            for oid, rec in recs.items():
                arr = np.asarray(patch_overlap_weights(rec['visible_bbox_xyxy']), dtype=np.float32).reshape(-1)
                if arr.shape != (576,) or arr.sum() <= 0:
                    continue
                objects[oid] = {'rec': rec, 'weights': torch.from_numpy(arr)}
            if not objects:
                continue
            graph = graphs[image_id]['objects']
            attr = {oid: make_attribute_labels(graph[oid], mapping, selected) for oid in objects}
            relations = [(s, str(r['object']), str(r['name']))
                         for s in sorted(objects) for r in graph[s].get('relations', [])
                         if str(r['object']) in objects and str(r['object']) != s and
                         str(r['name']) in ('behind','in','in front of','near','on','to the left of','to the right of')]
            indices = torch.unique(torch.cat([torch.nonzero(v['weights'] > 0).flatten() for v in objects.values()])).long()
            idxmap = {int(k): i for i, k in enumerate(indices.tolist())}
            qmap = {}
            for oid, v in objects.items():
                patch_ids = torch.nonzero(v['weights'] > 0).flatten().tolist()
                qmap[oid] = (torch.tensor([idxmap[i] for i in patch_ids], dtype=torch.long), v['weights'][patch_ids])
            cap.qkvs.clear()
            _ = model(item['image'].unsqueeze(0).to(a.device), texts=None)
            if set(cap.qkvs) != set(BLOCKS):
                raise RuntimeError(f'Incomplete capture for image {image_id}')
            for block_idx in BLOCKS:
                attention = attention_for_queries(cap.qkvs.pop(block_idx), blocks[block_idx-1], indices)
                for oid, (query_indices, query_weights) in qmap.items():
                    m = measure(attention[:, query_indices], query_weights, objects[oid]['weights'])
                    for hi, metrics in enumerate(m, 1):
                        record = dict(image_id=image_id, object_id=oid, category=objects[oid]['rec']['category'],
                                      block=block_idx, head=hi, **dict(zip(FIELDS, map(float, metrics))))
                        ow.writerow(record)
                        for kind, group in [('object','all'), ('object_category',record['category'])]:
                            add_sample(store, kind, group, block_idx, image_id, metrics)
                        for family, value in attr[oid]:
                            aw.writerow(dict(image_id=image_id, object_id=oid, family=family, value=value,
                                             block=block_idx, head=hi, **dict(zip(FIELDS, map(float, metrics)))))
                            add_sample(store, 'attribute', family, block_idx, image_id, metrics)
                            add_sample(store, 'attribute_value', f'{family}::{value}', block_idx, image_id, metrics)
                for s, t, relation in relations:
                    q, w = qmap[s]
                    m = measure(attention[:, q], w, objects[t]['weights'])
                    for hi, metrics in enumerate(m, 1):
                        rw.writerow(dict(image_id=image_id, subject_id=s, object_id=t, relation=relation,
                                         block=block_idx, head=hi, **dict(zip(FIELDS, map(float, metrics)))))
                        add_sample(store, 'relation', relation, block_idx, image_id, metrics)
            for oid, v in objects.items():
                counts['objects'] += 1
                class_counts[('category',v['rec']['category'])].add((image_id,oid))
                for family,value in attr[oid]:
                    counts['attributes'] += 1
                    class_counts[('attribute',f'{family}::{value}')].add((image_id,oid))
            for s,t,label in relations:
                counts['relations'] += 1
                class_counts[('relation',label)].add((image_id,s,t))
            manifest.append(dict(image_id=image_id, objects=len(objects), relations=len(relations),
                                 attribute_labels=sum(map(len, attr.values()))))
            print(f'Processed {len(manifest)} images: {image_id} ({len(objects)} objects, {len(relations)} relations)', flush=True)
            for f in (fo, fr, fa):
                f.flush()
            if a.max_images and len(manifest) >= a.max_images:
                break
    if not manifest:
        raise RuntimeError('No eligible images')
    summary = summarise(store, a.bootstrap, a.seed)
    with (out/'attention_group_summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    plot_output(summary,out)
    manifest_info = dict(split=a.split, checkpoint=a.checkpoint, images=manifest,
                         counts=dict(counts), class_counts={f'{k}::{v}':len(ids) for (k,v),ids in class_counts.items()},
                         bootstrap_resamples=a.bootstrap, bootstrap_cluster='image_id',
                         preprocessing='SteerViT model.get_transforms; bbox already transformed in regions_visibility50',
                         metrics='patch-conditional; destination overlap weights divided by 196',
                         attributes='original_attributes via original attribute mapping; excludes shape; single value/family only',
                         selected_attribute_classes=sorted(selected) if selected else None,
                         sampling='all eligible objects and all 7 relation types; max_images=0 means all',
                         note='Inference partial CSV rows persist on failure, summary written only after completion')
    (out/'analysis_manifest.json').write_text(json.dumps(manifest_info,indent=2),encoding='utf-8')
    print(f"Completed: {len(manifest)} images; {counts['objects']} objects, {counts['relations']} relations, {counts['attributes']} attribute assignments", flush=True)


if __name__ == '__main__':
    main()
