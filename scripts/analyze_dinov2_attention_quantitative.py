#!/usr/bin/env python3
"""Quantitative, frozen DINOv2 object/relation attention on GQA test images.

Same model, transforms, patch/bbox geometry as the existing qualitative script.
All attention weights are computed post-softmax, including the CLS key in the
normalization. Metrics are averaged across images before producing layer curves.
No dense QKV or attention matrices are written to disk.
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


def write_csv(file, rows, fields):
    with file.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_region_index(root):
    """Ground candidates in precisely the regions used by object probing."""
    found = collections.defaultdict(dict)
    indexes = sorted(root.glob('shard_*.json'))
    if not indexes:
        raise FileNotFoundError(f'No regional shard indices in {root}')
    for index in indexes:
        info = json.loads(index.read_text(encoding='utf-8'))
        for rec in info['objects']:
            found[str(rec['image_id'])][str(rec['object_id'])] = rec
    return found


def inspect_blocks(trunk):
    result = []
    for b, block in enumerate(trunk.blocks, 1):
        attn = getattr(block, 'attn', None)
        if attn is None or not hasattr(attn, 'qkv') or not hasattr(attn, 'num_heads'):
            raise RuntimeError(f'Block {b}: unsupported attention layout')
        if getattr(attn, 'rel_pos_bias', None) is not None or getattr(attn, 'attn_bias', None) is not None:
            raise RuntimeError(f'Block {b}: attention bias needs explicit handling')
        result.append(attn)
    if len(result) != 12:
        raise RuntimeError(f'Expected 12 blocks, found {len(result)}')
    return result


class Capture:
    def __init__(self, blocks):
        self.blocks, self.qkvs, self.handles = blocks, {}, []

    def __enter__(self):
        for b, attn in enumerate(self.blocks, 1):
            def hook(module, args, output, index=b):
                self.qkvs[index] = output.detach().float().cpu()
            self.handles.append(attn.qkv.register_forward_hook(hook))
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        self.qkvs.clear()


def attention_for_queries(raw, attn, query_patches):
    """Return [H,Q,577] normalized attention, Q are patch indices 0..575."""
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 577:
        raise RuntimeError(f'Unexpected QKV shape: {tuple(raw.shape)}')
    heads = int(attn.num_heads)
    if raw.shape[2] % (3 * heads):
        raise RuntimeError('Unexpected QKV channels')
    d = raw.shape[2] // (3 * heads)
    qkv = raw.reshape(577, 3, heads, d).permute(1, 2, 0, 3)
    q, k = qkv[0], qkv[1]
    if hasattr(attn, 'q_norm') and not isinstance(attn.q_norm, torch.nn.Identity):
        dev = next(attn.q_norm.parameters(), None)
        if dev is None:
            raise RuntimeError('Unsupported parameter-free non-identity q_norm')
        q = attn.q_norm(q.to(dev.device)).float().cpu()
    if hasattr(attn, 'k_norm') and not isinstance(attn.k_norm, torch.nn.Identity):
        dev = next(attn.k_norm.parameters(), None)
        if dev is None:
            raise RuntimeError('Unsupported parameter-free non-identity k_norm')
        k = attn.k_norm(k.to(dev.device)).float().cpu()
    logits = (q[:, query_patches + 1] @ k.transpose(-1, -2)) * float(getattr(attn, 'scale', d ** -0.5))
    return torch.softmax(logits, dim=-1)


def metrics_for_query(attn_rows, query_weights, destination_weights):
    """Per-head target mass (patch conditional), enrichment, entropy and CLS mass.

    Fractional patch coverage is used for both source and destination regions.
    Attention entropy is calculated on patch keys only, conditional on attending
    to a patch key, and normalized by log(576).
    """
    device = attn_rows.device
    qweights = query_weights.to(device=device, dtype=attn_rows.dtype)
    qweights = qweights / qweights.sum()
    combined = torch.einsum('q,hqk->hk', qweights, attn_rows)
    cls_mass = combined[:, 0]
    patch = combined[:, 1:]
    spatial_mass = patch.sum(-1).clamp_min(1e-12)
    conditional = patch / spatial_mass[:, None]
    target = destination_weights.to(
    device=device, dtype=conditional.dtype)/196.0
    area_fraction = (target.sum() / target.numel()).clamp_min(1e-12)
    target_mass = (conditional * target[None, :]).sum(-1)
    enrichment = target_mass / area_fraction
    entropy = -(conditional * conditional.clamp_min(1e-12).log()).sum(-1) / np.log(576)
    return (target_mass.numpy(), enrichment.numpy(), entropy.numpy(), cls_mass.numpy())


def aggregate(rows, kind):
    """Two-stage mean: per image then across images, preventing image-size dominance."""
    by_group = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by_group[(int(r['block']), int(r['head']), r.get('relation', 'all'))][r['image_id']].append(r)
    summary = []
    for (block, head, relation), images in sorted(by_group.items()):
        row = {'block': block, 'head': head, 'relation': relation,
               'num_images': len(images), 'num_records': sum(len(v) for v in images.values())}
        for field in ('mass', 'enrichment', 'entropy', 'cls_mass'):
            image_means = [float(np.mean([float(r[field]) for r in subset])) for subset in images.values()]
            row[f'mean_{field}'] = float(np.mean(image_means))
        summary.append(row)
    return summary


def plot_curves(object_summary, relation_summary, out):
    def across_heads(rows, field, relation=None):
        values = []
        for block in BLOCKS:
            chosen = [r for r in rows if r['block'] == block and (relation is None or r['relation'] == relation)]
            values.append(float(np.mean([r[field] for r in chosen])) if chosen else float('nan'))
        return values
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, field, title in zip(axs, ('mean_mass', 'mean_enrichment', 'mean_entropy'),
                                 ('Self-attention mass (patch-conditional)', 'Area-normalized enrichment', 'Patch attention entropy')):
        ax.plot(BLOCKS, across_heads(object_summary, field), marker='o')
        ax.set(xlabel='Transformer block', title=title, xticks=BLOCKS)
        ax.grid(axis='y', alpha=.25)
    axs[0].set_ylabel('Mean across images and heads')
    fig.suptitle('GQA object-to-object attention (frozen DINOv2)')
    fig.tight_layout()
    fig.savefig(out / 'object_attention_metrics_by_block.png', dpi=180)
    plt.close(fig)
    if relation_summary:
        fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5))
        labels = sorted(set(r['relation'] for r in relation_summary))
        for label in labels:
            for ax, field in zip(axs, ('mean_mass', 'mean_enrichment')):
                ax.plot(BLOCKS, across_heads(relation_summary, field, label), marker='.', label=label)
        for ax, title in zip(axs, ('Subject → object patch-conditional mass', 'Subject → object area enrichment')):
            ax.set(title=title, xlabel='Transformer block', xticks=BLOCKS)
            ax.grid(axis='y', alpha=.2)
        handles, legend = axs[0].get_legend_handles_labels()
        fig.legend(handles, legend, loc='lower center', ncol=4, frameon=False)
        fig.suptitle('GQA subject-to-object attention by relation')
        fig.subplots_adjust(bottom=.25, top=.87, wspace=.2)
        fig.savefig(out / 'subject_object_attention_by_block.png', dpi=180, bbox_inches='tight')
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', required=True, type=Path)
    p.add_argument('--regions-dir', required=True, type=Path,
                   help='.../regions_visibility50/TEST_SPLIT; ensures identical object eligibility')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--checkpoint', default='steervit_dinov2_base.pth')
    p.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    p.add_argument('--max-images', type=int, default=60)
    p.add_argument('--max-objects-per-image', type=int, default=12)
    p.add_argument('--max-relations-per-label-image', type=int, default=5)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if min(args.max_images, args.max_objects_per_image, args.max_relations_per_label_image) < 1:
        p.error('Sample sizes must be positive')
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset_dir = args.dataset_dir.expanduser().resolve()
    graphs = json.loads((dataset_dir / 'annotations' / f'{args.split}_sceneGraphs.json').read_text())
    eligible = load_region_index(args.regions_dir.expanduser().resolve())
    model = SteerViT.from_pretrained(args.checkpoint, device=args.device)
    model.eval().requires_grad_(False)
    if tuple(model.image_size) != (336, 336) or model.patch_size != 14 or model.num_img_tokens != 577:
        raise RuntimeError('Expected 336x336/ViT-B14/577 tokens')
    dataset = GQAImageDataset(dataset_dir, args.split, model.get_transforms())
    blocks = inspect_blocks(model.vision_model.trunk)
    object_rows, relation_rows, manifest = [], [], []
    image_count = 0
    with Capture(blocks) as cap, torch.inference_mode():
        for item in dataset:
            image_id = str(item['image_id'])
            candidates = list(eligible.get(image_id, {}).values())
            if not candidates:
                continue
            candidates.sort(key=lambda rec: (-float((rec['visible_bbox_xyxy'][2] - rec['visible_bbox_xyxy'][0]) *
                                                     (rec['visible_bbox_xyxy'][3] - rec['visible_bbox_xyxy'][1])), str(rec['object_id'])))
            candidates = candidates[:args.max_objects_per_image]
            objects = {}
            for rec in candidates:
                raw = np.asarray(patch_overlap_weights(rec['visible_bbox_xyxy']), dtype=np.float32).reshape(-1)
                if raw.size != 576 or raw.sum() <= 0:
                    continue
                objects[str(rec['object_id'])] = {'rec': rec, 'weights': torch.from_numpy(raw)}
            if not objects:
                continue
            graph = graphs[image_id]['objects']
            relations = []
            per_label = collections.Counter()
            for subject_id in sorted(objects):
                for r in graph[subject_id].get('relations', []):
                    target_id = str(r['object'])
                    label = str(r['name'])
                    if target_id in objects and target_id != subject_id and per_label[label] < args.max_relations_per_label_image:
                        relations.append((subject_id, target_id, label))
                        per_label[label] += 1
            patch_queries = torch.unique(torch.cat([torch.nonzero(v['weights'] > 0).flatten() for v in objects.values()])).long()
            patch_to_local = {int(x): i for i, x in enumerate(patch_queries.tolist())}
            source_queries = {}
            for oid, v in objects.items():
                ids = torch.nonzero(v['weights'] > 0).flatten().tolist()
                selected = torch.tensor([patch_to_local[i] for i in ids], dtype=torch.long)
                qweights = v['weights'][ids]
                source_queries[oid] = (selected, qweights)
            cap.qkvs.clear()
            _ = model(item['image'].unsqueeze(0).to(args.device), texts=None)
            if set(cap.qkvs) != set(BLOCKS):
                raise RuntimeError('Missing attention QKV hooks')
            heads_expected = int(blocks[0].num_heads)
            for block_idx in BLOCKS:
                attention = attention_for_queries(cap.qkvs.pop(block_idx), blocks[block_idx-1], patch_queries)
                if attention.shape[0] != heads_expected:
                    raise RuntimeError('Attention head count mismatch')
                for oid, (qinds, qweights) in source_queries.items():
                    current = objects[oid]
                    arrs = metrics_for_query(attention[:, qinds], qweights, current['weights'])
                    for head in range(heads_expected):
                        object_rows.append({'image_id': image_id, 'object_id': oid,
                            'category': current['rec']['category'], 'block': block_idx, 'head': head + 1,
                            'mass': float(arrs[0][head]), 'enrichment': float(arrs[1][head]),
                            'entropy': float(arrs[2][head]), 'cls_mass': float(arrs[3][head])})
                for subject_id, target_id, label in relations:
                    qinds, qweights = source_queries[subject_id]
                    arrs = metrics_for_query(attention[:, qinds], qweights, objects[target_id]['weights'])
                    for head in range(heads_expected):
                        relation_rows.append({'image_id': image_id, 'subject_id': subject_id,
                            'object_id': target_id, 'relation': label, 'block': block_idx, 'head': head + 1,
                            'mass': float(arrs[0][head]), 'enrichment': float(arrs[1][head]),
                            'entropy': float(arrs[2][head]), 'cls_mass': float(arrs[3][head])})
            manifest.append({'image_id': image_id, 'objects': len(objects), 'relations': len(relations)})
            image_count += 1
            print(f'Processed {image_count}/{args.max_images}: image {image_id}, '
                  f'{len(objects)} objects, {len(relations)} relations', flush=True)
            if image_count >= args.max_images:
                break
    if not manifest:
        raise RuntimeError('No eligible images/objects found')
    object_fields = ['image_id', 'object_id', 'category', 'block', 'head', 'mass', 'enrichment', 'entropy', 'cls_mass']
    relation_fields = ['image_id', 'subject_id', 'object_id', 'relation', 'block', 'head', 'mass', 'enrichment', 'entropy', 'cls_mass']
    write_csv(out / 'object_attention_per_head.csv', object_rows, object_fields)
    write_csv(out / 'relation_attention_per_head.csv', relation_rows, relation_fields)
    obj_summary = aggregate(object_rows, 'objects')
    rel_summary = aggregate(relation_rows, 'relations')
    fields = ['block', 'head', 'relation', 'num_images', 'num_records', 'mean_mass', 'mean_enrichment', 'mean_entropy', 'mean_cls_mass']
    write_csv(out / 'object_attention_summary.csv', obj_summary, fields)
    write_csv(out / 'relation_attention_summary.csv', rel_summary, fields)
    plot_curves(obj_summary, rel_summary, out)
    (out / 'analysis_manifest.json').write_text(json.dumps({
        'checkpoint': args.checkpoint, 'split': args.split, 'images': manifest,
        'max_images': args.max_images, 'max_objects_per_image': args.max_objects_per_image,
        'max_relations_per_label_image': args.max_relations_per_label_image,
        'object_query_weighting': 'fractional bbox/patch intersection (same as regional pooling)',
        'metric_normalization': 'softmax includes CLS; target mass and entropy conditional on patch keys; area enrichment against fractional patch area',
        'aggregation': 'per-head mean within image, then equal-weight images; equal-weight heads for curves',
        'sampling_caveat': 'first eligible images, largest boxes; exploratory, nonrandom, not population representative',
        'relation_caveat': 'ordered subject/object; opposite left/right relations are non-independent; only selected objects considered',
        'no_training': True,
    }, indent=2), encoding='utf-8')
    print(f'Saved {len(object_rows)} object rows, {len(relation_rows)} relation rows, '
          f'{len(manifest)} images to {out}', flush=True)


if __name__ == '__main__':
    main()
