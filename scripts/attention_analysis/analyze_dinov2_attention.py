#!/usr/bin/env python3
"""Qualitative attention maps for the *same* frozen SteerViT/DINOv2 GQA pipeline.

Extracts true per-head, post-softmax self-attention from timm-style qkv projections
without computing/storing full N x N matrices. First experiment: CLS -> patches
and bbox-area-weighted object queries -> patches. Model remains frozen.

Requires repository src on PYTHONPATH; torch, steervit, pillow, matplotlib.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from steervit import SteerViT
from representation_analysis.data.gqa_dataset import GQAImageDataset
from representation_analysis.extraction.region_pooling import transform_gqa_box, patch_overlap_weights


def inspect_attention(trunk):
    modules = []
    for i, block in enumerate(trunk.blocks, 1):
        attn = getattr(block, 'attn', None)
        if attn is None or not hasattr(attn, 'qkv') or not hasattr(attn, 'num_heads'):
            raise RuntimeError(f'Block {i}: expected timm-like block.attn.qkv and num_heads. '
                               'Do not interpret approximate attention with an incompatible model.')
        if getattr(attn, 'qk_norm', False) and (not hasattr(attn, 'q_norm') or not hasattr(attn, 'k_norm')):
            raise RuntimeError(f'Block {i}: qk normalization unsupported')
        if getattr(attn, 'rel_pos_bias', None) is not None or getattr(attn, 'attn_bias', None) is not None:
            raise RuntimeError(f'Block {i}: attention bias exists and must be included')
        modules.append(attn)
    if len(modules) != 12:
        raise RuntimeError(f'Expected 12 ViT-B attention blocks, found {len(modules)}')
    return modules


class QKCapture:
    def __init__(self, modules):
        self.modules = modules
        self.outputs = {}
        self.handles = []

    def __enter__(self):
        for index, attn in enumerate(self.modules, 1):
            def hook(module, args, result, index=index):
                self.outputs[index] = result.detach().float().cpu()
            self.handles.append(attn.qkv.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.outputs.clear()

    def clear(self):
        self.outputs.clear()


def attention_maps(projected_qkv, attn, query_weights):
    """[H,24,24] CLS and weighted object-query maps, excluding CLS key.

    Returned attentions retain normalization against *all* keys, including CLS.
    Consequently, their patch-map sum can be below 1.
    """
    if projected_qkv.ndim != 3 or projected_qkv.shape[0] != 1:
        raise ValueError(f'Expected single-image qkv, got {projected_qkv.shape}')
    _, n, three_d = projected_qkv.shape
    h = attn.num_heads
    if n != 577 or three_d % (3 * h) != 0:
        raise RuntimeError(f'Unexpected tokens/qkv size: {(n, three_d, h)}')
    dh = three_d // (3 * h)
    qkv = projected_qkv.reshape(n, 3, h, dh).permute(1, 2, 0, 3)
    q, k = qkv[0], qkv[1]
    # timm Attention normalizes q/k after splitting into heads.
    # q_norm/k_norm live on model device; evaluate there when non-identity.
    if hasattr(attn, 'q_norm') and not isinstance(attn.q_norm, torch.nn.Identity):
        dev = next(attn.q_norm.parameters()).device
        q = attn.q_norm(q.to(dev)).float().cpu()
    if hasattr(attn, 'k_norm') and not isinstance(attn.k_norm, torch.nn.Identity):
        dev = next(attn.k_norm.parameters()).device
        k = attn.k_norm(k.to(dev)).float().cpu()
    scale = float(getattr(attn, 'scale', dh ** -0.5))
    w = query_weights.float()
    if w.numel() != 576 or w.sum() <= 0:
        raise ValueError('Empty or invalid object query weights')
    indices = torch.nonzero(w > 0, as_tuple=False).squeeze(1) + 1
    weights = (w[indices - 1] / w.sum()).view(1, -1, 1)
    # Softmax over ALL keys, only retain patch keys for visualization.
    cls_logits = torch.matmul(q[:, 0:1], k.transpose(-2, -1)) * scale
    cls = torch.softmax(cls_logits, dim=-1)[:, 0, 1:].reshape(h, 24, 24)
    obj_logits = torch.matmul(q[:, indices], k.transpose(-2, -1)) * scale
    obj_rows = torch.softmax(obj_logits, dim=-1)[:, :, 1:]
    obj = (obj_rows * weights).sum(dim=1).reshape(h, 24, 24)
    return cls.numpy(), obj.numpy()


def render(image, box, block_results, blocks, path, title):
    # Figures contain original cropped RGB image, and head-averaged maps per block.
    n = len(blocks)
    fig, axes = plt.subplots(2, n + 1, figsize=(3.4 * (n + 1), 7.1), squeeze=False)
    for row in range(2):
        ax = axes[row, 0]
        ax.imshow(image)
        ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                   fill=False, color='cyan', linewidth=2))
        ax.set_title('Input + object bbox')
        ax.axis('off')
        for col, block in enumerate(blocks, 1):
            maps = block_results[block][row]
            avg = maps.mean(axis=0)
            # Display relative spatial pattern; all maps are normalized identically
            # within their individual layer using unit-sum *patch* mass.
            spatial = avg / max(float(avg.sum()), 1e-12)
            ax = axes[row, col]
            ax.imshow(image)
            ax.imshow(spatial, cmap='inferno', alpha=0.65, interpolation='nearest',
                      extent=(0, 336, 336, 0), vmin=0, vmax=max(0.005, float(spatial.max())))
            ax.set_title(f'Block {block}')
            ax.axis('off')
        axes[row, 0].set_ylabel('CLS → patches' if row == 0 else 'Object → patches', fontsize=11)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def head_plot(image, cls, obj, out, block, image_id, object_id):
    fig, axes = plt.subplots(2, 12, figsize=(22, 4.3), squeeze=False)
    for row, maps in enumerate((cls, obj)):
        for h in range(12):
            ax = axes[row, h]
            m = maps[h] / max(float(maps[h].sum()), 1e-12)
            ax.imshow(image)
            ax.imshow(m, cmap='inferno', alpha=.65, extent=(0, 336, 336, 0))
            ax.set_title(f'Head {h + 1}', fontsize=9)
            ax.axis('off')
        axes[row, 0].set_ylabel('CLS' if row == 0 else 'Object')
    fig.suptitle(f'Image {image_id} object {object_id} | block {block}')
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--checkpoint', default='steervit_dinov2_base.pth')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--max-images', type=int, default=6)
    p.add_argument('--blocks', default='1,4,7,9,12')
    p.add_argument('--head-block', type=int, default=12)
    p.add_argument('--min-visibility', type=float, default=0.5)
    p.add_argument('--min-visible-area', type=float, default=500.0)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if a.max_images < 1 or not 0 <= a.min_visibility <= 1 or a.min_visible_area < 0:
        p.error('Invalid sample size/visibility/area')
    blocks = [int(x.strip()) for x in a.blocks.split(',')]
    if not blocks or len(set(blocks)) != len(blocks) or any(x not in range(1, 13) for x in blocks):
        p.error('--blocks must be distinct integers 1..12')
    if a.head_block not in range(1, 13):
        p.error('--head-block must be in 1..12')
    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset_root = a.dataset_dir.expanduser().resolve()
    graphs = json.loads((dataset_root / 'annotations' / f'{a.split}_sceneGraphs.json').read_text())
    model = SteerViT.from_pretrained(a.checkpoint, device=a.device)
    model.eval().requires_grad_(False)
    transform = model.get_transforms()
    dataset = GQAImageDataset(dataset_root, a.split, transform)
    modules = inspect_attention(model.vision_model.trunk)
    if tuple(model.image_size) != (336, 336) or model.patch_size != 14 or model.num_img_tokens != 577:
        raise RuntimeError('Expected 336px images, 14px patches and 577 tokens')
    record = []
    with QKCapture(modules) as capture, torch.inference_mode():
        for i in range(len(dataset)):
            if len(record) >= a.max_images:
                break
            item = dataset[i]
            image_id = str(item['image_id'])
            graph = graphs[image_id]
            geo = {k: item[k] for k in ('original_width', 'original_height', 'resized_width',
                                        'resized_height', 'crop_left', 'crop_top')}
            if [graph['width'], graph['height']] != [geo['original_width'], geo['original_height']]:
                raise ValueError(f'Image size mismatch for {image_id}')
            candidates = []
            for obj_id, obj in graph['objects'].items():
                try:
                    box, vis, area = transform_gqa_box(obj, geo)
                except ValueError:
                    continue
                if vis >= a.min_visibility and area >= a.min_visible_area:
                    candidates.append((area, str(obj_id), str(obj.get('name', '')), box))
            if not candidates:
                continue
            # Deterministic: largest visible object from each eligible image.
            _, object_id, category, box = max(candidates, key=lambda t: (t[0], t[1]))
            weights = patch_overlap_weights(box)
            capture.clear()
            _ = model(item['image'].unsqueeze(0).to(a.device), texts=None)
            if set(capture.outputs) != set(range(1, 13)):
                raise RuntimeError(f'Incomplete qkv capture: {sorted(capture.outputs)}')
            block_maps = {b: attention_maps(capture.outputs[b], modules[b-1], weights)
                          for b in sorted(set(blocks + [a.head_block]))}
            # Recover the exact, unnormalized model input RGB via the model's
            # actual resize and center-crop, avoiding manual coordinate shifts.
            from PIL import Image
            with Image.open(item['image_path']) as f:
                rgb = f.convert('RGB')
                resized = dataset.resize(rgb)
                cropped = dataset.crop(resized)
                display_rgb = np.asarray(cropped)
            if display_rgb.shape[:2] != (336, 336):
                raise RuntimeError('Display image and attention grid dimensions differ')
            stem = f'{len(record):02d}_{image_id}_obj{object_id}'
            render(display_rgb, box, block_maps, blocks,
                   out / f'{stem}_attention.png', f'{category} | image {image_id}, object {object_id}')
            cls, obj = block_maps[a.head_block]
            head_plot(display_rgb, cls, obj, out / f'{stem}_heads_L{a.head_block}.png',
                      a.head_block, image_id, object_id)
            record.append({'image_id': image_id, 'object_id': object_id, 'category': category,
                           'visible_bbox_xyxy': list(map(float, box)),
                           'visibility_threshold': a.min_visibility,
                           'blocks': blocks, 'head_block': a.head_block,
                           'cls_patch_attention_mass': {f'L{b}': float(block_maps[b][0].mean(axis=0).sum())
                                                        for b in block_maps},
                           'object_patch_attention_mass': {f'L{b}': float(block_maps[b][1].mean(axis=0).sum())
                                                           for b in block_maps}})
            print(f'Processed {len(record)}/{a.max_images}: image={image_id} object={object_id} ({category})', flush=True)
    if not record:
        raise RuntimeError('No eligible visible object found')
    (out / 'attention_manifest.json').write_text(json.dumps({'checkpoint': a.checkpoint,
            'split': a.split, 'sampling': 'first eligible images; largest visible object',
            'attention': 'softmax(qkT*scale), timm-style qkv, full-key normalization, patch keys visualized',
            'objects': record}, indent=2), encoding='utf8')
    print(f'Wrote {2*len(record)} PNG and attention_manifest.json to {out}')


if __name__ == '__main__':
    main()
