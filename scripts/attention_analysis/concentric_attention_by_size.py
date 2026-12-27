#!/usr/bin/env python3
"""Resumable concentric-context attention analysis for frozen DINOv2 ViT-B/14.

Size-stratified analysis: visible bbox area defines small/medium/large.
Group-specific ring radii are integer patch units; no scene-graph context typing.
Region metrics are descriptive, not measures of semantic information or causality.
Run from the same environment/project root as the original attention analysis.
"""
from __future__ import annotations
import argparse
import collections
import csv
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLOCKS = tuple(range(1, 13))
IMAGE_SIZE, PATCH_SIZE, N_PATCHES, N_HEADS = 336, 14, 576, 12
PATCH_PIXELS = PATCH_SIZE ** 2
REGIONS = ('object', 'R1_immediate', 'R2_near', 'R3_extended', 'R4_far', 'local_R1_R2')
METRICS = ('absolute_mass', 'spatial_mass', 'spatial_enrichment', 'external_share', 'external_enrichment')
CACHE_VERSION = 2
SIZE_GROUPS = ('small', 'medium', 'large')
SIZE_RADII = {'small': (1, 2, 4), 'medium': (1, 3, 6), 'large': (2, 4, 8)}
SIZE_THRESHOLDS = (1000, 10000)
EPS = 1e-12


def load_eligible(root):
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
    if heads != N_HEADS or raw.shape[-1] % (3 * heads):
        raise RuntimeError('Unexpected QKV dimensions')
    dim = raw.shape[-1] // (3 * heads)
    qkv = raw.reshape(577, 3, heads, dim).permute(1, 2, 0, 3)
    q, k = qkv[0], qkv[1]
    for kind, name in (('q', 'q_norm'), ('k', 'k_norm')):
        norm = getattr(attn, name, None)
        if norm is not None and not isinstance(norm, torch.nn.Identity):
            parameter = next(norm.parameters(), None)
            if parameter is None:
                raise RuntimeError(f'Unsupported parameterless {name}')
            # Match the module parameter dtype; return float32 CPU for softmax.
            if kind == 'q':
                q = norm(q.to(device=parameter.device, dtype=parameter.dtype)).float().cpu()
            else:
                k = norm(k.to(device=parameter.device, dtype=parameter.dtype)).float().cpu()
    logits = (q[:, patch_indices + 1] @ k.transpose(-1, -2)) * float(getattr(attn, 'scale', dim ** -.5))
    return torch.softmax(logits, dim=-1)


def bbox_area(bbox):
    """Area in the transformed 336x336 image, clipped to visible extent."""
    b = np.asarray(bbox, dtype=np.float64)
    if b.shape != (4,) or not np.isfinite(b).all():
        raise ValueError(f'Invalid bbox: {bbox}')
    b = np.clip(b, 0, IMAGE_SIZE)
    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError(f'Empty visible bbox: {bbox}')
    return float((b[2]-b[0]) * (b[3]-b[1]))


def size_group(area):
    if not np.isfinite(area) or not 0 < area <= IMAGE_SIZE**2:
        raise ValueError(f'Invalid visible bbox area: {area}')
    return 'small' if area <= SIZE_THRESHOLDS[0] else ('medium' if area <= SIZE_THRESHOLDS[1] else 'large')


def ring_weights(bbox, overlap_fn, radii=(1, 3, 6)):
    """Return [6,576] fractional patch areas, including overlapping local aggregate.

    First five rows partition the entire image; row 5 = R1 + R2, not a sixth
    disjoint region. overlap_fn is the original project's pixel-area helper.
    """
    b = np.asarray(bbox, dtype=np.float64)
    if b.shape != (4,) or not np.isfinite(b).all():
        raise ValueError(f'Invalid bbox: {bbox}')
    b = np.clip(b, 0, IMAGE_SIZE)
    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError(f'Empty visible bbox: {bbox}')
    cumulative = []
    for r in (0, *radii):
        d = PATCH_SIZE * r
        expanded = np.clip(b + np.array([-d, -d, d, d]), 0, IMAGE_SIZE)
        v = np.asarray(overlap_fn(expanded.tolist()), dtype=np.float64).reshape(-1) / PATCH_PIXELS
        if v.shape != (N_PATCHES,) or not np.isfinite(v).all() or v.min() < -1e-6 or v.max() > 1+1e-6:
            raise ValueError('Invalid pixel-area overlap weights')
        expected = (expanded[2]-expanded[0]) * (expanded[3]-expanded[1])
        if not np.isclose(v.sum()*PATCH_PIXELS, expected, rtol=1e-5, atol=1e-3):
            raise ValueError('Overlap helper is not consistent with continuous pixel areas / xyxy coordinates')
        cumulative.append(v)
    cumulative.append(np.ones(N_PATCHES))
    a = np.diff(np.vstack([np.zeros(N_PATCHES), *cumulative]), axis=0)
    if a.min() < -1e-6 or not np.allclose(a.sum(0), 1, atol=1e-6):
        raise ValueError('Non-monotone or non-exhaustive region weights')
    a = np.clip(a, 0, 1)
    return np.vstack([a, a[1]+a[2]]).astype(np.float32)


def metrics_for_query(attention, source_weights, destinations):
    """Return [heads, regions, metrics] and [heads] CLS mass.

    Zero-area regions have mass=0 but enrichment=NaN. External metrics
    are undefined for the target region or when no external attention exists.
    """
    import torch
    w = source_weights.to(dtype=attention.dtype, device=attention.device)
    w = w / w.sum()
    pooled = torch.einsum('q,hqk->hk', w, attention).double()
    dest = destinations.to(dtype=pooled.dtype, device=pooled.device)
    cls = pooled[:, 0]
    spatial_total = pooled[:, 1:].sum(-1, keepdim=True)
    mass = pooled[:, 1:] @ dest.T
    area = dest.mean(-1)
    nan = torch.full_like(mass, float('nan'))
    sp = torch.where(spatial_total > EPS, mass / spatial_total.clamp_min(EPS), nan)
    enrich = torch.where(area > EPS, sp / area.clamp_min(EPS), nan)
    ext_mass = mass[:, 1:5].sum(-1, keepdim=True)
    ext_area = area[1:5].sum()
    share = torch.where(ext_mass > EPS, mass / ext_mass.clamp_min(EPS), nan)
    share[:, 0] = float('nan')
    ext_enrich = torch.where((area > EPS) & (ext_area > EPS), share * ext_area / area.clamp_min(EPS), nan)
    if not torch.allclose(mass[:, :5].sum(-1)+cls, torch.ones_like(cls), atol=2e-6, rtol=0):
        raise ValueError('Absolute attention does not sum to one')
    if not torch.allclose(mass[:, 5], mass[:, 1]+mass[:, 2], atol=2e-6, rtol=0):
        raise ValueError('Local aggregate inconsistent with constituent rings')
    return torch.stack([mass, sp, enrich, share, ext_enrich], dim=-1).cpu().numpy().astype(np.float32), cls.cpu().numpy().astype(np.float32)


def calculate_image(item, records, model, blocks, capture, device, radii_by_group):
    import torch
    from representation_analysis.extraction.region_pooling import patch_overlap_weights
    objects = []
    for oid, record in sorted(records.items()):
        bbox = record['visible_bbox_xyxy']
        group = size_group(bbox_area(bbox))
        regions = torch.from_numpy(ring_weights(bbox, patch_overlap_weights, radii_by_group[group]))
        selected = torch.nonzero(regions[0] > 0).flatten().long()
        if len(selected):
            objects.append((oid, str(record['category']), regions, selected, group))
    n = len(objects)
    vals = np.full((n, 12, N_HEADS, len(REGIONS), len(METRICS)), np.nan, dtype=np.float32)
    cls = np.zeros((n, 12, N_HEADS), dtype=np.float32)
    areas = np.stack([r.mean(-1).numpy() for _, _, r, _, _ in objects]) if n else np.empty((0,len(REGIONS)), np.float32)
    if n:
        needed = torch.unique(torch.cat([s for _, _, _, s, _ in objects])).long()
        local = [torch.searchsorted(needed, s) for _, _, _, s, _ in objects]
        capture.qkvs.clear()
        _ = model(item['image'].unsqueeze(0).to(device), texts=None)
        if set(capture.qkvs) != set(BLOCKS):
            raise RuntimeError(f'Incomplete QKV capture: {sorted(capture.qkvs)}')
        for block in BLOCKS:
            attention = attention_for_queries(capture.qkvs.pop(block), blocks[block-1], needed)
            for i, (_, _, dest, selected, _) in enumerate(objects):
                vals[i, block-1], cls[i, block-1] = metrics_for_query(attention[:, local[i]], dest[0, selected], dest)
    return vals, cls, areas, [o[0] for o in objects], [o[1] for o in objects], [o[4] for o in objects]


def checkpoint_path(cache, image_id):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', image_id):
        raise ValueError(f'Unsafe image id: {image_id}')
    return cache / f'{image_id}.npz'


def save_image(path, vals, cls, areas, ids, categories, size_groups):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, values=vals, cls_mass=cls, areas=areas,
                            object_ids=np.asarray(ids, dtype=str), categories=np.asarray(categories, dtype=str),
                            size_groups=np.asarray(size_groups, dtype=str), cache_version=np.int32(CACHE_VERSION))
    os.replace(tmp, path)


def read_image(path):
    with np.load(path, allow_pickle=False) as z:
        if int(z['cache_version']) != CACHE_VERSION:
            raise ValueError(f'Incompatible cache: {path}')
        v, c, a, ids, cats, groups = (z[k] for k in ('values','cls_mass','areas','object_ids','categories','size_groups'))
    n = len(ids)
    if v.shape != (n,12,12,len(REGIONS),len(METRICS)) or c.shape != (n,12,12) or a.shape != (n,len(REGIONS)) or len(cats) != n:
        raise ValueError(f'Invalid cache shape: {path}')
    if groups.shape != (n,) or not np.isin(groups, SIZE_GROUPS).all():
        raise ValueError(f'Invalid size groups: {path}')
    expected_groups = np.array([size_group(float(x)*IMAGE_SIZE**2) for x in a[:,0]])
    # Stored group is computed from full-precision bbox; float32 area fractions
    # may round at thresholds, so check only away from a small boundary tolerance.
    far_from_boundary = np.all(np.abs(a[:,0,None].astype(np.float64)*IMAGE_SIZE**2 - np.asarray(SIZE_THRESHOLDS)) > 0.02, axis=1)
    if np.any((expected_groups != groups) & far_from_boundary):
        raise ValueError(f'Cached group inconsistent with area: {path}')
    return v, c, a, groups


def nanmean(x, axis):
    good = np.isfinite(x)
    count = good.sum(axis=axis)
    total = np.where(good, x, 0).sum(axis=axis, dtype=np.float64)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=np.float64), where=count>0)


def bootstrap_ci(data, iterations, rng):
    data = np.asarray(data, dtype=np.float64)
    data = data[np.isfinite(data)]
    n = len(data)
    if n < 2 or iterations <= 0:
        return np.nan, np.nan
    samples = []
    for start in range(0, iterations, 128):
        k = min(128, iterations-start)
        samples.append(data[rng.integers(0, n, size=(k,n))].mean(1))
    return tuple(np.percentile(np.concatenate(samples), [2.5,97.5]))


def write_csv(path, fields, rows):
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    os.replace(temp, path)


def summarize_group(cache, output, iterations, seed, radii, group):
    paths = sorted(cache.glob('*.npz'))
    if not paths:
        raise RuntimeError('No image checkpoints')
    by_image, cls_images, area_images = [], [], []
    records = np.zeros((12,12,len(REGIONS),len(METRICS)), dtype=np.int64)
    allhead_records = np.zeros((12,len(REGIONS),len(METRICS)), dtype=np.int64)
    n_objects = 0
    nonempty_records = np.zeros(len(REGIONS), dtype=np.int64)
    nonempty_images = np.zeros(len(REGIONS), dtype=np.int64)
    for path in paths:
        v,c,a,g = read_image(path)
        keep = g == group
        v,c,a = v[keep],c[keep],a[keep]
        if not len(v):
            continue
        n_objects += len(v)
        nonempty_records += (a > EPS).sum(0)
        nonempty_images += (a > EPS).any(0)
        by_image.append(nanmean(v,0)); cls_images.append(c.mean(0, dtype=np.float64)); area_images.append(a.mean(0,dtype=np.float64))
        records += np.isfinite(v).sum(0)
        allhead_records += np.isfinite(v).any(axis=2).sum(0)
    if not by_image:
        print(f'{group}: no eligible objects; skipping plots and summaries.', flush=True)
        return dict(size_group=group, num_images=0, num_objects=0, radii_patches=' '.join(map(str,radii)))
    output.mkdir(parents=True, exist_ok=True)
    data = np.stack(by_image)  # images, block, head, region, metric
    cls = np.stack(cls_images)
    area = np.stack(area_images)
    heads = nanmean(data,2)
    rng = np.random.default_rng(seed)
    rows, contrast = [], []
    curves = np.full((12,len(REGIONS),len(METRICS)),np.nan)
    lo = curves.copy(); hi = curves.copy()
    for b in range(12):
        for h in range(13):
            for r, region in enumerate(REGIONS):
                for m, metric in enumerate(METRICS):
                    values = heads[:,b,r,m] if h==0 else data[:,b,h-1,r,m]
                    support = int(np.isfinite(values).sum())
                    mean = float(nanmean(values,0))
                    low,high = bootstrap_ci(values,iterations,rng) if h==0 else (np.nan,np.nan)
                    if h==0:
                        curves[b,r,m],lo[b,r,m],hi[b,r,m] = mean,low,high
                    rows.append(dict(region=region,block=b+1,head='all' if h==0 else h,metric=metric,
                        mean=mean,ci_low=low,ci_high=high,num_images=support,
                        num_records=int(allhead_records[b,r,m] if h==0 else records[b,h-1,r,m])))
            values = cls[:,b].mean(1) if h==0 else cls[:,b,h-1]
            low,high = bootstrap_ci(values,iterations,rng) if h==0 else (np.nan,np.nan)
            rows.append(dict(region='CLS',block=b+1,head='all' if h==0 else h,metric='absolute_mass',mean=float(values.mean()),ci_low=low,ci_high=high,num_images=len(values),num_records=n_objects))
    # Paired image-level differences (same images at both depths).
    for r, region in enumerate(REGIONS):
        for m, metric in enumerate(METRICS):
            delta = heads[:,11,r,m]-heads[:,5,r,m]
            low,high = bootstrap_ci(delta,iterations,rng)
            contrast.append(dict(region=region,metric=metric,contrast='B12-B6',mean_delta=float(nanmean(delta,0)),ci_low=low,ci_high=high,num_images=int(np.isfinite(delta).sum())))
    delta = cls[:,11].mean(1)-cls[:,5].mean(1)
    low,high = bootstrap_ci(delta,iterations,rng)
    contrast.append(dict(region='CLS',metric='absolute_mass',contrast='B12-B6',mean_delta=float(delta.mean()),ci_low=low,ci_high=high,num_images=len(delta)))
    write_csv(output/'context_attention_summary.csv',list(rows[0]),rows)
    write_csv(output/'context_attention_contrasts.csv',list(contrast[0]),contrast)
    support_rows = [dict(region=r,mean_area_fraction=float(area[:,i].mean()),num_images=len(area),num_objects=n_objects, num_nonempty_images=int(nonempty_images[i]), num_nonempty_objects=int(nonempty_records[i])) for i,r in enumerate(REGIONS)]
    write_csv(output/'context_region_areas.csv',list(support_rows[0]),support_rows)
    make_plots(output, curves,lo,hi,cls.mean(axis=(0,2)),radii,group,len(by_image),n_objects)
    print(f'{group}: analyzed {len(by_image)} images / {n_objects} objects ({len(paths)} cached images).',flush=True)
    return dict(size_group=group, num_images=len(by_image), num_objects=n_objects, radii_patches=' '.join(map(str,radii)))


def summarize(cache, output, iterations, seed, radii_by_group):
    supports = [summarize_group(cache, output/group, iterations, seed, radii_by_group[group], group) for group in SIZE_GROUPS]
    write_csv(output/'size_group_support.csv', list(supports[0]), supports)


def make_plots(output, curves, lo, hi, cls, radii, group, n_images, n_objects):
    heading = f'{group.upper()} objects | {n_images} images, {n_objects} objects'
    x = np.arange(1,13)
    r1,r2,r3 = radii
    labels = ['Object', f'R1: 0–{r1}', f'R2: {r1}–{r2}', f'R3: {r2}–{r3}', f'R4: >{r3}', f'Local: 0–{r2}']
    fig,ax = plt.subplots(figsize=(10,5))
    ax.stackplot(x, np.vstack([cls,curves[:,:5,0].T]), labels=['CLS']+labels[:5],alpha=.85)
    ax.set(xlabel='Transformer block',ylabel='Absolute attention mass',xticks=x,ylim=(0,1),title='Attention redistribution (distance from target box, in patch units)')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1)); fig.suptitle(heading); fig.tight_layout(); fig.savefig(output/'01_attention_redistribution.png',dpi=180); plt.close(fig)
    def draw(ax,m,indices,title,baseline=False,unit_interval=False):
        for r in indices:
            line,=ax.plot(x,curves[:,r,m],'-o',ms=3,label=labels[r],lw=1.6)
            ax.fill_between(x,lo[:,r,m],hi[:,r,m],color=line.get_color(),alpha=.12)
        if baseline: ax.axhline(1,color='gray',ls='--',lw=1,label='Uniform reference')
        if unit_interval: ax.set_ylim(0,1)
        ax.set(xlabel='Transformer block',xticks=x,title=title); ax.grid(axis='y',alpha=.2); ax.legend(fontsize=8)
    fig,ax=plt.subplots(figsize=(10,5)); draw(ax,2,range(5),'Spatial area-normalized enrichment',True)
    ax.set_ylabel('Enrichment');fig.suptitle(heading);fig.tight_layout();fig.savefig(output/'02_spatial_enrichment.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5)); draw(axes[0],3,range(1,6),'Share of outside-object attention',unit_interval=True); draw(axes[1],4,range(1,6),'External area-normalized enrichment',True)
    axes[0].set_ylabel('External attention share');axes[1].set_ylabel('External enrichment');fig.suptitle(heading);fig.tight_layout();fig.savefig(output/'03_external_context.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',required=True,type=Path); p.add_argument('--regions-dir',required=True,type=Path); p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--checkpoint',default='steervit_dinov2_base.pth');p.add_argument('--split',choices=('train','val','test'),default='test');p.add_argument('--device',default='cuda:0');p.add_argument('--max-images',type=int,default=0)
    for group in SIZE_GROUPS:
        p.add_argument(f'--{group}-radii',type=int,nargs=3,default=SIZE_RADII[group],metavar=('R1','R2','R3'),help=f'Cumulative patch expansions for {group} objects')
    p.add_argument('--fixed-radii',type=int,nargs=3,metavar=('R1','R2','R3'),help='Optional control: use identical radii for all size groups')
    p.add_argument('--bootstrap',type=int,default=500);p.add_argument('--seed',type=int,default=42);p.add_argument('--aggregate-only',action='store_true')
    args=p.parse_args()
    radii_by_group = {g: tuple(args.fixed_radii or getattr(args, f'{g}_radii')) for g in SIZE_GROUPS}
    if any(not 0<r[0]<r[1]<r[2] for r in radii_by_group.values()) or args.max_images<0 or args.bootstrap<0:
        p.error('radii must be strictly increasing positive integers; max-images/bootstrap >=0')
    output=args.output_dir.expanduser().resolve();cache=output/'cache';cache.mkdir(parents=True,exist_ok=True)
    config=dict(cache_version=CACHE_VERSION,split=args.split,checkpoint=args.checkpoint,dataset_dir=str(args.dataset_dir.expanduser().resolve()),regions_dir=str(args.regions_dir.expanduser().resolve()),image_size=IMAGE_SIZE,patch_size=PATCH_SIZE,radii_by_group={g:list(r) for g,r in radii_by_group.items()},size_thresholds_px2=list(SIZE_THRESHOLDS),size_basis='clipped visible_bbox_xyxy in transformed image',max_images=args.max_images,regions=list(REGIONS),metrics=list(METRICS),aggregation='object then image, equal image weight; heads mean; finite support per metric')
    cfg=cache/'config.json'
    if cfg.exists():
        if json.loads(cfg.read_text(encoding='utf-8'))!=config: raise ValueError(f'Incompatible settings at {cfg}; use a new output directory')
    elif args.aggregate_only:
        raise FileNotFoundError(f'No existing configuration at {cfg}')
    else:
        cfg.write_text(json.dumps(config,indent=2),encoding='utf-8')
    if not args.aggregate_only:
        import torch
        from steervit import SteerViT
        from representation_analysis.data.gqa_dataset import GQAImageDataset
        eligible=load_eligible(args.regions_dir)
        model=SteerViT.from_pretrained(args.checkpoint,device=args.device)
        model.eval().requires_grad_(False)
        if tuple(model.image_size)!=(336,336) or model.patch_size!=14 or model.num_img_tokens!=577:
            raise RuntimeError('Expected DINOv2 ViT-B/14 at 336 resolution, without registers')
        dataset=GQAImageDataset(args.dataset_dir,args.split,model.get_transforms());blocks=inspect_blocks(model.vision_model.trunk)
        processed=0; selected_paths=set()
        with Capture(blocks) as capture,torch.inference_mode():
            for item in dataset:
                image_id=str(item['image_id'])
                if image_id not in eligible: continue
                path=checkpoint_path(cache,image_id)
                if path in selected_paths: raise ValueError(f'Duplicate dataset image {image_id}')
                selected_paths.add(path)
                if path.exists(): read_image(path)
                else:
                    result=calculate_image(item,eligible[image_id],model,blocks,capture,args.device,radii_by_group)
                    save_image(path,*result)
                    print(f'Image {processed+1}: {image_id} | objects={len(result[3])}',flush=True)
                processed+=1
                if args.max_images and processed>=args.max_images: break
        if set(cache.glob('*.npz'))-selected_paths:
            raise RuntimeError('Cache contains images outside this run selection; use a fresh output directory')
        print(f'Processed or reused {processed} eligible images.',flush=True)
    summarize(cache,output,args.bootstrap,args.seed,radii_by_group)


if __name__=='__main__': main()
