#!/usr/bin/env python3
"""Pool frozen DINOv2 patch features over the union enclosing two related GQA objects.

Input: existing dense image shards [I,14,577,768] and 50%-visible object index.
Output per split: relation_features [R,14,768] and ordered pair metadata.
No model forward pass; patch-area weighted pooling, CLS excluded.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from representation_analysis.extraction.region_pooling import pool_objects

LAYERS = ['L0'] + [f'L{i}' for i in range(1,13)] + ['Final']

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def write_json_atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def normalized_box(box):
    return [float(v) / 336.0 for v in box]

def pair_geometry(subject, obj):
    """Ordered (subject then object) box coordinates; useful for directional probes."""
    return normalized_box(subject) + normalized_box(obj)

def main(args):
    dataset = args.dataset_dir.expanduser().resolve()
    dense_dir = args.dense_dir.expanduser().resolve()
    region_dir = args.regions_dir.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    if out in (dense_dir,region_dir) or out.is_relative_to(dense_dir) or out.is_relative_to(region_dir):
        raise ValueError('Output directory must not overwrite inputs')
    graphs = json.loads((dataset/'annotations'/f'{args.split}_sceneGraphs.json').read_text(encoding='utf8'))
    dc = json.loads((dense_dir/'run_config.json').read_text(encoding='utf8'))
    rc = json.loads((region_dir/'run_config.json').read_text(encoding='utf8'))
    if dc['split'] != args.split or rc['split'] != args.split or dc['image_size'] != [336,336] or dc['patch_size'] != 14 or dc['layer_names'] != LAYERS or dc['num_tokens'] != 577 or dc['embedding_dim'] != 768 or rc.get('visibility_threshold') != args.min_visibility:
        raise ValueError('Incompatible dense/region configuration: check split, layers and geometry')
    dense_indices = sorted(dense_dir.glob('shard_*.json'))
    region_indices = sorted(region_dir.glob('shard_*.json'))
    if not dense_indices or len(dense_indices) != len(region_indices):
        raise ValueError('Dense and region shards absent or count mismatch')
    config = {'version': 1,'split':args.split, 'dataset_dir':str(dataset),'dense_dir':str(dense_dir),
              'regions_dir':str(region_dir),'min_visibility':args.min_visibility,
              'layers':LAYERS,'feature_name':'relation_features','dtype':'float16',
              'pooling':'area_weighted_patches_of_tight_enclosing_union_bbox',
              'direction_policy':'ordered subject/object IDs and boxes saved; feature itself symmetric',
              'relation_label_source':'scene_graph relations[].name',
              'class_selection':'none at extraction time; decide from train/val only'}
    out.mkdir(parents=True,exist_ok=True)
    config_file = out/'run_config.json'
    if config_file.exists():
        if json.loads(config_file.read_text(encoding='utf8')) != config: raise ValueError('Existing output config differs')
    elif any(out.iterdir()): raise ValueError('Output nonempty without config')
    else: write_json_atomic(config_file,config)
    totals = collections.Counter()
    label_counts = collections.Counter()
    for j,(di,ri) in enumerate(zip(dense_indices,region_indices)):
        name = f'shard_{j:06d}'
        if di.stem != name or ri.stem != name: raise ValueError(f'Noncontiguous shards {j}')
        dex = json.loads(di.read_text(encoding='utf8'))
        rex = json.loads(ri.read_text(encoding='utf8'))
        if dex['shard'] != rex['source_shard'] or rex['source_index_sha256'] != sha256(di):
            raise ValueError(f'Dense/region shard source mismatch {j}')
        data_file = dense_dir/dex['shard']
        dst = out/f'{name}.safetensors'
        index_file = out/f'{name}.json'
        if index_file.exists() and dst.exists():
            cached = json.loads(index_file.read_text(encoding='utf8'))
            if cached.get('source_index_sha256') != sha256(di) or cached.get('regional_index_sha256') != sha256(ri) or cached.get('sha256') != sha256(dst):
                raise ValueError(f'Invalid cached shard {j}')
            with safe_open(dst,framework='pt',device='cpu') as f:
                if tuple(f.get_slice('relation_features').get_shape()) != (len(cached['relations']),14,768):
                    raise ValueError(f'Cached feature shape mismatch {j}')
            totals['relations'] += len(cached['relations']); totals['reused_shards'] += 1
            label_counts.update(rec['relation'] for rec in cached['relations'])
            print(f'Reused {name}: {len(cached["relations"])} relations',flush=True)
            continue
        if index_file.exists() != dst.exists(): raise ValueError(f'Partial existing output {name}; inspect before retry')
        if not data_file.is_file() or sha256(data_file) != dex['sha256']:
            raise ValueError(f'Dense source missing or corrupted: {data_file}')
        with safe_open(data_file,framework='pt',device='cpu') as f:
            dense = f.get_tensor('visual_features')
        image_ids = list(map(str,dex['image_ids']))
        if tuple(dense.shape) != (len(image_ids),14,577,768): raise ValueError('Unexpected dense shape')
        by_image=collections.defaultdict(dict)
        for obj in rex['objects']:
            by_image[str(obj['image_id'])][str(obj['object_id'])] = obj
        features=[]; records=[]
        for i,image_id in enumerate(image_ids):
            if image_id not in graphs: raise ValueError(f'Missing graph image {image_id}')
            objects = graphs[image_id]['objects']; kept = by_image[image_id]
            boxes=[]; pairs=[]
            for subject_id in sorted(kept):
                sub = kept[subject_id]
                subbox = sub['visible_bbox_xyxy']
                for relation in objects[subject_id].get('relations',[]):
                    target_id = str(relation['object'])
                    if target_id not in kept or target_id == subject_id:
                        totals['filtered_pairs'] += 1
                        continue
                    target = kept[target_id]; targetbox=target['visible_bbox_xyxy']
                    union = [min(subbox[0],targetbox[0]),min(subbox[1],targetbox[1]),
                             max(subbox[2],targetbox[2]),max(subbox[3],targetbox[3])]
                    if union[2] <= union[0] or union[3] <= union[1]: raise ValueError('Empty union bbox')
                    label = str(relation['name']).strip()
                    boxes.append(union)
                    pairs.append({'image_id':image_id,'subject_id':subject_id,'object_id':target_id,
                                  'relation':label,'original_relation':relation.get('original_name',label),
                                  'subject_category':sub['category'],'object_category':target['category'],
                                  'subject_bbox_xyxy':subbox,'object_bbox_xyxy':targetbox,
                                  'union_bbox_xyxy':union,'ordered_boxes_normalized':pair_geometry(subbox,targetbox)})
            if boxes:
                pooled=pool_objects(dense[i],boxes)
                if not torch.isfinite(pooled).all():raise ValueError(f'Nonfinite features image {image_id}')
                features.append(pooled.to(torch.float16));records.extend(pairs)
        x = torch.cat(features,dim=0).contiguous() if features else torch.empty((0,14,768),dtype=torch.float16)
        temp=out/f'{name}.tmp.safetensors'
        try:
            save_file({'relation_features':x},str(temp));os.replace(temp,dst)
            write_json_atomic(index_file,{'source_shard':dex['shard'],'source_index_sha256':sha256(di),
                           'regional_index_sha256':sha256(ri),'sha256':sha256(dst),'relations':records})
        finally:
            temp.unlink(missing_ok=True)
        totals['relations'] += len(records);totals['new_shards'] += 1
        label_counts.update(rec['relation'] for rec in records)
        print(f'Committed {name}: {len(records)} relations',flush=True)
    totals['relation_labels'] = len(label_counts)
    print('Completed:',dict(totals),flush=True)
    print('Top relations:',label_counts.most_common(15),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--dense-dir',type=Path,required=True)
    p.add_argument('--regions-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--split',choices=['train','val','test'],required=True)
    p.add_argument('--min-visibility',type=float,default=0.5)
    args=p.parse_args()
    torch.set_num_threads(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    )
    main(args)

