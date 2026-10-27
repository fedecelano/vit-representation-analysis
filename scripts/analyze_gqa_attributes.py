#!/usr/bin/env python3
"""Audit GQA original attribute values on objects retained by region pooling.

Uses scene graphs and regional shard indices only; no feature tensors or GPU needed.
Never treats missing attribute annotations as negative labels.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ('train', 'val', 'test')
FAMILIES = ('color', 'material', 'dimensions', 'shape', 'action')


# Explicit vocabulary reconstructed from the audited GQA attribute values.
# Review any newly encountered original values in attribute_audit.json before training.
# Use exact tokens (including multiword labels) rather than positional alignment.
VALUE_GROUPS = {
    'color': ('beige', 'black', 'blond', 'blue', 'brown', 'colorful', 'cream colored', 'dark brown', 'gold', 'gray', 'green', 'khaki', 'light blue', 'light brown', 'light colored', 'maroon', 'orange', 'pink', 'purple', 'red', 'silver', 'tan', 'white', 'yellow'),
    'material': ('brick', 'cardboard', 'ceramic', 'concrete', 'denim', 'glass', 'iron', 'leather', 'metal', 'paper', 'plastic', 'rubber', 'steel', 'stone', 'wood'),
    'dimensions': ('huge', 'large', 'little', 'long', 'short', 'skinny', 'small', 'tall', 'thick', 'thin', 'tiny', 'wide'),
    'shape': ('arched', 'bent', 'curved', 'flat', 'pointy', 'rectangular', 'round', 'square'),
    'action': ('driving', 'eating', 'flying', 'grazing', 'hanging', 'jumping', 'lying', 'parked', 'playing', 'riding', 'running', 'sitting', 'skateboarding', 'skiing', 'standing', 'surfing', 'talking', 'waiting', 'walking'),
}
VALUE_TO_FAMILY = {}
for _fam, _values in VALUE_GROUPS.items():
    for _value in _values:
        if _value in VALUE_TO_FAMILY:
            raise RuntimeError(f'Ambiguous mapped value: {_value}')
        VALUE_TO_FAMILY[_value] = _fam

def save_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze_split(dataset_dir: Path, regions_dir: Path, split: str):
    scene_path = dataset_dir / 'annotations' / f'{split}_sceneGraphs.json'
    scenes = json.loads(scene_path.read_text(encoding='utf-8'))
    indices = sorted((regions_dir / split).glob('shard_*.json'))
    if not indices:
        raise FileNotFoundError(f'No regional shard indices under {regions_dir / split}')

    counts = {f: Counter() for f in FAMILIES}
    family_object_counts = Counter()
    same_family_multivalues = Counter()
    same_family_samples = defaultdict(list)
    cross_family_distribution = Counter()
    original_name_examples = defaultdict(list)
    invalid = []
    unrecognized_values = Counter()
    taxonomy_mismatches = []
    mismatched_lengths = 0
    seen = set()
    total = 0
    no_attributes = 0
    for index_path in indices:
        idx = json.loads(index_path.read_text(encoding='utf-8'))
        for item in idx['objects']:
            image_id, object_id = str(item['image_id']), str(item['object_id'])
            key = (image_id, object_id)
            if key in seen:
                raise ValueError(f'Duplicate regional object: {split}, {key}')
            seen.add(key)
            try:
                obj = scenes[image_id]['objects'][object_id]
            except KeyError as e:
                raise ValueError(f'Missing object in scene graphs: {split}, {key}') from e
            if obj['name'] != item['category']:
                raise ValueError(f'Category mismatch: {split}, {key}')
            families = obj.get('attributes', [])
            originals = obj.get('original_attributes', [])
            if not isinstance(families, list) or not isinstance(originals, list):
                invalid.append({'image_id': image_id, 'object_id': object_id,
                                'reason': 'attributes_not_lists'})
                continue
            total += 1
            if len(families) != len(originals):
                mismatched_lengths += 1
            attr_by_family = defaultdict(set)
            for raw_value in originals:
                value = str(raw_value).strip().lower()
                family = VALUE_TO_FAMILY.get(value)
                if family is None:
                    unrecognized_values[value] += 1
                else:
                    attr_by_family[family].add(value)
            reconstructed = sorted(family for family, values in attr_by_family.items() for _ in values)
            stored = sorted(str(f) for f in families)
            region_stored = sorted(str(f) for f in item.get('attributes', []))
            # Compare labels as multisets. Differences are audited, not dropped.
            if reconstructed != stored or stored != region_stored:
                if len(taxonomy_mismatches) < 50:
                    taxonomy_mismatches.append({
                        'image_id': image_id, 'object_id': object_id,
                        'reconstructed': reconstructed, 'stored': stored,
                        'region_stored': region_stored,
                        'original_attributes': originals,
                    })
            cross_family_distribution[len(attr_by_family)] += 1
            if not attr_by_family:
                no_attributes += 1
            for family, values in attr_by_family.items():
                family_object_counts[family] += 1
                for value in values:
                    counts[family][value] += 1
                    if len(original_name_examples[(family,value)]) < 3:
                        original_name_examples[(family,value)].append(str(obj.get('original_name',obj.get('name',''))))
                if len(values) > 1:
                    same_family_multivalues[family] += 1
                    if len(same_family_samples[family]) < 8:
                        same_family_samples[family].append({'image_id': image_id, 'object_id': object_id, 'values': sorted(values), 'original_name': obj.get('original_name')})
    return {'objects_analyzed': total, 'objects_without_annotated_family': no_attributes,
            'family_object_counts': dict(family_object_counts),
            'objects_by_number_of_annotated_families': {str(k): v for k,v in sorted(cross_family_distribution.items())},
            'same_family_multi_value_objects': dict(same_family_multivalues),
            'same_family_examples': dict(same_family_samples),
            'counts': {family: dict(counts[family]) for family in FAMILIES},
            'invalid_metadata_count': len(invalid), 'invalid_metadata_examples': invalid[:20],
            'length_mismatch_objects': mismatched_lengths,
            'unrecognized_original_values': dict(unrecognized_values.most_common()),
            'taxonomy_mismatch_examples': taxonomy_mismatches,
            'taxonomy_mismatch_sample_count': len(taxonomy_mismatches),
            'original_name_examples': {f'{k[0]}::{k[1]}': v for k,v in original_name_examples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--regions-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--min-train', type=int, default=30, help='Exploratory class support threshold (not final selection)')
    parser.add_argument('--min-val', type=int, default=10)
    parser.add_argument('--min-test', type=int, default=10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_split = {}
    for split in SPLITS:
        print(f'Analyzing {split}...', flush=True)
        per_split[split] = analyze_split(args.dataset_dir, args.regions_dir, split)
        x = per_split[split]
        print(f'  objects={x["objects_analyzed"]}, annotated={x["objects_analyzed"]-x["objects_without_annotated_family"]}, length_mismatches={x["length_mismatch_objects"]}, unknown_value_types={len(x["unrecognized_original_values"])}, taxonomy_mismatch_examples={x["taxonomy_mismatch_sample_count"]}', flush=True)
    report = {'note': 'Original attribute values independently classified with an explicit vocabulary; audit unmatched values. Missing labels are unknown, not negative.',
              'exploratory_min_support': {'train': args.min_train, 'val':args.min_val, 'test':args.min_test},
              'splits': per_split}
    save_path = args.output_dir / 'attribute_audit.json'
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows, eligible = [], []
    for family in FAMILIES:
        values = sorted(set().union(*(per_split[s]['counts'][family].keys() for s in SPLITS)))
        for value in values:
            item = {'family': family, 'value':value, **{s: per_split[s]['counts'][family].get(value, 0) for s in SPLITS}}
            item['exploratory_eligible'] = int(item['train'] >= args.min_train and item['val'] >= args.min_val and item['test'] >= args.min_test)
            rows.append(item)
            if item['exploratory_eligible']:
                eligible.append(item)
    save_csv(args.output_dir / 'attribute_value_counts.csv', rows, ['family','value','train','val','test','exploratory_eligible'])
    overview=[]
    print('\nFamily summary (annotated objects / multi-value same-family objects):')
    for family in FAMILIES:
        item={'family':family}
        for split in SPLITS:
            x=per_split[split]
            item[f'{split}_objects']=x['family_object_counts'].get(family,0)
            item[f'{split}_multi_value']=x['same_family_multi_value_objects'].get(family,0)
        item['unique_values']=len({r['value'] for r in rows if r['family']==family})
        item['exploratory_eligible_values']=sum(r['family']==family for r in eligible)
        overview.append(item)
        print(f'{family:12s} ' + ' / '.join(f'{item[f"{s}_objects"]} ({item[f"{s}_multi_value"]} multi)' for s in SPLITS) + f' | values={item["unique_values"]}, candidate={item["exploratory_eligible_values"]}')
    save_csv(args.output_dir/'attribute_family_summary.csv', overview,
             ['family']+[v for split in SPLITS for v in (f'{split}_objects',f'{split}_multi_value')]+['unique_values','exploratory_eligible_values'])
    if any(per_split[s]['invalid_metadata_count'] or per_split[s]['taxonomy_mismatch_sample_count'] for s in SPLITS):
        print('\nWARNING: Some attributes do not match the reconstructed vocabulary. Inspect attribute_audit.json before training.')
    print(f'\nSaved {save_path} and two CSV files.')

if __name__ == '__main__':
    main()
