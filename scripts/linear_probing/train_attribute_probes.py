#!/usr/bin/env python3
"""Train independent linear probes for five GQA attribute families
across 14 DINOv2 levels.

Reads existing regional SafeTensors and original scene-graph attributes.
No DINOv2 forward pass or feature re-extraction is performed.
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

SPLITS = ('train', 'val', 'test')
FAMILIES = ('color', 'material', 'dimensions', 'shape', 'action')
LAYERS = ('L0',) + tuple(f'L{i}' for i in range(1, 13)) + ('Final',)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def make_vocabulary(mapping_path):
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    merge = mapping['merge']
    vocab = {}
    for raw, family in merge.items():
        if family in FAMILIES:
            vocab[raw.strip().lower()] = family
    return vocab


def read_records(regions, dataset, vocabulary):
    result = {}
    all_keys = set()
    for split in SPLITS:
        scenes = json.loads((dataset / 'annotations' / f'{split}_sceneGraphs.json').read_text(encoding='utf-8'))
        folder = regions / split
        cfg = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
        if cfg.get('layers') != list(LAYERS) or cfg.get('split') != split:
            raise ValueError(f'Unexpected regional feature config in {split}')
        indexes = sorted(folder.glob('shard_*.json'))
        if not indexes:
            raise ValueError(f'No region shards in {folder}')
        samples = []
        seen = set()
        for shard_no, index in enumerate(indexes):
            if index.name != f'shard_{shard_no:06d}.json':
                raise ValueError(f'Noncontiguous shard numbers in {folder}')
            info = json.loads(index.read_text(encoding='utf-8'))
            for row, rec in enumerate(info['objects']):
                key = (str(rec['image_id']), str(rec['object_id']))
                if key in seen or key in all_keys:
                    raise ValueError(f'Duplicate or overlapping object: {split}: {key}')
                seen.add(key)
                all_keys.add(key)
                obj = scenes[key[0]]['objects'][key[1]]
                if obj['name'] != rec['category']:
                    raise ValueError(f'Category mismatch: {split}: {key}')
                grouped = defaultdict(set)
                for original in obj.get('original_attributes', []):
                    label = str(original).strip().lower()
                    family = vocabulary.get(label)
                    if family:
                        grouped[family].add(label)
                samples.append({'shard': shard_no, 'row': row, 'key': key, 'attributes': dict(grouped)})
        result[split] = samples
        print(f'{split}: {len(samples)} regional objects, {len(indexes)} shards', flush=True)
    return result


def choose_classes(records, min_train, min_val):
    class_names = {}
    reports = {}
    for family in FAMILIES:
        counts = {}
        for split in SPLITS:
            cnt = Counter()
            multivalued = 0
            for item in records[split]:
                values = item['attributes'].get(family, set())
                if len(values) == 1:
                    cnt[next(iter(values))] += 1
                elif len(values) > 1:
                    multivalued += 1
            counts[split] = cnt
            reports[(family, split)] = {'multi_value_excluded': multivalued}
        # IMPORTANT: no test data are consulted to determine class eligibility.
        eligible = sorted(name for name, n in counts['train'].items()
                          if n >= min_train and counts['val'][name] >= min_val)
        if len(eligible) < 2:
            raise ValueError(f'{family}: only {len(eligible)} classes after train/val threshold')
        class_names[family] = eligible
        reports[(family, 'all')] = {'counts': {s: dict(counts[s]) for s in SPLITS},
                                    'selected_classes': eligible}
    return class_names, reports


def read_family_features(regions, records, classes, family):
    datasets = {}
    lookup = {label: i for i, label in enumerate(classes)}
    for split in SPLITS:
        wanted = defaultdict(list)
        for item in records[split]:
            values = item['attributes'].get(family, set())
            if len(values) != 1:
                continue
            label = next(iter(values))
            if label in lookup:
                wanted[item['shard']].append((item['row'], lookup[label], item['key']))
        x_parts, y_parts, keys = [], [], []
        for shard in sorted(wanted):
            selections = wanted[shard]
            with safe_open(regions / split / f'shard_{shard:06d}.safetensors', framework='pt', device='cpu') as reader:
                tensor = reader.get_tensor('object_features')
            if tensor.ndim != 3 or tensor.shape[1:] != (14, 768):
                raise ValueError(f'Invalid feature shape at {split} shard {shard}: {tuple(tensor.shape)}')
            ids = torch.tensor([row for row, _, _ in selections], dtype=torch.long)
            selected = tensor[ids].float()
            if not torch.isfinite(selected).all().item():
                raise ValueError('Nonfinite regional feature')
            x_parts.append(selected)
            y_parts.extend(label for _, label, _ in selections)
            keys.extend(key for _, _, key in selections)
        if not x_parts:
            raise ValueError(f'No examples for {family}/{split}')
        x = torch.cat(x_parts, dim=0)
        y = torch.tensor(y_parts, dtype=torch.long)
        present = set(y.tolist())
        if len(present) != len(classes):
            raise ValueError(f'{family}/{split}: selected classes absent: {[c for i,c in enumerate(classes) if i not in present]}')
        datasets[split] = (x, y)
        print(f'  {family}/{split}: {len(y)} labeled objects; class counts={dict(zip(classes, torch.bincount(y, minlength=len(classes)).tolist()))}', flush=True)
    return datasets


def measure(logits, y, classes):
    n = len(classes)
    pred = logits.argmax(-1)
    cm = torch.bincount(y * n + pred, minlength=n*n).reshape(n, n).cpu().numpy().astype(np.int64)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros(n), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(n), where=(precision+recall) > 0)
    return {'accuracy': float(tp.sum()/cm.sum()), 'macro_f1': float(f1.mean()),
            'balanced_accuracy': float(recall.mean()),
            'per_class': {name: {'precision': float(precision[i]), 'recall': float(recall[i]),
                                 'f1': float(f1[i]), 'support': int(support[i])}
                          for i, name in enumerate(classes)},
            'confusion_matrix': cm.tolist()}


def train_probe(x_data, classes, family, layer_idx, args, output):
    layer = LAYERS[layer_idx]
    xtr, ytr = x_data['train']; xva, yva = x_data['val']; xte, yte = x_data['test']
    mean = xtr[:, layer_idx].mean(0)
    std = xtr[:, layer_idx].std(0, unbiased=False).clamp_min(1e-6)
    train_x = ((xtr[:, layer_idx]-mean)/std).to(args.device)
    val_x = ((xva[:, layer_idx]-mean)/std).to(args.device)
    test_x = ((xte[:, layer_idx]-mean)/std).to(args.device)
    ty, vy, sy = (a.to(args.device) for a in (ytr, yva, yte))
    torch.manual_seed(args.seed + layer_idx)
    model = torch.nn.Linear(768, len(classes)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    best_f1, best_state, best_metrics, best_epoch = -1., None, None, None
    patience_counter = 0
    history = []
    gen = torch.Generator().manual_seed(args.seed + layer_idx)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(ty), generator=gen)
        loss_total = 0.
        for ids in permutation.split(args.batch_size):
            ids = ids.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(train_x[ids]), ty[ids])
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item()) * len(ids)
        model.eval()
        with torch.inference_mode():
            logits = model(val_x)
            val_loss = float(criterion(logits, vy).item())
            val_metrics = measure(logits, vy, classes)
        history.append({'epoch': epoch, 'train_loss': loss_total/len(ty),
                        'val_loss': val_loss, 'val_macro_f1': val_metrics['macro_f1']})
        if val_metrics['macro_f1'] > best_f1 + args.min_delta:
            best_f1 = val_metrics['macro_f1']
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_metrics = val_metrics
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_metrics = measure(model(test_x), sy, classes)
    target = output / family / layer
    target.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best_state, 'mean': mean.cpu(), 'std': std.cpu(),
                'categories': classes, 'layer': layer, 'family': family,
                'best_epoch': best_epoch}, target / 'probe.pt')
    save_json(target / 'history.json', history)
    save_json(target / 'metrics.json', {'family':family, 'layer': layer,
                                        'best_epoch': best_epoch, 'val': best_metrics, 'test':test_metrics})
    print(f'{family:>11} {layer:>5}: epoch={best_epoch:3d} val_macro_f1={best_f1:.4f} test_macro_f1={test_metrics["macro_f1"]:.4f}', flush=True)
    return {'family': family, 'layer': layer, 'best_epoch': best_epoch,
            'val_accuracy':best_metrics['accuracy'], 'val_macro_f1': best_metrics['macro_f1'],
            'val_balanced_accuracy':best_metrics['balanced_accuracy'],
            'test_accuracy':test_metrics['accuracy'], 'test_macro_f1': test_metrics['macro_f1'],
            'test_balanced_accuracy':test_metrics['balanced_accuracy']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regions-dir', type=Path, required=True)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--mapping-file', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--min-train', type=int, default=30)
    p.add_argument('--min-val', type=int, default=10)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.0001)
    p.add_argument('--min-delta', type=float, default=1e-5)
    args = p.parse_args()
    if min(args.threads, args.min_train, args.min_val, args.epochs, args.patience, args.batch_size) < 1 or args.lr <= 0 or args.weight_decay < 0:
        p.error('Invalid hyperparameters')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.regions_dir = args.regions_dir.expanduser().resolve()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.mapping_file = args.mapping_file.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Output directory must be empty')
    mapping = make_vocabulary(args.mapping_file)
    records = read_records(args.regions_dir, args.dataset_dir, mapping)
    classes_by_family, audit = choose_classes(records, args.min_train, args.min_val)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {'families': list(FAMILIES), 'layers': list(LAYERS), 'selected_classes': classes_by_family,
              'seed':args.seed, 'epochs':args.epochs, 'patience':args.patience,
              'batch_size':args.batch_size, 'lr':args.lr, 'weight_decay':args.weight_decay,
              'min_train':args.min_train, 'min_val':args.min_val,
              'class_selection': 'train/val counts of unambiguous single-valued labels only; test excluded',
              'original_label_mapping': str(args.mapping_file), 'unlabeled_policy': 'skip, not negative',
              'multi_value_policy': 'exclude from that family only',
              'normalization': 'featurewise mean/std on family-specific train only, per layer',
              'model': 'independent linear probe per family and layer, cross-entropy, unweighted',
              'regions_dir':str(args.regions_dir), 'dataset_dir':str(args.dataset_dir)}
    save_json(args.output_dir / 'run_config.json', config)
    save_json(args.output_dir / 'class_selection_audit.json',
              {family: {'counts': audit[(family, 'all')]['counts'],
                        'selected_classes':classes_by_family[family],
                        'multi_value_excluded': {s:audit[(family, s)]['multi_value_excluded'] for s in SPLITS}}
               for family in FAMILIES})
    outputs=[]
    for family in FAMILIES:
        dataset = read_family_features(args.regions_dir, records, classes_by_family[family], family)
        for layer_idx in range(len(LAYERS)):
            outputs.append(train_probe(dataset, classes_by_family[family], family, layer_idx, args, args.output_dir))
            save_json(args.output_dir / 'summary.json', outputs)
    with (args.output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    print(f'Completed: {len(outputs)} attribute probes across {len(FAMILIES)} families', flush=True)


if __name__ == '__main__':
    main()
