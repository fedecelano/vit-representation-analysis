#!/usr/bin/env python3
"""Layer-wise linear probing of 14 GQA object macro-categories from regional features.

No SteerViT inference: uses existing region SafeTensors shards. Computes feature
normalization using training data only. Hyperparameters/early stopping use val;
test metrics are computed only for the selected best models.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

CATEGORIES = (
    'animal', 'body_part', 'building', 'building_part', 'container',
    'furniture', 'natural_element', 'person', 'sports_equipment',
    'urban_infrastructure', 'vegetation', 'vehicle', 'vehicle_part', 'wearable',
)
LAYERS = ('L0',) + tuple(f'L{i}' for i in range(1, 13)) + ('Final',)
N_CLASSES = len(CATEGORIES)


def atomic_json(path: Path, data):
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_split(root: Path, split: str):
    folder = root / split
    cfg = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
    if cfg.get('split') != split or cfg.get('layers') != list(LAYERS):
        raise ValueError(f'{split}: invalid layer order or split in run_config')
    if cfg.get('pooling') != 'patch_intersection_area_weighted_mean' or abs(float(cfg.get('visibility_threshold', -1)) - 0.5) > 1e-8:
        raise ValueError(f'{split}: unexpected pooling or visibility threshold')
    indices = sorted(folder.glob('shard_*.json'))
    if not indices:
        raise ValueError(f'{split}: no shards')
    feats, targets, keys = [], [], []
    cat_to_id = {name: i for i, name in enumerate(CATEGORIES)}
    seen = set()
    for i, path in enumerate(indices):
        if path.name != f'shard_{i:06d}.json':
            raise ValueError(f'{split}: non-contiguous shard numbering at {path.name}')
        info = json.loads(path.read_text(encoding='utf-8'))
        records = info['objects']
        tensor_path = folder / f'shard_{i:06d}.safetensors'
        if not tensor_path.is_file():
            raise FileNotFoundError(tensor_path)
        with safe_open(tensor_path, framework='pt', device='cpu') as file:
            tensor = file.get_tensor('object_features')
        if tensor.shape != (len(records), 14, 768) or not torch.isfinite(tensor).all().item():
            raise ValueError(f'{split}: invalid tensor in {tensor_path}')
        labels = []
        for rec in records:
            key = (str(rec['image_id']), str(rec['object_id']))
            if key in seen:
                raise ValueError(f'{split}: repeated object {key}')
            seen.add(key)
            label = rec['category']
            if label not in cat_to_id:
                raise ValueError(f'{split}: unknown category {label}')
            labels.append(cat_to_id[label])
            if float(rec['visible_fraction']) + 1e-8 < 0.5:
                raise ValueError(f'{split}: visibility below 0.5')
            keys.append(key)
        feats.append(tensor)
        targets.extend(labels)
    x = torch.cat(feats, dim=0).float()
    y = torch.tensor(targets, dtype=torch.long)
    if x.shape[0] != y.shape[0]:
        raise AssertionError('Features / labels misaligned')
    print(f'{split}: {len(y)} objects, {len(indices)} shards', flush=True)
    return x, y, keys


def metrics_from_logits(logits: torch.Tensor, target: torch.Tensor):
    pred = logits.argmax(dim=-1)
    conf = torch.bincount(target * N_CLASSES + pred, minlength=N_CLASSES*N_CLASSES).reshape(N_CLASSES, N_CLASSES)
    cm = conf.cpu().numpy().astype(np.int64)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2*precision*recall, precision+recall,
                   out=np.zeros_like(tp), where=(precision+recall) > 0)
    if np.any(support == 0):
        raise ValueError('A category has zero support; cannot evaluate all classes fairly')
    return {
        'accuracy': float(tp.sum()/cm.sum()),
        'macro_f1': float(f1.mean()),
        'balanced_accuracy': float(recall.mean()),
        'per_class': {
            name: {'precision': float(precision[k]), 'recall': float(recall[k]),
                   'f1': float(f1[k]), 'support': int(support[k])}
            for k, name in enumerate(CATEGORIES)
        },
        'confusion_matrix': cm.tolist(),
    }


def train_layer(layer_idx, layer_name, x_train, y_train, x_val, y_val, x_test, y_test, args, output_root):
    # Per-layer statistics, learned only from the training split.
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, unbiased=False).clamp_min(1e-6)
    train_x = ((x_train - mean) / std).to(args.device)
    val_x = ((x_val - mean) / std).to(args.device)
    test_x = ((x_test - mean) / std).to(args.device)
    train_y = y_train.to(args.device)
    val_y = y_val.to(args.device)
    test_y = y_test.to(args.device)

    torch.manual_seed(args.seed + layer_idx)
    model = torch.nn.Linear(768, N_CLASSES).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_score = -1.0
    best_state = None
    best_epoch = None
    best_val = None
    epochs_without_improvement = 0
    history = []
    generator = torch.Generator(device='cpu').manual_seed(args.seed + layer_idx)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(y_train), generator=generator)
        weighted_loss = 0.0
        for batch_ids in order.split(args.batch_size):
            batch_ids = batch_ids.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            output = model(train_x[batch_ids])
            loss = loss_fn(output, train_y[batch_ids])
            loss.backward()
            optimizer.step()
            weighted_loss += float(loss.item()) * len(batch_ids)
        model.eval()
        with torch.inference_mode():
            val_logits = model(val_x)
            val_loss = float(loss_fn(val_logits, val_y).item())
            val_results = metrics_from_logits(val_logits, val_y)
        history.append({'epoch': epoch, 'train_loss': weighted_loss/len(y_train),
                        'val_loss': val_loss, 'val_macro_f1': val_results['macro_f1'],
                        'val_balanced_accuracy': val_results['balanced_accuracy']})
        if val_results['macro_f1'] > best_score + args.min_delta:
            best_score = val_results['macro_f1']
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val = val_results
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_logits = model(test_x)
        test_results = metrics_from_logits(test_logits, test_y)
    layer_dir = output_root / layer_name
    layer_dir.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best_state, 'mean': mean.cpu(), 'std': std.cpu(),
                'categories': list(CATEGORIES), 'layer': layer_name,
                'best_epoch': best_epoch}, layer_dir / 'probe.pt')
    atomic_json(layer_dir / 'history.json', history)
    atomic_json(layer_dir / 'metrics.json', {'layer': layer_name, 'best_epoch': best_epoch,
                'val': best_val, 'test': test_results})
    print(f'{layer_name:>5}: epoch={best_epoch:3d}  val_macro_f1={best_score:.4f}  test_macro_f1={test_results["macro_f1"]:.4f}', flush=True)
    return {'layer': layer_name, 'best_epoch': best_epoch,
            'val_accuracy': best_val['accuracy'], 'val_macro_f1': best_val['macro_f1'],
            'val_balanced_accuracy': best_val['balanced_accuracy'],
            'test_accuracy': test_results['accuracy'], 'test_macro_f1': test_results['macro_f1'],
            'test_balanced_accuracy': test_results['balanced_accuracy']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--min-delta', type=float, default=1e-5)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.threads < 1 or args.lr <= 0 or args.weight_decay < 0:
        parser.error('Invalid optimization argument')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but not available')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    regions_dir = args.regions_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == regions_dir or regions_dir in output_dir.parents:
        raise ValueError('Output must be outside the input feature tree')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError('Output folder must be empty; select a new experiment directory')
    output_dir.mkdir(parents=True, exist_ok=True)
    data = {s: load_split(regions_dir, s) for s in ('train', 'val', 'test')}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if set(data[a][2]) & set(data[b][2]):
            raise ValueError(f'Overlapping objects across {a}, {b}')
    for split in ('train', 'val', 'test'):
        if len(set(data[split][1].tolist())) != N_CLASSES:
            raise ValueError(f'{split} missing categories')
    cfg = {'categories': list(CATEGORIES), 'layers': list(LAYERS),
           'train_objects': len(data['train'][1]), 'val_objects': len(data['val'][1]),
           'test_objects': len(data['test'][1]), 'seed': args.seed,
           'epochs': args.epochs, 'patience': args.patience, 'lr': args.lr,
           'weight_decay': args.weight_decay, 'batch_size': args.batch_size,
           'min_delta': args.min_delta, 'device': args.device,
           'normalization': 'per-layer train mean/std, feature-wise',
           'model': 'independent linear(768,14) with cross-entropy, no class weights',
           'selection': 'best val macro F1 per layer (first strictly improved epoch)',
           'test_use': 'evaluated after model selection, not for tuning',
           'region_source': str(regions_dir)}
    atomic_json(output_dir / 'run_config.json', cfg)
    results = []
    for i, name in enumerate(LAYERS):
        result = train_layer(i, name,
            data['train'][0][:, i], data['train'][1],
            data['val'][0][:, i], data['val'][1],
            data['test'][0][:, i], data['test'][1],
            args, output_dir)
        results.append(result)
        atomic_json(output_dir / 'summary.json', results)
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Completed: 14 independently trained object linear probes', flush=True)


if __name__ == '__main__':
    main()
