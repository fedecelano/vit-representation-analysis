#!/usr/bin/env python3
"""Generate essential PNG charts and CSV reports from saved object-probe metrics.

Requires: numpy, matplotlib. No dataset, model checkpoint, or GPU required.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LAYERS = ['L0'] + [f'L{i}' for i in range(1, 13)] + ['Final']
CATEGORIES = [
    'animal', 'body_part', 'building', 'building_part', 'container',
    'furniture', 'natural_element', 'person', 'sports_equipment',
    'urban_infrastructure', 'vegetation', 'vehicle', 'vehicle_part', 'wearable',
]


def save_csv(path, records, columns):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def load_metrics(root):
    output = {}
    for layer in LAYERS:
        path = root / layer / 'metrics.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}')
        item = json.loads(path.read_text(encoding='utf-8'))
        if item['layer'] != layer:
            raise ValueError(f'Unexpected layer in {path}')
        for split in ('val', 'test'):
            values = item[split]
            if set(values['per_class']) != set(CATEGORIES):
                raise ValueError(f'Unexpected categories in {path} ({split})')
            cm = np.asarray(values['confusion_matrix'], dtype=np.int64)
            if cm.shape != (14, 14) or np.any(cm < 0):
                raise ValueError(f'Invalid confusion matrix in {path} ({split})')
            supports = np.array([values['per_class'][c]['support'] for c in CATEGORIES])
            if not np.array_equal(cm.sum(axis=1), supports):
                raise ValueError(f'Confusion matrix/support mismatch in {path} ({split})')
            if not np.isclose(np.trace(cm) / cm.sum(), values['accuracy'], atol=1e-8):
                raise ValueError(f'Accuracy mismatch in {path} ({split})')
        output[layer] = item
    for split in ('val', 'test'):
        reference = [output['L0'][split]['per_class'][c]['support'] for c in CATEGORIES]
        for layer in LAYERS[1:]:
            if [output[layer][split]['per_class'][c]['support'] for c in CATEGORIES] != reference:
                raise ValueError(f'{split} category supports differ across layers')
    return output


def make_plot(metrics, out):
    xs = np.arange(len(LAYERS))
    fig, ax = plt.subplots(figsize=(11, 5))
    for split, label, marker in [('val', 'Validation', 'o'), ('test', 'Test', 's')]:
        ys = [metrics[l][split]['macro_f1'] for l in LAYERS]
        ax.plot(xs, ys, label=label, marker=marker, markersize=4)
    ax.set(xticks=xs, xticklabels=LAYERS, ylabel='Macro-F1', xlabel='Representation',
           title='Object linear probing across DINOv2 layers', ylim=(0, 1))
    ax.grid(axis='y', alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'macro_f1_by_layer.png', dpi=180)
    plt.close(fig)


def selected_categories_plot(metrics, out):
    """Validation and test F1 by layer, with a single legend for both panels."""
    selected = [
        ('vegetation', 'Vegetation'),
        ('vehicle_part', 'Vehicle part'),
        ('building', 'Building'),
        ('person', 'Person'),
        ('sports_equipment', 'Sports equipment'),
    ]
    xs = np.arange(len(LAYERS))
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), sharey=True)
    handles = []
    labels = []

    for ax, (split, split_title) in zip(axes, [('val', 'Validation'), ('test', 'Test')]):
        for category, label in selected:
            ys = [metrics[layer][split]['per_class'][category]['f1'] for layer in LAYERS]
            line, = ax.plot(xs, ys, marker='o', markersize=4.5, linewidth=2, label=label)
            if split == 'val':
                handles.append(line)
                labels.append(label)
        ax.set(
            xticks=xs, xticklabels=LAYERS, ylim=(0, 1),
            yticks=np.arange(0, 1.01, 0.25),
            xlabel='DINOv2 representation', title=split_title,
        )
        ax.grid(axis='y', linestyle='--', alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)

    axes[0].set_ylabel('F1-score')
    fig.suptitle('Object probing: per-category F1 across layers', fontsize=16)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.01),
               ncol=5, frameon=False)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.88, bottom=0.19, wspace=0.12)
    fig.savefig(out / 'selected_categories_f1_val_test.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def confusion_plot(metrics, out, layer, split):
    cm = np.asarray(metrics[layer][split]['confusion_matrix'], dtype=np.float64)
    normalized = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm),
                           where=cm.sum(axis=1, keepdims=True) > 0)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
    ax.set(xticks=np.arange(14), xticklabels=CATEGORIES,
           yticks=np.arange(14), yticklabels=CATEGORIES,
           xlabel='Predicted class', ylabel='True class',
           title=f'{layer} — {split} confusion matrix (row-normalized)')
    plt.setp(ax.get_xticklabels(), rotation=55, ha='right', rotation_mode='anchor')
    fig.colorbar(im, ax=ax, label='Fraction within true class')
    fig.tight_layout()
    fig.savefig(out / f'confusion_{layer}_{split}.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    args = p.parse_args()
    src = args.experiment_dir.expanduser().resolve()
    dst = args.output_dir.expanduser().resolve()
    if src == dst:
        p.error('Choose a separate analysis output folder')
    dst.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(src)
    summary = []
    rows = []
    for layer in LAYERS:
        item = metrics[layer]
        summary.append({'layer': layer, 'best_epoch': item['best_epoch'], **{
            f'{split}_{metric}': item[split][metric]
            for split in ('val', 'test')
            for metric in ('accuracy', 'macro_f1', 'balanced_accuracy')
        }})
        for split in ('val', 'test'):
            for category in CATEGORIES:
                rows.append({'layer': layer, 'split': split, 'category': category,
                             **item[split]['per_class'][category]})
    save_csv(dst / 'layer_metrics.csv', summary, list(summary[0]))
    save_csv(dst / 'per_class_metrics.csv', rows,
             ['layer', 'split', 'category', 'precision', 'recall', 'f1', 'support'])
    make_plot(metrics, dst)
    selected_categories_plot(metrics, dst)
    confusion_plot(metrics, dst, 'L11', 'test')
    best = max(LAYERS, key=lambda l: metrics[l]['val']['macro_f1'])
    print(f'Validation-selected best layer: {best}')
    print(f'Validation Macro-F1: {metrics[best]["val"]["macro_f1"]:.4f}')
    print(f'Test Macro-F1 (descriptive): {metrics[best]["test"]["macro_f1"]:.4f}')
    print(f'Created figures and CSV reports in {dst}')


if __name__ == '__main__':
    main()
