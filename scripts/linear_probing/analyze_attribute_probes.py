#!/usr/bin/env python3
"""Concise PNG-only analysis for frozen DINOv2 GQA attribute linear probes.

Reads training results only; no checkpoints, image features, or GPU are needed.
Requires numpy and matplotlib.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = ('color', 'material', 'dimensions', 'action')
LAYERS = ('L0',) + tuple(f'L{i}' for i in range(1, 13)) + ('Final',)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_all(root):
    out = {}
    path = root / 'class_selection_audit.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    audit = json.loads(path.read_text(encoding='utf8'))
    for family in FAMILIES:
        classes = audit[family]['selected_classes']
        if len(classes) < 2 or len(classes) != len(set(classes)):
            raise ValueError(f'Invalid classes: {family}')
        out[family] = {'classes': classes, 'layers': {}}
        for layer in LAYERS:
            p = root / family / layer / 'metrics.json'
            if not p.is_file():
                raise FileNotFoundError(p)
            metric = json.loads(p.read_text(encoding='utf8'))
            if metric.get('layer') != layer:
                raise ValueError(f'Layer mismatch in {p}')
            for split in ('val', 'test'):
                sub = metric[split]
                if set(sub['per_class']) != set(classes):
                    raise ValueError(f'Class mismatch in {p}, {split}')
                cm = np.asarray(sub['confusion_matrix'], dtype=np.int64)
                n = len(classes)
                if cm.shape != (n, n) or np.any(cm < 0) or cm.sum() == 0:
                    raise ValueError(f'Invalid confusion matrix in {p}, {split}')
                supports = np.asarray([sub['per_class'][c]['support'] for c in classes])
                if not np.array_equal(cm.sum(axis=1), supports):
                    raise ValueError(f'Support mismatch in {p}, {split}')
                if not np.isclose(np.trace(cm) / cm.sum(), sub['accuracy'], atol=1e-8):
                    raise ValueError(f'Accuracy mismatch in {p}, {split}')
            out[family]['layers'][layer] = metric
        for split in ('val', 'test'):
            reference = [out[family]['layers']['L0'][split]['per_class'][c]['support'] for c in classes]
            for layer in LAYERS[1:]:
                current = [out[family]['layers'][layer][split]['per_class'][c]['support'] for c in classes]
                if current != reference:
                    raise ValueError(f'Support differs across layers: {family}/{split}/{layer}')
    return out


def global_plot(data, dest, best):
    xx = np.arange(len(LAYERS))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.3), sharey=True)
    for ax, split, title in zip(axes, ('val', 'test'), ('Validation', 'Test')):
        for family in FAMILIES:
            values = [data[family]['layers'][layer][split]['macro_f1'] for layer in LAYERS]
            (line,) = ax.plot(xx, values, label=family.title(), marker='o', ms=3.8, lw=1.9)
            if split == 'val':
                k = LAYERS.index(best[family])
                ax.scatter([k], [values[k]], s=82, facecolors='none', edgecolors=line.get_color(), linewidths=2, zorder=5)
        ax.set(xticks=xx, xticklabels=LAYERS, ylim=(0, 1), xlabel='DINOv2 representation', title=title)
        ax.grid(axis='y', alpha=.24, linestyle='--')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Macro-F1')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(FAMILIES), frameon=False)
    fig.suptitle('Attribute linear probing across DINOv2 layers', fontweight='bold')
    fig.subplots_adjust(bottom=.17, top=.86, wspace=.12)
    fig.savefig(dest / 'attribute_macro_f1_by_layer.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def combined_heatmap(data, dest):
    """One 2x3 figure with all five families and one shared F1 color scale."""
    fig, axes = plt.subplots(2, 3, figsize=(22, 12), constrained_layout=True)
    fig.suptitle('Attribute probing: per-class test F1 across DINOv2 layers', fontsize=17, fontweight='bold')
    im = None
    for ax, family in zip(axes.flat, FAMILIES):
        classes = data[family]['classes']
        z = np.asarray([
            [data[family]['layers'][layer]['test']['per_class'][cls]['f1'] for layer in LAYERS]
            for cls in classes
        ], dtype=float)
        im = ax.imshow(z, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        ax.set(xticks=np.arange(len(LAYERS)), xticklabels=LAYERS,
               yticks=np.arange(len(classes)), yticklabels=classes,
               xlabel='DINOv2 representation', ylabel='Attribute value',
               title=family.title())
        ax.tick_params(length=0, axis='x', labelrotation=45)
        plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    for ax in axes.flat[len(FAMILIES):]:
        ax.set_visible(False)    
    fig.colorbar(
        im,
        ax=axes.flat[:len(FAMILIES)].tolist(),
        location='right',
        fraction=.018,
        pad=.015,
        label='Test F1-score'
    )
    fig.savefig(dest / 'attribute_per_class_f1_test.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def combined_confusion(data, best, dest):
    """One 2x3 figure of validation-selected test confusion matrices."""
    fig, axes = plt.subplots(2, 3, figsize=(22, 15), constrained_layout=True)
    fig.suptitle('Attribute probing: test confusion matrices (row-normalized)', fontsize=17, fontweight='bold')
    im = None
    for ax, family in zip(axes.flat, FAMILIES):
        classes = data[family]['classes']
        layer = best[family]
        matrix = np.asarray(data[family]['layers'][layer]['test']['confusion_matrix'], dtype=float)
        denom = matrix.sum(axis=1, keepdims=True)
        norm = np.divide(matrix, denom, out=np.zeros_like(matrix), where=denom > 0)
        im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues', interpolation='nearest')
        ax.set(xticks=np.arange(len(classes)), xticklabels=classes,
               yticks=np.arange(len(classes)), yticklabels=classes,
               xlabel='Predicted value', ylabel='True value',
               title=f'{family.title()} — {layer}')
        plt.setp(ax.get_xticklabels(), rotation=55, ha='right', rotation_mode='anchor')
        ax.tick_params(length=0)
    for ax in axes.flat[len(FAMILIES):]:
        ax.set_visible(False)    
    fig.colorbar(
        im,
        ax=axes.flat[:len(FAMILIES)].tolist(),
        location='right',
        fraction=.018,
        pad=.015,
        label='Fraction within true class'
    )
    fig.savefig(dest / 'attribute_confusion_matrices_test.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    src = args.experiment_dir.expanduser().resolve()
    dst = args.output_dir.expanduser().resolve()
    if src == dst:
        parser.error('Output directory must differ from experiment directory')
    dataset = read_all(src)
    dst.mkdir(parents=True, exist_ok=True)
    best = {f: max(LAYERS, key=lambda l: dataset[f]['layers'][l]['val']['macro_f1']) for f in FAMILIES}
    summary, per_class = [], []
    for family in FAMILIES:
        for layer in LAYERS:
            item = dataset[family]['layers'][layer]
            row = {'family': family, 'layer': layer, 'best_epoch': item['best_epoch']}
            for split in ('val', 'test'):
                for key in ('accuracy', 'macro_f1', 'balanced_accuracy'):
                    row[f'{split}_{key}'] = item[split][key]
                for cls in dataset[family]['classes']:
                    per_class.append({'family': family, 'layer': layer, 'split': split,
                                      'value': cls, **item[split]['per_class'][cls]})
            summary.append(row)
    write_csv(dst / 'layer_metrics.csv', summary, list(summary[0]))
    write_csv(dst / 'per_class_metrics.csv', per_class,
              ['family', 'layer', 'split', 'value', 'precision', 'recall', 'f1', 'support'])
    global_plot(dataset, dst, best)
    combined_heatmap(dataset, dst)
    combined_confusion(dataset, best, dst)
    for family in FAMILIES:
        m = dataset[family]['layers'][best[family]]
        print(f'{family:11s} {len(dataset[family]["classes"]):2d} classes; '
              f'best val layer {best[family]:5s}; '
              f'val F1={m["val"]["macro_f1"]:.4f}; '
              f'test F1={m["test"]["macro_f1"]:.4f}')
    print(f'Written 3 PNG images and 2 CSV files to {dst}')


if __name__ == '__main__':
    main()
