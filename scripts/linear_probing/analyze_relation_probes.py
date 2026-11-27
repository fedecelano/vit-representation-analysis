#!/usr/bin/env python3
"""Compare all four GQA relation linear-probe variants from saved metrics.json files.

Uses validation macro-F1 only to choose a checkpoint/layer for each variant.
Produces PNG graphics and CSV summaries; no model training or GPU required.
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
CLASSES = ['behind', 'in', 'in front of', 'near', 'on', 'to the left of', 'to the right of']
VARIANTS = [('union','Union-only','main'),('union_geometry','Union + Geometry','main'),
            ('subject_object_union','Subject + Object + Union','extra'),('geometry_only','Geometry-only','extra')]
COLORS = {'union':'#4C78A8','union_geometry':'#F58518','subject_object_union':'#54A24B','geometry_only':'#B279A2'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-dir',required=True,type=Path,help='Previous union and union_geometry experiment folder')
    p.add_argument('--extra-dir',required=True,type=Path,help='Geometry-only and subject_object_union experiment folder')
    p.add_argument('--output-dir',required=True,type=Path)
    args=p.parse_args()
    roots={'main':args.experiment_dir.expanduser(),'extra':args.extra_dir.expanduser()}
    out=args.output_dir.expanduser();out.mkdir(parents=True,exist_ok=True)
    all_results={};selected={};layers_rows=[]
    for variant, display, group in VARIANTS:
        results={}
        for layer in (['Geometry'] if variant=='geometry_only' else LAYERS):
            fp=roots[group]/variant/layer/'metrics.json'
            if not fp.exists():raise FileNotFoundError(f'Missing {fp}')
            m=json.loads(fp.read_text(encoding='utf-8'))
            for split in ['val','test']:
                if split not in m or not all(x in m[split] for x in ['macro_f1','accuracy','balanced_accuracy','per_class','confusion_matrix']):
                    raise ValueError(f'Incomplete metrics at {fp}: {split}')
                matrix=np.asarray(m[split]['confusion_matrix'])
                if matrix.shape!=(7,7):raise ValueError(f'Wrong confusion matrix at {fp}')
                for c in CLASSES:
                    if c not in m[split]['per_class']:raise ValueError(f'Missing per-class {c} in {fp}')
            results[layer]=m
            layers_rows.append({'variant':variant,'layer':layer,'best_epoch':m.get('best_epoch',''),
                **{f'{s}_{k}':m[s][k] for s in ('val','test') for k in ('accuracy','macro_f1','balanced_accuracy')}})
        best=max(results, key=lambda layer:(results[layer]['val']['macro_f1'], -(['Geometry']+LAYERS).index(layer)))
        selected[variant]={'name':display,'layer':best, 'metrics':results[best]}
        all_results[variant]=results
        print(f'{display:27s}  {best:>8s}  val F1={results[best]["val"]["macro_f1"]:.4f}  test F1={results[best]["test"]["macro_f1"]:.4f}')

    with (out/'all_layer_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(layers_rows[0]));writer.writeheader();writer.writerows(layers_rows)
    comparison=[];class_rows=[]
    for variant,name,_ in VARIANTS:
        chosen=selected[variant];m=chosen['metrics']
        comparison.append({'variant':variant,'label':name,'selected_layer':chosen['layer'],'best_epoch':m.get('best_epoch',''),
            **{f'{s}_{k}':m[s][k] for s in ('val','test') for k in ('accuracy','macro_f1','balanced_accuracy')}})
        for cls in CLASSES:
            class_rows.append({'variant':variant,'selected_layer':chosen['layer'],'class':cls,
                **{f'{s}_{k}':m[s]['per_class'][cls][k] for s in ('val','test') for k in ('precision','recall','f1','support')}})
    for file,rows in [('best_variant_comparison.csv',comparison),('selected_per_class_metrics.csv',class_rows)]:
        with (out/file).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    # 1: layer-wise trends; geometry baseline shown as dashed horizontal line.
    fig,axes=plt.subplots(1,2,figsize=(15,5.5),sharey=True,layout='constrained')
    for ax,split in zip(axes,['val','test']):
        for variant,name,_ in VARIANTS:
            if variant=='geometry_only':
                y=selected[variant]['metrics'][split]['macro_f1']
                ax.axhline(y,color=COLORS[variant],linestyle='--',linewidth=2,label=f'{name} (constant)')
                continue
            ys=[all_results[variant][layer][split]['macro_f1'] for layer in LAYERS]
            ax.plot(range(len(LAYERS)),ys,label=name,linewidth=2,marker='o',markersize=3,color=COLORS[variant])
            if split=='val':
                best=selected[variant]['layer'];i=LAYERS.index(best)
                ax.scatter(i,ys[i],s=85,facecolors='none',edgecolors=COLORS[variant],linewidths=2,zorder=5)
        ax.set_xticks(range(len(LAYERS)),LAYERS,rotation=45)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Macro-F1');ax.set_title('Validation' if split=='val' else 'Test')
        ax.grid(axis='y',alpha=.25)
    axes[0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Relation probing: macro-F1 across frozen DINOv2 layers')
    fig.savefig(out/'relation_macro_f1_by_layer.png',dpi=180,bbox_inches='tight');plt.close(fig)

    # 2: validation-selected checkpoints, correct validation/test side by side.
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    names=[selected[v]['name'] for v,_,_ in VARIANTS]
    pos=np.arange(len(VARIANTS))
    for ax,metric,title in zip(axes,['macro_f1','balanced_accuracy'],['Macro-F1','Balanced accuracy']):
        w=.37
        for offs,sp in [(-w/2,'val'),(w/2,'test')]:
            vals=[selected[v]['metrics'][sp][metric] for v,_,_ in VARIANTS]
            rects=ax.bar(pos+offs,vals,w,label='Validation' if sp=='val' else 'Test',alpha=.84)
            for rect,val in zip(rects,vals):ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+.012,f'{val:.3f}',ha='center',fontsize=8)
        ax.set_xticks(pos,[n.replace(' + ',' +\n') for n in names],fontsize=8)
        ax.set_ylim(0,max(0.55,max(selected[v]['metrics'][s][metric] for v,_,_ in VARIANTS for s in ['val','test'])+.11))
        ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0].legend()
    fig.suptitle('Validation-selected models; geometry-only is layer-independent')
    fig.savefig(out/'relation_selected_models_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)

    # 3: test per-class F1 of validation-selected models.
    matrix=np.asarray([[selected[v]['metrics']['test']['per_class'][cls]['f1'] for cls in CLASSES]
                      for v,_,_ in VARIANTS])
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='viridis')
    ax.set_xticks(range(len(CLASSES)),CLASSES,rotation=35,ha='right')
    ax.set_yticks(range(len(names)),names)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<.45 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,label='Test F1')
    ax.set_title('Per-relation F1 on test (validation-selected checkpoints)')
    fig.savefig(out/'relation_per_class_f1_test.png',dpi=180,bbox_inches='tight');plt.close(fig)

    # 4: row-normalized test confusions for validation-selected checkpoints.
    fig,axes=plt.subplots(2,2,figsize=(16,12),layout='constrained')
    names_short=['Behind','In','In front','Near','On','Left of','Right of']
    for ax,(variant,_,_) in zip(axes.flat,VARIANTS):
        raw=np.asarray(selected[variant]['metrics']['test']['confusion_matrix'],dtype=float)
        cm=np.divide(raw,raw.sum(axis=1,keepdims=True),out=np.zeros_like(raw),where=raw.sum(axis=1,keepdims=True)>0)
        im=ax.imshow(cm,vmin=0,vmax=1,cmap='Blues')
        ax.set_title(f'{selected[variant]["name"]} — {selected[variant]["layer"]}')
        ax.set_xticks(range(7),names_short,rotation=40,ha='right',fontsize=8)
        ax.set_yticks(range(7),names_short,fontsize=8)
        ax.set_xlabel('Predicted');ax.set_ylabel('True')
    fig.colorbar(im,ax=list(axes.flat),shrink=.7,label='Row-normalized fraction')
    fig.suptitle('Confusion matrices on test (validation-selected checkpoints)')
    fig.savefig(out/'relation_confusion_matrices_test.png',dpi=180,bbox_inches='tight');plt.close(fig)
    # 5: ordered visual representations, class-wise F1 across layers (validation + test).
    variant = 'subject_object_union'
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
    cmap = plt.get_cmap('tab10')
    xx = np.arange(len(LAYERS))
    for ax, split, title in zip(axes, ('val', 'test'), ('Validation', 'Test')):
        for idx, cls in enumerate(CLASSES):
            values = [all_results[variant][layer][split]['per_class'][cls]['f1']
                      for layer in LAYERS]
            ax.plot(xx, values, color=cmap(idx), marker='o', markersize=3,
                    linewidth=1.8, label=cls)
        ax.set_xticks(xx, LAYERS, rotation=45)
        ax.set_ylim(0, 1)
        ax.set_xlabel('DINOv2 representation')
        ax.set_title(title)
        ax.grid(axis='y', linestyle='--', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Per-class F1-score')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.suptitle('Subject + Object + Union: per-relation F1 across layers')
    fig.subplots_adjust(bottom=.26, top=.87, wspace=.12)
    fig.savefig(out/'relation_ordered_per_class_f1_val_test.png', dpi=200,
                bbox_inches='tight')
    plt.close(fig)

    # 6: layer-wise F1 heatmaps for the three representation-dependent variants.
    visual_variants = ('union', 'union_geometry', 'subject_object_union')
    fig, axes = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True)
    for ax, variant in zip(axes, visual_variants):
        values = np.asarray([
            [all_results[variant][layer]['test']['per_class'][cls]['f1']
             for layer in LAYERS]
            for cls in CLASSES
        ], dtype=float)
        im = ax.imshow(values, cmap='viridis', vmin=0, vmax=1, aspect='auto')
        ax.set_yticks(np.arange(len(CLASSES)), CLASSES)
        ax.set_ylabel('True relation')
        ax.set_title(selected[variant]['name'])
        ax.tick_params(length=0)
    axes[-1].set_xticks(np.arange(len(LAYERS)), LAYERS)
    axes[-1].set_xlabel('DINOv2 representation')
    fig.colorbar(im, ax=list(axes), shrink=.78, label='Test F1-score', pad=.02)
    fig.suptitle('Relation probing: per-class F1 across layers (test)')
    fig.subplots_adjust(left=.19, right=.86, top=.91, bottom=.08, hspace=.26)
    fig.savefig(out/'relation_per_class_f1_across_layers_test.png', dpi=200,
                bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote 6 PNG and 3 CSV to {out}')

if __name__=='__main__':main()
