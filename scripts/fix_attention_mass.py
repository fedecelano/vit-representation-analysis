#!/usr/bin/env python3
"""Fix GQA attention mass units (pixel overlap -> fractional patch coverage).

Reads existing quantitative attention CSVs, writes corrected CSVs, summaries and
plots to a DIFFERENT directory. No DINOv2 forward pass is required.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PATCH_AREA = 14 * 14
BLOCKS = tuple(range(1, 13))
INPUTS = (
    ('object_attention_per_head.csv', ['image_id','object_id','category','block','head','mass','enrichment','entropy','cls_mass']),
    ('relation_attention_per_head.csv', ['image_id','subject_id','object_id','relation','block','head','mass','enrichment','entropy','cls_mass']),
)
SUMMARY_FIELDS = ['block','head','relation','num_images','num_records','mean_mass','mean_enrichment','mean_entropy','mean_cls_mass']


def save(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as fh:
        w=csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_and_fix(path, fields):
    with path.open(newline='', encoding='utf-8') as fh:
        reader=csv.DictReader(fh)
        if reader.fieldnames != fields:
            raise ValueError(f'Unexpected column structure in {path}: {reader.fieldnames}')
        rows=[]
        for r in reader:
            original=float(r['mass'])
            corrected=original / PATCH_AREA
            if not math.isfinite(corrected) or corrected < -1e-5 or corrected > 1+1e-5:
                raise ValueError(f'Corrected mass not in [0,1] in {path}: {corrected} (old={original})')
            for name in ('enrichment','entropy','cls_mass'):
                value=float(r[name])
                if not math.isfinite(value):
                    raise ValueError(f'Invalid {name} in {path}: {value}')
                if name in ('entropy','cls_mass') and not (-1e-5 <= value <= 1+1e-5):
                    raise ValueError(f'Invalid bounded {name} in {path}: {value}')
            r['mass']=format(min(1.,max(0.,corrected)),'.10g')
            rows.append(r)
    return rows


def aggregate(rows):
    grouped=collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        grouped[(int(row['block']),int(row['head']),row.get('relation','all'))][row['image_id']].append(row)
    result=[]
    for (block,head,relation), images in sorted(grouped.items()):
        res={'block':block,'head':head,'relation':relation,'num_images':len(images),
             'num_records':sum(len(x) for x in images.values())}
        for field in ('mass','enrichment','entropy','cls_mass'):
            per_image=[np.mean([float(r[field]) for r in subset]) for subset in images.values()]
            res['mean_'+field]=float(np.mean(per_image))
        result.append(res)
    return result


def plot(objects, relations, out):
    def curve(summary, field, relation=None):
        return [float(np.mean([r[field] for r in summary if r['block']==b and (relation is None or r['relation']==relation)]))
                if any(r['block']==b and (relation is None or r['relation']==relation) for r in summary) else np.nan
                for b in BLOCKS]
    fig,axs=plt.subplots(1,3,figsize=(15,4.4))
    for ax,field,title in zip(axs,('mean_mass','mean_enrichment','mean_entropy'),
                              ('Self-attention mass (patch-conditional)','Area-normalized enrichment','Patch attention entropy')):
        ax.plot(BLOCKS,curve(objects,field),marker='o')
        ax.set(xlabel='Transformer block',title=title,xticks=BLOCKS)
        ax.grid(axis='y',alpha=.25)
    axs[0].set_ylabel('Mean across images and heads')
    axs[0].set_ylim(0,1)
    fig.suptitle('GQA object-to-object attention (frozen DINOv2)')
    fig.tight_layout()
    fig.savefig(out/'object_attention_metrics_by_block.png',dpi=180)
    plt.close(fig)
    if relations:
        fig,axs=plt.subplots(1,2,figsize=(12.5,4.5))
        labels=sorted(set(r['relation'] for r in relations))
        for label in labels:
            for ax,field in zip(axs,('mean_mass','mean_enrichment')):
                ax.plot(BLOCKS,curve(relations,field,label),marker='.',label=label)
        for ax,title in zip(axs,('Subject → object patch-conditional mass','Subject → object area enrichment')):
            ax.set(title=title,xlabel='Transformer block',xticks=BLOCKS)
            ax.grid(axis='y',alpha=.2)
        axs[0].set_ylim(0,1)
        handles,names=axs[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='lower center',ncol=4,frameon=False)
        fig.suptitle('GQA subject-to-object attention by relation')
        fig.subplots_adjust(bottom=.25,top=.87,wspace=.2)
        fig.savefig(out/'subject_object_attention_by_block.png',dpi=180,bbox_inches='tight')
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    src=args.input_dir.expanduser().resolve()
    dst=args.output_dir.expanduser().resolve()
    if src==dst:
        parser.error('Output must differ from input: correction is not safe to apply twice')
    dst.mkdir(parents=True,exist_ok=True)
    results=[]
    for name,fields in INPUTS:
        rows=read_and_fix(src/name,fields)
        save(dst/name,rows,fields)
        results.append(aggregate(rows))
        print(f'{name}: {len(rows)} corrected rows; mass range [{min(float(r["mass"]) for r in rows):.6f}, {max(float(r["mass"]) for r in rows):.6f}]')
    save(dst/'object_attention_summary.csv',results[0],SUMMARY_FIELDS)
    save(dst/'relation_attention_summary.csv',results[1],SUMMARY_FIELDS)
    plot(*results,dst)
    original_manifest=src/'analysis_manifest.json'
    manifest=json.loads(original_manifest.read_text(encoding='utf-8')) if original_manifest.exists() else {}
    manifest['attention_mass_correction']={'factor':196,'reason':'destination overlap weights in pixel squared, divided by 14x14 patch area',
                                           'enrichment_entropy_cls_mass':'unchanged','source_directory':str(src)}
    (dst/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved corrected CSVs, summaries, manifest and 2 PNGs to',dst)

if __name__=='__main__':
    main()
