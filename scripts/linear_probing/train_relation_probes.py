#!/usr/bin/env python3
"""GQA spatial relation linear probes from precomputed union-box DINOv2 features.

Two distinct variants are run: `union` (visual features only), and
`union_geometry` (visual features plus ordered subject/object boxes).
The union representation is direction-invariant for swapped pairs; inspect
`relation_audit.json` before interpreting results. No DINOv2 forward pass.
"""
from __future__ import annotations
import argparse
import collections
import csv
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

LAYERS=['L0']+[f'L{i}' for i in range(1,13)]+['Final']
SPLITS=('train','val','test')
CLASSES=['behind','in','in front of','near','on','to the left of','to the right of']
INVERSE={'to the left of':'to the right of','to the right of':'to the left of',
         'behind':'in front of','in front of':'behind'}
VARIANTS=('union','union_geometry')

def save_json(path,obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False)
        f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def indices_and_audit(root):
    records={}; report={}; keys_by_split={}
    for split in SPLITS:
        folder=root/split
        cfg=json.loads((folder/'run_config.json').read_text(encoding='utf8'))
        if cfg.get('split')!=split or cfg.get('layers')!=LAYERS or cfg.get('feature_name')!='relation_features':
            raise ValueError(f'Invalid extraction config for {split}')
        indexes=sorted(folder.glob('shard_*.json'))
        if not indexes: raise ValueError(f'No shards in {folder}')
        this=[]; counter=collections.Counter(); ordered=collections.Counter(); label_for_key=collections.defaultdict(set)
        unique_image_ids=set()
        for shard,index in enumerate(indexes):
            if index.name!=f'shard_{shard:06d}.json': raise ValueError('Noncontiguous shards')
            info=json.loads(index.read_text(encoding='utf8'))
            for i,rec in enumerate(info['relations']):
                label=rec['relation']
                if label not in CLASSES:raise ValueError(f'Unexpected relation: {label}')
                geom=rec['ordered_boxes_normalized']
                if len(geom)!=8 or not all(np.isfinite(geom)): raise ValueError('Invalid ordered geometry')
                a,b=str(rec['subject_id']),str(rec['object_id'])
                image=str(rec['image_id']); k=(image,a,b)
                ordered[k]+=1
                label_for_key[k].add(label)
                counter[label]+=1
                unique_image_ids.add(image)
                this.append((shard,i,CLASSES.index(label),geom,k))
        inverse_records=sum(1 for _,_,y,_,(image,a,b) in this
                            if CLASSES[y] in INVERSE and INVERSE[CLASSES[y]] in label_for_key.get((image,b,a),set()))
        contradictions={str(k):sorted(v) for k,v in list(label_for_key.items()) if len(v)>1}
        report[split]={
            'relations':len(this),'class_counts':dict(counter),'n_images':len(unique_image_ids),
            'distinct_directed_pairs':len(ordered),
            'duplicate_directed_key_count':sum(v-1 for v in ordered.values()),
            'inverse_direction_records':inverse_records,
            'inverse_direction_fraction':inverse_records/max(len(this),1),
            'contradictory_labels_for_same_directed_pair_examples':dict(list(contradictions.items())[:15]),
            'n_directed_pairs_with_multiple_labels':len(contradictions),
            'shards':len(indexes)}
        print(f'{split}: {len(this)} relations, {len(indexes)} shards; inverse-direction records={inverse_records}',flush=True)
        records[split]=this; keys_by_split[split]=set(k for *_,k in this)
    for a,b in [('train','val'),('train','test'),('val','test')]:
        n=len(keys_by_split[a]&keys_by_split[b])
        if n: raise ValueError(f'Cross-split identical relation IDs: {a}/{b}: {n}')
    return records,report

def load_layer(root,records,layer_idx):
    datasets={}
    for split in SPLITS:
        selected=collections.defaultdict(list)
        for shard,row,y,geo,key in records[split]:
            selected[shard].append((row,y,geo))
        xs=[];ys=[];gs=[]
        for shard,items in sorted(selected.items()):
            with safe_open(root/split/f'shard_{shard:06d}.safetensors',framework='pt',device='cpu') as reader:
                sl=reader.get_slice('relation_features')
                if tuple(sl.get_shape())[1:]!=(14,768): raise ValueError('Unexpected feature shape')
                dense=sl[:,layer_idx,:].float()
            rows=torch.tensor([item[0] for item in items],dtype=torch.long)
            xs.append(dense.index_select(0,rows))
            ys.extend(item[1] for item in items)
            gs.extend(item[2] for item in items)
        x=torch.cat(xs,0);y=torch.tensor(ys,dtype=torch.long);g=torch.tensor(gs,dtype=torch.float32)
        if len(x)!=len(records[split]) or not torch.isfinite(x).all() or not torch.isfinite(g).all():
            raise ValueError(f'Bad features for {split}/{LAYERS[layer_idx]}')
        datasets[split]=(x,y,g)
    return datasets

def metrics(logits,y):
    n=len(CLASSES)
    pred=logits.argmax(1)
    cm=torch.bincount(y*n+pred,minlength=n*n).reshape(n,n).cpu().numpy().astype('int64')
    tp=np.diag(cm).astype(float); support=cm.sum(1).astype(float); predictions=cm.sum(0).astype(float)
    prec=np.divide(tp,predictions,out=np.zeros(n),where=predictions>0)
    rec=np.divide(tp,support,out=np.zeros(n),where=support>0)
    f1=np.divide(2*prec*rec,prec+rec,out=np.zeros(n),where=(prec+rec)>0)
    return {'accuracy':float(tp.sum()/cm.sum()),'macro_f1':float(f1.mean()),'balanced_accuracy':float(rec.mean()),
            'per_class':{c:{'precision':float(prec[i]),'recall':float(rec[i]),'f1':float(f1[i]),
                            'support':int(support[i])} for i,c in enumerate(CLASSES)},
            'confusion_matrix':cm.tolist()}

def train(datasets,variant,layer_idx,args,out):
    layer=LAYERS[layer_idx]
    mu=datasets['train'][0].mean(0)
    sd=datasets['train'][0].std(0,unbiased=False).clamp_min(1e-6)
    geom_mu=datasets['train'][2].mean(0)
    geom_sd=datasets['train'][2].std(0,unbiased=False).clamp_min(1e-6)
    x={};y={}
    for split,(xx,yy,gg) in datasets.items():
        visual=(xx-mu)/sd
        if variant=='union_geometry':visual=torch.cat([visual,(gg-geom_mu)/geom_sd],dim=1)
        x[split]=visual.to(args.device); y[split]=yy.to(args.device)
    d=x['train'].shape[-1]
    torch.manual_seed(args.seed+layer_idx)
    model=torch.nn.Linear(d,len(CLASSES),device=args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    counts=torch.bincount(datasets['train'][1],minlength=len(CLASSES))
    if (counts==0).any():raise ValueError('Training class absent')
    weights=(1.0/counts.float())[datasets['train'][1]]
    sampler=torch.Generator().manual_seed(args.seed+layer_idx)
    loss_fn=torch.nn.CrossEntropyLoss()
    history=[];best_f1=-1.;best=None;best_epoch=None;patience=0
    for epoch in range(1,args.epochs+1):
        model.train();total_loss=0.;seen=0
        if args.sampling=='balanced':
            order=torch.multinomial(weights,num_samples=len(weights),replacement=True,generator=sampler)
        else:
            order=torch.randperm(len(weights),generator=sampler)
        for ix in order.split(args.batch_size):
            ix=ix.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x['train'][ix]),y['train'][ix])
            loss.backward();optimizer.step()
            total_loss+=float(loss.item())*len(ix);seen+=len(ix)
        model.eval()
        with torch.inference_mode():
            vl=metrics(model(x['val']),y['val'])
        history.append({'epoch':epoch,'train_loss':total_loss/seen,'val_macro_f1':vl['macro_f1']})
        if vl['macro_f1']>best_f1+args.min_delta:
            best_f1=vl['macro_f1'];best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_epoch=epoch;best_val=vl;patience=0
        else:
            patience+=1
            if patience>=args.patience:break
    model.load_state_dict(best);model.eval()
    with torch.inference_mode():tm=metrics(model(x['test']),y['test'])
    dest=out/variant/layer;dest.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':best,'mean':mu.cpu(),'std':sd.cpu(),'geom_mean':geom_mu.cpu(),
                'geom_std':geom_sd.cpu(),'classes':CLASSES,'variant':variant,'layer':layer,
                'best_epoch':best_epoch},dest/'probe.pt')
    save_json(dest/'history.json',history)
    save_json(dest/'metrics.json',{'variant':variant,'layer':layer,'best_epoch':best_epoch,'val':best_val,'test':tm})
    print(f'{variant:>14} {layer:>5}: epoch={best_epoch:3d} val_macro_f1={best_f1:.4f} test_macro_f1={tm["macro_f1"]:.4f}',flush=True)
    return {'variant':variant,'layer':layer,'best_epoch':best_epoch,
            **{f'{split}_{key}':met[key] for split,met in (('val',best_val),('test',tm))
               for key in ('accuracy','macro_f1','balanced_accuracy')}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--weight-decay',type=float,default=0.0001)
    p.add_argument('--min-delta',type=float,default=1e-5)
    p.add_argument('--sampling',choices=['balanced','natural'],default='balanced')
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--audit-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    args.features_dir=args.features_dir.expanduser().resolve()
    args.output_dir=args.output_dir.expanduser().resolve()
    rec,audit=indices_and_audit(args.features_dir)

    for split in SPLITS:
        counts = audit[split]['class_counts']
        missing = [c for c in CLASSES if counts.get(c, 0) == 0]
        if missing:
            raise ValueError(
                f'{split}: missing relation classes: {missing}'
            )

    print('Relation class distribution:',json.dumps({s:v['class_counts'] for s,v in audit.items()},indent=2),flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    save_json(args.output_dir/'relation_audit.json',audit)
    if args.audit_only:
        print('Audit complete (training skipped)',flush=True)
        return
    if (args.output_dir/'summary.json').exists():raise FileExistsError('Training output already exists')
    save_json(args.output_dir/'run_config.json',{
        'feature_dir':str(args.features_dir),'layers':LAYERS,'classes':CLASSES,'variants':args.variants,
        'seed':args.seed,'epochs':args.epochs,'patience':args.patience,'batch_size':args.batch_size,
        'lr':args.lr,'weight_decay':args.weight_decay,'sampling':args.sampling,
        'validation_only_model_selection':True,
        'normalization':'train mean/std per layer; geometry separately standardized',
        'caution':'union visual features symmetric for swapped pairs; geometry input can directly solve direction',
        'class_eligibility':'all seven fixed classes; no test-based selection',
    })
    outcomes=[]
    for layer_idx in range(len(LAYERS)):
        datasets=load_layer(args.features_dir,rec,layer_idx)
        for variant in args.variants:
            outcomes.append(train(datasets,variant,layer_idx,args,args.output_dir))
            save_json(args.output_dir/'summary.json',outcomes)
    with (args.output_dir/'summary.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(outcomes[0]))
        writer.writeheader();writer.writerows(outcomes)
    print(f'Completed: {len(outcomes)} relation probes',flush=True)

if __name__=='__main__':main()
