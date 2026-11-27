#!/usr/bin/env python3
"""GQA relation probes: geometry-only and ordered subject+object+union DINOv2 features.

No DINOv2 extraction. Object and relation features must refer to identical retained GQA
objects. Geometry-only trained once; visual triplet trained for all 14 layers.
"""
from __future__ import annotations
import argparse, collections, csv, json, os
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

LAYERS=['L0']+[f'L{i}' for i in range(1,13)]+['Final']
SPLITS=('train','val','test')
CLASSES=['behind','in','in front of','near','on','to the left of','to the right of']
VARIANTS=('geometry_only','subject_object_union')

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def read_indices(union_root, region_root):
    rels={}; objs={}; stats={}
    for split in SPLITS:
        ud=union_root/split; rd=region_root/split
        uc=json.loads((ud/'run_config.json').read_text()); rc=json.loads((rd/'run_config.json').read_text())
        if uc.get('split')!=split or uc.get('layers')!=LAYERS or uc.get('feature_name')!='relation_features':
            raise ValueError(f'Bad union config {split}')
        if rc.get('split')!=split or rc.get('layers')!=LAYERS:
            raise ValueError(f'Bad object config {split}')
        if uc.get('min_visibility')!=rc.get('visibility_threshold'):
            raise ValueError(f'Visibility mismatch in {split}')
        ui=sorted(ud.glob('shard_*.json')); ri=sorted(rd.glob('shard_*.json'))
        if not ui or len(ui)!=len(ri): raise ValueError(f'Shard count mismatch in {split}')
        obj_lookup={}; obj_shard_counts={}
        for sid,p in enumerate(ri):
            if p.name!=f'shard_{sid:06d}.json':raise ValueError(f'Regional shards not contiguous: {p}')
            j=json.loads(p.read_text()); obj_shard_counts[sid]=len(j['objects'])
            for ix,ob in enumerate(j['objects']):
                key=(str(ob['image_id']),str(ob['object_id']))
                if key in obj_lookup:raise ValueError(f'Duplicate object {key}')
                obj_lookup[key]=(sid,ix)
        records=[]; labels=collections.Counter()
        for sid,p in enumerate(ui):
            if p.name!=f'shard_{sid:06d}.json':raise ValueError(f'Union shards not contiguous: {p}')
            j=json.loads(p.read_text())
            for ix,re in enumerate(j['relations']):
                label=re['relation']
                if label not in CLASSES: raise ValueError(f'Unexpected label {label}')
                image=str(re['image_id'])
                sk=(image,str(re['subject_id'])); ok=(image,str(re['object_id']))
                if sk not in obj_lookup or ok not in obj_lookup:raise ValueError(f'Missing object for relation: {sk},{ok}')
                g=re['ordered_boxes_normalized']
                if len(g)!=8 or not all(np.isfinite(g)):raise ValueError('Invalid geometry')
                # Both sets of features refer to the same regional extraction.
                records.append((sid,ix,CLASSES.index(label),g,obj_lookup[sk],obj_lookup[ok]))
                labels[label]+=1
        rels[split]=records;objs[split]=(obj_lookup,obj_shard_counts)
        stats[split]={'relations':len(records),'objects':len(obj_lookup),'class_counts':dict(labels),'shards':len(ui)}
        print(f'{split}: {len(records)} relation rows; {len(obj_lookup)} regional objects; {len(ui)} shards',flush=True)
    return rels,objs,stats

def geometry_datasets(records):
    return {s:(torch.tensor([r[3] for r in records[s]],dtype=torch.float32),
               torch.tensor([r[2] for r in records[s]],dtype=torch.long)) for s in SPLITS}

def load_triplet_layer(union_root, region_root, records, layer_idx):
    data={}
    for split in SPLITS:
        rels=records[split]
        # Object rows are loaded once per layer, using the referenced regional shards.
        ref_by_shard=collections.defaultdict(set)
        for rel in rels:
            ref_by_shard[rel[4][0]].add(rel[4][1]);ref_by_shard[rel[5][0]].add(rel[5][1])
        # Map (shard,row) directly to a dense 768-vector.
        objects={}
        for shard in sorted(ref_by_shard):
            with safe_open(region_root/split/f'shard_{shard:06d}.safetensors',framework='pt',device='cpu') as f:
                sl=f.get_slice('object_features')
                if tuple(sl.get_shape())[1:]!=(14,768):raise ValueError('Bad object dimensions')
                x=sl[:,layer_idx,:].float()
            for i in ref_by_shard[shard]:
                objects[(shard,i)]=x[i]
        parts=[];labels=[]
        by_shard=collections.defaultdict(list)
        for rel in rels:by_shard[rel[0]].append(rel)
        for shard, items in sorted(by_shard.items()):
            with safe_open(union_root/split/f'shard_{shard:06d}.safetensors',framework='pt',device='cpu') as f:
                sl=f.get_slice('relation_features')
                if tuple(sl.get_shape())[1:]!=(14,768):raise ValueError('Bad union dimensions')
                union=sl[:,layer_idx,:].float()
            s=torch.stack([objects[r[4]] for r in items]);o=torch.stack([objects[r[5]] for r in items])
            u=union.index_select(0,torch.tensor([r[1] for r in items],dtype=torch.long))
            parts.append(torch.cat([s,o,u],dim=1))
            labels.extend(r[2] for r in items)
        x=torch.cat(parts,dim=0); y=torch.tensor(labels,dtype=torch.long)
        if x.shape!=(len(rels),2304) or not torch.isfinite(x).all():raise ValueError(f'Invalid triplet {split}')
        data[split]=(x,y)
    return data

def evaluate(logits,y):
    n=len(CLASSES); pred=logits.argmax(1)
    cm=torch.bincount(y*n+pred,minlength=n*n).reshape(n,n).cpu().numpy().astype('int64')
    tp=np.diag(cm).astype(float);support=cm.sum(1).astype(float); predicted=cm.sum(0).astype(float)
    precision=np.divide(tp,predicted,out=np.zeros(n),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(n),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(n),where=precision+recall>0)
    return {'accuracy':float(tp.sum()/cm.sum()),'macro_f1':float(f1.mean()),'balanced_accuracy':float(recall.mean()),
            'per_class':{c:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'support':int(support[i])} for i,c in enumerate(CLASSES)},
            'confusion_matrix':cm.tolist()}

def train(data,variant,layer,args):
    xtr=data['train'][0];mu=xtr.mean(0);sd=xtr.std(0,unbiased=False).clamp_min(1e-6)
    x={s:((a-mu)/sd).to(args.device) for s,(a,_) in data.items()}
    y={s:b.to(args.device) for s,(_,b) in data.items()}
    counts=torch.bincount(data['train'][1],minlength=len(CLASSES))
    if (counts==0).any():raise ValueError('Absent training class')
    weights=(1.0/counts.float())[data['train'][1]]
    idx=0 if variant=='geometry_only' else LAYERS.index(layer)
    torch.manual_seed(args.seed+idx)
    gen=torch.Generator().manual_seed(args.seed+idx)
    model=torch.nn.Linear(xtr.shape[1],len(CLASSES),device=args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    hist=[];best_f1=-1.;best_epoch=0;best=None;best_val=None;stale=0
    for epoch in range(1,args.epochs+1):
        model.train();total=0
        order=(torch.multinomial(weights,len(weights),replacement=True,generator=gen)
               if args.sampling=='balanced' else torch.randperm(len(weights),generator=gen))
        for ids in order.split(args.batch_size):
            ids=ids.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x['train'][ids]),y['train'][ids]);loss.backward();optimizer.step()
            total+=float(loss.item())*len(ids)
        model.eval()
        with torch.inference_mode(): val=evaluate(model(x['val']),y['val'])
        hist.append({'epoch':epoch,'train_loss':total/len(order),'val_macro_f1':val['macro_f1']})
        if val['macro_f1']>best_f1+args.min_delta:
            best_f1=val['macro_f1'];best_epoch=epoch;best_val=val
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else:
            stale+=1
            if stale>=args.patience:break
    model.load_state_dict(best);model.eval()
    with torch.inference_mode(): test=evaluate(model(x['test']),y['test'])
    d=args.output_dir/variant/layer;d.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':best,'mean':mu,'std':sd,'classes':CLASSES,'variant':variant,'layer':layer,'best_epoch':best_epoch},d/'probe.pt')
    save_json(d/'history.json',hist)
    save_json(d/'metrics.json',{'variant':variant,'layer':layer,'best_epoch':best_epoch,'val':best_val,'test':test})
    print(f'{variant:>21} {layer:>8}: epoch={best_epoch:3d} val_macro_f1={best_f1:.4f} test_macro_f1={test["macro_f1"]:.4f}',flush=True)
    return {'variant':variant,'layer':layer,'best_epoch':best_epoch,
            **{f'{s}_{k}':m[k] for s,m in [('val',best_val),('test',test)] for k in ('accuracy','macro_f1','balanced_accuracy')}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir',type=Path,required=True,help='Union relation feature root')
    p.add_argument('--regions-dir',type=Path,required=True,help='Existing object regional feature root')
    p.add_argument('--output-dir',type=Path,required=True,help='NEW separate output root')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.0001)
    p.add_argument('--min-delta',type=float,default=1e-5)
    p.add_argument('--sampling',choices=('balanced','natural'),default='balanced')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    args.features_dir=args.features_dir.expanduser().resolve()
    args.regions_dir=args.regions_dir.expanduser().resolve()
    args.output_dir=args.output_dir.expanduser().resolve()
    if args.output_dir in (args.features_dir,args.regions_dir) or args.output_dir.is_relative_to(args.features_dir) or args.output_dir.is_relative_to(args.regions_dir):
        raise ValueError('Output must not overlap source feature folders')
    if (args.output_dir/'summary.json').exists():raise FileExistsError('Completed experiment already exists')
    records,objects,audit=read_indices(args.features_dir,args.regions_dir)

    for split in SPLITS:
        counts = audit[split]['class_counts']
        missing = [c for c in CLASSES if counts.get(c, 0) == 0]
        if missing:
            raise ValueError(
                f'{split}: missing relation classes: {missing}'
            )

    args.output_dir.mkdir(parents=True,exist_ok=True)
    save_json(args.output_dir/'dataset_audit.json',audit)
    save_json(args.output_dir/'run_config.json',{'variants':VARIANTS,'classes':CLASSES,'layers':LAYERS,
              'geometry_only_layers':['Geometry'],'subject_object_union_layers':LAYERS,
              'features_dir':str(args.features_dir),'regions_dir':str(args.regions_dir),
              'ordered_triplet':'subject, object, union', 'sampling':args.sampling,
              'seed':args.seed,'epochs':args.epochs,'patience':args.patience,'batch_size':args.batch_size,
              'lr':args.lr,'weight_decay':args.weight_decay,
              'checkpoint_selection':'validation_macro_f1','normalization':'train mean/std per input feature',
              'caution':'geometry-only is layer independent; triplet order is directional but lacks explicit coordinate input'})
    outcomes=[]
    outcomes.append(train(geometry_datasets(records),'geometry_only','Geometry',args))
    save_json(args.output_dir/'summary.json',outcomes)
    for i,layer in enumerate(LAYERS):
        data=load_triplet_layer(args.features_dir,args.regions_dir,records,i)
        outcomes.append(train(data,'subject_object_union',layer,args))
        save_json(args.output_dir/'summary.json',outcomes)
    with (args.output_dir/'summary.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(outcomes[0]));writer.writeheader();writer.writerows(outcomes)
    print(f'Completed {len(outcomes)} probes (1 geometry-only, 14 ordered visual triplet)',flush=True)

if __name__=='__main__':main()
