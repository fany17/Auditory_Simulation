"""D35 HQ320 to physical512: fixed shared bridge, valid-mask native reuse."""
from bisect import bisect_right
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
D34=BASE/'s03_hq_decaf_strong_20261202'
INPUT=BASE/'s03_personal_transformer_control_20261118/INPUTS.json'
MASK=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
MODEL_SOURCE=D34/'input_v05/pub_01_s03_ss07_hq_decaf_model.py'
SCHEDULER_SOURCE=BASE/'s03_seawave_seen_reference_20261106/author/cyclic_scheduler.py'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


hq=load('d35_frozen_HQ_spec',MODEL_SOURCE)


def read(path):return json.loads(Path(path).read_text())
def stop(n):return ((n-192)//96)*96+191


def atomic_save(path,payload):
    path=Path(path);root=BASE/'s03_personal_hq_control_20261202'
    if not path.is_relative_to(root):raise RuntimeError('Checkpoint only in independent D35 root')
    temp=path.with_suffix(path.suffix+'.writing')
    with temp.open('xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    size=temp.stat().st_size;root_size=0
    for p in root.rglob('*'):
        try:
            if p.is_file():root_size+=p.stat().st_size
        except FileNotFoundError:pass
    os.replace(temp,path)
    return dict(bytes=size,temporary_state_bytes=size,root_bytes_before_atomic_replace=root_size)


class Strong(nn.Module):
    def __init__(self,seed,subject,device):
        super().__init__();self.seed=seed;self.subject=subject;self.subject_id=int(subject.split('-')[-1])-1
        self.network=hq.HQ()
        folder=D34/'fits'/('HQ_seed'+str(seed));saved=torch.load(folder/'SELECTED.pt',map_location='cpu',weights_only=True)
        if saved['role']!='HQ' or saved['seed']!=seed or saved['protocol_sha256']!='a765b234314ed542cfada690c5b162f3ce50ea9252d646e451bb73b64b6bafc6':raise RuntimeError('Frozen D34 selected identity')
        self.network.load_state_dict(saved['model'],strict=True);self.initial_epoch=saved['epoch']
        with np.load(D34/'engineering_v01/TRAIN_NORM.npz',allow_pickle=False) as f:
            self.mean=f['mean'].copy();self.std=f['std'].copy()
        with np.load(folder/'TRAIN_AFFINE.npz',allow_pickle=False) as f:
            a=float(f['a']);b=float(f['b'])
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or not np.all(self.std>0) or not np.isfinite([a,b]).all() or a<=0:raise RuntimeError('Fixed legal TRAIN bridge')
        for key,value in [('target_mean',self.mean[64]),('target_std',self.std[64]),('a',a),('b',b)]:self.register_buffer(key,torch.tensor(value,dtype=torch.float64))
        if sum(v.numel() for v in self.network.parameters())!=11094273:raise RuntimeError('Complete HQ parameter count')
        self.to(device)

    def forward(self,x):
        subject=torch.full((len(x),),self.subject_id,dtype=torch.long,device=x.device)
        raw=self.network(x,subject).squeeze(-1).to(torch.float64)
        return (raw*self.target_std+self.target_mean)*self.a+self.b


class Signals:
    def __init__(self,rows,model,device):
        self.allowed={r['record']:r for r in rows};self.model=model;self.device=device;self.cache={};self.reads=[];self.source_dtypes={}

    def get(self,row):
        if row['record'] not in self.allowed or row!=self.allowed[row['record']] or row['subject']!=self.model.subject:raise RuntimeError('Own TRAIN/VAL record allowlist')
        if row['record'] not in self.cache:
            x=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);x=x.T if x.shape[0]==64 else x
            y=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1);n=row['common_samples']
            if x.shape[1]!=64 or len(x)<n or len(y)<n:raise RuntimeError('Original record coordinates')
            x=x[:n];y=y[:n]
            if not np.isfinite(x).all() or not np.isfinite(y).all():raise RuntimeError('Finite original own data')
            self.source_dtypes[row['record']]=dict(EEG=str(x.dtype),target=str(y.dtype))
            # Match D34 source-dtype(float64) normalization before float32 input.
            norm=((np.asarray(x,np.float64)-self.model.mean[:64])/self.model.std[:64]).astype(np.float32)
            self.cache[row['record']]=(torch.from_numpy(np.ascontiguousarray(norm)).to(self.device),torch.from_numpy(np.array(y,np.float64)).to(self.device))
            self.reads.append(row['record'])
        return self.cache[row['record']]


class Grid:
    def __init__(self,rows):
        self.rows=rows;self.counts=[(r['common_samples']-512)//6+1 for r in rows];self.ends=np.cumsum(self.counts).tolist()
        self.windows=self.ends[-1];self.batches=(self.windows+7)//8

    def spans(self,step):
        first=step*8;last=min(first+8,self.windows)
        if not first<last:raise RuntimeError('Real B8 optimizer cursor')
        while first<last:
            j=bisect_right(self.ends,first);base=self.ends[j-1] if j else 0;end=min(last,self.ends[j])
            yield self.rows[j],np.arange(first-base,end-base,dtype=np.int64)*6
            first=end


def physical_batch(model,signals,grid,step):
    inputs=[];plans=[];targets=[];masks=[];count=0;tail=0
    for row,starts in grid.spans(step):
        n=row['common_samples'];coords=starts[:,None]+np.arange(512);valid=(coords>=1)&(coords<stop(n))
        ids=np.unique(coords[valid]//320);x,y=signals.get(row)
        offset={int(tile):count+i for i,tile in enumerate(ids)};count+=len(ids)
        for tile in ids:
            begin=int(tile)*320
            if begin+320>n:begin=n-320;tail+=1
            inputs.append(x[begin:begin+320])
        tile=coords[valid]//320
        ix=np.array([offset[int(k)] for k in tile],np.int64)
        begin=np.where(tile*320+320>n,n-320,tile*320)
        local=coords[valid]-begin
        plans.append((valid,ix,local))
        targets.append(y[torch.as_tensor(coords,device=y.device)]);masks.append(torch.as_tensor(valid,device=y.device))
    if count<1:raise RuntimeError('Each optimizer batch has valid native inputs')
    native=model(torch.stack(inputs));predictions=[]
    for valid,ix,local in plans:
        value=torch.zeros(valid.shape,dtype=native.dtype,device=native.device)
        mask=torch.as_tensor(valid,device=native.device)
        value[mask]=native[torch.as_tensor(ix,device=native.device),torch.as_tensor(local,device=native.device)]
        predictions.append(value)
    pred=torch.cat(predictions);target=torch.cat(targets);valid=torch.cat(masks)
    return pred,target,valid,dict(physical512_spans=len(pred),nominal_target_points=pred.numel(),valid_target_points=int(valid.sum()),
        native320_windows=count,native320_input_sample_times=count*320,native_forward_calls=1,tail320_windows=tail)


def mixed_loss(pred,target,valid):
    w=valid.to(pred.dtype);count=w.sum(1,keepdim=True)
    if not (count>=2).all():raise RuntimeError('Defined shared physical supervision')
    p=(pred-(pred*w).sum(1,keepdim=True)/count)*w;y=(target-(target*w).sum(1,keepdim=True)/count)*w
    denominator=torch.sqrt(p.square().sum(1)*y.square().sum(1)).clamp_min(1e-5)
    r=torch.nan_to_num((p*y).sum(1)/denominator,nan=0.)
    return .8*((pred-target).square()*w).sum()/w.sum()-.2*r.mean()


def correlate(p,y):
    p=np.asarray(p,np.float64);y=np.asarray(y,np.float64)
    if not np.isfinite(p).all() or not np.isfinite(y).all():raise RuntimeError('Finite scoring inputs')
    p=p-p.mean();y=y-y.mean();den=np.sqrt(np.dot(p,p)*np.dot(y,y))
    if not np.isfinite(den) or den<=0:raise RuntimeError('Original defined score blocks only')
    return float(np.dot(p,y)/den)


def scores(pred,signals,row):
    _,y=signals.get(row);target=y.cpu().numpy();blocks=[]
    for b in read(MASK)['blocks']:
        if b['record']!=row['record'] or not b['eligible']:continue
        a=max(b['start'],1);z=min(b['start']+3840,stop(row['common_samples']))
        if z-a!=b['samples'] or len(pred)<z:raise RuntimeError('Original fixed score support')
        p=np.asarray(pred[a:z],np.float64);t=target[a:z]
        blocks.append(dict(record=row['record'],subject=row['subject'],story=row['story'],source_family=row['source_family'],
            start=b['start'],samples=len(p),r=correlate(p,t),MSE=float(np.mean((p-t)**2))))
    if not blocks:raise RuntimeError('Original eligible VAL blocks')
    return dict(r=float(np.mean([r['r'] for r in blocks])),MSE=float(np.mean([r['MSE'] for r in blocks])),blocks=blocks)


@torch.no_grad()
def predict(model,signals,row):
    model.eval();x,_=signals.get(row);q=row['common_samples']//320;pieces=[];calls=0
    for a in range(0,q,64):
        count=min(64,q-a);batch=x[a*320:(a+count)*320].reshape(count,320,64)
        pieces.append(model(batch).cpu().numpy());calls+=1
    pred=np.concatenate(pieces).reshape(-1)
    if not np.isfinite(pred).all():raise RuntimeError('Complete finite HQ prediction')
    return pred,dict(native_forward_calls=calls,native320_windows=q,native320_input_sample_times=q*320)


def fixed_baseline(seed,subject):
    inv=read(INPUT);rows=inv['phases']['val'];i=next(i for i,r in enumerate(rows) if r['subject']==subject)
    folder=D34/'fits'/('HQ_seed'+str(seed))
    with np.load(folder/'SELECTED_CACHE.npz',allow_pickle=False) as f:p=f['pred_'+str(i)].copy()
    with np.load(folder/'TRAIN_AFFINE.npz',allow_pickle=False) as f:p=p*float(f['a'])+float(f['b'])
    with (folder/'original_BLOCKS.csv').open() as f:
        import csv
        blocks=[r for r in csv.DictReader(f) if r['subject']==subject]
    return p,{int(r['start']):{k:float(r[k]) for k in ['r','MSE']} for r in blocks}
