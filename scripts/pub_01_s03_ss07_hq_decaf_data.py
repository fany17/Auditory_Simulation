"""D34 legal-record loader and TRAIN-only statistics, all payloads on2203."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

INPUT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118/INPUTS.json')
MASK=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')


def manifest():
    value=json.loads(INPUT.read_text())
    if value['patient_data']!='FORBIDDEN' or len(value['phases']['train'])!=426 or len(value['phases']['val'])!=49:
        raise ValueError('Frozen phase/record contract')
    return value


class Signals:
    def __init__(self,rows):
        self.rows=rows;self.allowed={r['record']:r for r in rows};self.cache={};self.reads=[];self.dtype_counts=Counter()

    def get(self,row):
        if row['record'] not in self.allowed or row!=self.allowed[row['record']]:raise RuntimeError('Record allowlist')
        if row['record'] not in self.cache:
            x=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False)
            if x.shape[0]==64:x=x.T
            y=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)
            n=row['common_samples']
            if x.shape[1]!=64 or len(x)<n or len(y)<n:raise ValueError('Raw shape/support')
            self.cache[row['record']]=(x[:n],y[:n]);self.reads.append(row['record'])
            self.dtype_counts['EEG:'+str(x.dtype)]+=1;self.dtype_counts['target:'+str(y.dtype)]+=1
        return self.cache[row['record']]


def train_statistics(signals,path):
    if any(r['phase']!='train' for r in signals.rows):raise RuntimeError('Statistics TRAIN only')
    n=0;mean=np.zeros(65,np.float64);ss=np.zeros(65,np.float64)
    for row in signals.rows:
        x,y=signals.get(row)
        for a in range(0,len(y),4096):
            z=np.column_stack((x[a:a+4096],y[a:a+4096])).astype(np.float64)
            if not np.isfinite(z).all():raise ValueError('Nonfinite original TRAIN')
            k=len(z);m=z.mean(0);s=((z-m)**2).sum(0);delta=m-mean;total=n+k
            ss+=s+delta*delta*n*k/total;mean+=delta*k/total;n=total
    std=np.sqrt(ss/n)
    if not np.all(std>0):raise ValueError('Constant global TRAIN channel/target')
    np.savez(path,mean=mean,std=std,samples=np.array(n,dtype=np.int64))
    return dict(samples=n,records=len(signals.rows),source_dtypes=dict(signals.dtype_counts),
        accumulation_dtype='float64 merged centered moments, population std',
        normalization_file=str(path),shape=[65],all_TRAIN_only=True)


def load_norm(path):
    with np.load(path,allow_pickle=False) as f:return f['mean'].copy(),f['std'].copy()


def standard_eeg(x):
    # Source-dtype NumPy operations first, then model float32 conversion.
    return ((x-x.mean(0,keepdims=True))/(x.std(0,keepdims=True)+1e-8)).astype(np.float32)


def minmax_target(y):
    low=y.min();span=y.max()-low
    if span==0:return np.zeros_like(y,dtype=np.float32),True
    return ((y-low)/span).astype(np.float32),False


def tensor(a,device):return torch.from_numpy(np.ascontiguousarray(a)).to(device)


class Grid:
    def __init__(self,rows,role):
        self.rows=rows;self.role=role;self.ends=[];total=0
        for row in rows:
            total+=1 if role=='HQ' else (row['common_samples']-448)//89+1
            self.ends.append(total)
        self.total=total

    def location(self,index):
        j=bisect_right(self.ends,int(index));local=int(index)-(self.ends[j-1] if j else 0)
        return self.rows[j],local*89

    def batch(self,indices,signals,norm,crop_rng,device):
        xs=[];ys=[];subjects=[];teachers=[];constant=0;records=[]
        for index in indices:
            row,k=self.location(index);x,y=signals.get(row);records.append(row['record'])
            if self.role=='HQ':
                a=crop_rng.randint(0,len(y)-320);mean,std=norm
                xs.append(((np.asarray(x[a:a+320],np.float64)-mean[:64])/std[:64]).astype(np.float32))
                ys.append(((np.asarray(y[a:a+320],np.float64)-mean[64])/std[64]).astype(np.float32)[:,None])
                subjects.append(int(row['subject'].split('-')[-1])-1)
            else:
                xs.append(standard_eeg(x[k+224:k+448]));cur,flag=minmax_target(y[k+224:k+448]);constant+=flag
                ys.append(cur[:,None])
                if self.role=='DECAF_FULL':
                    past,flag=minmax_target(y[k:k+224]);constant+=flag;teachers.append(past[-192:,None])
        return dict(x=tensor(np.stack(xs),device),target=tensor(np.stack(ys),device),
            subject=torch.tensor(subjects,dtype=torch.long,device=device) if subjects else None,
            teacher=tensor(np.stack(teachers),device) if teachers else None,
            constant_target_windows=constant,record_visits=records)


def eval_tiles(x,row,role,norm):
    length=320 if role=='HQ' else 224;count=len(x)//length
    if role=='HQ':
        mean,std=norm
        x=((np.asarray(x[:count*length],np.float64)-mean[:64])/std[:64]).astype(np.float32)
        return x.reshape(count,length,64)
    raw=x[:count*length].reshape(count,length,64)
    return np.stack([standard_eeg(a) for a in raw])


def valid_support(n,length):
    stop=min(((n-192)//96)*96+191,n//length*length)
    return 1,stop
