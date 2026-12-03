"""D38 immutable expert hooks and FP64 physical features; no replacement forward."""
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

import pub_01_s03_ss07_internal_readout as d

sys.path.insert(0,str(d.D33/'input_v03'))
import pub_01_s03_ss07_source_held_core as old
spec=importlib.util.spec_from_file_location('d38_fixed_ridge',d.D37/'input_v02/pub_01_s03_ss07_residual_probe_core.py')
ridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(ridge)
ROLES={'P':np.arange(96,98),'T':np.arange(64),'W':np.arange(64,96),'TW':np.arange(96)}
HANN=np.hanning(192)


def configure(seed=1024):
    old.configure(seed,8*d.GIB)
    torch.set_num_threads(4)


def checkpoint(p,seed,subject,stage):
    key=f'{stage}_seed{seed}_{subject}';meta=p['models'][key]
    if not meta['actual_bytes_verified_once'] or meta['actual_state_sha256']!=meta['state_sha256']:raise RuntimeError('Only actual-byte verified original weight')
    if d.stamp(meta['path'])!=meta['stamp']:raise RuntimeError('Frozen expert checkpoint stat')
    if d.sha(meta['receipt_path'])!=meta['receipt_sha256']:raise RuntimeError('Frozen expert receipt')
    receipt=d.read(meta['receipt_path']);state=torch.load(meta['path'],map_location='cpu',weights_only=True)
    for name,expected in [('key',key),('seed',seed),('subject',subject),('stage',stage),('updates',receipt['updates']),('epoch',receipt['epoch'])]:
        if state[name]!=expected or receipt[name]!=expected:raise RuntimeError('Exact selected personal helper identity')
    if state['protocol_sha256']!=p['D33_protocol_sha256'] or receipt['final_state_sha256']!=meta['state_sha256']:raise RuntimeError('Original D33 fixed state binding')
    return state['model']


def experts(p,seed,subject):
    t=old.Strong(seed,'cuda:0');t.network.load_state_dict(checkpoint(p,seed,subject,'T_PERSONAL'),strict=True);t.eval()
    w=old.w.model(.65).cuda();w.load_state_dict(checkpoint(p,seed,subject,'W_PERSONAL'),strict=True);w.eval()
    if any(m.training for net in [t,w] for m in net.modules()):raise RuntimeError('All expert modules eval')
    return t,w


def normalized(row,mean,std):
    raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
    n=row['common_samples'];x=((np.asarray(raw[:n],np.float32)-mean)/std).astype(np.float32)
    if x.shape!=(n,64) or not np.isfinite(x).all():raise RuntimeError('Exact finite fold0 input normalization')
    return torch.from_numpy(np.ascontiguousarray(x)).cuda()


def t_batch(x,row,base,fullphase):
    offset=row['offset'];n=(row['common_samples']-192)//96+1;batch=min(64,fullphase-base)
    first,last=max(base,offset),min(base+batch,offset+n)
    if not 0<=first-base<last-base<=batch:raise RuntimeError('Frozen global64 overlap')
    starts=np.arange(first-offset,last-offset)*96
    ids=torch.as_tensor(starts[:,None]+np.arange(192),device=x.device)
    padded=torch.zeros((batch,192,64),dtype=x.dtype,device=x.device);padded[first-base:last-base]=x[ids]
    coords=torch.zeros(batch,dtype=torch.int64,device=x.device);coords[first-base:last-base]=torch.as_tensor(starts,device=x.device)
    return padded,coords,first-base,last-base,starts


def captured(net,module,*args,post=False,**kwargs):
    seen=[];outputs=[]
    def before(layer,values):seen.append(values[0].detach())
    def after(layer,values,value):outputs.append(value.detach())
    pre=module.register_forward_pre_hook(before);end=module.register_forward_hook(after) if post else None
    try:result=net(*args,**kwargs)
    finally:
        pre.remove()
        if end is not None:end.remove()
    if len(seen)!=1 or (post and len(outputs)!=1):raise RuntimeError('One original hook invocation')
    return result,seen[0],outputs[0] if post else None


class PhysicalT:
    def __init__(self,n):self.n=n;self.numerator=np.zeros((n,64),np.float64);self.weight=np.zeros(n,np.float64)
    def add(self,starts,features):
        if features.shape!=(len(starts),192,64) or not np.isfinite(features).all():raise RuntimeError('Native preprojection feature schema')
        for start,feature in zip(starts,features):
            if not 0<=start<=self.n-192:raise RuntimeError('Record-local native192')
            self.numerator[start:start+192]+=np.asarray(feature,np.float64)*HANN[:,None];self.weight[start:start+192]+=HANN
    def finish(self):
        keep=self.weight>0;self.numerator[keep]/=self.weight[keep,None]
        return self.numerator,keep


@torch.no_grad()
def extract_t(net,x,row,fullphase,counts):
    net.eval();acc=PhysicalT(row['common_samples']);pred=[];n=(row['common_samples']-192)//96+1;offset=row['offset']
    for base in range(offset//64*64,offset+n,64):
        padded,coords,first,last,starts=t_batch(x,row,base,fullphase)
        result,feature,_=captured(net,net.network.encoder.output,padded,coords)
        if feature.shape!=(len(padded),192,64):raise RuntimeError('Exact original T64 interface')
        acc.add(starts,feature[first:last].cpu().numpy());pred.append(result[first:last].cpu().numpy())
        counts['T_calls']+=1;counts['T_input_windows']+=len(padded);counts['T_retained_windows']+=len(starts)
    native=np.concatenate(pred);wave,keep=old.t.fuse_numpy(native,row);physical,support=acc.finish()
    if not np.array_equal(keep,support):raise RuntimeError('Exact old T Hann support')
    counts['T_model_records']+=1
    return wave,keep,physical


@torch.no_grad()
def extract_w(net,x,counts):
    net.eval();n=x.shape[0];physical=np.empty((n,32),np.float64);wave=np.empty(n,np.float64)
    for start in range(0,n,4096):
        end=min(n,start+4096);first=max(0,start-124);last=min(n,end+124)
        result,feature,_=captured(net,net.final_conv[2],x.T.contiguous()[None,:,first:last])
        if feature.shape!=(1,32,last-first):raise RuntimeError('Exact original W32 GELU interface')
        wave[start:end]=result[0,0,start-first:end-first].cpu().numpy()
        physical[start:end]=feature[0,:,start-first:end-first].T.cpu().numpy()
        counts['W_calls']+=1;counts['W_input_sample_times']+=last-first
    counts['W_model_records']+=1
    return wave,physical


def subset(moment,role):
    ids=ROLES[role];m=ridge.Moments(len(ids),q=1);m.n=moment.n
    m.gram=np.array(moment.gram[np.ix_(ids,ids)],order='F');m.sx=moment.sx[ids].copy();m.xy=moment.xy[ids].copy()
    m.xmin=moment.xmin[ids].copy();m.xmax=moment.xmax[ids].copy()
    for key in ['sy','yy','ymin','ymax']:setattr(m,key,getattr(moment,key).copy())
    return m


def state_digest(net):
    h=hashlib.sha256()
    for key,value in net.state_dict().items():h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def synthetic():
    n=1001;starts=np.arange((n-192)//96+1)*96;acc=PhysicalT(n);features=np.stack([np.arange(s,s+192)[:,None]+np.arange(64)[None,:] for s in starts]).astype(np.float32)
    acc.add(starts[:3],features[:3]);acc.add(starts[3:],features[3:]);out,keep=acc.finish()
    reference=np.zeros((n,64));den=np.zeros(n)
    for t in range(n):
        for s,feature in zip(starts,features):
            if 0<=t-s<192:reference[t]+=float(HANN[t-s])*np.asarray(feature[t-s],np.float64);den[t]+=HANN[t-s]
    valid=den>0;reference[valid]/=den[valid,None]
    error=float(np.max(np.abs(out-reference)));expected=np.arange(n)[:,None]+np.arange(64)[None,:]
    if not np.array_equal(valid,keep) or not np.allclose(out[keep],expected[keep],atol=2e-12,rtol=2e-12) or error>2e-12:raise RuntimeError('Independent native/overlap/tail Hann reference')
    rng=np.random.default_rng(1024);x=np.asarray(rng.normal(size=(98,23)),order='F');y=rng.normal(size=(23,1));m=ridge.Moments(98,1);m.add(x,y)
    worst=0.
    for role,ids in ROLES.items():
        other=ridge.Moments(len(ids),1);other.add(np.array(x[ids],order='F'),y);part=subset(m,role)
        worst=max(worst,float(np.max(np.abs(other.gram-part.gram))),float(np.max(np.abs(other.xy-part.xy))))
    if worst>2e-12:raise RuntimeError('Role submoment equals direct role moments')
    return dict(passed=True,Hann_reference_max_abs=error,role_moment_max_abs=worst,real_EEG_reads=0,expert_NN=0,optimizer_updates=0)
