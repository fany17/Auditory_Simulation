# D44 exact old input normalization and new TRAIN-only target coordinates.
from bisect import bisect_right
import numpy as np
import torch
import pub_01_s03_ss07_long_window_joint as d

class Signals:
    def __init__(self,role,device,rows):
        self.role=role;self.device=device;self.allowed={r['record']:r for r in rows};self.records={};self.reads=[]
        with np.load(d.NORM,allow_pickle=False) as f:self.eeg_mean=f['mean'].copy();self.eeg_std=f['std'].copy()
        with np.load(d.ROOT/'TRAIN_TARGET_NORM.npz',allow_pickle=False) as f:self.mean=f['mean'].copy();self.std=f['std'].copy();self.constant=f['constant'].copy();self.count=int(f['count'])
        d.need(self.count==24107520 and self.mean.shape==self.std.shape==(11,) and np.isfinite(self.mean).all() and (self.std>0).all(),'Frozen TRAIN union stats')
        self.features={r['story']:r for r in d.read(d.ROOT/'FEATURE_MANIFEST.json')['features']};self.mel={}
    def raw(self,row):
        d.need(row['record'] in self.allowed and self.allowed[row['record']]==row,'Original phase/record allowlist before arrays open')
        x=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);x=x.T if x.shape[0]==64 else x
        env=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1);n=row['common_samples']
        d.need(x.shape[1]==64 and len(x)>=n and len(env)>=n,'Original common coordinates')
        self.reads.append(row['record']);return x[:n],env[:n]
    def get(self,row):
        key=row['record']
        if key not in self.records:
            x,env=self.raw(row);x=((np.asarray(x,np.float32)-self.eeg_mean)/self.eeg_std).astype(np.float32)
            n=row['common_samples']
            if self.role=='L_EM':
                st=row['story']
                if st not in self.mel:self.mel[st]=np.load(self.features[st]['path'],mmap_mode='r',allow_pickle=False)
                target=np.column_stack([np.asarray(env,np.float64),np.asarray(self.mel[st][:n],np.float64)])
                target=((target-self.mean)/self.std).astype(np.float32)
            else:target=((np.asarray(env,np.float64)[:,None]-self.mean[:1])/self.std[:1]).astype(np.float32)
            d.need(np.isfinite(x).all() and np.isfinite(target).all(),'Finite actual model inputs/normalized targets')
            self.records[key]=(torch.from_numpy(np.ascontiguousarray(x.T)).to(self.device),torch.from_numpy(np.ascontiguousarray(target.T)).to(self.device))
        return self.records[key]
    def payload_bytes(self):return sum(x.numel()*x.element_size()+y.numel()*y.element_size() for x,y in self.records.values())

class Grid:
    def __init__(self,rows,signals):
        self.rows=rows;self.signals=signals;self.ends=np.cumsum([(r['common_samples']-1920)//960+1 for r in rows]).tolist()
        self.windows=self.ends[-1];self.batches=(self.windows+7)//8
        d.need((self.windows,self.batches)==(24686,3086),'Original full30s TRAIN geometry')
    def permutation(self,seed,epoch):
        result=np.random.default_rng(np.random.SeedSequence([seed,44,epoch])).permutation(self.windows)
        d.need(np.array_equal(np.sort(result),np.arange(self.windows)),'One full no-replacement epoch')
        return result
    def batch(self,permutation,step):
        ids=permutation[step*8:min((step+1)*8,self.windows)];xs=[];ys=[]
        d.need(len(ids)>0,'Nonempty exact tail')
        for index in ids:
            index=int(index);i=bisect_right(self.ends,index);base=self.ends[i-1] if i else 0;start=(index-base)*960
            x,y=self.signals.get(self.rows[i]);xs.append(x[:,start:start+1920]);ys.append(y[:,start:start+1920])
        return torch.stack(xs),torch.stack(ys)

def starts(n):
    d.need(n>=1920,'At least one complete genuine30s input')
    full=n//1920;result=list(range(0,full*1920,1920))
    if n%1920:result.append(n-1920)
    return result

@torch.no_grad()
def deploy(net,x,outputs,call=None):
    net.eval();n=x.shape[-1];ss=starts(n);result=np.empty((3,outputs,n),np.float64)
    gate_sum=0.;gate_count=0
    for k in range(0,len(ss),8):
        group=ss[k:k+8];batch=torch.stack([x[:,a:a+1920] for a in group]);out=net(batch)
        pred=np.stack([out[h].cpu().numpy().astype(np.float64) for h in ['fused','local','context']])
        d.need(np.isfinite(pred).all() and bool(torch.isfinite(out['gate']).all()),'Finite all predictions/gates')
        gate_sum+=float(out['gate'].double().sum());gate_count+=out['gate'].numel()
        if call:call(len(group))
        for j,a in enumerate(group):
            # The genuine last input contributes only the previously uncovered suffix.
            first=max(a,(n//1920)*1920) if a==n-1920 and n%1920 else a
            result[:,:,first:a+1920]=pred[:,j,:,first-a:]
    return result,gate_sum/gate_count

def correlation(x,y):
    d.need(np.isfinite(x).all() and np.isfinite(y).all(),'Finite physical score inputs')
    a=x-x.mean();b=y-y.mean();ss=float((a@a)*(b@b))
    return float(a@b/np.sqrt(ss)) if ss>0 else 0.

def envelope_scores(row,pred,target,masks):
    out=[];n=row['common_samples'];stop=((n-192)//96)*96+191
    for b in masks:
        if not b['eligible']:continue
        a=max(1,b['start']);z=min(stop,b['start']+3840);d.need(z-a==b['samples'],'Original fixed positive Hann support')
        y=np.asarray(target[a:z],np.float64)
        for h,name in enumerate(['fused','local','context']):
            x=pred[h,a:z];out.append(dict(record=row['record'],subject=row['subject'],story=row['story'],source_family=row['source_family'],head=name,start=b['start'],samples=z-a,
                r=correlation(x,y),MSE=float(np.mean((x-y)**2)),constant_prediction=bool(np.var(x)==0)))
    return out

def aggregate(blocks):
    people=[]
    for subject in sorted({b['subject'] for b in blocks}):
        rows=[b for b in blocks if b['subject']==subject]
        people.append(dict(subject=subject,blocks=len(rows),r=float(np.mean([b['r'] for b in rows])),MSE=float(np.mean([b['MSE'] for b in rows]))))
    return dict(r=float(np.mean([x['r'] for x in people])),MSE=float(np.mean([x['MSE'] for x in people])),people=people,blocks=blocks)
