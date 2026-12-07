"""D45 thin coordinate/control adapter; D44 model, targets and deployment remain frozen."""
from bisect import bisect_right
import hashlib,os,random,time
import numpy as np
import torch
import pub_01_s03_ss07_personal_long_window as d
import pub_01_s03_ss07_long_window_model as model
import pub_01_s03_ss07_long_window_data as data

HEADS=['fused','local','context']
def subject_id(subject):
    value=int(subject.removeprefix('sub-'))
    d.need(subject==f'sub-{value:03}' and value>0,'Canonical actual subject ID')
    return value

class Grid:
    def __init__(self,rows,signals=None):
        self.rows=rows;self.signals=signals
        self.ends=np.cumsum([(r['common_samples']-1920)//960+1 for r in rows]).tolist()
        self.windows=self.ends[-1];self.batches=(self.windows+7)//8
        d.need(self.windows>0,'Own nonempty full1920 grid')
    def permutation(self,seed,subject,epoch):
        return np.random.default_rng(np.random.SeedSequence([seed,45,subject_id(subject),epoch])).permutation(self.windows)
    def locate(self,indices):
        out=[]
        for index in indices:
            index=int(index);d.need(0<=index<self.windows,'Actual own-window ID')
            i=bisect_right(self.ends,index);base=self.ends[i-1] if i else 0
            out.append((i,(index-base)*960))
        return out
    def batch(self,perm,step):
        ids=perm[step*8:min((step+1)*8,self.windows)];d.need(len(ids)>0,'Real personal tail')
        pairs=[self.signals.get(self.rows[i]) for i,a in self.locate(ids)]
        coordinates=self.locate(ids)
        return torch.stack([v[0][:,a:a+1920] for v,(i,a) in zip(pairs,coordinates)]),torch.stack([v[1][:,a:a+1920] for v,(i,a) in zip(pairs,coordinates)])

def stream_seed(seed,subject,epoch):return int(np.random.SeedSequence([seed,45,subject_id(subject),epoch,1]).generate_state(1,dtype=np.uint32)[0])
def configure(seed,subject,cap):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    set_stream(seed,subject,0)
def set_stream(seed,subject,epoch):
    value=stream_seed(seed,subject,epoch);random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
def clone(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
def rng():
    name,keys,pos,gauss,cached=np.random.get_state()
    return dict(python=random.getstate(),numpy=(name,torch.from_numpy(keys.astype(np.int64)),pos,gauss,cached),torch=torch.get_rng_state(),CUDA=torch.cuda.get_rng_state())

def choose(best,best_epoch,stale,value,epoch):
    d.need(np.isfinite(value),'Finite selection score')
    return (value,epoch,0,True) if value>best else (best,best_epoch,stale+1,False)

def score(row,wave,target,masks,affine):
    d.need(wave.shape==(3,row['common_samples']) and np.isfinite(wave).all(),'Three physical raw heads in exact record coordinates')
    blocks=data.envelope_scores(row,wave,target,masks)
    raw={head:data.aggregate([b for b in blocks if b['head']==head]) for head in HEADS}
    fixed=wave.copy();fixed[0]=affine[0]*fixed[0]+affine[1]
    return dict(raw=raw,fixed_fused=data.aggregate([b for b in data.envelope_scores(row,fixed,target,masks) if b['head']=='fused']))

def baseline(seed,subject,row,target,masks,p):
    inherit=p['inherit'][str(seed)];index=inherit['record_keys'][row['record']]
    with np.load(inherit['cache']['path'],allow_pickle=False) as f:wave=np.asarray(f[index],np.float64).copy()
    with np.load(inherit['affine']['path'],allow_pickle=False) as f:affine=(float(f['a']),float(f['b']))
    d.need(np.isfinite(affine).all() and affine[0]>0,'Frozen original positive TRAIN affine; never refit')
    metrics=score(row,wave,target,masks,affine);old=d.read(inherit['selected_metrics_path']);fixed=d.read(inherit['calibrated_metrics_path'])
    differences={}
    for name in HEADS+['fixed_fused']:
        original=fixed if name=='fixed_fused' else old['envelope'][name]
        reference={b['start']:b for b in original['blocks'] if b['record']==row['record']}
        actual=metrics[name] if name=='fixed_fused' else metrics['raw'][name]
        d.need(set(reference)=={b['start'] for b in actual['blocks']},'Full inherited block support and actual record mapping')
        differences[name]={k:max(abs(b[k]-reference[b['start']][k]) for b in actual['blocks']) for k in ['r','MSE']}
    d.need(max(v for x in differences.values() for v in x.values())<=p['baseline_block_absolute_tolerance'],'Original D44 cache full raw/fixed block bridge')
    return wave,metrics,affine,differences

def predict(net,sig,row,masks,affine):
    cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone();x,_=sig.get(row)
    costs=dict(records=1,calls=0,windows=0,input_points=0)
    def call(n):costs['calls']+=1;costs['windows']+=n;costs['input_points']+=n*1920
    prediction,gate=data.deploy(net,x,1,call);wave=prediction[:,0,:]*sig.std[0]+sig.mean[0];_,target=sig.raw(row)
    d.need(torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state()),'Validation eval/no_grad leaves training dropout streams unchanged')
    expected=(row['common_samples']+1919)//1920
    d.need(costs['windows']==expected and costs['calls']==(expected+7)//8,'Exact original true-tail perperson VAL budget')
    return wave,score(row,wave,target,masks,affine),costs,float(gate)

def atomic_bank(path,wave):
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
    with temp.open('xb') as f:np.savez(f,prediction=wave);f.flush();os.fsync(f.fileno())
    temp.replace(path);return dict(name=path.name,bytes=path.stat().st_size,sha256=d.sha(path),shape=list(wave.shape),dtype='float64')
