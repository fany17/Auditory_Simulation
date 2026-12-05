"""D35 valid-mask/tail reference plus at most4 discarded TRAIN updates."""
import copy
import json
import os
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch
from torch import nn

import pub_01_s03_ss07_personal_hq_core as c


def configure(seed,cap):
    torch.set_num_threads(4);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)


def exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def scheduler_state(obj):
    def pure(value):
        if isinstance(value,np.ndarray):return dict(values=value.tolist(),dtype=str(value.dtype))
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,dict):return {k:pure(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [pure(v) for v in value]
        return value
    excluded={'optimizer','policy_fn','eta_on_restart_cb','eta_on_iteration_cb'}
    return {k:pure(v) for k,v in vars(obj).items() if k not in excluded}


def rng():
    n=np.random.get_state()
    return dict(torch=torch.get_rng_state(),CUDA=torch.cuda.get_rng_state(),python=random.getstate(),
        numpy=(n[0],torch.from_numpy(n[1].astype(np.int64)),n[2],n[3],n[4]))


def synthetic():
    rows=[dict(record='synthetic-A',common_samples=1001),dict(record='synthetic-B',common_samples=1249)]
    class Sig:
        def __init__(self):
            gen=torch.Generator().manual_seed(111);self.data={r['record']:(torch.randn(r['common_samples'],64,generator=gen,dtype=torch.float64),torch.randn(r['common_samples'],generator=gen,dtype=torch.float64)) for r in rows}
        def get(self,row):return self.data[row['record']]
    class Mock(nn.Module):
        def __init__(self):
            super().__init__();self.theta=nn.Parameter(torch.arange(64,dtype=torch.float64)/640);self.phi=nn.Parameter(torch.arange(64,dtype=torch.float64)/1280)
        def forward(self,x):return x@self.theta+(x.mean(1)@self.phi)[:,None]
    signals=Sig();grid=c.Grid(rows);tests=[]
    cross=next(i for i in range(grid.batches) if len(list(grid.spans(i)))>1)
    tail=next(i for i in range(grid.batches) if any(min(int(starts[-1])+512,c.stop(r['common_samples']))>r['common_samples']//320*320 for r,starts in grid.spans(i)))
    for step in sorted({0,cross,tail,grid.batches-1}):
        model=Mock();reference=Mock();pred,target,mask,account=c.physical_batch(model,signals,grid,step)
        lines=[];yy=[];mm=[]
        for row,starts in grid.spans(step):
            x,y=signals.get(row);n=row['common_samples'];Nstop=c.stop(n)
            for start in starts:
                values=[];valid=[]
                for t in range(int(start),int(start)+512):
                    keep=1<=t<Nstop;valid.append(keep)
                    if keep:
                        left=(t//320)*320
                        if left+320>n:left=n-320
                        values.append(x[t]@reference.theta+x[left:left+320].mean(0)@reference.phi)
                    else:values.append(reference.theta.sum()*0)
                lines.append(torch.stack(values));yy.append(y[int(start):int(start)+512]);mm.append(torch.tensor(valid))
        direct=torch.stack(lines);tgt=torch.stack(yy);valid=torch.stack(mm)
        error=float((pred-direct).abs().max().detach())
        if not torch.allclose(pred,direct,atol=2e-12,rtol=2e-12) or not torch.equal(mask,valid):raise RuntimeError('Independent coordinate/tail reference')
        a=c.mixed_loss(pred,target,mask);b=c.mixed_loss(direct,tgt,valid);a.backward();b.backward()
        grad=max(float((p.grad-q.grad).abs().max()) for p,q in zip(model.parameters(),reference.parameters()))
        if grad>2e-10:raise RuntimeError('Independent gather gradient')
        altered=target.clone();altered[~mask]=1e9
        if not torch.equal(c.mixed_loss(pred.detach(),target,mask),c.mixed_loss(pred.detach(),altered,mask)):raise RuntimeError('Invalid target contributes to loss')
        tests.append(dict(step=step,output_max_abs=error,gradient_max_abs=grad,**account))
    return dict(passed=True,cases=tests,coordinate_atol=2e-12,gradient_atol=2e-10,real_expert_NN=0,real_optimizer_updates=0,real_array_reads=0)


def run(root,write,sha):
    folder=root/'engineering_v01';folder.mkdir(exist_ok=False);begin=time.monotonic();cpu=time.process_time()
    configure(1024,8*1024**3)
    write(folder/'STARTED.json',dict(PID=os.getpid(),CPU_affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],
        torch=torch.__version__,CUDA=torch.version.cuda,TF32=False,AMP=False,real_TRAIN_updates_cap=4,VAL_performance_pilot=False))
    proof=synthetic();write(folder/'SYNTHETIC_CHECK.json',proof)
    prep=c.read(root/'ENGINEERING_PROTOCOL_V01.json');inv=c.read(c.INPUT);subject=prep['subject'];rows=inv['personal_train'][subject]
    model=c.Strong(1024,subject,'cuda');signals=c.Signals(rows,model,'cuda');grid=c.Grid(rows)
    selected=prep['selected_source_steps']
    if len(set(selected))!=4:raise RuntimeError('Four distinct targeted TRAIN steps')
    opt=torch.optim.AdamW(model.network.parameters(),lr=1e-5,weight_decay=.01)
    author=c.load('d35_original_cosine',c.SCHEDULER_SOURCE)
    sched=author.CyclicLRWithRestarts(opt,batch_size=8,epoch_size=grid.windows,restart_period=10,t_mult=1.2,policy='cosine',min_lr=1e-7)
    model.train();sched.step();torch.cuda.reset_peak_memory_stats();timing=[];totals={};loaded_equal=False
    for count,step in enumerate(selected,1):
        before=time.monotonic();opt.zero_grad(set_to_none=True);pred,target,valid,account=c.physical_batch(model,signals,grid,step)
        loss=c.mixed_loss(pred,target,valid)
        if not torch.isfinite(loss):raise RuntimeError('Finite real physical loss')
        loss.backward()
        grads=[v.grad for v in model.network.parameters()]
        if not all(v is not None for v in grads) or not torch.stack([g.isfinite().all() for g in grads]).all():raise RuntimeError('Complete finite HQ gradients')
        opt.step();sched.batch_step();torch.cuda.synchronize()
        timing.append(dict(optimizer_update=count,source_ordered_step=step,loss=loss.item(),wall_seconds=time.monotonic()-before,account=account))
        for k,v in account.items():totals[k]=totals.get(k,0)+v
        if count==2:
            saved=dict(network=model.network.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler_state(sched),RNG=rng(),
                updates=count,cursor=step+1,source_steps=selected[:count],resume_allowed=False)
            atomic_current=c.atomic_save(folder/'CURRENT.pt',saved);loaded=torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)
            if not exact(saved,loaded):raise RuntimeError('Serialized values differ')
            clone=copy.deepcopy(model.network);clone.load_state_dict(loaded['network'],strict=True)
            clone_opt=torch.optim.AdamW(clone.parameters(),lr=1e-5,weight_decay=.01);clone_opt.load_state_dict(loaded['optimizer'])
            if not exact(clone.state_dict(),saved['network']) or not exact(clone_opt.state_dict(),saved['optimizer']):raise RuntimeError('Actual loaded network/Adam differs')
            loaded_equal=True;del saved,loaded,clone,clone_opt
    # Synthetic B64 eval measures the largest baseline/validation batch, no VAL data.
    model.eval();synthetic_x=torch.zeros(64,320,64,device='cuda')
    with torch.no_grad():model(synthetic_x)
    torch.cuda.synchronize()
    if max(r['account']['native320_windows'] for r in timing)!=5:raise RuntimeError('Real training max5 shape not exercised')
    atomic_model=c.atomic_save(folder/'MODEL_ONLY_EXAMPLE.pt',dict(network=model.network.state_dict(),seed=1024,subject=subject,engineering_updates=4,formal_initializer=False))
    state_bytes=(folder/'CURRENT.pt').stat().st_size
    result=dict(passed=True,subject=subject,seed=1024,real_TRAIN_optimizer_updates=4,VAL_array_reads=0,old_test_external_reads=0,
        engineering_steps_nonsequential_and_discarded=True,initial_D34_epoch=model.initial_epoch,
        targeted_source_steps=selected,timings=timing,training_counts=totals,synthetic=proof,
        synthetic_B64_eval_calls=1,model_parameters=sum(p.numel() for p in model.network.parameters()),
        saved_loaded_value_equal=loaded_equal,next_step_resume_not_claimed=True,resume_allowed=False,
        CURRENT_bytes=state_bytes,CURRENT_sha256=sha(folder/'CURRENT.pt'),
        atomic_CURRENT=atomic_current,atomic_model_only_example=atomic_model,
        model_only_bytes_lower_bound=11094273*4,CUDA_peak_allocated=torch.cuda.max_memory_allocated(),CUDA_peak_reserved=torch.cuda.max_memory_reserved(),
        RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,
        source_dtypes=signals.source_dtypes,TRAIN_records_actually_read=signals.reads,formal_initializers_from_engineering=0)
    write(folder/'COMPLETED.json',result)
