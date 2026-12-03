# D44 necessary pure math and exactly two discarded TRAIN updates per role.
import copy
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import torch
from torch import nn
import pub_01_s03_ss07_long_window_joint as d
import pub_01_s03_ss07_long_window_model as model
import pub_01_s03_ss07_long_window_data as data

def configure(seed):
    torch.set_num_threads(4);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(20*d.GIB/torch.cuda.get_device_properties(0).total_memory)

def pure():
    pairs=[]
    for seed in d.SEEDS:
        beforeCPU=torch.get_rng_state().clone();beforeGPU=torch.cuda.get_rng_state().clone()
        e=model.make('L_E',seed);em=model.make('L_EM',seed)
        d.need(torch.equal(beforeCPU,torch.get_rng_state()) and torch.equal(beforeGPU,torch.cuda.get_rng_state()),'Initialization never consumes common CPU/CUDA random streams')
        d.need(model.common_hash(e)==model.common_hash(em),'All common backbone and envelope head initialization exactly paired')
        pairs.append(dict(seed=seed,common_sha256=model.common_hash(e),L_E=sum(p.numel() for p in e.parameters()),L_EM=sum(p.numel() for p in em.parameters())))
    sentinel=model.Temporal(1).double().eval();captured=[]
    with torch.no_grad():
        sentinel.depth.weight.zero_();sentinel.depth.bias.copy_(torch.arange(192,dtype=torch.float64)/100-1)
    h=sentinel.mix.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
    sentinel(torch.zeros(1,96,7,dtype=torch.float64));h.remove()
    expected=torch.tanh(sentinel.depth.bias[::2])*torch.sigmoid(sentinel.depth.bias[1::2])
    d.need(torch.equal(captured[0],expected[None,:,None].expand(1,96,7)),'Same-input-channel interleaved value/gate mapping')
    rng=np.random.default_rng(44);cases=[]
    for name in ['random','constant_prediction','constant_target','both_constant']:
        x=rng.normal(size=(2,11,17));y=rng.normal(size=(2,11,17))
        if name in ['constant_prediction','both_constant']:x.fill(0.)
        if name in ['constant_target','both_constant']:y.fill(0.)
        t=torch.tensor(x,dtype=torch.float64,requires_grad=True);target=torch.tensor(y,dtype=torch.float64)
        loss=model.channel_loss(t,target);gradient=torch.autograd.grad(loss,t)[0].numpy()
        a=x-x.mean(-1,keepdims=True);b=y-y.mean(-1,keepdims=True);va=(a*a).mean(-1,keepdims=True);vb=(b*b).mean(-1,keepdims=True)
        den=np.sqrt((va+1e-8)*(vb+1e-8));corr=(a*b).mean(-1,keepdims=True)/den
        weights=np.array([1]+[.1]*10)[None,:,None]/2
        expected=-(b/(17*den)-corr*a/(17*(va+1e-8)))*weights
        err=float(np.max(np.abs(gradient-expected)));d.need(err<1e-10 and np.isfinite(gradient).all(),'Independent smooth PCC derivative including constants')
        if name=='constant_prediction':d.need(float(np.linalg.norm(gradient))>0,'Keep true nonzero gradient for constant prediction')
        cases.append(dict(case=name,gradient_maxabs=err,gradient_norm=float(np.linalg.norm(gradient))))
    net=model.make('L_EM',1024).double().eval();outputs=net(torch.randn(1,64,257,dtype=torch.float64));target=torch.randn(1,11,257,dtype=torch.float64)
    model.objective(outputs,target).backward();d.need(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in net.parameters()),'All explicit parameters connected and gradients finite')
    class Coordinates(nn.Module):
        def forward(self,x):
            p=x[:,0,:1,None]*10000+torch.arange(1920,device=x.device)[None,None,:]
            return dict(fused=p,local=p+1,context=p+2,gate=torch.ones_like(p)*.5)
    tail=[]
    for n in [1920,1921,4000,6000]:
        x=torch.arange(n,dtype=torch.float64)[None,:].expand(64,-1);p,_=data.deploy(Coordinates(),x,1)
        expected=np.empty(n)
        for t in range(n):
            a=(t//1920)*1920 if t<(n//1920)*1920 else n-1920
            expected[t]=a*10000+t-a
        d.need(np.array_equal(p[0,0],expected) and np.array_equal(p[1,0],expected+1),'No earlier overwrite by real tail suffix')
        tail.append(dict(n=n,native_windows=len(data.starts(n))))
    inv=d.read(d.OLD/'INVENTORY.json');g=data.Grid(inv['phase_records']['train'],None)
    a=g.permutation(1024,0);b=g.permutation(1024,0);d.need(np.array_equal(a,b) and len(a[-6:])==6,'Deterministic common role epoch permutation')
    return dict(passed=True,initialization=pairs,sentinel_mapping=True,PCC=cases,synthetic_full_network_parameters_connected=True,
        native_tail=tail,permutation_sha256=__import__('hashlib').sha256(a.tobytes()).hexdigest(),real_EEG_NN=0,optimizer_updates=0)

def run():
    p=d.prepared();start=time.monotonic();cpu=time.process_time();configure(1024)
    d.write(d.ROOT/'MODEL_SYNTHETIC.json',pure())
    rows=d.read(d.OLD/'INVENTORY.json')['phase_records']['train'];folder=d.ROOT/'engineering';folder.mkdir()
    results=[]
    for role in d.ROLES:
        configure(1024);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        sig=data.Signals(role,'cuda',rows)
        for row in rows:sig.get(row)
        grid=data.Grid(rows,sig);perm=grid.permutation(1024,0);net=model.make(role,1024).cuda().train()
        d.need(len(sig.records)==426,'Engineering full TRAIN cache only, no VAL arrays')
        common=model.common_hash(net);opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
        steps=[]
        for step in [0,grid.batches-1]:
            x,y=grid.batch(perm,step);torch.cuda.synchronize();begin=time.monotonic()
            opt.zero_grad(set_to_none=True);out=net(x);loss=model.objective(out,y);d.need(bool(torch.isfinite(loss)),'Finite original engineering objective')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            active=sum(q.numel() for q in net.parameters() if q.grad is not None);d.need(active==sum(q.numel() for q in net.parameters()),'Every parameter connected')
            opt.step();torch.cuda.synchronize()
            steps.append(dict(original_shuffled_step=step,batch=len(x),input_shape=list(x.shape),target_shape=list(y.shape),loss=float(loss.detach()),gradient_norm_before_clip=float(norm),active_parameters=active,wall_seconds=time.monotonic()-begin))
            d.guard(p)
        path=folder/(role+'_DISCARDED_CURRENT.pt')
        d.atomic_torch(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),updates=2,discarded=True,formal_initializer=False))
        loaded=torch.load(path,map_location='cpu',weights_only=True)
        d.need(all(torch.equal(v.detach().cpu(),loaded['model'][k]) for k,v in net.state_dict().items()),'Actual atomic engineering model save/load')
        d.need(sorted({int(v['step'].item()) for v in loaded['optimizer']['state'].values()})==[2],'Exactly two discarded real optimizer updates')
        results.append(dict(role=role,updates=2,steps=steps,common_initial_sha256=common,TRAIN_records=426,TRAIN_GPU_cache_bytes=sig.payload_bytes(),
            parameters=sum(q.numel() for q in net.parameters()),state_bytes=path.stat().st_size,state_sha256=d.sha(path),
            maximum_CUDA_reserved=torch.cuda.max_memory_reserved(),maximum_CUDA_allocated=torch.cuda.max_memory_allocated(),RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            VAL_reads=0,formal_initializer=False))
        del loaded,net,opt,out,x,y,sig,grid;torch.cuda.empty_cache()
    d.need(results[0]['common_initial_sha256']==results[1]['common_initial_sha256'],'Actual real two-role initial state pair')
    d.write(d.ROOT/'ENGINEERING_COMPLETED.json',dict(passed=True,results=results,real_optimizer_updates=4,VAL_performance_pilot=False,
        source_sha256=d.sha(__file__),feature_manifest_sha256=d.sha(d.ROOT/'FEATURE_MANIFEST.json'),pure_model_sha256=d.sha(d.ROOT/'MODEL_SYNTHETIC.json'),
        wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,process=d.identity()))
    print(json.dumps(d.read(d.ROOT/'ENGINEERING_COMPLETED.json')))
if __name__=='__main__':run()
