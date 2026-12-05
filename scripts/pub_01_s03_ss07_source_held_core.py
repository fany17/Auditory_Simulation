"""D33 fold0 bridge and fixed-endpoint fits. Loaded only after CPU/GPU admission."""
import copy
import importlib.util
import os
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch
from torch import nn

import pub_01_s03_ss07_source_held as d


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


t=load('d33_d29_core',d.D29/'input/pub_01_s03_ss07_personal_transformer_core.py')
g=load('d33_d31_core',d.D31_CORE)
import sys
sys.path.insert(0,str(d.D27/'input_v04'))
import pub_01_s03_ss07_seawave_seen_data as wd
import pub_01_s03_ss07_seawave_seen_model as w


class Strong(t.Strong):
    def __init__(self,seed,device):
        nn.Module.__init__(self)
        folder=d.D24/f'formal/seed{seed}_fold0'
        self.network=t.NativeDecoder()
        self.network.load_state_dict(torch.load(folder/'FT.pt',map_location='cpu',weights_only=True),strict=True)
        self.calibration=d.read(folder/'UPSTREAM_FROZEN.json')['affine']
        with np.load(folder/'READOUT.npz',allow_pickle=False) as f:
            for j in range(3):
                for key in ['mean','std','constant']:
                    self.register_buffer(f'{key}_{j}',torch.from_numpy(f[f'{key}_{j}'].copy()))
            for key in ['coef','bias']:self.register_buffer(key,torch.from_numpy(f[key].copy()))
        d.need(self.coef.shape==(3264,192) and self.bias.shape==(192,),'Frozen fold Ccap shape')
        d.need(sum(p.numel() for p in self.network.parameters())==3372617,'Exact original T')
        self.to(device)


class Signals:
    """Record allowlist is enforced before any EEG or target array is opened."""
    def __init__(self,seed,device,rows):
        self.device=device;self.torch=torch
        self.allowed={r['record']:r for r in rows};self.cache={};self.reads=[]
        with np.load(d.D24/f'formal/seed{seed}_fold0/READOUT.npz',allow_pickle=False) as f:
            self.mean,self.std=f['mean'].copy(),f['std'].copy()
        d.need(self.mean.shape==self.std.shape==(64,) and np.all(self.std>0),'Fold-only channel statistics')

    def raw(self,row):
        d.need(row['record'] in self.allowed and row==self.allowed[row['record']],'Explicit record/phase allowlist')
        x=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);x=x.T if x.shape[0]==64 else x
        y=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)
        n=row['common_samples'];d.need(x.shape[1]==64 and len(x)>=n and len(y)>=n,'Original physical support')
        self.reads.append(row['record']);return x[:n],y[:n]

    def get(self,row):
        if row['record'] not in self.cache:
            x,y=self.raw(row)
            x=((np.asarray(x,np.float32)-self.mean)/self.std).astype(np.float32)
            y=np.array(y,np.float32,copy=True)
            d.need(np.isfinite(x).all() and np.isfinite(y).all(),'Finite retained training data')
            self.cache[row['record']]=(torch.from_numpy(np.ascontiguousarray(x)).to(self.device),torch.from_numpy(y).to(self.device))
        return self.cache[row['record']]

    def on_device(self,row):
        x,y=self.get(row);return x.T,y[None]


def rng():
    name,keys,pos,gauss,cached=np.random.get_state()
    return dict(python=random.getstate(),numpy=(name,torch.from_numpy(keys.astype(np.int64)),pos,gauss,cached),
                torch=torch.get_rng_state(),CUDA=torch.cuda.get_rng_state())


def restore_rng(saved):
    random.setstate(saved['python']);name,keys,pos,gauss,cached=saved['numpy']
    np.random.set_state((name,keys.numpy().astype(np.uint32),pos,gauss,cached))
    torch.set_rng_state(saved['torch']);torch.cuda.set_rng_state(saved['CUDA'])


def pack(value):
    if isinstance(value,np.ndarray):return torch.from_numpy(value.copy())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:pack(v) for k,v in value.items()}
    if isinstance(value,list):return [pack(v) for v in value]
    if isinstance(value,tuple):return tuple(pack(v) for v in value)
    return value


def unpack(value):
    if isinstance(value,torch.Tensor):return value.numpy().copy()
    if isinstance(value,dict):return {k:unpack(v) for k,v in value.items()}
    if isinstance(value,list):return [unpack(v) for v in value]
    if isinstance(value,tuple):return tuple(unpack(v) for v in value)
    return value


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def configure(seed,cap):
    torch.cuda.empty_cache()
    t.configure(seed,'cuda:0');torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)


def fit(job,resume=False,engineering=False):
    d.check_resume_policy(job['stage'], resume)
    p=d.frozen();seed,stage,subject=(job[k] for k in ['seed','stage','subject'])
    cap=d.CUDA_CAP[stage];configure(seed,cap)
    rows=p['shared_train'] if stage=='W_INITIAL' else p['personal_train'][subject]
    d.need(all(r['phase']=='train' and r['source_family'] not in p['held_families'] for r in rows),'Actual training excludes entire held families')
    folder=d.ROOT/('engineering_v02/'+job['key'] if engineering else 'fits/'+job['key'])
    folder.mkdir(parents=True,exist_ok=resume)
    sig=Signals(seed,'cuda:0',rows)
    if engineering and stage=='W_INITIAL':
        # Exercise the real complete normalized-input cache peak, not just first record.
        for row in rows:sig.get(row)
    if stage=='T_PERSONAL':
        model=Strong(seed,'cuda:0');net=model.network
        grid=t.Grid(rows,sig);settings=wd.SETTINGS['personal']
        initial=d.D24/f'formal/seed{seed}_fold0/FT.pt'
    else:
        settings=wd.SETTINGS['initial' if stage=='W_INITIAL' else 'personal']
        net=w.model(settings['dropout']).cuda();model=net
        initial=None
        if stage=='W_PERSONAL':
            initial=d.ROOT/('engineering_v02' if engineering else 'fits')/f'W_INITIAL_seed{seed}/CURRENT.pt'
            receipt=d.read(initial.parent/'COMPLETED.json')
            d.need(receipt['passed'] and receipt['final_state_sha256']==d.sha(initial),'Actual new W shared endpoint')
            net.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True)['model'],strict=True)
        grid=wd.Windows(rows,sig,settings)
    d.need((grid.windows,grid.batches)==(job['windows'],job['steps']),'Actual iterator equals frozen stage geometry')
    opt=torch.optim.AdamW(net.parameters(),lr=settings['lr'],weight_decay=settings['wd'])
    sched=w.scheduler(opt,settings,grid.windows)
    initial_sha=d.sha(initial) if initial else None
    state=dict(key=job['key'],seed=seed,stage=stage,subject=subject,protocol_sha256=d.sha(d.PROTOCOL),
        initial_path=str(initial) if initial else None,initial_sha256=initial_sha,
        epoch=0,next_step=0,updates=0,history=[],partial_loss=0.,partial_windows=0,training={},
        wall_prior=0.,CPU_prior=0.,engineering=engineering,CAL_reads=0,VAL_reads=0,old_test_external_reads=0,
        accessed_records=[],record_read_count=0)
    checkpoint=folder/'CURRENT.pt'
    if resume:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        for key in ['key','protocol_sha256','initial_sha256','engineering']:d.need(saved[key]==state[key],'Same exact resumable fit')
        net.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer'])
        w.restore_scheduler(sched,unpack(saved['scheduler']));restore_rng(saved['RNG'])
        state.update({k:saved[k] for k in state})
        for row in state['history']:d.immutable(folder/f"EPOCH_{row['epoch']:03}.json",row)
    wall,cpu=time.monotonic(),time.process_time();prior_wall=state['wall_prior'];prior_cpu=state['CPU_prior']
    prior_records=set(state['accessed_records']);prior_reads=state['record_read_count']
    def persist():
        state.update(wall_prior=prior_wall+time.monotonic()-wall,CPU_prior=prior_cpu+time.process_time()-cpu)
        state.update(accessed_records=sorted(prior_records|set(sig.reads)),record_read_count=prior_reads+len(sig.reads))
        d.guard(torch,cap)
        # One replaceable, fully recoverable state; no redundant final or best copy.
        d.atomic_torch(checkpoint,dict(state,model=net.state_dict(),optimizer=opt.state_dict(),
            scheduler=pack(w.scheduler_state(sched)),RNG=rng()))
        d.update(folder/'STATUS.json',dict(key=job['key'],epoch=state['epoch'],next_step=state['next_step'],
            updates=state['updates'],process=d.identity(),elapsed_seconds=state['wall_prior']))
    if not resume:persist()
    epochs=1 if engineering else job['epochs']
    canary_losses=[]
    while state['epoch']<epochs:
        net.train()
        if state['next_step']==0:sched.step()
        for step in range(state['next_step'],grid.batches):
            opt.zero_grad(set_to_none=True)
            if stage=='T_PERSONAL':
                pred,target,valid,account=t.physical_batch(model,grid,step)
                loss=t.mixed_loss(pred,target,valid)
            else:
                x,y=grid.batch(step);loss=w.objective('initial' if stage=='W_INITIAL' else 'personal',net(x),y)
                account=dict(physical_spans=len(x),nominal_target_points=len(x)*settings['frame'])
            d.need(bool(torch.isfinite(loss)),'Finite original objective')
            loss.backward()
            d.need(all(q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in net.parameters()),'Finite gradients for all original parameters')
            opt.step();sched.batch_step()
            for key,value in account.items():state['training'][key]=state['training'].get(key,0)+value
            n=account.get('physical512_spans',account.get('physical_spans'))
            state['updates']+=1;state['next_step']=step+1;state['partial_windows']+=n;state['partial_loss']+=float(loss.detach())*n
            if engineering:
                canary_losses.append(float(loss.detach()))
                if len(canary_losses)==1:
                    persist()
                    with (folder/'ENGINEERING_BOUNDARY.pt').open('xb') as stream:torch.save(torch.load(checkpoint,map_location='cpu',weights_only=True),stream)
                if len(canary_losses)>=2:break
            if state['updates']%100==0:d.update(folder/'STATUS.json',dict(key=job['key'],epoch=state['epoch'],next_step=step+1,updates=state['updates'],process=d.identity()))
            if state['updates']%2048==0:persist()
        if engineering:break
        d.need(state['partial_windows']==grid.windows and state['next_step']==grid.batches,'Entire original-order sequential epoch incl tail')
        if stage=='T_PERSONAL':
            d.need(all(state['training'][k]==(state['epoch']+1)*v for k,v in job['physical_per_epoch'].items()),'Exact physical/native/valid cumulative TRAIN budget')
        row=dict(epoch=state['epoch'],updates=grid.batches,cumulative_updates=state['updates'],
            windows=state['partial_windows'],train_objective=state['partial_loss']/state['partial_windows'],
            training_cumulative=dict(state['training']),elapsed_seconds=prior_wall+time.monotonic()-wall)
        state['history'].append(row);state.update(epoch=state['epoch']+1,next_step=0,partial_loss=0.,partial_windows=0)
        persist();d.immutable(folder/f"EPOCH_{row['epoch']:03}.json",row)
        print(dict(key=job['key'],**row),flush=True)
    persist()
    if not engineering:d.need(state['epoch']==job['epochs'] and state['updates']==job['updates'],'Only fixed final endpoint is deployable')
    d.need(set(sig.reads)<=set(r['record'] for r in rows),'Actual signal reads strictly retained TRAIN')
    if not engineering:d.need(set(state['accessed_records'])=={r['record'] for r in rows},'Cumulative actual complete TRAIN access after any resume')
    resume_check=None
    if engineering:
        # Reconstruct new modules/Adam/scheduler and restore the middle boundary.
        # Replay precisely the next batch with identical dropout and RNG.
        reference_model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        reference_opt=copy.deepcopy(opt.state_dict());reference_sched=pack(w.scheduler_state(sched));reference_rng=rng()
        bridge=Strong(seed,'cuda:0') if stage=='T_PERSONAL' else w.model(settings['dropout']).cuda()
        net2=bridge.network if stage=='T_PERSONAL' else bridge
        opt2=torch.optim.AdamW(net2.parameters(),lr=settings['lr'],weight_decay=settings['wd'])
        sched2=w.scheduler(opt2,settings,grid.windows)
        middle=torch.load(folder/'ENGINEERING_BOUNDARY.pt',map_location='cpu',weights_only=True)
        net2.load_state_dict(middle['model'],strict=True);opt2.load_state_dict(middle['optimizer'])
        w.restore_scheduler(sched2,unpack(middle['scheduler']));restore_rng(middle['RNG']);net2.train()
        opt2.zero_grad(set_to_none=True)
        if stage=='T_PERSONAL':
            pred,yy,valid,_=t.physical_batch(bridge,grid,middle['next_step']);again=t.mixed_loss(pred,yy,valid)
        else:
            xx,yy=grid.batch(middle['next_step']);again=w.objective('initial' if stage=='W_INITIAL' else 'personal',net2(xx),yy)
        again.backward();opt2.step();sched2.batch_step()
        checks=dict(network=equal(reference_model,{k:v.detach().cpu() for k,v in net2.state_dict().items()}),
            Adam=equal(reference_opt,opt2.state_dict()),scheduler=equal(reference_sched,pack(w.scheduler_state(sched2))),
            RNG=equal(reference_rng,rng()),loss=float(again.detach())==canary_losses[1])
        d.need(all(checks.values()),'Actual checkpoint reconstruction/dropout/Adam/scheduler/RNG continuation')
        resume_check=dict(passed=True,checks=checks,boundary_step=middle['next_step'],additional_optimizer_updates=1)
        d.write(folder/'RESUME_CHECK.json',resume_check)
    # Check every serialised field and exact network/Adam/RNG reload without another update.
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    d.need(saved['updates']==state['updates'] and all(torch.equal(saved['model'][k],v.cpu()) for k,v in net.state_dict().items()),'Saved final bytes bind actual network')
    adam_steps=sorted({int(v['step'].item()) for v in saved['optimizer']['state'].values()})
    d.need(adam_steps==[state['updates']],'All Adam counters equal actual updates')
    end=dict(passed=True,**{k:v for k,v in state.items() if k not in ['history']},
        process=d.identity(),final_state_sha256=d.sha(checkpoint),final_state_bytes=checkpoint.stat().st_size,
        actual_records=state['accessed_records'],actual_record_reads=state['record_read_count'],
        attempt_actual_records=sorted(set(sig.reads)),attempt_record_reads=len(sig.reads),resume_check=resume_check,
        peak_CUDA_reserved=torch.cuda.max_memory_reserved(),peak_CUDA_allocated=torch.cuda.max_memory_allocated(),
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        parameters=sum(q.numel() for q in net.parameters()),Adam_steps=adam_steps,
        fixed_endpoint=True,selection_reads=0,canary_losses=canary_losses)
    d.immutable(folder/'COMPLETED.json',end);return end


def synthetic_bridge():
    """No production EEG or optimizer. Fold tensors only, synthetic forward/gradient."""
    configure(1024,3*d.GIB)
    with np.load(d.D24/'formal/seed1024_fold0/READOUT.npz',allow_pickle=False) as ref:
        mean,std=ref['mean'].copy(),ref['std'].copy()
    for seed in d.SEEDS:
        with np.load(d.D24/f'formal/seed{seed}_fold0/READOUT.npz',allow_pickle=False) as value:
            d.need(np.array_equal(mean,value['mean']) and np.array_equal(std,value['std']),'Identical282-record EEG statistics across all seeds/experts')
    model=Strong(1024,'cuda:0').eval()
    torch.manual_seed(23);x=torch.randn(3,192,64,device='cuda:0');starts=torch.tensor([0,384,480],device='cuda:0')
    actual,z,p=model(x,starts,capture=True)
    # Independent existing D24 transform primitive, not a second trained decoder.
    with np.load(d.D24/'formal/seed1024_fold0/READOUT.npz',allow_pickle=False) as f:
        stats=[{key:f[f'{key}_{i}'].copy() for key in ['mean','std','constant']} for i in range(3)]
        fit=(stats,f['coef'].copy(),f['bias'].copy(),model.calibration)
    # The old anchor primitive consumes numpy native latents and calibrated predictions.
    # Direct NumPy arithmetic below also covers first4 fallback for arbitrary coordinates.
    zn=z.detach().cpu().numpy().astype(np.float64).reshape(3,-1)
    pn=model.calibration['a']*p.detach().cpu().numpy().astype(np.float64)+model.calibration['b']
    def norm(v,s):
        out=(v-s['mean'])/s['std'];out[:,s['constant']]=0;return out
    zz=norm(zn,stats[0]);features=np.concatenate((zz/np.sqrt(1536),norm(pn,stats[1])/np.sqrt(192),norm(zz**2,stats[2])/np.sqrt(1536)),axis=1)
    expected=pn+features@fit[1]+fit[2];expected[0]=pn[0]
    error=float(np.max(np.abs(actual.detach().cpu().numpy()-expected)))
    d.need(error<1e-8,'Fold loading bridge vs independent NumPy Ccap')
    model.train();pred=model(x,starts);loss=pred.square().mean();loss.backward()
    d.need(all(q.grad is not None and bool(torch.isfinite(q.grad).all()) for q in model.network.parameters()),'Fold bridge preserves differentiable full T')
    d.need(all(not v.requires_grad for v in model.buffers()),'Ccap/statistics remain frozen')
    return dict(passed=True,max_Ccap_difference=error,synthetic_native_windows=6,production_EEG_reads=0,optimizer_updates=0,
        parameters=3372617,dropout_training=any(m.training for m in model.modules() if isinstance(m,nn.Dropout)),gate_synthetic=g.synthetic())


def audit_saved_T_continuation():
    """One necessary V02 next-step replay under the predeclared coordinator rule.

    No formal optimizer, precision, training endpoint, or original failure changes.
    """
    p=d.frozen();job=next(j for j in p['jobs'] if j['key']=='T_PERSONAL_seed1024_sub-001')
    folder=d.ROOT/'engineering'/job['key'];middle=torch.load(folder/'ENGINEERING_BOUNDARY.pt',map_location='cpu',weights_only=True)
    reference=torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)
    old_protocol=d.sha(d.ROOT/'PROTOCOL_V01.json')
    d.need(middle['protocol_sha256']==reference['protocol_sha256']==old_protocol,'Original V01 states immutable')
    d.need(middle['updates']==1 and middle['next_step']==1 and reference['updates']==2,'Only originally observed immediate next batch')
    configure(1024,3*d.GIB);model=Strong(1024,'cuda:0');net=model.network
    sig=Signals(1024,'cuda:0',p['personal_train']['sub-001']);grid=t.Grid(p['personal_train']['sub-001'],sig)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.01)
    sched=w.scheduler(opt,wd.SETTINGS['personal'],grid.windows)
    net.load_state_dict(middle['model'],strict=True);opt.load_state_dict(middle['optimizer'])
    w.restore_scheduler(sched,unpack(middle['scheduler']));restore_rng(middle['RNG']);net.train()
    instant=dict(network=equal({k:v.detach().cpu() for k,v in net.state_dict().items()},middle['model']),
        Adam=equal(opt.state_dict(),middle['optimizer']),scheduler=equal(pack(w.scheduler_state(sched)),middle['scheduler']),RNG=equal(rng(),middle['RNG']))
    d.need(all(instant.values()),'Every loaded state exactly equals original boundary before next computation')
    opt.zero_grad(set_to_none=True);pred,yy,valid,account=t.physical_batch(model,grid,middle['next_step'])
    loss=t.mixed_loss(pred,yy,valid);loss.backward();opt.step();sched.batch_step()
    current=opt.state_dict();expected=reference['optimizer'];details=[]
    exact=dict(network=equal({k:v.detach().cpu() for k,v in net.state_dict().items()},reference['model']),
        loss=float(loss.detach())==(reference['partial_loss']-middle['partial_loss'])/(reference['partial_windows']-middle['partial_windows']),
        RNG=equal(rng(),reference['RNG']),scheduler=equal(pack(w.scheduler_state(sched)),reference['scheduler']),
        Adam_param_groups=equal(current['param_groups'],expected['param_groups']),Adam_structure=current['state'].keys()==expected['state'].keys())
    d.need(all(exact.values()),'Next-step network/loss/RNG/scheduler/Adam structure and hyperparameters remain exact')
    names={i:name for i,(name,_) in enumerate(net.named_parameters())}
    eps=float(np.finfo(np.float32).eps);subnormal=float(np.nextafter(np.float32(0),np.float32(1)))
    for key,values in current['state'].items():
        d.need(values.keys()==expected['state'][key].keys(),'Exact Adam field structure')
        for name,value in values.items():
            ref=expected['state'][key][name]
            if not(isinstance(value,torch.Tensor) and value.dtype==torch.float32 and name in ['exp_avg','exp_avg_sq','max_exp_avg_sq']):
                d.need(equal(value,ref),'Non-running-float32 Adam field exact: '+name);continue
            a=value.detach().cpu().numpy();b=ref.numpy()
            d.need(a.dtype==b.dtype and a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'Finite identical Adam moment metadata')
            diff=np.abs(a.astype(np.float64)-b.astype(np.float64));scale=np.maximum(np.abs(a.astype(np.float64)),np.abs(b.astype(np.float64)))
            bound=4*eps*scale+4*subnormal;passed=bool(np.all(diff<=bound))
            def ordered(x):
                bits=x.view(np.uint32).astype(np.int64);return np.where(bits&0x80000000,-(bits&0x7fffffff),bits)
            detail=dict(parameter=names[key],field=name,passed=passed,elements=int(a.size),different_elements=int(np.count_nonzero(diff)),
                original_minimum=float(b.min()),original_maximum=float(b.max()),replayed_minimum=float(a.min()),replayed_maximum=float(a.max()),
                maximum_absolute_difference=float(diff.max(initial=0)),maximum_relative_difference=float(np.max(np.divide(diff,scale,out=np.zeros_like(diff),where=scale>0),initial=0)),
                maximum_ULP=int(np.max(np.abs(ordered(a)-ordered(b)),initial=0)))
            details.append(detail)
    def cpu_state(obj):
        if isinstance(obj,torch.Tensor):return obj.detach().cpu()
        if isinstance(obj,dict):return {k:cpu_state(v) for k,v in obj.items()}
        if isinstance(obj,list):return [cpu_state(v) for v in obj]
        return obj
    moment_path=d.ROOT/'T_RESUME_MOMENTS_V02.pt'
    with moment_path.open('xb') as stream:torch.save(dict(original=expected,replayed=cpu_state(current)),stream)
    result=dict(passed=all(x['passed'] for x in details),acceptance='PASS_WITH_LIMITATION',instantaneous_exact=instant,next_step_exact=exact,
        criterion='Only float32 Adam running moments: abs(a-b)<=4*finfo(float32).eps*max(abs(a),abs(b))+4*smallest_positive_subnormal; all others exact',
        eps_float32=eps,smallest_positive_subnormal=subnormal,moments=details,
        optimizer_updates=1,formal_updates=0,CAL_VAL_reads=0,original_V01_strict_failed=True,
        source_sha256=d.sha(__file__),actual_TRAIN_records=sig.reads,process=d.identity(),
        moments_state_path=str(moment_path),moments_state_sha256=d.sha(moment_path),never_download_moments=True)
    d.write(d.ROOT/'T_RESUME_CHECK_V02.json',result)
    d.need(result['passed'],'Predeclared V02 Adam moment numerical bound; do not relax on failure')
    return result
