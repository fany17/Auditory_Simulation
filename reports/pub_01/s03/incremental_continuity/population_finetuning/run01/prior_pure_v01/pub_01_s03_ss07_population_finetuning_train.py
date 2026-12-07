"""D43 exact D27 FT operator on all426 TRAIN, with selected/last/minus1 evidence."""
import copy
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
import torch

import pub_01_s03_ss07_population_finetuning as d
sys.path.insert(0,str(d.OLD/'input_v04'))
import pub_01_s03_ss07_seawave_seen_data as olddata
import pub_01_s03_ss07_seawave_seen_model as model
import pub_01_s03_ss07_seawave_seen_train as oldtrain


def immutable(p,v):
    if p.exists():d.need(d.read(p)==v,'Existing immutable receipt agrees '+str(p))
    else:d.write(p,v)


def atomic(p,value):
    oldtrain.atomic_torch(p,value)


def guard(p):
    d.need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=p['worker_RSS_cap'],'Worker RSS cap')
    d.need(torch.cuda.max_memory_reserved()<=p['worker_GPU_cap'],'Worker actual CUDA reserved cap')
    d.need(d.tree_bytes()<=p['root_cap'],'Actual whole root capacity')


class Signals(olddata.Signals):
    def __init__(self,device,rows):
        super().__init__(device);self.allowed={r['record']:r for r in rows};self.reads=[]
    def raw(self,row):
        d.need(row['record'] in self.allowed and self.allowed[row['record']]==row,'Explicit original TRAIN/VAL allowlist before array open')
        self.reads.append(row['record']);return super().raw(row)


def evaluate(net,signals,rows,masks):
    blocks=[];predictions=[];calls=points=0
    def observe(n):
        nonlocal calls,points
        calls+=1;points+=n
    for row in rows:
        x,_=signals.on_device(row);_,y=signals.raw(row)
        prediction=model.continuous(net,x,call=observe)
        blocks.extend(model.record_scores(row,prediction,y,masks[row['record']]))
        predictions.append(prediction)
    result=model.aggregate(blocks)
    d.need(len(result['people'])==49 and len(blocks)==752 and (calls,points)==(752,3109389),'Fixed full VAL support and calls')
    return result,calls,points,predictions


def baseline_bridge(result,reference,p):
    a={(b['record'],b['start']):b for b in result['blocks']};b={(b['record'],b['start']):b for b in reference['blocks']}
    d.need(len(a)==len(b)==752 and a.keys()==b.keys(),'Original initial reference exact block keys')
    checks=[]
    for key,actual in a.items():
        ref=b[key];d.need(actual['samples']==ref['samples'] and actual['subject']==ref['subject'],'Exact old support/person')
        dr=abs(actual['r']-ref['r']);dm=abs(actual['MSE']-ref['MSE'])
        d.need(dr<=p['baseline_r_atol'] and dm<=p['baseline_MSE_atol'],'Predeclared original initial block reproduction '+str(key))
        checks.append(dict(record=key[0],start=key[1],r_difference=dr,MSE_difference=dm))
    return dict(passed=True,blocks=752,maximum_r_difference=max(x['r_difference'] for x in checks),maximum_MSE_difference=max(x['MSE_difference'] for x in checks),checks=checks)


def initial_state(p,seed):
    return dict(protocol_sha256=d.sha(d.PROTOCOL),seed=seed,initial_sha256=p['initial'][str(seed)]['sha256'],
        epoch=0,next_step=0,last_completed_epoch=-1,updates=0,partial_loss=0.,partial_windows=0,history=[],stale=0,
        best=None,best_score=None,best_epoch=None,best_metrics=None,initial_metrics=None,last_metrics=None,
        VAL_calls=0,VAL_input_points=0,VAL_passes=0,wall_prior=0.,CPU_prior=0.,accessed_records=[],record_read_count=0,
        checkpoint_write_seconds=0.,checkpoint_bytes_written=0,attempts=[],maximum_RSS=0,maximum_CUDA=0,last_batch=0,last_cache=None,best_cache=None)


def fit(seed,attempt,resume):
    entry_wall=time.monotonic();entry_cpu=time.process_time()
    p=d.frozen();inv=d.read(d.OLD/'INVENTORY.json');rows=inv['phase_records'];train=rows['train'];val=rows['val']
    folder=d.ROOT/'fits'/f'seed{seed}';file=folder/'CURRENT.pt'
    oldtrain.configure(seed,4,'cuda');torch.cuda.set_per_process_memory_fraction(p['worker_GPU_cap']/torch.cuda.get_device_properties(0).total_memory,0)
    signals=Signals('cuda',train+val)
    for j,row in enumerate(train+val):
        signals.on_device(row)
        if j%32==0:guard(p)
    payload_bytes=sum(x.numel()*x.element_size()+y.numel()*y.element_size() for x,y in signals.records.values())
    d.need(len(signals.records)==475 and payload_bytes==p['full_GPU_cache_bytes'],'Actually complete475 original GPU cache before third admission')
    grid=olddata.Windows(train,signals,p['settings'])
    d.need((grid.windows,grid.batches)==(4013433,501680),'Original full training geometry')
    masks={r['record']:[] for r in val}
    for b in d.read(olddata.MASK)['blocks']:
        if b['record'] in masks:masks[b['record']].append(b)
    net=model.model(.65).cuda();net.load_state_dict(torch.load(p['initial'][str(seed)]['path'],map_location='cpu',weights_only=True),strict=True)
    d.need(sum(q.numel() for q in net.parameters())==150433,'Unchanged full Small model')
    opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.01);sched=model.scheduler(opt,p['settings'],grid.windows)
    state=initial_state(p,seed);loaded=None
    if resume:
        d.need(file.exists(),'No restart from SELECTED or missing CURRENT')
        loaded=torch.load(file,map_location='cpu',weights_only=True)
        d.need(all(loaded[k]==state[k] for k in ['protocol_sha256','seed','initial_sha256']),'Same actual checkpoint identity')
        oldtrain.recover(loaded,net,opt,sched,'cuda')
        state.update({k:loaded[k] for k in state})
        for cache in [state['last_cache'],state['best_cache']]:
            if cache:d.need(d.sha(folder/cache['name'])==cache['sha256'],'Current-referenced prediction bank exact identity')
        side=folder/'CHECKPOINT_IO.json'
        if side.exists():
            io=d.read(side)
            if io['updates']==state['updates']:
                state['checkpoint_write_seconds']=io['seconds'];state['checkpoint_bytes_written']=io['bytes']
        d.need(state['updates']==state['epoch']*grid.batches+state['next_step'],'Committed update/cursor consistency')
        d.need(state['last_completed_epoch']==len(state['history'])-1 and state['epoch']==len(state['history']),'Completed and next epochs distinct')
        d.need(0<=state['next_step']<=grid.batches,'Legal next-step cursor')
        for h in state['history']:immutable(folder/f"EPOCH_{h['epoch']:03}.json",h)
    else:d.need(not file.exists(),'Fresh fit cannot overwrite CURRENT')
    wall=entry_wall;cpu=entry_cpu;prior_wall=state['wall_prior'];prior_cpu=state['CPU_prior'];prior_reads=state['record_read_count']
    state['attempts'].append(dict(process=d.identity(),attempt=str(attempt),resume=resume,start_updates=state['updates'],
        prior_interruption_uncommitted_optimizer_updates_range=[0,2048] if resume else [0,0],
        prior_interruption_uncommitted_VAL_passes_range=[0,1] if resume else [0,0],
        note='Resume tail unknown, not additional committed scientific updates; no automatic replay claim'))
    def persist():
        state.update(wall_prior=prior_wall+time.monotonic()-wall,CPU_prior=prior_cpu+time.process_time()-cpu,
            accessed_records=sorted(set(state['accessed_records'])|set(signals.reads)),record_read_count=prior_reads+len(signals.reads),
            maximum_RSS=max(state['maximum_RSS'],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
            maximum_CUDA=max(state['maximum_CUDA'],torch.cuda.max_memory_reserved()))
        # Same state/Adam/scheduler/RNG representation as the validated original W.
        payload=dict(state,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=model.scheduler_state(sched),rng=oldtrain.snapshot_rng('cuda'))
        begin=time.monotonic();atomic(file,payload);elapsed=time.monotonic()-begin
        d.need(file.stat().st_size<=p['CURRENT_cap'],'Actual CURRENT16MiB boundary; retain oversized evidence on failure')
        state['checkpoint_write_seconds']+=elapsed;state['checkpoint_bytes_written']+=file.stat().st_size
        d.write(folder/'CHECKPOINT_IO.json',dict(updates=state['updates'],seconds=state['checkpoint_write_seconds'],bytes=state['checkpoint_bytes_written']),live=True)
    def progress():
        d.write(folder/'PROGRESS.json',dict(process=d.identity(),complete_GPU_cache_records=len(signals.records),cache_bytes=payload_bytes,
            updates=state['updates'],epoch=state['epoch'],next_step=state['next_step'],last_completed_epoch=state['last_completed_epoch'],
            CUDA_reserved=torch.cuda.max_memory_reserved(),RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),live=True)
    def best_cache():
        bank=1-state['best_cache']['bank'] if state['best_cache'] else 0
        dest=folder/f'BEST_BANK_{bank}.npz';temp=dest.with_name(dest.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
        with (folder/state['last_cache']['name']).open('rb') as src,temp.open('xb') as dst:
            shutil.copyfileobj(src,dst,1<<20);dst.flush();os.fsync(dst.fileno())
        temp.replace(dest)
        state['best_cache']=dict(name=dest.name,bank=bank,sha256=d.sha(dest),bytes=dest.stat().st_size)
    def score():
        result,calls,points,predictions=evaluate(net,signals,val,masks)
        bank=1-state['last_cache']['bank'] if state['last_cache'] else 0
        path=folder/f'VAL_BANK_{bank}.npz';temp=path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
        with temp.open('xb') as f:
            np.savez(f,**{f'p{i:03}':a for i,a in enumerate(predictions)});f.flush();os.fsync(f.fileno())
        temp.replace(path)
        state['last_cache']=dict(name=path.name,bank=bank,sha256=d.sha(path),bytes=path.stat().st_size)
        state['VAL_calls']+=calls;state['VAL_input_points']+=points;state['VAL_passes']+=1
        d.need(state['VAL_passes']<=31,'Perfit validation cap');return result
    d.write(attempt/'STARTED.json',dict(process=d.identity(),protocol_sha256=d.sha(d.PROTOCOL),seed=seed,resume=resume,
        complete_GPU_cache_records=len(signals.records),GPU_cache_bytes=payload_bytes,parameters=150433,
        TF32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32),current_updates=state['updates']))
    if state['best_epoch'] is None:
        result=score();bridge=baseline_bridge(result,d.read(p['initial'][str(seed)]['reference']),p)
        immutable(folder/'BASELINE_BRIDGE.json',bridge);immutable(folder/'MINUS1_VAL.json',result)
        state.update(initial_metrics=result,last_metrics=result,best_metrics=result,best=oldtrain.clone(net),best_epoch=-1,best_score=result['r'])
        best_cache();persist()
    progress()
    while state['epoch']<30 and state['stale']<5:
        epoch=state['epoch'];net.train()
        if state['next_step']==0:sched.step()
        for step in range(state['next_step'],grid.batches):
            x,y=grid.batch(step);opt.zero_grad(set_to_none=True);loss=model.objective('personal',net(x),y)
            d.need(bool(torch.isfinite(loss).item()),'Finite original mixed FT objective')
            loss.backward()
            grads=[q.grad for q in net.parameters() if q.grad is not None]
            d.need(len(grads)==len(list(net.parameters())),'Every original trainable parameter receives gradient')
            norms=torch._foreach_norm(grads,2)
            d.need(bool(torch.isfinite(torch.linalg.vector_norm(torch.stack(norms))).item()),'Finite gradient norm (no clipping or gradient mutation)')
            opt.step();sched.batch_step()
            state['last_batch']=len(x);state['updates']+=1;state['next_step']=step+1;state['partial_windows']+=len(x);state['partial_loss']+=float(loss.detach())*len(x)
            if state['updates']%100==0:progress()
            if state['updates']%2048==0:guard(p);persist()
        d.need(state['partial_windows']==grid.windows and state['next_step']==grid.batches and state['last_batch']==1,'Complete unchanged dense pass/tail')
        result=score()
        if result['r']>state['best_score']:
            state.update(best=oldtrain.clone(net),best_score=result['r'],best_epoch=epoch,best_metrics=result,stale=0);best_cache()
        else:state['stale']+=1
        h=dict(epoch=epoch,updates=state['updates'],windows=grid.windows,target_presentations=grid.windows*512,
            train_objective=state['partial_loss']/grid.windows,r=result['r'],MSE=result['MSE'],stale=state['stale'],
            selected_epoch=state['best_epoch'],VAL_calls=752,VAL_input_points=3109389,
            worker_seconds=prior_wall+time.monotonic()-wall)
        state['history'].append(h);state.update(epoch=epoch+1,last_completed_epoch=epoch,next_step=0,partial_loss=0.,partial_windows=0,last_metrics=result)
        persist();immutable(folder/f'EPOCH_{epoch:03}.json',h);progress();guard(p)
        print(json.dumps(h),flush=True)
    persist()
    d.need(state['updates']==len(state['history'])*grid.batches and state['next_step']==0,'Final completed scientific cursor')
    for name,value in [('SELECTED.pt',state['best']),('FINAL.pt',oldtrain.clone(net))]:
        path=folder/name
        if path.exists():
            prior=torch.load(path,map_location='cpu',weights_only=True);d.need(prior.keys()==value.keys() and all(torch.equal(prior[k],v) for k,v in value.items()),'Existing final deployable exact agreement')
        else:atomic(path,value)
    immutable(folder/'SELECTED_VAL.json',state['best_metrics']);immutable(folder/'FINAL_VAL.json',state['last_metrics'])
    for label,key in [('SELECTED','best_cache'),('FINAL','last_cache')]:
        immutable(folder/(label+'_CACHE.json'),dict(state[key],records=[dict(record=r['record'],key=f'p{i:03}',common_samples=r['common_samples']) for i,r in enumerate(val)]))
    d.need(set(state['accessed_records'])=={r['record'] for r in train+val},'Complete cumulative actual475record access')
    done=dict(passed=True,seed=seed,protocol_sha256=d.sha(d.PROTOCOL),initial_sha256=state['initial_sha256'],selected_epoch=state['best_epoch'],
        selected_r=state['best_score'],selected_MSE=state['best_metrics']['MSE'],initial_r=state['initial_metrics']['r'],initial_MSE=state['initial_metrics']['MSE'],
        final_r=state['last_metrics']['r'],final_MSE=state['last_metrics']['MSE'],updates=state['updates'],complete_epochs=len(state['history']),
        last_completed_epoch=state['last_completed_epoch'],next_epoch=state['epoch'],next_step=state['next_step'],stale=state['stale'],
        train_windows=grid.windows*len(state['history']),target_presentations=grid.windows*512*len(state['history']),
        VAL_calls=state['VAL_calls'],VAL_input_points=state['VAL_input_points'],VAL_passes=state['VAL_passes'],
        selected_sha256=d.sha(folder/'SELECTED.pt'),final_sha256=d.sha(folder/'FINAL.pt'),CURRENT_sha256=d.sha(file),CURRENT_bytes=file.stat().st_size,
        wall_seconds=prior_wall+time.monotonic()-wall,CPU_seconds=prior_cpu+time.process_time()-cpu,
        maximum_RSS=state['maximum_RSS'],maximum_CUDA=state['maximum_CUDA'],
        checkpoint_write_seconds=state['checkpoint_write_seconds'],checkpoint_bytes_written=state['checkpoint_bytes_written'],
        attempts=state['attempts'],accessed_records=state['accessed_records'],record_read_count=state['record_read_count'],
        process=d.identity(),population_global_FT=True,old_test_reads=0,external_reads=0)
    immutable(folder/'COMPLETED.json',done);print(json.dumps(done),flush=True)
