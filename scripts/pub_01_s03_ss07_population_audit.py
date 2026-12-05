"""D43 independent saved-state, full physical-cache scores and finite EEG spot audit.

Only 2203. No production trainer import, optimization or whole EEG replay.
Prepare reads metadata only; execution requires all three original fits and true exits.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_population_finetuning_20261203'
OLD=BASE/'s03_seawave_seen_reference_20261106'
OUT=ROOT/'coordinator_audit_v01'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
MASK=HOME/'s03_incremental_continuity_20261101/block_eligibility/val.json'
NORM=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
AUTHOR=OLD/'author/EEGWaveRegressor.py'
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
SEEDS=(1024,2026,31415)
ATOL,RTOL=2e-12,2e-11
CHECKS=0
MAXIMUM=0.

def need(ok,why):
    global CHECKS
    CHECKS+=1
    if not ok:raise AssertionError(why)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def write(p,v):
    need(Path(p).is_relative_to(OUT),'Only independent audit receipts writable')
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def identity(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid)
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int((p/'stat').read_text().rsplit(')',1)[1].split()[19]))
def equal(a,b,label):
    global MAXIMUM
    if isinstance(b,float):
        need(math.isfinite(float(a)) and math.isfinite(b),label+' finite');e=abs(float(a)-b);MAXIMUM=max(MAXIMUM,e)
        need(e<=ATOL+RTOL*abs(b),label)
    else:need(a==b,label)
def mean(xs):
    xs=list(xs);need(bool(xs),'Nonempty average');return math.fsum(xs)/len(xs)

def prepare():
    p=read(ROOT/'PROTOCOL_V02.json');h=sha(ROOT/'PROTOCOL_V02.json')
    need(h==read(ROOT/'FROZEN_V02.json')['protocol_sha256'] and not (ROOT/'COMPLETED.json').exists(),'Before complete final results')
    inv=read(OLD/'INVENTORY.json');val=inv['phase_records']['val']
    need(sha(OLD/'INVENTORY.json')=='9f9ccde5d9645213ce88adba6833ccba8ea3a4c685871ab18c7d55dc612f8732','Original cohort')
    need(p['seeds']==list(SEEDS) and p['scientific_update_cap']==45151200,'Exact approved three-fit scope')
    for q in (MASK,NORM,AUTHOR):need(str(q) in p['sources'] and sha(q)==p['sources'][str(q)],'Previously frozen scientific dependency')
    OUT.mkdir(exist_ok=False)
    write(OUT/'FROZEN.json',dict(protocol_sha256=h,sources={str(q):sha(q) for q in [Path(__file__),MASK,NORM,AUTHOR,OLD/'INVENTORY.json']},
        score_atol=ATOL,score_rtol=RTOL,NN_atol=1e-6,NN_rtol=1e-5,spot_record=val[0]['record'],spot_output=[0,4096],spot_input=[0,4220],
        maximum_NN_calls=6,maximum_NN_input_times=25320,cache_score_blocks=4512,cache_score_people=294,minus1_saved_blocks=2256,
        fit_optimizer_updates=0,recalibration=0,full_EEG_replay=False,real_arrays_decoded_at_prepare=0,
        CPU_cores=[0,1,2,3],RSS_cap=4*1024**3,CUDA_cap=4*1024**3,wall_cap=300,root_cap=32*1024**2))
    print(json.dumps(read(OUT/'FROZEN.json')))

def bindings():
    f=read(OUT/'FROZEN.json');need(sha(ROOT/'PROTOCOL_V02.json')==f['protocol_sha256'],'Scientific protocol fixed')
    for q,h in f['sources'].items():need(sha(q)==h,'Independent frozen source/input '+q)
    return read(ROOT/'PROTOCOL_V02.json'),f

def saved_scores(value,val,masks,predictions=None,targets=None):
    """Independent two-pass centered correlation and equal-person aggregation."""
    import numpy as np
    idx={(b['record'],b['start']):b for b in value['blocks']};need(len(idx)==len(value['blocks'])==752,'Complete unique scored blocks')
    people=defaultdict(list);used=set()
    for i,row in enumerate(val):
        n=row['common_samples'];stop=((n-192)//96)*96+191
        if predictions is not None:
            pred=predictions[f'p{i:03}'];need(pred.shape==(n,) and pred.dtype==np.float64 and np.isfinite(pred).all(),'Finite full physical prediction')
            path=row['envelope_path']
            if path not in targets:targets[path]=np.load(path,mmap_mode='r',allow_pickle=False).reshape(-1)
            y=targets[path]
        for b in masks[row['record']]:
            if not b['eligible']:continue
            key=row['record'],b['start'];need(key in idx and key not in used,'Exact original unique support');used.add(key);got=idx[key]
            first,last=max(1,b['start']),min(stop,b['start']+3840)
            need(last-first==b['samples']==got['samples'] and got['subject']==row['subject'] and got['source_family']==row['source_family'],'Original person/family/sample coordinates')
            rr,mm=float(got['r']),float(got['MSE']);need(math.isfinite(rr) and math.isfinite(mm) and abs(rr)<=1.000000000001 and mm>=0,'Valid saved scores')
            if predictions is not None:
                x=np.asarray(pred[first:last],np.float64);yy=np.asarray(y[first:last],np.float64)
                dx=x-np.mean(x);dy=yy-np.mean(yy);den=np.linalg.norm(dx)*np.linalg.norm(dy)
                need(den>0 and np.isfinite(yy).all(),'Defined original correlation')
                rr=float(np.sum(dx*dy)/den);mm=float(np.sum(np.square(x-yy))/(last-first))
                equal(rr,got['r'],'Independent block r');equal(mm,got['MSE'],'Independent block MSE')
            people[row['subject']].append((rr,mm))
    need(used==idx.keys() and len(people)==49,'All original blocks and49 people')
    actual={r['subject']:r for r in value['people']};need(len(actual)==len(value['people'])==49 and actual.keys()==people.keys(),'All saved person rows')
    aggregates=[]
    for person,items in people.items():
        r=mean(x[0] for x in items);m=mean(x[1] for x in items);need(actual[person]['blocks']==len(items),'Person block count')
        equal(r,actual[person]['r'],'Independent person r');equal(m,actual[person]['MSE'],'Independent person MSE');aggregates.append((r,m))
    rr,mm=mean(x[0] for x in aggregates),mean(x[1] for x in aggregates)
    equal(rr,value['r'],'Independent macro r');equal(mm,value['MSE'],'Independent macro MSE')
    return dict(r=rr,MSE=mm)

def tensors(a,b,label):
    import torch
    need(a.keys()==b.keys(),label+' exact keys')
    for key,value in a.items():need(torch.equal(value,b[key]),label+'/'+key)

def run():
    p,f=bindings();done=read(ROOT/'COMPLETED.json');need(done['passed'] and read(ROOT/'EXIT.json')['exit_code']==0,'Original complete three-fit matrix')
    supers=[read(q) for q in ROOT.glob('SUPERVISOR_EXIT_*.json')];need(any(q['exit_code']==0 and q['all_true_Popen_wait'] for q in supers),'Original parent recorded true waits')
    need(os.environ['CUDA_VISIBLE_DEVICES']==GPU and sorted(os.sched_getaffinity(0))==f['CPU_cores'],'Independent actual execution resources')
    write(OUT/'STARTED.json',dict(**identity(),protocol_sha256=f['protocol_sha256']))
    start=time.monotonic();cpu=time.process_time()
    import numpy as np
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(f['CUDA_cap']/torch.cuda.get_device_properties(0).total_memory)
    for q,h in p['sources'].items():need(sha(q)==h,'All frozen production dependencies')
    for q,s in p['inputs'].items():need(stamp(q)==s,'Original existing input unchanged')
    inv=read(OLD/'INVENTORY.json');val=inv['phase_records']['val'];train=inv['phase_records']['train'];masks=defaultdict(list)
    for b in read(MASK)['blocks']:
        if b['record'] in {r['record'] for r in val}:masks[b['record']].append(b)
    targets={};results=[];states=[];spots=[];updates=passes=0;NN=0
    for seed in SEEDS:
        folder=ROOT/'fits'/f'seed{seed}';d=read(folder/'COMPLETED.json')
        need(d['passed'] and d['seed']==seed and d['protocol_sha256']==f['protocol_sha256'],'Completed fit identity')
        exits=[read(q) for q in (folder/'attempts').glob('*/EXIT.json')]
        need(any(x['exit_code']==0 and x['true_Popen_wait'] and all(x[k]==v for k,v in d['process'].items()) for x in exits),'Actual matching child exit0')
        for label,key in [('CURRENT','CURRENT_sha256'),('SELECTED','selected_sha256'),('FINAL','final_sha256')]:need(sha(folder/(label+'.pt'))==d[key],'Actual saved state byte binding')
        state=torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)
        selected=torch.load(folder/'SELECTED.pt',map_location='cpu',weights_only=True);final=torch.load(folder/'FINAL.pt',map_location='cpu',weights_only=True)
        tensors(state['best'],selected,'CURRENT best equals selected');tensors(state['model'],final,'CURRENT model equals final')
        need(sum(v.numel() for v in final.values())==150433 and all(torch.isfinite(v).all().item() for v in final.values()),'Entire unchanged finite Small state')
        h=state['history'];n=len(h);need(5<=n<=30 and n==d['complete_epochs'] and d['updates']==n*501680==state['updates'],'Full committed population updates')
        need(state['epoch']==d['next_epoch']==n and state['last_completed_epoch']==d['last_completed_epoch']==n-1 and state['next_step']==d['next_step']==0,'True completed and next cursors')
        base=read(folder/'MINUS1_VAL.json');saved_scores(base,val,masks)
        ref=read(p['initial'][str(seed)]['reference']);need(len(ref['blocks'])==len(base['blocks'])==752,'Original initial full reference')
        refs={(b['record'],b['start']):b for b in ref['blocks']}
        for b in base['blocks']:
            rb=refs[b['record'],b['start']];need(b['samples']==rb['samples'] and abs(b['r']-rb['r'])<=p['baseline_r_atol'] and abs(b['MSE']-rb['MSE'])<=p['baseline_MSE_atol'],'Original frozen baseline reproduction gate')
        need(state['initial_metrics']==base,'Same saved initial complete metrics')
        best,epoch,stale=base['r'],-1,0
        for i,row in enumerate(h):
            need(stale<5 and row==read(folder/f'EPOCH_{i:03}.json') and row['epoch']==i,'No training after prior patience stop; exact epoch receipt')
            need(row['updates']==(i+1)*501680 and row['windows']==4013433 and row['target_presentations']==2054877696,'Complete unchanged epoch budget')
            need(all(math.isfinite(row[k]) for k in ['r','MSE','train_objective']),'Finite entire trajectory')
            if row['r']>best:best,epoch,stale=row['r'],i,0
            else:stale+=1
            need(row['selected_epoch']==epoch and row['stale']==stale,'Strict actual macro-r selection including minus1')
        need(stale==state['stale']==d['stale'] and (n==30 or stale==5) and epoch==state['best_epoch']==d['selected_epoch'],'True final stop and selected epoch')
        equal(best,state['best_score'],'Selected score');equal(best,d['selected_r'],'Completed selected score')
        if epoch==-1:
            origin=p['initial'][str(seed)];need(sha(origin['path'])==origin['sha256'],'Original minus1 weight bytes')
            tensors(selected,torch.load(origin['path'],map_location='cpu',weights_only=True),'Minus1 selected exact original tensor')
        need(state['partial_windows']==0 and state['partial_loss']==0 and state['last_batch']==1,'No fictitious unfinished training')
        opt=state['optimizer'];need(len(opt['state'])==len(final),'All trainable Adam states')
        for a in opt['state'].values():
            need(float(a['step'])==d['updates'],'Every actual Adam update count')
            need(torch.isfinite(a['exp_avg']).all().item() and torch.isfinite(a['exp_avg_sq']).all().item(),'Finite Adam moments')
        sched=state['scheduler'];need(sched['last_epoch']==n-1 and sched['iteration']==501681 and sched['total_iterations']==n*501681,'Exact scheduler epoch/batch counters')
        need(sched['base_lrs']==[1e-5] and sched['base_weight_decays']==[.01] and sched['min_lrs']==[1e-7] and sched['epoch_size']==4013433 and sched['batch_size']==8,'Unchanged scheduler basis')
        expected=torch.linspace(0,1,501681).tolist();need(sched['batch_increments']==expected,'Entire original scheduler increment table')
        period,te,restarts=10,-1,0
        for _ in range(n):
            te+=1
            if te>=period:period=math.ceil(period*1.2);te=0;restarts+=1
        need((sched['restart_period'],sched['t_epoch'],sched['restarts'])==(period,te,restarts),'Independent cycle boundaries')
        eta=.5*(1+math.cos(math.pi*(te+1)/period));group=opt['param_groups'][0]
        equal(group['lr'],1e-7+(1e-5-1e-7)*eta,'Independent final scheduled LR');equal(group['weight_decay'],.01*eta*math.sqrt(8/(4013433*period)),'Independent scheduled WD')
        need(d['VAL_passes']==state['VAL_passes']==n+1 and d['VAL_calls']==state['VAL_calls']==(n+1)*752 and d['VAL_input_points']==state['VAL_input_points']==(n+1)*3109389,'Actual full validation cost')
        need(set(d['accessed_records'])==set(state['accessed_records'])=={r['record'] for r in train+val} and len(d['accessed_records'])==475,'Exact permitted input access set')
        need(d['train_windows']==n*4013433 and d['target_presentations']==n*2054877696,'Full training sample presentations')
        need(state['seed']==seed and state['protocol_sha256']==f['protocol_sha256'] and state['initial_sha256']==p['initial'][str(seed)]['sha256'],'Saved protocol/seed/start binding')
        need(set(state['rng'])=={'python','numpy','torch','CUDA'} and isinstance(state['rng']['python'],tuple) and state['rng']['numpy'][0]=='MT19937' and state['rng']['numpy'][1].shape==(624,) and all(isinstance(state['rng'][k],torch.Tensor) and state['rng'][k].dtype==torch.uint8 and state['rng'][k].numel()>0 for k in ['torch','CUDA']),'Saved complete Python/NumPy/CPU/CUDA RNG material')
        need(d['CURRENT_bytes']==(folder/'CURRENT.pt').stat().st_size<=p['CURRENT_cap'],'RNG material and actual checkpoint bound')
        for label,key in [('SELECTED','best_cache'),('FINAL','last_cache')]:
            man=read(folder/(label+'_CACHE.json'));need(all(man[k]==v for k,v in state[key].items()),'Actual CURRENT prediction bank reference')
            path=folder/man['name'];need(path.parent==folder and sha(path)==man['sha256'] and path.stat().st_size==man['bytes'],'Full prediction bank byte identity')
            need(man['records']==[dict(record=r['record'],key=f'p{i:03}',common_samples=r['common_samples']) for i,r in enumerate(val)],'Exact ordered cache coordinates')
            scores=read(folder/(label+'_VAL.json'))
            need(scores==state['best_metrics' if label=='SELECTED' else 'last_metrics'],'State score evidence agrees')
            with np.load(path,allow_pickle=False) as cache:
                need(set(cache.files)=={f'p{i:03}' for i in range(49)},'All49 cache arrays')
                rr=saved_scores(scores,val,masks,cache,targets)
                spots.append(dict(seed=seed,label=label,weight=str(folder/(label+'.pt')),sha256=d['selected_sha256' if label=='SELECTED' else 'final_sha256'],prediction=cache['p000'][:4096].copy()))
            for k,v in rr.items():equal(d[('selected_' if label=='SELECTED' else 'final_')+k],v,'Completed cache score '+k)
            results.append(dict(seed=seed,role=label,selected_epoch=epoch if label=='SELECTED' else n-1,**rr))
        for k in ['r','MSE']:
            equal(d['initial_'+k],base[k],'Completed initial '+k);equal(d['final_'+k],h[-1][k],'Final trajectory '+k)
        updates+=d['updates'];passes+=d['VAL_passes'];states.append(dict(seed=seed,epochs=n,updates=d['updates'],selected_epoch=epoch,stale=stale,attempts=len(d['attempts'])))
        del state,selected,final,opt,sched,expected
    need(updates==done['updates']<=45151200 and passes*752==done['VAL_calls'] and passes*3109389==done['VAL_input_points'],'Entire matrix costs')
    write(OUT/'SAVED_AND_CACHE_CHECK.json',dict(passed=True,checks=CHECKS,max_abs=MAXIMUM,states=states,results=results,blocks=4512,people_rows=294,minus1_saved_blocks=2256))
    # Single predeclared original VAL EEG record, exact first native core; no full-record replay.
    row=val[0];need(row['record']==f['spot_record'] and row['common_samples']>=4220,'Frozen EEG spot coordinates')
    raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);eeg=raw.T if raw.shape[0]==64 else raw
    with np.load(NORM,allow_pickle=False) as norm:mu,sd=norm['mean'].copy(),norm['std'].copy()
    x=torch.from_numpy(np.ascontiguousarray(((np.asarray(eeg[:4220],np.float32)-mu)/sd).astype(np.float32).T)).cuda()
    spec=importlib.util.spec_from_file_location('immutable_author_W_pointcheck',AUTHOR);author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    seen={};spot_results=[]
    for s in spots:
        if s['sha256'] not in seen:
            net=author.WaveNet_regressor(64,32,32,1,20,5,.65).cuda().eval();net.load_state_dict(torch.load(s['weight'],map_location='cpu',weights_only=True),strict=True)
            with torch.no_grad():
                a=net.init_conv(x[None]);a=net.residual_layer(a);a=net.final_conv[0](a);a=net.final_conv[1](a);a=net.final_conv[2](a)
            seen[s['sha256']]=a[0,0,:4096].cpu().numpy().astype(np.float64);NN+=1;del net,a;torch.cuda.empty_cache()
        output=seen[s['sha256']];error=float(np.max(abs(output-s['prediction'])))
        need(np.allclose(output,s['prediction'],atol=f['NN_atol'],rtol=f['NN_rtol']),'Frozen finite manual author forward waveform gate')
        spot_results.append(dict(seed=s['seed'],role=s['label'],weight_sha256=s['sha256'],max_abs=error))
    need(NN<=6 and NN*4220<=25320,'Predeclared bounded NN evidence, no refit')
    need(time.monotonic()-start<300 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<f['RSS_cap'] and torch.cuda.max_memory_reserved()<f['CUDA_cap'],'Actual audit resource bounds')
    bindings();write(OUT/'COMPLETED.json',dict(passed=True,protocol_sha256=f['protocol_sha256'],checks=CHECKS,max_abs=MAXIMUM,states=states,results=results,
        blocks=4512,people_rows=294,original_target_files=len(targets),EEG_records=1,NN_calls=NN,NN_input_times=NN*4220,NN_spots=spot_results,
        full_EEG_replay=False,optimizer_updates=0,recalibration=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
        RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_reserved=torch.cuda.max_memory_reserved()))
    print(json.dumps(read(OUT/'COMPLETED.json')))

def launch():
    bindings();need(not (OUT/'PROCESS.json').exists(),'Sole audit attempt')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    need(not any(s.startswith(GPU) for s in clients.splitlines()),'Designated audit GPU idle')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,__file__,'supervise'],env=env,stdout=(OUT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    write(OUT/'PROCESS.json',identity(child.pid));print(json.dumps(read(OUT/'PROCESS.json')))
def supervise():
    os.sched_setaffinity(0,[0,1,2,3]);child=subprocess.Popen([str(PYTHON),'-B',__file__,'run'],stdout=(OUT/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    ident=identity(child.pid);write(OUT/'WORKER_PROCESS.json',ident);start=time.monotonic()
    def stop(sig,frame):raise RuntimeError('Audit supervisor signal '+str(sig))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            need(time.monotonic()-start<300,'Audit wall300s bound')
            try:
                rss=int(next(s.split()[1] for s in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if s.startswith('VmRSS:')))*1024
                need(rss<4*1024**3,'Audit RSS4GiB bound')
            except (FileNotFoundError,StopIteration):pass
            time.sleep(.2)
        code=child.wait();write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start));need(code==0,'Actual independent audit exit0')
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (OUT/'EXIT.json').exists():write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start))
        write(OUT/'FAILURE.json',dict(error=error));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','run']);args=parser.parse_args();globals()[args.action]()
