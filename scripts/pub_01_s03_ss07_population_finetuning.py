"""D43 stdlib admission and sole three-fit population FT queue."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_population_finetuning_20261203'
OLD=BASE/'s03_seawave_seen_reference_20261106'
D33=BASE/'s03_source_held_reliability_20261130'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
PROTOCOL=ROOT/'PROTOCOL_V02.json'
GPUS=['GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba']
SEEDS=[1024,2026,31415]
NAMES=['pub_01_s03_ss07_population_finetuning'+x+'.py' for x in ['', '_train','_synthetic']]
GIB=1024**3

def need(ok,why):
    if not ok:raise RuntimeError(why)

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def stamp(p):
    x=Path(p).stat();return dict(bytes=x.st_size,mtime_ns=x.st_mtime_ns)
def write(p,value,live=False):
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D43 root writable')
    temp=p.with_name(p.name+'.'+str(os.getpid())+'.writing') if live else p
    with temp.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:temp.replace(p)
def identity(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid)
    x=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(x[19]))
def tree_bytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total

def prepare():
    need(not (ROOT/'PREPARED_V02.json').exists(),'Immutable preparation')
    inv=read(OLD/'INVENTORY.json');prior=read(OLD/'PROTOCOL_V04.json')
    need(sha(OLD/'INVENTORY.json')==prior['inventory_sha256'],'D27 frozen cohort')
    sources={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES}
    for p,digest in prior['sources'].items():
        need(sha(p)==digest,'Original D27 source/config changed '+p);sources[p]=digest
    for p in [ROOT/'COORDINATOR_DECISION.md',ROOT/'FEASIBILITY.json',OLD/'PROTOCOL_V04.json',OLD/'INVENTORY.json',
        OLD/'report01/FIT_COSTS.json',D33/'engineering/W_INITIAL_seed1024/RESUME_CHECK.json',
        D33/'engineering/W_PERSONAL_seed1024_sub-001/RESUME_CHECK.json']:
        sources[str(p)]=sha(p)
    for path in [D33/'engineering/W_INITIAL_seed1024/RESUME_CHECK.json',D33/'engineering/W_PERSONAL_seed1024_sub-001/RESUME_CHECK.json']:
        need(read(path)['passed'],'Preserved actual W continuation evidence')
    inputs={}
    for path,expected in inv['inputs'].items():
        need(stamp(path)==expected,'Original TRAIN/VAL/norm stamp '+path);inputs[path]=expected
    # Small original norm is hashed; no EEG/target array content rehash.
    norm=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
    sources[str(norm)]=sha(norm)
    assets={}
    for seed in SEEDS:
        folder=OLD/'formal'/f'seed{seed}'/'initial';v=read(folder/'COMPLETED.json');p=folder/'SELECTED.pt'
        need(v['passed'] and v['selected_epoch'] in [76,103] and sha(p)==v['selected_sha256'],'Actual original shared weight byte identity')
        inputs[str(p)]=stamp(p)
        for q in [folder/'COMPLETED.json',folder/'SELECTED_VAL.json']:sources[str(q)]=sha(q)
        assets[str(seed)]=dict(path=str(p),sha256=v['selected_sha256'],selected_epoch=v['selected_epoch'],reference=str(folder/'SELECTED_VAL.json'))
    rows=inv['phase_records'];tr=rows['train'];val=rows['val'];windows=sum((r['common_samples']-512)//6+1 for r in tr)
    need(len(tr)==426 and len(val)==49 and windows==4013433,'Exact population cohort and geometry')
    calls=points=0
    for r in val:
        n=r['common_samples']
        for a in range(0,n,4096):calls+=1;points+=min(n,a+4096+124)-max(0,a-124)
    need((calls,points)==(752,3109389),'Exact existing continuous validation')
    obj=dict(task='PUB-01-S03_SS07',stage='D43_POPULATION_FT',patient_data='FORBIDDEN',sources=sources,inputs=inputs,initial=assets,
        seeds=SEEDS,GPUs=GPUS,settings=dict(frame=512,hop=6,batch=8,epochs=30,patience=5,lr=1e-5,wd=.01,dropout=.65),
        geometry=dict(records=426,people=70,windows=windows,updates=math.ceil(windows/8),tail=1,
            target_presentations=windows*512,unique_target_coordinates=24296154),
        validation=dict(records=49,people=49,blocks=752,calls=calls,input_points=points,passes_cap=93,calls_cap=69936,input_points_cap=289173177),
        scientific_update_cap=45151200,model_parameters=150433,model_dtype='float32',score_dtype='float64',AMP=False,
        TF32=dict(matmul=False,cudnn=True),baseline_r_atol=1e-6,baseline_MSE_atol=1e-6,
        baseline_gate='All752 exact record/start/sample identities plus per-block r/MSE absolute 1e-6; original D27 precision. No pilot.',
        origin_minus1=True,strict_macro_r_selection=True,shuffle=False,optimizer='AdamW',
        scheduler='Exact author CyclicLRWithRestarts 10/1.2/cosine/min_lr1e-7; epoch-start step then optimizer.step/batch_step',
        loss='Exact D27 FT .8 batch MSE + .2 author negative mean Pearson; denominator clip eps1e-5',
        full_GPU_cache_bytes=7080364460,preload_records=475,materialize_windows=False,
        checkpoint_interval=2048,CURRENT_cap=16*1024**2,resume='CURRENT same protocol, prior worker exited, explicit only; no SELECTED restart',
        worker_GPU_cap=12*GIB,worker_RSS_cap=8*GIB,CPUs_per_worker=4,GPU_reserve=4*GIB,host_RAM_reserve=64*GIB,
        fit_wall_cap=240*3600,queue_wall_cap=504*3600,root_cap=512*1024**2,SATA_reserve=64*GIB,
        admission='Two GPUs one worker each; third only all complete475 caches+>=100 actual updates, own identity and resources; never scores',
        maximum_workers=3,third_GPU=GPUS[0],prediction_banks_per_fit=4,prediction_bank_forecast_bytes=4*2935045*8*3,
        prediction_bank_policy='Two alternate last and two alternate best banks; CURRENT references immutable active bank until next committed state. No selected/final duplicate waves.',new_real_engineering_updates=0,automatic_retry=False,
        old_test_reads=0,external_reads=0,claimed_paper_exact=False)
    write(ROOT/'PREPARED_V02.json',obj);print(json.dumps(dict(prepared_sha256=sha(ROOT/'PREPARED_V02.json'),sources=len(sources),input_stamps=len(inputs))))

def verify(p):
    for path,digest in p['sources'].items():need(sha(path)==digest,'Frozen source/asset changed '+path)
    for path,expected in p['inputs'].items():need(stamp(path)==expected,'Frozen existing input changed '+path)
    return p

def frozen():
    p=read(PROTOCOL);need(sha(PROTOCOL)==read(ROOT/'FROZEN_V02.json')['protocol_sha256'],'Actual protocol binding')
    return verify(p)

def pure_launch():
    p=verify(read(ROOT/'PREPARED_V02.json'));need(not (ROOT/'SYNTHETIC_V02_PROCESS.json').exists(),'Unique pure checks')
    begin=time.monotonic();env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    with (ROOT/'SYNTHETIC_V02.log').open('xb') as f:
        child=subprocess.Popen([str(PYTHON),str(Path(__file__).with_name(NAMES[2]))],env=env,stdout=f,stderr=subprocess.STDOUT)
    ident=identity(child.pid);write(ROOT/'SYNTHETIC_V02_PROCESS.json',ident)
    try:code=child.wait(timeout=300)
    except subprocess.TimeoutExpired:child.kill();code=child.wait()
    write(ROOT/'SYNTHETIC_V02_EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
    need(code==0 and read(ROOT/'SYNTHETIC_V02_COMPLETED.json')['passed'],'Pure synthetic must pass')

def freeze():
    p=verify(read(ROOT/'PREPARED_V02.json'));v=read(ROOT/'SYNTHETIC_V02_COMPLETED.json')
    need(v['passed'] and read(ROOT/'SYNTHETIC_V02_EXIT.json')['exit_code']==0,'Actual synthetic exit0')
    for path in [ROOT/'PREPARED_V02.json',ROOT/'SYNTHETIC_V02_COMPLETED.json',ROOT/'SYNTHETIC_V02_EXIT.json']:
        p['sources'][str(path)]=sha(path)
    write(PROTOCOL,p);write(ROOT/'FROZEN_V02.json',dict(protocol_sha256=sha(PROTOCOL),formal_started=False))
    print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(p['sources']),input_stamps=len(p['inputs']))))

def resources(p,active,retired=()):
    need(tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'Root/SATA resource boundary')
    mem=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    need(mem>=p['host_RAM_reserve'],'Host RAM reserve')
    query=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    free={a.strip():int(b.strip())*1024**2 for a,b in (x.split(',') for x in query.splitlines())}
    need(all(free[g]>=p['GPU_reserve'] for g in GPUS),'Physical GPU free reserve')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
    allowed={r['child'].pid for r in active.values()}|{r['PID'] for r in retired};used={}
    for line in clients.splitlines():
        x=[s.strip() for s in line.split(',')]
        if len(x)!=3 or x[0] not in GPUS:continue
        pid=int(x[1]);need(pid in allowed,'Unexpected GPU client '+str(pid));used[pid]=int(x[2])*1024**2
        need(used[pid]<=p['worker_GPU_cap'],'Actual worker GPU cap')
    return dict(GPU_free=free,worker_GPU=used,MemAvailable=mem,root_bytes=tree_bytes())

def launch(resume=False):
    p=frozen();r=read(ROOT/'EXECUTION_REVIEW.json')
    need(r['passed'] and r['protocol_sha256']==sha(PROTOCOL),'Bound actual execution review')
    if resume:
        need((ROOT/'PROCESS.json').exists() and not (ROOT/'COMPLETED.json').exists(),'Only incomplete same run')
        # Every historical registered process must have exited; do not infer exit0.
        prior=[read(x) for x in ROOT.glob('SUPERVISOR_PROCESS_*.json')]
        for old in prior+[read(x) for x in (ROOT/'fits').glob('*/attempts/*/PARENT_PROCESS.json')]:
            try:now=identity(old['PID'])
            except FileNotFoundError:continue
            need(now!= {k:old[k] for k in now},'Historical registered process still exists; review before resume')
        for seed in SEEDS:
            folder=ROOT/'fits'/f'seed{seed}'
            if folder.exists() and not (folder/'COMPLETED.json').exists():need((folder/'CURRENT.pt').exists(),'Attempted fit without CURRENT requires coordination, never silently restart')
    else:need(not (ROOT/'PROCESS.json').exists(),'Sole original queue only')
    resources(p,{})
    need(shutil.disk_usage(ROOT).free>=p['SATA_reserve']+p['root_cap'],'Projected disk admission')
    attempt=len(list(ROOT.glob('SUPERVISOR_PROCESS_*.json')))
    command=[sys.executable,str(Path(__file__)),'supervise','--attempt',str(attempt)]
    if resume:command+=['--resume']
    log=ROOT/f'SUPERVISOR_{attempt:03}.log'
    child=subprocess.Popen(command,stdout=log.open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    ident=identity(child.pid);write(ROOT/f'SUPERVISOR_PROCESS_{attempt:03}.json',ident)
    if not resume:write(ROOT/'PROCESS.json',ident)
    print(json.dumps(ident))

def progress_ready(progress,ident,started):
    return (progress.get('process')==ident and started.get('process')==ident
        and progress.get('complete_GPU_cache_records')==475
        and progress.get('updates',-1)-started.get('current_updates',10**18)>=100)

def completion_ready(completed,exits):
    return completed.get('passed') is True and any(
        e.get('true_Popen_wait') is True and e.get('exit_code')==0
        and {k:e.get(k) for k in ['PID','UID','startticks']}==completed.get('process') for e in exits)

def completed_folder_ready(folder):
    return completion_ready(read(folder/'COMPLETED.json'),[read(q) for q in folder.glob('attempts/*/EXIT.json')])

def amend_guards():
    old=ROOT/'PROTOCOL_V01.json';p=verify(read(old))
    need(sha(old)=='46c40fba8299c725976fb3bec4141501cc1feda518dcef0ec75bfb97630212d1','Preserved actual V01 protocol')
    for name in NAMES:
        path=Path(__file__).parent/name;p['sources'][str(path)]=sha(path)
    ident=dict(PID=111,UID=1012,startticks=1234);wrong=dict(PID=110,UID=1012,startticks=1200)
    good=dict(process=ident,complete_GPU_cache_records=475,updates=1100);start=dict(process=ident,current_updates=1000)
    need(progress_ready(good,ident,start),'Current full cache plus100 actual new updates')
    need(not progress_ready(dict(good,process=wrong),ident,start),'Old progress rejected')
    need(not progress_ready(good,ident,dict(start,process=wrong)),'Old STARTED rejected')
    need(not progress_ready(dict(good,updates=1099),ident,start),'Only99 new updates rejected')
    complete=dict(passed=True,process=ident)
    exit0=dict(**ident,exit_code=0,true_Popen_wait=True)
    need(completion_ready(complete,[exit0]),'Matching actual successful exit permits completed skip')
    need(not completion_ready(complete,[dict(exit0,exit_code=1)]),'Completed with EXIT1 rejected')
    need(not completion_ready(complete,[dict(exit0,PID=110)]),'Wrong exit identity rejected')
    need(not completion_ready(complete,[]),'No true exit rejected')
    receipt=dict(passed=True,source_sha256=sha(__file__),prior_protocol_sha256=sha(old),metadata_cases=8,
        real_arrays=0,NN=0,optimizer_updates=0,full_pure_repeated=False,
        pure_reused_sha256=sha(ROOT/'SYNTHETIC_V02_COMPLETED.json'))
    write(ROOT/'GUARD_AMENDMENT_CHECK.json',receipt)
    p['sources'][str(old)]=sha(old);p['sources'][str(ROOT/'GUARD_AMENDMENT_CHECK.json')]=sha(ROOT/'GUARD_AMENDMENT_CHECK.json')
    p['guard_amendment']=dict(prior_protocol_sha256=sha(old),changed='Driver only: own progress and >=100 new attempt updates; matching true EXIT0 for completed skip',
        numerical_train_source_unchanged=True,synthetic_math_source_unchanged=True,actual_pure_V02_reused=True)
    write(PROTOCOL,p);write(ROOT/'FROZEN_V02.json',dict(protocol_sha256=sha(PROTOCOL),formal_started=False))
    print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(p['sources']),input_stamps=len(p['inputs']),metadata_cases=8)))


def monitor(p,row):
    child=row['child']
    try:
        actual=identity(child.pid);need(actual==row['identity'],'Original child identity changed')
        status=(Path('/proc')/str(child.pid)/'status').read_text()
        rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
    except (FileNotFoundError,StopIteration):child.poll();return
    need(rss<=p['worker_RSS_cap'] and time.monotonic()-row['begin']<=p['fit_wall_cap'],'Worker RSS/wall boundary')
    pre=row['attempt']/'PREIMPORT.json'
    if pre.exists():
        own=read(pre);need(all(own[k]==actual[k] for k in actual) and own['GPU']==row['GPU'] and own['CPU_affinity']==row['CPUs'],'Worker self binding')

def supervise(resume,attempt):
    p=frozen();start=time.monotonic();active={};exits={};pending=[];target=2
    fits=ROOT/'fits';fits.mkdir(exist_ok=True)
    for seed in SEEDS:
        folder=fits/f'seed{seed}'
        if (folder/'COMPLETED.json').exists():
            need(completed_folder_ready(folder),'Completed skip requires same-process true EXIT0');continue
        pending.append(seed)
    def interrupted(sig,frame):raise RuntimeError('Supervisor signal '+str(sig))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while active or pending:
            for slot,row in list(active.items()):
                child=row['child'];code=child.poll()
                if code is None:monitor(p,row);continue
                code=child.wait();v=dict(**row['identity'],exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-row['begin'])
                write(row['attempt']/'EXIT.json',v);exits[str(row['seed'])]=v;del active[slot]
                need(code==0 and read(row['folder']/'COMPLETED.json')['passed'],'Formal seed failed '+str(row['seed']))
            need(time.monotonic()-start<=p['queue_wall_cap'],'Queue504h protection')
            res=resources(p,active,list(exits.values()))
            if target==2 and len(active)==2:
                progress=[read(r['folder']/'PROGRESS.json') if (r['folder']/'PROGRESS.json').exists() else {} for r in active.values()]
                started=[read(r['attempt']/'STARTED.json') if (r['attempt']/'STARTED.json').exists() else {} for r in active.values()]
                if all(progress_ready(pr,r['identity'],st) for pr,r,st in zip(progress,active.values(),started)):
                    if res['GPU_free'][GPUS[0]]>=p['worker_GPU_cap']+p['GPU_reserve']:target=3
                    if target==3:write(ROOT/f'ADMISSION_THREE_{attempt:03}.json',dict(resources=res,updates=[x['updates'] for x in progress],performance_read=False))
            for slot in range(target):
                if slot in active or not pending:continue
                seed=pending.pop(0);folder=fits/f'seed{seed}';folder.mkdir(exist_ok=True)
                attempts=folder/'attempts';attempts.mkdir(exist_ok=True);a=attempts/f'{len(list(attempts.iterdir())):03}';a.mkdir()
                gpu=GPUS[slot%2];cpus=list(range(slot*4,slot*4+4))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
                cmd=[str(PYTHON),str(Path(__file__)),'fit','--seed',str(seed),'--slot',str(slot),'--attempt',str(a)]
                if resume and (folder/'CURRENT.pt').exists():cmd+=['--resume']
                child=subprocess.Popen(cmd,env=env,stdout=(a/'worker.log').open('xb'),stderr=subprocess.STDOUT)
                ident=identity(child.pid);write(a/'PARENT_PROCESS.json',dict(**ident,seed=seed,GPU=gpu,CPUs=cpus))
                active[slot]=dict(child=child,identity=ident,seed=seed,folder=folder,attempt=a,GPU=gpu,CPUs=cpus,begin=time.monotonic())
            write(ROOT/f'QUEUE_{attempt:03}.json',dict(completed=sum((fits/f'seed{s}/COMPLETED.json').exists() for s in SEEDS),pending=pending,
                active=[dict(seed=r['seed'],slot=slot,**r['identity']) for slot,r in active.items()],resources=res,elapsed_seconds=time.monotonic()-start),live=True)
            if active:time.sleep(5)
        rows=[read(fits/f'seed{s}/COMPLETED.json') for s in SEEDS]
        need(len(rows)==3 and all(completed_folder_ready(fits/f'seed{s}') for s in SEEDS),'Complete unique matrix with matching true exits')
        updates=sum(r['updates'] for r in rows);val=sum(r['VAL_calls'] for r in rows);vp=sum(r['VAL_input_points'] for r in rows)
        need(updates<=p['scientific_update_cap'] and val<=p['validation']['calls_cap'] and vp<=p['validation']['input_points_cap'],'Whole matrix budget')
        write(ROOT/'COMPLETED.json',dict(passed=True,seeds=SEEDS,updates=updates,epochs=sum(r['complete_epochs'] for r in rows),VAL_calls=val,
            VAL_input_points=vp,protocol_sha256=sha(PROTOCOL),results=rows,optimizer_attempt_cost_may_exceed_committed_on_manual_resume=True))
        write(ROOT/f'SUPERVISOR_EXIT_{attempt:03}.json',dict(exit_code=0,all_true_Popen_wait=True,wall_seconds=time.monotonic()-start))
        write(ROOT/'EXIT.json',dict(exit_code=0,all_fits_completed=True))
    except BaseException:
        error=traceback.format_exc()
        for row in active.values():
            if row['child'].poll() is None:row['child'].terminate()
        for row in active.values():
            child=row['child']
            try:code=child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
            if not (row['attempt']/'EXIT.json').exists():write(row['attempt']/'EXIT.json',dict(**row['identity'],exit_code=code,true_Popen_wait=True,supervisor_failure=True))
        write(ROOT/f'FAILURE_{attempt:03}.json',dict(error=error,automatic_retry=False))
        write(ROOT/f'SUPERVISOR_EXIT_{attempt:03}.json',dict(exit_code=1,all_true_Popen_wait=True));raise

def fit_entry(seed,slot,attempt,resume):
    p=frozen();need(seed in SEEDS and slot in [0,1,2],'Frozen job identity')
    cpus=list(range(slot*4,slot*4+4));os.sched_setaffinity(0,cpus);own=identity()
    deadline=time.monotonic()+20
    while not (attempt/'PARENT_PROCESS.json').exists():
        need(time.monotonic()<deadline,'Parent registration');time.sleep(.05)
    par=read(attempt/'PARENT_PROCESS.json')
    need(all(own[k]==par[k] for k in own) and os.environ.get('CUDA_VISIBLE_DEVICES')==GPUS[slot%2],'Actual registered GPU identity')
    write(attempt/'PREIMPORT.json',dict(**own,GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=sorted(os.sched_getaffinity(0)),protocol_sha256=sha(PROTOCOL)))
    try:
        import pub_01_s03_ss07_population_finetuning_train as training
        training.fit(seed,attempt,resume)
    except BaseException:
        write(attempt/'FAILURE.json',dict(error=traceback.format_exc(),process=own,uncommitted_updates='Unknown; see last atomic CURRENT and current progress; never assumed zero',checkpoint_interval=2048));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','pure','freeze','launch','supervise','fit','amend-guards'])
    parser.add_argument('--resume',action='store_true');parser.add_argument('--attempt');parser.add_argument('--seed',type=int);parser.add_argument('--slot',type=int);a=parser.parse_args()
    if a.action=='amend-guards':amend_guards()
    elif a.action=='prepare':prepare()
    elif a.action=='pure':pure_launch()
    elif a.action=='freeze':freeze()
    elif a.action=='launch':launch(a.resume)
    elif a.action=='supervise':supervise(a.resume,int(a.attempt))
    else:fit_entry(a.seed,a.slot,Path(a.attempt),a.resume)
