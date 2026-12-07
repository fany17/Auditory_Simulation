# D49 fixed teacher then six G/D fits; no new real engineering or automatic retry.
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
D44=BASE/'s03_long_window_joint_acoustics_20261203';D48=BASE/'s03_shared_long_window_complement_20261204'
D8=HOME/'s03_finetuned_readout_transfer_20261101';D43=BASE/'s03_population_finetuning_20261203'
TARGET_NORM=D44/'TRAIN_TARGET_NORM.npz'
ROOT=BASE/'s03_knowledge_transfer_20261204';OLD=BASE/'s03_seawave_seen_reference_20261106'
META=BASE/'s03_long_window_audio_metadata_20261203/INTERFACE_GEOMETRY.json'
NORM=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
MASK=HOME/'s03_incremental_continuity_20261101/block_eligibility/val.json'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
PROTOCOL=ROOT/'PROTOCOL_V01.json';SEEDS=[1024,2026,31415];ROLES=['G','D'];GIB=1024**3
GPUS=['GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba']
NAMES=['pub_01_s03_ss07_knowledge_transfer'+n+'.py' for n in ['', '_core','_teacher','_train','_synthetic']]
sys.path.append(str(D44/'input_v01'))

def need(ok,message):
    if not ok:raise RuntimeError(message)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def write(p,v,live=False):
    p=Path(p);need(p.is_relative_to(ROOT),'Only newD49 root writable')
    temp=p.with_name(p.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing') if live else p
    with temp.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:temp.replace(p)
def identity(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(s[19]))
def tree_bytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total

def guard(p):
    need(tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D44 root/SATA reserve')
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=p['worker_RSS_cap'],'RSS cap')
    torch=sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():need(torch.cuda.max_memory_reserved()<=p['worker_GPU_cap'],'Actual CUDA reserved cap')

def atomic_torch(p,value):
    import torch
    temp=p.with_name(p.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
    with temp.open('xb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
    need(temp.stat().st_size<=(16*1024**2 if p.name=='CURRENT.pt' else 3*1024**2),'Frozen CURRENT/model writer cap')
    temp.replace(p)

def prepare():
    need(not PROTOCOL.exists(),'Preserve all protocol/source versions')
    metadata=read(D48/'KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json');inv=read(OLD/'INVENTORY.json');original=read(D44/'PROTOCOL_V01.json')
    p8=read(D8/'PROTOCOL.json');p16=read(HOME/'s03_full_ft_token_normalization_20261102/PROTOCOL.json');p41=read(BASE/'s03_shared_c6_external_20261203/PROTOCOL_V02.json')
    need(sha(D48/'KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json')=='646e146bc5227f8b54f3b535c5820b1c21b77a571bb019173314c2c06279d259','Actually executed metadata facts')
    need(sha(OLD/'INVENTORY.json')==original['sources'][str(OLD/'INVENTORY.json')],'Original426/49 membership')
    oldcore=read(OLD/'PROTOCOL_V04.json');need(sha(OLD/'INVENTORY.json')==oldcore['inventory_sha256'],'D27 shared input identity')
    sources={};payloads={};inputs={}
    def small(path,expected=None):
        path=Path(path);digest=sha(path)
        if expected is not None:need(digest==expected,'Known dependency SHA '+str(path))
        sources[str(path)]=digest
    def payload(path,expected,prior_stamp=None):
        path=Path(path)
        if str(path) in payloads:need(payloads[str(path)]['sha256']==expected,'Same source pin');return
        before=stamp(path)
        if prior_stamp is not None:need(before=={k:prior_stamp[k] for k in ['bytes','mtime_ns']},'Trusted historical payload stamp '+str(path))
        need(sha(path)==expected and stamp(path)==before,'One actual payload SHA '+str(path));payloads[str(path)]=dict(stamp=before,sha256=expected)
    for n in NAMES:small(Path(__file__).parent/n)
    for name in ['joint','model','data','engineering','train','features']:
        path=D44/'input_v01'/('pub_01_s03_ss07_long_window_'+name+'.py');small(path,original['sources'][str(path)])
    for path in [ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_AUDIT_PLAN.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'SYNTHETIC.json',ROOT/'SYNTHETIC_EXIT.json',
        D48/'KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json',D48/'PROTOCOL_V01.json',D8/'PROTOCOL.json',HOME/'s03_full_ft_token_normalization_20261102/PROTOCOL.json',
        D43/'PROTOCOL_V02.json',D44/'PROTOCOL_V01.json',D44/'FORMAL_BINDING.json',OLD/'INVENTORY.json',OLD/'PROTOCOL_V04.json',MASK,NORM,TARGET_NORM,D44/'FEATURE_MANIFEST.json']:
        small(path)
    need(sources[str(NORM)]==original['sources'][str(NORM)],'Same old EEG norm')
    need(sources[str(TARGET_NORM)]==read(D44/'FORMAL_BINDING.json')['small_assets'][str(TARGET_NORM)],'No new target statistics')
    for row in inv['phase_records']['train']+inv['phase_records']['val']:
        for key in ['eeg_path','envelope_path']:
            path=row[key];expected=inv['inputs'][path];need(stamp(path)==expected,'Original TRAIN/VAL raw stamp');inputs[path]=expected
    T=[];E=[];W=[];initial={}
    for seed in SEEDS:
        tf=D8/f'seed{seed}';t=next(x for x in p41['T'] if x['seed']==seed);entry=dict(seed=seed,assets=t['assets'],checkpoint=t['checkpoint'],phases={})
        payload(t['checkpoint']['path'],t['checkpoint']['sha256'])
        for path in t['assets'].values():small(path,p41['sources'][path])
        for phase,total in [('train',252454),('val',30500)]:
            entry['phases'][phase]={}
            for name,suffix in [('Z','latent'),('P','P')]:
                path=tf/f'{phase}_{suffix}.npy';known=p16['inputs'][str(path)];payload(path,known['sha256'],known)
                entry['phases'][phase][name]=str(path)
        ref=tf/'Ccap_lambda0.01_METRICS.json';small(ref);entry['reference']=str(ref);T.append(entry)
        for name in ['CACHE_COMPLETED.json','FT_TRAIN_CACHE.json']:small(tf/name)
        ef=D44/f'fits/L_E_seed{seed}';done=read(ef/'COMPLETED.json');em=read(ef/'TRAIN_PREDICTION_MANIFEST.json');ec=read(ef/'SELECTED_CACHE.json')
        same=next(x for x in metadata['E_reusable'] if x['seed']==seed)
        need(done['selected_sha256']==same['weight']['sha256'],'Same original sharedE')
        payload(ef/'SELECTED.pt',done['selected_sha256']);payload(em['path'],em['sha256']);payload(ef/ec['name'],ec['sha256'])
        small(ef/'AFFINE.npz',same['affine']['sha256']);initial[str(seed)]=read(ef/'STARTED.json')['common_initial_sha256']
        for n in ['COMPLETED.json','SELECTED_CACHE.json','SELECTED_METRICS.json','CALIBRATED_SELECTED_METRICS.json','TRAIN_PREDICTION_MANIFEST.json','STARTED.json']:small(ef/n)
        E.append(dict(seed=seed,weight=str(ef/'SELECTED.pt'),affine=str(ef/'AFFINE.npz'),TRAIN_prediction=em['path'],TRAIN_manifest=str(ef/'TRAIN_PREDICTION_MANIFEST.json'),VAL_cache=str(ef/ec['name']),VAL_manifest=str(ef/'SELECTED_CACHE.json'),reference=str(ef/'CALIBRATED_SELECTED_METRICS.json')))
        wm=next(x for x in p41['W'] if x['seed']==seed);payload(wm['path'],wm['sha256']);wf=D43/f'fits/seed{seed}';wc=read(wf/'SELECTED_CACHE.json');wd=read(wf/'COMPLETED.json')
        need(wd['selected_epoch']==-1 and wd['selected_sha256']==wd['initial_sha256']==wm['sha256'],'D43 selected minus1 is unchanged shared W')
        payload(wf/wc['name'],wc['sha256'])
        for n in ['COMPLETED.json','SELECTED_CACHE.json','SELECTED_VAL.json']:small(wf/n)
        W.append(dict(wm,VAL_cache=str(wf/wc['name']),VAL_manifest=str(wf/'SELECTED_CACHE.json'),reference=str(wf/'SELECTED_VAL.json')))
    for n in ['L_E_3SEED_METRICS.json','ENSEMBLE_SUMMARY.json','COMPLETED.json']:small(D44/n)
    scoring=HOME/'s03_openneuro_confirmation_20261102/input'
    for n in ['pub_01_s03_ss07_openneuro_scoring.py','pub_01_s03_ss07_openneuro_metrics.py']:small(scoring/n,p41['sources'][str(scoring/n)])
    for n in ['pub_01_s03_ss07_seawave_seen_model.py','pub_01_s03_ss07_seawave_seen_data.py']:
        path=OLD/'input_v04'/n;small(path,p41['sources'][str(path)])
    for n in ['EEGWaveRegressor.py','cyclic_scheduler.py','util.py','LICENSE']:
        path=OLD/'author'/n;small(path,p41['sources'][str(path)])
    forecast=metadata['resource']['forecast_bytes'];need(forecast['total']==3576180754,'Full writer/atomic budget')
    need(shutil.disk_usage(ROOT).free>=64*GIB+forecast['total'],'Actual64GiB+forecast admission; 4GiB cap is NOT reserved')
    need(read(ROOT/'SYNTHETIC.json')['passed'] and read(ROOT/'SYNTHETIC_EXIT.json')['exit_code']==0,'Necessary pure true EXIT0, no real engineering')
    settings=dict(original,stage='D49_FIXED_TEACHER_KNOWLEDGE_TRANSFER',roles=ROLES,sources=sources,inputs=inputs,payloads=payloads,T=T,E=E,W=W,
        original_E_initial_hash=initial,teacher_formula='(T3+W3+E3)/3 original fixed physical scales',teacher_mask='Positive native192/hop96 Hann; include first4 fallback',
        teacher_expected=dict(records=426,points=24297126,valid_points=24275628,T_model_records=1278,T_native_windows=757362,W_model_records=1278,W_calls=18528,W_input_points=77165193,E_model_records=1278),
        reference_bridge_blocks=7520,reference_rules=['T3','W3','E3','C6','ETW9'],auxiliary_valid_points_per_epoch=47396664,formal_auxiliary_valid_points=17062799040,
        fixed_ensemble_rules=['G3','D3'],reference_bridge_abs=1e-12,old_PCC_control_reused=True,new_teacher_T_E_NN=0,new_real_engineering=0,
        settings=dict(original['settings'],loss='Original3head PCC + .1 masked globalpoint MSE; G true; D halftrue halfq; normalized oldenv coordinates'),
        calibration=dict(original['calibration']),root_cap=4*GIB,worker_RSS_cap=8*GIB,worker_GPU_cap=12*GIB,teacher_GPU_cap=4*GIB,
        forecast=forecast,SATA_reserve=64*GIB,teacher_wall_cap=7200,maximum_workers=2,CPUs=4,engineering_updates_cap=0,
        fresh_only=True,resume_allowed=False,automatic_retry=False,old_test_reads=0,external_reads=0,formal_Mel_scalar_targets=0)
    write(PROTOCOL,settings);write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(PROTOCOL),full_sources_checked=True,once_payload_SHA_count=len(payloads)))
    write(ROOT/'FORMAL_BINDING.json',dict(protocol_sha256=sha(PROTOCOL),pure_sha256=sha(ROOT/'SYNTHETIC.json'),pure_EXIT_sha256=sha(ROOT/'SYNTHETIC_EXIT.json'),forecast_persistent_plus_atomic_bytes=forecast['total'],engineering_real_updates=0))
    print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(sources),payloads=len(payloads),inputs=len(inputs),forecast=forecast['total'])))


def prepared():
    p=read(PROTOCOL);need(sha(PROTOCOL)==read(ROOT/'FROZEN.json')['protocol_sha256'],'Frozen D49 protocol')
    for path,h in p['sources'].items():need(sha(path)==h,'Actual frozen small source/asset '+path)
    for path,s in p['inputs'].items():need(stamp(path)==s,'Original allowed input stamp '+path)
    for path,m in p['payloads'].items():need(stamp(path)==m['stamp'],'Once SHA-verified payload stamp '+path)
    return p


def formal():
    p=prepared();b=read(ROOT/'FORMAL_BINDING.json');need(b['protocol_sha256']==sha(PROTOCOL),'Actual final binding')
    return p


def teacher_ready():
    done=read(ROOT/'TEACHER_COMPLETED.json');ex=read(ROOT/'TEACHER_EXIT.json');m=read(ROOT/'TEACHER_MANIFEST.json')
    need(done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and done['process']=={k:ex[k] for k in ['PID','UID','startticks']},'Only true completed teacher')
    need(done['protocol_sha256']==sha(PROTOCOL) and done['manifest_sha256']==sha(ROOT/'TEACHER_MANIFEST.json'),'Bound teacher preparation chain')
    for x in [m['q'],m['mask']]:need(stamp(x['path'])==x['stamp'],'Teacher actual finalized stamp')
    return m


def numeric(kind,role=None,seed=None,slot=0):
    p=formal();os.sched_setaffinity(0,list(range(slot*4,slot*4+4)));own=identity()
    if kind=='teacher':
        need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPUS[0],'Teacher own GPU')
        write(ROOT/'TEACHER_PREIMPORT.json',dict(**own,CPU_affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(PROTOCOL)))
        import pub_01_s03_ss07_knowledge_transfer_teacher as t;t.run(p);return
    need(role in ROLES and seed in SEEDS and slot in [0,1],'Only six fixed jobs')
    teacher_ready();folder=ROOT/'fits'/f'{role}_seed{seed}';deadline=time.monotonic()+20
    while not (folder/'PARENT_PROCESS.json').exists():need(time.monotonic()<deadline,'Parent actual registration');time.sleep(.05)
    registered=read(folder/'PARENT_PROCESS.json');need(all(own[k]==registered[k] for k in own) and os.environ.get('CUDA_VISIBLE_DEVICES')==GPUS[slot],'Scientific worker actual identity/GPU')
    write(folder/'PREIMPORT.json',dict(**own,CPU_affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(PROTOCOL)))
    try:
        import pub_01_s03_ss07_knowledge_transfer_train as tr;tr.fit(role,seed,folder)
    except BaseException:
        write(folder/'FAILURE.json',dict(error=traceback.format_exc(),process=own,resume_allowed=False));raise


def resources(p,active,retired=()):
    need(tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'Root/SATA actual resource boundary')
    mem=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    need(mem>=p['host_RAM_reserve'],'Host available RAM reserve')
    text=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    free={a.strip():int(b.strip())*1024**2 for a,b in (line.split(',') for line in text.splitlines())}
    need(all(free[g]>=p['GPU_reserve'] for g in GPUS),'Physical GPU reserve')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
    allowed={r['child'].pid for r in active.values()}|set(retired);used={}
    for line in clients.splitlines():
        x=[t.strip() for t in line.split(',')]
        if len(x)!=3 or x[0] not in GPUS:continue
        pid=int(x[1]);need(pid in allowed,'Unregistered GPU compute client');used[pid]=int(x[2])*1024**2
        need(used[pid]<=p['worker_GPU_cap'],'Worker actual GPU cap')
    return dict(GPU_free=free,worker_GPU=used,MemAvailable=mem,root_bytes=tree_bytes())

def launch():
    p=formal();r=read(ROOT/'EXECUTION_REVIEW.json')
    need(r['passed'] and r['protocol_sha256']==sha(PROTOCOL) and r['formal_binding_sha256']==sha(ROOT/'FORMAL_BINDING.json'),'Bound actual one-time execution review')
    need(not (ROOT/'PROCESS.json').exists(),'Only sole fresh queue launch')
    resources(p,{})
    need(shutil.disk_usage(ROOT).free>=p['SATA_reserve']+read(ROOT/'FORMAL_BINDING.json')['forecast_persistent_plus_atomic_bytes'],'Projected disk budget')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],stdout=(ROOT/'SUPERVISOR.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    ident=identity(child.pid);write(ROOT/'PROCESS.json',ident);print(json.dumps(ident))

def monitor(p,row):
    child=row['child']
    try:
        own=identity(child.pid);need(own==row['identity'],'Actual registered child identity changed')
        status=(Path('/proc')/str(child.pid)/'status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
    except (FileNotFoundError,StopIteration):child.poll();return
    need(rss<=p['worker_RSS_cap'] and time.monotonic()-row['start']<=p['fit_wall_cap'],'Worker RSS/24h protective limit')
    if (row['folder']/'PREIMPORT.json').exists():
        own=read(row['folder']/'PREIMPORT.json');need(all(own[k]==row['identity'][k] for k in row['identity']) and own['CPU_affinity']==list(range(row['slot']*4,row['slot']*4+4)) and own['GPU']==GPUS[row['slot']],'Worker own affinity/GPU')

def supervise():
    p=formal();begin=time.monotonic();pending=[(role,seed) for seed in SEEDS for role in ROLES];active={};exits={};(ROOT/'fits').mkdir()
    def interrupted(signum,frame):raise RuntimeError('Supervisor signal '+str(signum)+'; no automatic fresh retry/resume')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        teacher_process(p)
        while active or pending:
            for slot,row in list(active.items()):
                child=row['child'];code=child.poll()
                if code is None:monitor(p,row);continue
                code=child.wait();v=dict(**row['identity'],exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-row['start']);write(row['folder']/'EXIT.json',v)
                exits[row['key']]=v;del active[slot];need(code==0 and read(row['folder']/'COMPLETED.json')['passed'],'Original formal fit failed '+row['key'])
            need(time.monotonic()-begin<=p['queue_wall_cap'],'Protective96h queue limit')
            resource_state=resources(p,active,[r['PID'] for r in exits.values()])
            for slot in [0,1]:
                if slot in active or not pending:continue
                role,seed=pending.pop(0);key=f'{role}_seed{seed}';folder=ROOT/'fits'/key;folder.mkdir()
                env=os.environ|{'CUDA_VISIBLE_DEVICES':GPUS[slot],'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
                cmd=[str(PYTHON),str(Path(__file__)),'numeric','--kind','fit','--role',role,'--seed',str(seed),'--slot',str(slot)]
                child=subprocess.Popen(cmd,env=env,stdout=(folder/'worker.log').open('xb'),stderr=subprocess.STDOUT)
                ident=identity(child.pid);write(folder/'PARENT_PROCESS.json',dict(**ident,role=role,seed=seed,slot=slot,GPU=GPUS[slot]))
                active[slot]=dict(child=child,identity=ident,folder=folder,key=key,slot=slot,start=time.monotonic())
            write(ROOT/'QUEUE.json',dict(completed=len(exits),pending=pending,active=[dict(key=r['key'],**r['identity']) for r in active.values()],resources=resource_state,elapsed_seconds=time.monotonic()-begin),live=True)
            if active:time.sleep(5)
        rows=[read(ROOT/'fits'/f'{role}_seed{seed}'/'COMPLETED.json') for seed in SEEDS for role in ROLES]
        need(len(rows)==6 and sum(r['updates'] for r in rows)==1110960 and all(r['epochs']==60 for r in rows),'Complete exact6x60 matrix')
        for key,expected in [('windows',8886960),('envelope_target_points',17062963200),('Mel_scalar_targets',0),('auxiliary_valid_points',17062799040)]:need(sum(r[key] for r in rows)==expected,'Full target budget '+key)
        for key,expected in [('calls',76320),('windows',561600),('input_points',1078272000)]:need(sum(r['VAL'][key] for r in rows)==expected,'Full VAL budget '+key)
        for key,expected in [('calls',10662),('windows',77370),('input_points',148550400)]:need(sum(r['TRAIN_calibration']['NN'][key] for r in rows)==expected,'Full single selectedTRAIN budget '+key)
        # Fixed two ensemble rules are computed from already saved selected waves, no new NN.
        write(ROOT/'FITS_COMPLETED.json',dict(passed=True,results=rows,all_true_Popen_wait=True,exits=exits,protocol_sha256=sha(PROTOCOL)))
        finalize=[str(PYTHON),str(Path(__file__)),'numeric','--kind','finalize']
        env=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
        child=subprocess.Popen(finalize,env=env,stdout=(ROOT/'FINALIZE.log').open('xb'),stderr=subprocess.STDOUT);ident=identity(child.pid);write(ROOT/'FINALIZE_PROCESS.json',ident)
        code=child.wait();write(ROOT/'FINALIZE_EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True));need(code==0 and read(ROOT/'COMPLETED.json')['passed'],'Complete fixed cached ensemble evaluation')
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,all_true_Popen_wait=True,wall_seconds=time.monotonic()-begin));write(ROOT/'EXIT.json',dict(exit_code=0,all_fits_and_finalize_completed=True))
    except BaseException:
        error=traceback.format_exc()
        for row in active.values():
            if row['child'].poll() is None:row['child'].terminate()
        for row in active.values():
            child=row['child']
            try:code=child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
            if not (row['folder']/'EXIT.json').exists():write(row['folder']/'EXIT.json',dict(**row['identity'],exit_code=code,true_Popen_wait=True,supervisor_failure=True))
        write(ROOT/'FAILURE.json',dict(error=error,automatic_retry=False));write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,all_active_workers_waited=True));write(ROOT/'EXIT.json',dict(exit_code=1));raise

def pure_process():
    need(not (ROOT/'SYNTHETIC_EXIT.json').exists(),'Only necessary pure once')
    env=os.environ|{'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
    child=subprocess.Popen([str(PYTHON),str(Path(__file__).parent/'pub_01_s03_ss07_knowledge_transfer_synthetic.py')],env=env,stdout=(ROOT/'SYNTHETIC.log').open('xb'),stderr=subprocess.STDOUT)
    ident=identity(child.pid);begin=time.monotonic();code=child.wait(timeout=300)
    write(ROOT/'SYNTHETIC_EXIT.json',dict(**ident,true_Popen_wait=True,exit_code=code,wall_seconds=time.monotonic()-begin));need(code==0,'Necessary pure failed, retain')


def teacher_process(p):
    need(not (ROOT/'TEACHER_PROCESS.json').exists(),'Once-only teacher, no automatic retries')
    env=os.environ|{'CUDA_VISIBLE_DEVICES':GPUS[0],'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
    child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'numeric','--kind','teacher'],env=env,stdout=(ROOT/'TEACHER.log').open('xb'),stderr=subprocess.STDOUT)
    ident=identity(child.pid);write(ROOT/'TEACHER_PROCESS.json',ident);begin=time.monotonic()
    try:
        while child.poll() is None:
            need(time.monotonic()-begin<=p['teacher_wall_cap'],'Teacher2h guard');resources(p,dict(teacher=dict(child=child)))
            time.sleep(2)
        code=child.wait()
    except BaseException:
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=60)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        write(ROOT/'TEACHER_EXIT.json',dict(**ident,true_Popen_wait=True,exit_code=code,supervisor_failure=True,wall_seconds=time.monotonic()-begin));raise
    write(ROOT/'TEACHER_EXIT.json',dict(**ident,true_Popen_wait=True,exit_code=code,wall_seconds=time.monotonic()-begin));teacher_ready()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','numeric','pure']);parser.add_argument('--kind');parser.add_argument('--role');parser.add_argument('--seed',type=int);parser.add_argument('--slot',type=int,default=0);a=parser.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='pure':pure_process()
    elif a.action=='launch':launch()
    elif a.action=='supervise':supervise()
    elif a.kind=='finalize':
        os.sched_setaffinity(0,[0,1,2,3]);import pub_01_s03_ss07_knowledge_transfer_train as tr;tr.finalize()
    else:numeric(a.kind,a.role,a.seed,a.slot)
