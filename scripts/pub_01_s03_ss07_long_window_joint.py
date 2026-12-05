# D44 exact single pipeline admission: prepare -> fixed features -> four updates -> formal six fits.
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
ROOT=BASE/'s03_long_window_joint_acoustics_20261203';OLD=BASE/'s03_seawave_seen_reference_20261106'
META=BASE/'s03_long_window_audio_metadata_20261203/INTERFACE_GEOMETRY.json'
NORM=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
MASK=HOME/'s03_incremental_continuity_20261101/block_eligibility/val.json'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
PROTOCOL=ROOT/'PROTOCOL_V01.json';SEEDS=[1024,2026,31415];ROLES=['L_E','L_EM'];GIB=1024**3
GPUS=['GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba']
NAMES=['pub_01_s03_ss07_long_window_'+n+'.py' for n in ['joint','model','features','data','engineering','train']]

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
    p=Path(p);need(p.is_relative_to(ROOT),'Only newD44 root writable')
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
    temp.replace(p)

def prepare():
    inv=read(OLD/'INVENTORY.json');d27=read(OLD/'PROTOCOL_V04.json');meta=read(META)
    need(sha(OLD/'INVENTORY.json')==d27['inventory_sha256'],'Original426/49 inventory')
    need(meta['audio_unique_stories']==46 and meta['phase_geometry']['train']['windows_per_pass']==24686,'Metadata scope')
    sources={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES}
    for p in [ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_SPEC.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'COORDINATOR_AUDIT_PLAN.md',
        OLD/'INVENTORY.json',OLD/'PROTOCOL_V04.json',META,NORM,MASK]:sources[str(p)]=sha(p)
    for name in meta['source_metadata']:sources[name]=sha(name)
    inputs={}
    for p,expected in inv['inputs'].items():need(stamp(p)==expected,'Original frozen input '+p);inputs[p]=expected
    for a in meta['audio_sources']:
        expected=dict(bytes=a['NPZ_file_bytes'],mtime_ns=a['NPZ_mtime_ns']);need(stamp(a['path'])==expected,'Original audio metadata identity');inputs[a['path']]=expected
    need(shutil.disk_usage(ROOT).free>=64*GIB+8*GIB,'Full new root admission without deleting anything')
    settings=dict(task='PUB-01-S03_SS07',stage='D44_LONG_WINDOW_JOINT_ACOUSTICS',patient_data='FORBIDDEN',sources=sources,inputs=inputs,
        audio_sources=meta['audio_sources'],seeds=SEEDS,roles=ROLES,TRAIN_records=426,TRAIN_people=70,VAL_records=49,VAL_people=49,VAL_blocks=752,VAL_valid_points=2887631,
        source_contract='Existing64Hz preprocessed EEG, fixed physical envelope and oldTRAIN norm; nominal same-index audio j/64, physical sync unproved',
        target_norm_count=24107520,target_norm_support='Perrecord union-prefix covered by full1920/hop960 windows, record-repeated source weights, noVAL',
        Mel=dict(audio_fs=48000,n_fft=1200,win=1200,Hann='periodic',hop=375,center=True,pad='constant0 600 eachside',power='one-sided absFFT squared, unnormalized FFT, no interior doubling',
            bands=10,fmin=0,fmax=5000,scale='Slaney',norm='Slaney area',log=False,decimate='Explicit41tap firwin(.5,Kaiser5),1/2 constant0 compensated delay, t0'),
        parameters=dict(L_E=628131,L_EM=632001,common=627744,paper_64ch=631425,adaptation_difference=576),
        initializer='CPU-only forked default_generator seed; extra11-output head seed+440000 isolated; envelope row copied exactly; common CUDA streams unchanged',
        value_gate_mapping='Grouped depthwise channel multiplier2 -> reshape[B,96,2,T] same-channel pair',
        settings=dict(window=1920,hop=960,batch=8,epochs=60,shuffle='np.random.default_rng(SeedSequence([seed,44,epoch])) no replacement, roles identical',
            AdamW=dict(lr=.0003,wd=.01,betas=[.9,.999],eps=1e-8),clip_L2=5,FP32=True,AMP=False,TF32=False,
            scheduler='ReduceLROnPlateau max/factor.5/pat2/threshold0abs/cooldown0/minlr1e-7/eps1e-8 afterVAL',
            loss='perwindow output mean covariance/sqrt((var_pred+1e-8)(var_target+1e-8)); env+mean10Mel, fused+.1local+.1context',selection='Earliest strict max49-person macro envelope r, epochs0..59 only'),
        TRAIN_windows_per_epoch=24686,updates_per_epoch=3086,tail_batch=6,formal_updates=1110960,formal_TRAIN_windows=8886960,
        formal_TRAIN_input_and_env_points=17062963200,formal_Mel_scalar_targets=85314816000,
        VAL_passes=360,VAL_calls=76320,VAL_windows=561600,VAL_input_points=1078272000,
        calibration=dict(fits=6,TRAIN_model_records=2556,calls=10662,windows=77370,input_points=148550400,target_points=145782756,
            support='All original commonN full426TRAIN points',method='One global positive OLS slope/intercept; no perperson/story/VAL, degenerate/nonpositive -> CALIBRATION_FAILED',
            selected_TRAIN_fused_FP64_bytes=1166262048,additional_optimizer_updates=0),
        main_score='Same original752 positive Hann blocks; finite physical values, exact zero-variance r0, block->person->49eq',
        VAL_cache='Three physical envelope heads FP64, two last/two best banks bound to original epoch and weights; no earlier suffix overwrite',
        fixed_ensemble_rules=['L_E_3SEED','L_EM_3SEED'],ensemble='Equal physical calibrated selected fused waves; 0newNN/weight search, unavailable if any required calibration failed',
        maximum_workers=2,CPUs=4,worker_RSS_cap=16*GIB,worker_GPU_cap=20*GIB,GPU_reserve=4*GIB,host_RAM_reserve=64*GIB,
        root_cap=8*GIB,SATA_reserve=64*GIB,feature_wall_cap=3600,engineering_wall_cap=900,fit_wall_cap=24*3600,queue_wall_cap=96*3600,
        engineering_updates_cap=4,engineering='Two discarded TRAIN updates perrole, actualB8 plus actualB6; noVAL pilot; not formal initialization',
        synthetic='Finite independent PCC gradients/constants, same-channel sentinel, pairing/RNG, true-tail mapping and sampler; noextra real engineering',
        formal_requires_actual_source_review=True,fresh_only=True,resume_allowed=False,automatic_retry=False,old_test_reads=0,external_reads=0)
    write(PROTOCOL,settings);write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(PROTOCOL),stage='APPROVED_FEATURES_AND_FOUR_UPDATES_ONLY_BEFORE_ACTUAL_FORMAL_REVIEW'))
    print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(sources),stamps=len(inputs))))

def prepared():
    p=read(PROTOCOL);need(sha(PROTOCOL)==read(ROOT/'FROZEN.json')['protocol_sha256'],'Frozen original protocol')
    for path,h in p['sources'].items():need(sha(path)==h,'Frozen actual source/small asset '+path)
    for path,s in p['inputs'].items():need(stamp(path)==s,'Original payload stamp '+path)
    return p

def feature_binding():
    manifest=read(ROOT/'FEATURE_MANIFEST.json');need(read(ROOT/'FEATURE_COMPLETED.json')['passed'] and read(ROOT/'FEATURE_EXIT.json')['exit_code']==0,'Actual complete features')
    for x in manifest['features']:need(stamp(x['path'])==x['stamp'],'New feature identity at preparation')
    need(sha(ROOT/'TRAIN_TARGET_NORM.npz')==manifest['target_norm_sha256'],'Actual TRAIN target norm bytes')
    return manifest

def formal():
    p=prepared();b=read(ROOT/'FORMAL_BINDING.json')
    need(b['protocol_sha256']==sha(PROTOCOL),'Final binding protocol')
    for path,h in b['small_assets'].items():need(sha(path)==h,'Actual prepared feature/engineering receipt changed')
    for path,s in b['feature_stamps'].items():need(stamp(path)==s,'Feature bytes changed since extraction SHA')
    return p

def bounded(kind):
    p=prepared();need(kind in ['FEATURE','ENGINEERING'],'Bounded approved stages only')
    need(not (ROOT/(kind+'_PROCESS.json')).exists(),'Do not duplicate approved numeric preparation')
    if kind=='ENGINEERING':feature_binding()
    env=os.environ|{'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
    env['CUDA_VISIBLE_DEVICES']='' if kind=='FEATURE' else GPUS[0]
    if kind=='ENGINEERING':resources(p,{})
    log=ROOT/(kind+'.log');script='features' if kind=='FEATURE' else 'engineering';begin=time.monotonic()
    with log.open('xb') as f:child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'numeric','--kind',script],env=env,stdout=f,stderr=subprocess.STDOUT)
    ident=identity(child.pid);write(ROOT/(kind+'_PROCESS.json'),ident)
    timeout=p['feature_wall_cap'] if kind=='FEATURE' else p['engineering_wall_cap']
    try:code=child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:child.terminate();
    if child.poll() is None:
        try:code=child.wait(timeout=60)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
    else:code=child.wait()
    write(ROOT/(kind+'_EXIT.json'),dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
    need(code==0 and read(ROOT/(kind+'_COMPLETED.json'))['passed'],'Approved bounded stage failed; retain original source/exit')
    print(json.dumps(read(ROOT/(kind+'_EXIT.json'))))

def bind():
    p=prepared();m=feature_binding();e=read(ROOT/'ENGINEERING_COMPLETED.json')
    need(e['passed'] and e['real_optimizer_updates']==4 and read(ROOT/'ENGINEERING_EXIT.json')['exit_code']==0,'Exactly4 discarded realupdates and true exit0')
    small={}
    for name in ['FEATURE_COMPLETED.json','FEATURE_MANIFEST.json','FEATURE_SYNTHETIC.json','FEATURE_EXIT.json','TRAIN_TARGET_NORM.npz','MODEL_SYNTHETIC.json','ENGINEERING_COMPLETED.json','ENGINEERING_EXIT.json']:
        small[str(ROOT/name)]=sha(ROOT/name)
    forecast=46*128+105922880+4*6*2935045*3*8+2*2935045*3*8+1166262048+6*128+2*24297126*8+512*1024**2
    need(forecast<8*GIB,'Complete bank+TRAIN outputs/checkpoint/temp root budget')
    projection=max(x['wall_seconds'] for r in e['results'] for x in r['steps'])*185160
    write(ROOT/'FORMAL_BINDING.json',dict(protocol_sha256=sha(PROTOCOL),small_assets=small,feature_stamps={x['path']:x['stamp'] for x in m['features']},
        forecast_persistent_plus_atomic_bytes=forecast,engineering_real_updates=4,discarded_states_not_formal_initializers=True,
        crude_cold_step_upper_seconds_projection=projection,projection_not_ETA=True,fit_wall_cap=p['fit_wall_cap'],
        note='Engineering firstB8 and lastB6 only, cold costs and differentbatch; no measured fullqueue ETA or performance-driven budget change'))
    print(json.dumps(read(ROOT/'FORMAL_BINDING.json')))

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

def numeric(kind,role=None,seed=None,slot=0):
    p=prepared();os.sched_setaffinity(0,list(range(slot*4,slot*4+4)));own=identity()
    if kind in ['features','engineering']:
        name='FEATURE' if kind=='features' else 'ENGINEERING';expected='' if kind=='features' else GPUS[0]
        need(os.environ.get('CUDA_VISIBLE_DEVICES')==expected,'Bounded-stage own GPU environment')
        write(ROOT/(name+'_PREIMPORT.json'),dict(**own,CPU_affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(PROTOCOL)))
        module=__import__('pub_01_s03_ss07_long_window_'+kind,fromlist=['run']);module.run();return
    p=formal();need(role in ROLES and seed in SEEDS and slot in [0,1],'Only six fixed jobs')
    folder=ROOT/'fits'/f'{role}_seed{seed}';deadline=time.monotonic()+20
    while not (folder/'PARENT_PROCESS.json').exists():need(time.monotonic()<deadline,'Parent actual registration');time.sleep(.05)
    registered=read(folder/'PARENT_PROCESS.json');need(all(own[k]==registered[k] for k in own) and os.environ.get('CUDA_VISIBLE_DEVICES')==GPUS[slot],'Scientific worker actual identity/GPU')
    write(folder/'PREIMPORT.json',dict(**own,CPU_affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(PROTOCOL)))
    try:
        import pub_01_s03_ss07_long_window_train as tr
        tr.fit(role,seed,folder)
    except BaseException:
        write(folder/'FAILURE.json',dict(error=traceback.format_exc(),process=own,resume_allowed=False));raise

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
        for key,expected in [('windows',8886960),('envelope_target_points',17062963200),('Mel_scalar_targets',85314816000)]:need(sum(r[key] for r in rows)==expected,'Full target budget '+key)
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

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','features','engineering','bind','launch','supervise','numeric']);parser.add_argument('--kind');parser.add_argument('--role');parser.add_argument('--seed',type=int);parser.add_argument('--slot',type=int,default=0);a=parser.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='features':bounded('FEATURE')
    elif a.action=='engineering':bounded('ENGINEERING')
    elif a.action=='bind':bind()
    elif a.action=='launch':launch()
    elif a.action=='supervise':supervise()
    elif a.kind=='finalize':
        os.sched_setaffinity(0,[0,1,2,3]);import pub_01_s03_ss07_long_window_train as tr;tr.finalize()
    else:numeric(a.kind,a.role,a.seed,a.slot)
