"""D35 stdlib admission: preserved engineering and fresh-only personal queue."""
import argparse
from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_personal_hq_control_20261202'
D34=BASE/'s03_hq_decaf_strong_20261202'
D29=BASE/'s03_personal_transformer_control_20261118'
PYTHON=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9';GIB=1024**3
NAMES=['pub_01_s03_ss07_personal_hq'+x+'.py' for x in ['', '_core','_engineering']]
FORMAL_PROTOCOL=ROOT/'PROTOCOL_V01.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,obj,live=False):
    path=Path(path)
    if not path.is_relative_to(ROOT):raise RuntimeError('Only independent D35 root writable')
    temp=path.with_suffix(path.suffix+'.writing') if live else path
    with temp.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:os.replace(temp,path)


def identity(pid):
    p=Path('/proc')/str(pid);s=(p/'stat').read_text();fields=s[s.rindex(')')+2:].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(fields[19]))


def tree_bytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total


def engineering_protocol():
    p=read(ROOT/'ENGINEERING_PROTOCOL_V01.json')
    for path,digest in p['source_and_small_assets'].items():
        if sha(path)!=digest:raise RuntimeError('Actual source/small asset changed '+path)
    for path,stamp in p['existing_artifact_stamps'].items():
        s=Path(path).stat()
        if dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)!=stamp:raise RuntimeError('Frozen existing artifact changed '+path)
    return p


def prepare():
    if sha(D29/'INPUTS.json')!='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c':raise RuntimeError('Original personal data manifest')
    geometry=read(ROOT/'COORDINATOR_GEOMETRY.json')
    if geometry['per_all_people_one_pass']['native320_windows']!=968520:raise RuntimeError('Effective native contributor budget')
    files={str(Path(__file__).parent/name):sha(Path(__file__).parent/name) for name in NAMES}
    for path in [ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_GEOMETRY.json',D29/'INPUTS.json',
        D34/'input_v05/pub_01_s03_ss07_hq_decaf_model.py',D34/'engineering_v01/TRAIN_NORM.npz',
        BASE/'s03_seawave_seen_reference_20261106/author/cyclic_scheduler.py',
        Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')]:files[str(path)]=sha(path)
    source_ids={r['server_path']:r for r in read(D34/'SERVER_ONLY_ARTIFACTS.json')}
    stamps={};inherit={}
    for seed in [1024,2026,31415]:
        folder=D34/'fits'/('HQ_seed'+str(seed));selected=read(folder/'SELECTED.json');refs={}
        for name in ['SELECTED.pt','SELECTED_CACHE.npz','TRAIN_AFFINE.npz']:
            path=folder/name;prior=source_ids[str(path)];s=path.stat()
            if (s.st_size,s.st_mtime_ns)!=(prior['bytes'],prior['mtime_ns']):raise RuntimeError('Existing D34 identity stamp')
            refs[name]=prior;stamps[str(path)]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
        if refs['SELECTED.pt']['sha256']!=selected['checkpoint_sha256'] or refs['SELECTED_CACHE.npz']['sha256']!=selected['cache_sha256']:raise RuntimeError('Frozen selected weight/cache SHA ledger')
        files[str(folder/'SELECTED.json')]=sha(folder/'SELECTED.json');files[str(folder/'TRAIN_AFFINE.npz')]=sha(folder/'TRAIN_AFFINE.npz')
        inherit[str(seed)]=dict(epoch=selected['epoch'],artifacts=refs)
    for path,stamp in read(D34/'PROTOCOL_V02.json')['array_stamps'].items():stamps[path]=stamp
    rows=read(D29/'INPUTS.json')['personal_train']['sub-001'];ends=[];count=0
    for row in rows:count+=(row['common_samples']-512)//6+1;ends.append(count)
    shapes=[]
    for step in range((count+7)//8):
        first=step*8;last=min(first+8,count);native=tail=segments=0
        while first<last:
            j=bisect_right(ends,first);base=ends[j-1] if j else 0;end=min(last,ends[j]);n=rows[j]['common_samples'];stop=((n-192)//96)*96+191
            left=max((first-base)*6,1)//320;right=(min((end-1-base)*6+512,stop)-1)//320
            native+=right-left+1;tail+=left<=n//320<=right;segments+=1;first=end
        shapes.append(dict(source_ordered_step=step,native320_windows=native,tail320_windows=tail,record_segments=segments,physical_batch_size=min(8,count-step*8)))
    max_native=max(s['native320_windows'] for s in shapes)
    if max_native!=5:raise RuntimeError('Engineering person must exercise known maximum5 native inputs')
    selected=[0,next(s['source_ordered_step'] for s in shapes if s['native320_windows']==max_native)]
    selected.append(next(s['source_ordered_step'] for s in shapes if s['tail320_windows']>0 and s['source_ordered_step'] not in selected))
    selected.append(len(shapes)-1)
    if len(set(selected))!=4 or not any(shapes[i]['record_segments']>1 for i in selected):raise RuntimeError('Four targeted max/cross/tail cases')
    obj=dict(task='PUB-01-S03_SS07',stage='D35_BOUNDED_ENGINEERING_ONLY',patient_data='FORBIDDEN',
        source_and_small_assets=files,existing_artifact_stamps=stamps,inherit=inherit,
        SHA_policy='Reuse already independently checked weight/cache byte identities plus exact OS stamps; no raw-array hashing',
        real_TRAIN_optimizer_updates_cap=4,subject='sub-001',seed=1024,VAL_performance_pilot=False,
        selected_source_steps=selected,selected_shapes=[shapes[i] for i in selected],
        synthetic_output_atol=2e-12,synthetic_gradient_atol=2e-10,
        GPU=GPU,CPUs=[0,1,2,3],worker_RSS_cap=8*GIB,worker_GPU_cap=8*GIB,
        engineering_wall_cap=900,root_cap=32*GIB,SATA_reserve=64*GIB,
        float32_model=True,float64_supervision_and_fixed_bridge=True,TF32=False,AMP=False,resume_allowed=False)
    write(ROOT/'ENGINEERING_PROTOCOL_V01.json',obj);print(json.dumps(dict(protocol_sha256=sha(ROOT/'ENGINEERING_PROTOCOL_V01.json'),frozen_sources=len(files))))


def launch():
    p=engineering_protocol()
    if (ROOT/'ENGINEERING_PROCESS.json').exists():raise RuntimeError('No duplicate engineering launch')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=10)
    if p['GPU'] in clients:raise RuntimeError('Designated GPU occupied')
    if shutil.disk_usage(ROOT).free<p['SATA_reserve']+p['root_cap']:raise RuntimeError('Storage admission')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'engineering-supervise'],stdout=(ROOT/'ENGINEERING_SUPERVISOR.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    ident=identity(child.pid);write(ROOT/'ENGINEERING_PROCESS.json',ident);print(json.dumps(ident))


def supervise():
    p=engineering_protocol();env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['GPU'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'engineering-worker'],env=env,stdout=(ROOT/'ENGINEERING_WORKER.log').open('xb'),stderr=subprocess.STDOUT)
    ident=identity(child.pid);write(ROOT/'ENGINEERING_WORKER_PROCESS.json',ident);begin=time.monotonic()
    try:
        while child.poll() is None:
            try:
                status=(Path('/proc')/str(child.pid)/'status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            if time.monotonic()-begin>p['engineering_wall_cap'] or rss>p['worker_RSS_cap']:raise RuntimeError('Bounded engineering wall/RSS cap')
            if tree_bytes()>p['root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:raise RuntimeError('Storage cap')
            time.sleep(.5)
        code=child.wait();write(ROOT/'ENGINEERING_EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        if code!=0:raise RuntimeError('Engineering worker exit '+str(code))
        write(ROOT/'ENGINEERING_SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        if child.poll() is None:child.terminate()
        code=child.wait();write(ROOT/'ENGINEERING_FAILURE.json',dict(error=traceback.format_exc(),worker_exit=code));raise


def worker():
    p=engineering_protocol();os.sched_setaffinity(0,p['CPUs'])
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=p['GPU'] or sorted(os.sched_getaffinity(0))!=p['CPUs']:raise RuntimeError('Bound worker identity')
    write(ROOT/'ENGINEERING_PREIMPORT.json',dict(**identity(os.getpid()),GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=p['CPUs']))
    import pub_01_s03_ss07_personal_hq_engineering as eng
    eng.run(ROOT,write,sha)


def formal_protocol():
    p=read(FORMAL_PROTOCOL);frozen=read(ROOT/'FROZEN_V01.json')
    if sha(FORMAL_PROTOCOL)!=frozen['protocol_sha256']:raise RuntimeError('Frozen protocol binding')
    for path,digest in p['source_and_small_assets'].items():
        if sha(path)!=digest:raise RuntimeError('Frozen source/small asset changed '+path)
    for path,stamp in p['existing_artifact_stamps'].items():
        s=Path(path).stat()
        if dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)!=stamp:raise RuntimeError('Existing immutable artifact changed '+path)
    return p


def formal_prepare():
    # Original engineering input_v01 and its protocol remain immutable.
    eng=read(ROOT/'ENGINEERING_PROTOCOL_V01.json');receipt=read(ROOT/'engineering_v01/COMPLETED.json')
    if not receipt['passed'] or read(ROOT/'ENGINEERING_EXIT.json')['exit_code']!=0:raise RuntimeError('Required existing engineering success')
    for path,digest in eng['source_and_small_assets'].items():
        if sha(path)!=digest:raise RuntimeError('Original executed engineering source/asset changed '+path)
    inv=read(D29/'INPUTS.json');geometry=read(ROOT/'COORDINATOR_GEOMETRY.json')
    people={r['subject']:r for r in geometry['people']};subjects=sorted(inv['personal_train'])
    if set(people)!=set(subjects) or len(subjects)!=49:raise RuntimeError('Exact all-person geometry')
    files={str(Path(__file__).parent/name):sha(Path(__file__).parent/name) for name in NAMES+[NAMES[0].replace('.py','_train.py')]}
    for path,digest in eng['source_and_small_assets'].items():
        if '/input_v01/' not in path:files[path]=digest
    for path in [ROOT/'ENGINEERING_PROTOCOL_V01.json',ROOT/'engineering_v01/COMPLETED.json',ROOT/'ENGINEERING_EXIT.json',
                 ROOT/'ENGINEERING_SUPERVISOR_EXIT.json',D34/'PROTOCOL_V02.json',D34/'SERVER_ONLY_ARTIFACTS.json']:
        files[str(path)]=sha(path)
    fixed={'TRAIN_norm':dict(server_path=str(D34/'engineering_v01/TRAIN_NORM.npz'),sha256=sha(D34/'engineering_v01/TRAIN_NORM.npz')),'seed_affine':{}}
    for seed in [1024,2026,31415]:
        folder=D34/'fits'/('HQ_seed'+str(seed))
        for name in ['original_BLOCKS.csv','TRAIN_AFFINE.npz','SELECTED.json']:files[str(folder/name)]=sha(folder/name)
        fixed['seed_affine'][str(seed)]=dict(server_path=str(folder/'TRAIN_AFFINE.npz'),sha256=sha(folder/'TRAIN_AFFINE.npz'))
    q=sum(r['common_samples']//320 for r in inv['phases']['val'])
    calls=sum((r['common_samples']//320+63)//64 for r in inv['phases']['val'])
    current=receipt['CURRENT']['bytes'] if 'CURRENT' in receipt else (ROOT/'engineering_v01/CURRENT.pt').stat().st_size
    selected=(ROOT/'engineering_v01/MODEL_ONLY_EXAMPLE.pt').stat().st_size
    measured=147*(current+selected)+8*current
    # Extra 4KiB per full state covers larger history/metadata; 2MiB per fit
    # covers selected prediction, scalar trajectories, CSVs and identity receipts.
    forecast=measured+155*4096+147*2*1024**2+tree_bytes()
    if forecast>=32*GIB:raise RuntimeError('Measured checkpoint/cache/state storage admission')
    gpu_rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=10).splitlines()
    GPUs=[x.strip() for x in gpu_rows if x.strip()]
    if len(GPUs)!=2 or GPU not in GPUs:raise RuntimeError('Original two L40 GPU inventory')
    # Retain known first GPU order, then its other physical peer.
    GPUs=[GPU,next(x for x in GPUs if x!=GPU)]
    p=dict(task='PUB-01-S03_SS07',stage='D35_PERSONAL_HQ_FORMAL',patient_data='FORBIDDEN',
        source_and_small_assets=files,existing_artifact_stamps=eng['existing_artifact_stamps'],inherit=eng['inherit'],
        fixed_transform_identities=fixed,subjects=subjects,seeds=[1024,2026,31415],per_subject_budget=people,
        original_D34_protocol_sha256=sha(D34/'PROTOCOL_V02.json'),engineering_updates=4,engineering_initializer_reused=False,
        TRAIN_records=305,VAL_records=49,frame=512,hop=6,batch=8,epochs_cap=21,patience=5,strict_r_improvement=True,
        includes_epoch_minus1=True,shuffle=False,optimizer='AdamW',lr=1e-5,weight_decay=.01,
        scheduler='Original CyclicLRWithRestarts: epoch-start step; AdamW.step then batch_step; 10/1.2/cosine/min_lr1e-7',
        loss='.8 batch effective-point MSE - .2 mean(window r); sqrt(SSp*SSy).clamp_min(1e-5)',
        native_window=320,TRAIN_tail='Keep complete global320 prefix; append only valid tail suffix from true input [N-320,N)',
        VAL_deployment='Unchanged D34 global320 nonoverlap/B64; identical original752 blocks; no additional baseline pilot',
        initial_baseline_reproduction='Each required individual minus1 validation checks D34 physical cache and original_BLOCKS',
        incumbent_prediction_absolute_tolerance=2e-5,incumbent_block_absolute_tolerance=1e-5,
        upper_3seeds_21passes=geometry['upper_3seeds_21passes'],
        validation_upper=dict(native320_windows=q*66,native_forward_calls=calls*66,native320_input_sample_times=q*66*320,individual_evaluations=147*22),
        GPUs=GPUs,CPUs_per_worker=4,max_workers=8,max_workers_per_GPU=4,admission_levels=[2,4,8],ramp_updates=100,ramp_stable_seconds=20,
        admission_basis='Only registered worker identity/actual complete own-TRAIN cache and real formal updates/resource margins; no performance criterion',
        worker_RSS_cap=4*GIB,worker_GPU_cap=3*GIB,GPU_free_reserve=4*GIB,host_RAM_reserve=64*GIB,
        fit_wall_cap=24*3600,queue_wall_cap=336*3600,wall_caps_are_protective_not_ETA=True,
        root_cap=32*GIB,SATA_reserve=64*GIB,measured_CURRENT_bytes=current,measured_model_only_bytes=selected,
        checkpoint_concurrent_atomic_bytes=measured,persistent_forecast_bytes=forecast,
        disk_forecast_notes='147 CURRENT plus model-only SELECTED; eight CURRENT atomic temporaries; engineering evidence; per-fit prediction/trajectory allowance. No inherited checkpoint copies.',
        resume_allowed=False,automatic_retry=False,personal_or_VAL_scale_fits=0,TF32=False,AMP=False,model_dtype='float32',physical_dtype='float64',
        SHA_policy=eng['SHA_policy'])
    write(FORMAL_PROTOCOL,p);write(ROOT/'FROZEN_V01.json',dict(protocol_sha256=sha(FORMAL_PROTOCOL),source_and_small_assets=files,formal_started=False))
    print(json.dumps(dict(protocol_sha256=sha(FORMAL_PROTOCOL),source_count=len(files),stamps=len(p['existing_artifact_stamps']),checkpoint_atomic_bytes=measured,persistent_forecast_bytes=forecast,validation_upper=p['validation_upper'])))


def probe(p,active,retired=()):
    if tree_bytes()>p['root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:raise RuntimeError('Root/SATA resource boundary')
    mem=dict((a,int(b.split()[0])*1024) for a,b in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()))
    if mem['MemAvailable']<p['host_RAM_reserve']:raise RuntimeError('Host RAM reserve')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    free={a.strip():int(b.strip())*1024**2 for a,b in (line.split(',') for line in gpu.splitlines())}
    if any(free[x]<p['GPU_free_reserve'] for x in p['GPUs']):raise RuntimeError('GPU physical free reserve')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
    allowed={r['process'].pid for r in active.values()}|set(retired);actual={}
    for line in clients.splitlines():
        fields=[s.strip() for s in line.split(',')]
        if len(fields)!=3 or fields[0] not in p['GPUs']:continue
        pid=int(fields[1])
        if pid not in allowed:raise RuntimeError('Unexpected GPU compute client '+str(pid))
        used=int(fields[2])*1024**2
        if used>p['worker_GPU_cap']:raise RuntimeError('Worker actual GPU memory boundary')
        actual[pid]=used
    return dict(GPU_free_bytes=free,worker_GPU_bytes=actual,MemAvailable=mem['MemAvailable'],root_bytes=tree_bytes())


def formal_launch():
    p=formal_protocol();review=read(ROOT/'EXECUTION_REVIEW.json')
    if not review['passed'] or review['protocol_sha256']!=sha(FORMAL_PROTOCOL):raise RuntimeError('Actual bound execution review required')
    if (ROOT/'PROCESS.json').exists():raise RuntimeError('Unique original queue only, no automatic retry')
    probe(p,{})
    if shutil.disk_usage(ROOT).free<p['SATA_reserve']+p['persistent_forecast_bytes']:raise RuntimeError('Projected storage admission')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],stdout=(ROOT/'SUPERVISOR.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    ident=identity(child.pid);write(ROOT/'PROCESS.json',ident);print(json.dumps(ident))


def worker_identity(p,row,slot):
    child=row['process']
    try:actual=identity(child.pid)
    except FileNotFoundError:
        if child.poll() is not None:return False
        raise
    if actual!=row['identity']:raise RuntimeError('Original registered worker identity changed')
    try:
        status=(Path('/proc')/str(child.pid)/'status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
    except (FileNotFoundError,StopIteration):
        child.poll();return False
    if rss>p['worker_RSS_cap'] or time.monotonic()-row['begin']>p['fit_wall_cap']:raise RuntimeError('Worker RSS/24h boundary')
    pre=row['folder']/'PREIMPORT.json'
    if pre.exists():
        own=read(pre)
        if any(own[k]!=actual[k] for k in actual) or own['GPU']!=p['GPUs'][slot%2] or own['CPU_affinity']!=list(range(slot*4,slot*4+4)):raise RuntimeError('Actual scientific binding mismatch')
    return True


def aggregate(p,receipts,begin):
    completed=[read(ROOT/'fits'/key/'COMPLETED.json') for key in receipts]
    if len(completed)!=147 or any(not r['passed'] for r in completed):raise RuntimeError('Complete all147 exact matrix')
    counters={k:sum(r['training'][k] for r in completed) for k in completed[0]['training']}
    val={k:sum(r['validation'][k] for r in completed) for k in completed[0]['validation']}
    if counters['native_forward_calls']!=sum(r['updates'] for r in completed):raise RuntimeError('Training calls equal actual updates')
    cap=p['upper_3seeds_21passes']
    checks={'physical512_spans':'spans','valid_target_points':'valid_target_presentations','native320_windows':'native320_windows','tail320_windows':'tail320_windows'}
    if sum(r['updates'] for r in completed)>22415400 or any(counters[k]>cap[v] for k,v in checks.items()):raise RuntimeError('Frozen scientific upper limit')
    if any(val[k]>p['validation_upper'][k] for k in val):raise RuntimeError('Frozen validation upper limit')
    seed_rows=[]
    for seed in p['seeds']:
        rows=[r for r in completed if r['seed']==seed]
        seed_rows.append(dict(seed=seed,people=len(rows),initial_r=sum(r['initial_r'] for r in rows)/49,
            selected_r=sum(r['selected_r'] for r in rows)/49,initial_MSE=sum(r['initial_MSE'] for r in rows)/49,
            selected_MSE=sum(r['selected_MSE'] for r in rows)/49,updates=sum(r['updates'] for r in rows),fallback_minus1=sum(r['selected_epoch']==-1 for r in rows)))
    write(ROOT/'SUMMARY.json',dict(seeds=seed_rows,mean_r=sum(r['selected_r'] for r in seed_rows)/3,mean_MSE=sum(r['selected_MSE'] for r in seed_rows)/3,
        completed=147,updates=sum(r['updates'] for r in completed),epochs=sum(r['epochs'] for r in completed),training=counters,validation=val,
        fit_body_worker_seconds=sum(r['wall_seconds'] for r in completed),fit_CPU_seconds=sum(r['CPU_seconds'] for r in completed),queue_wall_seconds=time.monotonic()-begin,
        Popen_wait_worker_seconds=sum(r['wall_seconds'] for r in receipts.values()),engineering_updates=4,protocol_sha256=sha(FORMAL_PROTOCOL)))
    write(ROOT/'COMPLETED.json',dict(passed=True,completed=147,updates=sum(r['updates'] for r in completed),summary_sha256=sha(ROOT/'SUMMARY.json'),all_true_Popen_wait=True))


def formal_supervise():
    p=formal_protocol();begin=time.monotonic();active={};receipts={};target=2;stable=time.monotonic();ramps=[]
    jobs=[(seed,subject) for seed in p['seeds'] for subject in p['subjects']];pending=list(jobs)
    (ROOT/'fits').mkdir(exist_ok=False)
    def interrupted(signum,frame):raise RuntimeError('Supervisor signal '+str(signum)+'; fresh-only items cannot auto-resume')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while pending or active:
            for slot,row in list(active.items()):
                child=row['process'];code=child.poll()
                if code is None:
                    worker_identity(p,row,slot);continue
                code=child.wait();receipt=dict(**row['identity'],exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-row['begin'])
                write(row['folder']/'EXIT.json',receipt);receipts[row['key']]=receipt;del active[slot]
                if code!=0 or not read(row['folder']/'COMPLETED.json')['passed']:raise RuntimeError('Original formal fit failed '+row['key'])
            if time.monotonic()-begin>p['queue_wall_cap']:raise RuntimeError('Protective336h queue boundary')
            resources=probe(p,active,[r['PID'] for r in receipts.values()])
            if target<8 and len(active)==target and time.monotonic()-stable>=p['ramp_stable_seconds']:
                progress=[]
                for row in active.values():
                    path=row['folder']/'PROGRESS.json';progress.append(read(path) if path.exists() else {})
                if all(x.get('initial_cache_loaded') and x.get('updates',0)>=p['ramp_updates'] for x in progress):
                    target=4 if target==2 else 8;stable=time.monotonic()
                    ramp=dict(target=target,elapsed_seconds=stable-begin,actual_updates=[x['updates'] for x in progress],resources=resources,performance_values_read=False)
                    ramps.append(ramp);write(ROOT/('ADMISSION_'+str(target)+'.json'),ramp)
            for slot in range(target):
                if slot in active or not pending:continue
                seed,subject=pending.pop(0);key=str(seed)+'_'+subject;folder=ROOT/'fits'/key;folder.mkdir(exist_ok=False)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['GPUs'][slot%2],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
                child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'fit','--seed',str(seed),'--subject',subject,'--slot',str(slot)],env=env,
                    stdout=(folder/'worker.log').open('xb'),stderr=subprocess.STDOUT)
                ident=identity(child.pid);write(folder/'PARENT_PROCESS.json',dict(**ident,key=key,slot=slot,GPU=p['GPUs'][slot%2]))
                active[slot]=dict(process=child,identity=ident,key=key,folder=folder,begin=time.monotonic())
            write(ROOT/'QUEUE.json',dict(completed=len(receipts),pending=len(pending),target_workers=target,
                active=[dict(key=r['key'],slot=s,**r['identity']) for s,r in active.items()],elapsed_seconds=time.monotonic()-begin,resources=resources),live=True)
            time.sleep(5)
        aggregate(p,receipts,begin)
        write(ROOT/'SUPERVISOR_EXIT.json',dict(exit_code=0,all_true_Popen_wait=True,passed=True,wall_seconds=time.monotonic()-begin))
        write(ROOT/'EXIT.json',dict(exit_code=0,supervisor_actual_clean_end=True))
    except BaseException:
        error=traceback.format_exc()
        for row in active.values():
            if row['process'].poll() is None:row['process'].terminate()
        for row in active.values():
            child=row['process']
            try:code=child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
            write(row['folder']/'EXIT.json',dict(**row['identity'],exit_code=code,true_Popen_wait=True,supervisor_failure=True))
        write(ROOT/'FAILURE.json',dict(error=error,automatic_retry=False,completed=len(receipts),active_keys=[r['key'] for r in active.values()]))
        write(ROOT/'SUPERVISOR_EXIT.json',dict(exit_code=1,all_true_Popen_wait=True,passed=False));write(ROOT/'EXIT.json',dict(exit_code=1));raise


def formal_fit(seed,subject,slot):
    p=formal_protocol()
    if seed not in p['seeds'] or subject not in p['subjects'] or not 0<=slot<8:raise RuntimeError('Only frozen jobs')
    os.sched_setaffinity(0,list(range(slot*4,slot*4+4)))
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=p['GPUs'][slot%2]:raise RuntimeError('Actual assigned GPU')
    folder=ROOT/'fits'/(str(seed)+'_'+subject);deadline=time.monotonic()+15
    while not (folder/'PARENT_PROCESS.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Missing actual parent registration')
        time.sleep(.05)
    own=identity(os.getpid());registered=read(folder/'PARENT_PROCESS.json')
    if any(own[k]!=registered[k] for k in own):raise RuntimeError('Parent registered actual worker')
    write(folder/'PREIMPORT.json',dict(**own,GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=sorted(os.sched_getaffinity(0)),protocol_sha256=sha(FORMAL_PROTOCOL)))
    try:
        import pub_01_s03_ss07_personal_hq_train as training
        training.fit(seed,subject,slot)
    except BaseException:
        write(folder/'FAILURE.json',dict(error=traceback.format_exc(),process=own,resume_allowed=False));raise


if __name__=='__main__':
    actions={'prepare':prepare,'engineering-launch':launch,'engineering-supervise':supervise,'engineering-worker':worker,
        'formal-prepare':formal_prepare,'launch':formal_launch,'supervise':formal_supervise}
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=list(actions)+['fit']);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--seed',type=int);parser.add_argument('--subject');parser.add_argument('--slot',type=int);args=parser.parse_args()
    if args.resume:raise RuntimeError('D35 fresh-start-only, no resume before scientific imports')
    if args.action=='fit':formal_fit(args.seed,args.subject,args.slot)
    else:actions[args.action]()
