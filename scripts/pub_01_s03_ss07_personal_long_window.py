"""D45 stdlib prepare/admission/true-exit controller. Fresh-only, no engineering stage."""
import argparse,hashlib,json,os,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_personal_long_window_20261204';D44=BASE/'s03_long_window_joint_acoustics_20261203';D29=BASE/'s03_personal_transformer_control_20261118'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python';PROTOCOL=ROOT/'PROTOCOL_V01.json';GIB=1024**3
SEEDS=[1024,2026,31415];GPUS=['GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba']
NAMES=['pub_01_s03_ss07_personal_long_window'+s+'.py' for s in ['','_core','_train','_synthetic']]
sys.path.insert(0,str(D44/'input_v01'))
def need(ok,message):
    if not ok:raise RuntimeError(message)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def write(p,x,live=False):
    p=Path(p);need(p.is_relative_to(ROOT),'Only newD45 root writable')
    temp=p.with_name(p.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing') if live else p
    with temp.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:temp.replace(p)
def identity(pid=None):
    p=Path('/proc')/str(os.getpid() if pid is None else pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=int(p.name),UID=p.stat().st_uid,startticks=int(s[19]))
def tree_bytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total
def atomic_torch(path,x):
    import torch
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
    with temp.open('xb') as f:torch.save(x,f);f.flush();os.fsync(f.fileno())
    temp.replace(path)
def atomic_copy(source,path):
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
    with Path(source).open('rb') as a,temp.open('xb') as b:shutil.copyfileobj(a,b,1<<20);b.flush();os.fsync(b.fileno())
    temp.replace(path)

def prepare():
    need(sha(D29/'INPUTS.json')=='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c','Original D29 inputs')
    done=read(D44/'COMPLETED.json');need(done['passed'] and read(D44/'EXIT.json')['exit_code']==0,'Complete frozen D44 upstream')
    old=read(D44/'PROTOCOL_V01.json');inv=read(D29/'INPUTS.json');subjects=inv['subjects'];need(len(subjects)==49,'All original49 people')
    files={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES}
    for n in ['joint','model','data']:
        p=D44/'input_v01'/f'pub_01_s03_ss07_long_window_{n}.py';need(sha(p)==old['sources'][str(p)],'Unchanged actual D44 dependency');files[str(p)]=sha(p)
    import pub_01_s03_ss07_long_window_joint as original
    small=[ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'COORDINATOR_AUDIT_PLAN.md',D29/'INPUTS.json',
        D44/'PROTOCOL_V01.json',D44/'FORMAL_BINDING.json',D44/'COMPLETED.json',D44/'FEATURE_MANIFEST.json',original.MASK]
    for p in small:files[str(p)]=sha(p)
    assets={};inherit={};inputs={};budgets={};validation={}
    def asset(path,expected):
        actual=sha(path);need(actual==expected,'Actual inherited bytes '+str(path));value=dict(path=str(path),sha256=actual,stamp=stamp(path));assets[str(path)]=value;return value
    fm=read(D44/'FEATURE_MANIFEST.json')
    norms=[asset(original.NORM,old['sources'][str(original.NORM)]),asset(D44/'TRAIN_TARGET_NORM.npz',fm['target_norm_sha256'])]
    for seed in SEEDS:
        f=D44/'fits'/f'L_E_seed{seed}';c=read(f/'COMPLETED.json');cache=read(f/'SELECTED_CACHE.json');cal=read(f/'CALIBRATION_STATUS.json')
        need(c['passed'] and c['role']=='L_E' and c['seed']==seed and cal['valid'],'Only complete original E selected')
        inherit[str(seed)]=dict(initial=asset(f/'SELECTED.pt',c['selected_sha256']),cache=asset(f/cache['name'],cache['sha256']),affine=asset(f/'AFFINE.npz',cal['coefficient_sha256']),
            original_epoch=c['selected_epoch'],record_keys={r['record']:r['key'] for r in cache['records']},selected_metrics_path=str(f/'SELECTED_METRICS.json'),calibrated_metrics_path=str(f/'CALIBRATED_SELECTED_METRICS.json'))
        for n in ['COMPLETED.json','EXIT.json','SELECTED_CACHE.json','CALIBRATION_STATUS.json','SELECTED_METRICS.json','CALIBRATED_SELECTED_METRICS.json']:files[str(f/n)]=sha(f/n)
    for subject in subjects:
        rows=inv['personal_train'][subject];vals=[r for r in inv['phases']['val'] if r['subject']==subject]
        need(len(vals)==1 and all(r['subject']==subject and r['phase']=='train' for r in rows),'Exact own data allowlist')
        for r in rows+vals:
            for k in ['eeg_path','envelope_path']:
                path=r[k];expected=inv['inputs'][path];need(stamp(path)==expected,'Original EEG/target stamp');inputs[path]=expected
        windows=sum((r['common_samples']-1920)//960+1 for r in rows);n=vals[0]['common_samples'];native=(n+1919)//1920
        budgets[subject]=dict(records=len(rows),windows=windows,updates=(windows+7)//8,tail=windows%8 or 8,supervised_points=windows*1920,
            cache_points=sum(r['common_samples'] for r in rows+vals),cache_bytes=sum(r['common_samples'] for r in rows+vals)*65*4)
        validation[subject]=dict(records=1,windows=native,calls=(native+7)//8,input_points=native*1920,N=n)
    need(sum(x['records'] for x in budgets.values())==305 and sum(x['windows'] for x in budgets.values())==17505 and sum(x['updates'] for x in budgets.values())==2221,'Exact original personal geometry')
    need(sum(x['windows'] for x in validation.values())==1560 and sum(x['calls'] for x in validation.values())==212,'Exact same original VAL true-tail geometry')
    # Conservative schema bounds cover CURRENT four parameter-sized tensors plus history/RNG,
    # both model files, four perperson banks, concurrent atomic temporaries and scalar/log margin.
    max_n=max(x['N'] for x in validation.values());cache_four=sum(x['N'] for x in validation.values())*3*3*8*4
    checkpoint_per_fit=(24+4+4)*1024**2;atomic=8*(24+4)*1024**2+16*max_n*3*8
    forecast=147*checkpoint_per_fit+cache_four+147*2*1024**2+atomic+64*1024**2
    need(forecast<8*GIB and shutil.disk_usage(ROOT).free>=64*GIB+forecast,'Full retained/atomic space admission; no deletion')
    p=dict(task='PUB-01-S03_SS07',stage='D45_PERSONAL_LONG_WINDOW',patient_data='FORBIDDEN',seeds=SEEDS,subjects=subjects,source_and_small_assets=files,
        inherited_assets=assets,inputs=inputs,inherit=inherit,norms=norms,per_subject=budgets,per_VAL=validation,geometry=dict(TRAIN_records=305,VAL_records=49,VAL_blocks=752,VAL_points=2887631,all_people_windows=17505,all_people_updates=2221),
        updates_cap=139923,train_windows_cap=1102815,train_points_cap=2117404800,VAL_upper={k:sum(x[k] for x in validation.values())*63 for k in ['records','windows','calls','input_points']},
        settings=dict(parameters=628131,window=1920,hop=960,batch=8,epochs_cap=21,patience=5,initial_candidate=-1,lr=3e-5,wd=.01,betas=[.9,.999],eps=1e-8,clip5=True,
            scheduler='D44 ReduceLROnPlateau max/.5/pat2/threshold0abs/min1e-7/eps1e-8, step(baseline_r) once then aftereachVAL',
            shuffle='SeedSequence([seed,45,actual_integer_subject_id,epoch]); dropout SeedSequence(same+[1]).uint32 independent of queue',
            selection='Earliest strict person block-mean fused r with -1; tie keeps earlier; 5 full non-improving epochs or21',
            validation='Same original true-tail1920; exact raw3head; original fixed TRAIN affine fused only; no RNG consumed',FP32=True,AMP=False,TF32=False),
        baseline_block_absolute_tolerance=1e-12,old_test_reads=0,external_reads=0,new_calibrations=0,real_engineering_updates=0,synthetic_only_before_formal=True,
        GPUs=GPUS,max_workers=8,admission_levels=[2,4,8],ramp_minimum_new_updates=1,ramp_stable_seconds=10,worker_RSS_cap=4*GIB,worker_GPU_cap=4*GIB,GPU_reserve=4*GIB,host_RAM_reserve=64*GIB,
        root_cap=8*GIB,SATA_reserve=64*GIB,fit_wall_cap=6*3600,queue_wall_cap=48*3600,forecast_bytes=forecast,forecast=dict(current_bound_each=24*1024**2,model_bound_each=4*1024**2,allfourbanks_payload=cache_four,concurrent_atomic=atomic,scalar_and_header_margin=147*2*1024**2+64*1024**2),
        fresh_only=True,resume_allowed=False,automatic_retry=False,final_ensemble='Only PERSONAL_E3 equal all3 selected fixed-affine physical fused waves; no NN/search')
    write(PROTOCOL,p);write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(PROTOCOL),scientific_started=False));print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(files),stamps=len(inputs),inherited_payload_SHA_checked_once=len(assets),forecast_bytes=forecast)))

def prepared():
    p=read(PROTOCOL);need(sha(PROTOCOL)==read(ROOT/'FROZEN.json')['protocol_sha256'],'Frozen D45 protocol')
    for path,h in p['source_and_small_assets'].items():need(sha(path)==h,'Frozen actual source/small asset '+path)
    for path,s in p['inputs'].items():need(stamp(path)==s,'Original allowed signal/target stamp '+path)
    for path,a in p['inherited_assets'].items():need(stamp(path)==a['stamp'],'Inherited once-hashed bytes unchanged stamp '+path)
    return p
def formal():
    p=prepared();v=read(ROOT/'SYNTHETIC_COMPLETED.json');e=read(ROOT/'SYNTHETIC_EXIT.json')
    need(v['passed'] and v['protocol_sha256']==sha(PROTOCOL) and e['exit_code']==0 and e['true_Popen_wait'],'Necessary pure synthetic complete')
    return p
def resources(p,active,retired=()):
    need(tree_bytes()<p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'Root/SATA reserve')
    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024;need(mem>=p['host_RAM_reserve'],'RAM reserve')
    output=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    free={a.strip():int(b.strip())*1024**2 for a,b in (line.split(',') for line in output.splitlines())};need(all(free[g]>=p['GPU_reserve'] for g in GPUS),'GPU reserve')
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
    allowed={x['child'].pid for x in active.values()}|set(retired)
    for line in output.splitlines():
        parts=[x.strip() for x in line.split(',')]
        if len(parts)!=3 or parts[0] not in GPUS:continue
        need(int(parts[1]) in allowed and int(parts[2])*1024**2<=p['worker_GPU_cap'],'Actual own GPU clients/cap')
    return dict(GPU_free=free,RAM_available=mem,root_bytes=tree_bytes())
def launch():
    p=formal();review=read(ROOT/'EXECUTION_REVIEW.json');need(review['passed'] and review['protocol_sha256']==sha(PROTOCOL),'Actual source/protocol review')
    need(not (ROOT/'PROCESS.json').exists(),'Unique fresh launch only');resources(p,{})
    need(shutil.disk_usage(ROOT).free>=p['SATA_reserve']+p['forecast_bytes'],'Retained plus atomic disk admission')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],stdout=(ROOT/'SUPERVISOR.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    own=identity(child.pid);write(ROOT/'PROCESS.json',own);print(json.dumps(own))
def monitor(p,row):
    child=row['child']
    try:
        own=identity(child.pid);need(own==row['identity'],'Actual registered worker identity')
        status=(Path('/proc')/str(child.pid)/'status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
    except (FileNotFoundError,StopIteration):child.poll();return
    need(rss<=p['worker_RSS_cap'] and time.monotonic()-row['start']<=p['fit_wall_cap'],'Worker RSS/6h protective cap')
    pre=row['folder']/'PREIMPORT.json'
    if pre.exists():
        v=read(pre);need(all(v[k]==own[k] for k in own) and v['GPU']==GPUS[row['slot']%2] and v['CPU_affinity']==list(range(4*row['slot'],4*row['slot']+4)),'Own science binding')
def supervise():
    p=formal();begin=time.monotonic();pending=[(seed,s) for seed in SEEDS for s in p['subjects']];active={};exits={};target=2;stable=begin;(ROOT/'fits').mkdir()
    def interrupted(signum,frame):raise RuntimeError('Supervisor signal '+str(signum)+'; no auto resume/retry')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while pending or active:
            for slot,row in list(active.items()):
                child=row['child'];code=child.poll()
                if code is None:monitor(p,row);continue
                code=child.wait();receipt=dict(**row['identity'],exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-row['start']);write(row['folder']/'EXIT.json',receipt);exits[row['key']]=receipt;del active[slot]
                need(code==0 and read(row['folder']/'COMPLETED.json')['passed'],'Original formal fit failed '+row['key'])
            need(time.monotonic()-begin<=p['queue_wall_cap'],'48h protective queue cap');state=resources(p,active,[x['PID'] for x in exits.values()])
            if target<8 and len(active)==target and time.monotonic()-stable>=p['ramp_stable_seconds']:
                progress=[read(row['folder']/'PROGRESS.json') if (row['folder']/'PROGRESS.json').exists() else {} for row in active.values()]
                if all(v.get('process')==row['identity'] and v.get('full_own_cache') and v.get('updates',0)>=p['ramp_minimum_new_updates'] for v,row in zip(progress,active.values())):
                    target=4 if target==2 else 8;stable=time.monotonic();write(ROOT/f'ADMISSION_{target}.json',dict(target=target,updates=[v['updates'] for v in progress],resources=state,performance_read=False))
            for slot in range(target):
                if slot in active or not pending:continue
                seed,subject=pending.pop(0);key=f'{seed}_{subject}';folder=ROOT/'fits'/key;folder.mkdir()
                env=os.environ|dict(CUDA_VISIBLE_DEVICES=GPUS[slot%2],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
                child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'fit','--seed',str(seed),'--subject',subject,'--slot',str(slot)],env=env,stdout=(folder/'worker.log').open('xb'),stderr=subprocess.STDOUT)
                own=identity(child.pid);write(folder/'PARENT_PROCESS.json',dict(**own,key=key,slot=slot,GPU=GPUS[slot%2]));active[slot]=dict(child=child,identity=own,folder=folder,key=key,slot=slot,start=time.monotonic())
            write(ROOT/'QUEUE.json',dict(completed=len(exits),pending=len(pending),target=target,active=[dict(key=x['key'],slot=k,**x['identity']) for k,x in active.items()],elapsed_seconds=time.monotonic()-begin,resources=state),live=True)
            if active:time.sleep(2)
        results=[read(ROOT/'fits'/key/'COMPLETED.json') for key in exits];need(len(results)==147 and all(x['passed'] for x in results),'All147 complete')
        need(sum(x['updates'] for x in results)<=p['updates_cap'] and sum(x['windows'] for x in results)<=p['train_windows_cap'],'Scientific train cap')
        need(all(sum(x['validation'][k] for x in results)<=p['VAL_upper'][k] for k in p['VAL_upper']),'Scientific original VAL cap')
        write(ROOT/'FITS_COMPLETED.json',dict(passed=True,results=results,exits=exits,all_true_Popen_wait=True))
        env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'finalize'],env=env,stdout=(ROOT/'FINALIZE.log').open('xb'),stderr=subprocess.STDOUT);own=identity(child.pid);write(ROOT/'FINALIZE_PROCESS.json',own)
        try:code=child.wait()
        except BaseException:
            if child.poll() is None:child.terminate()
            try:code=child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
            write(ROOT/'FINALIZE_EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True,supervisor_interrupted=True));raise
        write(ROOT/'FINALIZE_EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True));need(code==0 and read(ROOT/'COMPLETED.json')['passed'],'Cached final tables and one fixed E3')
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,all_true_Popen_wait=True,wall_seconds=time.monotonic()-begin));write(ROOT/'EXIT.json',dict(exit_code=0,all_fits_and_finalize_completed=True))
    except BaseException:
        error=traceback.format_exc()
        for x in active.values():
            if x['child'].poll() is None:x['child'].terminate()
        for x in active.values():
            try:code=x['child'].wait(timeout=60)
            except subprocess.TimeoutExpired:x['child'].kill();code=x['child'].wait()
            if not (x['folder']/'EXIT.json').exists():write(x['folder']/'EXIT.json',dict(**x['identity'],exit_code=code,true_Popen_wait=True,supervisor_failure=True))
        write(ROOT/'FAILURE.json',dict(error=error,automatic_retry=False));write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,all_active_workers_waited=True));write(ROOT/'EXIT.json',dict(exit_code=1));raise
def numeric(action,seed,subject,slot):
    p=prepared() if action=='synthetic' else formal();os.sched_setaffinity(0,list(range(slot*4,slot*4+4)))
    if action=='synthetic':
        need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only pure synthetic');import pub_01_s03_ss07_personal_long_window_synthetic as s;s.run();return
    if action=='finalize':
        need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only final cache arithmetic');import pub_01_s03_ss07_personal_long_window_train as t;t.finalize();return
    need(seed in SEEDS and subject in p['subjects'] and 0<=slot<8 and os.environ.get('CUDA_VISIBLE_DEVICES')==GPUS[slot%2],'Only registered147 jobs')
    folder=ROOT/'fits'/f'{seed}_{subject}';deadline=time.monotonic()+20
    while not (folder/'PARENT_PROCESS.json').exists():need(time.monotonic()<deadline,'Parent actual registration');time.sleep(.05)
    own=identity();registered=read(folder/'PARENT_PROCESS.json');need(all(own[k]==registered[k] for k in own),'Registered own worker')
    write(folder/'PREIMPORT.json',dict(**own,GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=sorted(os.sched_getaffinity(0)),protocol_sha256=sha(PROTOCOL)))
    try:
        import pub_01_s03_ss07_personal_long_window_train as t;t.fit(seed,subject,folder)
    except BaseException:write(folder/'FAILURE.json',dict(error=traceback.format_exc(),process=own,resume_allowed=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','synthetic','launch','supervise','fit','finalize']);parser.add_argument('--seed',type=int);parser.add_argument('--subject');parser.add_argument('--slot',type=int,default=0);parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    need(not a.resume,'D45 fresh-only: reject resume before scientific imports')
    if a.action in ['synthetic','fit','finalize']:numeric(a.action,a.seed,a.subject,a.slot)
    else:globals()[a.action]()
