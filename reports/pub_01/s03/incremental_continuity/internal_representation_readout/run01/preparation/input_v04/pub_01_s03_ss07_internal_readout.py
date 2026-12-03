"""D38 fresh-only stdlib admission. Scientific imports occur only in registered child."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

SATA=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=SATA/'s03_internal_representation_readout_20261203'
D33=SATA/'s03_source_held_reliability_20261130';D37=SATA/'s03_residual_probe_20261203'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9';GIB=1024**3

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def write(p,value):
    p=Path(p)
    if not p.is_relative_to(ROOT):raise RuntimeError('Only new D38 root writes')
    with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def update(p,value):
    p=Path(p);temp=p.with_suffix(p.suffix+'.writing');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temp,p)
def identity(pid=None):
    pid=os.getpid() if pid is None else pid;proc=Path('/proc')/str(pid);fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=pid,UID=proc.stat().st_uid,startticks=int(fields[19]))
def tree_bytes():
    result=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():result+=p.stat().st_size
        except FileNotFoundError:pass
    return result
def guard():
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>32*GIB or tree_bytes()>GIB or shutil.disk_usage(ROOT).free<64*GIB:raise RuntimeError('Frozen D38 resource boundary')
def prepare():
    source=Path(__file__).parent
    if (ROOT/'ENGINEERING_PROTOCOL_V03.json').exists():raise RuntimeError('Preserve previous frozen engineering')
    old=read(D33/'PROTOCOL_V03.json');prior=read(D37/'PROTOCOL_V01.json');verified=read(ROOT/'ENGINEERING_PROTOCOL_V02.json')
    sources={str(source/('pub_01_s03_ss07_internal_readout'+tail+'.py')):sha(source/('pub_01_s03_ss07_internal_readout'+tail+'.py')) for tail in ['', '_core','_engineering']}
    for path,value in prior['sources'].items():sources[path]=value
    dependency_names={'pub_01_s03_method_models.py','config_frozen.json','pub_01_s03_ss07_personal_transformer_core.py','s03_reliability_core_20261130.py','EEGWaveRegressor.py','cyclic_scheduler.py','util.py','pub_01_s03_ss07_seawave_seen_model.py','pub_01_s03_ss07_seawave_seen_data.py'}
    for path,expected in old['assets'].items():
        if Path(path).name in dependency_names:
            if sha(path)!=expected:raise RuntimeError('Actual imported upstream source changed '+path)
            sources[path]=expected
    for path in [D33/'input_v03/pub_01_s03_ss07_source_held.py',D33/'input_v03/pub_01_s03_ss07_source_held_core.py',D33/'input_v03/pub_01_s03_ss07_source_held_evaluate.py']:
        sources[str(path)]=sha(path)
    for path in [ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_MATRIX_GEOMETRY.json',D33/'PROTOCOL_V03.json',D37/'PROTOCOL_V01.json']:
        sources[str(path)]=sha(path)
    sources[str(ROOT/'ENGINEERING_PROTOCOL_V02.json')]=sha(ROOT/'ENGINEERING_PROTOCOL_V02.json')
    models={};assets={}
    for seed in old['seeds']:
        for subject in sorted({r['subject'] for r in old['calibration']}):
            for stage in ['T_PERSONAL','W_PERSONAL']:
                key=f'{stage}_seed{seed}_{subject}';folder=D33/'fits'/key;receipt=folder/'COMPLETED.json';done=read(receipt);state=folder/'CURRENT.pt'
                if not done['passed']:raise RuntimeError('Only completed fixed helper expert')
                before=stamp(state);previous=verified['models'][key]
                if not previous['actual_bytes_verified_once'] or before!=previous['stamp'] or sha(receipt)!=previous['receipt_sha256']:raise RuntimeError('Reuse exact V02 actual weight-byte verification')
                actual=previous['actual_state_sha256']
                if actual!=done['final_state_sha256']:raise RuntimeError('Actual unique CURRENT weight bytes '+key)
                models[key]=dict(path=str(state),stamp=before,state_sha256=done['final_state_sha256'],actual_state_sha256=actual,actual_bytes_verified_once=True,receipt_path=str(receipt),receipt_sha256=sha(receipt))
        fold=SATA/f's03_source_family_crossfit_20261106/formal/seed{seed}_fold0'
        for name in ['FT.pt','READOUT.npz','UPSTREAM_FROZEN.json']:
            path=fold/name;before=stamp(path);digest=sha(path)
            if before!=stamp(path) or (str(path) in old['assets'] and digest!=old['assets'][str(path)]):raise RuntimeError('Frozen fold source/readout/FT bytes')
            assets[str(path)]=before;sources[str(path)]=digest
    for r in old['calibration']:assets[r['eeg_path']]=stamp(r['eeg_path'])
    records=[]
    for r in prior['records']:
        row=next(x for x in old['calibration'] if x['record']==r['record']);records.append(dict(r,row=row))
    p=dict(run='D38',task='PUB-01-S03_SS07',patient_data='FORBIDDEN',sources=sources,assets=assets,models=models,records=records,seeds=old['seeds'],families=prior['families'],subjects=prior['subjects'],training_sets=prior['training_sets'],
        D33_protocol_sha256=sha(D33/'PROTOCOL_V03.json'),D37_protocol_sha256=sha(D37/'PROTOCOL_V01.json'),TRAIN_phase_native_windows=old['TRAIN_phase_native_windows'],
        expected_inference=old['prediction_expected']['CAL'],engineering=dict(full_T_calls=2,full_W_calls=2,optimizer_updates=0,targets_read=0,seed=1024,record=records[0]['record'],T_global64_group='first overlapping original group',W_core_start=4096,W_input_length=4344,plain_hook_bitwise_required=True),
        roles=dict(P=2,T=64,W=32,TW=96),CPUs=[0,1,2,3],GPU=GPU,RSS_cap=32*GIB,CUDA_cap=8*GIB,wall_cap=7200,root_cap=GIB,SATA_reserve=64*GIB,
        raw_feature_cache_RAM_bytes=10201006080,full_feature_persisted=False,formal_NN_started=False,formal_fits_authorized_by_this_engineering_protocol=False,
        scalar_bridge_atol=1e-12,scalar_bridge_rtol=1e-12,synthetic_atol=2e-12,synthetic_rtol=2e-12,fresh_only=True,automatic_retry=False)
    write(ROOT/'ENGINEERING_PROTOCOL_V03.json',p);write(ROOT/'ENGINEERING_FROZEN_V03.json',dict(protocol_sha256=sha(ROOT/'ENGINEERING_PROTOCOL_V03.json'),sources=sources))
    print(json.dumps(dict(protocol_sha256=sha(ROOT/'ENGINEERING_PROTOCOL_V03.json'),models=len(models),sources=len(sources),assets=len(assets))))
def frozen():
    p=read(ROOT/'ENGINEERING_PROTOCOL_V03.json')
    if sha(ROOT/'ENGINEERING_PROTOCOL_V03.json')!=read(ROOT/'ENGINEERING_FROZEN_V03.json')['protocol_sha256']:raise RuntimeError('Frozen engineering protocol')
    for path,digest in p['sources'].items():
        if sha(path)!=digest:raise RuntimeError('Frozen source '+path)
    for path,expected in p['assets'].items():
        if stamp(path)!=expected:raise RuntimeError('Original asset stamp '+path)
    return p
def launch():
    p=frozen();out=ROOT/'engineering_v03';out.mkdir(exist_ok=False)
    if shutil.disk_usage(ROOT).free<64*GIB+GIB:raise RuntimeError('SATA admission reserve')
    if int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024<64*GIB+p['RSS_cap']:raise RuntimeError('Shared memory reserve')
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=10)
    if any(line.split(',')[0].strip()==GPU for line in active.splitlines()):raise RuntimeError('Requested GPU already has compute client')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'engineering-supervise'],env=env,stdout=(out/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    who=identity(child.pid);write(out/'PROCESS.json',who);print(json.dumps(who))
def supervise():
    p=frozen();out=ROOT/'engineering_v03';begin=time.monotonic();child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'engineering-run'],stdout=(out/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    who=identity(child.pid);write(out/'WORKER_PROCESS.json',who)
    def stop(signum,frame):raise RuntimeError('Supervisor signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            try:rss=int(next(s.split()[1] for s in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if s.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            if rss>p['RSS_cap'] or time.monotonic()-begin>p['wall_cap'] or tree_bytes()>GIB or shutil.disk_usage(ROOT).free<64*GIB:raise RuntimeError('Actual RSS/wall/root/SATA boundary')
            time.sleep(1)
        code=child.wait();write(out/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        if code!=0:raise RuntimeError('Original engineering exit '+str(code))
        if not read(out/'COMPLETED.json')['passed']:raise RuntimeError('Missing actual engineering completion')
        write(out/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=60)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (out/'EXIT.json').exists():write(out/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin,failure_reason=error))
        write(out/'SUPERVISOR_FAILURE.json',dict(error=error,worker_exit=code,automatic_retry=False));raise
def engineering():
    p=frozen();out=ROOT/'engineering_v03';os.sched_setaffinity(0,p['CPUs']);who=identity();deadline=time.monotonic()+15
    while not (out/'WORKER_PROCESS.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Worker registration missing')
        time.sleep(.05)
    if who!=read(out/'WORKER_PROCESS.json'):raise RuntimeError('Actual worker identity mismatch')
    write(out/'PREIMPORT.json',dict(**who,CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),protocol_sha256=sha(ROOT/'ENGINEERING_PROTOCOL_V03.json')))
    try:
        import pub_01_s03_ss07_internal_readout_engineering as module
        module.run(p)
    except BaseException:
        write(out/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise

def formal_prepare():
    if (ROOT/'PROTOCOL_V01.json').exists():raise RuntimeError('Preserve original formal protocol')
    p=frozen();eng=ROOT/'engineering_v03'
    if not read(eng/'COMPLETED.json')['passed'] or read(eng/'EXIT.json')['exit_code']!=0 or not read(eng/'EXIT.json')['true_Popen_wait']:raise RuntimeError('Real accepted four-call engineering required')
    if read(eng/'COMPLETED.json')['counts']['T_full_completed']!=2 or read(eng/'COMPLETED.json')['counts']['W_full_completed']!=2:raise RuntimeError('Original engineering budget')
    for suffix in ['', '_core','_engineering','_run','_synthetic']:
        path=Path(__file__).parent/('pub_01_s03_ss07_internal_readout'+suffix+'.py');p['sources'][str(path)]=sha(path)
    for path in [eng/'COMPLETED.json',eng/'EXIT.json',ROOT/'SYNTHETIC_DIAGNOSTIC_V01.json',ROOT/'FORMAL_SYNTHETIC_V01.json']:
        p['sources'][str(path)]=sha(path)
    for record in p['records']:
        for key in ['waves','valid']:
            meta=record['HELD'][key];p['assets'][meta['path']]=stamp(meta['path'])
    for model in p['models'].values():
        if stamp(model['path'])!=model['stamp'] or sha(model['receipt_path'])!=model['receipt_sha256']:raise RuntimeError('Same previously actual-SHA-verified294 original experts')
    p['rules']=[f'{role}_{seed}' for role in ['C','MEAN','P','T','W','TW'] for seed in p['seeds']]
    p['expected_table_rows']=dict(SCALAR_BRIDGE=255,NORMAL_EQUATIONS=696,INNER_SEGMENTS=373572,INNER_PEOPLE=19008,INNER_CANDIDATES=432,INNER_SHARED_CANDIDATES=144,OUTER_SEGMENTS=20754,OUTER_PEOPLE=882,RULES=18,FAMILY=72,PAIR_PEOPLE=735,PAIR_SEEDS=15,PAIR_FAMILY=60)
    p['expected_readouts']=dict(inner_decompositions=72,inner_vectors=648,outer_decompositions=48,outer_vectors=48,total_decompositions=120,total_vectors=696,inner_candidate_scalar_predictions=1434516480,outer_correction_scalar_predictions=53130240)
    p['OOF']=dict(shape=[4427520,12],dtype='float64',net_bytes=425041920,columns=[f'{role}_{seed}' for role in ['P','T','W','TW'] for seed in p['seeds']])
    p['sufficient_moments']=dict(records=255,columns=98,responses=1,Gram_layout='FP64 lower authoritative, upper zero',no_extra_XTX=True)
    p['audit_features']=dict(first_record_each_family=True,first_segment=True,all3seeds=True,segments=12,feature_columns=96,physical_columns=['T','W','C','y'],full_feature_persisted=False)
    p['forecast_bytes']=425041920+255*(98*98*8+8192)+12*3840*100*8+sum(p['expected_table_rows'].values())*512+128*1024**2
    if p['forecast_bytes']>=GIB:raise RuntimeError('Complete OOF/CSV/moments/audit/root forecast')
    p['formal_NN_started']=False;p.pop('formal_fits_authorized_by_this_engineering_protocol',None)
    p['coordinator_matrix_authorized']=True;p['launch_requires_actual_bound_execution_review']=True
    p['formal_protocol_scope']='Four frozen representation/P2 readouts; launch only after bound EXECUTION_REVIEW, no VAL/test/IS/external'
    p['engineering_protocol_sha256']=sha(ROOT/'ENGINEERING_PROTOCOL_V03.json');p['original_pure_dtype_failure_retained']=True
    write(ROOT/'PROTOCOL_V01.json',p);write(ROOT/'FROZEN_V01.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),sources=p['sources']))
    print(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),sources=len(p['sources']),assets=len(p['assets']),models=len(p['models']),forecast_bytes=p['forecast_bytes'])))

def formal_frozen():
    p=read(ROOT/'PROTOCOL_V01.json')
    if sha(ROOT/'PROTOCOL_V01.json')!=read(ROOT/'FROZEN_V01.json')['protocol_sha256']:raise RuntimeError('Formal frozen protocol')
    for path,digest in p['sources'].items():
        if sha(path)!=digest:raise RuntimeError('Actual formal dependency bytes '+path)
    for path,expected in p['assets'].items():
        if stamp(path)!=expected:raise RuntimeError('Formal asset stamp '+path)
    for model in p['models'].values():
        if stamp(model['path'])!=model['stamp'] or sha(model['receipt_path'])!=model['receipt_sha256']:raise RuntimeError('Frozen actual-byte verified original personal state')
    return p

def formal_launch():
    p=formal_frozen();review=read(ROOT/'EXECUTION_REVIEW.json')
    if not review['passed'] or review['protocol_sha256']!=sha(ROOT/'PROTOCOL_V01.json'):raise RuntimeError('Actual bound formal review')
    if (ROOT/'PROCESS.json').exists():raise RuntimeError('Unique fresh formal run; no automatic retries')
    if shutil.disk_usage(ROOT).free<64*GIB+p['forecast_bytes']:raise RuntimeError('SATA forecast/reserve admission')
    memory=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
    if memory<64*GIB+p['RSS_cap']:raise RuntimeError('Shared memory admission')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=10)
    if any(s.split(',')[0].strip()==GPU for s in clients.splitlines()):raise RuntimeError('Requested GPU compute client already present')
    write(ROOT/'START_RESOURCE.json',dict(MemAvailable=memory,SATA_free_bytes=shutil.disk_usage(ROOT).free,forecast_bytes=p['forecast_bytes'],GPU=GPU))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],env=env,stdout=(ROOT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    who=identity(child.pid);write(ROOT/'PROCESS.json',who);print(json.dumps(who))

def formal_supervise():
    p=formal_frozen();begin=time.monotonic();child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'run'],stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    who=identity(child.pid);write(ROOT/'WORKER_PROCESS.json',who)
    def stop(signum,frame):raise RuntimeError('Formal supervisor received signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            try:rss=int(next(s.split()[1] for s in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if s.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            if rss>p['RSS_cap'] or time.monotonic()-begin>p['wall_cap'] or tree_bytes()>p['root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:raise RuntimeError('Actual formal resource boundary')
            time.sleep(1)
        code=child.wait();write(ROOT/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        if code!=0 or not read(ROOT/'COMPLETED.json')['passed']:raise RuntimeError('Original formal worker exit '+str(code))
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=60)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (ROOT/'EXIT.json').exists():write(ROOT/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin,failure_reason=error))
        if not (ROOT/'SUPERVISOR_EXIT.json').exists():write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,true_worker_wait=True,worker_exit=code))
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=error,worker_exit=code,automatic_retry=False));raise

def formal_run():
    p=formal_frozen();os.sched_setaffinity(0,p['CPUs']);who=identity();deadline=time.monotonic()+15
    while not (ROOT/'WORKER_PROCESS.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Actual formal worker registration missing')
        time.sleep(.05)
    if who!=read(ROOT/'WORKER_PROCESS.json'):raise RuntimeError('Formal parent/child identity mismatch')
    write(ROOT/'PREIMPORT.json',dict(**who,CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json')))
    try:
        import pub_01_s03_ss07_internal_readout_run as module
        module.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['engineering-prepare','engineering-launch','engineering-supervise','engineering-run','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.resume:raise RuntimeError('D38 fresh-only; no resume before scientific imports')
    {'engineering-prepare':prepare,'engineering-launch':launch,'engineering-supervise':supervise,'engineering-run':engineering,'prepare':formal_prepare,'launch':formal_launch,'supervise':formal_supervise,'run':formal_run}[args.action]()
