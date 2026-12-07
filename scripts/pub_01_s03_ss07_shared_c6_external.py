"""D41 stdlib admission: old shared T cache, once-only shared W on ds004408."""
import argparse
import csv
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

HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_shared_c6_external_20261203'
WROOT=BASE/'s03_seawave_seen_reference_20261106'
EXT=HOME/'s03_openneuro_confirmation_20261102'
NORM=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
SEEDS=[1024,2026,31415]
COLS=['T1024','T2026','T31415','W1024','W2026','W31415','target']
GIB=1024**3
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'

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
def write(p,obj):
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D41 writes')
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def identity(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid)
    fields=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(fields[19]))
def tree_bytes():
    value=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():value+=p.stat().st_size
        except FileNotFoundError:pass
    return value
def guard(p):
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=p['RSS_cap'],'D41 RSS')
    need(tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D41 disk bounds')

def prepare():
    need(not (ROOT/'PROTOCOL_V02.json').exists(),'Preserve original protocol')
    oldpath=EXT/'EVALUATION_PROTOCOL.json'
    need(sha(oldpath)=='5cb28c2cd219c25fc36ed5ea91d92572a9c6b61b0a3ae864a0f1fa5180cc76c5','Original external protocol')
    old=read(oldpath);rows=old['rows'];sources={};inputs={};input_hashes={};caches={};weights={};W=[];T=[]
    prior=read(ROOT/'PROTOCOL_V01.json')
    need(sha(ROOT/'PROTOCOL_V01.json')==read(ROOT/'FROZEN_V01.json')['protocol_sha256'],'Preserved original V01 identity checks')
    need(len(rows)==380 and len({r['subject'] for r in rows})==19 and len({r['run'] for r in rows})==20,'Original19 x20')
    offset=0;calls=times=0
    for r in rows:
        need(r['offset']==offset and r['windows']==(r['length']-192)//96+1,'Original external phase offsets')
        offset+=r['windows']
        for start in range(0,r['length'],4096):calls+=3;times+=3*(min(r['length'],start+4096+124)-max(0,start-124))
        for field,hash_field in [('EEG_path','EEG_sha256'),('target_path','target_sha256')]:
            path=r[field];expected=r[hash_field]
            if path not in inputs:
                before=stamp(path);need(sha(path)==expected,'Original processed EEG/target bytes once')
                need(stamp(path)==before,'Input unchanged during byte check');inputs[path]=before;input_hashes[path]=expected
            else:need(input_hashes[path]==expected,'Shared target recorded identity agrees')
    need(offset==45429 and calls==3534 and times==13830879,'Exact existing native and W geometry')
    need(len(inputs)==400 and len({r['target_path'] for r in rows})==20,'380 EEG/20 unique targets')
    need(sum(b['eligible'] for r in rows for b in r['blocks'])==988 and sum(b['covered'] for r in rows for b in r['blocks'] if b['eligible'])==3793445,'Old full block support')
    for seed in SEEDS:
        folder=EXT/f'evaluation_seed{seed}';cachepath=folder/'CACHE_PATHS.json';cp=read(cachepath)
        need(cp['source_protocol_sha256']==sha(oldpath) and cp['windows']==45429 and cp['dtype']=='float32','Completed fixed old Z/P schema')
        cache={}
        for name,width in [('Z',1536),('P',192)]:
            path=cp[name];checked=prior['caches'][str(seed)][name]
            need(checked['path']==path and checked['sha256']==cp[name+'_sha256'] and stamp(path)==checked['stamp'],'V01 actual old cache SHA inherited without repeat hash')
            need(Path(path).stat().st_size==45429*width*4+128,'Original cache NPY bytes')
            cache[name]=dict(path=path,sha256=cp[name+'_sha256'],stamp=stamp(path),shape=[45429,8,192] if name=='Z' else [45429,192])
        caches[str(seed)]=cache
        metrics=folder/'Ccap_METRICS.json';m=read(metrics)
        need(m['passed'] and not m['failures'] and [r['record'] for r in m['records']]==[r['record'] for r in rows],'Original full Ccap references')
        path=WROOT/f'formal/seed{seed}/initial/SELECTED.pt';receipt=path.parent/'COMPLETED.json';wr=read(receipt)
        need(wr['passed'] and wr['stage']=='initial' and wr['seed']==seed,'Shared W initial receipt')
        need(wr['selected_epoch']=={1024:76,2026:76,31415:103}[seed] and prior['weights'][str(path)]['sha256']==wr['selected_sha256'] and stamp(path)==prior['weights'][str(path)]['stamp'],'V01 actual original shared W bytes inherited by stamp')
        weights[str(path)]=dict(sha256=wr['selected_sha256'],stamp=stamp(path));W.append(dict(seed=seed,path=str(path),sha256=wr['selected_sha256'],selected_epoch=wr['selected_epoch']))
        assets={}
        for name in ['TRAIN_TRANSFORMS.npz','Ccap_lambda0.01_COEFFICIENTS.npz','P_FT_BASELINE.json']:
            path=HOME/f's03_finetuned_readout_transfer_20261101/seed{seed}'/name
            need(sha(path)==old['source_pins'][str(path)],'Original T fixed affine/statistics/Ccap')
            sources[str(path)]=old['source_pins'][str(path)];assets[name]=str(path)
        T.append(dict(seed=seed,checkpoint=old['checkpoints'][str(seed)],assets=assets,reference=str(metrics)))
        for path in [cachepath,metrics,folder/'COMPLETED.json',receipt]:sources[str(path)]=sha(path)
    paths=[Path(__file__).parent/('pub_01_s03_ss07_shared_c6_external'+suffix+'.py') for suffix in ['', '_run','_synthetic']]
    paths += [EXT/'input/pub_01_s03_ss07_openneuro_scoring.py',EXT/'input/pub_01_s03_ss07_openneuro_metrics.py',EXT/'input/pub_01_s03_ss07_openneuro_evaluate_v3.py',EXT/'input/pub_01_s03_ss07_openneuro_adapter_v2.py']
    for path in paths[3:]:need(sha(path)==old['source_pins'][str(path)],'Original fixed external source')
    paths += [WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_model.py',WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_data.py']
    paths += [WROOT/'author'/name for name in ['EEGWaveRegressor.py','cyclic_scheduler.py','util.py','LICENSE']]
    paths += [oldpath,NORM,ROOT/'COORDINATOR_DECISION.md',ROOT/'SYNTHETIC_V01.json',ROOT/'PROTOCOL_V01.json',ROOT/'FROZEN_V01.json',ROOT/'SOURCE_BINDING_AMENDMENT_V02.json']
    need(sha(NORM)==old['source_pins'][str(NORM)],'Original TRAIN normalization unchanged')
    for t in T:
        path=t['checkpoint']['path'];need(sha(path)==t['checkpoint']['sha256'],'Original shared T identity, no decode or forward');sources[path]=t['checkpoint']['sha256']
    for path in paths:sources[str(path)]=sha(path)
    samples=sum(r['length'] for r in rows);cache_bytes=samples*57+380*256
    need(samples==4413567 and cache_bytes==251670599,'Exact seven-column FP64+mask cache')
    p=dict(run='D41',task='PUB-01-S03_SS07',patient_data='FORBIDDEN',status='EXPLORATORY TRANSFER ON PREVIOUSLY EXAMINED EXTERNAL DATA',rows=rows,T=T,W=W,weights=weights,caches=caches,sources=sources,inputs=inputs,input_sha256=input_hashes,seeds=SEEDS,columns=COLS,
        expected=dict(T_native_windows_reconstructed=136287,T_readout_model_records=1140,T_NN_calls=0,T_bridge_blocks=2964,W_model_records=1140,W_forward_calls=3534,W_input_sample_times=13830879,EEG_record_reads=380,target_unique_file_reads=20,target_record_views=380,optimizer_updates=0),
        expected_tables={'BLOCKS.csv':11856,'PEOPLE.csv':228,'RULES.csv':12,'CLIPS.csv':240,'PAIR_PEOPLE.csv':95,'PAIR_SUMMARY.csv':5,'C_SCORE_MEAN_REFERENCE.csv':1,'ORIGINAL_T_CHECKS.csv':2964},
        cache=dict(columns=COLS,waves_dtype='float64',valid_dtype='bool',total_samples=samples,npy_bytes=cache_bytes,server_only=True),T_score_bridge_abs=1e-12,T_bridge_must_finish_before_any_W_forward=True,
        CPUs=[0,1,2,3],GPU=GPU,RSS_cap=8*GIB,CUDA_cap=4*GIB,root_cap=512*1024**2,SATA_reserve=64*GIB,wall_cap=1200,precision=dict(native_W='FP32',T_Ccap_Hann_and_cache='FP64',TF32_matmul=False,TF32_cudnn=True),
        zero_variance_prediction_r=0,nonfinite='fail without person/record deletion',new_training=0,new_calibration=0,weight_search=False,automatic_retry=False,personal_weights_allowed=False,new_T_NN_allowed=False,bootstrap=None,
        aggregation='original eligible blocks within person then fixed19 mean',offline_full_record_gain_reused=True,physical_gain_status='UNVERIFIED',lag=0,original_processed_EEG_and_target_SHA_checked_once=400,raw_unprocessed_EEG_reads=False,original_six_cache_bytes_verified=942016512,V01_cache_and_weight_SHA_reused_by_unchanged_stamp=True)
    write(ROOT/'PROTOCOL_V02.json',p);write(ROOT/'FROZEN_V02.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V02.json'),new_NN=0,new_fit=0,old_cache_SHA_checked_once=True))
    print(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL_V02.json'),sources=len(sources),input_stamps=len(inputs),cache=p['cache'],expected=p['expected'])),flush=True)

def frozen():
    p=read(ROOT/'PROTOCOL_V02.json');need(sha(ROOT/'PROTOCOL_V02.json')==read(ROOT/'FROZEN_V02.json')['protocol_sha256'],'Frozen protocol')
    for path,expected in p['sources'].items():need(sha(path)==expected,'Actual dependency '+path)
    for path,meta in p['weights'].items():need(stamp(path)==meta['stamp'],'Previously byte-verified selected weight stamp')
    for path,expected in p['inputs'].items():need(stamp(path)==expected,'Only original processed external payload identity')
    for cache in p['caches'].values():
        for meta in cache.values():need(stamp(meta['path'])==meta['stamp'],'Previously byte-verified old cache stamp')
    return p
def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ['CUDA_VISIBLE_DEVICES']=''
    import pub_01_s03_ss07_shared_c6_external_synthetic as module
    write(ROOT/'SYNTHETIC_V01.json',module.run())
def gpu_empty():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10)
    need(all(line.split(',')[0].strip()!=GPU for line in result.stdout.splitlines() if line.strip()),'Selected GPU has no existing compute client')
def launch():
    p=frozen();review=read(ROOT/'EXECUTION_REVIEW.json');need(review['passed'] and review['protocol_sha256']==sha(ROOT/'PROTOCOL_V02.json'),'Actual bound source review')
    need(not (ROOT/'PROCESS.json').exists(),'One fresh launch, no retry');gpu_empty()
    need(shutil.disk_usage(ROOT).free>=p['SATA_reserve']+p['root_cap'],'SATA reserve admission')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['GPU'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],env=env,stdout=(ROOT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    who=identity(child.pid);write(ROOT/'PROCESS.json',who);print(json.dumps(who),flush=True)
def supervise():
    p=frozen();os.sched_setaffinity(0,p['CPUs']);gpu_empty();begin=time.monotonic()
    child=subprocess.Popen([str(PYTHON),'-B',str(Path(__file__)),'run'],stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT);who=identity(child.pid);write(ROOT/'WORKER_PROCESS.json',who)
    def stop(signum,frame):raise RuntimeError('Supervisor signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            try:rss=int(next(s.split()[1] for s in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if s.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            need(rss<=p['RSS_cap'] and time.monotonic()-begin<=p['wall_cap'] and tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'Frozen process/resource bounds')
            time.sleep(.2)
        code=child.wait();write(ROOT/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        need(code==0 and read(ROOT/'COMPLETED.json')['passed'],'Actual worker completion')
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (ROOT/'EXIT.json').exists():write(ROOT/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin,failure_reason=error))
        if not (ROOT/'SUPERVISOR_EXIT.json').exists():write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,true_worker_wait=True))
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=error,automatic_retry=False));raise
def run():
    p=frozen();need(sorted(os.sched_getaffinity(0))==p['CPUs'],'Inherited four cores before numeric imports');who=identity();deadline=time.monotonic()+15
    while not (ROOT/'WORKER_PROCESS.json').exists():
        need(time.monotonic()<deadline,'Worker registration');time.sleep(.02)
    need(who==read(ROOT/'WORKER_PROCESS.json') and os.environ.get('CUDA_VISIBLE_DEVICES')==p['GPU'],'Actual worker identity/GPU')
    write(ROOT/'PREIMPORT.json',dict(**who,CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(ROOT/'PROTOCOL_V02.json')))
    try:
        import pub_01_s03_ss07_shared_c6_external_run as module
        module.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    need(not args.resume,'No resume, no retry, before numeric imports')
    globals()[args.action]()
