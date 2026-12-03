"""D42 stdlib admission: fixed shared experts on previously exposed heldout people."""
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
ROOT=BASE/'s03_shared_c6_heldout_20261203'
WROOT=BASE/'s03_seawave_seen_reference_20261106'
D10=HOME/'s03_finetuned_internal_audit_20261101'
D41=BASE/'s03_shared_c6_external_20261203'
READOUT_SOURCE_ROOT=HOME/'s03_openneuro_confirmation_20261102/input'
MASK=HOME/'s03_incremental_continuity_20261101/SPARR_TEST_MASK.json'
PREPARED=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/manifest_frozen.json'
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
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D42 writes')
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
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=p['RSS_cap'],'D42 RSS')
    need(tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D42 disk bounds')

def prepare():
    need(not (ROOT/'PROTOCOL_V02.json').exists(),'Preserve original protocol')
    need(sha(D10/'PROTOCOL.json')=='14b2cedd0df026637624afbc63004c3803644d420e7966bad234cab33babb78e','Original D10 provenance')
    need(sha(MASK)=='ffc8b151201e06c1b842e3ca896978cab6d5b7555fa7f61848f242d9928492c7' and sha(PREPARED)=='4c0c2bcc6841437752fbc2c302e5df0693b9db120c19e68d7360d5125bd0c5e0','Original membership and target-independent mask')
    old=read(D10/'PROTOCOL.json');mask=read(MASK);previous=read(D41/'PROTOCOL_V02.json');original=read(PREPARED)['records']
    prior=read(ROOT/'PROTOCOL_V01.json');need(sha(ROOT/'PROTOCOL_V01.json')==read(ROOT/'FROZEN_V01.json')['protocol_sha256'],'Preserved original V01 current cache SHA')
    selected=[r for r in old['records'] if r['phase']=='test_heldout'];by_mask={r['record']:r for r in mask['record_masks']}
    need(len(selected)==75 and len({r['subject'] for r in selected})==13,'Original75/13 cohort')
    need([r['record'] for r in selected]==[r['record'] for r in original if r['phase']=='test_heldout'],'Exact original heldout phase order')
    forbidden=[r for r in original if r['phase'] in ['train','val']]
    need(not ({r['record'] for r in selected}&{r['record'] for r in forbidden}) and not ({r['subject'] for r in selected}&{r['subject'] for r in forbidden}),'No original TRAIN/VAL people or record overlap')
    rows=[];inputs={};headers={};sources={};caches={};weights={};T=[];W=[];offset=calls=times=0
    for r in selected:
        n=r['common_samples'];count=(n-192)//96+1
        need(r['phase_offset']==offset and r['readout_windows']==count,'Original48119 phase offsets')
        blocks=[dict(start=b['start'],stop=b['start']+3840,covered=b['samples'],eligible=True) for b in by_mask[r['record']]['blocks'] if b['eligible']]
        rows.append(dict(r,EEG_path=r['eeg_path'],target_path=r['envelope_path'],length=n,offset=offset,windows=count,covered=(count-1)*96+190,run=r['story'],blocks=blocks));offset+=count
        for path in [r['eeg_path'],r['envelope_path']]:
            current=stamp(path);historical=old['inputs'][path]
            need(current=={k:historical[k] for k in ['bytes','mtime_ns']},'Current input matches historical D10 stamp, not freshly invented identity')
            inputs[path]=current;headers[path]=historical
        for start in range(0,n,4096):calls+=3;times+=3*(min(n,start+4096+124)-max(0,start-124))
    need(offset==48119 and calls==3498 and times==14702775,'Independent exact geometry')
    need(len(inputs)==84 and len({r['target_path'] for r in rows})==9,'Only75 EEG and9 unique targets')
    need(sum(len(r['blocks']) for r in rows)==1172 and sum(b['covered'] for r in rows for b in r['blocks'])==4500405,'Original full score support')
    for seed in SEEDS:
        folder=D10/f'seed{seed}';completion=read(folder/'COMPLETED.json');oldcache=completion['caches']['test_heldout'];cache={}
        need(completion['seed']==seed and completion['new_fits']==0,'Original complete D10 FT provenance')
        for name,width in [('Z',1536),('P',192)]:
            path=oldcache[name];need(Path(path).is_relative_to(folder) and Path(path).stat().st_size==48119*width*4+128,'Correct phase FT cache bytes, not pre-FT or external cache')
            before=stamp(path);checked=prior['caches'][str(seed)][name];digest=checked['sha256'];need(checked['path']==path and before==checked['stamp'],'V01 current cache SHA reused by unchanged stamp, no second hash')
            cache[name]=dict(path=path,sha256=digest,stamp=before,shape=[48119,8,192] if name=='Z' else [48119,192],historical_gold_SHA_available=False,current_SHA_only=True)
        caches[str(seed)]=cache
        t=next(t for t in previous['T'] if t['seed']==seed)
        need(old['checkpoints'][str(seed)]['path']==t['checkpoint']['path'] and old['checkpoints'][str(seed)]['sha256']==t['checkpoint']['sha256'],'Same complete shared T, not personal model')
        for path in t['assets'].values():
            need(old['source_pins'][path]==previous['sources'][path] and sha(path)==old['source_pins'][path],'Same fixed T norm/affine/Ccap source')
            sources[path]=old['source_pins'][path]
        ref=folder/'Ccap_METRICS.json';refdata=read(ref)
        need(sum(r['phase']=='test_heldout' for r in refdata['segments'])==1172,'Full original heldout Ccap reference')
        T.append(dict(t,reference=str(ref),reference_schema='D10_segments',phase='test_heldout'))
        m=next(m for m in previous['W'] if m['seed']==seed);checked=previous['weights'][m['path']]
        need(stamp(m['path'])==checked['stamp'] and m['sha256']==checked['sha256'],'D41 byte-verified same shared W retained')
        weights[m['path']]=checked;W.append(m)
        for path in [folder/'COMPLETED.json',folder/'test_heldout_CACHE_BRIDGE.json',folder/'RAW_FT_ALL144_PASSED.json',ref,Path(m['path']).parent/'COMPLETED.json']:sources[str(path)]=sha(path)
    need(sha(NORM)==old['source_pins'][str(NORM)]==previous['sources'][str(NORM)],'Same original TRAIN normalization')
    paths=[Path(__file__).parent/('pub_01_s03_ss07_shared_c6_heldout'+suffix+'.py') for suffix in ['', '_run','_synthetic']]
    paths += [READOUT_SOURCE_ROOT/name for name in ['pub_01_s03_ss07_openneuro_scoring.py','pub_01_s03_ss07_openneuro_metrics.py']]
    for path in paths[3:]:need(sha(path)==previous['sources'][str(path)],'Same fixed readout functions, no external EEG access')
    paths += [WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_model.py',WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_data.py']
    paths += [WROOT/'author'/name for name in ['EEGWaveRegressor.py','cyclic_scheduler.py','util.py','LICENSE']]
    paths += [D10/'PROTOCOL.json',D10/'COORDINATOR_NUMERICAL_AUDIT.json',D41/'PROTOCOL_V02.json',MASK,PREPARED,NORM,ROOT/'COORDINATOR_DECISION.md',ROOT/'SYNTHETIC_V02.json',ROOT/'PROTOCOL_V01.json',ROOT/'FROZEN_V01.json',ROOT/'SYNTHETIC_V01.json',ROOT/'SYNTHETIC_EXIT_V01.json',ROOT/'GROUP_SCHEMA_CORRECTION_V02.json']
    for path in paths:sources[str(path)]=sha(path)
    samples=sum(r['length'] for r in rows);cache_bytes=samples*57+75*256;need(samples==4630357 and cache_bytes==263949549,'Exact output NPY bytes')
    p=dict(run='D42',task='PUB-01-S03_SS07',patient_data='FORBIDDEN',status='POST-HOC INTERNAL EXPLORATORY HELDOUT PEOPLE',phase='test_heldout',rows=rows,T=T,W=W,weights=weights,caches=caches,sources=sources,inputs=inputs,input_headers=headers,seeds=SEEDS,columns=COLS,
        expected=dict(T_native_windows_reconstructed=144357,T_readout_model_records=225,T_NN_calls=0,T_bridge_blocks=3516,W_model_records=225,W_forward_calls=3498,W_input_sample_times=14702775,EEG_record_reads=75,target_unique_file_reads=9,target_record_views=75,optimizer_updates=0),
        expected_tables={'BLOCKS.csv':14064,'PEOPLE.csv':156,'RULES.csv':12,'GROUPS.csv':108,'PAIR_PEOPLE.csv':65,'PAIR_SUMMARY.csv':5,'C_SCORE_MEAN_REFERENCE.csv':1,'ORIGINAL_T_CHECKS.csv':3516},
        cache=dict(columns=COLS,waves_dtype='float64',valid_dtype='bool',total_samples=samples,npy_bytes=cache_bytes,server_only=True),T_score_bridge_abs=1e-12,T_bridge_must_finish_before_any_W_forward=True,
        CPUs=[0,1,2,3],GPU=GPU,RSS_cap=8*GIB,CUDA_cap=4*GIB,root_cap=512*1024**2,SATA_reserve=64*GIB,wall_cap=1200,precision=previous['precision'],zero_variance_prediction_r=0,nonfinite='fail without person/record deletion',
        new_training=0,new_calibration=0,weight_search=False,automatic_retry=False,personal_weights_allowed=False,new_T_NN_allowed=False,bootstrap=None,aggregation='original eligible blocks within person then fixed13 mean',
        external_gain_or_channel_remapping_allowed=False,original_current_six_cache_bytes_hashed=997796352,historical_cache_gold_SHA_available=False,cache_current_SHA_from_V01_by_unchanged_stamp=True,old_raw_input_stamp_reused=True,original_full_phase_native_windows=48119)
    write(ROOT/'PROTOCOL_V02.json',p);write(ROOT/'FROZEN_V02.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V02.json'),new_NN=0,new_fit=0,current_cache_SHA_checked_once=True,historical_cache_gold_SHA_available=False))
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
    import pub_01_s03_ss07_shared_c6_heldout_synthetic as module
    write(ROOT/'SYNTHETIC_V02.json',module.run())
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
        import pub_01_s03_ss07_shared_c6_heldout_run as module
        module.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    need(not args.resume,'No resume, no retry, before numeric imports')
    globals()[args.action]()
