"""D40 stdlib admission: only the fixed 48 same-person old test_seen records."""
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
ROOT=BASE/'s03_personal_c6_seen_transfer_20261203'
TROOT=BASE/'s03_personal_transformer_control_20261118'
WROOT=BASE/'s03_seawave_seen_reference_20261106'
D30=BASE/'s03_fixed_fusion_diagnostic_20261130'
MASK=HOME/'s03_incremental_continuity_20261101/SPARR_TEST_MASK.json'
PREPARED=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/manifest_frozen.json'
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
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D40 writes')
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
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=p['RSS_cap'],'D40 RSS')
    need(tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D40 disk bounds')

def prepare():
    need(not (ROOT/'PROTOCOL_V01.json').exists(),'Preserve original protocol')
    need(sha(TROOT/'INPUTS.json')=='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c','Original D29 cohort')
    need(sha(MASK)=='ffc8b151201e06c1b842e3ca896978cab6d5b7555fa7f61848f242d9928492c7','Original frozen mask')
    need(sha(PREPARED)=='4c0c2bcc6841437752fbc2c302e5df0693b9db120c19e68d7360d5125bd0c5e0','Original phase membership')
    inv=read(TROOT/'INPUTS.json');mask=read(MASK);original=read(PREPARED)['records'];full=[r for r in mask['records'] if r['phase']=='test_seen']
    need(len(full)==69 and len({r['subject'] for r in full})==69,'Original full seen phase')
    need([r['record'] for r in full]==[r['record'] for r in original if r['phase']=='test_seen'],'Original ordered phase join')
    offset=0;rows=[];by_mask={r['record']:r for r in mask['record_masks']}
    for r in full:
        count=(r['common_samples']-192)//96+1
        need(r['phase_offset']==offset and r['readout_windows']==count,'Unmodified full69 phase offsets')
        if r['subject'] in inv['subjects']:
            blocks=[dict(b,stop=b['start']+3840) for b in by_mask[r['record']]['blocks'] if b['eligible']]
            need(all(b['eligible'] for b in by_mask[r['record']]['blocks']),'No new block exclusions')
            rows.append(dict(r,offset=offset,native_windows=count,blocks=blocks))
        offset+=count
    need(offset==36573 and len(rows)==48 and sorted(set(inv['subjects'])-{r['subject'] for r in rows})==['sub-001'],'Exact48 support')
    forbidden=inv['phases']['train']+inv['phases']['val']
    need(not ({r['record'] for r in rows}&{r['record'] for r in forbidden}),'No TRAIN/VAL record overlap')
    need(not ({r['eeg_path'] for r in rows}&{r['eeg_path'] for r in forbidden}),'No TRAIN/VAL EEG path overlap')
    counts=dict(T_model_records=144,W_model_records=144,T_forward_calls=0,T_input_windows=0,T_retained_windows=0,W_forward_calls=0,W_input_sample_times=0,EEG_record_reads=48,target_record_reads=48,optimizer_updates=0)
    for r in rows:
        for b in range(r['offset']//64*64,r['offset']+r['native_windows'],64):counts['T_forward_calls']+=3;counts['T_input_windows']+=3*min(64,offset-b)
        counts['T_retained_windows']+=3*r['native_windows']
        for b in range(0,r['common_samples'],4096):counts['W_forward_calls']+=3;counts['W_input_sample_times']+=3*(min(r['common_samples'],b+4096+124)-max(0,b-124))
    need((counts['T_forward_calls'],counts['T_input_windows'],counts['T_retained_windows'],counts['W_forward_calls'],counts['W_input_sample_times'])==(1314,83991,74889,1800,7623909),'Exact independent NN geometry')
    need(sum(len(r['blocks']) for r in rows)==596 and sum(b['samples'] for r in rows for b in r['blocks'])==2288592,'Original eligible block support')
    inputs={r[k]:stamp(r[k]) for r in rows for k in ['eeg_path','envelope_path']}
    need(len({r['eeg_path'] for r in rows})==48 and len({r['envelope_path'] for r in rows})==5 and len(inputs)==53,'Only48 EEG and five unique target files')
    d30=read(D30/'PROTOCOL_V01.json');models=[];weights={};sources={}
    for r in rows:
        ms=[m for m in d30['models'] if m['subject']==r['subject']]
        need(len(ms)==6 and {m['column'] for m in ms}==set(COLS[:6]),'Exact original six personal experts')
        for m in ms:
            need(sha(m['path'])==m['sha256'],'Actual existing selected weight bytes')
            weights[m['path']]=dict(sha256=m['sha256'],stamp=stamp(m['path']))
            receipt=Path(m['path']).parent/'COMPLETED.json';sources[str(receipt)]=sha(receipt)
            models.append(dict(m,record=r['record'],original_selection_record=m['record']))
    need(len(weights)==288,'288 distinct original personal checkpoints')
    for path,expected in inv['assets'].items():
        need(sha(path)==expected,'Original source/transforms/initialization identity '+path);sources[path]=expected
    paths=[Path(__file__).parent/('pub_01_s03_ss07_personal_c6_seen'+suffix+'.py') for suffix in ['', '_run','_synthetic']]
    paths += [TROOT/'input/pub_01_s03_ss07_personal_transformer_core.py',WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_model.py',WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_data.py']
    paths += [WROOT/'author'/name for name in ['EEGWaveRegressor.py','cyclic_scheduler.py','util.py','LICENSE']]
    paths += [TROOT/'INPUTS.json',D30/'PROTOCOL_V01.json',MASK,PREPARED,ROOT/'COORDINATOR_DECISION.md',ROOT/'SYNTHETIC_V01.json']
    for path in paths:sources[str(path)]=sha(path)
    samples=sum(r['common_samples'] for r in rows);cache_bytes=samples*57+48*256
    need(samples==2404407 and cache_bytes<256*1024**2,'Exact seven-column FP64 plus bool NPY budget')
    p=dict(run='D40',task='PUB-01-S03_SS07',patient_data='FORBIDDEN',status='POST-HOC INTERNAL EXPLORATORY',rows=rows,models=models,weights=weights,sources=sources,inputs=inputs,
        phase='test_seen',original_phase_records=69,original_phase_native_windows=offset,selected_people=48,missing_model_subjects=['sub-001'],seeds=SEEDS,columns=COLS,expected=counts,
        expected_tables={'BLOCKS.csv':7152,'PEOPLE.csv':576,'RULES.csv':12,'STORIES.csv':60,'PAIR_PEOPLE.csv':240,'PAIR_SUMMARY.csv':5,'C_SCORE_MEAN_REFERENCE.csv':1},
        cache=dict(waves_dtype='float64',valid_dtype='bool',columns=COLS,total_samples=samples,npy_bytes=cache_bytes,server_only=True),
        CPUs=[0,1,2,3],GPU=GPU,RSS_cap=8*GIB,CUDA_cap=4*GIB,root_cap=512*1024**2,SATA_reserve=64*GIB,wall_cap=1200,
        source_dtype='original FP32 native / FP64 Ccap and Hann',TF32_matmul=False,TF32_cudnn=True,zero_variance_prediction_r=0,nonfinite_prediction='fail, never coerce or delete people',
        new_training=0,new_calibration=0,weight_search=False,automatic_retry=False,other21_seen_payloads_allowed=False,heldout_or_external_allowed=False,bootstrap=None,
        aggregation='original eligible block mean within person; fixed48 mean',independent_C6_seed_repeats=0,uncertainty_scope='descriptive five stories, person/story confounded',
        unique_EEG_files=48,unique_target_files=5,input_payload_content_hashing=False)
    write(ROOT/'PROTOCOL_V01.json',p);write(ROOT/'FROZEN_V01.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),zero_NN=True,zero_fit=True))
    print(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),cache=p['cache'],expected=counts,sources=len(sources),weights=len(weights),payload_stamps=len(inputs))),flush=True)

def frozen():
    p=read(ROOT/'PROTOCOL_V01.json');need(sha(ROOT/'PROTOCOL_V01.json')==read(ROOT/'FROZEN_V01.json')['protocol_sha256'],'Frozen protocol')
    for path,expected in p['sources'].items():need(sha(path)==expected,'Actual dependency '+path)
    for path,meta in p['weights'].items():need(stamp(path)==meta['stamp'],'Previously byte-verified selected weight stamp')
    for path,expected in p['inputs'].items():need(stamp(path)==expected,'Only authorized payload identity')
    return p
def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ['CUDA_VISIBLE_DEVICES']=''
    import pub_01_s03_ss07_personal_c6_seen_synthetic as module
    write(ROOT/'SYNTHETIC_V01.json',module.run())
def gpu_empty():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10)
    need(all(line.split(',')[0].strip()!=GPU for line in result.stdout.splitlines() if line.strip()),'Selected GPU has no existing compute client')
def launch():
    p=frozen();review=read(ROOT/'EXECUTION_REVIEW.json');need(review['passed'] and review['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json'),'Actual bound source review')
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
    write(ROOT/'PREIMPORT.json',dict(**who,CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(ROOT/'PROTOCOL_V01.json')))
    try:
        import pub_01_s03_ss07_personal_c6_seen_run as module
        module.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    need(not args.resume,'No resume, no retry, before numeric imports')
    globals()[args.action]()
