"""D35 stdlib admission, initially only bounded4-update engineering enabled."""
import argparse
from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path
import shutil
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


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,obj):
    path=Path(path)
    if not path.is_relative_to(ROOT):raise RuntimeError('Only independent D35 root writable')
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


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


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','engineering-launch','engineering-supervise','engineering-worker']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.resume:raise RuntimeError('D35 fresh-start-only, no resume before scientific imports')
    {'prepare':prepare,'engineering-launch':launch,'engineering-supervise':supervise,'engineering-worker':worker}[args.action]()
