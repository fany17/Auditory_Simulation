"""D34 stdlib admission and engineering supervisor; formal launch not yet enabled."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_hq_decaf_strong_20261202'
SOURCES=BASE/'s03_hq_decaf_interfaces_20261202'
PYTHON=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
GIB=1024**3
NAMES=['pub_01_s03_ss07_hq_decaf'+x+'.py' for x in ['', '_model','_data','_engineering']]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    if not Path(path).is_relative_to(ROOT):raise RuntimeError('D34 output only')
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def identity(pid):
    folder=Path('/proc')/str(pid);raw=(folder/'stat').read_text();fields=raw[raw.rindex(')')+2:].split()
    return dict(PID=pid,UID=folder.stat().st_uid,startticks=int(fields[19]))


def tree_bytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total


def protocol():
    value=json.loads((ROOT/'ENGINEERING_PROTOCOL_V01.json').read_text())
    for path,digest in value['source_files'].items():
        if sha(path)!=digest:raise RuntimeError('Frozen engineering source mismatch '+path)
    return value


def prepare():
    # The empty root/input is explicitly made by code deployment, not data ingest.
    ROOT.mkdir(exist_ok=True)
    files={str(Path(__file__).parent/name):sha(Path(__file__).parent/name) for name in NAMES}
    hq=list(csv.DictReader((SOURCES/'HQ_SOURCE_INDEX.csv').open()))
    decaf=list(csv.DictReader((SOURCES/'DECAF_NECESSARY_SOURCE_INDEX.csv').open()))
    for row in hq+decaf:
        if sha(row['server_path'])!=row['sha256']:raise RuntimeError('Fixed author source identity')
        files[row['server_path']]=row['sha256']
    decision=ROOT/'COORDINATOR_EXECUTION_DECISION.md'
    if not decision.exists():raise RuntimeError('Actual decision must be persisted before engineering')
    value=dict(status='BOUNDED_ENGINEERING_ONLY_NO_FORMAL_TRAINING',source_files=files,
        decision_path=str(decision),decision_sha256=sha(decision),
        task='PUB-01-S03_SS07',patient_data='FORBIDDEN',TRAIN_records=426,VAL_performance_pilot=False,
        actual_TRAIN_optimizer_updates_cap=12,updates_per_role=4,
        roles=['HQ','DECAF_EEG','DECAF_FULL'],seed=1024,
        GPU=GPU,CPUs=[0,1,2,3],RAM_cap=32*GIB,GPU_cap=32*GIB,root_cap=8*GIB,SATA_reserve=64*GIB,
        worker_wall_cap_seconds=1200,float32=True,TF32=False,AMP=False,cudnn_benchmark=False,
        cudnn_deterministic=False,resume_allowed=False,engineering_not_formal_initializer=True,
        synthetic_output_atol=2e-5,synthetic_output_rtol=2e-4,
        synthetic_gradient_atol=1e-4,synthetic_gradient_rtol=5e-4,
        all_array_weights_cache_and_parameters_server_only=True)
    write(ROOT/'ENGINEERING_PROTOCOL_V01.json',value);print(json.dumps(dict(protocol_sha256=sha(ROOT/'ENGINEERING_PROTOCOL_V01.json'),source_files=len(files))))


def launch():
    p=protocol()
    if any((ROOT/name).exists() for name in ['ENGINEERING_PROCESS.json','ENGINEERING_SUPERVISOR_EXIT.json']):raise RuntimeError('One engineering launch only')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=10)
    if p['GPU'] in clients:raise RuntimeError('Designated GPU has compute client')
    if shutil.disk_usage(ROOT).free<p['SATA_reserve']+p['root_cap']:raise RuntimeError('SATA admission')
    log=(ROOT/'ENGINEERING_SUPERVISOR.log').open('xb')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'engineering-supervise'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    ident=identity(child.pid);write(ROOT/'ENGINEERING_PROCESS.json',ident);print(json.dumps(ident))


def supervise():
    p=protocol();log=(ROOT/'ENGINEERING_WORKER.log').open('xb');env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['GPU'],
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MPLCONFIGDIR=str(ROOT/'mpl_config'))
    child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'engineering-worker'],stdout=log,stderr=subprocess.STDOUT,env=env)
    ident=identity(child.pid);write(ROOT/'ENGINEERING_WORKER_PROCESS.json',ident);start=time.monotonic();reason=None
    try:
        while child.poll() is None:
            # Scientific worker also writes own identity after binding before imports.
            status=Path('/proc')/str(child.pid)/'status'
            try:rss=int(next(x.split()[1] for x in status.read_text().splitlines() if x.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):rss=0
            if time.monotonic()-start>p['worker_wall_cap_seconds']:reason='Engineering wall cap'
            if rss>p['RAM_cap']:reason='Engineering RSS cap'
            if tree_bytes()>p['root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:reason='Engineering disk cap'
            if reason:raise RuntimeError(reason)
            time.sleep(.5)
        code=child.wait()
        write(ROOT/'ENGINEERING_WORKER_EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start))
        if code!=0:raise RuntimeError('Engineering worker exit '+str(code))
        write(ROOT/'ENGINEERING_SUPERVISOR_EXIT.json',dict(exit_code=0,passed=True,true_worker_Popen_wait=True))
    except BaseException:
        if child.poll() is None:child.terminate()
        code=child.wait()
        write(ROOT/'ENGINEERING_SUPERVISOR_FAILURE.json',dict(error=traceback.format_exc(),worker_exit=code,reason=reason))
        raise


def worker():
    p=protocol();os.sched_setaffinity(0,p['CPUs'])
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=p['GPU'] or sorted(os.sched_getaffinity(0))!=p['CPUs']:raise RuntimeError('Worker admission identity')
    write(ROOT/'ENGINEERING_WORKER_PREIMPORT.json',dict(**identity(os.getpid()),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES']))
    import pub_01_s03_ss07_hq_decaf_engineering as engineering
    engineering.run(ROOT,write,sha)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','engineering-launch','engineering-supervise','engineering-worker']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.resume:raise RuntimeError('D34 fresh-start-only; resume rejected before scientific imports')
    {'prepare':prepare,'engineering-launch':launch,'engineering-supervise':supervise,'engineering-worker':worker}[args.action]()
