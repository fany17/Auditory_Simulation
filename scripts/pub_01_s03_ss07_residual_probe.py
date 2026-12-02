"""D37 stdlib fresh-only freeze/admission for the sole nested shared probe."""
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
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');ROOT=BASE/'s03_residual_probe_20261203';S33=BASE/'s03_source_held_reliability_20261130';S36=BASE/'s03_residual_spectrum_20261203'
PYTHON='/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'
NAMES=['pub_01_s03_ss07_residual_probe'+s+'.py' for s in ['','_core','_synthetic','_run']]
GIB=1024**3
SYNTHETIC_RECEIPT=ROOT/'SYNTHETIC_COMPLETED_V02.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def write(p,j,live=False):
    p=Path(p)
    if not p.is_relative_to(ROOT):raise RuntimeError('Independent D37 root writes only')
    temp=p.with_suffix(p.suffix+'.writing') if live else p
    with temp.open('x') as f:json.dump(j,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:os.replace(temp,p)
def ident(pid):
    p=Path('/proc')/str(pid);s=(p/'stat').read_text();v=s[s.rindex(')')+2:].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(v[19]))
def tree_bytes():
    n=0
    for f in ROOT.rglob('*'):
        try:
            if f.is_file():n+=f.stat().st_size
        except FileNotFoundError:pass
    return n
def guard():
    status=Path('/proc/self/status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
    if rss>16*GIB or tree_bytes()>256*1024**2 or shutil.disk_usage(ROOT).free<64*GIB:raise RuntimeError('Frozen memory/storage resource boundary')
def progress(phase,**j):write(ROOT/'PROGRESS.json',dict(phase=phase,**j),live=True)
def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    start=time.monotonic()
    try:
        import pub_01_s03_ss07_residual_probe_synthetic as s
        result=s.run();result.update(wall_seconds=time.monotonic()-start,sources={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES})
        write(SYNTHETIC_RECEIPT,result);print(json.dumps(result))
    except BaseException:
        write(ROOT/'SYNTHETIC_FAILURE_V02.json',dict(error=traceback.format_exc(),real_EEG_reads=0,expert_NN=0));raise
def prepare():
    source={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES}
    syn=read(SYNTHETIC_RECEIPT);assert syn['passed'] and syn['sources']==source
    old=read(S33/'PROTOCOL_V03.json');cal=read(S33/'CACHE_CAL.json');geometry=read(ROOT/'COORDINATOR_METADATA.json');spec=read(S36/'PROTOCOL_V01.json')
    assert read(S33/'COMPLETED.json')['passed'] and read(S33/'EXIT.json')['exit_code']==0
    assert read(S36/'finalize_v02/COMPLETED.json')['passed'] and read(S36/'finalize_v02/EXIT.json')['exit_code']==0
    assert read(S36/'coordinator_audit_v02/COMPLETED.json')['passed']
    assert geometry['features']==2112 and geometry['points']==4427520 and geometry['segments']==1153
    assets={};records=[];flat=0;minimum_future=None
    for rid,item in enumerate(cal):
        row=item['row'];g=spec['records'][rid]['geometry']
        assert g['record']==row['record'] and g['subject']==row['subject'] and row['phase']=='train'
        eeg=Path(row['eeg_path']);oldstamp=old['inputs'][str(eeg)];now=stamp(eeg)
        assert now['bytes']==oldstamp.get('bytes',oldstamp.get('size')) and now['mtime_ns']==oldstamp['mtime_ns']
        eeg_descriptor=dict(path=str(eeg),**now,kind='raw_EEG_existing_producer_stamp_no_new_bigfile_hash')
        assets[str(eeg)]=eeg_descriptor;held={k:item['arrays'][k] for k in ['waves','valid']}
        for a in held.values():
            assert stamp(a['path'])['bytes']==a['bytes'];assets[a['path']]=dict(path=a['path'],**stamp(a['path']),sha256=a['sha256'],kind='HELD_CAL_cache')
        segments=[]
        for index in range(g['segments']):
            a=g['start']+index*3840;z=a+3840;remaining=row['common_samples']-1-(z-1+32)
            assert remaining>=0;minimum_future=remaining if minimum_future is None else min(minimum_future,remaining)
            segments.append(dict(index=index,start=a,stop=z,flat_start=flat,flat_stop=flat+3840));flat+=3840
        records.append(dict(rid=rid,record=row['record'],subject=row['subject'],family=row['source_family'],n=row['common_samples'],EEG_path=str(eeg),HELD=held,segments=segments,upstream_weight_identities=item['weights']))
    assert len(records)==85 and flat==4427520 and minimum_future==665
    for path in [ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_METADATA.json',SYNTHETIC_RECEIPT,
                 S33/'PROTOCOL_V03.json',S33/'CACHE_CAL.json',S33/'COMPLETED.json',S33/'EXIT.json',
                 S36/'PROTOCOL_V01.json',S36/'finalize_v02/COMPLETED.json',S36/'finalize_v02/EXIT.json',S36/'coordinator_audit_v02/COMPLETED.json']:
        source[str(path)]=sha(path)
    seeds=[1024,2026,31415];rules=['C'+str(s) for s in seeds]+['C_MEAN'+str(s) for s in seeds]+['C_EEG'+str(s) for s in seeds]+['EEG_Y','TRAIN_Y_MEAN']
    forecast=141680640+128+124524*512+9000*256+12683*256+16*1024**2
    assert forecast<256*1024**2
    p=dict(task='PUB-01-S03_SS07',run='D37',patient_data='FORBIDDEN',sources=source,input_assets=assets,records=records,
        seeds=seeds,families=sorted({r['family'] for r in records}),subjects=sorted({r['subject'] for r in records}),training_sets=geometry['sets'],rules=rules,
        EEG_channels=64,leads=list(range(33)),feature_count=2112,intercept_unpenalized=True,EEG_dtype='raw float64, no old norm',responses=['y-C1024','y-C2026','y-C31415','y'],
        alphas=[1e-6,1e-5,1e-4,1e-3,1e-2,.1,1.,10.,100.],TRAIN_weight='1/(actual TRAIN people * actual person TRAIN target points)',
        normalization='Feature and response moments from actual TRAIN only; response scaling algebraically undone without changing mean-Gram lambda',
        inner_selection='physical envelope macro r; residual3seed equal r mean shares alpha; exact tie lower MSE then larger alpha; no epsilon tie',
        scoring='Each true constant prediction or target => r0 with separate flags; no finite failures coerced. Person mean of segment scores then people mean.',
        counts=dict(unique_target_points=4427520,segments=1153,record_Grams=85,Gram_bytes=3033169920,inner_unique_sets=6,outer_sets=4,
            actual_decompositions=10,coefficient_vectors_actual=232,coefficient_vector_logical_uses=448,inner_candidate_scalar_predictions=478172160,
            outer_segment_rows=12683,outer_person_rows=539,OOF_net_bytes=141680640,minimum_future_margin=minimum_future),
        CPUs=list(range(16)),threads=16,RSS_cap=16*GIB,wall_cap=4*3600,root_cap=256*1024**2,SATA_reserve=64*GIB,forecast_bytes=forecast,
        cached_moment_policy='85record lower-triangle FP64 Grams in RAM only; no whole design/no per3840 Gram files; raw normalizations/coefficients/OOF server only',
        matrix_normal_equation_atol=1e-7,synthetic_atol=2e-9,synthetic_rtol=2e-7,score_atol=2e-12,score_rtol=2e-11,
        fresh_only=True,automatic_retry=False,expert_NN=0,old_VAL_test_external_reads=0,old_scale_or_norm_refits=0)
    write(ROOT/'PROTOCOL_V01.json',p);write(ROOT/'FROZEN_V01.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),sources=source))
    print(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),input_assets=len(assets),source_assets=len(source),records=85,points=flat,minimum_future_margin=minimum_future,forecast_bytes=forecast)))
def frozen():
    p=read(ROOT/'PROTOCOL_V01.json');assert sha(ROOT/'PROTOCOL_V01.json')==read(ROOT/'FROZEN_V01.json')['protocol_sha256']
    for path,digest in p['sources'].items():assert sha(path)==digest,path
    for path,expected in p['input_assets'].items():
        actual=stamp(path);assert all(actual[k]==expected[k] for k in ['bytes','mtime_ns']),path
    return p
def launch():
    p=frozen();review=read(ROOT/'EXECUTION_REVIEW.json');assert review['passed'] and review['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json')
    if (ROOT/'PROCESS.json').exists():raise RuntimeError('Unique fresh-only run, no retry/resume')
    if shutil.disk_usage(ROOT).free<64*GIB+p['forecast_bytes']:raise RuntimeError('Projected SATA reserve')
    memory=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if memory<64*GIB+p['RSS_cap']:raise RuntimeError('Shared host memory reserve')
    write(ROOT/'START_RESOURCE.json',dict(MemAvailable=memory,SATA_free_bytes=shutil.disk_usage(ROOT).free,CPU_count=os.cpu_count(),process_RSS_cap=p['RSS_cap']))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16',MKL_NUM_THREADS='16')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],env=env,stdout=(ROOT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    identity=ident(child.pid);write(ROOT/'PROCESS.json',identity);print(json.dumps(identity))
def supervise():
    p=frozen();begin=time.monotonic();child=subprocess.Popen([PYTHON,str(Path(__file__)),'run'],stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    identity=ident(child.pid);write(ROOT/'WORKER_PROCESS.json',identity)
    def interrupted(signum,frame):raise RuntimeError('Supervisor received signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while child.poll() is None:
            try:
                status=(Path('/proc')/str(child.pid)/'status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            if rss>p['RSS_cap'] or time.monotonic()-begin>p['wall_cap'] or tree_bytes()>p['root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:raise RuntimeError('Frozen actual RSS/wall/root/SATA boundary')
            time.sleep(1)
        code=child.wait();write(ROOT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        if code!=0:raise RuntimeError('Formal shared probe worker exit '+str(code))
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=60)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (ROOT/'EXIT.json').exists():
            write(ROOT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin,failure_reason=error,supervisor_exception=True))
        if not (ROOT/'SUPERVISOR_EXIT.json').exists():write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,true_worker_wait=True,worker_exit=code))
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=error,worker_exit=code,automatic_retry=False));raise
def run():
    p=frozen();os.sched_setaffinity(0,p['CPUs']);os.environ['CUDA_VISIBLE_DEVICES']=''
    identity=ident(os.getpid());deadline=time.monotonic()+15
    while not (ROOT/'WORKER_PROCESS.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Missing actual parent worker registration')
        time.sleep(.05)
    registered=read(ROOT/'WORKER_PROCESS.json')
    if any(identity[k]!=registered[k] for k in identity):raise RuntimeError('Actual child identity mismatch')
    write(ROOT/'PREIMPORT.json',dict(**identity,CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',protocol_sha256=sha(ROOT/'PROTOCOL_V01.json')))
    try:
        import pub_01_s03_ss07_residual_probe_run as work
        work.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),expert_NN=0,automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.resume:raise RuntimeError('D37 fresh-only, no resume before science imports')
    dict(synthetic=synthetic,prepare=prepare,launch=launch,supervise=supervise,run=run)[args.action]()
