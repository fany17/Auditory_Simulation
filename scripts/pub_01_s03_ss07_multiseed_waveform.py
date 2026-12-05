"""D39 stdlib-only admission to the narrowly authorized existing waveform caches."""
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

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_fixed_multiseed_waveform_20261203';D30=BASE/'s03_fixed_fusion_diagnostic_20261130';D33=BASE/'s03_source_held_reliability_20261130';D38=BASE/'s03_internal_representation_readout_20261203'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python';GIB=1024**3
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
    if not p.is_relative_to(ROOT):raise RuntimeError('Only new D39 root writes')
    with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def identity(pid=None):
    pid=os.getpid() if pid is None else pid;proc=Path('/proc')/str(pid);fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=pid,UID=proc.stat().st_uid,startticks=int(fields[19]))
def tree_bytes():
    value=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():value+=p.stat().st_size
        except FileNotFoundError:pass
    return value
def guard():
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*GIB or tree_bytes()>64*1024**2 or shutil.disk_usage(ROOT).free<64*GIB:raise RuntimeError('Frozen D39 resource boundary')
def csv_rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def prepare():
    if (ROOT/'PROTOCOL_V01.json').exists():raise RuntimeError('Preserve original protocol')
    prior=read(D38/'PROTOCOL_V01.json');full=read(D30/'CACHE_MANIFEST.json');inputs={};supports={'CAL':[],'FULL':[]}
    if prior['seeds']!=[1024,2026,31415]:raise RuntimeError('Inherited fixed CAL seed-column order')
    lookup={str(r['rid']):r for r in prior['records']};references={}
    for row in csv_rows(D38/'OUTER_SEGMENTS.csv'):
        if row['rule'] not in ['C_1024','C_2026','C_31415']:continue
        record=lookup[row['rid']]['record'];key=('CAL',row['subject'],record,int(row['start']),row['rule'])
        if key in references:raise RuntimeError('Duplicate original CAL C reference')
        references[key]=dict(r=float(row['r']),MSE=float(row['MSE']),samples=int(row['stop'])-int(row['start']))
    for row in csv_rows(D30/'MIXED_BLOCKS.csv'):
        if row['rule'] not in ['C_1024','C_2026','C_31415']:continue
        key=('FULL',row['subject'],row['record'],int(row['start']),row['rule'])
        if key in references:raise RuntimeError('Duplicate original FULL C reference')
        references[key]=dict(r=float(row['r']),MSE=float(row['MSE']),samples=int(row['samples']))
    def block(support,subject,record,a,z,samples):
        refs={}
        for rule in ['C_1024','C_2026','C_31415']:
            old=references[support,subject,record,a,rule]
            if old['samples']!=samples:raise RuntimeError('Reference C support identity')
            refs[rule]=dict(r=old['r'],MSE=old['MSE'])
        return dict(start=a,stop=z,samples=samples,reference_C=refs)
    for old in prior['records']:
        arrays=old['HELD'];row=dict(subject=old['subject'],record=old['record'],group=old['family'],n=old['n'],waves=arrays['waves'],valid=arrays['valid'])
        if arrays['waves']['shape']!=[old['n'],7] or arrays['waves']['dtype']!='float64' or arrays['valid']['shape']!=[old['n']]:raise RuntimeError('Audited CAL producer column geometry')
        if not Path(row['waves']['path']).is_relative_to(D33/'cache/CAL'):raise RuntimeError('Only D33 HELD CAL physical cache')
        row['blocks']=[block('CAL',row['subject'],row['record'],s['start'],s['stop'],3840) for s in old['segments']];supports['CAL'].append(row)
    expected_columns=['T1024','T2026','T31415','W1024','W2026','W31415','target']
    if full['columns']!=expected_columns:raise RuntimeError('Full cache fixed column order')
    for old in full['records']:
        if old['columns']!=expected_columns:raise RuntimeError('Same full record column order')
        arrays={key:dict(path=old[key+'_path'],sha256=old[key+'_sha256'],bytes=Path(old[key+'_path']).stat().st_size) for key in ['waves','valid']}
        if not Path(arrays['waves']['path']).is_relative_to(D30/'cache'):raise RuntimeError('Only explicitly opened old FULL VAL cache')
        row=dict(subject=old['subject'],record=old['record'],group=old['story'],n=old['samples'],**arrays)
        row['blocks']=[block('FULL',row['subject'],row['record'],b['start'],b['stop'],b['samples']) for b in old['blocks'] if b['eligible']];supports['FULL'].append(row)
    geometry={}
    for support,records in supports.items():
        geometry[support]=dict(records=len(records),people=len({r['subject'] for r in records}),groups=sorted({r['group'] for r in records}),blocks=sum(len(r['blocks']) for r in records),points=sum(b['samples'] for r in records for b in r['blocks']))
        for row in records:
            for key in ['waves','valid']:
                asset=row[key];inputs[asset['path']]=dict(stamp=stamp(asset['path']),sha256=asset['sha256'])
            for b in row['blocks']:
                if not 0<=b['start']<b['stop']<=row['n']:raise RuntimeError('Complete original record-local block extent')
    if (geometry['CAL']['records'],geometry['CAL']['blocks'],geometry['CAL']['points'])!=(85,1153,4427520) or (geometry['FULL']['records'],geometry['FULL']['blocks'],geometry['FULL']['points'])!=(49,752,2887631):raise RuntimeError('Actual two supports frozen independently')
    if len(inputs)!=268 or sum(v['stamp']['bytes'] for v in inputs.values())!=429301133 or len(references)!=5715:raise RuntimeError('Actual array/reference identity counts')
    K=[dict(seed=int(r['seed']),r=float(r['r']),MSE=float(r['MSE']),provenance='D33 published FULL HELD K; no new score or parameters') for r in csv_rows(D33/'RULES.csv') if (r['deployment'],r['source'],r['arm'])==('FULL','HELD','K')]
    if len(K)!=3:raise RuntimeError('Only three published K scalar references')
    source=Path(__file__).parent;sources={str(source/('pub_01_s03_ss07_multiseed_waveform'+tail+'.py')):sha(source/('pub_01_s03_ss07_multiseed_waveform'+tail+'.py')) for tail in ['', '_run','_synthetic']}
    for path in [D38/'PROTOCOL_V01.json',D38/'OUTER_SEGMENTS.csv',D30/'CACHE_MANIFEST.json',D30/'MIXED_BLOCKS.csv',D30/'COMPLETED.json',D30/'EXIT.json',D33/'RULES.csv',ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_METADATA.json',ROOT/'SYNTHETIC_V01.json']:
        sources[str(path)]=sha(path)
    expected_rows={'BLOCKS.csv':11430,'PEOPLE.csv':588,'RULES.csv':12,'GROUPS.csv':54,'PAIR_PEOPLE.csv':1078,'PAIR_SUMMARY.csv':22,'LOFO.csv':54,'LOFO_PAIRS.csv':99,'ORIGINAL_C_CHECKS.csv':5715,'ORIGINAL_SCORE_MEAN_REFERENCE.csv':2}
    p=dict(run='D39',task='PUB-01-S03_SS07',patient_data='FORBIDDEN',sources=sources,inputs=inputs,supports=supports,geometry=geometry,columns=expected_columns,
        fixed_rules=dict(T3='mean T1024/T2026/T31415 waveforms',W3='mean W1024/W2026/W31415 waveforms',C6='mean all six expert waveforms'),selection='none; no weights/seeds/people/group selection',expected_rows=expected_rows,score_atol=1e-12,score_rtol=1e-12,
        CPUs=[0,1,2,3],RSS_cap=2*GIB,wall_cap=120,root_cap=64*1024**2,SATA_reserve=64*GIB,fresh_only=True,automatic_retry=False,EEG_or_original_target_reads_allowed=False,new_NN=0,new_fits=0,prediction_arrays_saved=False,published_K_reference=K,
        deployment_experts=dict(C=2,T3=3,W3=3,C6=6),supports_are_not_pooled=True,old_FULL_VAL_only_explicitly_authorized=True,old_test_IS_external_allowed=False)
    write(ROOT/'PROTOCOL_V01.json',p);write(ROOT/'FROZEN_V01.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),sources=sources));print(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),arrays=len(inputs),geometry=geometry)))
def frozen():
    p=read(ROOT/'PROTOCOL_V01.json')
    if sha(ROOT/'PROTOCOL_V01.json')!=read(ROOT/'FROZEN_V01.json')['protocol_sha256']:raise RuntimeError('Frozen original protocol')
    for path,expected in p['sources'].items():
        if sha(path)!=expected:raise RuntimeError('Actual source/reference bytes '+path)
    for path,asset in p['inputs'].items():
        if stamp(path)!=asset['stamp']:raise RuntimeError('Immutable old waveform cache stamp')
    return p
def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ['CUDA_VISIBLE_DEVICES']=''
    import pub_01_s03_ss07_multiseed_waveform_synthetic as module
    write(ROOT/'SYNTHETIC_V01.json',module.run())
def launch():
    p=frozen();review=read(ROOT/'EXECUTION_REVIEW.json')
    if not review['passed'] or review['protocol_sha256']!=sha(ROOT/'PROTOCOL_V01.json'):raise RuntimeError('Actual bound review required')
    if (ROOT/'PROCESS.json').exists():raise RuntimeError('Unique fresh run, no retry')
    if shutil.disk_usage(ROOT).free<64*GIB+p['root_cap']:raise RuntimeError('SATA reserve admission')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],env=env,stdout=(ROOT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    who=identity(child.pid);write(ROOT/'PROCESS.json',who);print(json.dumps(who))
def supervise():
    p=frozen();begin=time.monotonic();child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'run'],stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT);who=identity(child.pid);write(ROOT/'WORKER_PROCESS.json',who)
    def stop(signum,frame):raise RuntimeError('Supervisor signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            try:rss=int(next(s.split()[1] for s in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if s.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            if rss>p['RSS_cap'] or time.monotonic()-begin>p['wall_cap'] or tree_bytes()>p['root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:raise RuntimeError('Actual D39 resource bound')
            time.sleep(.2)
        code=child.wait();write(ROOT/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        if code!=0 or not read(ROOT/'COMPLETED.json')['passed']:raise RuntimeError('Original D39 worker exit '+str(code))
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (ROOT/'EXIT.json').exists():write(ROOT/'EXIT.json',dict(**who,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin,failure_reason=error))
        if not (ROOT/'SUPERVISOR_EXIT.json').exists():write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,true_worker_wait=True))
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=error,worker_exit=code,automatic_retry=False));raise
def run():
    p=frozen();os.sched_setaffinity(0,p['CPUs']);who=identity();deadline=time.monotonic()+15
    while not (ROOT/'WORKER_PROCESS.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('Worker registration missing')
        time.sleep(.02)
    if who!=read(ROOT/'WORKER_PROCESS.json') or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('Worker identity/GPU invisibility')
    write(ROOT/'PREIMPORT.json',dict(**who,CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',protocol_sha256=sha(ROOT/'PROTOCOL_V01.json')))
    try:
        import pub_01_s03_ss07_multiseed_waveform_run as module
        module.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.resume:raise RuntimeError('Fresh-only, no resume before numeric imports')
    {'synthetic':synthetic,'prepare':prepare,'launch':launch,'supervise':supervise,'run':run}[args.action]()
