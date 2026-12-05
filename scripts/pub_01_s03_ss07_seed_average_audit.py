"""D39 independent complete cached-waveform audit; no production imports or NN."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_fixed_multiseed_waveform_20261203'
OUT=ROOT/'coordinator_audit_v01'
CORE=BASE/'s03_seed_average_audit_core_20261203.py'
PYTHON=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
PROTOCOL='022eb52c7fdd325d4eaf2c40e562b9352848d64e7679a2abe0c37901d7ee1d16'
ATOL=2e-12
RTOL=2e-11

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def who(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid)
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int((p/'stat').read_text().rsplit(')',1)[1].split()[19]))
def check(ok,message):
    if not ok:raise AssertionError(message)

def prepare():
    check(sha(ROOT/'PROTOCOL_V01.json')==PROTOCOL,'Reviewed protocol exact bytes')
    OUT.mkdir(exist_ok=False)
    write(OUT/'FROZEN.json',dict(protocol_sha256=PROTOCOL,sources={str(Path(__file__)):sha(__file__),str(CORE):sha(CORE)},atol=ATOL,rtol=RTOL,
        prepared_before_new_results=not (ROOT/'COMPLETED.json').exists(),scope='All 1905 original blocks x six fixed waveform rules and all scalar aggregates; no expert replay',
        real_arrays_read=0,NN=0,fits=0,optimizer_updates=0))
    print(json.dumps(read(OUT/'FROZEN.json')))

def bindings():
    f=read(OUT/'FROZEN.json');check(sha(ROOT/'PROTOCOL_V01.json')==f['protocol_sha256']==PROTOCOL,'Frozen protocol')
    for path,h in f['sources'].items():check(sha(path)==h,'Frozen independent audit source '+path)
    return read(ROOT/'PROTOCOL_V01.json')

def run():
    p=bindings();done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json')
    check(done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'],'Complete original production with actual wait')
    check(read(ROOT/'SUPERVISOR_EXIT.json')['passed'],'Original supervisor succeeded')
    os.sched_setaffinity(0,[0,1,2,3]);check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','No GPU')
    write(OUT/'STARTED.json',dict(**who(),protocol_sha256=PROTOCOL,CPUs=sorted(os.sched_getaffinity(0))))
    import numpy as np
    spec=importlib.util.spec_from_file_location('independent_core',CORE);core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    begin=time.monotonic();cpu=time.process_time();checks=0;maxdiff=0.;blocks=[];bridge=[]
    def equal(a,b,label):
        nonlocal checks,maxdiff
        checks+=1
        if isinstance(b,float):
            a=float(a);check(math.isfinite(a) and math.isfinite(b),label+' finite');diff=abs(a-b);maxdiff=max(maxdiff,diff)
            check(diff<=ATOL+RTOL*abs(b),label)
        elif isinstance(b,int):check(int(a)==b,label)
        else:check(a==b,label)
    def table(name,expected,keys):
        got=rows(ROOT/name);check(len(got)==len(expected)==p['expected_rows'][name],name+' complete rows')
        index={tuple(str(r[k]) for k in keys):r for r in got};check(len(index)==len(got),name+' no duplicates')
        for item in expected:
            key=tuple(str(item[k]) for k in keys);check(key in index,name+' exact identities')
            for field,value in item.items():equal(index[key][field],value,name+'/'+field)
    # Reconstruct approved supports from their two original manifests, independently.
    prior=read(BASE/'s03_internal_representation_readout_20261203/PROTOCOL_V01.json')
    manifest=read(BASE/'s03_fixed_fusion_diagnostic_20261130/CACHE_MANIFEST.json')
    original={'CAL':{},'FULL':{}}
    for r in prior['records']:
        original['CAL'][r['record']]=dict(subject=r['subject'],group=r['family'],n=r['n'],waves=r['HELD']['waves']['path'],valid=r['HELD']['valid']['path'],
            blocks=[(b['start'],b['stop'],3840) for b in r['segments']])
    for r in manifest['records']:
        check(r['columns']==['T1024','T2026','T31415','W1024','W2026','W31415','target'],'Fixed physical column order')
        original['FULL'][r['record']]=dict(subject=r['subject'],group=r['story'],n=r['samples'],waves=r['waves_path'],valid=r['valid_path'],
            blocks=[(b['start'],b['stop'],b['samples']) for b in r['blocks'] if b['eligible']])
    for path,h in p['sources'].items():check(sha(path)==h,'Original source/reference bytes')
    input_bytes=0;array_files=0
    for support,records in p['supports'].items():
        check({r['record'] for r in records}==set(original[support]),'Complete approved records')
        for r in records:
            base=original[support][r['record']]
            for field in ['subject','group','n']:equal(r[field],base[field],'Original '+field)
            check([(b['start'],b['stop'],b['samples']) for b in r['blocks']]==base['blocks'],'Original physical support')
            for field in ['waves','valid']:
                asset=r[field];check(asset['path']==base[field],'Only approved old caches')
                check(sha(asset['path'])==asset['sha256'],'Actual original cached bytes')
                input_bytes+=Path(asset['path']).stat().st_size;array_files+=1
            wave=np.load(base['waves'],mmap_mode='r',allow_pickle=False);mask=np.load(base['valid'],mmap_mode='r',allow_pickle=False)
            check(wave.shape==(r['n'],7) and mask.shape==(r['n'],),'Original full-record shape')
            for b in r['blocks']:
                result=core.evaluate(wave,mask,b['start'],b['stop'],b['samples'])
                for rule,(rr,mm) in result.items():
                    item=dict(support=support,rule=rule,subject=r['subject'],record=r['record'],group=r['group'],start=b['start'],stop=b['stop'],samples=b['samples'],r=rr,MSE=mm)
                    blocks.append(item)
                    if rule in core.RULES[:3]:
                        old=b['reference_C'][rule];equal(rr,old['r'],'Original C r');equal(mm,old['MSE'],'Original C MSE')
                        bridge.append(dict(support=support,rule=rule,subject=r['subject'],record=r['record'],start=b['start'],r_difference=abs(rr-old['r']),MSE_difference=abs(mm-old['MSE'])))
            del wave,mask
    table('BLOCKS.csv',blocks,['support','rule','record','start']);table('ORIGINAL_C_CHECKS.csv',bridge,['support','rule','record','start'])
    people=[];summaries=[];groups=[];pairs=[];person_pairs=[];lofo=[];lofo_pairs=[];missing=[];references=[]
    pair_rules=[(a,b) for a in core.RULES[3:] for b in core.RULES[:3]]+[('C6','T3'),('C6','W3')]
    def pairs_for(support,ps,dropped=None):
        subjects=sorted({s for r,s in ps})
        for left,right in pair_rules:
            dr=[ps[left,s][0]-ps[right,s][0] for s in subjects];dm=[ps[left,s][1]-ps[right,s][1] for s in subjects]
            item=dict(support=support,left=left,right=right,people=len(subjects),delta_r=math.fsum(dr)/len(dr),delta_MSE=math.fsum(dm)/len(dm))
            if dropped is None:
                item.update(positive_r=sum(v>0 for v in dr),negative_r=sum(v<0 for v in dr),zero_r=sum(v==0 for v in dr));pairs.append(item)
                person_pairs.extend(dict(support=support,left=left,right=right,subject=s,delta_r=rr,delta_MSE=mm) for s,rr,mm in zip(subjects,dr,dm))
            else:item['dropped_group']=dropped;lofo_pairs.append(item)
    for support in original:
        selected=[b for b in blocks if b['support']==support];ps,ms,absent=core.aggregate(selected);check(not absent,'All original people included')
        for (rule,subject),(rr,mm,n) in ps.items():people.append(dict(support=support,rule=rule,subject=subject,blocks=n,r=rr,MSE=mm))
        for rule,(rr,mm) in ms.items():summaries.append(dict(support=support,rule=rule,people=49,r=rr,MSE=mm))
        pairs_for(support,ps)
        for group in sorted({b['group'] for b in selected}):
            gps,gms,_=core.aggregate([b for b in selected if b['group']==group]);n=len({s for r,s in gps})
            for rule,(rr,mm) in gms.items():groups.append(dict(support=support,rule=rule,group=group,people=n,r=rr,MSE=mm))
            lps,lms,absent=core.aggregate(selected,omitted_group=group);n=len({s for r,s in lps})
            for rule,(rr,mm) in lms.items():lofo.append(dict(support=support,dropped_group=group,rule=rule,people=n,r=rr,MSE=mm))
            missing.append(dict(support=support,dropped_group=group,people=n,missing_subjects=absent));pairs_for(support,lps,group)
        references.append(dict(support=support,reference='mean of three original C scores, NOT C6',r=math.fsum(ms[r][0] for r in core.RULES[:3])/3,MSE=math.fsum(ms[r][1] for r in core.RULES[:3])/3))
    for name,data,keys in [('PEOPLE.csv',people,['support','rule','subject']),('RULES.csv',summaries,['support','rule']),('GROUPS.csv',groups,['support','rule','group']),
        ('PAIR_PEOPLE.csv',person_pairs,['support','left','right','subject']),('PAIR_SUMMARY.csv',pairs,['support','left','right']),('LOFO.csv',lofo,['support','dropped_group','rule']),
        ('LOFO_PAIRS.csv',lofo_pairs,['support','dropped_group','left','right']),('ORIGINAL_SCORE_MEAN_REFERENCE.csv',references,['support'])]:table(name,data,keys)
    check(read(ROOT/'LOFO_MISSING_PEOPLE.json')==missing,'All leave-group missing-person lists')
    check(array_files==268 and input_bytes==429301133,'Actual fixed cache budget')
    for field in ['new_NN','optimizer_updates','linear_solutions','EEG_reads','original_target_array_reads']:equal(done[field],0,'No additional scientific work '+field)
    for item in done['rules']:
        ref=next(r for r in summaries if (r['support'],r['rule'])==(item['support'],item['rule']))
        equal(item['r'],ref['r'],'COMPLETED summary r');equal(item['MSE'],ref['MSE'],'COMPLETED summary MSE')
    bindings()
    result=dict(passed=True,protocol_sha256=PROTOCOL,checks=checks,max_abs=maxdiff,atol=ATOL,rtol=RTOL,rows=11430,people_rows=588,
        original_C_rows=5715,cache_arrays=268,input_bytes=input_bytes,all_ten_scalar_tables=True,all_LOFO_missing_people=True,
        scope='Complete old-cache waveform combinations and physical scores; no independent EEG-to-expert NN replay',NN=0,fits=0,optimizer_updates=0,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,results=summaries)
    write(OUT/'COMPLETED.json',result);print(json.dumps(result))

def launch():
    bindings();check(not (OUT/'PROCESS.json').exists(),'Unique audit')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,__file__,'supervise'],env=env,stdout=(OUT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    write(OUT/'PROCESS.json',who(child.pid));print(json.dumps(read(OUT/'PROCESS.json')))

def supervise():
    child=subprocess.Popen([str(PYTHON),__file__,'run'],stdout=(OUT/'worker.log').open('xb'),stderr=subprocess.STDOUT);identity=who(child.pid);write(OUT/'WORKER_PROCESS.json',identity);start=time.monotonic()
    def stop(sig,frame):raise RuntimeError('Audit supervisor signal '+str(sig))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            if time.monotonic()-start>120:raise RuntimeError('120s frozen audit bound')
            try:
                rss=int(next(x.split()[1] for x in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if x.startswith('VmRSS:')))*1024
                check(rss<2*1024**3,'2GiB audit bound')
            except (FileNotFoundError,StopIteration):pass
            time.sleep(.2)
        code=child.wait();write(OUT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start));check(code==0,'Audit actual exit')
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (OUT/'EXIT.json').exists():write(OUT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start))
        write(OUT/'FAILURE.json',dict(error=error));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','run']);args=parser.parse_args()
    {'prepare':prepare,'launch':launch,'supervise':supervise,'run':run}[args.action]()
