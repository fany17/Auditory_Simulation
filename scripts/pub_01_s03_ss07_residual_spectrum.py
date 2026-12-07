"""D36 stdlib metadata freeze and one CPU-only cached residual diagnostic."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_residual_spectrum_20261203';OLD=BASE/'s03_source_held_reliability_20261130'
PYTHON=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
NAMES=['pub_01_s03_ss07_residual_spectrum'+s+'.py' for s in ['','_core','_run']]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def write(p,j):
    p=Path(p)
    if not p.is_relative_to(ROOT):raise RuntimeError('Only new D36 root writable')
    with p.open('x') as f:json.dump(j,f,indent=2,allow_nan=False);f.write('\n')
def ident(pid):
    p=Path('/proc')/str(pid);s=(p/'stat').read_text();v=s[s.rindex(')')+2:].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(v[19]))
def tree_bytes():
    total=0
    for f in ROOT.rglob('*'):
        try:
            if f.is_file():total+=f.stat().st_size
        except FileNotFoundError:pass
    return total
def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    import pub_01_s03_ss07_residual_spectrum_core as c
    start=time.monotonic()
    try:
        j=c.synthetic();j.update(source_sha256=sha(Path(__file__).parent/NAMES[1]),wall_seconds=time.monotonic()-start)
        write(ROOT/'SYNTHETIC_COMPLETED_V01.json',j);print(json.dumps(j))
    except BaseException:
        write(ROOT/'SYNTHETIC_FAILURE_V01.json',dict(error=traceback.format_exc(),source_sha256=sha(Path(__file__).parent/NAMES[1]),NN=0,real_cache_reads=0));raise
def prepare():
    old=read(OLD/'PROTOCOL_V03.json');cal=read(OLD/'CACHE_CAL.json');g=read(ROOT/'COORDINATOR_GEOMETRY.json')
    assert sha(OLD/'PROTOCOL_V03.json')=='504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2'
    assert old['cache_schema']=='CAL/HELPER waves float64[N,7]:T1024,T2026,T31415,W1024,W2026,W31415,target; bool[N] Hann mask; shared power float64[N]'
    assert read(OLD/'COMPLETED.json')['passed'] and read(OLD/'EXIT.json')['exit_code']==0
    assert read(OLD/'coordinator_final_cache_audit_v01/COMPLETED.json')['passed']
    assert read(ROOT/'SYNTHETIC_COMPLETED_V01.json')['passed']
    rows=[];assets={};records=[];families=Counter();people=Counter()
    source={str(Path(__file__).parent/name):sha(Path(__file__).parent/name) for name in NAMES}
    for p in [ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'SYNTHETIC_COMPLETED_V01.json',
              OLD/'PROTOCOL_V03.json',OLD/'CACHE_CAL.json',OLD/'COMPLETED.json',OLD/'EXIT.json',OLD/'coordinator_final_cache_audit_v01/COMPLETED.json']:
        source[str(p)]=sha(p)
    for rid,record in enumerate(cal):
        row=record['row'];n=row['common_samples'];stop=((n-192)//96)*96+191;segments=(stop-1)//3840
        assert row in old['calibration'] and row['phase']=='train'
        geom=dict(rid=rid,subject=row['subject'],record=row['record'],family=row['source_family'],n=n,start=1,stop=stop,valid=stop-1,segments=segments,points=segments*3840,tail=(stop-1)%3840)
        reference=next(x for x in g['rows'] if x['record']==row['record'])
        assert all(geom[k]==reference[k] for k in ['subject','record','family','n','start','stop','valid','segments','points','tail'])
        rows.append(geom);families[geom['family']]+=segments;people[geom['subject']]+=segments
        held={k:record['arrays'][k] for k in ['waves','valid']};isrows={}
        assert held['waves']['shape']==[n,7] and held['waves']['dtype']=='float64' and held['valid']['shape']==[n] and held['valid']['dtype']=='bool'
        for seed in [1024,2026,31415]:
            m=next(x for x in old['IS_cache'] if x['seed']==seed and x['record']==row['record'])
            assert m['columns']==['T','W','target','EEG_TRAIN_normalized_power']
            isrows[str(seed)]={k:m[k] for k in ['waves_path','valid_path','waves_sha256','valid_sha256','T_weight','W_weight']}
            assert m['T_weight']['seed']==m['W_weight']['seed']==seed and m['T_weight']['subject']==m['W_weight']['subject']==row['subject']
            for k in ['waves','valid']:
                path=m[k+'_path'];assert old['assets'][path]==m[k+'_sha256']
                s=Path(path).stat();assets[path]=dict(sha256=m[k+'_sha256'],bytes=s.st_size,mtime_ns=s.st_mtime_ns)
        for m in held.values():
            s=Path(m['path']).stat();assert s.st_size==m['bytes']
            assets[m['path']]=dict(sha256=m['sha256'],bytes=s.st_size,mtime_ns=s.st_mtime_ns)
        records.append(dict(geometry=geom,HELD=held,IS=isrows,held_weight_identities=record['weights']))
    assert len(rows)==85 and len(people)==49 and sum(people.values())==1153 and dict(families)==g['families']
    # Upper line lengths enforced by each CSV writer; no FFT/cache files stored.
    forecast=48426*512+6918*384+(3570+2058+168*3+42+126)*512+85*384+884*384+14*512+1024**2
    assert forecast<32*1024**2
    protocol=dict(task='PUB-01-S03_SS07',run='D36',patient_data='FORBIDDEN',sources=source,cache_assets=assets,records=records,
        seeds=[1024,2026,31415],sources_labels=['HELD','IS'],methods=['T','W','C'],Fs=64,N=3840,
        HELD_columns=['T1024','T2026','T31415','W1024','W2026','W31415','target'],IS_columns=['T','W','target','EEG_TRAIN_normalized_power'],
        bands=[[0,.5],[.5,1],[1,2],[2,4],[4,8],[8,16],[16,32]],last_band_includes_Nyquist=True,
        spectral_definition='center each physical series then symmetric Hann; fold*abs(rFFT)^2/(N*sum(w^2)); DC/Nyquist fold1, others2',
        cross_definition='sum folded real residual cross-power; signed pooled X/sqrt(PT*PW), not MSC; aggregate energies before ratios',
        bias_definition='segment residual mean, segment mean squared, raw no-taper MSE; averages of segment bias-square, not square of aggregate bias',
        zero_denominator='NA; no epsilon',person_macro='equal segments within person then49 equal people;3seeds kept distinct',
        family_macro='within-person-family segment mean then equal contributing people; coverage explicit',
        family_contribution='sum within-person family energy over original person total segments, then fixed49 equal people; contributions sum to main macro',
        LOSO='remove each of4 families, recompute each remaining person mean; missing people excluded with count/list; not fixed49 support',
        geometry=dict(records=85,people=49,common=sum(r['n'] for r in rows),valid=sum(r['valid'] for r in rows),segments=1153,points=4427520,tail=164182,families=dict(families),people_segments=dict(people)),
        expected=dict(record_source_seed=510,segment_source_seed=6918,segment_band_rows=48426,methods_source_seed=18),
        atol=2e-12,rtol=2e-11,gate_reason='FP64 identities over3840 tapered points; absolute handles zero powers, relative preserves scale; fixed before real cache reads',
        CPUs=[0,1,2,3],RSS_cap=2*1024**3,wall_cap=300,root_cap=32*1024**2,output_forecast_bytes=forecast,
        input_policy='CAL physical cache only; actual SHA verified once at first read; reuse existing producer/audit identities, no upstream NN/state audit',
        NN=0,optimizer_updates=0,new_fits=0,VAL_test_external_array_reads=0)
    write(ROOT/'PROTOCOL_V01.json',protocol);write(ROOT/'FROZEN_V01.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),sources=source))
    print(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),cache_paths=len(assets),geometry=protocol['geometry'],output_forecast_bytes=forecast)))
def frozen():
    p=read(ROOT/'PROTOCOL_V01.json');assert sha(ROOT/'PROTOCOL_V01.json')==read(ROOT/'FROZEN_V01.json')['protocol_sha256']
    for path,digest in p['sources'].items():assert sha(path)==digest,path
    for path,m in p['cache_assets'].items():
        s=Path(path).stat();assert (s.st_size,s.st_mtime_ns)==(m['bytes'],m['mtime_ns']),path
    return p
def launch():
    p=frozen();review=read(ROOT/'EXECUTION_REVIEW.json');assert review['passed'] and review['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json')
    assert not (ROOT/'PROCESS.json').exists()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    start=time.monotonic();child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'run'],env=env,stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    identity=ident(child.pid);write(ROOT/'PROCESS.json',identity)
    try:
        while child.poll() is None:
            try:
                s=(Path('/proc')/str(child.pid)/'status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            if time.monotonic()-start>p['wall_cap'] or rss>p['RSS_cap'] or tree_bytes()>p['root_cap']:raise RuntimeError('Frozen CPU diagnostic resource cap')
            time.sleep(.2)
        code=child.wait();write(ROOT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start))
        if code:raise RuntimeError('Diagnostic actual worker exit')
        print(json.dumps(read(ROOT/'EXIT.json')))
    except BaseException:
        if child.poll() is None:child.terminate()
        code=child.wait();write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=traceback.format_exc(),worker_exit=code));raise
def run():
    p=frozen();os.sched_setaffinity(0,p['CPUs']);os.environ['CUDA_VISIBLE_DEVICES']=''
    own=ident(os.getpid());write(ROOT/'PREIMPORT.json',dict(**own,CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',protocol_sha256=sha(ROOT/'PROTOCOL_V01.json')))
    try:
        import pub_01_s03_ss07_residual_spectrum_run as work
        work.run(p)
    except BaseException:
        write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),NN=0,optimizer_updates=0));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','run']);args=parser.parse_args()
    dict(synthetic=synthetic,prepare=prepare,launch=launch,run=run)[args.action]()
