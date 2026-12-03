"""D46 stdlib admission: only99 old waveform containers, no original signals or models."""
import argparse,csv,hashlib,json,os,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_long_window_complement_20261204';D30=BASE/'s03_fixed_fusion_diagnostic_20261130';D39=BASE/'s03_fixed_multiseed_waveform_20261203';D45=BASE/'s03_personal_long_window_20261204';D29=BASE/'s03_personal_transformer_control_20261118'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python';PROTOCOL=ROOT/'PROTOCOL_V01.json';GIB=1024**3
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9'];PAIRS=[(a,b) for a in RULES[4:] for b in RULES[:4]]+[('ETW9','ET6'),('ETW9','EW6')]
NAMES=['pub_01_s03_ss07_long_window_complement'+s+'.py' for s in ['','_run','_synthetic']]
def need(ok,message):
    if not ok:raise RuntimeError(message)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write(p,x):
    p=Path(p);need(p.is_relative_to(ROOT),'Only newD46 root writable')
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def identity(pid=None):
    p=Path('/proc')/str(os.getpid() if pid is None else pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=int(p.name),UID=p.stat().st_uid,startticks=int(s[19]))
def tree_bytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total
def guard():need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*GIB and tree_bytes()<=64*1024**2 and shutil.disk_usage(ROOT).free>=64*GIB,'D46 RSS/root/SATA resource cap')
def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    import pub_01_s03_ss07_long_window_complement_synthetic as s
    write(ROOT/'SYNTHETIC_V01.json',s.run())
def prepare():
    need(sha(D29/'INPUTS.json')=='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c','Original D29 manifest')
    inv=read(D29/'INPUTS.json');old=read(D30/'CACHE_MANIFEST.json');p45=read(D45/'PROTOCOL_V01.json');complete=read(D45/'COMPLETED.json')
    need(complete['passed'] and read(D45/'EXIT.json')['exit_code']==0,'Complete E3 source')
    need(p45['subjects']==inv['subjects'] and [x['subject'] for x in old['records']]==inv['subjects'],'Exact original49 person order; no positional remapping')
    columns=['T1024','T2026','T31415','W1024','W2026','W31415','target'];need(old['columns']==columns,'Original seven physical columns')
    refs={}
    for b in rows(D39/'BLOCKS.csv'):
        if b['support']=='FULL' and b['rule'] in ['T3','W3','C6']:
            key=(b['record'],int(b['start']),b['rule']);need(key not in refs,'Unique original FULL control block')
            refs[key]=dict(subject=b['subject'],samples=int(b['samples']),r=float(b['r']),MSE=float(b['MSE']))
    for b in read(D45/'PERSONAL_E3_METRICS.json')['blocks']:
        key=(b['record'],int(b['start']),'E3');need(key not in refs,'Unique original E3 block');refs[key]=dict(subject=b['subject'],samples=b['samples'],r=b['r'],MSE=b['MSE'])
    need(len(refs)==3008,'Exactly four complete old controls')
    inputs={};records=[];val={r['subject']:r for r in inv['phases']['val']}
    def payload(path,expected):
        need(sha(path)==expected,'Actual old cached bytes once '+str(path));a=dict(path=str(path),sha256=expected,stamp=stamp(path));inputs[str(path)]=a;return a
    e3=complete['ensemble']['cache'];need(e3['sha256']=='11270baa7947474bfa2db4720649ee1daa986e745b026c4d2f5136ff4ca67343','Fixed selected personal E3 identity')
    ep=payload(e3['path'],e3['sha256'])
    for index,oldrow in enumerate(old['records']):
        v=val[oldrow['subject']];need(oldrow['record']==v['record'] and oldrow['samples']==v['common_samples'] and oldrow['story']==v['story'] and oldrow['columns']==columns,'Identical person/record/N/story columns')
        for name in ['eeg_path','envelope_path']:
            need(oldrow['source_payload_stamps'][v[name]]==inv['inputs'][v[name]],'Cached target and EEG source metadata; do not open original signals')
        data=dict(subject=v['subject'],record=v['record'],story=v['story'],source_family=v['source_family'],n=v['common_samples'],E3_key=f'p{index:03}',
            waves=payload(oldrow['waves_path'],oldrow['waves_sha256']),valid=payload(oldrow['valid_path'],oldrow['valid_sha256']),blocks=[])
        for b in oldrow['blocks']:
            if not b['eligible']:continue
            rr={rule:refs[v['record'],b['start'],rule] for rule in RULES[:4]}
            need(all(x['subject']==v['subject'] and x['samples']==b['samples'] for x in rr.values()),'All controls use same actual subject/sample support')
            data['blocks'].append(dict(start=b['start'],stop=b['stop'],samples=b['samples'],reference=rr))
        records.append(data)
    geometry=dict(records=len(records),common_samples=sum(r['n'] for r in records),blocks=sum(len(r['blocks']) for r in records),scored_points=sum(b['samples'] for r in records for b in r['blocks']),payload_files=len(inputs),input_bytes=sum(v['stamp']['bytes'] for v in inputs.values()))
    need(geometry==dict(records=49,common_samples=2935045,blocks=752,scored_points=2887631,payload_files=99,input_bytes=190802251),'Independent exact original geometry/99 byte budget')
    oldcost=read(D30/'INFERENCE_COSTS.json');tc=[x for x in oldcost if x['column'].startswith('T')];wc=[x for x in oldcost if x['column'].startswith('W')]
    need(len(tc)==len(wc)==147,'Original permodel inference cost identities')
    component=dict(T3=dict(calls=sum(x['native_forward_batches'] for x in tc),windows=sum(x['native192_windows'] for x in tc),input_points=sum(x['native192_windows'] for x in tc)*192),
        W3=dict(calls=sum(x['forward_calls'] for x in wc),input_points=sum(x['input_sample_times'] for x in wc)),
        E3={k:sum(p45['per_VAL'][subject][k] for subject in p45['subjects'])*3 for k in ['calls','windows','input_points']})
    deployment={rule:dict(calls=sum(component[x]['calls'] for x in comps),input_points=sum(component[x]['input_points'] for x in comps),components=comps,members=dict(T3=3,W3=3,E3=3,C6=6,ET6=6,EW6=6,ETW9=9)[rule]) for rule,comps in [('T3',['T3']),('W3',['W3']),('E3',['E3']),('C6',['T3','W3']),('ET6',['E3','T3']),('EW6',['E3','W3']),('ETW9',['E3','T3','W3'])]}
    sources={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES}
    small=[D30/'INFERENCE_COSTS.json',D45/'report_v01/COST_LEDGER.json',D29/'INPUTS.json',D30/'CACHE_MANIFEST.json',D30/'PROTOCOL_V01.json',D30/'COMPLETED.json',D30/'EXIT.json',D39/'PROTOCOL_V01.json',D39/'COMPLETED.json',D39/'EXIT.json',D39/'BLOCKS.csv',D39/'coordinator_audit_v01/COMPLETED.json',
        D45/'PROTOCOL_V01.json',D45/'COMPLETED.json',D45/'EXIT.json',D45/'PERSONAL_E3_METRICS.json',D45/'coordinator_audit_v01/COMPLETED.json',ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'SYNTHETIC_V01.json',ROOT/'SYNTHETIC_EXIT.json']
    for path in small:sources[str(path)]=sha(path)
    p=dict(task='PUB-01-S03_SS07',run='D46',patient_data='FORBIDDEN',sources=sources,inputs=inputs,E3=ep,columns=columns,records=records,geometry=geometry,rules=RULES,pairs=PAIRS,
        formula=dict(T3='mean3 physical T waves',W3='mean3 physical W waves',E3='original fixed-affine personal E3; do not apply affine again',C6='(T3+W3)/2',ET6='(E3+T3)/2',EW6='(E3+W3)/2',ETW9='(E3+T3+W3)/3=(E3+2*C6)/3; NOT halfC6halfE3'),
        members=dict(T3=3,W3=3,E3=3,C6=6,ET6=6,EW6=6,ETW9=9),score_absolute_tolerance=1e-12,old_bridge_rows=3008,bridge_must_precede_any_new_scores=True,
        expected_rows={'BLOCKS.csv':5264,'PEOPLE.csv':343,'RULES.csv':7,'STORIES.csv':35,'PAIR_PEOPLE.csv':686,'PAIR_SUMMARY.csv':14,'PAIR_STORIES.csv':70,'BRIDGE_CHECKS.csv':3008,'MOMENTS.csv':752},
        CPUs=[0,1,2,3],RSS_cap=2*GIB,wall_cap=300,root_cap=64*1024**2,SATA_reserve=64*GIB,new_NN=0,new_fits=0,new_calibration=0,weight_search=False,new_waveform_cache=False,
        read_boundary='Only99 numeric waveform containers:49D30waves/49valid/oneD45E3; no original EEG/target, TRAIN/CAL,weights,optimizer,audio,Mel,test/external',
        score='same block support -> person mean -> equal49 macro; trueconstant r0; finite required',
        component_deployment_geometry=component,deployment_budget=deployment,training_cost_reference=read(D45/'report_v01/COST_LEDGER.json'),
        deployment_cost='6/6/9 experts; zero current NN is cache reuse, not free deployment; historical T/W/E stages counted once, different parameters/context/training budgets')
    write(PROTOCOL,p);write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(PROTOCOL)));print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(sources),geometry=geometry)))
def frozen():
    p=read(PROTOCOL);need(sha(PROTOCOL)==read(ROOT/'FROZEN.json')['protocol_sha256'],'Frozen actual protocol')
    for path,h in p['sources'].items():need(sha(path)==h,'Actual source/small evidence '+path)
    for path,a in p['inputs'].items():need(stamp(path)==a['stamp'],'Original once-hashed99 containers unchanged stamp')
    return p
def launch():
    p=frozen();v=read(ROOT/'EXECUTION_REVIEW.json');need(v['passed'] and v['protocol_sha256']==sha(PROTOCOL),'Actual single execution review')
    need(not (ROOT/'PROCESS.json').exists() and shutil.disk_usage(ROOT).free>=p['SATA_reserve']+p['root_cap'],'Unique fresh launch and full space reserve')
    env=os.environ|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],env=env,stdout=(ROOT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True);own=identity(child.pid);write(ROOT/'PROCESS.json',own);print(json.dumps(own))
def supervise():
    p=frozen();begin=time.monotonic();child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'run'],stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT);own=identity(child.pid);write(ROOT/'WORKER_PROCESS.json',own)
    def interrupted(signum,frame):raise RuntimeError('Supervisor signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while child.poll() is None:
            try:rss=int(next(x.split()[1] for x in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if x.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            need(rss<=p['RSS_cap'] and time.monotonic()-begin<=p['wall_cap'] and tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D46 actual resource cap');time.sleep(.2)
        code=child.wait();write(ROOT/'EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin));need(code==0 and read(ROOT/'COMPLETED.json')['passed'],'Original fixed cache run completed')
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,true_worker_wait=True))
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (ROOT/'EXIT.json').exists():write(ROOT/'EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin,failure_reason=error))
        if not (ROOT/'SUPERVISOR_EXIT.json').exists():write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=False,exit_code=1,true_worker_wait=True))
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=error,automatic_retry=False));raise
def run():
    p=frozen();os.sched_setaffinity(0,p['CPUs']);need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','No visible GPU before NumPy import');own=identity();deadline=time.monotonic()+15
    while not (ROOT/'WORKER_PROCESS.json').exists():need(time.monotonic()<deadline,'Actual worker registration');time.sleep(.02)
    need(own==read(ROOT/'WORKER_PROCESS.json'),'Registered scientific worker');write(ROOT/'PREIMPORT.json',dict(**own,CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES='',protocol_sha256=sha(PROTOCOL)))
    try:
        import pub_01_s03_ss07_long_window_complement_run as m;m.run(p)
    except BaseException:write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');a=parser.parse_args();need(not a.resume,'Fresh-only reject resume before numeric imports');globals()[a.action]()
