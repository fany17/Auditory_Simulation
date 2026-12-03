"""D48 frozen two-support shared-E admission; only old processed EEG and physical caches."""
import argparse,csv,hashlib,json,os,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_shared_long_window_complement_20261204';D41=BASE/'s03_shared_c6_external_20261203';D42=BASE/'s03_shared_c6_heldout_20261203';D47=BASE/'s03_long_window_seen_complement_20261204';D45=BASE/'s03_personal_long_window_20261204';D44=BASE/'s03_long_window_joint_acoustics_20261203';D46=BASE/'s03_long_window_complement_20261204'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python';PROTOCOL=ROOT/'PROTOCOL_V01.json';GIB=1024**3
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9';SEEDS=[1024,2026,31415]
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9'];PAIRS=[(a,b) for a in RULES[4:] for b in RULES[:4]]+[('ETW9','ET6'),('ETW9','EW6')]
NAMES=['pub_01_s03_ss07_shared_long_window_complement'+s+'.py' for s in ['','_run','_synthetic']]
sys.path.extend([str(D44/'input_v01'),str(D46/'input_v01'),str(D47/'input_v02')])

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
def write(p,x,live=False):
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D48 root writable')
    temp=p.with_name(p.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing') if live else p
    with temp.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:temp.replace(p)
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
def guard():need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*GIB and tree_bytes()<=512*1024**2 and shutil.disk_usage(ROOT).free>=64*GIB,'D48 RSS/root/SATA cap')

def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    import pub_01_s03_ss07_shared_long_window_complement_synthetic as s
    write(ROOT/'SYNTHETIC_V01.json',s.run())

def prepare():
    expected={'EXTERNAL':dict(root=D41,protocol='8ee7700fc24ef4781f024017b8189af1a804c59dac897f62063fd3aeda1cb035',records=380,people=19,groups=20,blocks=988,points=3793445,model_records=1140,windows=7524,calls=1140,input_points=14446080,tail_inputs=1140,E3_payload_bytes=35308536),
        'HELDOUT':dict(root=D42,protocol='1ce42d209ec375b54df652b4a8a3827a0d6d4ccdb646fd4fbde94f158971189f',records=75,people=13,groups=9,blocks=1172,points=4500405,model_records=225,windows=7386,calls=972,input_points=14181120,tail_inputs=225,E3_payload_bytes=37042856)}
    p45=read(D45/'PROTOCOL_V01.json');need(sha(D45/'PROTOCOL_V01.json')=='606b72197c99d1b38b322948a5cc6dfd358d982ac154fc48de00f7bb2aaf4e0d','Original trustworthy shared E/norm provenance')
    sources={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES};assets={};inputs={};supports={};models=[]
    def asset(path,expected):
        if str(path) in assets:need(assets[str(path)]['sha256']==expected,'Unique asset identity');return assets[str(path)]
        need(sha(path)==expected,'Actual old asset SHA once '+str(path));v=dict(path=str(path),sha256=expected,stamp=stamp(path));assets[str(path)]=v;return v
    norms=[asset(x['path'],x['sha256']) for x in p45['norms']]
    for seed in SEEDS:
        old=p45['inherit'][str(seed)];f=Path(old['initial']['path']).parent;c=read(f/'COMPLETED.json')
        need(c['passed'] and c['role']=='L_E' and c['seed']==seed and c['selected_epoch']==old['original_epoch'] and c['selected_sha256']==old['initial']['sha256'],'Original complete shared E selection')
        models.append(dict(seed=seed,selected_epoch=old['original_epoch'],weight=asset(old['initial']['path'],old['initial']['sha256']),affine=asset(old['affine']['path'],old['affine']['sha256'])))
        for name in ['COMPLETED.json','EXIT.json','CALIBRATION_STATUS.json']:sources[str(f/name)]=sha(f/name)
    columns=['T1024','T2026','T31415','W1024','W2026','W31415','target']
    for support,e in expected.items():
        root=e['root'];need(sha(root/'PROTOCOL_V02.json')==e['protocol'],'Exact old support protocol');old=read(root/'PROTOCOL_V02.json');cache=read(root/'CACHE_MANIFEST.json')
        need(read(root/'COMPLETED.json')['passed'] and read(root/'EXIT.json')['true_Popen_wait'] and read(root/'EXIT.json')['exit_code']==0,'Original completed T/W cache source')
        need(cache['columns']==old['columns']==columns and old['sources'][norms[0]['path']]==norms[0]['sha256'],'Old physical columns and identical TRAIN normalization')
        need([r['record'] for r in old['rows']]==[r['record'] for r in cache['records']],'Stable original ordered support records')
        refs={}
        for x in rows(root/'BLOCKS.csv'):
            if x['rule'] in ['T3','W3','C6']:
                key=(x['record'],int(x['start']),x['rule']);need(key not in refs,'Unique original score reference')
                refs[key]=dict(subject=x['subject'],samples=int(x['samples']),r=float(x['r']),MSE=float(x['MSE']))
        records=[]
        for index,(r,c) in enumerate(zip(old['rows'],cache['records'])):
            need(r['record']==c['record'] and r['subject']==c['subject'] and r['length']==c['samples'] and r['run']==c['clip'] and c['columns']==columns,'Record/person/group/common length identity')
            ep=r['EEG_path'];need(stamp(ep)==old['inputs'][ep] and c['input_stamps']['EEG_path']==old['inputs'][ep],'Original trusted processed EEG unchanged, no new target hash');inputs[ep]=old['inputs'][ep]
            bks=[]
            for b in c['blocks']:
                if not b['eligible']:continue
                rr={rule:refs[r['record'],b['start'],rule] for rule in ['T3','W3','C6']};need(all(x['subject']==r['subject'] and x['samples']==b['covered'] for x in rr.values()),'Exact prior positive mask support')
                bks.append(dict(start=b['start'],stop=b['stop'],samples=b['covered'],reference=rr))
            n=r['length'];win=(n+1919)//1920;need(n>=1920,'Genuine complete30s source input')
            records.append(dict(subject=r['subject'],record=r['record'],group=r['run'],source_family=r.get('source_family','single_narration_external'),n=n,eeg_path=ep,E3_key=f'p{index:03}',
                waves=asset(c['waves_path'],c['waves_sha256']),valid=asset(c['valid_path'],c['valid_sha256']),blocks=bks,budget=dict(windows=win,calls=(win+7)//8,input_points=win*1920,tail_inputs=int(n%1920!=0))))
        geometry=dict(records=len(records),people=len({r['subject'] for r in records}),groups=len({r['group'] for r in records}),blocks=sum(len(r['blocks']) for r in records),points=sum(b['samples'] for r in records for b in r['blocks']),model_records=len(records)*3,
            windows=sum(r['budget']['windows'] for r in records)*3,calls=sum(r['budget']['calls'] for r in records)*3,input_points=sum(r['budget']['input_points'] for r in records)*3,tail_inputs=sum(r['budget']['tail_inputs'] for r in records)*3,E3_payload_bytes=sum(r['n'] for r in records)*8)
        need(geometry=={k:v for k,v in e.items() if k not in ['root','protocol']},'Exact independent support geometry '+support);need(len(refs)==geometry['blocks']*3,'Complete original bridge references')
        supports[support]=dict(records=records,geometry=geometry,old_protocol_sha256=e['protocol'],old_root=str(root),input_adaptation='reuse old already-gained64xN FP32; no new gain/mapping/filter' if support=='EXTERNAL' else 'original common crop/raw FP32 then fixed norm; no external gain')
        for n in ['PROTOCOL_V02.json','CACHE_MANIFEST.json','COMPLETED.json','EXIT.json','BLOCKS.csv','INFERENCE_COSTS.json']:sources[str(root/n)]=sha(root/n)
    need(len(inputs)==455,'Only original455 EEG, no original targets');cached=[a for a in assets.values() if a['path'].endswith(('_waves.npy','_valid.npy'))]
    need(len(cached)==910 and sum(a['stamp']['bytes'] for a in cached)==515620148 and len(assets)==918,'910 old cache+3weights+3affine+2norm')
    p47=read(D47/'PROTOCOL_V02.json');p46=read(D46/'PROTOCOL_V01.json')
    for name in ['model','data','joint']:
        path=D44/'input_v01'/f'pub_01_s03_ss07_long_window_{name}.py';need(sha(path)==p45['source_and_small_assets'][str(path)],'Actual fixed D44 dependency');sources[str(path)]=sha(path)
    for base,proto,folder,prefix in [(D47,p47,'input_v02','long_window_seen_complement'),(D46,p46,'input_v01','long_window_complement')]:
        for suffix in ['','_run']:
            path=base/folder/f'pub_01_s03_ss07_{prefix}{suffix}.py';need(sha(path)==proto['sources'][str(path)],'Actual reused pure conversion/scoring source');sources[str(path)]=sha(path)
    for path in [D45/'PROTOCOL_V01.json',D44/'COMPLETED.json',D44/'EXIT.json',D47/'PROTOCOL_V02.json',D46/'PROTOCOL_V01.json',ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'SYNTHETIC_V01.json',ROOT/'SYNTHETIC_EXIT.json']:sources[str(path)]=sha(path)
    p=dict(task='PUB-01-S03_SS07',run='D48',patient_data='FORBIDDEN',sources=sources,assets=assets,inputs=inputs,norms=norms,models=models,columns=columns,supports=supports,rules=RULES,pairs=PAIRS,
        members=dict(T3=3,W3=3,E3=3,C6=6,ET6=6,EW6=6,ETW9=9),score_absolute_tolerance=1e-12,old_bridge_rows=6480,bridge_must_precede_all_E_weights_and_EEG=True,
        expected_rows={'BLOCKS.csv':15120,'PEOPLE.csv':224,'RULES.csv':14,'STORIES.csv':203,'PAIR_PEOPLE.csv':448,'PAIR_SUMMARY.csv':28,'PAIR_STORIES.csv':406,'BRIDGE_CHECKS.csv':6480},
        E_budget=dict(model_records=1365,windows=14910,calls=2112,input_points=28627200,tail_inputs=1365,payload_bytes=72351392),
        CPUs=[0,1,2,3],GPU=GPU,RSS_cap=8*GIB,CUDA_cap=4*GIB,wall_cap=1200,root_cap=512*1024**2,SATA_reserve=64*GIB,model_parameters=628131,new_T_W_NN=0,new_fits=0,new_calibration=0,weight_search=False,
        input_boundary='Only455 old processed EEG +910 old physical cache containers+3shared E/3original TRAIN affine/2norm; no original targets/audio/Mel/TRAIN/CAL/VAL/seen',
        score='Each support separately: original eligible blocks -> perperson mean -> equalperson macro; group subset also perperson first; never pool supports',
        formula='Exact seven frozen D46 formulas; inverse fixed TRAIN target norm then perseed positive original a,b once, physical mean3',
        support='POST-HOC EXPLORATORY PREVIOUSLY EXPOSED; two shared systems, NOT personal E confirmation',fresh_only=True)
    write(PROTOCOL,p);write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(PROTOCOL)));print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(sources),assets=len(assets),EEG_stamps=len(inputs),geometry={k:v['geometry'] for k,v in supports.items()})))

def frozen():
    p=read(PROTOCOL);need(sha(PROTOCOL)==read(ROOT/'FROZEN.json')['protocol_sha256'],'Frozen actual protocol')
    for path,h in p['sources'].items():need(sha(path)==h,'Actual source/small evidence '+path)
    for path,a in p['assets'].items():need(stamp(path)==a['stamp'],'Once-hashed old asset unchanged '+path)
    for path,s in p['inputs'].items():need(stamp(path)==s,'Original48 EEG unchanged '+path)
    return p
def gpu_admission(p):
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=10)
    need(not any(line.split(',')[0].strip()==p['GPU'] for line in output.splitlines()),'Specified GPU has no existing compute client')
    out=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    free={a.strip():int(b.strip())*1024**2 for a,b in (line.split(',') for line in out.splitlines())};need(free[p['GPU']]>=p['CUDA_cap'],'Full GPU allocation available')
def launch():
    p=frozen();v=read(ROOT/'EXECUTION_REVIEW.json');need(v['passed'] and v['protocol_sha256']==sha(PROTOCOL),'Actual execution review')
    need(not (ROOT/'PROCESS.json').exists() and shutil.disk_usage(ROOT).free>=p['SATA_reserve']+p['root_cap'],'Unique fresh launch and retained space');gpu_admission(p)
    env=os.environ|dict(CUDA_VISIBLE_DEVICES=p['GPU'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],env=env,stdout=(ROOT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True);own=identity(child.pid);write(ROOT/'PROCESS.json',own);print(json.dumps(own))
def supervise():
    p=frozen();begin=time.monotonic();child=subprocess.Popen([str(PYTHON),str(Path(__file__)),'run'],stdout=(ROOT/'worker.log').open('xb'),stderr=subprocess.STDOUT);own=identity(child.pid);write(ROOT/'WORKER_PROCESS.json',own)
    def interrupted(signum,frame):raise RuntimeError('Supervisor signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        while child.poll() is None:
            try:rss=int(next(x.split()[1] for x in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if x.startswith('VmRSS:')))*1024
            except (FileNotFoundError,StopIteration):child.poll();continue
            need(rss<=p['RSS_cap'] and time.monotonic()-begin<=p['wall_cap'] and tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D48 actual resource cap');time.sleep(.2)
        code=child.wait();write(ROOT/'EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin));need(code==0 and read(ROOT/'COMPLETED.json')['passed'],'Full formal run completed')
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
    p=frozen();os.sched_setaffinity(0,p['CPUs']);need(os.environ.get('CUDA_VISIBLE_DEVICES')==p['GPU'],'Exact GPU before scientific import');own=identity();deadline=time.monotonic()+15
    while not (ROOT/'WORKER_PROCESS.json').exists():need(time.monotonic()<deadline,'Actual worker registration');time.sleep(.02)
    need(own==read(ROOT/'WORKER_PROCESS.json'),'Registered scientific worker');write(ROOT/'PREIMPORT.json',dict(**own,CPUs=sorted(os.sched_getaffinity(0)),GPU=p['GPU'],protocol_sha256=sha(PROTOCOL)))
    try:
        import pub_01_s03_ss07_shared_long_window_complement_run as m;m.run(p)
    except BaseException:write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');a=parser.parse_args();need(not a.resume,'Fresh-only refusal before arrays');globals()[a.action]()
