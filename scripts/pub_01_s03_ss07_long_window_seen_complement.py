"""D47 fresh-only admission; 48 EEG plus old D40 physical caches, no target files."""
import argparse,csv,hashlib,json,os,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_long_window_seen_complement_20261204';D40=BASE/'s03_personal_c6_seen_transfer_20261203';D45=BASE/'s03_personal_long_window_20261204';D44=BASE/'s03_long_window_joint_acoustics_20261203';D46=BASE/'s03_long_window_complement_20261204'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python';PROTOCOL=ROOT/'PROTOCOL_V02.json';GIB=1024**3
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9';SEEDS=[1024,2026,31415]
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9'];PAIRS=[(a,b) for a in RULES[4:] for b in RULES[:4]]+[('ETW9','ET6'),('ETW9','EW6')]
NAMES=['pub_01_s03_ss07_long_window_seen_complement'+s+'.py' for s in ['','_run','_synthetic']]
sys.path.extend([str(D44/'input_v01'),str(D46/'input_v01')])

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
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D47 root writable')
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
def guard():need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*GIB and tree_bytes()<=256*1024**2 and shutil.disk_usage(ROOT).free>=64*GIB,'D47 RSS/root/SATA cap')

def synthetic():
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    import pub_01_s03_ss07_long_window_seen_complement_synthetic as s
    write(ROOT/'SYNTHETIC_V01.json',s.run())

def prepare():
    need(sha(D40/'PROTOCOL_V01.json')=='38446980cf8bd25f53087671d1b2ddef4d0681050fe973cb79775c097b136a49','Fixed original D40 support')
    need(sha(D45/'PROTOCOL_V01.json')=='606b72197c99d1b38b322948a5cc6dfd358d982ac154fc48de00f7bb2aaf4e0d','Fixed original personal E source')
    p40=read(D40/'PROTOCOL_V01.json');p45=read(D45/'PROTOCOL_V01.json');old=read(D40/'CACHE_MANIFEST.json')
    for root in [D40,D45]:need(read(root/'COMPLETED.json')['passed'] and read(root/'EXIT.json')['exit_code']==0,'Completed original upstream')
    columns=['T1024','T2026','T31415','W1024','W2026','W31415','target'];need(old['columns']==columns and p40['columns']==columns,'Original physical columns')
    need([r['record'] for r in old['records']]==[r['record'] for r in p40['rows']],'Original D40 actual record order')
    refs={}
    for b in rows(D40/'BLOCKS.csv'):
        if b['rule'] in ['T3','W3','C6']:
            k=(b['record'],int(b['start']),b['rule']);need(k not in refs,'Unique original control block')
            refs[k]=dict(subject=b['subject'],samples=int(b['samples']),r=float(b['r']),MSE=float(b['MSE']))
    need(len(refs)==1788,'All three complete controls')
    assets={};inputs={};records=[];models=[];sources={str(Path(__file__).parent/n):sha(Path(__file__).parent/n) for n in NAMES}
    def asset(path,expected):
        need(sha(path)==expected,'Actual inherited byte identity once '+str(path));v=dict(path=str(path),sha256=expected,stamp=stamp(path));assets[str(path)]=v;return v
    norms=[asset(x['path'],x['sha256']) for x in p45['norms']]
    affines={str(seed):asset(p45['inherit'][str(seed)]['affine']['path'],p45['inherit'][str(seed)]['affine']['sha256']) for seed in SEEDS}
    for index,(r,c) in enumerate(zip(p40['rows'],old['records'])):
        need(r['subject']==c['subject'] and r['record']==c['record'] and r['common_samples']==c['samples'] and r['story']==c['story'] and c['columns']==columns,'Identical record/person/commonN and cache columns')
        ep=r['eeg_path'];need(stamp(ep)==p40['inputs'][ep] and c['input_stamps']['eeg_path']==p40['inputs'][ep],'Original EEG trusted stamp without target reads');inputs[ep]=p40['inputs'][ep]
        bks=[]
        for b in r['blocks']:
            need(b['eligible'],'No new exclusions');rr={rule:refs[r['record'],b['start'],rule] for rule in ['T3','W3','C6']}
            need(all(v['subject']==r['subject'] and v['samples']==b['samples'] for v in rr.values()),'Exact old score support')
            bks.append(dict(start=b['start'],stop=b['stop'],samples=b['samples'],reference=rr))
        n=r['common_samples'];windows=(n+1919)//1920
        records.append(dict(subject=r['subject'],record=r['record'],story=r['story'],source_family=r['source_family'],n=n,eeg_path=ep,E3_key=f'p{index:03}',
            original_phase_offset=r['phase_offset'],waves=asset(c['waves_path'],c['waves_sha256']),valid=asset(c['valid_path'],c['valid_sha256']),blocks=bks,
            budget=dict(windows=windows,calls=(windows+7)//8,input_points=windows*1920,tail_inputs=int(n%1920!=0))))
        for seed in SEEDS:
            f=D45/'fits'/f'{seed}_{r["subject"]}';v=read(f/'COMPLETED.json');ex=read(f/'EXIT.json')
            need(v['passed'] and v['seed']==seed and v['subject']==r['subject'] and v['protocol_sha256']==sha(D45/'PROTOCOL_V01.json'),'Exact selected personal E identity')
            need(ex['exit_code']==0 and ex['true_Popen_wait'] and all(ex[k]==v['process'][k] for k in ['PID','UID','startticks']),'Actual original individual completion/exit')
            models.append(dict(seed=seed,subject=r['subject'],record=r['record'],selected_epoch=v['selected_epoch'],selected_updates=v['selected_updates'],weight=asset(f/'SELECTED.pt',v['selected_sha256']),affine=affines[str(seed)]))
            for name in ['COMPLETED.json','EXIT.json']:sources[str(f/name)]=sha(f/name)
    need(len(inputs)==48 and len(models)==144 and len({r['subject'] for r in records})==48 and set(p45['subjects'])-{r['subject'] for r in records}=={'sub-001'},'Same48, no substitute person')
    geometry=dict(records=48,common_samples=sum(r['n'] for r in records),blocks=sum(len(r['blocks']) for r in records),points=sum(b['samples'] for r in records for b in r['blocks']),
        model_records=144,windows=sum(r['budget']['windows'] for r in records)*3,calls=sum(r['budget']['calls'] for r in records)*3,input_points=sum(r['budget']['input_points'] for r in records)*3,tail_inputs=sum(r['budget']['tail_inputs'] for r in records)*3,E3_payload_bytes=sum(r['n'] for r in records)*8)
    need(geometry==dict(records=48,common_samples=2404407,blocks=596,points=2288592,model_records=144,windows=3825,calls=561,input_points=7344000,tail_inputs=144,E3_payload_bytes=19235256),'Exact independent geometry')
    cacheassets=[a for a in assets.values() if a['path'].endswith(('_waves.npy','_valid.npy'))];need(len(cacheassets)==96 and sum(a['stamp']['bytes'] for a in cacheassets)==137063487,'Original96 containers byte budget')
    for name in ['model','data','joint']:
        path=D44/'input_v01'/f'pub_01_s03_ss07_long_window_{name}.py';need(sha(path)==p45['source_and_small_assets'][str(path)],'Actual inherited import source');sources[str(path)]=sha(path)
    p46=read(D46/'PROTOCOL_V01.json')
    for name in ['','_run','_synthetic']:
        path=D46/'input_v01'/f'pub_01_s03_ss07_long_window_complement{name}.py';need(sha(path)==p46['sources'][str(path)],'Original formula/macro math source');sources[str(path)]=sha(path)
    small=[D40/n for n in ['PROTOCOL_V01.json','COMPLETED.json','EXIT.json','CACHE_MANIFEST.json','BLOCKS.csv','INFERENCE_COSTS.json']]+[D45/n for n in ['PROTOCOL_V01.json','COMPLETED.json','EXIT.json']]+[D46/'PROTOCOL_V01.json',ROOT/'COORDINATOR_DECISION.md',ROOT/'COORDINATOR_GEOMETRY.json',ROOT/'SYNTHETIC_V01.json',ROOT/'SYNTHETIC_EXIT.json',ROOT/'IDENTITY_CORRECTION_V02.json']
    for path in small:sources[str(path)]=sha(path)
    p=dict(task='PUB-01-S03_SS07',run='D47',patient_data='FORBIDDEN',sources=sources,assets=assets,inputs=inputs,norms=norms,affines=affines,models=models,columns=columns,records=records,geometry=geometry,rules=RULES,pairs=PAIRS,
        members=dict(T3=3,W3=3,E3=3,C6=6,ET6=6,EW6=6,ETW9=9),score_absolute_tolerance=1e-12,old_bridge_rows=1788,bridge_must_precede_weight_loading=True,
        expected_rows={'BLOCKS.csv':4172,'PEOPLE.csv':336,'RULES.csv':7,'STORIES.csv':35,'PAIR_PEOPLE.csv':672,'PAIR_SUMMARY.csv':14,'PAIR_STORIES.csv':70,'BRIDGE_CHECKS.csv':1788},
        CPUs=[0,1,2,3],GPU=GPU,RSS_cap=4*GIB,CUDA_cap=4*GIB,wall_cap=1200,root_cap=256*1024**2,SATA_reserve=64*GIB,
        model_parameters=628131,new_T_W_NN=0,new_fits=0,new_calibration=0,weight_search=False,other21_seen_payloads_allowed=False,
        formula='Exact D46 seven formulas; E physical once: (normalized_fused*TRAIN_std+TRAIN_mean)*original_a+original_b, then mean3',
        read_boundary='Only48 original EEG +96 old D40 waves/valid +144 selected E +2 original norms/3affines; target only cache seventh column. No raw target/audio/Mel/TRAIN/CAL/VAL/other21/heldout/external',
        deployment='Original1920 nonoverlap full tiles plus genuine last input suffix, record B8; FP32/eval/no_grad/noTF32/noAMP',
        support='POST-HOC INTERNAL EXPLORATORY old exposed test_seen; same48 people, not new independent blind test',fresh_only=True)
    write(PROTOCOL,p);write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(PROTOCOL)));print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),sources=len(sources),assets=len(assets),geometry=geometry)))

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
            need(rss<=p['RSS_cap'] and time.monotonic()-begin<=p['wall_cap'] and tree_bytes()<=p['root_cap'] and shutil.disk_usage(ROOT).free>=p['SATA_reserve'],'D47 actual resource cap');time.sleep(.2)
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
        import pub_01_s03_ss07_long_window_seen_complement_run as m;m.run(p)
    except BaseException:write(ROOT/'FAILURE.json',dict(error=traceback.format_exc(),automatic_retry=False));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['synthetic','prepare','launch','supervise','run']);parser.add_argument('--resume',action='store_true');a=parser.parse_args();need(not a.resume,'Fresh-only refusal before arrays');globals()[a.action]()
