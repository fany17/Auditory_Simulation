"""D40 independent complete cache scores and predeclared six expert first-block checks.

No production loader/predictor/scorer imports. The direct T class is extracted
from the already validated D29 replay; W traverses original author layers.
"""
import argparse
import ast
from collections import defaultdict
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
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_personal_c6_seen_transfer_20261203'
OUT=ROOT/'coordinator_audit_v01'
CORE=BASE/'s03_seen_ensemble_audit_core_20261203.py'
DIRECT=BASE/'s03_seen_ensemble_direct_reference_20261203.py'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
PROTOCOL='38446980cf8bd25f53087671d1b2ddef4d0681050fe973cb79775c097b136a49'
MASK=HOME/'s03_incremental_continuity_20261101/SPARR_TEST_MASK.json'
INV=BASE/'s03_personal_transformer_control_20261118/INPUTS.json'
NORM=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
ATOL=2e-12
RTOL=2e-11
NN_ATOL=1e-6
NN_RTOL=1e-5
SEEDS=(1024,2026,31415)

def check(ok,why):
    if not ok:raise AssertionError(why)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,obj):
    check(Path(path).is_relative_to(OUT),'Only independent audit receipts')
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def rows(name):
    with (ROOT/name).open(newline='') as f:return list(csv.DictReader(f))
def stamp(path):
    s=Path(path).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def who(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid)
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int((p/'stat').read_text().rsplit(')',1)[1].split()[19]))
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def prepare():
    check(sha(ROOT/'PROTOCOL_V01.json')==PROTOCOL,'Exact reviewed protocol')
    check(not (ROOT/'COMPLETED.json').exists(),'Freeze before new results')
    OUT.mkdir(exist_ok=False)
    write(OUT/'FROZEN.json',dict(protocol_sha256=PROTOCOL,sources={str(x):sha(x) for x in [Path(__file__),CORE,DIRECT]},
       atol=ATOL,rtol=RTOL,NN_atol=NN_ATOL,NN_rtol=NN_RTOL,NN_score_atol=1e-4,
       spot_record='sub-002_ses-shortstories01_task-listeningActive_run-05_eeg.bdf.gz',
       spot_start=0,spot_stop=3840,T_calls=3,T_windows=192,W_calls=3,W_input_samples=12660,
       CPU=[0,1,2,3],RSS_cap=4*1024**3,CUDA_cap=4*1024**3,wall_cap=120,
       prepared_before_new_results=True,optimizer_updates=0,scientific_arrays_read=0,NN=0))
    print(json.dumps(read(OUT/'FROZEN.json')))
def bindings():
    f=read(OUT/'FROZEN.json');check(sha(ROOT/'PROTOCOL_V01.json')==f['protocol_sha256']==PROTOCOL,'Frozen protocol')
    for path,digest in f['sources'].items():check(sha(path)==digest,'Exact audit source '+path)
    return read(ROOT/'PROTOCOL_V01.json'),f

def run():
    p,f=bindings();done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json')
    check(done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed'],'True complete original matrix')
    os.sched_setaffinity(0,f['CPU']);check(os.environ['CUDA_VISIBLE_DEVICES']==GPU,'Fixed audit GPU')
    write(OUT/'STARTED.json',dict(**who(),protocol_sha256=PROTOCOL,CPUs=sorted(os.sched_getaffinity(0))))
    import numpy as np
    begin=time.monotonic();cpu=time.process_time();core=module('d40_independent_matrix',CORE)
    checks=0;maximum=0.;blocks=[]
    def equal(a,b,label):
        nonlocal checks,maximum
        checks+=1
        if isinstance(b,float):
            a=float(a);check(math.isfinite(a) and math.isfinite(b),label+' finite');error=abs(a-b);maximum=max(maximum,error);check(error<=ATOL+RTOL*abs(b),label)
        elif isinstance(b,bool):check(a==b or a==str(b),label)
        elif isinstance(b,int):check(int(a)==b,label)
        else:check(a==b,label)
    def table(name,expected,keys):
        got=rows(name);check(len(got)==len(expected)==p['expected_tables'][name],name+' complete rows')
        ix={tuple(str(r[k]) for k in keys):r for r in got};check(len(ix)==len(got),name+' unique rows')
        for row in expected:
            key=tuple(str(row[k]) for k in keys);check(key in ix,name+' original key')
            for k,v in row.items():equal(ix[key][k],v,name+'/'+k)
    for path,h in p['sources'].items():check(sha(path)==h,'Original source/statistics/receipt '+path)
    for path,s in p['inputs'].items():check(stamp(path)==s,'Original approved input stamp')
    for path,s in p['weights'].items():check(stamp(path)==s['stamp'],'Previously byte-verified selected weight')
    original=read(MASK);inv=read(INV);rm={r['record']:r for r in original['record_masks']}
    records=[r for r in original['records'] if r['phase']=='test_seen' and r['subject'] in inv['subjects']]
    check(len(records)==48 and [r['record'] for r in records]==[r['record'] for r in p['rows']],'Original exact48 ordered cohort')
    check({r['record'] for r in records}.isdisjoint({r['record'] for phase in ['train','val'] for r in inv['phases'][phase]}),'Record disjoint TRAIN/VAL')
    manifests=read(ROOT/'CACHE_MANIFEST.json')['records'];mx={r['record']:r for r in manifests};check(len(mx)==len(manifests)==48,'Exact cache coverage')
    targets={};cache_bytes=0;expected_nn=dict(T_model_records=144,W_model_records=144,T_forward_calls=0,T_input_windows=0,T_retained_windows=0,W_forward_calls=0,W_input_sample_times=0,EEG_record_reads=48,target_record_reads=48,optimizer_updates=0)
    for row in records:
        n=row['common_samples'];count=(n-192)//96+1;offset=row['phase_offset'];m=mx[row['record']]
        check(m['columns']==list(core.RULES[:6])+['target'] and m['original_phase_offset']==offset and m['samples']==n,'Original coordinates and columns')
        expected_models=[v for v in p['models'] if v['subject']==row['subject']];check(m['models']==expected_models,'Cache original six checkpoints')
        for field in ['waves','valid']:
            path=Path(m[field+'_path']);check(path.parent==ROOT/'cache' and sha(path)==m[field+'_sha256'],'Exact new cache bytes');cache_bytes+=path.stat().st_size
        waves=np.load(m['waves_path'],mmap_mode='r',allow_pickle=False);valid=np.load(m['valid_path'],mmap_mode='r',allow_pickle=False)
        check(waves.shape==(n,7) and np.isfinite(waves).all(),'Complete finite cache')
        predicted_mask=np.zeros(n,bool);predicted_mask[1:(count-1)*96+191]=True
        check(np.array_equal(valid,predicted_mask),'Independent original positive Hann mask')
        targetpath=row['envelope_path']
        if targetpath not in targets:targets[targetpath]=np.load(targetpath,mmap_mode='r',allow_pickle=False).reshape(-1)
        check(np.array_equal(waves[:,6],np.asarray(targets[targetpath][:n],np.float64)),'All cached targets bound to original physical target')
        bs=[b for b in rm[row['record']]['blocks'] if b['eligible']]
        check(m['blocks']==[dict(b,stop=b['start']+3840) for b in bs],'Original mask/block identity')
        for b in bs:
            result=core.evaluate(waves,valid,b['start'],b['start']+3840,b['samples'])
            for rule,(rr,mm) in result.items():blocks.append(dict(rule=rule,subject=row['subject'],record=row['record'],story=row['story'],group=row['story'],source_family=row['source_family'],start=b['start'],stop=b['start']+3840,samples=b['samples'],r=rr,MSE=mm))
        for base in range(offset//64*64,offset+count,64):expected_nn['T_forward_calls']+=3;expected_nn['T_input_windows']+=3*min(64,36573-base)
        expected_nn['T_retained_windows']+=3*count
        for start in range(0,n,4096):expected_nn['W_forward_calls']+=3;expected_nn['W_input_sample_times']+=3*(min(n,start+4096+124)-max(0,start-124))
    check(len(targets)==5 and cache_bytes==137063487 and done['counters']==expected_nn==p['expected'],'Exact actual geometry and target budget')
    table('BLOCKS.csv',[{k:v for k,v in b.items() if k!='group'} for b in blocks],['rule','record','start'])
    ps,means,missing=core.aggregate(blocks);check(not missing and len(ps)==576,'All twelve rules and48 people')
    people=[];summaries=[];stories=[];pair_people=[];pairs=[]
    by_subject={r['subject']:r for r in records}
    for (rule,subject),(rr,mm,n) in ps.items():people.append(dict(rule=rule,subject=subject,story=by_subject[subject]['story'],source_family=by_subject[subject]['source_family'],blocks=n,r=rr,MSE=mm))
    for rule,(rr,mm) in means.items():summaries.append(dict(rule=rule,people=48,r=rr,MSE=mm))
    for story in sorted({r['story'] for r in records}):
        sub,sm,_=core.aggregate([b for b in blocks if b['story']==story]);num=len({s for r,s in sub})
        for rule,(rr,mm) in sm.items():stories.append(dict(rule=rule,story=story,people=num,r=rr,MSE=mm))
    for right in ['C_1024','C_2026','C_31415','T3','W3']:
        dr=[];dm=[]
        for subject in sorted(by_subject):
            r=ps['C6',subject][0]-ps[right,subject][0];m=ps['C6',subject][1]-ps[right,subject][1];dr.append(r);dm.append(m)
            pair_people.append(dict(left='C6',right=right,subject=subject,delta_r=r,delta_MSE=m))
        pairs.append(dict(left='C6',right=right,people=48,delta_r=math.fsum(dr)/48,delta_MSE=math.fsum(dm)/48,positive_r=sum(x>0 for x in dr),negative_r=sum(x<0 for x in dr),zero_r=sum(x==0 for x in dr)))
    for name,values,keys in [('PEOPLE.csv',people,['rule','subject']),('RULES.csv',summaries,['rule']),('STORIES.csv',stories,['rule','story']),('PAIR_PEOPLE.csv',pair_people,['left','right','subject']),('PAIR_SUMMARY.csv',pairs,['left','right'])]:table(name,values,keys)
    reference=[dict(reference='mean three C scores, NOT C6 waveform',r=math.fsum(means[r][0] for r in ['C_1024','C_2026','C_31415'])/3,MSE=math.fsum(means[r][1] for r in ['C_1024','C_2026','C_31415'])/3)]
    table('C_SCORE_MEAN_REFERENCE.csv',reference,['reference'])
    check(read(ROOT/'ACTUAL_INPUT_READS.json')==[dict(record=r['record'],EEG=r['eeg_path'],target=r['envelope_path']) for r in records],'Exact original payload access manifest')
    costs=read(ROOT/'INFERENCE_COSTS.json');check(len(costs)==288 and len({(r['record'],r['column']) for r in costs})==288,'Actual per-model cost rows')
    for key in ['T_forward_calls','T_input_windows','T_retained_windows','W_forward_calls','W_input_sample_times']:check(sum(r.get(key,0) for r in costs)==expected_nn[key],'Actual cost sum '+key)
    for actual in done['rules']:
        equal(actual['r'],means[actual['rule']][0],'COMPLETED r');equal(actual['MSE'],means[actual['rule']][1],'COMPLETED MSE')
    write(OUT/'CACHE_CHECK.json',dict(passed=True,checks=checks,max_abs=maximum,rows=7152,people_rows=576,all_seven_tables=True,original_target_files=5,cache_bytes=cache_bytes))
    # Predeclared first record, first physical block: exactly3 T B64 and3 W cores.
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(f['CUDA_cap']/torch.cuda.get_device_properties(0).total_memory)
    nodes=[v for v in ast.walk(ast.parse(DIRECT.read_text())) if isinstance(v,ast.ClassDef) and v.name=='Direct'];check(len(nodes)==1,'Original audited direct T class')
    ns=dict(torch=torch,F=F,math=math,require=check)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(DIRECT),'exec'),ns);Direct=ns['Direct']
    authorpath=next(x for x in p['sources'] if x.endswith('/EEGWaveRegressor.py'));author=module('d40_audit_original_wave',authorpath)
    row=next(r for r in records if r['record']==f['spot_record']);check(row==records[0] and row['phase_offset']==0,'Predeclared first record and original first phase offset')
    raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
    with np.load(NORM,allow_pickle=False) as z:mean,std=z['mean'].copy(),z['std'].copy()
    check(raw.shape[1]==64 and len(raw)>=6240 and mean.shape==std.shape==(64,),'Exact point-check EEG/norm')
    x=torch.from_numpy(np.ascontiguousarray(((np.asarray(raw[:6240],np.float32)-mean)/std).astype(np.float32))).cuda()
    spot=np.load(mx[row['record']]['waves_path'],mmap_mode='r',allow_pickle=False);spots=[]
    for j,seed in enumerate(SEEDS):
        models={m['column']:m for m in p['models'] if m['subject']==row['subject']}
        tm=models['T'+str(seed)];wm=models['W'+str(seed)]
        check(sha(tm['path'])==tm['sha256'] and sha(wm['path'])==wm['sha256'],'Actual six selected spot weight bytes')
        state=torch.load(tm['path'],map_location='cpu',weights_only=True)
        check((state['seed'],state['subject'],state['epoch'])==(seed,row['subject'],tm['original_selected_epoch']),'Exact T checkpoint identity')
        net=Direct(state['model']);idx=torch.as_tensor(np.arange(64)[:,None]*96+np.arange(192),device='cuda')
        with torch.no_grad():latent,head=net(x[idx])
        latent=latent.cpu().numpy().astype(np.float64);head=head.cpu().numpy().astype(np.float64)
        ref=Path(inv['references'][str(seed)]['coefficient']).parent;cal=read(ref/'P_FT_BASELINE.json')['calibration']
        with np.load(ref/'TRAIN_TRANSFORMS.npz',allow_pickle=False) as z:stats={k:z[k].copy() for k in z.files}
        with np.load(ref/'Ccap_lambda0.01_COEFFICIENTS.npz',allow_pickle=False) as z:coef,bias=z['coef'].copy(),z['bias'].copy()
        def norm(v,k):
            out=(v-stats[f'mean_{k}'])/stats[f'std_{k}'];out[:,stats[f'constant_{k}']]=0;return out
        base=cal['a']*head+cal['b'];zz=norm(latent.reshape(64,1536),0)
        features=np.concatenate((zz/math.sqrt(1536),norm(base,1)/math.sqrt(192),norm(zz**2,2)/math.sqrt(1536)),axis=1)
        native=base+features@coef+bias;native[:4]=base[:4]
        num=np.zeros(3840);den=np.zeros(3840);hann=np.hanning(192)
        for i in range(40):
            a=i*96;b=min(3840,a+192);num[a:b]+=native[i,:b-a]*hann[:b-a];den[a:b]+=hann[:b-a]
        tw=num[1:]/den[1:];del net,state
        wave=author.WaveNet_regressor(64,32,32,1,20,5,.65).cuda().eval();wave.load_state_dict(torch.load(wm['path'],map_location='cpu',weights_only=True),strict=True)
        with torch.no_grad():
            value=wave.init_conv(x[:4220].T.contiguous()[None]);value=wave.residual_layer(value);value=wave.final_conv[0](value);value=wave.final_conv[1](value);value=wave.final_conv[2](value)
        ww=value[0,0,1:3840].cpu().numpy().astype(np.float64)
        for column,pred in [(j,tw),(j+3,ww)]:
            expected=spot[1:3840,column];error=float(np.max(np.abs(pred-expected)))
            check(np.allclose(pred,expected,atol=NN_ATOL,rtol=NN_RTOL),'Predeclared NN waveform tolerance')
            yy=spot[1:3840,6];rr=float(np.corrcoef(pred,yy)[0,1]);mm=float(np.mean((pred-yy)**2))
            baseline=next(b for b in blocks if b['record']==row['record'] and b['start']==0 and b['rule']==core.RULES[column])
            check(abs(rr-baseline['r'])<=1e-4 and abs(mm-baseline['MSE'])<=1e-4,'Inherited point-check score tolerance')
            spots.append(dict(seed=seed,column=core.RULES[column],record=row['record'],samples=3839,max_waveform_difference=error,r_difference=abs(rr-baseline['r']),MSE_difference=abs(mm-baseline['MSE'])))
        del wave,value;torch.cuda.empty_cache()
    check(time.monotonic()-begin<=f['wall_cap'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=f['RSS_cap'] and torch.cuda.max_memory_reserved()<=f['CUDA_cap'],'Audit actual resource caps')
    bindings();write(OUT/'COMPLETED.json',dict(passed=True,protocol_sha256=PROTOCOL,checks=checks,max_abs=maximum,atol=ATOL,rtol=RTOL,results=summaries,
       blocks=7152,people=576,cache_arrays=96,original_target_files=5,EEG_records=1,NN_spots=spots,T_calls=3,T_windows=192,W_calls=3,W_input_samples=12660,
       full_EEG_NN_replay=False,optimizer_updates=0,new_calibration=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_reserved=torch.cuda.max_memory_reserved()))
    print(json.dumps(read(OUT/'COMPLETED.json')))

def launch():
    bindings();check(not (OUT/'PROCESS.json').exists(),'Unique independent audit')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    check(not any(s.startswith(GPU) for s in clients.splitlines()),'Audit GPU idle')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,__file__,'supervise'],env=env,stdout=(OUT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    write(OUT/'PROCESS.json',who(child.pid));print(json.dumps(read(OUT/'PROCESS.json')))
def supervise():
    os.sched_setaffinity(0,[0,1,2,3]);child=subprocess.Popen([str(PYTHON),'-B',__file__,'run'],stdout=(OUT/'worker.log').open('xb'),stderr=subprocess.STDOUT);identity=who(child.pid);write(OUT/'WORKER_PROCESS.json',identity);begin=time.monotonic()
    def stop(sig,frame):raise RuntimeError('Audit supervisor signal '+str(sig))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            check(time.monotonic()-begin<120,'Audit120s bound')
            try:rss=int(next(x.split()[1] for x in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if x.startswith('VmRSS:')))*1024;check(rss<4*1024**3,'Audit4GiB bound')
            except (FileNotFoundError,StopIteration):pass
            time.sleep(.2)
        code=child.wait();write(OUT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin));check(code==0,'Audit real exit0')
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (OUT/'EXIT.json').exists():write(OUT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        write(OUT/'FAILURE.json',dict(error=error));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','run']);a=parser.parse_args();globals()[a.action]()
