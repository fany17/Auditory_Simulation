"""D41 independent whole-cache scores, original T bridge and finite W EEG check."""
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
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_shared_c6_external_20261203'
EXT=HOME/'s03_openneuro_confirmation_20261102'
OUT=ROOT/'coordinator_audit_v01'
CORE=BASE/'s03_seen_ensemble_audit_core_20261203.py'
PHYSICAL=BASE/'s03_shared_external_audit_core_20261203.py'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
NORM=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
OLD_PROTOCOL='5cb28c2cd219c25fc36ed5ea91d92572a9c6b61b0a3ae864a0f1fa5180cc76c5'
ATOL,RTOL=2e-12,2e-11
SEEDS=(1024,2026,31415)

def check(ok,label):
    if not ok:raise AssertionError(label)
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def stamp(path):
    s=Path(path).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def write(path,obj):
    check(Path(path).is_relative_to(OUT),'Only audit receipts')
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def rows(name):
    with (ROOT/name).open(newline='') as f:return list(csv.DictReader(f))
def who(pid=None):
    pid=os.getpid() if pid is None else pid;p=Path('/proc')/str(pid)
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int((p/'stat').read_text().rsplit(')',1)[1].split()[19]))
def prepare():
    p=read(ROOT/'PROTOCOL_V02.json');h=sha(ROOT/'PROTOCOL_V02.json')
    check(h==read(ROOT/'FROZEN_V02.json')['protocol_sha256'] and not (ROOT/'PROCESS.json').exists(),'Original frozen protocol before launch')
    check(sha(EXT/'EVALUATION_PROTOCOL.json')==OLD_PROTOCOL and p['rows']==read(EXT/'EVALUATION_PROTOCOL.json')['rows'],'Exact unchanged external support')
    OUT.mkdir(exist_ok=False)
    write(OUT/'FROZEN.json',dict(protocol_sha256=h,sources={str(x):sha(x) for x in [Path(__file__),CORE,PHYSICAL]},
         atol=ATOL,rtol=RTOL,W_NN_atol=1e-6,W_NN_rtol=1e-5,old_T_score_gate=1e-12,
         spot_record='sub-001_task-listening_run-01_eeg',spot_start=0,spot_stop=3840,
         expected_T_NN=0,expected_T_readout_native_windows=120,expected_W_NN_calls=3,expected_W_input_samples=12660,
         RSS_cap=4*1024**3,CUDA_cap=4*1024**3,wall_cap=120,prepared_before_new_results=True,scientific_arrays_decoded=0,NN=0,fits=0))
    print(json.dumps(read(OUT/'FROZEN.json')))
def bindings():
    f=read(OUT/'FROZEN.json');check(sha(ROOT/'PROTOCOL_V02.json')==f['protocol_sha256'],'Frozen scientific matrix')
    for path,h in f['sources'].items():check(sha(path)==h,'Frozen independent source')
    return read(ROOT/'PROTOCOL_V02.json'),f

def run():
    p,f=bindings();done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json')
    check(done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed'],'Original actual complete matrix')
    check(os.environ['CUDA_VISIBLE_DEVICES']==GPU and sorted(os.sched_getaffinity(0))==[0,1,2,3],'Fixed GPU and four cores')
    write(OUT/'STARTED.json',dict(**who(),protocol_sha256=f['protocol_sha256']))
    import numpy as np
    begin=time.monotonic();cpu=time.process_time();core=module('independent_fixed_matrix',CORE);physical=module('independent_cached_readout',PHYSICAL)
    checks=0;maximum=0.
    def equal(a,b,label):
        nonlocal checks,maximum
        checks+=1
        if isinstance(b,float):
            a=float(a);check(math.isfinite(a) and math.isfinite(b),label+' finite');err=abs(a-b);maximum=max(maximum,err);check(err<=ATOL+RTOL*abs(b),label)
        elif isinstance(b,int):check(int(a)==b,label)
        else:check(a==b,label)
    def table(name,expected,keys):
        got=rows(name);check(len(got)==len(expected)==p['expected_tables'][name],name+' complete support')
        idx={tuple(str(r[k]) for k in keys):r for r in got};check(len(idx)==len(got),name+' no duplicate')
        for r in expected:
            key=tuple(str(r[k]) for k in keys);check(key in idx,name+' exact key')
            for k,v in r.items():equal(idx[key][k],v,name+'/'+k)
    for path,h in p['sources'].items():check(sha(path)==h,'Original source/readout/receipt '+path)
    for path,s in p['inputs'].items():check(stamp(path)==s,'Original processed payload stamp')
    for path,s in p['weights'].items():check(stamp(path)==s['stamp'],'Previously byte-verified shared W weight')
    old=read(EXT/'EVALUATION_PROTOCOL.json');check(sha(EXT/'EVALUATION_PROTOCOL.json')==OLD_PROTOCOL and p['rows']==old['rows'],'Complete original cohort')
    records=old['rows'];man=read(ROOT/'CACHE_MANIFEST.json')['records'];mx={m['record']:m for m in man}
    check(len(mx)==len(man)==380 and set(mx)=={r['record'] for r in records},'All380 unchanged records')
    refs={}
    for seed in SEEDS:
        r=read(EXT/f'evaluation_seed{seed}/Ccap_METRICS.json');check(r['passed'] and len(r['records'])==380,'Original complete Ccap')
        refs.update({(seed,v['record'],b['start']):b for v in r['records'] for b in v['blocks']})
    blocks=[];bridges=[];targets={};cache_bytes=0;expected=dict(T_native_windows_reconstructed=0,T_readout_model_records=1140,T_NN_calls=0,T_bridge_blocks=2964,W_model_records=1140,W_forward_calls=0,W_input_sample_times=0,EEG_record_reads=380,target_unique_file_reads=20,target_record_views=380,optimizer_updates=0)
    for row in records:
        n=row['length'];m=mx[row['record']]
        check(m['columns']==list(core.RULES[:6])+['target'] and m['samples']==n and m['original_offset']==row['offset'],'Original cache columns/time')
        check(m['T_cache_sources']==p['caches'] and m['W_models']==p['W'] and m['blocks']==row['blocks'],'Exact fixed models/mask')
        for field in ['waves','valid']:
            path=Path(m[field+'_path']);check(path.parent==ROOT/'cache' and sha(path)==m[field+'_sha256'],'Actual full cache byte binding');cache_bytes+=path.stat().st_size
        waves=np.load(m['waves_path'],mmap_mode='r',allow_pickle=False);valid=np.load(m['valid_path'],mmap_mode='r',allow_pickle=False)
        check(waves.shape==(n,7) and np.isfinite(waves).all(),'Complete finite physical columns')
        mask=np.zeros(n,bool);mask[1:(row['windows']-1)*96+191]=True
        check(np.array_equal(valid,mask) and int(mask.sum())==row['covered'],'Independent Hann support')
        path=row['target_path']
        if path not in targets:
            check(sha(path)==row['target_sha256'],'Original target file exact bytes');targets[path]=np.load(path,mmap_mode='r',allow_pickle=False).reshape(-1)
        check(np.array_equal(waves[:,6],np.asarray(targets[path][:n],np.float64)),'Every cached target same original values')
        for b in row['blocks']:
            if not b['eligible']:continue
            result=core.evaluate(waves,valid,b['start'],b['stop'],b['covered'])
            for rule,(rr,mm) in result.items():
                blocks.append(dict(rule=rule,subject=row['subject'],record=row['record'],clip=row['run'],group=row['run'],start=b['start'],stop=b['stop'],samples=b['covered'],r=rr,MSE=mm))
                if rule in core.RULES[:3]:
                    seed=int(rule[1:]);ref=refs[seed,row['record'],b['start']];check(ref['covered']==b['covered'] and ref['stop']==b['stop'],'Original T span identity')
                    dr,dm=abs(rr-ref['r']),abs(mm-ref['MSE']);check(max(dr,dm)<=1e-12,'Frozen old T score bridge')
                    bridges.append(dict(seed=seed,subject=row['subject'],record=row['record'],start=b['start'],samples=b['covered'],r=rr,MSE=mm,original_r=ref['r'],original_MSE=ref['MSE'],r_abs_error=dr,MSE_abs_error=dm))
        expected['T_native_windows_reconstructed']+=row['windows']*3
        for a in range(0,n,4096):expected['W_forward_calls']+=3;expected['W_input_sample_times']+=3*(min(n,a+4096+124)-max(0,a-124))
    check(len(targets)==20 and cache_bytes==251670599 and expected==p['expected']==done['counters'],'Exact full inference budget')
    table('BLOCKS.csv',[{k:v for k,v in b.items() if k!='group'} for b in blocks],['rule','record','start']);table('ORIGINAL_T_CHECKS.csv',bridges,['seed','record','start'])
    tb=read(ROOT/'T_BRIDGE.json');check(tb['passed'] and tb['blocks']==2964 and tb['T_NN_calls']==tb['W_NN_calls']==0 and tb['all_T_before_any_W_forward'],'Complete T gate before W')
    ps,means,missing=core.aggregate(blocks);check(not missing and len(ps)==228,'Fixed19 participants per rule')
    people=[dict(rule=r,subject=s,blocks=n,r=rr,MSE=mm) for (r,s),(rr,mm,n) in ps.items()]
    summaries=[dict(rule=r,people=19,r=v[0],MSE=v[1]) for r,v in means.items()];clips=[];pairs=[];paired=[]
    for clip in sorted({r['run'] for r in records}):
        cp,cm,_=core.aggregate([b for b in blocks if b['clip']==clip]);check(len(cp)==228,'All19 people in each of20 clips')
        clips.extend(dict(rule=r,clip=clip,people=19,r=v[0],MSE=v[1]) for r,v in cm.items())
    for right in ['C_1024','C_2026','C_31415','T3','W3']:
        dr=[];dm=[]
        for subject in sorted({r['subject'] for r in records}):
            a=ps['C6',subject];b=ps[right,subject];rr=a[0]-b[0];mm=a[1]-b[1];dr.append(rr);dm.append(mm);paired.append(dict(left='C6',right=right,subject=subject,delta_r=rr,delta_MSE=mm))
        pairs.append(dict(left='C6',right=right,people=19,delta_r=math.fsum(dr)/19,delta_MSE=math.fsum(dm)/19,positive_r=sum(v>0 for v in dr),negative_r=sum(v<0 for v in dr),zero_r=sum(v==0 for v in dr)))
    reference=[dict(reference='mean three C scores NOT C6 waveform',r=math.fsum(means[r][0] for r in ['C_1024','C_2026','C_31415'])/3,MSE=math.fsum(means[r][1] for r in ['C_1024','C_2026','C_31415'])/3)]
    for name,values,keys in [('PEOPLE.csv',people,['rule','subject']),('RULES.csv',summaries,['rule']),('CLIPS.csv',clips,['rule','clip']),('PAIR_PEOPLE.csv',paired,['left','right','subject']),('PAIR_SUMMARY.csv',pairs,['left','right']),('C_SCORE_MEAN_REFERENCE.csv',reference,['reference'])]:table(name,values,keys)
    costs=read(ROOT/'INFERENCE_COSTS.json');check(len(costs)==2280 and len({(v['architecture'],v['seed'],v['record']) for v in costs})==2280,'1140 readout-only and1140 W costs')
    wcost=[x for x in costs if x['architecture']=='W_NN'];tcost=[x for x in costs if x['architecture']=='T_READOUT_ONLY']
    check(len(tcost)==len(wcost)==1140 and sum(x['NN_calls'] for x in tcost)==0 and sum(x['native_windows'] for x in tcost)==136287,'No new T NN, full cached-readout cost')
    check(sum(x['forward_calls'] for x in wcost)==3534 and sum(x['input_sample_times'] for x in wcost)==13830879,'Actual W cost sum')
    check(read(ROOT/'ACTUAL_INPUT_READS.json')==[dict(record=r['record'],EEG=r['EEG_path'],target=r['target_path']) for r in records],'Original input access set')
    for item in done['rules']:equal(item['r'],means[item['rule']][0],'COMPLETED r');equal(item['MSE'],means[item['rule']][1],'COMPLETED MSE')
    write(OUT/'CACHE_CHECK.json',dict(passed=True,checks=checks,max_abs=maximum,blocks=11856,people_rows=228,all_eight_tables=True,T_reference_blocks=2964,cache_arrays=760,original_target_files=20))
    # One predeclared record: cached-T algebra and exactly3 original W core forwards.
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(f['CUDA_cap']/torch.cuda.get_device_properties(0).total_memory)
    row=records[0];check(row['record']==f['spot_record'] and row['offset']==0,'Predeclared original first record')
    check(sha(row['EEG_path'])==row['EEG_sha256'],'Spot exact old processed EEG bytes')
    raw=np.load(row['EEG_path'],mmap_mode='r',allow_pickle=False);check(raw.shape==(64,row['length']) and raw.dtype==np.float32,'Original gain-adapted EEG schema')
    with np.load(NORM,allow_pickle=False) as z:mean,std=z['mean'].copy(),z['std'].copy()
    x=torch.from_numpy(np.ascontiguousarray(((np.asarray(raw[:,:4220].T,np.float32)-mean)/std).astype(np.float32).T)).cuda()
    saved=np.load(mx[row['record']]['waves_path'],mmap_mode='r',allow_pickle=False);author=module('original_W_author_pointcheck',next(x for x in p['sources'] if x.endswith('/EEGWaveRegressor.py')));spots=[]
    for j,seed in enumerate(SEEDS):
        t=next(x for x in p['T'] if x['seed']==seed);assets=t['assets'];cached=p['caches'][str(seed)]
        for a in cached.values():check(stamp(a['path'])==a['stamp'],'Previously byte-verified old Z/P stamp')
        zz=np.load(cached['Z']['path'],mmap_mode='r',allow_pickle=False)[:40];pp=np.load(cached['P']['path'],mmap_mode='r',allow_pickle=False)[:40]
        with np.load(assets['TRAIN_TRANSFORMS.npz'],allow_pickle=False) as z:stats={k:z[k].copy() for k in z.files}
        with np.load(assets['Ccap_lambda0.01_COEFFICIENTS.npz'],allow_pickle=False) as z:coef,bias=z['coef'].copy(),z['bias'].copy()
        affine=read(assets['P_FT_BASELINE.json'])['calibration'];pred,mask,_=physical.physical(zz,pp,affine,stats,coef,bias,3936)
        expected_wave=saved[1:3840,j];terror=float(np.max(abs(pred[1:3840]-expected_wave)))
        check(np.allclose(pred[1:3840],expected_wave,atol=ATOL,rtol=RTOL),'Independent cached T physical first-block algebra')
        m=next(x for x in p['W'] if x['seed']==seed);check(sha(m['path'])==m['sha256'],'Actual selected shared W byte binding')
        net=author.WaveNet_regressor(64,32,32,1,20,5,.2).cuda().eval();net.load_state_dict(torch.load(m['path'],map_location='cpu',weights_only=True),strict=True)
        with torch.no_grad():
            value=net.init_conv(x[None]);value=net.residual_layer(value);value=net.final_conv[0](value);value=net.final_conv[1](value);value=net.final_conv[2](value)
        wp=value[0,0,1:3840].cpu().numpy().astype(np.float64);expected_wave=saved[1:3840,j+3];werror=float(np.max(abs(wp-expected_wave)))
        check(np.allclose(wp,expected_wave,atol=f['W_NN_atol'],rtol=f['W_NN_rtol']),'Predeclared W NN waveform gate')
        spots.append(dict(seed=seed,record=row['record'],samples=3839,T_readout_native_windows=40,T_NN_calls=0,T_max_abs=terror,W_NN_calls=1,W_input_samples=4220,W_max_abs=werror))
        del net,value;torch.cuda.empty_cache()
    check(time.monotonic()-begin<f['wall_cap'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<f['RSS_cap'] and torch.cuda.max_memory_reserved()<f['CUDA_cap'],'Frozen audit resource bounds')
    bindings();write(OUT/'COMPLETED.json',dict(passed=True,protocol_sha256=f['protocol_sha256'],checks=checks,max_abs=maximum,atol=ATOL,rtol=RTOL,results=summaries,
         blocks=11856,people_rows=228,T_bridge_blocks=2964,cache_arrays=760,original_target_files=20,processed_EEG_records=1,NN_spots=spots,T_NN_calls=0,T_readout_native_windows=120,W_NN_calls=3,W_input_samples=12660,
         full_EEG_NN_replay=False,optimizer_updates=0,new_calibration=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_reserved=torch.cuda.max_memory_reserved()))
    print(json.dumps(read(OUT/'COMPLETED.json')))

def launch():
    bindings();check(not (OUT/'PROCESS.json').exists(),'Unique audit')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True);check(not any(s.startswith(GPU) for s in clients.splitlines()),'Audit GPU idle')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    child=subprocess.Popen([sys.executable,__file__,'supervise'],env=env,stdout=(OUT/'supervisor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    write(OUT/'PROCESS.json',who(child.pid));print(json.dumps(read(OUT/'PROCESS.json')))
def supervise():
    os.sched_setaffinity(0,[0,1,2,3]);child=subprocess.Popen([str(PYTHON),'-B',__file__,'run'],stdout=(OUT/'worker.log').open('xb'),stderr=subprocess.STDOUT);identity=who(child.pid);write(OUT/'WORKER_PROCESS.json',identity);begin=time.monotonic()
    def stop(sig,frame):raise RuntimeError('Audit signal '+str(sig))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while child.poll() is None:
            check(time.monotonic()-begin<120,'Audit120s bound')
            try:rss=int(next(x.split()[1] for x in (Path('/proc')/str(child.pid)/'status').read_text().splitlines() if x.startswith('VmRSS:')))*1024;check(rss<4*1024**3,'Audit4GiB bound')
            except (FileNotFoundError,StopIteration):pass
            time.sleep(.2)
        code=child.wait();write(OUT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin));check(code==0,'Audit true exit0')
    except BaseException:
        error=traceback.format_exc()
        if child.poll() is None:child.terminate()
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
        if not (OUT/'EXIT.json').exists():write(OUT/'EXIT.json',dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
        write(OUT/'FAILURE.json',dict(error=error));raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','run']);args=parser.parse_args();globals()[args.action]()
