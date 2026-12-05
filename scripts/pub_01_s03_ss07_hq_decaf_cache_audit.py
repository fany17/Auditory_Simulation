"""Independent D34 cache/selection/state audit; no production imports or NN.
Run on 2203 only after all nine authentic child exits. --synthetic reads no
research arrays, checkpoints, scores or affine coefficients.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

os.sched_setaffinity(0, {40, 41, 42, 43})
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import numpy as np

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')
PROTOCOL_SHA = 'a765b234314ed542cfada690c5b162f3ce50ea9252d646e451bb73b64b6bafc6'
OUT = ROOT/'coordinator_cache_audit_v01'
TOL = 2e-10
MAX_DIFF = 0.
CHECKS = 0

def need(ok, why):
    if not ok:
        raise AssertionError(why)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def close(actual, expected, label, tolerance=TOL):
    global MAX_DIFF, CHECKS
    a,b=float(actual),float(expected)
    need(math.isfinite(a) and math.isfinite(b), 'Nonfinite '+label)
    difference=abs(a-b)
    MAX_DIFF=max(MAX_DIFF,difference);CHECKS+=1
    need(difference <= tolerance, label+': difference '+str(difference))

def pearson(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    need(x.shape==y.shape and x.ndim==1 and len(x)>=2, 'Pearson support')
    need(np.isfinite(x).all() and np.isfinite(y).all(), 'Pearson finite')
    if np.ptp(x)==0 or np.ptp(y)==0:
        return 0.
    # Independent NumPy covariance normalization, not production dot-product code.
    value=float(np.corrcoef(x,y)[0,1])
    need(math.isfinite(value),'Pearson result')
    return value

def mse(x,y):
    d=np.subtract(x,y,dtype=np.float64)
    return float(np.average(np.square(d)))

def group_mean(rows, group_key, metric_keys):
    groups={}
    for row in rows:
        groups.setdefault(row[group_key],[]).append(row)
    result=[]
    for identity, group in groups.items():
        item={group_key:identity}
        if group_key=='subject':
            item.update(story=group[0]['story'],blocks=len(group))
        else:
            item['people']=len(group)
        for key in metric_keys:
            item[key]=math.fsum(float(x[key]) for x in group)/len(group)
        result.append(item)
    return result

def compare_csv(path, expected, identity_keys):
    with Path(path).open(newline='') as f:
        actual=list(csv.DictReader(f))
    need(len(actual)==len(expected),'CSV row count '+str(path))
    lookup={tuple(str(r[k]) for k in identity_keys):r for r in actual}
    need(len(lookup)==len(actual),'Duplicate identities '+str(path))
    for row in expected:
        key=tuple(str(row[k]) for k in identity_keys)
        need(key in lookup,'Missing CSV identity')
        observed=lookup[key]
        for field,value in row.items():
            if isinstance(value,str):
                need(observed[field]==value,'CSV label '+field)
            else:
                close(observed[field],value,str(path.name)+':'+field)

def score(rows,blocks,predictions,targets,role,affine):
    lookup={r['record']:r for r in rows};computed=[];native=[]
    a,b=affine
    for block in blocks:
        row=lookup[block['record']];n=row['common_samples']
        upper=((n-192)//96)*96+191
        start=max(1,block['start']);stop=min(block['start']+3840,upper)
        need(stop-start==block['samples'],'Frozen physical support')
        raw=predictions[row['record']][start:stop];target=targets[row['record']][start:stop]
        need(len(raw)==len(target)==block['samples'],'Cached support')
        wave=a*raw+b;cut=max(224,start)-start
        computed.append(dict(subject=row['subject'],story=row['story'],record=row['record'],
            start=block['start'],samples=len(raw),r=pearson(wave,target),MSE=mse(wave,target),
            uncalibrated_numeric_MSE=mse(raw,target),no_warmup_samples=len(raw)-cut,
            no_warmup_r=pearson(wave[cut:],target[cut:]),no_warmup_MSE=mse(wave[cut:],target[cut:])))
    keys=['r','MSE','uncalibrated_numeric_MSE','no_warmup_r','no_warmup_MSE']
    people=group_mean(computed,'subject',keys)
    stories=group_mean(people,'story',['r','MSE'])
    for row in rows:
        wave=predictions[row['record']];target=targets[row['record']]
        starts=range(0,len(wave)-319,320) if role=='HQ' else range(224,len(wave)-223,448)
        values=[pearson(wave[s:s+(320 if role=='HQ' else 224)],target[s:s+(320 if role=='HQ' else 224)]) for s in starts]
        need(bool(values),'Native support')
        native.append(dict(subject=row['subject'],story=row['story'],windows=len(values),
                           native_window_mean_r=math.fsum(values)/len(values)))
    summary={key:math.fsum(x[key] for x in people)/len(people) for key in keys}
    summary.update(people=len(people),blocks=len(computed),valid_points=sum(x['samples'] for x in computed),
                   native_person_macro_r=math.fsum(x['native_window_mean_r'] for x in native)/len(native))
    return summary,computed,people,stories,native

def checkpoint(path,role,seed,epoch,steps,protocol,train_records):
    # Own task-generated files, safe tensor/container decoding only; no network constructed.
    import torch
    torch.set_num_threads(4)
    state=torch.load(path,map_location='cpu',weights_only=True)
    need(state['role']==role and state['seed']==seed and state['epoch']==epoch,'Checkpoint identity')
    need(state['updates']==epoch*steps and state['protocol_sha256']==protocol,'Checkpoint cursor')
    need(state['resume_allowed'] is False and set(state['seen_TRAIN_records'])==train_records,'Checkpoint training scope')
    need(state['cursor']==steps*64,'Checkpoint batch cursor')
    groups=state['optimizer']['param_groups'];states=state['optimizer']['state']
    declared=sum(t.numel() for t in state['model'].values() if t.is_floating_point())
    for item in states.values():
        close(item['step'].item(),epoch*steps,'Saved Adam update step',0)
        need(torch.isfinite(item['exp_avg']).all().item() and torch.isfinite(item['exp_avg_sq']).all().item(),'Finite saved Adam')
    for tensor in state['model'].values():
        if tensor.is_floating_point():
            need(torch.isfinite(tensor).all().item(),'Finite saved network')
    lr=.0005*.9**(epoch//50) if role=='HQ' else 128**(-.5)*min((epoch*steps)**(-.5),(epoch*steps)*(3*steps)**(-1.5))
    close(groups[0]['lr'],lr,'Saved optimizer LR',1e-14)
    active=sum(item['exp_avg'].numel() for item in states.values())
    need(active=={'HQ':11094273,'DECAF_EEG':11085057,'DECAF_FULL':11330466}[role],'Active optimizer parameter count')
    need(state['scheduler']['last_epoch']==epoch if role=='HQ' else state['scheduler']['step']==epoch*steps,'Scheduler cursor')
    return dict(epoch=epoch,updates=epoch*steps,optimizer_tensors=len(states),active_parameters=active,
                floating_model_state_values=declared,sha256=sha(path))

def synthetic():
    x=np.arange(12,dtype=np.float64)
    close(pearson(x,3*x+7),1,'Positive affine synthetic')
    close(pearson(x,7-x),-1,'Negative synthetic')
    close(pearson(np.ones(12),x),0,'Constant synthetic')
    bad_rejected=False
    try: pearson(np.array([1.,np.nan]),np.array([1.,2.]))
    except AssertionError: bad_rejected=True
    need(bad_rejected,'Nonfinite synthetic rejection')
    rows=[dict(subject='a',story='s',r=1.),dict(subject='a',story='s',r=3.),dict(subject='b',story='s',r=9.)]
    people=group_mean(rows,'subject',['r'])
    close(math.fsum(x['r'] for x in people)/2,5.5,'Two-level macro, unequal blocks')
    raw=np.array([.1,.25,.5],np.float32)
    z=(raw-raw.min())/(raw.max()-raw.min()+np.float32(1e-6))
    need(z.dtype==np.float32 and z[0]==0 and z[-1]<1,'Float32 prior0 semantics')
    return dict(passed=True,synthetic_only=True,scientific_array_reads=0,NN=0,optimizer_updates=0,checks=CHECKS)

def run():
    start=time.monotonic();cpu=time.process_time()
    need(sha(ROOT/'PROTOCOL_V02.json')==PROTOCOL_SHA,'Formal version')
    p=read(ROOT/'PROTOCOL_V02.json')
    need(read(ROOT/'COMPLETED.json')['passed'],'Whole queue completion')
    ex=read(ROOT/'SUPERVISOR_EXIT.json')
    need(ex['exit_code']==0 and ex['all_true_Popen_wait'],'Supervisor completion')
    need(not (ROOT/'SUPERVISOR_FAILURE.json').exists(),'Formal failure exists')
    need(not OUT.exists(),'Never overwrite an audit attempt')
    OUT.mkdir()
    frozen=dict(protocol_sha256=PROTOCOL_SHA,auditor_source_sha256=sha(__file__),absolute_tolerance=TOL,
                CPU_affinity=sorted(os.sched_getaffinity(0)),expert_NN=0,optimizer_updates=0)
    (OUT/'FROZEN.json').write_text(json.dumps(frozen,indent=2)+'\n')
    try:
        for path,digest in p['source_files'].items():
            need(sha(path)==digest,'Final source/asset identity')
        for path,stamp in p['array_stamps'].items():
            stat=Path(path).stat()
            need(dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)==stamp,'Signal stamp')
        inputs=read(ROOT.parent/'s03_personal_transformer_control_20261118/INPUTS.json')
        rows=inputs['phases']['val'];train_rows=inputs['phases']['train']
        train_records={r['record'] for r in train_rows}
        blocks=[b for b in read('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')['blocks'] if b['eligible']]
        targets={r['record']:np.load(r['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:r['common_samples']] for r in rows}
        all_jobs=[];all_rules=[];max_prior0_difference=0.;counts=dict(blocks=0,people=0,stories=0,native_windows=0)
        for job in p['jobs']:
            role,seed,key=job['role'],job['seed'],job['key'];folder=ROOT/'fits'/key
            done=read(folder/'COMPLETED.json');hist=read(folder/'HISTORY.json');sel=read(folder/'SELECTED.json')
            exitinfo=read(folder/'EXIT.json');started=read(folder/'STARTED.json')
            need(exitinfo['exit_code']==0 and exitinfo['true_Popen_wait'],'True worker exit')
            for field in ['PID','UID','startticks']:
                need(exitinfo[field]==started[field],'Worker exit identity')
            steps=6 if role=='HQ' else 4235
            need([h['epoch'] for h in hist]==list(range(1,len(hist)+1)),'Contiguous epochs')
            need(all(h['updates']==h['epoch']*steps for h in hist),'Per-epoch update trace')
            need(done['protocol_sha256']==started['protocol_sha256']==PROTOCOL_SHA,'Job protocol identity')
            need(len(hist)==1000 if role=='HQ' else 1<=len(hist)<=10,'Epoch budget')
            evaluations=[h for h in hist if 'VAL' in h]
            need([h['epoch'] for h in evaluations]==(list(range(10,1001,10)) if role=='HQ' else list(range(1,len(hist)+1))),'Fixed validation schedule')
            best=-math.inf;bad=0;best_epoch=None
            for j,h in enumerate(evaluations):
                value=h['VAL']['r']
                if value>best: best=value;best_epoch=h['epoch'];bad=0
                else: bad+=1
                if role!='HQ' and bad>=3:
                    need(j==len(evaluations)-1,'Continued after frozen early stop')
            if role!='HQ' and len(hist)<10:
                need(bad>=3,'Premature DECAF end')
            need(sel['epoch']==best_epoch==done['selected_epoch'],'Strict validation selected epoch')
            close(sel['metrics']['r'],best,'Selected stored maximum')
            need(sha(folder/'SELECTED.pt')==sel['checkpoint_sha256'],'Selected weight bytes')
            need(sha(folder/'SELECTED_CACHE.npz')==sel['cache_sha256'],'Selected prediction bytes')
            state_summary={}
            for name,epoch in [('SELECTED',best_epoch),('CURRENT',len(hist))]:
                state_summary[name]=checkpoint(folder/(name+'.pt'),role,seed,epoch,steps,PROTOCOL_SHA,train_records)
            cal=read(folder/'CALIBRATION_RECEIPT.json')
            need(cal['selected_checkpoint_sha256']==sel['checkpoint_sha256'],'Calibration weight binding')
            need(sha(folder/'TRAIN_AFFINE.npz')==cal['parameters_sha256'],'Calibration parameter bytes')
            with np.load(folder/'TRAIN_AFFINE.npz',allow_pickle=False) as f:
                affine=(float(f['a']),float(f['b']))
            need(affine[0]>0 and np.isfinite(affine).all(),'Positive finite global affine')
            expected_points=sum(min(((r['common_samples']-192)//96)*96+191,r['common_samples']//(320 if role=='HQ' else 224)*(320 if role=='HQ' else 224))-1 for r in train_rows)
            need(cal['TRAIN_records']==426 and cal['TRAIN_points']==expected_points and cal['point_equal'],'Calibration support')
            cache=read(folder/'CACHE_MANIFEST.json')
            need(cache['selected_sha256']==sel['checkpoint_sha256'],'Manifest weight bytes')
            need(cache['source_files']==p['source_files'],'Cache source identity')
            need(cache['rows']==[{k:r[k] for k in ['record','subject','story','record_id','common_samples']} for r in rows],'Cache row coordinate identity')
            with np.load(folder/'SELECTED_CACHE.npz',allow_pickle=False) as f:
                original={r['record']:f['pred_'+str(i)].copy() for i,r in enumerate(rows)}
                raws={r['record']:f['raw_'+str(i)].copy() for i,r in enumerate(rows)} if role=='DECAF_FULL' else {}
            for mode in (['original','prior0','reverse'] if role=='DECAF_FULL' else ['original']):
                if mode=='original':
                    predictions=original
                else:
                    with np.load(folder/(mode+'_CACHE.npz'),allow_pickle=False) as f:
                        predictions={r['record']:f['pred_'+str(i)].copy() for i,r in enumerate(rows)}
                for row in rows:
                    wave=predictions[row['record']];length=320 if role=='HQ' else 224
                    need(wave.dtype==np.float64 and wave.shape==(row['common_samples']//length*length,) and np.isfinite(wave).all(),'Prediction cache shape/finite')
                    if role=='DECAF_FULL':
                        raw=raws[row['record']]
                        need(raw.dtype==np.float32 and raw.shape==(row['common_samples']//224,224,1),'Raw current cache')
                        current=(raw-raw.min(axis=1,keepdims=True))/(raw.max(axis=1,keepdims=True)-raw.min(axis=1,keepdims=True)+np.float32(1e-6))
                        compare=current.reshape(-1) if mode=='prior0' else current.reshape(-1)[:224]
                        observed=wave if mode=='prior0' else wave[:224]
                        difference=float(np.max(np.abs(compare-observed)))
                        max_prior0_difference=max(max_prior0_difference,difference)
                        need(difference<=2e-7,'Fixed current prior0/warmup')
                summary,bs,people,stories,native=score(rows,blocks,predictions,targets,role,affine)
                for suffix,expected,identity in [('BLOCKS',bs,['record','start']),('PEOPLE',people,['subject']),('STORIES',stories,['story']),('NATIVE',native,['subject'])]:
                    compare_csv(folder/(mode+'_'+suffix+'.csv'),expected,identity)
                for field,value in summary.items():
                    close(done['rules'][mode][field],value,'Completed rule '+field)
                if mode=='original':
                    close(summary['r'],sel['metrics']['r'],'Affine invariant selection r',1e-8)
                counts['blocks']+=len(bs);counts['people']+=len(people);counts['stories']+=len(stories);counts['native_windows']+=sum(x['windows'] for x in native)
                all_rules.append(dict(role=role,seed=seed,mode=mode,**summary))
            length=320 if role=='HQ' else 224
            def geom(rs,past=False):
                ns=[r['common_samples']//length-(1 if past else 0) for r in rs]
                return sum(ns),sum(math.ceil(n/64) for n in ns)
            tw,tc=geom(train_rows);vw,vc=geom(rows);nv=len(evaluations)
            predicted=done['prediction_counts']
            need(predicted['EEG_windows']==tw+nv*vw and predicted['EEG_calls']==tc+nv*vc,'Exact EEG prediction ledger')
            if role=='DECAF_FULL':
                twp,tcp=geom(train_rows,True);vwp,vcp=geom(rows,True)
                fw,fc=twp+(nv+1)*vwp,tcp+(nv+1)*vcp
            else: fw=fc=0
            need(predicted['forecaster_windows']==fw==predicted['dynamic_gate_windows'],'Forecaster/gate windows')
            need(predicted['forecaster_calls']==fc==predicted['dynamic_gate_calls'],'Forecaster/gate calls')
            training=done['training_counts'];updates=len(hist)*steps
            need(done['updates']==updates and training['EEG_calls']==updates and training['EEG_windows']==64*updates,'Training update ledger')
            need(training['supervised_current_target_points']==64*updates*length,'Supervised target ledger')
            need(training['EEG_time_points']==64*updates*length,'Training input sample-times')
            for field,multiplier in [('teacher_raw_minmax_target_points',64*224),('teacher_context_target_points',64*192),('forecaster_calls',1),('forecaster_windows',64),('dynamic_gate_calls',1),('dynamic_gate_windows',64)]:
                need(training[field]==(updates*multiplier if role=='DECAF_FULL' else 0),'Training extra-history cost '+field)
            all_jobs.append(dict(role=role,seed=seed,epochs=len(hist),updates=updates,selected_epoch=best_epoch,
                                 saved_state=state_summary,prediction_counts=predicted,training_counts=training))
        need(len(all_rules)==15 and counts==dict(blocks=11280,people=735,stories=75,native_windows=105642),'Full matrix support')
        overall=read(ROOT/'COMPLETED.json')
        need(overall['TRAIN_optimizer_updates']==sum(x['updates'] for x in all_jobs),'Whole update aggregation')
        for family in ['prediction_counts','training_counts']:
            for field in all_jobs[0][family]:
                need(overall[family][field]==sum(x[family][field] for x in all_jobs),'Whole cost aggregation '+field)
        receipt=dict(passed=True,**frozen,jobs=all_jobs,rules=all_rules,checked_support=counts,
                     scalar_checks=CHECKS,max_scalar_abs_difference=MAX_DIFF,max_prior0_abs_difference=max_prior0_difference,
                     wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
                     peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                     limitations=['No EEG-to-expert NN replay.','No new forecaster NN replay for reverse/original.',
                                  'TRAIN affine parameters are byte-bound and their support checked, not refitted.',
                                  'Validation selection verified against all stored checkpoints metrics; only selected predictions numerically rescored.',
                                  'Internal development evidence does not establish independent SOTA.'])
        (OUT/'COMPLETED.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in receipt.items() if k not in ['jobs','rules']},indent=2))
    except BaseException as exc:
        (OUT/'FAILURE.json').write_text(json.dumps(dict(error=repr(exc),source_sha256=sha(__file__),wall_seconds=time.monotonic()-start),indent=2)+'\n')
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Audit1200s bound')))
    signal.alarm(1200)
    if args.synthetic:
        print(json.dumps(synthetic(),indent=2))
    else:
        run()
