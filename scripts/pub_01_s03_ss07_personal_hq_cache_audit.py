"""Independent D35 completed-state/cache audit, 2203 only, zero NN/optimizer.
No production imports. --check-completion reads only exit/identity JSON.
--synthetic uses invented numeric arrays. --run requires all147 true exits.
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

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_hq_control_20261202')
D34=ROOT.parent/'s03_hq_decaf_strong_20261202'
INPUT=ROOT.parent/'s03_personal_transformer_control_20261118/INPUTS.json'
MASK=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
PROTOCOL_SHA='55440da976644bd267d653e3b5a0e2efa66bbd66aaae66707705a79b735890e3'
OUT=ROOT/'coordinator_cache_audit_v01'
TOL=2e-10
CHECKS=0
MAX_DIFF=0.0
DIFFS={'score':0.0,'baseline':0.0,'scheduler':0.0,'time':0.0}


def need(ok,why):
    global CHECKS
    CHECKS+=1
    if not ok:raise AssertionError(why)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):
    with Path(path).open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def live_original(identity):
    p=Path('/proc')/str(identity['PID'])
    try:
        s=(p/'stat').read_text();fields=s[s.rindex(')')+2:].split()
        return p.stat().st_uid==identity['UID'] and int(fields[19])==identity['startticks'] and fields[0]!='Z'
    except FileNotFoundError:return False


def completion_gate():
    required=['PROTOCOL_V01.json','COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','PROCESS.json']
    missing=[name for name in required if not (ROOT/name).is_file()]
    if missing:return False,{'missing_root_files':missing}
    p=read(ROOT/'PROTOCOL_V01.json');end=read(ROOT/'COMPLETED.json')
    if not end.get('passed') or end.get('completed')!=147:return False,{'reason':'Incomplete root matrix'}
    if any(read(ROOT/n).get('exit_code')!=0 for n in ['EXIT.json','SUPERVISOR_EXIT.json']):
        return False,{'reason':'Root did not exit successfully'}
    if not end.get('all_true_Popen_wait') or not read(ROOT/'SUPERVISOR_EXIT.json').get('all_true_Popen_wait'):
        return False,{'reason':'Root lacks complete authentic waits'}
    if live_original(read(ROOT/'PROCESS.json')):return False,{'reason':'Original supervisor still live'}
    keys=[str(seed)+'_'+subject for seed in p['seeds'] for subject in p['subjects']]
    for key in keys:
        f=ROOT/'fits'/key
        if not (f/'COMPLETED.json').is_file() or not (f/'EXIT.json').is_file():
            return False,{'reason':'Missing complete child','key':key}
        ex=read(f/'EXIT.json')
        if ex.get('exit_code')!=0 or not ex.get('true_Popen_wait'):
            return False,{'reason':'Child lacks authentic successful wait','key':key}
        if not read(f/'COMPLETED.json').get('passed'):
            return False,{'reason':'Child unsuccessful','key':key}
    return True,{'jobs':len(keys),'scientific_payload_imported':False}


def configure():
    need(os.name=='posix' and ROOT.is_dir(),'2203-only execution')
    cpus={40,41,42,43}
    need(cpus<=set(os.sched_getaffinity(0)),'Four available separate audit CPUs')
    os.sched_setaffinity(0,cpus);os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='4'
    global np
    import numpy as np


def close(a,b,label,tol=TOL,bucket='score'):
    global MAX_DIFF
    a,b=float(a),float(b);need(math.isfinite(a) and math.isfinite(b),'Finite '+label)
    diff=abs(a-b);MAX_DIFF=max(MAX_DIFF,diff);DIFFS[bucket]=max(DIFFS[bucket],diff);need(diff<=tol,label+': '+str(diff))


def pearson(x,y):
    need(x.ndim==y.ndim==1 and x.shape==y.shape and len(x)>1,'Correlation support')
    need(np.isfinite(x).all() and np.isfinite(y).all(),'Finite correlation arrays')
    # D35 rejects undefined score blocks instead of inventing a constant score.
    need(np.ptp(x)>0 and np.ptp(y)>0,'Nonconstant original score block')
    return float(np.corrcoef(x,y)[0,1])


def hann_support(n):
    # Independent overlap-add of the original192/H96 Hann, not the production stop formula.
    total=np.zeros(n,np.float64);window=np.hanning(192)
    for start in range(0,n-191,96):total[start:start+192]+=window
    return total>1e-8


def score(wave,target,row,blocks):
    n=row['common_samples'];need(wave.dtype==np.float64 and wave.shape==(n//320*320,),'Original HQ prefix')
    need(np.isfinite(wave).all() and len(target)==n and np.isfinite(target).all(),'Finite original physical waves')
    support=hann_support(n);out=[]
    for b in blocks:
        if b['record']!=row['record'] or not b['eligible']:continue
        start=b['start'];positions=np.flatnonzero(support[start:start+3840])+start
        need(len(positions)==b['samples'] and len(positions)>1 and positions[-1]<len(wave),'Unchanged eligible Hann support')
        x=wave[positions];y=target[positions];difference=np.subtract(x,y,dtype=np.float64)
        out.append(dict(record=row['record'],subject=row['subject'],story=row['story'],source_family=row['source_family'],
            start=start,samples=len(positions),r=pearson(x,y),MSE=float(np.average(np.square(difference)))))
    need(bool(out),'Eligible person blocks')
    return dict(r=math.fsum(x['r'] for x in out)/len(out),MSE=math.fsum(x['MSE'] for x in out)/len(out),blocks=out)


def compare_blocks(actual,expected,label,tol=TOL,bucket='score'):
    ids=lambda x:(x['record'],int(x['start']))
    lookup={ids(x):x for x in actual};need(len(actual)==len(expected)==len(lookup),'Unique '+label+' rows')
    for row in expected:
        need(ids(row) in lookup,'Block identity '+label);a=lookup[ids(row)]
        for k in ['record','subject','story','source_family']:need(a[k]==row[k],label+' '+k)
        need(int(a['samples'])==row['samples'],label+' sample count')
        for k in ['r','MSE']:close(a[k],row[k],label+' '+k,tol,bucket)


def selection(first,history,batches):
    need(5<=len(history)<=21,'Complete bounded fit')
    best=-1;value=float(first['r']);stale=0
    for epoch,row in enumerate(history):
        need(stale<5 and row['epoch']==epoch and row['updates']==(epoch+1)*batches,'Original ordered complete epoch')
        need(math.isfinite(row['r']) and math.isfinite(row['MSE']),'Finite saved selection')
        if row['r']>value:best=epoch;value=row['r'];stale=0
        else:stale+=1
        need(row['best_epoch']==best and row['stale']==stale,'Strict selection and patience')
    need(len(history)==21 or stale==5,'Legitimate stop')
    return best,value,stale


def scheduler_terminal(s,group,epochs,windows,batches):
    # Derived from the frozen author cosine/decay equations; no scheduler import.
    period=10 if epochs<=10 else 12
    t_epoch=epochs-1 if epochs<=10 else epochs-11
    expected={'last_epoch':epochs-1,'t_epoch':t_epoch,'iteration':batches+1,
              'total_iterations':epochs*(batches+1),'restart_period':period,
              'restarts':int(epochs>10),'epoch_size':windows,'batch_size':8}
    for k,v in expected.items():need(s[k]==v,'Saved scheduler '+k)
    need(s['policy']=='cosine' and s['base_lrs']==[1e-5] and s['min_lrs']==[1e-7] and s['base_weight_decays']==[.01],'Original base recipe')
    increments=np.asarray(s['batch_increments'],np.float64)
    need(len(increments)==batches+1 and increments[0]==0 and increments[-1]==1 and np.all(np.diff(increments)>0),'Scheduler batch grid')
    close(s['eta_min'],0,'eta min',0,'scheduler');close(s['eta_max'],1,'eta max',0,'scheduler')
    eta=.5*(1+math.cos(math.pi*((t_epoch+1)/period)))
    close(group['lr'],1e-7+(1e-5-1e-7)*eta,'Terminal LR',1e-15,'scheduler')
    close(group['weight_decay'],.01*eta*math.sqrt(8/(windows*period)),'Terminal normalized WD',1e-15,'scheduler')
    need(group['betas']==(.9,.999) and group['eps']==1e-8 and not group['amsgrad'],'Original AdamW defaults')


def model_state(state,reference,label):
    need(list(state)==list(reference),label+' keys/order')
    need(sum(v.numel() for v in state.values())==11094273,label+' complete HQ parameters')
    for k,v in state.items():
        need(v.shape==reference[k].shape and v.dtype==reference[k].dtype,label+' shape/dtype')
        need(bool(v.isfinite().all()),label+' finite')


def resource_guard():
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*1024**3,'Audit RSS4GiB')
    need(sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=64*1024**2,'Audit output64MiB')


def synthetic():
    configure()
    n=4096;row=dict(record='invented',subject='invented',story='invented',source_family='invented',common_samples=n)
    target=np.sin(np.arange(n)*.1)+np.arange(n)*.001;wave=2*target[:n//320*320]+3
    b=[dict(record='invented',start=0,samples=3839,eligible=True)]
    computed=score(wave,target,row,b);close(computed['r'],1.,'Affine correlation')
    close(computed['MSE'],math.fsum(float((target[i]+3)**2) for i in range(1,3840))/3839,'Hand physical MSE')
    need(np.array_equal(np.flatnonzero(hann_support(1001)),np.arange(1,959)),'Hand Hann boundary')
    rejected=0
    for x,y in [(np.ones(5),np.arange(5.)),(np.array([0.,1.,float('nan')]),np.arange(3.))]:
        try:pearson(x,y)
        except AssertionError:rejected+=1
    need(rejected==2,'Constant and nonfinite rejection')
    values=[.11,.105,.106,.104,.11,.109]
    h=[dict(epoch=i,updates=(i+1)*3,r=v,MSE=1.,best_epoch=0,stale=i) for i,v in enumerate(values)]
    best,_,stale=selection({'r':.1},h,3);need((best,stale)==(0,5),'Strict tie does not select')
    # Hand endpoint: ten complete epochs reach cosine minimum, zero normalized WD.
    s=dict(last_epoch=9,t_epoch=9,iteration=4,total_iterations=40,restart_period=10,restarts=0,
        epoch_size=17,batch_size=8,policy='cosine',base_lrs=[1e-5],min_lrs=[1e-7],base_weight_decays=[.01],
        batch_increments=[0,1/3,2/3,1],eta_min=0,eta_max=1)
    g=dict(lr=1e-7,weight_decay=0.,betas=(.9,.999),eps=1e-8,amsgrad=False)
    scheduler_terminal(s,g,10,17,3)
    return dict(passed=True,scope='Invented numeric/mask/selection checks; scheduler terminal arithmetic fixtures, not a production replay',
        checks=CHECKS,expected_rejections=rejected,max_scalar_difference=MAX_DIFF,real_array_reads=0,checkpoint_reads=0,NN=0,optimizer_updates=0)


def run():
    ready,details=completion_gate();need(ready,'All147 true exits required before payload imports: '+str(details))
    configure()
    import torch
    torch.set_num_threads(4)
    need(not torch.cuda.is_available(),'No audit GPU use')
    need(sha(ROOT/'PROTOCOL_V01.json')==PROTOCOL_SHA,'Original frozen scientific protocol')
    p=read(ROOT/'PROTOCOL_V01.json')
    need(read(ROOT/'FROZEN_V01.json')['protocol_sha256']==PROTOCOL_SHA,'Frozen identity')
    for path,digest in p['source_and_small_assets'].items():need(sha(path)==digest,'Frozen source '+path)
    for path,stamp in p['existing_artifact_stamps'].items():
        s=Path(path).stat();need(dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)==stamp,'Original artifact stamp')
    OUT.mkdir(exist_ok=False);begin=time.monotonic();cpu=time.process_time()
    def deadline(signum,frame):raise TimeoutError('Audit1200s')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(1200)
    write(OUT/'FROZEN.json',dict(source_sha256=sha(Path(__file__)),protocol_sha256=PROTOCOL_SHA,CPUs=sorted(os.sched_getaffinity(0)),
        CUDA_visible=os.environ['CUDA_VISIBLE_DEVICES'],tolerance=TOL,wall_cap_seconds=1200,RSS_cap_bytes=4*1024**3,
        output_cap_bytes=64*1024**2,NN=0,optimizer_updates=0,TRAIN_affine_refits=0,all_intermediate_NN_replays=False))
    try:
        inv=read(INPUT);blocks=read(MASK)['blocks'];summary=read(ROOT/'SUMMARY.json');root_end=read(ROOT/'COMPLETED.json')
        need(root_end['summary_sha256']==sha(ROOT/'SUMMARY.json'),'Final summary binding')
        keys=[str(s)+'_'+u for s in p['seeds'] for u in p['subjects']]
        need({q.name for q in (ROOT/'fits').iterdir() if q.is_dir()}==set(keys),'Exact147 directories')
        targets={};cases=[];totals={};validation={};scores_per_seed={};elapsed=[];exit_wall=[]
        for seed in p['seeds']:
            origin=D34/'fits'/('HQ_seed'+str(seed));inherit=p['inherit'][str(seed)]
            need(sha(origin/'SELECTED.pt')==inherit['artifacts']['SELECTED.pt']['sha256'],'Inherited HQ checkpoint bytes')
            need(sha(origin/'SELECTED_CACHE.npz')==inherit['artifacts']['SELECTED_CACHE.npz']['sha256'],'Inherited HQ cache bytes')
            original=torch.load(origin/'SELECTED.pt',map_location='cpu',weights_only=True)['model']
            with np.load(origin/'TRAIN_AFFINE.npz',allow_pickle=False) as affine:a,b=float(affine['a']),float(affine['b'])
            need(math.isfinite(a) and math.isfinite(b) and a>0,'Existing legal TRAIN scale, no refit')
            with np.load(origin/'SELECTED_CACHE.npz',allow_pickle=False) as shared:
                shared_predictions={r['subject']:shared['pred_'+str(i)].copy()*a+b for i,r in enumerate(inv['phases']['val'])}
            for subject in p['subjects']:
                key=str(seed)+'_'+subject;f=ROOT/'fits'/key;expected=p['per_subject_budget'][subject]
                end=read(f/'COMPLETED.json');ex=read(f/'EXIT.json');start=read(f/'STARTED.json');pre=read(f/'PREIMPORT.json');parent=read(f/'PARENT_PROCESS.json')
                for item in [end['process'],start,pre,parent]:
                    need(all(item[k]==ex[k] for k in ['PID','UID','startticks']),'Actual child identity')
                need(ex['exit_code']==0 and ex['true_Popen_wait'] and end['passed'],'Successful authentic child')
                need(end['seed']==seed and end['subject']==subject and end['protocol_sha256']==PROTOCOL_SHA,'Case protocol identity')
                need(start['protocol_sha256']==pre['protocol_sha256']==PROTOCOL_SHA,'Actual running source identity')
                need(start['CPU_affinity']==pre['CPU_affinity']==list(range(parent['slot']*4,parent['slot']*4+4)),'Actual4CPU slot')
                need(start['GPU']==pre['GPU']==p['GPUs'][parent['slot']%2],'Actual assigned GPU')
                selected=read(f/'SELECTED.json');first=read(f/'EPOCH_MINUS1.json');sv=read(f/'SELECTED_VAL.json')
                for name,field in [('SELECTED.pt','checkpoint_sha256'),('SELECTED_CACHE.npz','cache_sha256')]:
                    digest=sha(f/name);need(digest==selected[field],'Selected byte identity')
                    need(digest==end['selected_checkpoint_sha256' if name.endswith('.pt') else 'selected_cache_sha256'],'Completion byte identity')
                current_stat=(f/'CURRENT.pt').stat();current_sha=sha(f/'CURRENT.pt')
                cur=torch.load(f/'CURRENT.pt',map_location='cpu',weights_only=True);sel=torch.load(f/'SELECTED.pt',map_location='cpu',weights_only=True)
                after=(f/'CURRENT.pt').stat();need((current_stat.st_size,current_stat.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Stable completed CURRENT')
                history=[read(f/('EPOCH_'+str(i).zfill(3)+'.json')) for i in range(end['epochs'])]
                need(history==cur['history'],'Every saved epoch matches CURRENT')
                best,best_r,stale=selection(first,history,expected['updates']);epochs=len(history);updates=epochs*expected['updates']
                need(end['updates']==cur['updates']==updates and cur['epoch']==epochs-1 and cur['next_step']==expected['updates'],'Actual terminal cursor')
                need(cur['final'] and cur['stale']==stale and selected['final'],'Terminal final flags')
                need(cur['best_epoch']==selected['epoch']==sel['epoch']==end['selected_epoch']==best,'Strict selected epoch')
                prefix=0 if best==-1 else (best+1)*expected['updates']
                need(cur['best_prefix_updates']==selected['updates']==sel['updates']==end['selected_prefix_updates']==prefix,'Selected prefix update count')
                for state in [cur,sel]:
                    need(state['seed']==seed and state['subject']==subject and state['protocol_sha256']==PROTOCOL_SHA,'Checkpoint case identity')
                    need(state['initial_D34']==inherit and state['fixed_transforms']==p['fixed_transform_identities'],'Frozen shared transforms')
                    need(not state['resume_allowed'],'Fresh-only state')
                    model_state(state['network'],original,'Full HQ')
                if best==-1:need(all(torch.equal(sel['network'][k],original[k]) for k in original),'Minus1 selected equals shared initializer')
                if best==epochs-1:need(all(torch.equal(sel['network'][k],cur['network'][k]) for k in original),'Last selected equals current weights')
                opt=cur['optimizer'];need(len(opt['param_groups'])==1,'One original optimizer group');group=opt['param_groups'][0]
                ids=group['params'];need(len(ids)==len(original) and set(ids)==set(opt['state']),'All HQ parameter states')
                for ident,(name,value) in zip(ids,cur['network'].items()):
                    st=opt['state'][ident];need(int(st['step'])==updates,'Every actual Adam step')
                    for moment in ['exp_avg','exp_avg_sq']:
                        need(st[moment].shape==value.shape and st[moment].dtype==value.dtype and bool(st[moment].isfinite().all()),'Finite matched Adam '+moment)
                    need(bool((st['exp_avg_sq']>=0).all()),'Nonnegative second moments')
                scheduler_terminal(cur['scheduler'],group,epochs,expected['spans'],expected['updates'])
                rng=cur['RNG'];need(len(rng['numpy'])==5 and rng['numpy'][1].numel()==624 and rng['torch'].dtype==torch.uint8 and rng['CUDA'].dtype==torch.uint8,'Saved RNG material, not continuation proof')
                mapping={'physical512_spans':'spans','nominal_target_points':'nominal_target_presentations','valid_target_points':'valid_target_presentations',
                    'native320_windows':'native320_windows','tail320_windows':'tail320_windows'}
                one={k:expected[v] for k,v in mapping.items()};one.update(native320_input_sample_times=expected['native320_windows']*320,native_forward_calls=expected['updates'])
                for row in history:
                    need(row['complete_pass_accounting']==one,'Each epoch exact original target/input budget')
                    need(math.isfinite(row['TRAIN_objective_window_weighted_batch_loss']),'Finite saved online objective only')
                need(cur['training']==end['training']=={k:v*epochs for k,v in one.items()},'Actual complete training ledger')
                vals=[r for r in inv['phases']['val'] if r['subject']==subject];need(len(vals)==1,'Own single VAL');row=vals[0]
                q=row['common_samples']//320;vone=dict(native320_windows=q,native_forward_calls=(q+63)//64,native320_input_sample_times=q*320)
                need(cur['validation']==end['validation']=={k:v*(epochs+1) for k,v in vone.items()},'Minus1 and every epoch validation cost')
                allowed={r['record'] for r in inv['personal_train'][subject]+vals}
                need(cur['record_reads']==end['actual_record_reads'] and set(cur['record_reads'])==allowed and len(cur['record_reads'])==len(allowed),'Own TRAIN and VAL access set')
                need(set(end['source_dtypes'])==allowed,'Only the complete allowed dtype ledger')
                need(all(v=={'EEG':'float64','target':'float64'} for v in end['source_dtypes'].values()),'Original source precision')
                if row['record'] not in targets:
                    target=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)
                    targets[row['record']]=np.asarray(target[:row['common_samples']],dtype=np.float64)
                target=targets[row['record']]
                with np.load(f/'SELECTED_CACHE.npz',allow_pickle=False) as cache:
                    need(cache.files==['prediction'],'Selected physical cache schema');wave=cache['prediction'].copy()
                computed=score(wave,target,row,blocks);initial=score(shared_predictions[subject],target,row,blocks)
                with (f/'SELECTED_BLOCKS.csv').open(newline='') as stream:csvrows=list(csv.DictReader(stream))
                compare_blocks(csvrows,computed['blocks'],'Final CSV')
                for actual,label in [(sv,'Selected JSON'),(selected['metrics'],'Selected receipt'),(cur['best_metrics'],'CURRENT best')]:
                    compare_blocks(actual['blocks'],computed['blocks'],label)
                    for metric in ['r','MSE']:close(actual[metric],computed[metric],label+' macro')
                # Only old shared cache exists for a nonselected initial state.
                # Respect its pre-frozen reproduction tolerance; do not invent a
                # tighter NN replay claim from unavailable initial predictions.
                baseline_tol=p['incumbent_block_absolute_tolerance']
                compare_blocks(first['blocks'],initial['blocks'],'Initial inherited scores',baseline_tol,'baseline')
                need(first['passed'] and first['epoch']==-1 and first['updates']==0,'Required original minus1')
                need(first['prediction_max_abs']<=p['incumbent_prediction_absolute_tolerance'] and all(v<=p['incumbent_block_absolute_tolerance'] for v in first['block_max_abs'].values()),'Pre-frozen initial tolerance')
                for metric in ['r','MSE']:
                    close(first[metric],initial[metric],'Initial '+metric,baseline_tol,'baseline')
                    close(end['initial_'+metric],first[metric],'Completed actual minus1')
                    close(end['selected_'+metric],computed[metric],'Completed selected')
                    close(end['delta_'+metric],computed[metric]-first[metric],'Completed delta')
                close(computed['r'],best_r,'Chosen strict best score')
                need(end['personal_or_VAL_scale_fits']==0 and end['old_test_or_external_reads']==0 and not end['engineering_initializer_reused'],'No broadened scientific scope')
                need((f/'CURRENT.pt').stat().st_size==end['CURRENT_bytes'] and (f/'SELECTED.pt').stat().st_size==end['SELECTED_bytes'] and (f/'SELECTED_CACHE.npz').stat().st_size==end['selected_cache_bytes'],'Actual artifact sizes')
                need(end['RSS_peak']<=p['worker_RSS_cap'] and end['CUDA_peak_reserved']<=p['worker_GPU_cap'],'Actual recorded memory budgets')
                need(end['wall_seconds']>0 and end['CPU_seconds']>=0 and ex['wall_seconds']>=end['wall_seconds'],'Actual timing scopes')
                for k,v in cur['training'].items():totals[k]=totals.get(k,0)+v
                for k,v in cur['validation'].items():validation[k]=validation.get(k,0)+v
                elapsed.append(end);exit_wall.append(ex['wall_seconds'])
                cases.append(dict(seed=seed,subject=subject,story=row['story'],epochs=epochs,updates=updates,selected_epoch=best,
                    blocks=len(computed['blocks']),initial_r=first['r'],initial_MSE=first['MSE'],inherited_cache_r=initial['r'],inherited_cache_MSE=initial['MSE'],selected_r=computed['r'],selected_MSE=computed['MSE'],
                    CURRENT_sha256=current_sha,SELECTED_sha256=end['selected_checkpoint_sha256'],cache_sha256=end['selected_cache_sha256']))
                del cur,sel,opt,group,st,wave
                resource_guard()
            del original,shared_predictions
        need(len(cases)==147 and sum(x['blocks'] for x in cases)==2256,'All147/2256 independently scored')
        need(summary['training']==totals and summary['validation']==validation,'Complete summed costs')
        need(summary['updates']==sum(x['updates'] for x in cases)<=22415400 and summary['epochs']==sum(x['epochs'] for x in cases),'Complete update/epoch totals')
        for seed in p['seeds']:
            group=[x for x in cases if x['seed']==seed];saved=next(x for x in summary['seeds'] if x['seed']==seed)
            need(len(group)==saved['people']==49 and saved['updates']==sum(x['updates'] for x in group),'All49 seed ledger')
            need(saved['fallback_minus1']==sum(x['selected_epoch']==-1 for x in group),'All initial fallbacks')
            for metric in ['initial_r','initial_MSE','selected_r','selected_MSE']:
                close(saved[metric],math.fsum(x[metric] for x in group)/49,'Seed '+metric)
        for metric in ['r','MSE']:close(summary['mean_'+metric],math.fsum(x['selected_'+metric] for x in cases)/147,'All-person mean')
        close(summary['fit_body_worker_seconds'],math.fsum(x['wall_seconds'] for x in elapsed),'Worker body cost',1e-6,'time')
        close(summary['fit_CPU_seconds'],math.fsum(x['CPU_seconds'] for x in elapsed),'Worker CPU cost',1e-6,'time')
        close(summary['Popen_wait_worker_seconds'],math.fsum(exit_wall),'Actual wait cost',1e-6,'time')
        with (OUT/'CASE_AUDIT.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,list(cases[0]));writer.writeheader();writer.writerows(cases)
        resource_guard()
        result=dict(passed=True,scope='Independent saved-state plus original-target/cache scores, not EEG or all-intermediate NN replay',
            source_sha256=sha(Path(__file__)),protocol_sha256=PROTOCOL_SHA,cases=147,blocks=2256,checks=CHECKS,
            max_scalar_abs=MAX_DIFF,max_differences_by_scope=DIFFS,fixed_selected_score_tolerance=TOL,
            inherited_baseline_tolerance=p['incumbent_block_absolute_tolerance'],initial_NN_replay=False,
            NN=0,optimizer_updates=0,TRAIN_affine_refits=0,
            engineering_updates_separate=4,required_inherited_HQ_updates_separate=18000,required_inherited_scale_solves=3,
            actual_updates=summary['updates'],actual_epochs=summary['epochs'],fallback_minus1=sum(x['selected_epoch']==-1 for x in cases),
            mean_r=summary['mean_r'],mean_MSE=summary['mean_MSE'],CASE_AUDIT_sha256=sha(OUT/'CASE_AUDIT.csv'),
            wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        write(OUT/'COMPLETED.json',result);signal.alarm(0);print(json.dumps(result))
    except BaseException:
        import traceback
        write(OUT/'FAILURE.json',dict(error=traceback.format_exc(),checks=CHECKS,NN=0,optimizer_updates=0));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();m=parser.add_mutually_exclusive_group(required=True)
    m.add_argument('--synthetic',action='store_true');m.add_argument('--check-completion',action='store_true');m.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.check_completion:
        ok,detail=completion_gate();print(json.dumps(dict(ready=ok,details=detail,scientific_payload_imported=False,NN=0,optimizer_updates=0)))
    elif args.synthetic:print(json.dumps(synthetic()))
    else:run()
