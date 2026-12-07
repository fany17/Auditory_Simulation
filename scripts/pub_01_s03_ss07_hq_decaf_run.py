"""D34 formal nine-fit orchestration. Fresh-start-only, no author mains/test."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')
PYTHON=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
GPUS=['GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba']
ROLES=['HQ','DECAF_EEG','DECAF_FULL'];SEEDS=[1024,2026,31415];GIB=1024**3
FILES=['pub_01_s03_ss07_hq_decaf'+suffix+'.py' for suffix in ['_run','_model','_data','_eval']]
PROTOCOL=ROOT/'PROTOCOL_V02.json'
FROZEN=ROOT/'FROZEN_V02.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()


def write(path,value,live=False):
    path=Path(path)
    if not path.is_relative_to(ROOT):raise RuntimeError('D34 new root writes only')
    temp=path.with_suffix(path.suffix+'.writing') if live else path
    with temp.open('w' if live else 'x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if live:os.replace(temp,path)


def identity(pid):
    p=Path('/proc')/str(pid);s=(p/'stat').read_text();fields=s[s.rindex(')')+2:].split()
    return dict(PID=pid,UID=p.stat().st_uid,startticks=int(fields[19]))


def protocol():
    p=json.loads(PROTOCOL.read_text())
    frozen=json.loads(FROZEN.read_text())
    if sha(PROTOCOL)!=frozen['protocol_sha256']:raise RuntimeError('Protocol binding')
    for path,digest in p['source_files'].items():
        if sha(path)!=digest:raise RuntimeError('Source/asset binding '+path)
    for path,stamp in p['array_stamps'].items():
        s=Path(path).stat()
        if dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)!=stamp:raise RuntimeError('Existing signal asset stamp changed '+path)
    return p


def prepare():
    if not json.loads((ROOT/'engineering_v01/COMPLETED.json').read_text())['passed']:raise RuntimeError('Engineering required')
    if not json.loads((ROOT/'loss_correction_v02/COMPLETED.json').read_text())['passed']:raise RuntimeError('PCC correction required')
    if not json.loads((ROOT/'geometry_check_v01/COMPLETED.json').read_text())['passed']:raise RuntimeError('Scoring/cache/calibration geometry required')
    sources={str(Path(__file__).parent/name):sha(Path(__file__).parent/name) for name in FILES}
    old=json.loads((ROOT/'ENGINEERING_PROTOCOL_V01.json').read_text())
    for path,digest in old['source_files'].items():
        if '/input_v01/' not in path:sources[path]=digest
    for path in [ROOT/'COORDINATOR_EXECUTION_DECISION_FORMAL.md',ROOT/'engineering_v01/TRAIN_NORM.npz',ROOT/'engineering_v01/COMPLETED.json',ROOT/'loss_correction_v02/COMPLETED.json',ROOT/'geometry_check_v01/COMPLETED.json',
        ROOT.parent/'s03_personal_transformer_control_20261118/INPUTS.json',
        Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')]:
        sources[str(path)]=sha(path)
    jobs=[dict(role=role,seed=seed,key=role+'_seed'+str(seed)) for role in ROLES for seed in SEEDS]
    original=json.loads((ROOT.parent/'s03_personal_transformer_control_20261118/INPUTS.json').read_text())
    paths={r[k] for phase in ['train','val'] for r in original['phases'][phase] for k in ['eeg_path','envelope_path']}
    stamps={path:dict(bytes=Path(path).stat().st_size,mtime_ns=Path(path).stat().st_mtime_ns) for path in sorted(paths)}
    train_forecast_calls=sum(math.ceil((r['common_samples']//224-1)/64) for r in original['phases']['train'])
    value=dict(task='PUB-01-S03_SS07',status='FROZEN_PENDING_EXECUTION_REVIEW',patient_data='FORBIDDEN',
        source_files=sources,jobs=jobs,HQ_epochs=1000,HQ_validation_every=10,DECAF_epoch_cap=10,DECAF_patience=3,
        array_stamps=stamps,array_binding='existing OS size/mtime only, no new raw-array hashing',
        HQ_steps_per_epoch=6,DECAF_steps_per_epoch=4235,update_cap=272100,
        raw_target_presentations_cap=4011417600,TRAIN_records=426,VAL_records=49,VAL_blocks=752,valid_VAL_points=2887631,
        normalized_statistics=str(ROOT/'engineering_v01/TRAIN_NORM.npz'),
        old_test_or_external_reads=0,GPUs=GPUS,max_workers=2,CPU_per_worker=4,RAM_per_worker=32*GIB,GPU_per_worker=32*GIB,
        new_root_cap=8*GIB,SATA_reserve=64*GIB,fit_wall_cap=8*3600,queue_wall_cap=48*3600,
        TF32=False,AMP=False,float32_model=True,float64_final_outputs=True,source_dtype_normalization=True,
        resume_allowed=False,raw_EEG_sample_shift=0,
        posttraining_EEG_windows_cap=4403757,posttraining_EEG_calls_cap=78891,
        posttraining_forecaster_windows_cap=753312,closed_form_TRAIN_calibrations=9,
        posttraining_forecaster_calls_cap=3*train_forecast_calls+33*239,
        outputs_arrays_and_parameters_server_only=True)
    write(PROTOCOL,value);write(FROZEN,dict(protocol_sha256=sha(PROTOCOL)))
    print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),jobs=len(jobs))))


def launch():
    p=protocol()
    if not (ROOT/'EXECUTION_REVIEW.json').exists():raise RuntimeError('Concrete implementation review required')
    review=json.loads((ROOT/'EXECUTION_REVIEW.json').read_text())
    if not review.get('passed') or review.get('protocol_sha256')!=sha(PROTOCOL):raise RuntimeError('Execution review binding')
    if (ROOT/'SUPERVISOR_PROCESS.json').exists():raise RuntimeError('No duplicate/restart queue')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=10)
    if any(gpu in clients for gpu in GPUS):raise RuntimeError('Existing GPU compute client')
    if shutil.disk_usage(ROOT).free<p['SATA_reserve']+p['new_root_cap']:raise RuntimeError('SATA admission')
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'supervise'],stdout=(ROOT/'SUPERVISOR.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
    ident=identity(child.pid);write(ROOT/'SUPERVISOR_PROCESS.json',ident);print(json.dumps(ident))


def tree_bytes():
    total=0
    for path in ROOT.rglob('*'):
        try:
            if path.is_file():total+=path.stat().st_size
        except FileNotFoundError:pass
    return total


def supervise():
    p=protocol();pending=p['jobs'].copy();active={};completed=[];started=time.monotonic()
    try:
        while pending or active:
            for slot,item in list(active.items()):
                proc,job,begin,ident=item
                if proc.poll() is not None:
                    code=proc.wait();write(ROOT/'fits'/job['key']/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
                    if code!=0:raise RuntimeError('Job failed '+job['key'])
                    completed.append(job['key']);del active[slot]
                elif time.monotonic()-begin>p['fit_wall_cap']:raise RuntimeError('Fit wall cap '+job['key'])
                else:
                    try:
                        status=(Path('/proc')/str(proc.pid)/'status').read_text()
                        rss=int(next(s.split()[1] for s in status.splitlines() if s.startswith('VmRSS:')))*1024
                    except (FileNotFoundError,StopIteration):
                        proc.poll()  # exit race; next pass performs the same normal Popen.wait path
                        continue
                    if rss>p['RAM_per_worker']:raise RuntimeError('RSS cap '+job['key'])
            if tree_bytes()>p['new_root_cap'] or shutil.disk_usage(ROOT).free<p['SATA_reserve']:raise RuntimeError('Storage cap')
            if time.monotonic()-started>p['queue_wall_cap']:raise RuntimeError('Queue wall cap')
            for slot in range(2):
                if slot in active or not pending:continue
                job=pending.pop(0);folder=ROOT/'fits'/job['key'];folder.mkdir(parents=True,exist_ok=False)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPUS[slot],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MPLCONFIGDIR=str(ROOT/'mpl_config'))
                cmd=[str(PYTHON),str(Path(__file__)),'fit','--role',job['role'],'--seed',str(job['seed']),'--slot',str(slot)]
                child=subprocess.Popen(cmd,env=env,stdout=(folder/'WORKER.log').open('xb'),stderr=subprocess.STDOUT)
                ident=identity(child.pid);write(folder/'PARENT_OBSERVED_PROCESS.json',ident);active[slot]=(child,job,time.monotonic(),ident)
            write(ROOT/'QUEUE_STATE.json',dict(completed=completed,pending=[j['key'] for j in pending],active={str(s):dict(**a[3],key=a[1]['key']) for s,a in active.items()}),live=True)
            if active:time.sleep(2)
        summaries=[]
        for job in p['jobs']:summaries.append(json.loads((ROOT/'fits'/job['key']/'COMPLETED.json').read_text()))
        if sum(s['updates'] for s in summaries)>p['update_cap']:raise RuntimeError('Formal update budget')
        totals={key:sum(s['prediction_counts'][key] for s in summaries) for key in summaries[0]['prediction_counts']}
        for key,cap in [('EEG_windows',p['posttraining_EEG_windows_cap']),('EEG_calls',p['posttraining_EEG_calls_cap']),('forecaster_windows',p['posttraining_forecaster_windows_cap']),('forecaster_calls',p['posttraining_forecaster_calls_cap'])]:
            if totals[key]>cap:raise RuntimeError('Total prediction budget '+key)
        training_totals={key:sum(s['training_counts'][key] for s in summaries) for key in summaries[0]['training_counts']}
        if training_totals['supervised_current_target_points']>p['raw_target_presentations_cap']:raise RuntimeError('Training presentation cap')
        write(ROOT/'COMPLETED.json',dict(passed=True,neural_fits=len(summaries),TRAIN_optimizer_updates=sum(s['updates'] for s in summaries),
            closed_form_calibrations=9,jobs=summaries,wall_seconds=time.monotonic()-started,
            prediction_counts=totals,training_counts=training_totals,protocol_sha256=sha(PROTOCOL),old_test_or_external_reads=0))
        write(ROOT/'SUPERVISOR_EXIT.json',dict(passed=True,exit_code=0,all_true_Popen_wait=True))
    except BaseException:
        reason=traceback.format_exc()
        for proc,job,begin,ident in active.values():
            if proc.poll() is None:proc.terminate()
        exits=[]
        for proc,job,begin,ident in active.values():exits.append(dict(**ident,key=job['key'],exit_code=proc.wait(),true_Popen_wait=True))
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=reason,exits=exits,automatic_retry=False));raise


def fit(role,seed,slot):
    p=protocol();cpus=list(range(slot*4,slot*4+4));os.sched_setaffinity(0,cpus)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPUS[slot] or sorted(os.sched_getaffinity(0))!=cpus:raise RuntimeError('Bound worker identity')
    folder=ROOT/'fits'/(role+'_seed'+str(seed));ident=identity(os.getpid())
    write(folder/'PREIMPORT.json',dict(**ident,CPU_affinity=cpus,GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=sha(PROTOCOL)))
    import random
    import resource
    import numpy as np
    import torch
    import pub_01_s03_ss07_hq_decaf_model as m
    import pub_01_s03_ss07_hq_decaf_data as d
    import pub_01_s03_ss07_hq_decaf_eval as e
    torch.set_num_threads(4);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.cuda.set_per_process_memory_fraction(p['GPU_per_worker']/torch.cuda.get_device_properties(0).total_memory)
    model=m.build(role,seed).cuda();opt=m.optimizer(model,role)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,50,.9) if role=='HQ' else None
    norm=d.load_norm(p['normalized_statistics']);phases=d.manifest()['phases'];train=d.Signals(phases['train']);val=d.Signals(phases['val']);grid=d.Grid(phases['train'],role)
    steps=grid.total//64;expected=p['HQ_steps_per_epoch'] if role=='HQ' else p['DECAF_steps_per_epoch']
    if steps!=expected:raise RuntimeError('Actual loader step count')
    generator=torch.Generator().manual_seed(seed+1000003);crop=random.Random(seed+2000003)
    start=time.monotonic();cpu=time.process_time();updates=0;best=float('-inf');bad=0;selected_epoch=None;seen=set();all_counts=e.empty_counts();hist=[];selected_metrics=None;last_metrics=None
    write(folder/'STARTED.json',dict(**ident,role=role,seed=seed,GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=cpus,
        protocol_sha256=sha(PROTOCOL),model_parameters=sum(v.numel() for v in model.parameters()),resume_allowed=False))
    def accumulate(counts):
        for key,value in counts.items():all_counts[key]+=value
    def snapshot(epoch,order,cursor):
        name,keys,pos,gauss,cached=np.random.get_state()
        return dict(role=role,seed=seed,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,updates=updates,
            scheduler=scheduler.state_dict() if scheduler else dict(step=updates,lr=opt.param_groups[0]['lr']),
            torch_rng=torch.get_rng_state(),CUDA_rng=torch.cuda.get_rng_state(),numpy_rng=(name,torch.from_numpy(keys.astype(np.int64)),pos,gauss,cached),
            python_rng=random.getstate(),crop_rng=crop.getstate(),shuffle_generator=generator.get_state(),order=order,cursor=cursor,
            seen_TRAIN_records=sorted(seen),protocol_sha256=sha(PROTOCOL),resume_allowed=False)
    def save_state(path,state):
        temp=path.with_suffix('.pt.writing');torch.save(state,temp);os.replace(temp,path)
    def validation():
        predictions={};raws={};count=e.empty_counts()
        for row in phases['val']:
            pred,raw=e.predict_record(model,role,row,val,norm,count);predictions[row['record']]=pred
            if role=='DECAF_FULL':raws[row['record']]=raw
        accumulate(count);return predictions,raws,e.score(phases['val'],predictions,val,role)[0]
    cap=1000 if role=='HQ' else 10
    for epoch in range(1,cap+1):
        model.train();order=torch.randperm(grid.total,generator=generator);loss_total=0.;constants=0;epoch_start=time.monotonic()
        for step in range(steps):
            batch=grid.batch(order[step*64:(step+1)*64].tolist(),train,norm,crop,'cuda');seen.update(batch['record_visits']);constants+=batch['constant_target_windows']
            opt.zero_grad(set_to_none=True);pred=m.train_forward(model,role,batch['x'],batch['subject'],batch['teacher']);loss=m.loss(pred,batch['target'],role)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite formal loss')
            loss.backward()
            if not torch.stack([torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None]).all():raise RuntimeError('Nonfinite formal gradient')
            opt.step();updates+=1;loss_total+=loss.item()
            if role!='HQ':m.update_noam(opt,updates,steps)
            if updates%100==0:write(folder/'PROGRESS.json',dict(role=role,seed=seed,epoch=epoch,step=step+1,updates=updates,wall_seconds=time.monotonic()-start),live=True)
        if scheduler:scheduler.step()
        item=dict(epoch=epoch,updates=updates,TRAIN_loss_mean_batches=loss_total/steps,constant_target_windows=constants,TRAIN_wall_seconds=time.monotonic()-epoch_start,lr_after_epoch=opt.param_groups[0]['lr'])
        validate=(role!='HQ' or epoch%10==0)
        if validate:
            predictions,raws,metrics=validation();item['VAL']=metrics;last_metrics=metrics
            state=snapshot(epoch,order,steps*64);save_state(folder/'CURRENT.pt',state)
            if metrics['r']>best:
                best=metrics['r'];bad=0;selected_epoch=epoch;selected_metrics=metrics;save_state(folder/'SELECTED.pt',state)
                payload={}
                for i,row in enumerate(phases['val']):
                    payload['pred_'+str(i)]=predictions[row['record']]
                    if role=='DECAF_FULL':payload['raw_'+str(i)]=raws[row['record']]
                temp=folder/'SELECTED_CACHE.writing.npz';np.savez(temp,**payload);os.replace(temp,folder/'SELECTED_CACHE.npz')
                write(folder/'SELECTED.json',dict(role=role,seed=seed,epoch=epoch,updates=updates,metrics=metrics,
                    checkpoint_sha256=sha(folder/'SELECTED.pt'),cache_sha256=sha(folder/'SELECTED_CACHE.npz')),live=True)
            else:bad+=1
        hist.append(item);write(folder/'HISTORY.json',hist,live=True)
        if role!='HQ' and bad>=3:break
    if seen!={r['record'] for r in phases['train']}:raise RuntimeError('Actual training record coverage')
    selected=torch.load(folder/'SELECTED.pt',map_location='cpu',weights_only=False)
    if selected['role']!=role or selected['seed']!=seed or selected['protocol_sha256']!=sha(PROTOCOL):raise RuntimeError('Selected identity')
    model.load_state_dict(selected['model'],strict=True);model.eval();cal_counts=e.empty_counts()
    affine,cal_receipt=e.calibrate(model,role,phases['train'],train,norm,cal_counts);accumulate(cal_counts)
    np.savez(folder/'TRAIN_AFFINE.npz',a=np.array(affine[0]),b=np.array(affine[1]))
    write(folder/'CALIBRATION_RECEIPT.json',dict(**cal_receipt,selected_checkpoint_sha256=sha(folder/'SELECTED.pt'),parameters_path=str(folder/'TRAIN_AFFINE.npz'),parameters_sha256=sha(folder/'TRAIN_AFFINE.npz')))
    with np.load(folder/'SELECTED_CACHE.npz',allow_pickle=False) as f:
        predictions={row['record']:f['pred_'+str(i)].copy() for i,row in enumerate(phases['val'])}
        raw_cache={row['record']:f['raw_'+str(i)].copy() for i,row in enumerate(phases['val'])} if role=='DECAF_FULL' else {}
    final_rules={}
    for mode in ['original','prior0','reverse'] if role=='DECAF_FULL' else ['original']:
        values=predictions
        if mode!='original':
            count=e.empty_counts();values={row['record']:e.from_raw(model,raw_cache[row['record']],count,mode).reshape(-1) for row in phases['val']};accumulate(count)
            np.savez(folder/(mode+'_CACHE.npz'),**{'pred_'+str(i):values[row['record']] for i,row in enumerate(phases['val'])})
        summary,blocks,people,stories=e.score(phases['val'],values,val,role,affine)
        if mode=='original' and abs(summary['r']-selected_metrics['r'])>1e-8:raise RuntimeError('Positive global affine changed physical r beyond1e-8')
        native=e.native_scores(phases['val'],values,val,role);summary['native_person_macro_r']=float(np.mean([r['native_window_mean_r'] for r in native]))
        e.csv_write(folder/(mode+'_BLOCKS.csv'),blocks);e.csv_write(folder/(mode+'_PEOPLE.csv'),people);e.csv_write(folder/(mode+'_STORIES.csv'),stories);e.csv_write(folder/(mode+'_NATIVE.csv'),native)
        final_rules[mode]=summary
    expected_windows=(75733+(100 if role=='HQ' else len(hist))*9142) if role=='HQ' else 108233+len(hist)*13076
    if all_counts['EEG_windows']!=expected_windows:raise RuntimeError('Exact posttraining expert prediction windows')
    expected_calls=1343+100*163 if role=='HQ' else 1937+len(hist)*239
    if all_counts['EEG_calls']!=expected_calls:raise RuntimeError('Exact posttraining EEG calls')
    expected_forecast=107807+(len(hist)+1)*13027 if role=='DECAF_FULL' else 0
    expected_forecast_calls=sum(math.ceil((r['common_samples']//224-1)/64) for r in phases['train'])+(len(hist)+1)*239 if role=='DECAF_FULL' else 0
    if all_counts['forecaster_windows']!=expected_forecast or all_counts['forecaster_calls']!=expected_forecast_calls:raise RuntimeError('Exact posttraining forecaster counts')
    if all_counts['dynamic_gate_calls']!=expected_forecast_calls or all_counts['dynamic_gate_windows']!=expected_forecast:raise RuntimeError('Exact dynamic gate counts')
    training_counts=dict(EEG_calls=updates,EEG_windows=updates*64,EEG_time_points=updates*64*(320 if role=='HQ' else 224),
        supervised_current_target_points=updates*64*(320 if role=='HQ' else 224),
        teacher_raw_minmax_target_points=updates*64*224 if role=='DECAF_FULL' else 0,
        teacher_context_target_points=updates*64*192 if role=='DECAF_FULL' else 0,
        forecaster_calls=updates if role=='DECAF_FULL' else 0,forecaster_windows=updates*64 if role=='DECAF_FULL' else 0,
        dynamic_gate_calls=updates if role=='DECAF_FULL' else 0,dynamic_gate_windows=updates*64 if role=='DECAF_FULL' else 0)
    if updates!=len(hist)*steps or updates>(6000 if role=='HQ' else 42350):raise RuntimeError('Exact training budget')
    write(folder/'CACHE_MANIFEST.json',dict(role=role,seed=seed,rows=[{k:r[k] for k in ['record','subject','story','record_id','common_samples']} for r in phases['val']],
        selected_sha256=sha(folder/'SELECTED.pt'),source_files=p['source_files'],precision='physical predictions float64, raw sigmoid cache float32',norm_path=p['normalized_statistics']))
    write(folder/'COMPLETED.json',dict(passed=True,role=role,seed=seed,epochs=len(hist),updates=updates,selected_epoch=selected_epoch,
        rules=final_rules,selected_uncalibrated=selected_metrics,last_uncalibrated=last_metrics,
        prediction_counts=all_counts,training_counts=training_counts,closed_form_calibrations=1,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_allocated=torch.cuda.max_memory_allocated(),CUDA_peak_reserved=torch.cuda.max_memory_reserved(),
        TRAIN_read_records=len(train.reads),VAL_read_records=len(val.reads),seen_TRAIN_records=len(seen),old_test_or_external_reads=0,
        protocol_sha256=sha(PROTOCOL),resume_allowed=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','fit']);parser.add_argument('--role',choices=ROLES);parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--slot',type=int,choices=[0,1]);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.resume:raise RuntimeError('D34 fresh-start-only; reject before model imports')
    if args.action=='fit':fit(args.role,args.seed,args.slot)
    else:{'prepare':prepare,'launch':launch,'supervise':supervise}[args.action]()
