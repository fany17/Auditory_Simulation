"""D35 one fresh personal HQ, fixed shared transforms, original ordered grid."""
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch

import pub_01_s03_ss07_personal_hq as d
import pub_01_s03_ss07_personal_hq_core as c
import pub_01_s03_ss07_personal_hq_engineering as g


def clone(model):return {k:v.detach().cpu().clone() for k,v in model.network.state_dict().items()}


def csv_write(path,rows):
    with path.open('x',newline='') as f:writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)


def fit(seed,subject,slot):
    p=d.formal_protocol();key=str(seed)+'_'+subject;folder=d.ROOT/'fits'/key
    ident=d.identity(os.getpid());registered=d.read(folder/'PARENT_PROCESS.json')
    if any(ident[k]!=registered[k] for k in ['PID','UID','startticks']):raise RuntimeError('Registered actual worker')
    if seed not in p['seeds'] or subject not in p['subjects']:raise RuntimeError('Only frozen personal matrix')
    if os.environ['CUDA_VISIBLE_DEVICES']!=p['GPUs'][slot%2] or sorted(os.sched_getaffinity(0))!=list(range(slot*4,slot*4+4)):raise RuntimeError('Bound science worker')
    begin=time.monotonic();cpu=time.process_time();g.configure(seed,p['worker_GPU_cap'])
    inv=c.read(c.INPUT);rows=inv['personal_train'][subject];vals=[r for r in inv['phases']['val'] if r['subject']==subject]
    if len(vals)!=1 or any(r['phase']!='train' or r['subject']!=subject for r in rows):raise RuntimeError('Own frozen TRAIN/VAL only')
    val=vals[0];model=c.Strong(seed,subject,'cuda');signals=c.Signals(rows+[val],model,'cuda');grid=c.Grid(rows)
    expected=p['per_subject_budget'][subject]
    if (grid.windows,grid.batches)!=(expected['spans'],expected['updates']):raise RuntimeError('Original personal steps')
    # Realize each worker's complete own-data cache before progressive admission.
    for row in rows:signals.get(row)
    opt=torch.optim.AdamW(model.network.parameters(),lr=1e-5,weight_decay=.01)
    author=c.load('d35_fixed_cosine',c.SCHEDULER_SOURCE)
    sched=author.CyclicLRWithRestarts(opt,batch_size=8,epoch_size=grid.windows,restart_period=10,t_mult=1.2,policy='cosine',min_lr=1e-7)
    counters={k:0 for k in ['physical512_spans','nominal_target_points','valid_target_points','native320_windows','native320_input_sample_times','native_forward_calls','tail320_windows']}
    validation=dict(native_forward_calls=0,native320_windows=0,native320_input_sample_times=0)
    updates=0;history=[];best_epoch=-1;stale=0;epoch=-1;cursor=0;best_metrics=None;best_prefix_updates=0
    d.write(folder/'STARTED.json',dict(**ident,seed=seed,subject=subject,GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=sorted(os.sched_getaffinity(0)),
        protocol_sha256=d.sha(d.FORMAL_PROTOCOL),initial_D34_epoch=model.initial_epoch,model_parameters=11094273,resume_allowed=False))
    def validate():
        pred,cost=c.predict(model,signals,val)
        for k,v in cost.items():validation[k]+=v
        return pred,c.scores(pred,signals,val)
    def selected(pred,metrics):
        c.atomic_save(folder/'SELECTED.pt',dict(network=clone(model),seed=seed,subject=subject,epoch=best_epoch,updates=best_prefix_updates,
            protocol_sha256=d.sha(d.FORMAL_PROTOCOL),initial_D34=p['inherit'][str(seed)],fixed_transforms=p['fixed_transform_identities'],resume_allowed=False))
        temp=folder/'SELECTED_CACHE.npz.writing'
        with temp.open('xb') as f:np.savez(f,prediction=pred);f.flush();os.fsync(f.fileno())
        os.replace(temp,folder/'SELECTED_CACHE.npz')
        d.write(folder/'SELECTED.json',dict(seed=seed,subject=subject,epoch=best_epoch,updates=best_prefix_updates,metrics=metrics,
            checkpoint_sha256=d.sha(folder/'SELECTED.pt'),cache_sha256=d.sha(folder/'SELECTED_CACHE.npz'),final=False),live=True)
    def persist(final=False):
        payload=dict(network=clone(model),optimizer=opt.state_dict(),scheduler=g.scheduler_state(sched),RNG=g.rng(),
            seed=seed,subject=subject,epoch=epoch,next_step=cursor,updates=updates,best_epoch=best_epoch,best_prefix_updates=best_prefix_updates,
            best_metrics=best_metrics,stale=stale,history=history,training=counters,validation=validation,
            record_reads=signals.reads,source_dtypes=signals.source_dtypes,
            initial_D34=p['inherit'][str(seed)],fixed_transforms=p['fixed_transform_identities'],
            protocol_sha256=d.sha(d.FORMAL_PROTOCOL),resume_allowed=False,final=final)
        saved=c.atomic_save(folder/'CURRENT.pt',payload)
        d.write(folder/'PROGRESS.json',dict(seed=seed,subject=subject,epoch=epoch,next_step=cursor,updates=updates,best_epoch=best_epoch,
            training=counters,validation=validation,wall_seconds=time.monotonic()-begin,current_bytes=saved['bytes'],initial_cache_loaded=True),live=True)
    pred,first=validate();reference,reference_blocks=c.fixed_baseline(seed,subject)
    if pred.shape!=reference.shape:raise RuntimeError('Inherited original HQ output coordinates')
    wave_delta=float(np.max(np.abs(pred-reference)))
    block_delta={k:max(abs(b[k]-reference_blocks[b['start']][k]) for b in first['blocks']) for k in ['r','MSE']}
    if wave_delta>p['incumbent_prediction_absolute_tolerance'] or any(v>p['incumbent_block_absolute_tolerance'] for v in block_delta.values()):raise RuntimeError('Required minus1 inherited HQ reproduction')
    best_metrics=first;selected(pred,first)
    d.write(folder/'EPOCH_MINUS1.json',dict(epoch=-1,updates=0,passed=True,**first,prediction_max_abs=wave_delta,block_max_abs=block_delta,
        existing_D34_cache_sha256=p['inherit'][str(seed)]['artifacts']['SELECTED_CACHE.npz']['sha256'],validation_cost=dict(validation)))
    persist()
    for epoch_index in range(21):
        if stale>=5:break
        epoch=epoch_index
        model.train();sched.step();before=dict(counters);loss_sum=0.;span_sum=0;epoch_begin=time.monotonic()
        for step in range(grid.batches):
            opt.zero_grad(set_to_none=True);prediction,target,valid,account=c.physical_batch(model,signals,grid,step)
            loss=c.mixed_loss(prediction,target,valid)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite physical objective')
            loss.backward();grads=[v.grad for v in model.network.parameters()]
            if not all(v is not None for v in grads) or not torch.stack([v.isfinite().all() for v in grads]).all():raise RuntimeError('Finite complete HQ gradient')
            opt.step();sched.batch_step();updates+=1;cursor=step+1
            for k,v in account.items():counters[k]+=v
            loss_sum+=loss.item()*account['physical512_spans'];span_sum+=account['physical512_spans']
            if updates%100==0:d.write(folder/'PROGRESS.json',dict(seed=seed,subject=subject,epoch=epoch,next_step=cursor,updates=updates,best_epoch=best_epoch,
                training=counters,validation=validation,wall_seconds=time.monotonic()-begin,initial_cache_loaded=True),live=True)
            if updates%2048==0:persist()
        actual={k:counters[k]-before[k] for k in counters}
        mapping=dict(physical512_spans='spans',nominal_target_points='nominal_target_presentations',valid_target_points='valid_target_presentations',native320_windows='native320_windows',tail320_windows='tail320_windows')
        if any(actual[k]!=expected[v] for k,v in mapping.items()) or actual['native_forward_calls']!=grid.batches or actual['native320_input_sample_times']!=expected['native320_windows']*320:raise RuntimeError('Exact complete original pass accounting')
        if span_sum!=grid.windows or updates!=(epoch+1)*grid.batches:raise RuntimeError('Sequential complete epoch')
        pred,metrics=validate()
        if metrics['r']>best_metrics['r']:
            best_epoch=epoch;best_metrics=metrics;best_prefix_updates=updates;stale=0;selected(pred,metrics)
        else:stale+=1
        record=dict(epoch=epoch,updates=updates,r=metrics['r'],MSE=metrics['MSE'],stale=stale,best_epoch=best_epoch,
            TRAIN_objective_window_weighted_batch_loss=loss_sum/span_sum,epoch_wall_seconds=time.monotonic()-epoch_begin,complete_pass_accounting=actual)
        history.append(record);persist();d.write(folder/('EPOCH_'+str(epoch).zfill(3)+'.json'),record)
    persist(final=True)
    meta=d.read(folder/'SELECTED.json');meta['final']=True;d.write(folder/'SELECTED.json',meta,live=True)
    with np.load(folder/'SELECTED_CACHE.npz',allow_pickle=False) as f:stored=f['prediction'].copy()
    # No new NN: selected cache was saved from the exact validation that selected it.
    final=c.scores(stored,signals,val)
    if max(abs(final[k]-best_metrics[k]) for k in ['r','MSE'])>1e-12:raise RuntimeError('Selected cached scoring identity')
    csv_write(folder/'SELECTED_BLOCKS.csv',final['blocks'])
    d.write(folder/'SELECTED_VAL.json',final)
    allowed={r['record'] for r in rows+[val]}
    if set(signals.reads)!=allowed:raise RuntimeError('Actual own-record access completeness')
    native=val['common_samples']//320;epochs=len(history)
    if validation['native320_windows']!=(epochs+1)*native or validation['native_forward_calls']!=(epochs+1)*((native+63)//64):raise RuntimeError('Exact minus1/epoch validation budget')
    d.write(folder/'COMPLETED.json',dict(passed=True,seed=seed,subject=subject,epochs=epochs,updates=updates,selected_epoch=best_epoch,selected_prefix_updates=best_prefix_updates,
        initial_r=first['r'],initial_MSE=first['MSE'],selected_r=final['r'],selected_MSE=final['MSE'],delta_r=final['r']-first['r'],delta_MSE=final['MSE']-first['MSE'],
        training=counters,validation=validation,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,
        CUDA_peak_allocated=torch.cuda.max_memory_allocated(),CUDA_peak_reserved=torch.cuda.max_memory_reserved(),
        RSS_peak=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss*1024,
        process=ident,protocol_sha256=d.sha(d.FORMAL_PROTOCOL),selected_checkpoint_sha256=d.sha(folder/'SELECTED.pt'),
        selected_cache_sha256=d.sha(folder/'SELECTED_CACHE.npz'),CURRENT_bytes=(folder/'CURRENT.pt').stat().st_size,
        SELECTED_bytes=(folder/'SELECTED.pt').stat().st_size,selected_cache_bytes=(folder/'SELECTED_CACHE.npz').stat().st_size,
        initial_replay=dict(prediction_max_abs=wave_delta,block_max_abs=block_delta),actual_record_reads=signals.reads,
        source_dtypes=signals.source_dtypes,resume_allowed=False,personal_or_VAL_scale_fits=0,old_test_or_external_reads=0,engineering_initializer_reused=False))
