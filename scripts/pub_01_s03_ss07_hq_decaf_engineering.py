"""D34 bounded engineering worker. Never imports author training mains."""
import copy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import resource
import sys
import time
import types

import numpy as np
import torch

import pub_01_s03_ss07_hq_decaf_model as m
import pub_01_s03_ss07_hq_decaf_data as d


def close(a,b,why,atol=2e-5,rtol=2e-4):
    if not torch.allclose(a,b,atol=atol,rtol=rtol):raise RuntimeError(why+': '+str((a-b).abs().max().item()))
    return float((a-b).abs().max())


def exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def configure(seed):
    torch.set_num_threads(4);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.cuda.set_per_process_memory_fraction(32*1024**3/torch.cuda.get_device_properties(0).total_memory)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj);return obj


def synthetic():
    configure(1024);result={}
    # HQ source is server-only; this direct model import has no loader/main.
    package=types.ModuleType('models');package.__path__=[str(m.SOURCES/'server_only_sources'/m.HQ_PIN/'models')]
    if 'models' in sys.modules:raise RuntimeError('Unexpected HQ import namespace')
    sys.modules['models']=package
    reference_class=importlib.import_module('models.FFT_block').Decoder
    ref_loss=module('d34_ref_loss',m.SOURCES/'server_only_sources'/m.HQ_PIN/'util/cal_pearson.py')
    torch.manual_seed(1024);own=m.HQ().cuda().eval()
    torch.manual_seed(1024);ref=reference_class(**m.PARAMS,dropout=.3,g_con=True).cuda().eval()
    if not exact(own.state_dict(),ref.state_dict()):raise RuntimeError('Official initialization mismatch')
    x=torch.randn(2,32,64,device='cuda');y=torch.randn(2,32,1,device='cuda');sid=torch.tensor([0,70],device='cuda')
    xa=x.clone().requires_grad_();xb=x.clone().requires_grad_();a=own(xa,sid);b=ref(xb,sid)
    result['HQ_output_abs']=close(a,b,'HQ output')
    la=m.loss(a,y,'HQ');lb=(ref_loss.pearson_loss(y,b)+.2*ref_loss.l1_loss(y,b)).mean()
    result['HQ_loss_abs']=close(la,lb,'HQ loss');la.backward();lb.backward()
    result['HQ_input_grad_abs']=close(xa.grad,xb.grad,'HQ input gradient',1e-4,5e-4)
    errors=[]
    for (name,p),(other,q) in zip(own.named_parameters(),ref.named_parameters()):
        if name!=other or p.grad is None or q.grad is None:raise RuntimeError('HQ parameter gradient contract')
        errors.append(close(p.grad,q.grad,'HQ '+name,1e-4,5e-4))
    result['HQ_parameter_grad_max_abs']=max(errors);result['HQ_initial_state_exact']=True
    del own,ref,xa,xb,a,b,la,lb;torch.cuda.empty_cache()
    configure(1024);full=m.build('DECAF_FULL',1024).cuda().eval()
    control=m.build('DECAF_EEG',1024).cuda().eval()
    if not exact(full.eeg_branch.state_dict(),control.state_dict()):raise RuntimeError('Matched initial EEG')
    past=torch.randn(2,224,64,device='cuda');current=torch.randn_like(past)
    with torch.no_grad():
        direct=full(current,eeg_context=past)['envelope']
        history=m.raw_eeg(full,'DECAF_FULL',past)[:,-192:]
        cur=m.current_scale(m.raw_eeg(full,'DECAF_FULL',current))
        cache=m.forecast(full,cur,history)[0]
        result['DECAF_cache_abs']=close(direct,cache,'Original deploy vs cache')
        before=cur.clone();rev=m.forecast(full,cur,history,True)[0]
        if not torch.equal(before,cur):raise RuntimeError('Reverse modified current')
        explicit=m.forecast(full,cur,history.flip(1))[0]
        result['reverse_equivalence_abs']=close(rev,explicit,'Reverse exactly same past order intervention')
        result['matched_current_abs']=close(cur,m.current_scale(m.raw_eeg(control,'DECAF_EEG',current)),'Matched current')
    # Constant targets are included, with finite loss/grad, no hidden drop.
    p=torch.zeros(2,320,1,device='cuda',requires_grad=True);target=torch.zeros_like(p)
    v=m.loss(p,target,'HQ');v.backward()
    if not torch.isfinite(p.grad).all():raise RuntimeError('Constant HQ gradient')
    p=torch.zeros(2,224,1,device='cuda',requires_grad=True);v=m.loss(p,torch.zeros_like(p),'DECAF_EEG');v.backward()
    if not torch.isfinite(p.grad).all():raise RuntimeError('Constant DECAF gradient')
    # Deployment API has no target/teacher argument. Original oracle is never called.
    result.update(passed=True,real_TRAIN_optimizer_updates=0,VAL_reads=0,matched_initial_EEG_exact=True,
        constant_target_gradients_finite=True,reverse_current_unchanged=True,
        tolerance=dict(output_atol=2e-5,output_rtol=2e-4,gradient_atol=1e-4,gradient_rtol=5e-4))
    return result


def pack_numpy_rng():
    name,keys,pos,gauss,cached=np.random.get_state()
    return (name,torch.from_numpy(keys.astype(np.int64)),pos,gauss,cached)


def run(root,write,sha):
    folder=root/'engineering_v01';folder.mkdir(exist_ok=False)
    start=time.monotonic();cpu=time.process_time();configure(1024)
    write(folder/'STARTED.json',dict(PID=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],
        CUDA=torch.version.cuda,torch=torch.__version__,numpy=np.__version__,TF32=False,AMP=False,updates_cap=12))
    result=synthetic();write(folder/'SYNTHETIC_CHECK.json',result)
    rows=d.manifest()['phases']['train'];signals=d.Signals(rows)
    stats=d.train_statistics(signals,folder/'TRAIN_NORM.npz');stats['sha256']=sha(folder/'TRAIN_NORM.npz')
    write(folder/'TRAIN_STATISTICS_RECEIPT.json',stats);norm=d.load_norm(folder/'TRAIN_NORM.npz')
    all_results=[]
    for role in ['HQ','DECAF_EEG','DECAF_FULL']:
        configure(1024);torch.cuda.reset_peak_memory_stats();model=m.build(role,1024).cuda().train();opt=m.optimizer(model,role)
        grid=d.Grid(rows,role);order_generator=torch.Generator().manual_seed(1001027)
        order=torch.randperm(grid.total,generator=order_generator);crop=random.Random(2001027)
        timing=[];lr=[];losses=[];active=[];step_start=time.monotonic();const=0;save_exact=False
        for step in range(4):
            begin=time.monotonic();batch=grid.batch(order[step*64:(step+1)*64].tolist(),signals,norm,crop,'cuda')
            ready=time.monotonic();torch.cuda.synchronize();nn_start=time.monotonic();opt.zero_grad(set_to_none=True)
            pred=m.train_forward(model,role,batch['x'],batch['subject'],batch['teacher']);loss=m.loss(pred,batch['target'],role)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite TRAIN loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('Nonfinite TRAIN gradient')
            active.append(sum(p.numel() for p in model.parameters() if p.grad is not None))
            lr.append(opt.param_groups[0]['lr']);opt.step()
            if role!='HQ':m.update_noam(opt,step+1)
            torch.cuda.synchronize();end=time.monotonic();losses.append(loss.item());const+=batch['constant_target_windows']
            timing.append(dict(step=step+1,data_seconds=ready-begin,NN_seconds=end-nn_start,total_seconds=end-begin))
            if step==1:
                state=dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=step+1,epoch=0,cursor=(step+1)*64,
                    order=order,order_rng=order_generator.get_state(),crop_rng=crop.getstate(),numpy_rng=pack_numpy_rng(),
                    torch_rng=torch.get_rng_state(),CUDA_rng=torch.cuda.get_rng_state(),
                    scheduler=dict(role=role,updates=step+1,current_lr=opt.param_groups[0]['lr'],HQ_epochs_completed=0),
                    continuation_allowed=False)
                torch.save(state,folder/(role+'_CURRENT.pt'));loaded=torch.load(folder/(role+'_CURRENT.pt'),map_location='cpu',weights_only=False)
                if not exact(state,loaded):raise RuntimeError('Saved state not value-equal')
                # New objects actually load network and Adam; no next-step path is enabled.
                clone=m.build(role,1024).cuda();clone_opt=m.optimizer(clone,role)
                clone.load_state_dict(loaded['model'],strict=True);clone_opt.load_state_dict(loaded['optimizer'])
                if not exact(clone.state_dict(),state['model']) or not exact(clone_opt.state_dict(),state['optimizer']):raise RuntimeError('Reconstructed loaded state mismatch')
                torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['CUDA_rng'])
                save_exact=True;del clone,clone_opt,loaded,state
        expected={'HQ':11094273,'DECAF_EEG':11085057,'DECAF_FULL':11330466}[role]
        if any(a!=expected for a in active):raise RuntimeError('Actual active gradient parameter count: '+str(active))
        receipt=dict(role=role,passed=True,TRAIN_updates=4,batch64=True,input_length=320 if role=='HQ' else 224,
            model_parameters=sum(p.numel() for p in model.parameters()),actual_nonNone_gradient_parameters=active,
            losses=losses,learning_rates_used=lr,timings=timing,worker_role_wall=time.monotonic()-step_start,
            CUDA_peak_allocated=torch.cuda.max_memory_allocated(),CUDA_peak_reserved=torch.cuda.max_memory_reserved(),
            peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,constant_target_windows=const,
            saved_and_loaded_state_value_exact=save_exact,resume_allowed=False,next_step_continuation_not_claimed=True,
            state_file=str(folder/(role+'_CURRENT.pt')),state_sha256=sha(folder/(role+'_CURRENT.pt')),
            actual_record_reads=len(signals.reads),read_records_are_TRAIN_only=all(r['phase']=='train' for r in rows),
            engineering_state_is_formal_initializer=False)
        write(folder/(role+'_COMPLETED.json'),receipt);all_results.append(receipt)
        del model,opt,batch,pred,loss;torch.cuda.empty_cache()
    if sum(r['TRAIN_updates'] for r in all_results)!=12:raise RuntimeError('Engineering update budget')
    final=dict(passed=True,TRAIN_optimizer_updates=12,VAL_records_read=0,old_test_or_external_reads=0,
        statistics_records=len(signals.reads),statistics_record_set_equals_TRAIN=set(signals.reads)=={r['record'] for r in rows},
        source_dtype_counts=dict(signals.dtype_counts),roles=all_results,synthetic=result,
        wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        fresh_start_ready=True,resume_allowed=False,formal_initializers_from_engineering=0)
    write(folder/'COMPLETED.json',final)
