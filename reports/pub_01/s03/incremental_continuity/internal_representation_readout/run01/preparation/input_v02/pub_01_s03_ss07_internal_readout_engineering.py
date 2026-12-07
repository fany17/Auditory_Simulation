"""Exactly four discarded no-grad expert calls; no target arrays or scores."""
from pathlib import Path
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F

import pub_01_s03_ss07_internal_readout as d
import pub_01_s03_ss07_internal_readout_core as c


@torch.no_grad()
def run(p):
    out=d.ROOT/'engineering_v02';started=time.monotonic();cpu=time.process_time();counts=dict(T_full_attempts=0,T_full_completed=0,W_full_attempts=0,W_full_completed=0,T_small_projection_calls=0,W_small_scalar_calls=0,EEG_record_reads=0,target_reads=0,optimizer_updates=0)
    d.write(out/'STARTED.json',dict(**d.identity(),CPUs=sorted(__import__('os').sched_getaffinity(0)),GPU=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),protocol_sha256=d.sha(d.ROOT/'ENGINEERING_PROTOCOL_V02.json'),targets_or_scores_read=False))
    c.configure(1024);synthetic=c.synthetic();d.write(out/'SYNTHETIC.json',synthetic)
    row=p['records'][0]['row'];seed=1024
    if row['record']!=p['engineering']['record']:raise RuntimeError('Fixed first CAL record')
    t,w=c.experts(p,seed,row['subject'])
    with np.load(d.SATA/'s03_source_family_crossfit_20261106/formal/seed1024_fold0/READOUT.npz',allow_pickle=False) as f:mean,std=f['mean'].copy(),f['std'].copy()
    x=c.normalized(row,mean,std);counts['EEG_record_reads']+=1
    versions={name:[parameter._version for parameter in model.parameters()] for name,model in [('T',t),('W',w)]}
    digests={name:c.state_digest(model) for name,model in [('T',t),('W',w)]};rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
    base=row['offset']//64*64;padded,coords,first,last,starts=c.t_batch(x,row,base,p['TRAIN_phase_native_windows'])
    if padded.shape!=(64,192,64):raise RuntimeError('Original global64 maximum T shape')
    counts['T_full_attempts']+=1;d.update(out/'COUNTS.json',counts);plain_t=t(padded,coords,capture=True);counts['T_full_completed']+=1
    counts['T_full_attempts']+=1;d.update(out/'COUNTS.json',counts);hook_t,pre_t,post_t=c.captured(t,t.network.encoder.output,padded,coords,capture=True,post=True);counts['T_full_completed']+=1
    if not all(torch.equal(a,b) for a,b in zip(plain_t,hook_t)):raise RuntimeError('T original plain/hook bitwise gate')
    counts['T_small_projection_calls']+=1;projected=F.linear(pre_t,t.network.encoder.output.weight,t.network.encoder.output.bias)
    if not torch.equal(projected,post_t) or not torch.equal(post_t.transpose(1,2),hook_t[1]):raise RuntimeError('T64 original projection connection exact')
    if t.network.encoder.output._forward_pre_hooks or t.network.encoder.output._forward_hooks:raise RuntimeError('T hook lifetime')
    start=4096;end=start+4096;a=start-124;z=end+124;block=x.T.contiguous()[None,:,a:z]
    if block.shape!=(1,64,4344):raise RuntimeError('Original maximum interior W4344')
    counts['W_full_attempts']+=1;d.update(out/'COUNTS.json',counts);plain_w=w(block);counts['W_full_completed']+=1
    counts['W_full_attempts']+=1;d.update(out/'COUNTS.json',counts);hook_w,pre_w,_=c.captured(w,w.final_conv[2],block);counts['W_full_completed']+=1
    if not torch.equal(plain_w,hook_w):raise RuntimeError('W original plain/hook bitwise gate')
    counts['W_small_scalar_calls']+=1;reconstructed=w.final_conv[2](pre_w)
    if not torch.equal(reconstructed,hook_w):raise RuntimeError('W original final scalar layer exact')
    if w.final_conv[2]._forward_pre_hooks or w.final_conv[2]._forward_hooks:raise RuntimeError('W hook lifetime')
    for name,model in [('T',t),('W',w)]:
        if c.state_digest(model)!=digests[name] or [v._version for v in model.parameters()]!=versions[name] or any(module.training for module in model.modules()):raise RuntimeError('Unchanged expert state/eval')
    if not torch.equal(rng,torch.get_rng_state()) or not torch.equal(cuda_rng,torch.cuda.get_rng_state()):raise RuntimeError('No RNG consumption in expert eval hooks')
    if counts['T_full_completed']!=2 or counts['W_full_completed']!=2:raise RuntimeError('Four and only four full expert calls')
    d.update(out/'COUNTS.json',counts);d.guard()
    if torch.cuda.max_memory_reserved()>p['CUDA_cap']:raise RuntimeError('Engineering CUDA cap')
    d.write(out/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.ROOT/'ENGINEERING_PROTOCOL_V02.json'),identity=d.identity(),counts=counts,
        T_input_shape=list(padded.shape),T_preprojection_shape=list(pre_t.shape),T_retained_windows=last-first,T_first_last_starts=[int(starts[0]),int(starts[-1])],T_global_group_base=base,
        W_input_shape=list(block.shape),W_preprojection_shape=list(pre_w.shape),W_original_input_slice=[a,z],
        plain_hook_bitwise_equal=dict(T=True,W=True),original_small_layers_bitwise_equal=dict(T64_to8=True,W32_to1=True),state_and_RNG_unchanged=True,hooks_removed=True,
        state_sha256=digests,synthetic=synthetic,wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu,
        RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_reserved=torch.cuda.max_memory_reserved(),new_parameters_or_training_origin_saved=False,
        target_reads=0,performance_evaluations=0,optimizer_updates=0,formal_expert_calls=0))
    print(d.read(out/'COMPLETED.json'))
