"""D34 additive zero-optimizer loss regression and synthetic inference timing."""
import os
os.sched_setaffinity(0,[0,1,2,3])
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import torch
import pub_01_s03_ss07_hq_decaf_model as m
from pub_01_s03_ss07_hq_decaf_engineering import configure,close

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def run():
    source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    folder=ROOT/'loss_correction_v02';folder.mkdir(exist_ok=False)
    with (folder/'FROZEN.json').open('x') as f:json.dump(dict(source_files=source,optimizer_updates_cap=0,real_array_reads=0,output_atol=1e-7,gradient_atol=1e-6,rtol=1e-6),f,indent=2)
    configure(1024);author=load('d34_author_losses',m.SOURCES/'fixed_decaf_canonical/src/train/losses.py')
    criterion=author.PearsonL1Loss(alpha=.2);rows=[]
    for case in ['normal','constant_prediction','constant_target','both_constant']:
        torch.manual_seed(100)
        p=torch.randn(2,224,1,device='cuda') if case in ['normal','constant_target'] else torch.zeros(2,224,1,device='cuda')
        y=torch.randn_like(p) if case in ['normal','constant_prediction'] else torch.zeros_like(p)
        a=p.clone().requires_grad_();b=p.clone().requires_grad_();la=m.loss(a,y,'DECAF_EEG');lb=criterion(b,y);la.backward();lb.backward()
        out=close(la,lb,case+' loss',1e-7,1e-6);grad=close(a.grad,b.grad,case+' gradient',1e-6,1e-6)
        if not torch.isfinite(a.grad).all():raise RuntimeError('Nonfinite corrected loss')
        if case=='constant_prediction' and not a.grad.abs().max()>0:raise RuntimeError('Smoothed PCC gradient was suppressed')
        rows.append(dict(case=case,loss_abs=out,gradient_abs=grad,max_gradient=float(a.grad.abs().max())))
    # HQ necessary sqrt-zero protection is reported separately, not called author autograd equivalence.
    hp=torch.zeros(2,320,1,device='cuda',requires_grad=True);hy=torch.randn_like(hp)
    m.loss(hp,hy,'HQ').backward()
    if not torch.isfinite(hp.grad).all():raise RuntimeError('HQ zero-norm finite limit')
    hq_zero_grad=float(hp.grad.abs().max());timing=[]
    for role in ['HQ','DECAF_EEG','DECAF_FULL']:
        model=m.build(role,1024).cuda().eval();length=320 if role=='HQ' else 224
        x=torch.randn(64,length,64,device='cuda');sid=torch.arange(64,device='cuda')%71
        past=torch.rand(64,192,1,device='cuda');dur=[]
        with torch.no_grad():
            for j in range(4):
                torch.cuda.synchronize();t=time.monotonic();raw=m.raw_eeg(model,role,x,sid if role=='HQ' else None)
                if role=='DECAF_FULL':m.forecast(model,m.current_scale(raw),past)
                torch.cuda.synchronize();dur.append(time.monotonic()-t)
        timing.append(dict(role=role,synthetic_B64_eval_seconds=dur,real_VAL_reads=0))
        del model,x,past,raw;torch.cuda.empty_cache()
    info=dict(passed=True,source_files=source,DECAF_author_loss_cases=rows,HQ_zero_norm_gradient_finite=True,
        HQ_zero_norm_max_gradient=hq_zero_grad,HQ_zero_norm_rule='finite limiting numerator gradient, not author sqrt0 autograd equivalence',
        synthetic_inference_timing=timing,TRAIN_optimizer_updates=0,VAL_performance_pilot=False,scientific_array_reads=0)
    with (folder/'COMPLETED.json').open('x') as f:json.dump(info,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(info))


if __name__=='__main__':run()
