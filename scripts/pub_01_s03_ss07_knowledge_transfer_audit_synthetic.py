"""One prospective D49 CPU synthetic comparison, no real signals or model NN."""
import argparse, hashlib, importlib.util, json, os, time
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--production-core',required=True);ap.add_argument('--model',required=True);ap.add_argument('--audit-core',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    os.sched_setaffinity(0,{0,1,2,3})
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    start=time.monotonic()
    import numpy as np
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    production=load('d49_production_core',a.production_core);model=load('d49_original_model',a.model);reference=load('d49_independent_core',a.audit_core)
    rng=np.random.default_rng(490049);rows=[];maxloss=maxgrad=maxfd=0.;checks=0
    for batch in (6,8):
      for case in ('ordinary','constant_prediction','constant_target','both_constant','one_valid','excluded_nan'):
        shape=(batch,1,17);y=rng.normal(size=shape);q=rng.normal(size=shape);heads={k:rng.normal(size=shape) for k in ('fused','local','context')}
        mask=rng.uniform(size=shape)>.2;mask[:,0,0]=False;mask[:,0,-1]=False
        if case in ('constant_prediction','both_constant'):heads={k:np.full(shape,.25) for k in heads}
        if case in ('constant_target','both_constant'):y=np.full(shape,-.125)
        if case=='one_valid':mask[:]=False;mask[0,0,2]=True
        if case=='excluded_nan':q[~mask]=np.nan
        for role in ('G','D'):
          ht={k:torch.tensor(v,dtype=torch.float64,requires_grad=True) for k,v in heads.items()}
          got=production.masked_objective(ht,torch.tensor(y),torch.tensor(q) if role=='D' else None,torch.tensor(mask),role,model.objective)
          expected,grads,parts=reference.objective_reference(heads,y,q if role=='D' else None,mask,role)
          loss_error=abs(float(got[0].detach())-expected);assert loss_error<=1e-12+1e-12*abs(expected);maxloss=max(maxloss,loss_error)
          actual=torch.autograd.grad(got[0],list(ht.values()))
          for key,value in zip(ht,actual):
            value=value.detach().numpy();e=abs(value-grads[key]);maxgrad=max(maxgrad,float(e.max()))
            assert np.isfinite(value).all() and np.all(e<=1e-10+1e-9*abs(grads[key]));checks+=value.size
          assert got[4]==int(mask.sum())==parts['valid_points'];checks+=2
          if batch==6 and case=='ordinary':
            for index in [(0,0,0),(0,0,2),(5,0,16)]:
              h=1e-6;plus={k:v.copy() for k,v in heads.items()};minus={k:v.copy() for k,v in heads.items()};plus['fused'][index]+=h;minus['fused'][index]-=h
              l1=reference.objective_reference(plus,y,q,mask,role)[0];l0=reference.objective_reference(minus,y,q,mask,role)[0]
              fd=(l1-l0)/(2*h);err=abs(fd-grads['fused'][index]);assert err<=1e-7;maxfd=max(maxfd,err);checks+=1
          rows.append(dict(batch=batch,case=case,role=role,valid_points=int(mask.sum()),loss_abs=loss_error))
    # Empty or wrongly typed support must not silently produce NaN or a different objective.
    rejects=0
    shape=(2,1,5);ht={k:torch.zeros(shape,dtype=torch.float64,requires_grad=True) for k in ('fused','local','context')};y=torch.ones(shape,dtype=torch.float64)
    for mask in [torch.zeros(shape,dtype=torch.bool),torch.ones(shape,dtype=torch.int64)]:
      try: production.masked_objective(ht,y,None,mask,'G',model.objective)
      except RuntimeError:rejects+=1
      else:raise AssertionError('Invalid mask accepted')
    result=dict(passed=True,scope='CPU synthetic output-value/analytic-gradient/autograd and bounded ordinary finite difference only',sources={str(p):sha(p) for p in (Path(__file__),a.production_core,a.model,a.audit_core)},cases=rows,checks=checks,rejected_bad_masks=rejects,max_loss_abs=maxloss,max_output_gradient_abs=maxgrad,max_ordinary_finite_difference_abs=maxfd,loss_atol=1e-12,loss_rtol=1e-12,grad_atol=1e-10,grad_rtol=1e-9,finite_difference_atol=1e-7,real_arrays=0,real_model_NN=0,optimizer_updates=0,wall_seconds=time.monotonic()-start)
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','sources')}))
if __name__=='__main__':main()
