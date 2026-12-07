"""D31 numerical primitives. Frozen T/W; no forecaster, VAL fitting, or selection."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

D29=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')
spec=importlib.util.spec_from_file_location('d31_original_t_core',D29/'input/pub_01_s03_ss07_personal_transformer_core.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
EPS=1e-8


def need(ok,why):
    if not ok:raise RuntimeError(why)


def features(waves,keep):
    """waves columns T,W,target,normalized EEG power; exclude unknown endpoints.

    Return log-current, log-mean-past (not mean-log), and validity of statistics.
    Missing rows are zero placeholders until replaced by TRAIN feature means.
    """
    a,b,power=waves[:,0],waves[:,1],waves[:,3]
    q=np.column_stack((a*a,b*b,(a-b)**2,power))
    need(np.isfinite(q).all() and np.all(q>=0),'Finite nonnegative target-free quantities')
    current=np.zeros_like(q);current[keep]=np.log(q[keep]+EPS)
    # Prefix[k] is the sum of observations at indices strictly below k.
    prefix=np.vstack((np.zeros((1,4)),np.cumsum(q*keep[:,None],axis=0)))
    counts=np.concatenate(([0],np.cumsum(keep,dtype=np.int64)))
    t=np.arange(len(q));first=np.maximum(0,t-96)
    count=counts[t]-counts[first]
    history=np.zeros_like(q);known=count>0
    average=(prefix[t[known]]-prefix[first[known]])/count[known,None]
    # Roundoff in prefix subtraction may produce tiny negative cancellation.
    need(np.min(average,initial=0)>=-1e-10,'History cumulative nonnegative precision')
    history[known]=np.log(np.maximum(average,0)+EPS)
    return current,history,keep.copy(),keep&known


def moments_finish(total,total_sq,count):
    need(count>0,'Nonempty TRAIN-only feature moments')
    mean=total/count;variance=np.maximum(total_sq/count-mean*mean,0)
    std=np.sqrt(variance);constant=std<=1e-12;std[constant]=1.
    return dict(mean=mean.tolist(),std=std.tolist(),constant=constant.tolist(),count=int(count))


def standardize(values,known,stats):
    mean=np.asarray(stats['mean']);std=np.asarray(stats['std'])
    out=(values-mean)/std;out[~known]=0.;out[:,np.asarray(stats['constant'],bool)]=0.
    need(np.isfinite(out).all(),'Finite TRAIN-normalized gate features')
    return out


def alpha_numpy(parameters,feature=None):
    p=np.asarray(parameters,dtype=np.float64)
    z=p[0] if feature is None else p[0]+feature@p[1:]
    # Stable sigmoid, with clipping below the FP64 exponential overflow limit.
    z=np.clip(z,-700,700)
    return .25+.5/(1.+np.exp(-z))


def gate_torch(parameters,feature):
    z=parameters[0] if len(parameters)==1 else parameters[0]+feature@parameters[1:]
    return .25+.5*torch.sigmoid(z)


def objective(parameters,feature,a,b,y,keep):
    alpha=gate_torch(parameters,feature)
    prediction=b+alpha*(a-b)
    mask=keep.to(torch.float64);count=mask.sum(1)
    need(bool((count>=2).all()),'Every supervised window has at least two valid points')
    mse=(((prediction-y)**2)*mask).sum()/mask.sum()
    px=(prediction-(prediction*mask).sum(1,keepdim=True)/count[:,None])*mask
    yy=(y-(y*mask).sum(1,keepdim=True)/count[:,None])*mask
    denominator=torch.sqrt(px.square().sum(1)*yy.square().sum(1)).clamp_min(1e-5)
    correlation=torch.nan_to_num((px*yy).sum(1)/denominator,nan=0.)
    loss=.8*mse+.2*(1.-correlation.mean())
    return loss,mse,correlation.mean()


@torch.no_grad()
def predict_train(net,x,row,full_phase_windows):
    """Exact old global64 positions, explicitly using the TRAIN phase total."""
    net.eval()
    need(all(not layer.training for layer in net.modules()),'All expert dropout/eval flags off')
    n=(row['common_samples']-192)//96+1;offset=row['offset']
    need(0<=offset and offset+n<=full_phase_windows,'Frozen TRAIN phase native coordinates')
    out=[];calls=windows=0
    for base in range(offset//64*64,offset+n,64):
        batch=min(64,full_phase_windows-base)
        first,last=max(base,offset),min(base+batch,offset+n)
        starts=np.arange(first-offset,last-offset)*96
        ids=torch.as_tensor(starts[:,None]+np.arange(192),device=x.device)
        padded=torch.zeros((batch,192,64),dtype=x.dtype,device=x.device)
        padded[first-base:last-base]=x[ids]
        coords=torch.zeros(batch,dtype=torch.int64,device=x.device)
        coords[first-base:last-base]=torch.as_tensor(starts,device=x.device)
        result=net(padded,coords);out.append(result[first-base:last-base].cpu().numpy())
        calls+=1;windows+=batch
    pred=np.concatenate(out)
    need(pred.shape==(n,192) and np.isfinite(pred).all(),'Complete selected expert TRAIN prediction')
    wave,keep=original.fuse_numpy(pred,row)
    return wave,keep,dict(T_calls=calls,T_input_windows=windows,T_retained_windows=n)


def score(wave,target,keep,row,blocks):
    out=[]
    for block in blocks:
        if not block['eligible']:continue
        a,z=block['start'],block['start']+3840;mask=keep[a:z]
        need(int(mask.sum())==block['samples'],'Exact original VAL scoring support')
        x=np.asarray(wave[a:z][mask],np.float64);y=np.asarray(target[a:z][mask],np.float64)
        out.append(dict(subject=row['subject'],record=row['record'],story=row['story'],
            source_family=row['source_family'],start=a,samples=len(x),
            r=original.correlate(x,y),MSE=float(np.mean((x-y)**2))))
    return out


def synthetic():
    # Unknown endpoints carry enormous arbitrary values. They must have no
    # influence on history or TRAIN moment fits, and histories reset per record.
    w=np.column_stack((np.arange(1.,201),np.arange(1.,201)*.7,
                       np.sin(np.arange(200.)),np.ones(200)))
    keep=np.ones(200,bool);keep[[0,199]]=False
    i,h,iv,hv=features(w,keep)
    alternative=w.copy();alternative[~keep,:2]=1e9
    _,changed,_,changed_known=features(alternative,keep)
    need(np.array_equal(h,changed) and np.array_equal(hv,changed_known),'Unknown Hann endpoints excluded')
    need(not hv[1] and hv[2] and np.all(h[0]==0),'Strict past and missing history')
    need(np.allclose(h[100],np.log(np.mean(np.column_stack((w[4:100,0]**2,w[4:100,1]**2,
          (w[4:100,0]-w[4:100,1])**2,w[4:100,3])),axis=0)+EPS),atol=1e-12),'Exact past96 mean before log')
    _,new_h,_,new_known=features(w[:5],keep[:5]);need(np.array_equal(new_h,h[:5]) and np.array_equal(new_known,hv[:5]),'Real record reset')
    stats=moments_finish(h[hv].sum(0),(h[hv]**2).sum(0),int(hv.sum()))
    standardized=standardize(h,hv,stats);need(np.all(standardized[~hv]==0),'Missing history TRAIN mean')
    a=torch.tensor([[.2,.4,.7,.1,-.3],[.5,-.2,.3,.8,.2]],dtype=torch.float64)
    b=a.flip(1)*.6;y=a*.3+b*.5
    f=torch.tensor(np.arange(40).reshape(2,5,4)/37.-.5,dtype=torch.float64)
    mask=torch.tensor([[False,True,True,True,True],[True,True,True,False,True]])
    errors=[]
    for size in [1,5]:
        params=torch.nn.Parameter(torch.linspace(-.12,.15,size,dtype=torch.float64))
        loss,_,_=objective(params,f,a,b,y,mask);loss.backward()
        prediction=b+gate_torch(params,f)*(a-b)
        need(abs(float(loss.detach()-(original.mixed_loss(prediction,y,mask)+.2).detach()))<1e-14,
             'Original D29 batch-valid MSE and Pearson floor, plus fixed constant .2')
        for j in range(size):
            plus=params.detach().clone();minus=params.detach().clone();plus[j]+=1e-6;minus[j]-=1e-6
            finite=(objective(plus,f,a,b,y,mask)[0]-objective(minus,f,a,b,y,mask)[0])/(2e-6)
            errors.append(abs(float(finite)-float(params.grad[j])))
        actual=gate_torch(params,f).detach().numpy()
        expected=alpha_numpy(params.detach().numpy(),None if size==1 else f.numpy())
        need(np.max(np.abs(actual-expected))<1e-14,'Independent NumPy sigmoid')
        zero=torch.zeros(size,dtype=torch.float64)
        initial=b+gate_torch(zero,f)*(a-b)
        need(float(torch.max(torch.abs(initial-(a+b)/2)))<1e-15,'All-zero gate equals fixed C')
    need(max(errors)<1e-7,'Masked hybrid loss autograd central-difference gate')
    return dict(passed=True,max_gradient_difference=max(errors),expert_NN_calls=0,
                optimizer_updates=0,synthetic_windows=2,feature_tests='strict past, invalid endpoints, reset, missing, mean-before-log')
