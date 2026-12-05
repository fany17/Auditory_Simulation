"""D32 analytic fixed-parameter gradients. TRAIN only; no optimizer/expert."""
import importlib.util
from pathlib import Path
import numpy as np

PRODUCTION=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_reliability_core_20261130.py')
spec=importlib.util.spec_from_file_location('d32_bound_d31_features',PRODUCTION)
production=importlib.util.module_from_spec(spec);spec.loader.exec_module(production)


def need(ok,why):
    if not ok:raise RuntimeError(why)


def sufficient(waves,keep,feature,parameters,frame):
    """Return window sufficient statistics; arrays never leave the server.

    Pearson clamp gradient uses zero denominator derivative when sqrt(B*C)
    is below 1e-5. If prediction is constant, numerator derivative is retained.
    Target-constant windows have r=0 and correlation gradient0. Physical r is
    separately undefined if either centered variance is zero.
    """
    p=np.asarray(parameters,np.float64);n=len(waves)//frame*frame
    a,b,y=waves[:n,0],waves[:n,1],waves[:n,2]
    design=np.ones((n,len(p)),np.float64)
    if len(p)>1:design[:,1:]=feature[:n]
    logits=design@p;logits=np.clip(logits,-700,700)
    sigmoid=1/(1+np.exp(-logits));alpha=.25+.5*sigmoid
    prediction=b+alpha*(a-b)
    dp=design*(.5*sigmoid*(1-sigmoid)*(a-b))[:,None]
    x=prediction.reshape(-1,frame);target=y.reshape(-1,frame)
    mask=keep[:n].reshape(-1,frame);weights=mask.astype(np.float64)
    count=weights.sum(1);geometry=count>=2;safe_count=np.maximum(count,1)
    error=x-target;E=(weights*error**2).sum(1)
    jac=dp.reshape(-1,frame,len(p))
    gE=2*np.einsum('ij,ijk->ik',weights*error,jac)
    u=(x-(x*weights).sum(1)[:,None]/safe_count[:,None])*weights
    v=(target-(target*weights).sum(1)[:,None]/safe_count[:,None])*weights
    A=(u*v).sum(1);B=(u*u).sum(1);C=(v*v).sum(1)
    norm=np.sqrt(B*C);den=np.maximum(norm,1e-5)
    r=A/den;grad_output=v/den[:,None]
    active=norm>1e-5
    grad_output[active]-=(A[active]*C[active]/den[active]**3)[:,None]*u[active]
    gP=-np.einsum('ij,ijk->ik',grad_output,jac)
    physical=geometry&(B>0)&(C>0)
    physical_r=np.zeros_like(r);physical_grad=np.zeros_like(gP)
    physical_r[physical]=A[physical]/norm[physical]
    physical_output=v[physical]/norm[physical,None]-(A[physical]*C[physical]/norm[physical]**3)[:,None]*u[physical]
    physical_grad[physical]=-np.einsum('ij,ijk->ik',physical_output,jac[physical])
    need(all(np.isfinite(z).all() for z in [E,gE,r,gP,physical_r,physical_grad]),'Finite analytic sufficient statistics')
    return dict(count=count,E=E,gE=gE,r=r,gP=gP,physical_r=physical_r,physical_gP=physical_grad,
                geometry=geometry,physical=physical,target_constant=C==0,prediction_constant=B==0,
                clamp_active=norm<=1e-5)


def combine_batches(s,window_weighted):
    n=len(s['count']);need(s['geometry'].all(),'Original512 all windows need >=2 valid points')
    result=np.zeros(2+2*s['gE'].shape[1]);weight_sum=0
    for first in range(0,n,64):
        last=min(first+64,n);weight=last-first if window_weighted else 1
        count=s['count'][first:last].sum()
        values=np.concatenate(([s['E'][first:last].sum()/count,np.mean(1-s['r'][first:last])],
                               s['gE'][first:last].sum(0)/count,s['gP'][first:last].mean(0)))
        result+=weight*values;weight_sum+=weight
    return result/weight_sum


def person_summaries(s,subjects,physical=False):
    out=[];dim=s['gE'].shape[1]
    for subject in sorted(set(subjects)):
        mask=(subjects==subject)&s['geometry'];defined=mask&s['physical'] if physical else mask
        need(mask.any(),'Every original person has geometric support')
        mse=np.mean(s['E'][mask]/s['count'][mask]);gm=np.mean(s['gE'][mask]/s['count'][mask,None],axis=0)
        if defined.any():
            r=s['physical_r'][defined] if physical else s['r'][defined]
            gp=s['physical_gP'][defined] if physical else s['gP'][defined]
            P=float(np.mean(1-r));gP=gp.mean(0)
        else:P=None;gP=None
        out.append(dict(subject=subject,windows=int(mask.sum()),defined_correlation_windows=int(defined.sum()),
                  MSE=float(mse),P=P,gM=gm,gP=gP,valid_points=int(s['count'][mask].sum())))
    need(len(out)==49,'All fixed49 person macro')
    if any(x['P'] is None for x in out):return out,None
    combined=np.concatenate(([np.mean([x['MSE'] for x in out]),np.mean([x['P'] for x in out])],
                             np.mean([x['gM'] for x in out],axis=0),np.mean([x['gP'] for x in out],axis=0)))
    return out,combined


def describe(vector,parameters):
    p=np.asarray(parameters,np.float64);k=len(p)
    m,P=vector[:2];gm,gp=vector[2:2+k],vector[2+k:]
    wm,wp=.8*gm,.2*gp;combined=wm+wp;wd=.01*p;regularized=combined+wd
    norm=lambda x:float(np.linalg.norm(x))
    def cosine(a,b):
        denominator=norm(a)*norm(b)
        return None if denominator==0 else float(np.clip(a@b/denominator,-1,1))
    cos=cosine(gm,gp)
    scalar=dict(MSE=float(m),one_minus_r=float(P),r=float(1-P),objective=float(.8*m+.2*P),
        parameter_count=k,gradient_MSE_norm=norm(gm),gradient_Pearson_loss_norm=norm(gp),
        weighted_MSE_gradient_norm=norm(wm),weighted_Pearson_gradient_norm=norm(wp),
        weighted_norm_ratio=None if norm(wp)==0 else norm(wm)/norm(wp),
        cosine_MSE_Pearson=cos,angle_MSE_Pearson_degrees=None if cos is None else float(np.degrees(np.arccos(cos))),
        combined_gradient_norm=norm(combined),cosine_combined_MSE=cosine(combined,gm),
        cosine_combined_Pearson=cosine(combined,gp),parameter_L2norm=norm(p),
        weight_decay_gradient_norm=norm(wd),regularized_gradient_norm=norm(regularized),
        cosine_combined_weight_decay=cosine(combined,wd),zero_MSE_gradient=norm(gm)==0,
        zero_Pearson_gradient=norm(gp)==0,bias_dMSE=float(gm[0]),
        bias_dPearson_loss=float(gp[0]),bias_weighted_combined_derivative=float(combined[0]))
    # WD vector reveals deployable parameters, so all full-vector files remain
    # on2203. Local tables contain scale/angle only, not parameters or WD vectors.
    server=dict(gM=gm.tolist(),gP=gp.tolist(),weighted_gM=wm.tolist(),weighted_gP=wp.tolist(),
                combined=combined.tolist(),weight_decay_term=wd.tolist(),regularized=regularized.tolist())
    return scalar,server


def synthetic():
    import torch
    rng=np.random.default_rng(32);max_ad=max_fd=0.
    for frame,nwin,scale in [(5,3,1.),(5,65,1.),(5,3,1e-5)]:
        n=frame*nwin;a=rng.normal(size=n)*scale;b=rng.normal(size=n)*scale;y=rng.normal(size=n)*scale
        waves=np.column_stack((a,b,y,np.ones(n)));feature=rng.normal(size=(n,4));keep=np.ones(n,bool);keep[::11]=False
        for size in [1,5]:
            for initial in [True,False]:
                parameters=np.zeros(size) if initial else np.linspace(-.2,.13,size)
                s=sufficient(waves,keep,feature,parameters,frame)
                for weighted in [False,True]:
                    analytic=combine_batches(s,weighted);k=size
                    for which in ['MSE','P']:
                        pp=torch.tensor(parameters,dtype=torch.float64,requires_grad=True)
                        x=torch.tensor(waves[:,:2],dtype=torch.float64);yy=torch.tensor(y.reshape(-1,frame),dtype=torch.float64)
                        ff=torch.tensor(feature,dtype=torch.float64);mask=torch.tensor(keep.reshape(-1,frame),dtype=torch.float64)
                        z=pp[0] if size==1 else pp[0]+ff@pp[1:]
                        pred=(x[:,1]+(.25+.5*torch.sigmoid(z))*(x[:,0]-x[:,1])).reshape(-1,frame)
                        losses=[];weights=[]
                        for first in range(0,nwin,64):
                            last=min(first+64,nwin);mm=mask[first:last];px=pred[first:last];target=yy[first:last]
                            count=mm.sum(1,keepdim=True);u=(px-(px*mm).sum(1,keepdim=True)/count)*mm;v=(target-(target*mm).sum(1,keepdim=True)/count)*mm
                            # Equivalent forward clamp with a safe derivative for exact zeros.
                            den=torch.sqrt((u.square().sum(1)*v.square().sum(1)).clamp_min(1e-10))
                            rr=(u*v).sum(1)/den
                            losses.append(((px-target).square()*mm).sum()/mm.sum() if which=='MSE' else (1-rr).mean())
                            weights.append(last-first if weighted else 1)
                        loss=sum(w*v for w,v in zip(weights,losses))/sum(weights);loss.backward()
                        gradient=analytic[2:2+k] if which=='MSE' else analytic[2+k:]
                        max_ad=max(max_ad,float(np.max(np.abs(pp.grad.numpy()-gradient))))
                        for j in range(k):
                            plus=parameters.copy();minus=parameters.copy();plus[j]+=1e-6;minus[j]-=1e-6
                            index=0 if which=='MSE' else 1
                            finite=(combine_batches(sufficient(waves,keep,feature,plus,frame),weighted)[index]-combine_batches(sufficient(waves,keep,feature,minus,frame),weighted)[index])/2e-6
                            max_fd=max(max_fd,abs(float(finite)-gradient[j]))
    # Correlation of a constant target is undefined physically but the original
    # clamped loss is well-defined; retain MSE and all geometric windows.
    waves=np.column_stack((np.arange(10.),np.arange(10.)*.8,np.ones(10),np.ones(10)))
    degenerate=sufficient(waves,np.ones(10,bool),np.zeros((10,4)),np.zeros(5),5)
    need(not degenerate['physical'].any() and np.all(degenerate['r']==0) and np.all(degenerate['gP']==0),'Constant target domain')
    need(max_ad<1e-10 and max_fd<1e-7,'Analytic/autograd/central differences fixed gates')
    return dict(passed=True,maximum_autograd_difference=max_ad,maximum_central_difference=max_fd,
                tests='unequal masks; active clamp; batch tail1; zero/nonzero1/5params; physical constant target',
                real_expert_NN_calls=0,optimizer_updates=0,real_payload_reads=0)
