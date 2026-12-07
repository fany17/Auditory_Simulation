"""D49 necessary pure tensors/IO only: no scientific arrays, forward or optimizer."""
import hashlib
import os
import sys
import numpy as np
import torch
import pub_01_s03_ss07_knowledge_transfer as d
import pub_01_s03_ss07_knowledge_transfer_core as c
import pub_01_s03_ss07_long_window_model as model
import pub_01_s03_ss07_long_window_data as data


def main():
    torch.set_num_threads(4);cases=[];maxgrad=0.
    for batch in [8,6]:
        for role in ['G','D']:
            for constant in [False,True]:
                x=torch.arange(batch*7,dtype=torch.float64).reshape(batch,1,7)/30
                if constant:x.fill_(.25)
                x.requires_grad_();y=torch.arange(batch*7,dtype=torch.float64).reshape(batch,1,7).sin();q=y*.7+.2
                mask=torch.ones_like(y,dtype=torch.bool);mask[0,0,0]=False;mask[-1,0,-1]=False
                q[~mask]=float('nan')
                out=dict(fused=x,local=x,context=x)
                # Isolate new auxiliary gradient; original full-support PCC is tested separately.
                zero=lambda o,t:o['fused'].sum()*0
                loss,lp,tm,qm,n=c.masked_objective(out,y,q,mask,role,zero);grad=torch.autograd.grad(loss,x)[0]
                xx=x.detach().numpy();yy=y.numpy();qq=q.numpy();mm=mask.numpy();expected=np.zeros_like(xx)
                expected[mm]=.2*(xx[mm]-yy[mm])/mm.sum() if role=='G' else .1*(2*xx[mm]-yy[mm]-qq[mm])/mm.sum()
                difference=float(np.max(np.abs(grad.numpy()-expected)));maxgrad=max(maxgrad,difference);d.need(difference<1e-14,'Hand-calculated globally weighted mask gradients')
                objective=float(np.mean((xx[mm]-yy[mm])**2))
                if role=='D':objective=.5*(objective+float(np.mean((xx[mm]-qq[mm])**2)))
                d.need(abs(float(loss)-.1*objective)<1e-14 and bool((grad[~mask]==0).all()),'Invalid q/point never enters loss or gradient')
                paired=model.objective(out,y);full=c.masked_objective(out,y,q,mask,role,model.objective)[0]
                d.need(torch.equal(full,paired+.1*(tm if role=='G' else .5*(tm+qm))),'Original PCC full support unchanged')
                cases.append(dict(batch=batch,role=role,constant=constant,valid_points=n,max_gradient_error=difference))
    student=[];old=[]
    for i,n in enumerate([4001,6001]):
        row=dict(record=str(i),subject='p',common_samples=n,eeg_path=str(i)+'.x',envelope_path=str(i)+'.y');student.append(row)
        old.append(dict(row,offset=100*i,readout_windows=(n-192)//96+1))
    joined=c.joined(student,list(reversed(old)));d.need([x['offset'] for x in joined]==[0,100],'Key join preserves oldphase offsets and student order')
    for n in [4001,6001]:
        mask=c.support(n);pred=np.ones(((n-192)//96+1,192));hann=np.hanning(192);weight=np.zeros(n)
        for i in range(len(pred)):weight[i*96:i*96+192]+=hann
        d.need(np.array_equal(mask,weight>0),'Full common positive Hann includes first4 fallback')
        # Verify existing true-tail mapping without any neural forward.
        used=np.zeros(n,int)
        for a in data.starts(n):
            first=max(a,(n//1920)*1920) if a==n-1920 and n%1920 else a;used[first:a+1920]+=1
        d.need(np.array_equal(used,np.ones(n,int)),'Every deploy coordinate assigned exactly once')
    raw=np.arange(9,dtype=np.float64);aff=c.affine_once(raw,(2.,.5));d.need(np.array_equal(aff,2*raw+.5),'Exactly one physical affine')
    rejected=False
    try:c.affine_once(aff,(2.,.5),already_affined=True)
    except RuntimeError:rejected=True
    d.need(rejected,'Explicit already-affined reference rejected')
    d.need(np.array_equal(c.teacher_mean(raw,raw*2,raw*6),raw*3),'Equal three family means, not half C6 half E3')
    initial=[]
    for seed in d.SEEDS:
        before=torch.get_rng_state().clone();n1=model.make('L_E',seed);n2=model.make('L_E',seed)
        d.need(torch.equal(before,torch.get_rng_state()) and model.common_hash(n1)==model.common_hash(n2),'G/D exact same initializer and unchanged global CPU RNG')
        initial.append(dict(seed=seed,common_initial_sha256=model.common_hash(n1),parameters=sum(x.numel() for x in n1.parameters())))
        fake=object.__new__(data.Grid);fake.windows=24686
        a=fake.permutation(seed,0);b=np.random.default_rng(np.random.SeedSequence([seed,44,0])).permutation(24686)
        d.need(np.array_equal(a,b),'Original no-replacement ordering algorithm identical')
    # Tiny CPU IO uses the very same atomic writer; saved evidence is retained.
    state={'epoch':3,'next_step':4,'updates':7,'RNG':torch.get_rng_state(),'model':{'toy':torch.arange(5)}}
    path=d.ROOT/'PURE_ATOMIC_STATE.pt';d.atomic_torch(path,state);loaded=torch.load(path,map_location='cpu',weights_only=True)
    d.need(loaded['epoch']==3 and torch.equal(loaded['RNG'],state['RNG']) and torch.equal(loaded['model']['toy'],state['model']['toy']),'Atomic state serialization equality, not continuation claim')
    d.write(d.ROOT/'SYNTHETIC.json',dict(passed=True,cases=cases,max_gradient_error=maxgrad,initializers=initial,record_key_join=True,Hann_and_true_tail=True,affine_once_rejection=True,scientific_array_reads=0,real_NN_calls=0,optimizer_updates=0,CUDA_used=False,loading_not_resume_validation=True))
    print('D49 PURE PASS',flush=True)

if __name__=='__main__':main()
