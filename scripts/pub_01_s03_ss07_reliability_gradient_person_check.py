"""D32 supplementary synthetic check; immutable V01 source/protocol unchanged."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_reliability_gradient_diagnostic_20261130')
CORE=ROOT.parent/'s03_reliability_gradient_core_20261130.py'


def main():
    p=json.loads((ROOT/'PROTOCOL_V01.json').read_text());os.sched_setaffinity(0,p['cpu_affinity'])
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    import numpy as np
    import torch
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('d32_fixed_person_check_core',CORE)
    c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    start,cpu=time.monotonic(),time.process_time();rng=np.random.default_rng(3201)
    max_ad=max_fd=max_manual=0.;tested=0
    counts=np.asarray([1+j%3 for j in range(49)])
    labels=np.repeat(np.asarray([f'sub-{j:03d}' for j in range(49)]),counts)
    for frame,scale in [(512,1.),(512,1e-5),(3840,1.),(3840,1e-5)]:
        n=len(labels)*frame;waves=rng.normal(size=(n,4))*scale;waves[:,3]=1.
        feature=rng.normal(size=(n,4));keep=np.ones(n,bool);keep[::97]=False
        # Person1 has two windows: one undefined physical correlation and one
        # defined. No geometry/performance-driven person exclusion is allowed.
        waves[frame:2*frame,2]=.3*scale
        for size in [1,5]:
            for endpoint in ['initial','nonzero']:
                parameters=np.zeros(size) if endpoint=='initial' else np.linspace(-.17,.12,size)
                for physical in [False,True]:
                    s=c.sufficient(waves,keep,feature,parameters,frame)
                    persons,vector=c.person_summaries(s,labels,physical)
                    assert vector is not None and len(persons)==49
                    # Explicit inverse-person-window weighting, independent of
                    # person_summaries. It is intentionally not global window mean.
                    manual_m=manual_p=0.
                    for subject in sorted(set(labels)):
                        hit=labels==subject;domain=hit&s['physical'] if physical else hit
                        manual_m+=float(np.sum(s['E'][hit]/s['count'][hit]))/(49*int(hit.sum()))
                        rr=s['physical_r'][domain] if physical else s['r'][domain]
                        manual_p+=float(np.sum(1-rr))/(49*int(domain.sum()))
                    max_manual=max(max_manual,abs(manual_m-vector[0]),abs(manual_p-vector[1]))
                    pp=torch.tensor(parameters,dtype=torch.float64,requires_grad=True)
                    f=torch.tensor(feature,dtype=torch.float64);a=torch.tensor(waves[:,0],dtype=torch.float64)
                    b=torch.tensor(waves[:,1],dtype=torch.float64);y=torch.tensor(waves[:,2].reshape(-1,frame),dtype=torch.float64)
                    mask=torch.tensor(keep.reshape(-1,frame),dtype=torch.float64)
                    z=pp[0] if size==1 else pp[0]+f@pp[1:]
                    pred=(b+(.25+.5*torch.sigmoid(z))*(a-b)).reshape(-1,frame)
                    count=mask.sum(1,keepdim=True);u=(pred-(pred*mask).sum(1,keepdim=True)/count)*mask
                    v=(y-(y*mask).sum(1,keepdim=True)/count)*mask
                    mse=((pred-y).square()*mask).sum(1)/count[:,0]
                    losses_m=[];losses_p=[]
                    for subject in sorted(set(labels)):
                        hit=labels==subject;domain=hit&s['physical'] if physical else hit
                        index=np.flatnonzero(domain)
                        product=u[index].square().sum(1)*v[index].square().sum(1)
                        den=torch.sqrt(product) if physical else torch.sqrt(product.clamp_min(1e-10))
                        rr=(u[index]*v[index]).sum(1)/den
                        losses_m.append(mse[np.flatnonzero(hit)].mean());losses_p.append((1-rr).mean())
                    lm=sum(losses_m)/49;lp=sum(losses_p)/49
                    gm=torch.autograd.grad(lm,pp,retain_graph=True)[0].numpy();gp=torch.autograd.grad(lp,pp)[0].numpy()
                    max_ad=max(max_ad,float(np.max(np.abs(gm-vector[2:2+size]))),float(np.max(np.abs(gp-vector[2+size:]))))
                    for j in range(size):
                        plus=parameters.copy();minus=parameters.copy();plus[j]+=1e-6;minus[j]-=1e-6
                        vp=c.person_summaries(c.sufficient(waves,keep,feature,plus,frame),labels,physical)[1]
                        vm=c.person_summaries(c.sufficient(waves,keep,feature,minus,frame),labels,physical)[1]
                        for term,offset in [(0,2),(1,2+size)]:max_fd=max(max_fd,abs((vp[term]-vm[term])/2e-6-vector[offset+j]))
                    tested+=1
        # One entire person with no physical domain => full49 physical macro NA,
        # while clamped objective and that person's MSE stay present.
        na=waves.copy();na[:frame,2]=.3*scale
        ss=c.sufficient(na,keep,feature,np.zeros(5),frame)
        persons,physical_macro=c.person_summaries(ss,labels,True)
        assert physical_macro is None and persons[0]['P'] is None and persons[0]['MSE'] is not None
        assert c.person_summaries(ss,labels,False)[1] is not None
    assert max_manual<1e-10 and max_ad<1e-10 and max_fd<1e-7
    sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
    receipt=dict(passed=True,source_sha256=sha(__file__),core_sha256=sha(CORE),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),
        synthetic_persons=49,unequal_windows='1/2/3 per person',parameter_objective_cases=tested,
        maximum_manual_weighting_difference=max_manual,maximum_autograd_difference=max_ad,
        maximum_central_difference=max_fd,tests='512/3840; clamp/physical; partial physical domain; whole-person physical NA; masks; zero/nonzero1/5params',
        real_payload_reads=0,real_expert_NN_calls=0,optimizer_updates=0,
        elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu)
    with (ROOT/'SYNTHETIC_PERSON_V01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
