"""Pure unequal-person augmented-LS reference for all four new feature subsets."""
from pathlib import Path
import json
import numpy as np
import pub_01_s03_ss07_internal_readout as d
import pub_01_s03_ss07_internal_readout_core as c

def run():
    rng=np.random.default_rng(2026);records=[];xs=[];ys=[];subjects=[]
    for subject,n in [('a',150),('a',173),('b',211),('c',157)]:
        x=np.asarray(rng.normal(size=(98,n)),order='F');x[97]=2.;y=(x.T@rng.normal(0,.02,98)+rng.normal(0,.1,n))[:,None]
        m=c.ridge.Moments(98,1);m.add(x,y);records.append((subject,m));xs.append(x.T);ys.append(y[:,0]);subjects.extend([subject]*n)
    X=np.concatenate(xs);Y=np.concatenate(ys);person_n={s:subjects.count(s) for s in set(subjects)};w=np.array([1./(3*person_n[s]) for s in subjects]);maximum=0.;normalization=0.
    for role,ids in c.ROLES.items():
        stats=c.ridge.weighted_train([(s,c.subset(m,role)) for s,m in records]);beta,bias,error=c.ridge.solve(stats,c.ridge.decompose(stats),c.ridge.ALPHAS,[0]*9)
        raw=X[:,ids];mean=(w[:,None]*raw).sum(0);constant=np.ptp(raw,axis=0)==0;std=np.sqrt((w[:,None]*(raw-mean)**2).sum(0));std[constant]=1.;xx=(raw-mean)/std;xx[:,constant]=0
        ym=float(w@Y);normalization=max(normalization,float(np.max(np.abs(mean-stats['xmean']))),abs(ym-stats['ymean'][0]))
        for k,alpha in enumerate(c.ridge.ALPHAS):
            aug=np.vstack((np.sqrt(w)[:,None]*xx,np.sqrt(alpha)*np.eye(len(ids))));target=np.concatenate((np.sqrt(w)*(Y-ym),np.zeros(len(ids))))
            standard=np.linalg.lstsq(aug,target,rcond=None)[0];expected=standard/std;expected[constant]=0.;intercept=ym-mean@expected
            maximum=max(maximum,float(np.max(np.abs(beta[:,k]-expected))),abs(float(bias[k])-intercept))
    if maximum>2e-9 or normalization>2e-12:raise RuntimeError('Four-role weighted augmented-LS/normalization reference')
    result=dict(passed=True,feature_roles=list(c.ROLES),mock_coefficient_vectors=36,raw_coefficient_max_abs=maximum,TRAIN_moments_max_abs=normalization,expert_NN=0,real_EEG_or_target_reads=0,real_probe_fits=0,optimizer_updates=0)
    d.write(d.ROOT/'FORMAL_SYNTHETIC_V01.json',result);print(json.dumps(result))
if __name__=='__main__':run()
