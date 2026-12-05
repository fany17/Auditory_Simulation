"""Independent D40 single experts and fixed linear combinations and physical score aggregation.

No training, learned weights, performance-dependent selection or model imports.
The eventual adapter must bind original manifests and compare complete tables.
"""
from collections import defaultdict
import math
import numpy as np

RULES = ('T1024','T2026','T31415','W1024','W2026','W31415',
         'C_1024','C_2026','C_31415','T3','W3','C6')
MIX_WEIGHTS = np.array([[.5,0,0,1/3,0,1/6],
                        [0,.5,0,1/3,0,1/6],
                        [0,0,.5,1/3,0,1/6],
                        [.5,0,0,0,1/3,1/6],
                        [0,.5,0,0,1/3,1/6],
                        [0,0,.5,0,1/3,1/6]], dtype=np.float64)
WEIGHTS = np.concatenate((np.eye(6,dtype=np.float64),MIX_WEIGHTS),axis=1)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def evaluate(waves, valid, start, stop, expected_samples):
    require(waves.dtype == np.float64 and waves.ndim == 2 and waves.shape[1] == 7,
            'Exact seven-column FP64 cached physical waves')
    require(valid.dtype == np.bool_ and valid.shape == (len(waves),), 'Same physical mask')
    require(0 <= start < stop <= len(waves) and stop-start == 3840, 'Original block coordinate')
    mask=valid[start:stop]
    require(int(mask.sum()) == expected_samples and expected_samples > 1, 'Original effective support')
    selected=np.asarray(waves[start:stop][mask], dtype=np.float64)
    require(np.isfinite(selected).all(), 'Finite original cache values')
    # Fixed 6x12 matrix is independent of the production mean implementation.
    pred=selected[:,:6] @ WEIGHTS
    y=selected[:,6]; yc=y-y.mean(); centered=pred-pred.mean(0)
    den=np.sqrt(np.sum(centered**2,axis=0)*np.sum(yc**2))
    defined=(np.ptp(pred,axis=0)>0)&(np.ptp(y)>0)&(den>0)
    corr=np.zeros(12)
    corr[defined]=np.sum(centered[:,defined]*yc[:,None],axis=0)/den[defined]
    mse=np.sum((pred-y[:,None])**2,axis=0)/expected_samples
    require(np.isfinite(corr).all() and np.isfinite(mse).all(), 'Finite physical statistics')
    return dict(zip(RULES,zip(corr.tolist(),mse.tolist())))


def aggregate(blocks, omitted_group=None):
    """Canonical rows: rule/subject/group/record/start/stop/r/MSE."""
    values=defaultdict(list); identities=set(); all_people=set()
    for row in blocks:
        all_people.add(row['subject'])
        if row['group']==omitted_group:
            continue
        key=(row['rule'],row['record'],row['start'],row['stop'])
        require(key not in identities, 'Unique physical block per rule')
        identities.add(key)
        require(math.isfinite(row['r']) and math.isfinite(row['MSE']), 'Finite scored block')
        values[row['rule'],row['subject']].append((row['r'],row['MSE']))
    people={key:(math.fsum(v[0] for v in rows)/len(rows),math.fsum(v[1] for v in rows)/len(rows),len(rows)) for key,rows in values.items()}
    means={}
    for rule in RULES:
        group=[v for (r,s),v in people.items() if r==rule]
        require(bool(group), 'Nonempty all-rule support')
        means[rule]=(math.fsum(v[0] for v in group)/len(group),math.fsum(v[1] for v in group)/len(group))
    present={s for r,s in people}
    return people,means,sorted(all_people-present)


def synthetic():
    n=3840;t=np.linspace(-2,2,n);noise=np.sin(np.arange(n)*.31)
    x=np.column_stack((t+noise,t-noise,2*t+.1*noise,
                       .5*t+.2*noise,1.2*t-.3*noise,t+.7*noise,t))
    valid=np.ones(n,bool);valid[0]=False
    result=evaluate(x,valid,0,n,n-1)
    r1=np.corrcoef(x[1:,0],x[1:,6])[0,1]
    r2=np.corrcoef(x[1:,1],x[1:,6])[0,1]
    pooled=np.corrcoef((x[1:,0]+x[1:,1])/2,x[1:,6])[0,1]
    require(abs(pooled-(r1+r2)/2)>.01, 'Waveform average is not correlation average')
    expected=np.column_stack((x[:,:6],(x[:,0]+x[:,3])*.5,(x[:,1]+x[:,4])*.5,
                             (x[:,2]+x[:,5])*.5,x[:,:3].mean(1),x[:,3:6].mean(1),x[:,:6].mean(1)))
    error=0.
    for j,rule in enumerate(RULES):
        rr=np.corrcoef(expected[valid,j],x[valid,6])[0,1]
        mm=np.mean((expected[valid,j]-x[valid,6])**2)
        error=max(error,abs(result[rule][0]-rr),abs(result[rule][1]-mm))
    require(error<2e-12, 'Independent matrix and direct fixed-formula scores')
    blocks=[]
    for rule in RULES:
        for subject,groups in [('a',['x']),('b',['x','y','y'])]:
            for i,group in enumerate(groups):
                blocks.append(dict(rule=rule,subject=subject,group=group,record=subject,
                                   start=i*n,stop=(i+1)*n,r=.9 if subject=='a' else .1,MSE=1.))
    people,mean,missing=aggregate(blocks)
    require(all(abs(v[0]-.5)<1e-14 for v in mean.values()) and not missing,
            'Equal-person average not pooled blocks')
    people,mean,missing=aggregate(blocks,omitted_group='x')
    require(missing==['a'] and all(abs(v[0]-.1)<1e-14 for v in mean.values()),
            'Leave-group regroup and explicit absent person')
    rejected=0
    for mask,count in [(valid,n),(np.zeros(n,bool),0)]:
        try:evaluate(x,mask,0,n,count)
        except AssertionError:rejected+=1
    try:aggregate(blocks+[blocks[0]])
    except AssertionError:rejected+=1
    require(rejected==3, 'Wrong support, empty support and duplicates rejected')
    return dict(passed=True,max_abs=error,rejected_counterexamples=rejected,
                real_arrays=0,NN=0,fits=0,optimizer_updates=0)
