"""D37 weighted ridge/score/selection/I/O checks on synthetic arrays only."""
from collections import Counter
import io
import itertools
import numpy as np
import pub_01_s03_ss07_residual_probe_core as c


def run():
    rng=np.random.default_rng(3712);records=[];XX=[];YY=[];subjects=[]
    for subject,n in [('A',7),('A',11),('B',17),('C',5)]:
        x=rng.normal(size=(n,6));x[:,5]=5.;x[:,4]=x[:,0]*2
        y=rng.normal(size=(n,4));y[:,0]+=.4*x[:,0];y[:,3]=3.
        m=c.Moments(6);m.add(np.asfortranarray(x[:3].T),y[:3]);m.add(np.asfortranarray(x[3:].T),y[3:])
        records.append((subject,m));XX.append(x);YY.append(y);subjects += [subject]*n
    stats=c.weighted_train(records);eig=c.decompose(stats);ids=np.tile(np.arange(4),9);alphas=np.repeat(c.ALPHAS,4)
    beta,intercept,equation=c.solve(stats,eig,alphas,ids)
    x=np.vstack(XX);y=np.vstack(YY);counts=Counter(subjects);weights=np.array([1/(len(counts)*counts[s]) for s in subjects]);xm=weights@x;ym=weights@y
    const=np.ptp(x,axis=0)==0;xs=np.sqrt(np.where(const,1.,weights@((x-xm)**2)));z=(x-xm)/xs;z[:,const]=0
    if not np.allclose(stats['xmean'],xm,atol=1e-13,rtol=1e-13) or np.allclose(xm,x.mean(0)):raise RuntimeError('Person not record or point weights')
    max_coefficient=max_prediction=0.
    for j,alpha in enumerate(c.ALPHAS):
        a=np.vstack([np.sqrt(weights)[:,None]*z,np.sqrt(alpha)*np.eye(6)])
        b=np.vstack([np.sqrt(weights)[:,None]*(y-ym),np.zeros((6,4))])
        standard=np.linalg.lstsq(a,b,rcond=None)[0];direct=standard/xs[:,None];direct[const]=0;direct[:,3]=0;offset=ym-xm@direct
        actual=beta[:,j*4:(j+1)*4];actual_b=intercept[j*4:(j+1)*4]
        if not np.allclose(actual,direct,atol=c.SYNTH_ATOL,rtol=c.SYNTH_RTOL) or not np.allclose(actual_b,offset,atol=c.SYNTH_ATOL,rtol=c.SYNTH_RTOL):raise RuntimeError('Weighted augmented ridge coefficient equivalence')
        pred=x@actual+actual_b;reference=x@direct+offset
        if not np.allclose(pred,reference,atol=c.SYNTH_ATOL,rtol=c.SYNTH_RTOL):raise RuntimeError('Physical coefficient/intercept equivalence')
        max_coefficient=max(max_coefficient,float(np.max(np.abs(actual-direct))));max_prediction=max(max_prediction,float(np.max(np.abs(pred-reference))))
    if (beta[5]!=0).any() or (beta[:,3::4]!=0).any() or not np.allclose(intercept[3::4],3.,atol=1e-13):raise RuntimeError('Constant feature/response exact physical fallback')
    raw=np.arange(70*3,dtype=np.float64).reshape(70,3);design=c.design(raw,5,20,leads=[0,1,2])
    direct=np.array([[raw[t+l,k] for l in [0,1,2] for k in range(3)] for t in range(5,20)]).T
    assert np.array_equal(design,direct);c.design(raw,60,68,leads=[0,1,2])
    rejected=False
    try:c.design(raw,60,69,leads=[0,1,2])
    except RuntimeError:rejected=True
    assert rejected
    families=['A','B','C','D'];logical=[]
    for outer in families:
        for val in families:
            if outer!=val:logical.append(tuple(sorted(set(families)-{outer,val})))
    assert len(logical)==12 and len(set(logical))==6 and all(n==2 for n in Counter(logical).values())
    assert all(outer not in train for outer in families for train in [set(families)-{outer}])
    # Shared residual selection averages3 physical-output scores, never best seed.
    candidates=[dict(alpha=1e-6,r=np.mean([.1,.2,.3]),MSE=.2),dict(alpha=1e-5,r=np.mean([.21,.21,.21]),MSE=.4)]
    assert c.choose(candidates)['alpha']==1e-5
    assert c.choose([dict(alpha=1,r=.2,MSE=.4),dict(alpha=10,r=.2,MSE=.3),dict(alpha=100,r=.2,MSE=.3)])['alpha']==100
    assert c.choose([dict(alpha=1,r=.2+1e-15,MSE=2),dict(alpha=100,r=.2,MSE=.1)])['alpha']==1
    target=rng.normal(size=64);base=rng.normal(size=64);pred=np.column_stack([base,base+2,np.ones(64)*3])
    r,mse,pc,yc=c.scores(pred,target)
    assert abs(r[0]-r[1])<=c.SCORE_ATOL+c.SCORE_RTOL*abs(r[0]) and r[2]==0 and pc[2] and not yc.any()
    assert c.scores(pred,np.ones(64))[3].all()
    f=io.TextIOWrapper(io.BytesIO(),encoding='utf-8');f.write('synthetic scalar');c.safe_close([f]);c.safe_close([f]);assert f.closed
    return dict(passed=True,weighted_augmented_ridge_max_coefficient_abs=max_coefficient,weighted_prediction_max_abs=max_prediction,
        normalized_normal_equation_max_abs=float(equation.max()),synthetic_coefficient_atol=c.SYNTH_ATOL,synthetic_coefficient_rtol=c.SYNTH_RTOL,
        score_atol=c.SCORE_ATOL,score_rtol=c.SCORE_RTOL,synthetic_coefficient_vectors=36,
        cases=['unequal_people_and_records','streamed_raw_moments','weighted_augmented_ridge_all9alpha','constant_feature_and_response','raw_intercept_and_lambda_scale','chronological_lead_major_layout','legal_future_boundary_no_padding','6inner_unique_sets_12logical','shared3seed_physical_selection','strict_ties_r_MSE_larger_alpha','constant_score_flags','intercept_r_invariance','idempotent_TextIOWrapper_close'],
        real_EEG_reads=0,real_cache_reads=0,real_probe_fits=0,expert_NN=0)
