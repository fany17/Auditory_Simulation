"""D37 FP64 raw delayed EEG moments, person-weighted ridge and physical scores."""
from collections import Counter
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
ALPHAS=np.array([1e-6,1e-5,1e-4,1e-3,1e-2,.1,1.,10.,100.],np.float64)
LEADS=tuple(range(33));FEATURES=2112
NORMAL_EQUATION_ATOL=1e-7
SYNTH_ATOL=2e-9;SYNTH_RTOL=2e-7
SCORE_ATOL=2e-12;SCORE_RTOL=2e-11


def safe_close(handles):
    for f in handles:
        if not f.closed:f.flush();f.close()


def design(raw,a,z,leads=LEADS):
    raw=np.asarray(raw)
    if raw.ndim!=2 or not 0<=a<z or z-1+max(leads)>=len(raw) or a+min(leads)<0:raise RuntimeError('Complete legal record-local lead support; no padding')
    channels=raw.shape[1];x=np.empty((channels*len(leads),z-a),np.float64,order='F')
    for j,lead in enumerate(leads):x[j*channels:(j+1)*channels]=np.asarray(raw[a+lead:z+lead],np.float64).T
    if not np.isfinite(x).all():raise RuntimeError('Finite raw FP64 EEG design')
    return x


class Moments:
    def __init__(self,d,q=4):
        self.n=0;self.gram=np.zeros((d,d),np.float64,order='F');self.sx=np.zeros(d);self.xy=np.zeros((d,q));self.sy=np.zeros(q);self.yy=np.zeros(q)
        self.xmin=np.full(d,np.inf);self.xmax=np.full(d,-np.inf);self.ymin=np.full(q,np.inf);self.ymax=np.full(q,-np.inf)
    def add(self,x,y):
        if x.shape[1]!=len(y) or y.shape[1]!=len(self.sy) or not np.isfinite(y).all():raise RuntimeError('Finite same-support multiresponse moment')
        self.gram=dsyrk(1.,x,beta=1.,c=self.gram,lower=1,overwrite_c=1)
        self.sx+=x.sum(1);self.xy+=x@y;self.sy+=y.sum(0);self.yy+=np.square(y).sum(0);self.n+=len(y)
        self.xmin=np.minimum(self.xmin,x.min(1));self.xmax=np.maximum(self.xmax,x.max(1));self.ymin=np.minimum(self.ymin,y.min(0));self.ymax=np.maximum(self.ymax,y.max(0))


def weighted_train(records):
    """records are (subject, raw record moments); each TRAIN person sums to1/P."""
    if not records:raise RuntimeError('Nonempty actual TRAIN')
    n_person=Counter()
    for subject,m in records:n_person[subject]+=m.n
    d=len(records[0][1].sx);q=len(records[0][1].sy);gram=np.zeros((d,d),np.float64,order='F');sx=np.zeros(d);xy=np.zeros((d,q));sy=np.zeros(q);yy=np.zeros(q)
    xmin=np.full(d,np.inf);xmax=np.full(d,-np.inf);ymin=np.full(q,np.inf);ymax=np.full(q,-np.inf);total=0.
    for subject,m in records:
        w=1./(len(n_person)*n_person[subject]);gram+=w*m.gram;sx+=w*m.sx;xy+=w*m.xy;sy+=w*m.sy;yy+=w*m.yy;total+=w*m.n
        xmin=np.minimum(xmin,m.xmin);xmax=np.maximum(xmax,m.xmax);ymin=np.minimum(ymin,m.ymin);ymax=np.maximum(ymax,m.ymax)
    if not np.isclose(total,1.,atol=2e-14,rtol=2e-14):raise RuntimeError('Exact TRAIN person weights')
    covariance=gram+np.tril(gram,-1).T-np.outer(sx,sx);const=xmin==xmax;var=np.diag(covariance).copy()
    if not np.isfinite(covariance).all() or (var[~const]<=0).any():raise RuntimeError('Positive finite nonconstant TRAIN feature variance')
    covariance[const,:]=0;covariance[:,const]=0;xs=np.sqrt(np.where(const,1.,var))
    yconst=ymin==ymax;yv=yy-sy**2
    if (yv[~yconst]<=0).any():raise RuntimeError('Positive nonconstant TRAIN response variance')
    ys=np.sqrt(np.where(yconst,1.,yv));scaled=covariance/np.outer(xs,xs);scaled=(scaled+scaled.T)*.5
    rhs=(xy-sx[:,None]*sy)/(xs[:,None]*ys);rhs[const,:]=0;rhs[:,yconst]=0
    return dict(scaled=scaled,rhs=rhs,xmean=sx,xscale=xs,ymean=sy,yscale=ys,constant_features=const,constant_responses=yconst,
        TRAIN_person_points=dict(n_person),TRAIN_people=len(n_person),TRAIN_records=len(records),TRAIN_points=sum(m.n for subject,m in records),weight_sum=total)


def decompose(stats):
    eigen,basis=eigh(stats['scaled'],driver='evr',check_finite=True)
    if eigen.min()<=-min(ALPHAS)*.1:raise RuntimeError('Fixed positive ridge supports numeric PSD eigensystem')
    return eigen,basis,basis.T@stats['rhs']


def solve(stats,eigensystem,alphas,response_indices):
    """One vector per provided alpha/response pair; never solve outer grid."""
    eigen,basis,projected=eigensystem;alphas=np.asarray(alphas,np.float64);ids=np.asarray(response_indices,np.int64)
    if alphas.shape!=ids.shape or (alphas<=0).any():raise RuntimeError('Declared coefficient vectors only')
    standard=basis@(projected[:,ids]/(eigen[:,None]+alphas[None,:]));standard[stats['constant_features']]=0
    rhs=stats['rhs'][:,ids];res=stats['scaled']@standard+standard*alphas-rhs
    bound=NORMAL_EQUATION_ATOL*np.maximum(1.,np.max(np.abs(rhs),axis=0));error=np.max(np.abs(res),axis=0)
    if not np.isfinite(standard).all() or (error>bound).any():raise RuntimeError('Fixed normalized ridge normal equation gate')
    beta=standard*stats['yscale'][ids]/stats['xscale'][:,None];beta[stats['constant_features']]=0
    beta[:,stats['constant_responses'][ids]]=0;intercept=stats['ymean'][ids]-stats['xmean']@beta
    if not np.isfinite(beta).all() or not np.isfinite(intercept).all():raise RuntimeError('Finite physical raw coefficients')
    return beta,intercept,error


def scores(pred,y):
    pred=np.asarray(pred,np.float64);y=np.asarray(y,np.float64)
    if pred.ndim==1:pred=pred[:,None]
    if pred.shape[0]!=len(y) or len(y)<2 or not np.isfinite(pred).all() or not np.isfinite(y).all():raise RuntimeError('Finite complete physical score support')
    pc=pred-pred.mean(0);yc=y-y.mean();pp=np.square(pc).sum(0);yy=float(yc@yc)
    pconstant=np.ptp(pred,axis=0)==0;target_constant=np.ptp(y)==0
    r=np.zeros(pred.shape[1]);defined=(~pconstant)&(~target_constant)&(pp>0)&(yy>0)
    r[defined]=(pc[:,defined].T@yc)/(np.sqrt(pp[defined])*np.sqrt(yy))
    mse=np.square(pred-y[:,None]).mean(0)
    if not np.isfinite(r).all() or not np.isfinite(mse).all():raise RuntimeError('Finite scalar scores; no epsilon ordering')
    return r,mse,pconstant,np.full(pred.shape[1],target_constant,dtype=bool)


def choose(rows):
    if not rows or any(not np.isfinite([r['r'],r['MSE']]).all() for r in rows):raise RuntimeError('Complete finite inner candidates')
    return max(rows,key=lambda row:(row['r'],-row['MSE'],row['alpha']))


def stats_arrays(stats):
    return {k:stats[k] for k in ['xmean','xscale','ymean','yscale','constant_features','constant_responses']}
