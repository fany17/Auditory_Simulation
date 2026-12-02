"""D36 FP64 tapered residual energies; no models or data loading."""
import numpy as np
N=3840;FS=64.;BANDS=[(0,.5),(.5,1),(1,2),(2,4),(4,8),(8,16),(16,32)]
ATOL=2e-12;RTOL=2e-11
ENERGIES=['target_power','pred_T_power','pred_W_power','pred_C_power','err_T_power','err_W_power','err_C_power','err_TW_cross']
BIAS=['bias_T','bias_W','bias_C','segment_bias_square_T','segment_bias_square_W','segment_bias_square_C','raw_MSE_T','raw_MSE_W','raw_MSE_C']
WINDOW=.5-.5*np.cos(2*np.pi*np.arange(N)/(N-1));W2=float(WINDOW@WINDOW)
FREQUENCIES=np.fft.rfftfreq(N,1/FS)
BIN=np.minimum(np.searchsorted([.5,1,2,4,8,16,32],FREQUENCIES,side='right'),6)
FOLD=np.full(len(FREQUENCIES),2.);FOLD[[0,-1]]=1.
SCALE=FOLD/(N*W2)


def close(a,b,audit):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('Finite spectral identity')
    diff=np.abs(a-b);bound=ATOL+RTOL*np.maximum(np.abs(a),np.abs(b))
    audit['checks']+=a.size;audit['max_abs']=max(audit['max_abs'],float(diff.max(initial=0)))
    audit['max_bound_fraction']=max(audit['max_bound_fraction'],float((diff/bound).max(initial=0)))
    if (diff>bound).any():raise RuntimeError('Frozen absolute+relative FP64 identity gate')


def spans(mask):
    mask=np.asarray(mask)
    if mask.dtype!=np.bool_ or mask.ndim!=1:raise RuntimeError('Original bool1D mask')
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [(int(a),int(z)) for a,z in zip(edges[::2],edges[1::2])]


def segment_geometry(mask):
    return [(a+i*N,a+(i+1)*N) for a,z in spans(mask) for i in range((z-a)//N)]


def compute(t,w,y,audit):
    raw=np.array([y,t,w,(np.asarray(t)+w)/2],dtype=np.float64)
    if raw.shape!=(4,N) or not np.isfinite(raw).all():raise RuntimeError('Complete finite same-coordinate segment')
    centered=raw-raw.mean(1,keepdims=True);tapered=centered*WINDOW
    F=np.fft.rfft(tapered,axis=1);eT=F[1]-F[0];eW=F[2]-F[0];eC=F[3]-F[0]
    allF=np.concatenate((F,np.array([eT,eW,eC])),axis=0)
    auto=(allF.real**2+allF.imag**2)*SCALE
    residual=raw[1:]-raw[0];rescenter=residual-residual.mean(1,keepdims=True)
    time_power=np.concatenate((np.sum(tapered**2,axis=1)/W2,np.sum((rescenter*WINDOW)**2,axis=1)/W2))
    close(auto.sum(1),time_power,audit)
    cross=(eT*np.conj(eW)).real*SCALE
    E=np.column_stack([np.bincount(BIN,weights=a,minlength=7) for a in list(auto)+[cross]])
    close(E[:,6],.25*(E[:,4]+E[:,5]+2*E[:,7]),audit)
    b=residual.mean(1);mse=np.mean(residual**2,axis=1)
    close(mse,np.mean(rescenter**2,axis=1)+b*b,audit)
    B=np.r_[b,b*b,mse]
    if not np.isfinite(E).all() or not np.isfinite(B).all():raise RuntimeError('Finite powers/bias')
    return E,B


def fields(E):
    d=dict(zip(ENERGIES,map(float,E)))
    for j,k in enumerate(['T','W','C']):d['err_'+k+'_target_ratio']=float(E[j+4]/E[0]) if E[0]>0 else 'NA'
    denominator=np.sqrt(E[4]*E[5])
    rho=float(E[7]/denominator) if denominator>0 else 'NA'
    if rho!='NA' and abs(rho)>1+RTOL:raise RuntimeError('Band/segment pooled signed spectral correlation bound')
    d['signed_residual_spectral_corr']=rho
    return d


def fresh_audit():return dict(checks=0,max_abs=0.,max_bound_fraction=0.)


def equal_person_pool(stats):
    if not stats or any(n<=0 for E,B,n in stats):raise RuntimeError('Defined contributing people only')
    return np.mean([E/n for E,B,n in stats],axis=0),np.mean([B/n for E,B,n in stats],axis=0)


def synthetic():
    audit=fresh_audit();n=np.arange(N);y=np.sin(2*np.pi*2*n/FS);r=np.cos(2*np.pi*5*n/FS)
    E,B=compute(y+r,y+r,y,audit);close(E[:,6],E[:,4],audit)
    assert all(fields(row)['signed_residual_spectral_corr']>1-RTOL for row in E if row[4]>0 and row[5]>0)
    E2,B2=compute(y+r,y-r,y,audit);close(E2[:,6],np.zeros(7),audit)
    assert all(fields(row)['signed_residual_spectral_corr']<-1+RTOL for row in E2 if row[4]>1e-20 and row[5]>1e-20)
    zero=np.zeros(N);E0,B0=compute(zero,zero,zero,audit)
    assert all(fields(row)['signed_residual_spectral_corr']=='NA' and fields(row)['err_T_target_ratio']=='NA' for row in E0)
    const=np.ones(N)*3;Ec,Bc=compute(const,const,zero,audit);close(Ec,np.zeros_like(Ec),audit);close(Bc,np.r_[np.ones(3)*3,np.ones(6)*9],audit)
    for hz in [.5,1,2,4,8,16,32]:
        idx=int(round(hz*N/FS));expected=min(int(np.searchsorted([.5,1,2,4,8,16,32],hz,side='right')),6)
        assert BIN[idx]==expected
    assert (FOLD[0],FOLD[-1])==(1,1) and all(FOLD[1:-1]==2) and len(BIN)==N//2+1
    # Exact-bin sine has symmetric-Hann leakage at adjacent bins: test total power
    # and non-boundary band dominance, not the false premise of a delta spectrum.
    known=np.sin(2*np.pi*3*n/FS);Ey,_=compute(known,known,known,audit);assert Ey[3,0]>.99*Ey[:,0].sum()
    nyquist=(-1.)**n;En,_=compute(nyquist,nyquist,nyquist,audit);close(En[:,0].sum(),1.,audit);assert En[-1,0]>.99
    mask=np.r_[np.zeros(1,bool),np.ones(N+5,bool),np.zeros(3,bool),np.ones(N*2+8,bool)]
    assert segment_geometry(mask)==[(1,N+1),(N+9,2*N+9),(2*N+9,3*N+9)]
    # Ratios after energy pooling differ from mean ratios; preserve NA at zero.
    pooled=(np.array([1.,0,0,0,1,1,1,1])+np.array([9.,0,0,0,3,3,3,-3]))/2
    assert fields(pooled)['err_T_target_ratio']==.4
    a=np.ones((7,8));b=np.zeros(9);EP,BP=equal_person_pool([(a,b,1),(a*27,b,3)]);close(EP,a*5,audit)
    return dict(passed=True,**audit,atol=ATOL,rtol=RTOL,real_cache_reads=0,NN=0,optimizer_updates=0,
        cases=['Parseval','cross_identity','same_residual','opposite_residual','zero_target_and_residual','constant_bias_DC_separate','band_edges_and_Nyquist','known_sine','mask_gaps_and_tail','pooled_ratio_not_mean_of_ratios'])
