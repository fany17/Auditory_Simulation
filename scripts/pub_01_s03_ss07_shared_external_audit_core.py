"""Independent fixed Ccap physical reconstruction for D41 cache point checks.

No production imports, fitting, optimizer or EEG model invocation.
"""
import math
import numpy as np


def physical(z, raw, affine, stats, coefficients, intercept, length):
    n=(length-192)//96+1
    assert z.shape==(n,8,192) and raw.shape==(n,192)
    assert coefficients.shape==(3264,192) and intercept.shape==(192,)
    assert affine['a']>0 and np.isfinite(z).all() and np.isfinite(raw).all()
    base=affine['a']*raw.astype(np.float64)+affine['b']
    native=base.copy()
    def transform(v,i):
        out=(v-stats['mean_'+str(i)])/stats['std_'+str(i)]
        out[:,stats['constant_'+str(i)]]=0
        return out
    if n>4:
        zz=transform(z[4:].astype(np.float64).reshape(n-4,1536),0)
        design=np.concatenate((zz/math.sqrt(1536),transform(base[4:],1)/math.sqrt(192),
                               transform(zz*zz,2)/math.sqrt(1536)),axis=1)
        native[4:]+=design@coefficients+intercept
    numerator=np.zeros(length);denominator=np.zeros(length);h=np.hanning(192)
    for i in range(n):
        start=i*96;numerator[start:start+192]+=native[i]*h;denominator[start:start+192]+=h
    support=denominator>0
    numerator[support]/=denominator[support]
    assert np.isfinite(native).all() and np.isfinite(numerator).all()
    return numerator,support,native


def synthetic():
    rng=np.random.default_rng(120341);n=7;length=(n-1)*96+192+13
    z=rng.normal(size=(n,8,192)).astype(np.float32);raw=rng.normal(size=(n,192)).astype(np.float32)
    affine={'a':1.3,'b':-.2};stats={}
    for k,width in enumerate([1536,192,1536]):
        stats['mean_'+str(k)]=rng.normal(size=width)
        stats['std_'+str(k)]=rng.uniform(.5,1.5,size=width)
        stats['constant_'+str(k)]=np.arange(width)%17==0
    coef=rng.normal(size=(3264,192))*1e-5;bias=rng.normal(size=192)*.001
    wave,mask,native=physical(z,raw,affine,stats,coef,bias,length)
    expected=affine['a']*raw.astype(np.float64)+affine['b']
    for k in range(4,n):
        # Rowwise reference and explicit split linear algebra, independent of design stack.
        a=(z[k].astype(np.float64).reshape(-1)-stats['mean_0'])/stats['std_0'];a[stats['constant_0']]=0
        b=(expected[k]-stats['mean_1'])/stats['std_1'];b[stats['constant_1']]=0
        c=(a*a-stats['mean_2'])/stats['std_2'];c[stats['constant_2']]=0
        expected[k]+=a@coef[:1536]/math.sqrt(1536)+b@coef[1536:1728]/math.sqrt(192)+c@coef[1728:]/math.sqrt(1536)+bias
    error=float(np.max(abs(native-expected)));assert error<2e-12
    assert np.array_equal(native[:4],expected[:4])
    reference=np.zeros(length);h=np.hanning(192)
    for t in range(length):
        pieces=[(expected[i,t-i*96],h[t-i*96]) for i in range(n) if 0<=t-i*96<192]
        denominator=math.fsum(b for a,b in pieces)
        if denominator>0:reference[t]=math.fsum(a*b for a,b in pieces)/denominator
    error=max(error,float(np.max(abs(wave-reference))));assert error<2e-12
    legal=np.zeros(length,bool);legal[1:(n-1)*96+191]=True;assert np.array_equal(mask,legal)
    return dict(passed=True,max_abs=error,first4_fallback=True,constant_columns_zero=True,
                normalized_latent_square=True,explicit_Hann_reference=True,
                scientific_arrays_read=0,expert_NN=0,optimizer_updates=0)
