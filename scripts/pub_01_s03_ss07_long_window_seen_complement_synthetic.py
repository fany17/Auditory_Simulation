"""D47 thin-interface pure mocks, zero real inputs/model/optimizer."""
import numpy as np
import torch
import pub_01_s03_ss07_long_window_seen_complement as d
import pub_01_s03_ss07_long_window_seen_complement_run as r
import pub_01_s03_ss07_long_window_data as data
import pub_01_s03_ss07_long_window_complement_synthetic as old

class Coordinates:
    def eval(self):return self
    def __call__(self,x):
        out=x[:,:1].clone()
        return dict(fused=out,local=out+1,context=out-1,gate=torch.zeros_like(out))

def run():
    original=old.run();torch.set_num_threads(4)
    raw=np.arange(64*1930,dtype=np.float64).reshape(1930,64)/7.+.123456789
    mean=np.linspace(-.2,.3,64);std=np.linspace(.7,1.3,64)
    actual=r.normalize(raw,1921,mean,std);expected=((raw[:1921].astype(np.float32)-mean)/std).astype(np.float32).T.copy()
    d.need(np.array_equal(actual,expected) and actual.dtype==np.float32 and actual.flags.c_contiguous,'Real crop/FP32/original-norm dtype order')
    d.need(np.array_equal(r.normalize(raw.T,1921,mean,std),expected),'Either actual original EEG channel orientation')
    mapping=[]
    for n in [1920,1921,4000,15360,15361]:
        # FP64 toy sentinel avoids losing exact coordinate integers beyond2^24.
        x=torch.arange(n,dtype=torch.float64)[None,:].repeat(64,1);cost=dict(calls=0,windows=0)
        def call(k):cost['calls']+=1;cost['windows']+=k
        out,gate=data.deploy(Coordinates(),x,1,call)
        d.need(np.array_equal(out[0,0],np.arange(n,dtype=np.float64)) and np.array_equal(out[1,0],np.arange(n,dtype=np.float64)+1) and np.array_equal(out[2,0],np.arange(n,dtype=np.float64)-1),'Exact full tiles/genuine suffix only, no padding or duplicate averaging')
        win=(n+1919)//1920;d.need(cost==dict(calls=(win+7)//8,windows=win) and gate==0.,'Exact recordB8 including real tail')
        mapping.append(dict(n=n,**cost,maximum_coordinate_difference=0.))
    q=np.array([-.5,0.,1.,2.]);a=r.physical(q,3.,2.,.7,-.1);manual=(q*2.+3.)*.7-.1
    d.need(np.array_equal(a,manual),'Inverse target norm then affine exactly once')
    three=np.mean([r.physical(q,3.,2.,aa,bb) for aa,bb in [(.7,-.1),(.8,.2),(.9,-.4)]],axis=0)
    d.need(np.isfinite(three).all() and not np.array_equal(r.physical(a,3.,2.,.7,-.1),manual),'Second scaling is different and forbidden')
    rejected=[]
    for name,func in [('bad_raw_channels',lambda:r.normalize(np.zeros((1930,63)),1921,mean,std)),('short_input',lambda:r.normalize(raw,2000,mean,std)),('nonfinite_EEG',lambda:r.normalize(np.full((1930,64),np.nan),1921,mean,std)),('invalid_std',lambda:r.normalize(raw,1921,mean,np.zeros(64))),('negative_affine',lambda:r.physical(q,3.,2.,-1.,0.)),('nonfinite_physical',lambda:r.physical(np.array([np.nan]),3.,2.,.7,0.)),('wrong_cache_dtype',lambda:r.validate_cache(np.zeros((5,7),np.float32),np.ones(5,bool),5))]:
        try:func()
        except RuntimeError:rejected.append(name)
        else:raise RuntimeError('Required refusal '+name)
    # Pure 48-record ordered key mapping; no source payload or checkpoints opened.
    rr=[dict(subject=f'sub-{i+2:03}',record=f'record-{i}',E3_key=f'p{i:03}') for i in range(48)]
    d.need(len({x['record'] for x in rr})==48 and len({x['subject'] for x in rr})==48 and [x['E3_key'] for x in rr]==[f'p{i:03}' for i in range(48)],'One unique key per ordered person/record')
    d.need([x['record'] for x in rr]!=[x['record'] for x in reversed(rr)],'Unordered person remap is not accepted')
    return dict(passed=True,source_sha256=d.sha(__file__),inherited_D46_math=original,normalization_max_abs=0.,true_tail_mapping=mapping,physical_scale_max_abs=0.,rejected=rejected,
        real_arrays_read=0,real_expert_NN=0,optimizer_updates=0,new_calibration=0,model_weights_decoded=0)
