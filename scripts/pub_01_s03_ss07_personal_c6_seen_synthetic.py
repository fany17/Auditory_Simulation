"""D40 pure generated inputs: phase padding, averaging, mask and person macro."""
import numpy as np
import torch
from pub_01_s03_ss07_personal_c6_seen_run import predict_record,scores,waveform,aggregate,RULES

def run():
    class Signals:
        def __init__(self):self.x=torch.arange(20*96+192,dtype=torch.float32)[:,None].repeat(1,64);self.reads=0
        def get(self,row):self.reads+=1;return self.x,None
    class Mock:
        def __init__(self):self.shapes=[];self.coordinates=[];self.data=[]
        def eval(self):return self
        def __call__(self,x,starts):
            self.shapes.append(list(x.shape));self.coordinates.append(starts.clone());self.data.append(x.clone());return x[:,:,0]+starts[:,None]*.25
    sig=Signals();m=Mock();row=dict(common_samples=9*96+192,offset=60)
    result,count=predict_record(m,sig,row,83)
    oracle=np.stack([sig.x[i*96:i*96+192,0].numpy()+i*96*.25 for i in range(10)])
    assert np.array_equal(result,oracle) and m.shapes==[[64,192,64],[19,192,64]]
    assert count==dict(T_forward_calls=2,T_input_windows=83,T_retained_windows=10) and sig.reads==1
    assert torch.count_nonzero(m.data[0][:60])==0 and torch.count_nonzero(m.data[1][6:])==0
    assert m.coordinates[0][60:64].tolist()==[0,96,192,288] and m.coordinates[1][:6].tolist()==[384,480,576,672,768,864]
    sig2=Signals();m2=Mock();tail=dict(common_samples=192,offset=82);got,counts=predict_record(m2,sig2,tail,83)
    assert np.array_equal(got,sig2.x[:192,0].numpy()[None]) and m2.shapes==[[19,192,64]] and counts['T_input_windows']==19
    y=np.linspace(-1,1,17);noise=np.sin(np.arange(17))*2;a=y+noise;b=y-noise
    data=np.column_stack((a,y+.2,b,a*.8,b*1.2,y-.4,y))
    assert len(RULES)==12 and len(set(RULES))==12
    for i,name in enumerate(['T1024','T2026','T31415','W1024','W2026','W31415']):assert np.array_equal(waveform(data,name),data[:,i])
    err=float(np.max(abs(waveform(data,'C6')-np.mean(np.column_stack([waveform(data,r) for r in ['C_1024','C_2026','C_31415']]),axis=1))))
    assert err<1e-12 and scores((a+b)*.5,y)['r']>.999999999
    keep=np.ones(17,bool);keep[0]=False;keep[-2:]=False
    selected=data[:9][keep[:9]];manual=selected[:,:3].sum(1)/3
    assert abs(scores(waveform(selected,'T3'),selected[:,6])['MSE']-float(np.mean((manual-selected[:,6])**2)))<1e-12
    _,macro=aggregate([dict(subject='a',r=.2,MSE=.3),dict(subject='a',r=.6,MSE=.7),dict(subject='b',r=.9,MSE=1.2)])
    assert abs(macro['r']-.65)<1e-12 and abs(macro['MSE']-.85)<1e-12
    assert scores(np.zeros(17),y)['r']==0
    try:scores(np.full(17,np.nan),y)
    except RuntimeError:pass
    else:raise AssertionError('Nonfinite must fail')
    return dict(passed=True,mock_shapes=m.shapes,full_phase_total=83,retained_window_max_abs=float(np.max(abs(result-oracle))),filler_slots_zero=True,original_phase_tail_shape=True,six_average_identity_max_abs=err,mask_before_scoring=True,unequal_block_person_macro=True,constant_and_nonfinite=True,expert_NN_calls=0,scientific_arrays_read=0,optimizer_updates=0)
