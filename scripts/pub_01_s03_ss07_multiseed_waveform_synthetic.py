"""Only generated waveforms; average predictions differs from average scores."""
import numpy as np
from pub_01_s03_ss07_multiseed_waveform_run import scores,waveform,aggregate
def run():
    y=np.linspace(-1,1,17);noise=np.sin(np.arange(17))*2;a=y+noise;b=y-noise
    average=scores((a+b)*.5,y)['r'];score_mean=(scores(a,y)['r']+scores(b,y)['r'])*.5
    if not average>.999999999 or not average-score_mean>.1:raise RuntimeError('Waveform averaging is not score averaging')
    data=np.column_stack((a,y+.2,b,a*.8,b*1.2,y-.4,y));six=waveform(data,'C6');mean_c=np.mean(np.column_stack([waveform(data,r) for r in ['C_1024','C_2026','C_31415']]),axis=1)
    error=float(np.max(np.abs(six-mean_c)))
    if error>1e-12:raise RuntimeError('Fixed six-expert arithmetic identity')
    keep=np.ones(17,bool);keep[0]=False;keep[-2:]=False
    selected=data[:9][keep[:9]];got=scores(waveform(selected,'T3'),selected[:,6]);manual=selected[:,:3].sum(1)/3
    if abs(got['MSE']-float(np.sum((manual-selected[:,6])**2)/8))>1e-12:raise RuntimeError('Mask precedes scoring, incomplete physical block')
    blocks=[dict(subject='a',r=.2,MSE=.3),dict(subject='a',r=.6,MSE=.7),dict(subject='b',r=.9,MSE=1.2)];people,macro=aggregate(blocks)
    if abs(macro['r']-.65)>1e-12 or abs(macro['MSE']-.85)>1e-12:raise RuntimeError('Unequal-block person macro reference')
    constant=scores(np.zeros(17),y)
    if constant['r']!=0 or not constant['constant_prediction']:raise RuntimeError('True constant diagnostic')
    caught=False
    try:scores(np.full(17,np.nan),y)
    except RuntimeError:caught=True
    if not caught:raise RuntimeError('Nonfinite rejection')
    return dict(passed=True,averaged_waveform_r=average,mean_individual_r=score_mean,six_equals_mean_C_max_abs=error,mask_and_unequal_block_person_macro=True,constant_and_nonfinite_cases=True,real_cache_array_reads=0,NN=0,fits=0,weight_search=False)
