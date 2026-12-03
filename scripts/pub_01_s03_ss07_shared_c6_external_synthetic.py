"""D41 pure-generated fixed readout/Hann and six-waveform interface checks."""
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import numpy as np
from pub_01_s03_ss07_shared_c6_external_run import scores,waveform,aggregate,RULES

def run():
    root=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_openneuro_confirmation_20261102/input')
    expected={'pub_01_s03_ss07_openneuro_scoring.py':'ce98be0c89618e6f82a6c53e75c63cc9fecce3ea69b1ccffe6628d8172f2b959','pub_01_s03_ss07_openneuro_metrics.py':'823141f2f56c001f7303ce3a73d9a66927c400c7cfba00d38660a4cf5433537f'}
    for name,digest in expected.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    sys.path.insert(0,str(root));spec=importlib.util.spec_from_file_location('d41_original_scoring_synthetic',root/'pub_01_s03_ss07_openneuro_scoring.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    original=m.synthetic_check()
    y=np.linspace(-1,1,17);noise=np.sin(np.arange(17))*2;a=y+noise;b=y-noise
    data=np.column_stack((a,y+.2,b,a*.8,b*1.2,y-.4,y));err=float(np.max(abs(waveform(data,'C6')-np.mean(np.column_stack([waveform(data,r) for r in ['C_1024','C_2026','C_31415']]),axis=1))))
    assert len(RULES)==len(set(RULES))==12 and err<1e-12 and scores((a+b)*.5,y)['r']>.999999999
    keep=np.ones(17,bool);keep[0]=False;keep[-2:]=False;selected=data[:9][keep[:9]]
    assert abs(scores(waveform(selected,'T3'),selected[:,6])['MSE']-float(np.mean((selected[:,:3].mean(1)-selected[:,6])**2)))<1e-12
    _,macro=aggregate([dict(subject='a',r=.2,MSE=.3),dict(subject='a',r=.6,MSE=.7),dict(subject='b',r=.9,MSE=1.2)])
    assert abs(macro['r']-.65)<1e-12 and abs(macro['MSE']-.85)<1e-12
    partial=data.copy();partial[:,3:6]=np.nan
    try:scores(waveform(partial,'C6'),y)
    except RuntimeError:pass
    else:raise AssertionError('Partial W columns must never be scored')
    partial[:,3:6]=data[:,3:6];assert np.isfinite(scores(waveform(partial,'C6'),y)['r'])
    n=1001;buf=io.BytesIO();np.save(buf,np.zeros((n,7),np.float64),allow_pickle=False);v=io.BytesIO();np.save(v,np.ones(n,bool),allow_pickle=False)
    assert len(buf.getvalue())+len(v.getvalue())==n*57+256
    return dict(passed=True,original_frozen_readout_Hann_synthetic=original,six_average_identity_max_abs=err,mask_before_scoring=True,unequal_block_person_macro=True,partial_NaN_W_cache_rejected=True,exact_NPY_byte_formula=True,scientific_arrays_read=0,T_NN=0,W_NN=0,optimizer_updates=0)
