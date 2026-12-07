"""D46 pure arithmetic/coordinates/finite/person weighting, no real cache or NN."""
import numpy as np
import pub_01_s03_ss07_long_window_complement as d
import pub_01_s03_ss07_long_window_complement_run as r
def run():
    e=np.array([1.,3.,-1.,2.,5.]);t=np.array([2.,-1.,4.,0.,3.]);w=np.array([7.,2.,0.,3.,-2.]);y=np.array([-2.,-1.,0.,1.,2.]);x=np.column_stack([e,t,w,y])
    expected=dict(T3=t,W3=w,E3=e,C6=(t+w)/2,ET6=(e+t)/2,EW6=(e+w)/2,ETW9=(e+t+w)/3)
    errors={name:float(np.max(np.abs(r.waveform(x,name)-v))) for name,v in expected.items()}
    d.need(max(errors.values())==0,'Seven actual frozen formulas')
    d.need(np.max(np.abs(r.waveform(x,'ETW9')-(.5*r.waveform(x,'C6')+.5*e)))>.01,'ETW9 is NOT halfE3halfC6')
    q=np.array([2.,-1.,-2.,-1.,2.]);a=y+q;b=y-q
    d.need(r.scores((a+b)/2,y)['r']>.99 and (r.scores(a,y)['r']+r.scores(b,y)['r'])/2<.9,'Waveform mean correlation is not mean correlation')
    waves=np.arange(42,dtype=np.float64).reshape(6,7);valid=np.array([False,True,True,False,True,True]);ev=np.arange(6,dtype=np.float64)
    r.validate(waves,valid,ev,6);actual=r.columns(waves,valid,ev,dict(start=1,stop=5,samples=3));manual=np.array([[1,8,11,13],[2,15,18,20],[4,29,32,34]],np.float64)
    d.need(np.array_equal(actual,manual),'Hand actual columns/person-record slice and nonconsecutive positive mask')
    rejected=[]
    for name,func in [('wrong_block_count',lambda:r.columns(waves,valid,ev,dict(start=1,stop=5,samples=4))),('wrong_dtype',lambda:r.validate(waves.astype(np.float32),valid,ev,6)),('wrong_E3_shape',lambda:r.validate(waves,valid,ev[:-1],6)),('nonfinite',lambda:r.scores(np.array([1.,np.nan]),np.array([1.,2.]))),('unknown_rule',lambda:r.waveform(x,'fit_alpha'))]:
        try:func()
        except RuntimeError:rejected.append(name)
        else:raise RuntimeError('Expected rejection '+name)
    people,macro=r.aggregate([dict(subject='A',r=1.,MSE=2.)]+[dict(subject='B',r=0.,MSE=6.) for _ in range(3)])
    d.need(macro['people']==2 and macro['r']==.5 and macro['MSE']==4.,'Unequal block counts still equalperson macro, not .25/5 pooled block mean')
    d.need(r.scores(np.zeros(4),np.arange(4.))['r']==0. and r.scores(np.arange(4.),np.ones(4))['r']==0.,'True constants r0 only, finite MSE retained')
    d.need(len(d.RULES)==7 and len(d.PAIRS)==14 and len(set(d.PAIRS))==14,'Seven systems/fourteen exact ordered comparisons')
    return dict(passed=True,formula_max_abs=max(errors.values()),mask_column_max_abs=float(np.max(np.abs(actual-manual))),rejected=rejected,
        equalperson_test=macro,real_arrays_read=0,real_NN=0,new_fits=0,new_calibration=0,weight_search=False,source_sha256=d.sha(__file__))
