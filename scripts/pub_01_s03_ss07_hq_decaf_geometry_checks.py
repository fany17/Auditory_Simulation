"""D34 pure synthetic scoring/calibration/cache tests on actual JSON geometry."""
import os
os.sched_setaffinity(0,[0,1,2,3])
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import torch
torch.set_num_threads(4)

import pub_01_s03_ss07_hq_decaf_data as d
import pub_01_s03_ss07_hq_decaf_eval as e
import pub_01_s03_ss07_hq_decaf_model as m

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')


def base(row):return np.sin(np.arange(row['common_samples'],dtype=np.float64)/32)+int(row['subject'].split('-')[-1])*.01


class FakeSignals:
    def get(self,row):return None,2*base(row)+3


class FakeModel:
    def eval(self):return self


def run():
    phase=d.manifest()['phases'];folder=ROOT/'geometry_check_v01';folder.mkdir(exist_ok=False)
    source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    (folder/'FROZEN.json').write_text(json.dumps(dict(source_files=source,actual_scientific_array_reads=0,optimizer_updates_cap=0),indent=2))
    result={};fake=FakeSignals()
    for role,length in [('HQ',320),('DECAF_EEG',224)]:
        pred={r['record']:base(r)[:r['common_samples']//length*length] for r in phase['val']}
        summary,blocks,people,stories=e.score(phase['val'],pred,fake,role,(2.,3.))
        if abs(summary['r']-1)>1e-12 or summary['MSE']!=0:raise RuntimeError('Synthetic scoring hand solution')
        if sum(r['samples']-r['no_warmup_samples'] for r in blocks)!=10927:raise RuntimeError('Common warmup support')
        native=e.native_scores(phase['val'],pred,fake,role);count=sum(r['windows'] for r in native)
        if count!=(9142 if role=='HQ' else 6518):raise RuntimeError('Native window selection')
        result[role]=dict(primary_points=summary['valid_points'],warmup_removed=10927,native_windows=count,
            macro_r_error=abs(summary['r']-1),MSE_error=summary['MSE'],people=len(people),stories=len(stories))
    original=e.predict_record
    def fake_prediction(model,role,row,signals,norm,counts):
        _,y=signals.get(row);length=320 if role=='HQ' else 224
        return ((y+.5)/1.75)[:len(y)//length*length],None
    e.predict_record=fake_prediction
    for role in ['HQ','DECAF_FULL']:
        coef,receipt=e.calibrate(None,role,phase['train'],fake,None,e.empty_counts())
        if abs(coef[0]-1.75)>1e-10 or abs(coef[1]+.5)>1e-10:raise RuntimeError('Closed-form streamed calibration')
        result[role+'_TRAIN_scale']=dict(a_error=abs(coef[0]-1.75),b_error=abs(coef[1]+.5),points=receipt['TRAIN_points'])
    e.predict_record=original
    original_tensor=d.tensor;original_forecast=m.forecast
    d.tensor=lambda a,device:torch.from_numpy(np.ascontiguousarray(a))
    def fake_forecast(model,current,history,reverse=False):
        if reverse:history=history.flip(1)
        return current+.001*history[:,-1:],None,None
    m.forecast=fake_forecast
    raw=np.random.default_rng(1).normal(size=(130,224,1)).astype(np.float32);current=m.current_scale(torch.from_numpy(raw))
    for mode in ['original','prior0','reverse']:
        counts=e.empty_counts();pred=e.from_raw(FakeModel(),raw,counts,mode)
        expected=current.clone()
        if mode!='prior0':expected[1:]+=.001*torch.from_numpy(raw[:-1,32 if mode=='reverse' else -1:33 if mode=='reverse' else None])
        error=float(np.max(np.abs(pred-expected.numpy())))
        if error!=0 or counts['EEG_calls']!=0:raise RuntimeError('Synthetic cache/deployment indexing')
        if mode!='prior0' and (counts['forecaster_windows']!=129 or counts['forecaster_calls']!=math.ceil(129/64)):raise RuntimeError('Forecaster exact calls')
        result['cache_'+mode]=dict(max_abs=error,counts=counts)
    d.tensor=original_tensor;m.forecast=original_forecast
    if e.corr(np.ones(5),np.arange(5))!=0:raise RuntimeError('Scoring constant rule')
    result.update(passed=True,source_files=source,actual_scientific_array_reads=0,actual_NN=0,actual_optimizer_updates=0,
        synthetic_targets=True,VAL_performance_pilot=False)
    (folder/'COMPLETED.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result))


if __name__=='__main__':run()
