"""D34 targeted nonfinite rejection, synthetic only; zero NN/optimizer."""
import os
os.sched_setaffinity(0,[0,1,2,3])
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(4)
import pub_01_s03_ss07_hq_decaf_eval as e

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')


def reject(name,fn):
    try:fn()
    except RuntimeError as ex:return dict(case=name,rejected=True,reason=str(ex))
    raise AssertionError('Did not reject '+name)


def run():
    folder=ROOT/'finite_check_v01';folder.mkdir(exist_ok=False)
    source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    (folder/'FROZEN.json').write_text(json.dumps(dict(source_files=source,actual_NN=0,optimizer_updates_cap=0),indent=2))
    rows=[]
    for bad in [np.nan,np.inf,-np.inf]:rows.append(reject('corr '+str(bad),lambda bad=bad:e.corr([0,bad],[1,2])))
    if e.corr([1,1],[0,1])!=0:raise AssertionError('True constant scoring rule')
    rows.append(reject('cached raw NaN',lambda:e.from_raw(None,np.full((2,224,1),np.nan,np.float32),e.empty_counts(),'original')))
    class Sig:
        def get(self,row):return None,np.arange(640,dtype=np.float64)
    row=dict(phase='train',common_samples=640)
    old=e.predict_record
    e.predict_record=lambda *args:(np.full(640,np.nan),None)
    rows.append(reject('calibration NaN raw',lambda:e.calibrate(None,'HQ',[row],Sig(),None,e.empty_counts())))
    e.predict_record=old
    result=dict(passed=True,cases=rows,true_constant_r_zero=True,source_files=source,actual_scientific_array_reads=0,actual_NN=0,actual_optimizer_updates=0)
    (folder/'COMPLETED.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result))


if __name__=='__main__':run()
