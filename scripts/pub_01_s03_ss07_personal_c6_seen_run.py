"""D40 once-only six fixed experts, original full69 global64 coordinates."""
from collections import defaultdict
import csv
import importlib.util
import math
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch
import pub_01_s03_ss07_personal_c6_seen as d

RULES=d.COLS[:6]+['C_1024','C_2026','C_31415','T3','W3','C6']
PAIRS=[('C6',r) for r in ['C_1024','C_2026','C_31415','T3','W3']]

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def scores(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    d.need(a.ndim==1 and a.shape==b.shape and len(a)>1 and np.isfinite(a).all() and np.isfinite(b).all(),'Finite complete score vectors')
    ca,cb=bool(np.ptp(a)==0),bool(np.ptp(b)==0);aa,bb=a-a.mean(),b-b.mean()
    r=0. if ca or cb else float((aa@bb)/(np.sqrt(aa@aa)*np.sqrt(bb@bb)))
    mse=float(np.mean((a-b)**2));d.need(np.isfinite([r,mse]).all(),'Finite physical scores')
    return dict(r=r,MSE=mse,constant_prediction=ca,constant_target=cb)
def waveform(data,rule):
    if rule in d.COLS[:6]:return data[:,d.COLS.index(rule)]
    if rule.startswith('C_'):
        j=d.SEEDS.index(int(rule[2:]));return .5*(data[:,j]+data[:,j+3])
    if rule=='T3':return data[:,:3].mean(1,dtype=np.float64)
    if rule=='W3':return data[:,3:6].mean(1,dtype=np.float64)
    if rule=='C6':return data[:,:6].mean(1,dtype=np.float64)
    raise RuntimeError('Only fixed twelve rules')
def aggregate(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['subject']].append(r)
    people=[dict(subject=s,blocks=len(v),r=float(np.mean([r['r'] for r in v])),MSE=float(np.mean([r['MSE'] for r in v]))) for s,v in sorted(grouped.items())]
    d.need(bool(people),'Nonempty fixed support')
    return people,dict(people=len(people),r=float(np.mean([r['r'] for r in people])),MSE=float(np.mean([r['MSE'] for r in people])))
def csv_write(name,rows):
    with (d.ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

@torch.no_grad()
def predict_record(model,signals,row,phase_total):
    """Only D29 change: explicit original phase total, not its VAL-only constant.

    Other21 people's slots stay zero. No other21 payload is read. Model is
    sample-independent; batch length and local positions retain original69.
    """
    model.eval();x,_=signals.get(row);n=(row['common_samples']-192)//96+1;offset=row['offset']
    d.need(0<=offset<offset+n<=phase_total,'Original full-phase extent')
    result=[];calls=inputs=0
    for base in range(offset//64*64,offset+n,64):
        batch=min(64,phase_total-base);first,last=max(base,offset),min(base+batch,offset+n)
        local=np.arange(first-offset,last-offset);starts=local*96
        ix=torch.as_tensor(starts[:,None]+np.arange(192),device=x.device)
        padded=torch.zeros((batch,192,64),dtype=x.dtype,device=x.device)
        padded[first-base:last-base]=x[ix]
        coordinates=torch.zeros(batch,dtype=torch.int64,device=x.device)
        coordinates[first-base:last-base]=torch.as_tensor(starts,device=x.device)
        pred=model(padded,coordinates);result.append(pred[first-base:last-base].cpu().numpy())
        calls+=1;inputs+=batch
    out=np.concatenate(result);d.need(out.shape==(n,192) and np.isfinite(out).all(),'Complete original native record')
    return out,dict(T_forward_calls=calls,T_input_windows=inputs,T_retained_windows=n)

def run(p):
    start=time.monotonic();cpu=time.process_time();device='cuda:0'
    core=module('d40_immutable_d29_core',d.TROOT/'input/pub_01_s03_ss07_personal_transformer_core.py')
    sys.path.insert(0,str(d.WROOT/'input_v04'))
    import pub_01_s03_ss07_seawave_seen_model as sw
    core.configure(1024,device)
    d.need(torch.cuda.device_count()==1 and sorted(os.sched_getaffinity(0))==p['CPUs'],'Actual GPU and affinity')
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(),protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),optimizer_updates=0))
    signals=core.Signals(device);networks={s:core.Strong(s,device).eval() for s in d.SEEDS};waves={s:sw.model(.65).to(device).eval() for s in d.SEEDS}
    count={k:0 for k in p['expected']};blocks=[];manifests=[];costs=[];actual_reads=[]
    def guard():
        d.guard(p);d.need(time.monotonic()-start<=p['wall_cap'],'D40 science wall')
        d.need(torch.cuda.max_memory_reserved()<=p['CUDA_cap'],'D40 GPU bound')
    (d.ROOT/'cache').mkdir(mode=0o700)
    for ri,row in enumerate(p['rows']):
        subject=row['subject'];n=row['common_samples'];matrix=np.empty((n,7),dtype=np.float64)
        # One raw access per record. Populate the inherited cache with exactly
        # its FP32-normalized tensor so the original get() performs no new reads.
        raw_x,raw_y=signals.raw(row);count['EEG_record_reads']+=1;count['target_record_reads']+=1
        d.need({row['eeg_path'],row['envelope_path']}<=p['inputs'].keys(),'Only authorized48 paths')
        matrix[:,6]=np.asarray(raw_y,dtype=np.float64)
        x=((np.asarray(raw_x,dtype=np.float32)-signals.mean)/signals.std).astype(np.float32)
        y=np.array(raw_y,dtype=np.float32,copy=True)
        d.need(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(matrix[:,6]).all(),'Finite original common inputs')
        x=torch.from_numpy(np.ascontiguousarray(x)).to(device)
        signals.cache[row['record']]=(x,torch.from_numpy(y).to(device))
        actual_reads.append(dict(record=row['record'],EEG=row['eeg_path'],target=row['envelope_path']))
        selected=[m for m in p['models'] if m['subject']==subject];keep=None
        for ci,col in enumerate(d.COLS[:6]):
            m=next(m for m in selected if m['column']==col);seed=m['seed']
            d.need(d.stamp(m['path'])==p['weights'][m['path']]['stamp'],'Previously verified exact personal weight')
            wall0=time.monotonic();cpu0=time.process_time()
            with torch.no_grad():
                ck=torch.load(m['path'],map_location='cpu',weights_only=True)
                if ci<3:
                    d.need((ck['seed'],ck['subject'],ck['epoch'])==(seed,subject,m['original_selected_epoch']),'Selected personal T identity')
                    net=networks[seed];net.network.load_state_dict(ck['model'],strict=True);net.eval()
                    pred,account=predict_record(net,signals,row,p['original_phase_native_windows'])
                    wave,valid=core.fuse_numpy(pred,row)
                    if keep is None:keep=valid
                    d.need(np.array_equal(keep,valid),'Common original Hann support')
                    count['T_model_records']+=1
                    for k,v in account.items():count[k]+=v
                    del pred
                else:
                    net=waves[seed];net.load_state_dict(ck,strict=True);net.eval();account=dict(W_forward_calls=0,W_input_sample_times=0)
                    def call(length):account['W_forward_calls']+=1;account['W_input_sample_times']+=length
                    wave=sw.continuous(net,x.T.contiguous(),call=call);count['W_model_records']+=1
                    for k,v in account.items():count[k]+=v
                d.need(not any(v.training for v in net.modules()),'All eval/dropout disabled')
                d.need(wave.shape==(n,) and np.isfinite(wave).all(),'Complete finite same physical waveform')
                matrix[:,ci]=wave
            torch.cuda.synchronize()
            costs.append(dict(subject=subject,record=row['record'],column=col,wall_seconds=time.monotonic()-wall0,CPU_seconds=time.process_time()-cpu0,**account))
            del ck;guard()
        d.need(keep is not None and keep.dtype==np.bool_ and keep.shape==(n,),'Original Hann mask')
        for b in row['blocks']:
            a,z=b['start'],b['stop'];valid=keep[a:z]
            d.need(z-a==3840 and int(valid.sum())==b['samples'],'Original frozen block support')
            data=matrix[a:z][valid]
            for rule in RULES:
                result=scores(waveform(data,rule),data[:,6]);d.need(not result['constant_target'],'Original target remains nonconstant')
                blocks.append(dict(rule=rule,subject=subject,record=row['record'],story=row['story'],source_family=row['source_family'],start=a,stop=z,samples=len(data),**result))
        wp=d.ROOT/f'cache/{subject}_waves.npy';vp=d.ROOT/f'cache/{subject}_valid.npy'
        for path,array in [(wp,matrix),(vp,keep)]:
            with path.open('xb') as f:np.save(f,array,allow_pickle=False)
        meta=dict(subject=subject,record=row['record'],story=row['story'],source_family=row['source_family'],samples=n,original_phase_offset=row['offset'],columns=d.COLS,
            waves_path=str(wp),waves_sha256=d.sha(wp),valid_path=str(vp),valid_sha256=d.sha(vp),models=selected,blocks=row['blocks'],input_stamps={k:p['inputs'][row[k]] for k in ['eeg_path','envelope_path']})
        manifests.append(meta);d.write(d.ROOT/f'cache/{subject}_MANIFEST.json',meta)
        signals.cache.clear();del x,y,raw_x,raw_y,matrix,wave,data
        guard();print(dict(records_complete=ri+1,subject=subject,counters=count),flush=True)
    d.need(count==p['expected'],'Actual once-only entire NN/read budget')
    d.need({r['EEG'] for r in actual_reads}=={r['eeg_path'] for r in p['rows']} and len({r['target'] for r in actual_reads})==5,'Exact actual allowed input accesses')
    people=[];rules=[];stories=[];index={}
    for rule in RULES:
        pr,macro=aggregate([b for b in blocks if b['rule']==rule]);d.need(len(pr)==48,'Fixed48 macro')
        for r in pr:
            row=next(x for x in p['rows'] if x['subject']==r['subject']);people.append(dict(rule=rule,story=row['story'],source_family=row['source_family'],**r))
        index[rule]={r['subject']:r for r in pr};rules.append(dict(rule=rule,**macro))
        for story in sorted({r['story'] for r in p['rows']}):
            _,sm=aggregate([b for b in blocks if b['rule']==rule and b['story']==story]);stories.append(dict(rule=rule,story=story,**sm))
    pair_people=[];pairs=[]
    for left,right in PAIRS:
        drs=[];dms=[]
        for subject in sorted(index[left]):
            a,b=index[left][subject],index[right][subject];dr=a['r']-b['r'];dm=a['MSE']-b['MSE'];drs.append(dr);dms.append(dm)
            pair_people.append(dict(left=left,right=right,subject=subject,delta_r=dr,delta_MSE=dm))
        pairs.append(dict(left=left,right=right,people=48,delta_r=float(np.mean(drs)),delta_MSE=float(np.mean(dms)),positive_r=sum(v>0 for v in drs),negative_r=sum(v<0 for v in drs),zero_r=sum(v==0 for v in drs)))
    cref=[r for r in rules if r['rule'].startswith('C_')]
    reference=[dict(reference='mean three C scores, NOT C6 waveform',r=float(np.mean([r['r'] for r in cref])),MSE=float(np.mean([r['MSE'] for r in cref])))]
    tables={'BLOCKS.csv':blocks,'PEOPLE.csv':people,'RULES.csv':rules,'STORIES.csv':stories,'PAIR_PEOPLE.csv':pair_people,'PAIR_SUMMARY.csv':pairs,'C_SCORE_MEAN_REFERENCE.csv':reference}
    for name,values in tables.items():d.need(len(values)==p['expected_tables'][name],'Complete fixed table '+name);csv_write(name,values)
    cachebytes=sum(Path(m[k+'_path']).stat().st_size for m in manifests for k in ['waves','valid'])
    d.need(cachebytes==p['cache']['npy_bytes'],'Exact NPY cache bytes')
    d.write(d.ROOT/'CACHE_MANIFEST.json',dict(columns=d.COLS,records=manifests,npy_bytes=cachebytes,server_only=True));d.write(d.ROOT/'INFERENCE_COSTS.json',costs);d.write(d.ROOT/'ACTUAL_INPUT_READS.json',actual_reads)
    d.frozen();guard()
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),process=d.identity(),status=p['status'],rules=rules,pairs=pairs,counters=count,table_rows={k:len(v) for k,v in tables.items()},cache_bytes=cachebytes,
        wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_reserved=torch.cuda.max_memory_reserved(),CUDA_peak_allocated=torch.cuda.max_memory_allocated(),root_bytes_before_receipt=d.tree_bytes(),
        optimizer_updates=0,new_calibration=0,other21_seen_reads=0,heldout_external_reads=0,independent_C6_seed_repeats=0,unique_EEG_files=48,unique_target_files=5,original_full69_phase_coordinates_preserved=True))
