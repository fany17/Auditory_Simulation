"""D42 T cached fixed readout bridge first, then shared W exactly once."""
from collections import defaultdict
import csv
import importlib.util
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch
import pub_01_s03_ss07_shared_c6_heldout as d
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
def frozen_readout(t):
    assets=t['assets']
    with np.load(assets['TRAIN_TRANSFORMS.npz'],allow_pickle=False) as f:
        stats=[{key:f[f'{key}_{j}'].copy() for key in ['mean','std','constant']} for j in range(3)]
    with np.load(assets['Ccap_lambda0.01_COEFFICIENTS.npz'],allow_pickle=False) as f:co={key:f[key].copy() for key in ['coef','bias']}
    cal=d.read(assets['P_FT_BASELINE.json'])['calibration']
    d.need(cal['a']>0 and co['coef'].shape==(3264,192) and co['bias'].shape==(192,),'Original fixed T positive affine and Ccap')
    d.need(all(np.isfinite(v).all() for v in co.values()),'Finite fixed T coefficients')
    return cal,stats,co

def adapt_references(payload,phase='test_heldout'):
    result={};seen=set()
    for row in payload['segments']:
        if row['phase']!=phase:continue
        key=(row['record'],int(row['start']))
        d.need(key not in seen,'Unique old phase-specific reference block');seen.add(key)
        result.setdefault(row['record'],dict(record=row['record'],blocks=[]))['blocks'].append(dict(start=int(row['start']),stop=int(row['start'])+3840,covered=int(row['samples']),r=row['r'],MSE=row['MSE']))
    return result

def normalize_sparr(raw,n,mean,std):
    d.need(raw.ndim==2,'Original 2D Sparr EEG')
    arr=raw.T if raw.shape[0]==64 else raw
    d.need(arr.shape[1]==64 and len(arr)>=n,'Original64-channel common-duration crop')
    # Preserve D29/D30 order: source sample cast to FP32 before TRAIN norm,
    # then normalized FP32. Do not require source storage itself to be FP32.
    x=((np.asarray(arr[:n],dtype=np.float32)-mean)/std).astype(np.float32)
    d.need(np.isfinite(x).all(),'Finite original common-duration normalized EEG')
    return x

def group_summary(blocks,rule,target):
    return aggregate([b for b in blocks if b['rule']==rule and b['clip']==target])

def run(p):
    begin=time.monotonic();cpu=time.process_time();torch.set_num_threads(4)
    sys.path.insert(0,str(d.READOUT_SOURCE_ROOT))
    scoring=module('d42_original_external_scoring',d.READOUT_SOURCE_ROOT/'pub_01_s03_ss07_openneuro_scoring.py')
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V02.json'),new_T_NN=0,optimizer_updates=0))
    count={k:0 for k in p['expected']};old={};cached={};readouts={};target_cache={};checks=[];costs=[]
    def guard():
        d.guard(p);d.need(time.monotonic()-begin<=p['wall_cap'],'D42 science wall')
        if torch.cuda.is_initialized():d.need(torch.cuda.max_memory_reserved()<=p['CUDA_cap'],'D42 GPU')
    for t in p['T']:
        seed=t['seed'];ref=d.read(t['reference']);old[seed]=adapt_references(ref,t['phase']);d.need(set(old[seed])=={r['record'] for r in p['rows']},'Only full75 heldout reference records');readouts[seed]=frozen_readout(t);arrays={}
        for name in ['Z','P']:
            meta=p['caches'][str(seed)][name];array=np.load(meta['path'],mmap_mode='r',allow_pickle=False)
            d.need(array.shape==tuple(meta['shape']) and array.dtype==np.float32,'Already SHA-verified original Z/P schema');arrays[name]=array
        cached[seed]=arrays
    (d.ROOT/'cache').mkdir(mode=0o700)
    maxr=maxm=0.;Tstart=time.monotonic();Tcpu=time.process_time()
    for ri,row in enumerate(p['rows']):
        n=row['length'];record=row['record'];target_path=row['target_path']
        if target_path not in target_cache:
            target_cache[target_path]=np.load(target_path,mmap_mode='r',allow_pickle=False);count['target_unique_file_reads']+=1
        target=np.asarray(target_cache[target_path],np.float64).reshape(-1)[:n]
        d.need(len(target)==n and np.isfinite(target).all(),'Complete original physical target');count['target_record_views']+=1
        matrix=np.full((n,7),np.nan,np.float64);matrix[:,6]=target;keep=None
        for j,seed in enumerate(d.SEEDS):
            start=time.monotonic();cp=time.process_time();a,z=row['offset'],row['offset']+row['windows']
            cal,stats,co=readouts[seed];pred=scoring.readout(cached[seed]['Z'][a:z],cached[seed]['P'][a:z],cal,stats,co,np.float64)
            wave,valid=scoring.fuse(pred,n,np.float64)
            if keep is None:keep=valid
            d.need(np.array_equal(keep,valid) and np.isfinite(wave).all(),'Fixed original physical T/Hann support')
            matrix[:,j]=wave;count['T_native_windows_reconstructed']+=row['windows'];count['T_readout_model_records']+=1
            reference={b['start']:b for b in old[seed][record]['blocks']}
            for b in row['blocks']:
                if not b['eligible']:continue
                x,y=b['start'],b['stop'];k=keep[x:y];ref=reference[x]
                d.need(int(k.sum())==b['covered']==ref['covered'] and ref['stop']==y,'Original T block identity')
                value=scores(wave[x:y][k],target[x:y][k]);dr=abs(value['r']-ref['r']);dm=abs(value['MSE']-ref['MSE'])
                check=dict(seed=seed,subject=row['subject'],record=record,start=x,samples=int(k.sum()),r=value['r'],MSE=value['MSE'],original_r=ref['r'],original_MSE=ref['MSE'],r_abs_error=dr,MSE_abs_error=dm)
                if max(dr,dm)>p['T_score_bridge_abs']:d.write(d.ROOT/'T_BRIDGE_FAILURE.json',check)
                d.need(max(dr,dm)<=p['T_score_bridge_abs'],'Original1e-12 T bridge; no W on failure')
                maxr,maxm=max(maxr,dr),max(maxm,dm);checks.append(check);count['T_bridge_blocks']+=1
            costs.append(dict(architecture='T_READOUT_ONLY',seed=seed,record=record,subject=row['subject'],native_windows=row['windows'],NN_calls=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cp))
        d.need(int(keep.sum())==row['covered'],'Original whole-record Hann mask')
        for path,array in [(d.ROOT/f'cache/{record}_waves.npy',matrix),(d.ROOT/f'cache/{record}_valid.npy',keep)]:
            with path.open('xb') as f:np.save(f,array,allow_pickle=False)
        guard()
        if (ri+1)%50==0:print(dict(stage='T_RECONSTRUCT',records=ri+1,T_bridge_blocks=count['T_bridge_blocks'],W_NN_calls=0),flush=True)
    d.need(count['T_bridge_blocks']==3516 and count['T_native_windows_reconstructed']==144357,'Entire T bridge before W stage')
    csv_write('ORIGINAL_T_CHECKS.csv',checks)
    d.write(d.ROOT/'T_BRIDGE.json',dict(passed=True,blocks=len(checks),max_r_difference=maxr,max_MSE_difference=maxm,absolute_gate=p['T_score_bridge_abs'],all_T_before_any_W_forward=True,T_NN_calls=0,W_NN_calls=0,wall_seconds=time.monotonic()-Tstart,CPU_seconds=time.process_time()-Tcpu))
    # Only after the complete T gate: import/construct all three fixed shared W.
    sys.path.insert(0,str(d.WROOT/'input_v04'))
    import pub_01_s03_ss07_seawave_seen_model as sw
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True;torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
    networks={}
    for m in p['W']:
        net=sw.model(.2).to('cuda:0');state=torch.load(m['path'],map_location='cpu',weights_only=True);net.load_state_dict(state,strict=True);net.eval();networks[m['seed']]=net;del state
        d.need(not any(v.training for v in net.modules()),'All W dropout disabled')
    with np.load(d.NORM,allow_pickle=False) as f:mean,std=f['mean'].copy(),f['std'].copy()
    d.need(mean.shape==std.shape==(64,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),'Same original TRAIN norm')
    blocks=[];manifests=[];accesses=[]
    for ri,row in enumerate(p['rows']):
        n=row['length'];record=row['record'];wp=d.ROOT/f'cache/{record}_waves.npy';vp=d.ROOT/f'cache/{record}_valid.npy'
        matrix=np.load(wp,mmap_mode='r+',allow_pickle=False);keep=np.load(vp,mmap_mode='r',allow_pickle=False)
        raw=np.load(row['EEG_path'],mmap_mode='r',allow_pickle=False);count['EEG_record_reads']+=1
        header=p['input_headers'][row['EEG_path']]
        d.need(raw.shape==tuple(header['shape']) and str(raw.dtype)==header['dtype'],'Original stored Sparr schema')
        x=normalize_sparr(raw,n,mean,std)
        d.need(np.isfinite(x).all(),'Finite same source-normalized W EEG');x=torch.from_numpy(np.ascontiguousarray(x.T)).to('cuda:0')
        for j,seed in enumerate(d.SEEDS):
            start=time.monotonic();cp=time.process_time();account=dict(forward_calls=0,input_sample_times=0)
            def call(length):account['forward_calls']+=1;account['input_sample_times']+=length
            with torch.no_grad():wave=sw.continuous(networks[seed],x,call=call)
            d.need(wave.shape==(n,) and np.isfinite(wave).all(),'Complete physical shared W output');matrix[:,j+3]=wave
            count['W_model_records']+=1;count['W_forward_calls']+=account['forward_calls'];count['W_input_sample_times']+=account['input_sample_times'];torch.cuda.synchronize()
            costs.append(dict(architecture='W_NN',seed=seed,record=record,subject=row['subject'],wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cp,**account))
        matrix.flush();d.need(np.isfinite(matrix).all(),'All seven cache columns finalized, no partial W NaNs scored')
        for b in row['blocks']:
            if not b['eligible']:continue
            a,z=b['start'],b['stop'];k=keep[a:z];d.need(int(k.sum())==b['covered'],'Original block support unchanged')
            data=np.asarray(matrix[a:z][k],np.float64)
            for rule in RULES:
                result=scores(waveform(data,rule),data[:,6]);d.need(not result['constant_target'],'Original target still nonconstant')
                blocks.append(dict(rule=rule,subject=row['subject'],record=record,clip=row['run'],start=a,stop=z,samples=len(data),**result))
        meta=dict(subject=row['subject'],record=record,clip=row['run'],samples=n,columns=d.COLS,waves_path=str(wp),waves_sha256=d.sha(wp),valid_path=str(vp),valid_sha256=d.sha(vp),blocks=row['blocks'],original_offset=row['offset'],T_cache_sources=p['caches'],W_models=p['W'],input_stamps={k:p['inputs'][row[k]] for k in ['EEG_path','target_path']})
        manifests.append(meta);d.write(d.ROOT/f'cache/{record}_MANIFEST.json',meta);accesses.append(dict(record=record,EEG=row['EEG_path'],target=row['target_path']))
        del matrix,keep,raw,x,wave,data;guard()
        if (ri+1)%50==0:print(dict(stage='W_ONCE',records=ri+1,counters=count),flush=True)
    d.need(count==p['expected'],'Exact once-only full budget')
    people=[];rules=[];clips=[];index={}
    for rule in RULES:
        pr,macro=aggregate([b for b in blocks if b['rule']==rule]);d.need(len(pr)==13,'Fixed13 macro')
        people.extend(dict(rule=rule,**r) for r in pr);rules.append(dict(rule=rule,**macro));index[rule]={r['subject']:r for r in pr}
        for clip in sorted({r['run'] for r in p['rows']}):
            _,cm=group_summary(blocks,rule,clip);clips.append(dict(rule=rule,clip=clip,**cm))
    paired=[];pair_people=[]
    for left,right in PAIRS:
        drs=[];dms=[]
        for subject in sorted(index[left]):
            a,b=index[left][subject],index[right][subject];dr=a['r']-b['r'];dm=a['MSE']-b['MSE'];drs.append(dr);dms.append(dm);pair_people.append(dict(left=left,right=right,subject=subject,delta_r=dr,delta_MSE=dm))
        paired.append(dict(left=left,right=right,people=13,delta_r=float(np.mean(drs)),delta_MSE=float(np.mean(dms)),positive_r=sum(v>0 for v in drs),negative_r=sum(v<0 for v in drs),zero_r=sum(v==0 for v in drs)))
    cs=[r for r in rules if r['rule'].startswith('C_')];reference=[dict(reference='mean three C scores NOT C6 waveform',r=float(np.mean([r['r'] for r in cs])),MSE=float(np.mean([r['MSE'] for r in cs])))]
    tables={'BLOCKS.csv':blocks,'PEOPLE.csv':people,'RULES.csv':rules,'GROUPS.csv':clips,'PAIR_PEOPLE.csv':pair_people,'PAIR_SUMMARY.csv':paired,'C_SCORE_MEAN_REFERENCE.csv':reference,'ORIGINAL_T_CHECKS.csv':checks}
    for name,values in tables.items():d.need(len(values)==p['expected_tables'][name],'Complete fixed table '+name)
    for name,values in tables.items():
        if name!='ORIGINAL_T_CHECKS.csv':csv_write(name,values)
    cachebytes=sum(Path(m[k+'_path']).stat().st_size for m in manifests for k in ['waves','valid']);d.need(cachebytes==p['cache']['npy_bytes'],'Exact seven-column NPY bytes')
    d.write(d.ROOT/'CACHE_MANIFEST.json',dict(columns=d.COLS,records=manifests,npy_bytes=cachebytes,server_only=True));d.write(d.ROOT/'INFERENCE_COSTS.json',costs);d.write(d.ROOT/'ACTUAL_INPUT_READS.json',accesses)
    d.frozen();guard()
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V02.json'),process=d.identity(),status=p['status'],rules=rules,pairs=paired,counters=count,table_rows={k:len(v) for k,v in tables.items()},cache_bytes=cachebytes,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_reserved=torch.cuda.max_memory_reserved(),CUDA_peak_allocated=torch.cuda.max_memory_allocated(),root_bytes_before_receipt=d.tree_bytes(),
        new_T_NN=0,optimizer_updates=0,new_calibration=0,personal_weights_read=0,shared_system_not_personal_C6=True,independent_C6_seed_repeats=0,EEG_unique_files=75,target_unique_files=9,T_bridge_max_r_difference=maxr,T_bridge_max_MSE_difference=maxm))
