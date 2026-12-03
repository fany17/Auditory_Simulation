"""D49 old VAL reference bridge first; once-only TRAIN teacher, streaming perrecord."""
import csv
import importlib.util
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch
import pub_01_s03_ss07_knowledge_transfer as d
import pub_01_s03_ss07_knowledge_transfer_core as core
import pub_01_s03_ss07_long_window_data as data


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def frozen_readout(t):
    assets=t['assets']
    with np.load(assets['TRAIN_TRANSFORMS.npz'],allow_pickle=False) as f:
        stats=[{key:f[f'{key}_{j}'].copy() for key in ['mean','std','constant']} for j in range(3)]
    with np.load(assets['Ccap_lambda0.01_COEFFICIENTS.npz'],allow_pickle=False) as f:co={key:f[key].copy() for key in ['coef','bias']}
    cal=d.read(assets['P_FT_BASELINE.json'])['calibration']
    d.need(cal['a']>0 and co['coef'].shape==(3264,192) and co['bias'].shape==(192,),'Original T Ccap shape')
    return cal,stats,co


def t_record(row,entry,cached,readout,scoring):
    a,z=row['offset'],row['offset']+row['readout_windows'];cal,stats,co=readout
    pred=scoring.readout(cached['Z'][a:z],cached['P'][a:z],cal,stats,co,np.float64)
    wave,valid=scoring.fuse(pred,row['common_samples'],np.float64)
    d.need(np.array_equal(valid,core.support(row['common_samples'])) and np.isfinite(wave).all(),'Exact original Ccap first4/Hann support')
    return wave,valid


def cache_maps(p,phase):
    return {e['seed']:{name:np.load(path,mmap_mode='r',allow_pickle=False) for name,path in e['phases'][phase].items()} for e in p['T']}


def arrays_manifest(path):return dict(path=str(path),sha256=d.sha(path),stamp=d.stamp(path))


def reference_bridge(p,scoring,readouts):
    begin=time.monotonic();inv=d.read(d.OLD/'INVENTORY.json');rows=inv['phase_records']['val'];old=d.read(d.D8/'PROTOCOL.json')['records']['val']
    tr=core.joined(rows,old);cached=cache_maps(p,'val');masks={r['record']:[] for r in rows}
    for b in d.read(d.MASK)['blocks']:
        if b['record'] in masks:masks[b['record']].append(b)
    checks=[];blocks={k:[] for k in p['reference_rules']};Tgold={};Wgold={};Egold={};E3gold={}
    def index(values):
        out={(b['record'],int(b['start'])):b for b in values};d.need(len(out)==752,'All original752 gold blocks');return out
    for t,w,e in zip(p['T'],p['W'],p['E']):
        Tgold[t['seed']]=index(d.read(t['reference'])['metrics']['segments'])
        Wgold[w['seed']]=index(d.read(w['reference'])['blocks']);Egold[e['seed']]=index(d.read(e['reference'])['blocks'])
    E3gold=index(d.read(d.D44/'L_E_3SEED_METRICS.json')['blocks'])
    wh=[np.load(w['VAL_cache'],allow_pickle=False) for w in p['W']];eh=[np.load(e['VAL_cache'],allow_pickle=False) for e in p['E']]
    coef=[]
    for e in p['E']:
        with np.load(e['affine'],allow_pickle=False) as f:coef.append((float(f['a']),float(f['b'])))
    for entry in p['E']+p['W']:
        d.need([r['record'] for r in d.read(entry['VAL_manifest'])['records']]==[r['record'] for r in rows],'Same keyed VAL bank ordering')
    def score(row,wave,y):
        return [b for b in data.envelope_scores(row,np.broadcast_to(wave,(3,len(wave))),y,masks[row['record']]) if b['head']=='fused']
    def bridge(label,seed,row,wave,y,gold):
        values=score(row,wave,y)
        for b in values:
            original=gold[(row['record'],b['start'])];dr=abs(b['r']-original['r']);dm=abs(b['MSE']-original['MSE'])
            check=dict(architecture=label,seed=seed,record=row['record'],subject=row['subject'],start=b['start'],samples=b['samples'],r=b['r'],MSE=b['MSE'],original_r=original['r'],original_MSE=original['MSE'],r_abs_error=dr,MSE_abs_error=dm)
            if max(dr,dm)>1e-12:d.write(d.ROOT/'REFERENCE_BRIDGE_FAILURE.json',check)
            d.need(max(dr,dm)<=1e-12 and b['samples']==original['samples'],'Frozen1e-12 old reference bridge before W')
            checks.append(check)
    try:
        for i,(row,trow) in enumerate(zip(rows,tr)):
            y=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:row['common_samples']]
            ts=[];ws=[];es=[]
            for j,seed in enumerate(d.SEEDS):
                tv,_=t_record(trow,p['T'][j],cached[seed],readouts[seed],scoring);wv=np.asarray(wh[j][f'p{i:03}'],np.float64);ev=core.affine_once(eh[j][f'p{i:03}'][0],coef[j])
                d.need(wv.shape==ev.shape==tv.shape and np.isfinite(wv).all(),'Aligned old reference families')
                bridge('T',seed,row,tv,y,Tgold[seed]);bridge('W',seed,row,wv,y,Wgold[seed]);bridge('E',seed,row,ev,y,Egold[seed])
                ts.append(tv);ws.append(wv);es.append(ev)
            t,w,e=np.mean(ts,0),np.mean(ws,0),np.mean(es,0);bridge('E3','ALL3',row,e,y,E3gold)
            for rule,wave in [('T3',t),('W3',w),('E3',e),('C6',(t+w)/2),('ETW9',core.teacher_mean(t,w,e))]:blocks[rule].extend(score(row,wave,y))
            d.guard(p)
    finally:
        for f in wh+eh:f.close()
    d.need(len(checks)==7520,'All nine single models plus E3 old blocks')
    with (d.ROOT/'REFERENCE_BRIDGE.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,list(checks[0]));w.writeheader();w.writerows(checks)
    reference={rule:data.aggregate(values) for rule,values in blocks.items()}
    d.write(d.ROOT/'REFERENCE_METRICS.json',reference)
    d.write(d.ROOT/'REFERENCE_COMPLETED.json',dict(passed=True,blocks=len(checks),max_r_error=max(b['r_abs_error'] for b in checks),max_MSE_error=max(b['MSE_abs_error'] for b in checks),new_NN=0,new_fits=0,W_TRAIN_calls=0,all_bridges_before_any_new_forward=True,wall_seconds=time.monotonic()-begin))


def run(p):
    start=time.monotonic();cpu=time.process_time();torch.set_num_threads(4)
    d.write(d.ROOT/'TEACHER_STARTED.json',dict(process=d.identity(),CPU_affinity=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES'],protocol_sha256=d.sha(d.PROTOCOL)))
    sys.path.insert(0,str(d.HOME/'s03_openneuro_confirmation_20261102/input'))
    scoring=module('d49_original_T_readout',d.HOME/'s03_openneuro_confirmation_20261102/input/pub_01_s03_ss07_openneuro_scoring.py')
    readouts={t['seed']:frozen_readout(t) for t in p['T']}
    reference_bridge(p,scoring,readouts)
    # Complete all old reference gates before decoding W weights or new EEG inference.
    sys.path.insert(0,str(d.OLD/'input_v04'));import pub_01_s03_ss07_seawave_seen_model as sw
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(p['teacher_GPU_cap']/torch.cuda.get_device_properties(0).total_memory);torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1024);torch.cuda.manual_seed_all(1024);nets={}
    for entry in p['W']:
        net=sw.model(.2).cuda();net.load_state_dict(torch.load(entry['path'],map_location='cpu',weights_only=True),strict=True);net.eval();nets[entry['seed']]=net
    with np.load(d.NORM,allow_pickle=False) as f:mean,std=f['mean'].copy(),f['std'].copy()
    inv=d.read(d.OLD/'INVENTORY.json');rows=inv['phase_records']['train'];tr=core.joined(rows,d.read(d.D8/'PROTOCOL.json')['records']['train'])
    cached=cache_maps(p,'train');E=[np.load(e['TRAIN_prediction'],mmap_mode='r',allow_pickle=False) for e in p['E']];em=[d.read(e['TRAIN_manifest'])['segments'] for e in p['E']];coef=[]
    for e in p['E']:
        with np.load(e['affine'],allow_pickle=False) as f:coef.append((float(f['a']),float(f['b'])))
    for x in em:d.need([r['record'] for r in x]==[r['record'] for r in rows],'Same original E TRAIN segments, not T order')
    qpath=d.ROOT/'TEACHER_Q.npy';mpath=d.ROOT/'TEACHER_MASK.npy';qt=qpath.with_suffix('.npy.writing');mt=mpath.with_suffix('.npy.writing')
    q=np.lib.format.open_memmap(qt,mode='w+',dtype=np.float64,shape=(24297126,));mask=np.lib.format.open_memmap(mt,mode='w+',dtype=bool,shape=(24297126,))
    counts={k:0 for k in p['teacher_expected']};segments=[];costs=[];at=0
    for i,(row,trow) in enumerate(zip(rows,tr)):
        n=row['common_samples'];tmean=np.zeros(n,np.float64);emean=np.zeros(n,np.float64);wmean=np.zeros(n,np.float64);keep=core.support(n)
        for j,seed in enumerate(d.SEEDS):
            wave,valid=t_record(trow,p['T'][j],cached[seed],readouts[seed],scoring);d.need(np.array_equal(valid,keep),'Exact common teacher support');tmean+=wave/3
            counts['T_model_records']+=1;counts['T_native_windows']+=trow['readout_windows']
            seg=em[j][i];d.need(seg['start']==at and seg['stop']==at+n,'E raw physical TRAIN segment offset')
            emean+=core.affine_once(E[j][at:at+n],coef[j])/3;counts['E_model_records']+=1
        raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);arr=raw.T if raw.shape[0]==64 else raw
        x=((np.asarray(arr[:n],np.float32)-mean)/std).astype(np.float32)
        d.need(x.shape==(n,64) and np.isfinite(x).all(),'Original cast-before-norm W input');xx=torch.from_numpy(np.ascontiguousarray(x.T)).cuda()
        for seed in d.SEEDS:
            begin=time.monotonic();c=dict(calls=0,input_points=0)
            def call(length):c['calls']+=1;c['input_points']+=length
            with torch.no_grad():wave=sw.continuous(nets[seed],xx,call=call)
            torch.cuda.synchronize();d.need(wave.shape==(n,) and np.isfinite(wave).all(),'Finite complete shared W teacher record');wmean+=wave/3
            counts['W_model_records']+=1;counts['W_calls']+=c['calls'];counts['W_input_points']+=c['input_points'];costs.append(dict(record=row['record'],seed=seed,**c,wall_seconds=time.monotonic()-begin))
        value=core.teacher_mean(tmean,wmean,emean);value[~keep]=0.;q[at:at+n]=value;mask[at:at+n]=keep
        segments.append(dict(record=row['record'],subject=row['subject'],start=at,stop=at+n,N=n,T_phase_offset=trow['offset'],T_native_windows=trow['readout_windows'],valid_start=1,valid_stop=((n-192)//96)*96+191,EEG_path=row['eeg_path']))
        counts['records']+=1;counts['points']+=n;counts['valid_points']+=int(keep.sum());at+=n
        del raw,arr,x,xx,wave,value;d.guard(p);d.need(torch.cuda.max_memory_reserved()<=p['teacher_GPU_cap'] and time.monotonic()-start<=p['teacher_wall_cap'],'Teacher actual GPU/time guard')
        if (i+1)%20==0:print(dict(stage='TEACHER',records=i+1,counters=counts),flush=True)
    d.need(counts==p['teacher_expected'],'Once-only teacher complete physical/call budget');q.flush();mask.flush();del q,mask;qt.replace(qpath);mt.replace(mpath)
    d.need(qpath.stat().st_size==24297126*8+128 and mpath.stat().st_size==24297126+128,'Exact teacher NPY writer bytes')
    manifest=dict(formula='(T3+W3+E3)/3',protocol_sha256=d.sha(d.PROTOCOL),q=arrays_manifest(qpath),mask=arrays_manifest(mpath),segments=segments,counters=counts,
        T_sources=p['T'],E_sources=p['E'],W_sources=p['W'],support='Original native positive Hann; first4 calibratedP retained; invalid q=0/mask=false',target_norm_path=str(d.TARGET_NORM),target_norm_sha256=d.sha(d.TARGET_NORM),T_E_new_NN=0,soft_label_CONTEXT_may_extend_outside_student_crop=True,teacher_is_in_sample_not_OOF=True)
    d.write(d.ROOT/'TEACHER_MANIFEST.json',manifest);d.write(d.ROOT/'TEACHER_INFERENCE_COSTS.json',costs);d.formal();d.guard(p)
    d.write(d.ROOT/'TEACHER_COMPLETED.json',dict(passed=True,process=d.identity(),protocol_sha256=d.sha(d.PROTOCOL),manifest_sha256=d.sha(d.ROOT/'TEACHER_MANIFEST.json'),counters=counts,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
        maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,maximum_CUDA_reserved=torch.cuda.max_memory_reserved(),new_T_NN=0,new_E_NN=0,optimizer_updates=0,new_calibration=0,original_reference_bridge_blocks=7520))
