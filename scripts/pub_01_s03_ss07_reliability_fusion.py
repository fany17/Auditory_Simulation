"""D31 fixed K/I/H train-only gate experiment; sole server2203 driver.

prepare: stdlib geometry/assets + synthetic arithmetic/gradient only.
supervise: immutable protocol/source, idle GPU, four cores, durable true exit.
run: one TRAIN prediction per frozen expert, nine fixed-endpoint tiny fits.
"""
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_reliability_fusion_20261130'
CORE=BASE/'s03_reliability_core_20261130.py'
D29=BASE/'s03_personal_transformer_control_20261118'
D30=BASE/'s03_fixed_fusion_diagnostic_20261130'
WROOT=BASE/'s03_seawave_seen_reference_20261106'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
SEEDS=[1024,2026,31415]
LIMITS=dict(wall_seconds=1800,RSS_bytes=16*1024**3,CUDA_bytes=8*1024**3,
            root_bytes=4*1024**3,cache_bytes=3*1024**3,SATA_reserve_bytes=64*1024**3)


def need(ok,why):
    if not ok:raise RuntimeError(why)


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)


def write(p,value):
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D31 root writable')
    with p.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def identity(pid=None):
    pid=pid or os.getpid();s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,uid=Path(f'/proc/{pid}').stat().st_uid,startticks=int(s[19]),
                affinity=sorted(os.sched_getaffinity(pid)))


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def guard(torch=None):
    need(shutil.disk_usage(ROOT).free>=LIMITS['SATA_reserve_bytes'],'SATA reserve')
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=LIMITS['RSS_bytes'],'RSS budget')
    need(sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())<=LIMITS['root_bytes'],'Root budget')
    need(sum(p.stat().st_size for p in (ROOT/'cache').rglob('*') if p.is_file())<=LIMITS['cache_bytes'],'Cache budget')
    if torch is not None:need(torch.cuda.max_memory_reserved()<=LIMITS['CUDA_bytes'],'CUDA reserved budget')


def prepare():
    need(not ROOT.exists(),'Do not overwrite/reprepare D31')
    inv=read(D29/'INPUTS.json');prev=read(D30/'PROTOCOL_V01.json')
    rows=[r for s in inv['subjects'] for r in inv['personal_train'][s]]
    need(len(rows)==305 and len(inv['subjects'])==49,'Only original49 personal TRAIN305')
    nsum=sum(r['common_samples'] for r in rows);frames=valid=iv=hv=tc=tw=tr=wc=wt=0
    full=sum((r['common_samples']-192)//96+1 for r in inv['phases']['train'])
    geometries=[]
    for r in rows:
        n,off=r['common_samples'],r['offset'];native=(n-192)//96+1
        stop=(native-1)*96+191;f=n//512;v=min(f*512,stop)-1
        frames+=f;valid+=v;iv+=stop-1;hv+=stop-2;tr+=native
        for a in range(off//64*64,off+native,64):tc+=1;tw+=min(64,full-a)
        for a in range(0,n,4096):wc+=1;wt+=min(n,a+4096+124)-max(0,a-124)
        geometries.append(dict(record=r['record'],subject=r['subject'],frames=f,
                          nominal_points=f*512,supervised_valid_points=v,
                          all_Hann_valid_points=stop-1,H_statistics_points=stop-2))
    expected=dict(TRAIN_records_per_seed=305,TRAIN_samples_per_seed=nsum,
        frames_per_epoch=frames,batches_per_epoch=math.ceil(frames/64),tail_batch=frames%64,
        nominal_points_per_epoch=frames*512,valid_points_per_epoch=valid,
        I_statistics_points=iv,H_statistics_points=hv,missing_history_valid_points=iv-hv,
        unsupervised_valid_tail_points=iv-valid,T_full_phase_native_windows=full,
        T_model_records=915,W_model_records=915,T_input_windows=3*tw,
        T_retained_windows=3*tr,T_calls=3*tc,W_calls=3*wc,W_input_sample_times=3*wt,
        optimizer_updates=9*5*math.ceil(frames/64),TRAIN_nominal_presentations=9*5*frames*512,
        TRAIN_valid_presentations=9*5*valid,VAL_expert_NN_calls=0,VAL_EEG_reads=49,
        new_VAL_blocks=5*3*752)
    need((frames,valid,iv,hv)==(33531,17167325,17216606,17216301),'Independently confirmed exact support')
    need((3*tw,3*tr,3*tc,3*wc,3*wt)==(595122,537123,9300,13146,54725511),'TRAIN phase batch/halo geometry')
    assets=dict(prev['assets'])
    for p in [Path(__file__).resolve(),CORE,D30/'PROTOCOL_V01.json',D30/'COMPLETED.json',D30/'EXIT.json',D30/'CACHE_MANIFEST.json']:
        assets[str(p)]=sha(p)
    cache=read(D30/'CACHE_MANIFEST.json')
    for r in cache['records']:
        assets[r['waves_path']]=r['waves_sha256'];assets[r['valid_path']]=r['valid_sha256']
    for p,digest in assets.items():need(sha(p)==digest,'Frozen expert/cache/source bytes: '+p)
    inputs={}
    for r in rows+inv['phases']['val']:
        for key in ['eeg_path','envelope_path']:
            p=r[key];need(stamp(p)==inv['inputs'][p],'Original payload stamp');inputs[p]=stamp(p)
    cpus=sorted(os.sched_getaffinity(0))[:4];need(len(cpus)==4,'Available four cores')
    os.sched_setaffinity(0,cpus)
    os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    # No production signal/weight/NN reads in this pure synthetic check.
    wall,cpu=time.monotonic(),time.process_time();c=module('d31_synthetic_core',CORE);synthetic=c.synthetic()
    synthetic.update(elapsed_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,
                     process=identity(),source_sha256=sha(CORE),production_payload_reads=0)
    ROOT.mkdir(mode=0o700);(ROOT/'cache').mkdir(mode=0o700);(ROOT/'fits').mkdir(mode=0o700)
    arrays_bytes=3*nsum*33+3*305*2*128
    protocol=dict(task='PUB-01-S03_SS07',run='D31',patient_data='FORBIDDEN',
        scientific_status='SEEN_PERSON_REPEATED_DEVELOPMENT; NON_OOF_FROZEN_EXPERT_TRAIN_OUTPUTS',
        seeds=SEEDS,arms=['K','I','H'],rows=rows,val_rows=inv['phases']['val'],subjects=inv['subjects'],
        geometries=geometries,expected=expected,assets=assets,inputs=inputs,
        source_path=str(Path(__file__).resolve()),source_sha256=sha(__file__),core_path=str(CORE),core_sha256=sha(CORE),
        GPU=prev['GPU'],cpu_affinity=cpus,limits=LIMITS,
        cache=dict(columns=['T','W','target','EEG_TRAIN_normalized_power'],dtype='float64',
            shape='[N,4]',mask='bool[N], exact original Hann support',npy_bytes=arrays_bytes,
            metadata_upper_bytes=16*1024**2,cache_upper_bytes=arrays_bytes+16*1024**2,
            I_H_features='streamed per record in RAM; never persisted',
            VAL='D30 immutable six predictions/target/mask reused; power49 arrays in RAM only'),
        training=dict(frame=512,hop=512,batch=64,epochs=5,lr=.001,weight_decay=.01,
            optimizer='torch.optim.Adam default betas/eps/amsgrad=False; float64 gate parameters',
            order='frozen subjects then own TRAIN record order, increasing nonoverlap512 start; no shuffle',
            objective='.8*batch_valid_point_MSE+.2*mean_window(1-masked_Pearson)',
            Pearson_denominator_floor=1e-5,partial_Hann_windows='retain; MSE all batch valid points, Pearson mean over windows',
            selection='fixed epoch4 only; no VAL scoring/early stop during training',
            alpha='.25+.5*sigmoid(b+w*f), zero init; K 1parameter, I/H 5parameters'),
        features=dict(base=['T_squared','W_squared','T_minus_W_squared','normalized_EEG64_mean_square'],
            epsilon=1e-8,I='log current q',H='log mean q over valid strictly past t-96:t',
            invalid_endpoints='excluded entirely from history and statistics',
            normalization='per seed and I/H arm, all original TRAIN valid current points; H additionally needs >=1 valid past',
            constant_std_threshold=1e-12,constant='std=1 and standardized feature=0',
            missing='TRAIN mean => standardized0',arithmetic='float64; original experts remain FP32'),
        interventions=['H0: standardized features0, fixed trained bias',
                       'H_PERSONAL: fixed individual TRAIN-valid-point mean alpha, frozen before VAL'],
        new_test_external_reads=0,VAL_gate_fitting=0,VAL_expert_NN_calls=0)
    need(protocol['cache']['cache_upper_bytes']<LIMITS['cache_bytes'],'Exact cache upper bound')
    write(ROOT/'PROTOCOL_V01.json',protocol);write(ROOT/'SYNTHETIC_V01.json',synthetic)
    write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),source_sha256=sha(__file__),
        core_sha256=sha(CORE),synthetic_sha256=sha(ROOT/'SYNTHETIC_V01.json'),real_expert_NN_calls=0,new_fits=0))
    print(json.dumps(dict(root=str(ROOT),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),
        source_sha256=sha(__file__),core_sha256=sha(CORE),expected=expected,cache=protocol['cache'],synthetic=synthetic)),flush=True)


def frozen():
    f=read(ROOT/'FROZEN.json');p=read(ROOT/'PROTOCOL_V01.json')
    need(sha(ROOT/'PROTOCOL_V01.json')==f['protocol_sha256'],'Actual frozen protocol')
    need(sha(__file__)==f['source_sha256']==p['source_sha256'],'Actual frozen runner')
    need(sha(CORE)==f['core_sha256']==p['core_sha256'],'Actual frozen numerical core')
    return p


def supervise():
    p=frozen();need(not (ROOT/'STARTED.json').exists(),'No duplicate/new retry')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
    need(not any(s.split(',')[0].strip()==p['GPU'] for s in clients.splitlines()),'Idle selected GPU before worker')
    os.sched_setaffinity(0,p['cpu_affinity']);guard()
    write(ROOT/'SUPERVISOR_STARTED.json',dict(process=identity(),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),
           existing_GPU_clients=clients,source_sha256=sha(__file__)))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['GPU'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
             MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    start=time.monotonic()
    with (ROOT/'RUN.log').open('x') as log:
        child=subprocess.Popen([str(PYTHON),'-B',str(Path(__file__).resolve()),'run'],env=env,stdout=log,stderr=subprocess.STDOUT)
        write(ROOT/'CHILD_PROCESS.json',identity(child.pid))
        try:code=child.wait(timeout=1860)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:code=child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
    write(ROOT/'EXIT.json',dict(exit_code=code,true_Popen_wait=True,child=read(ROOT/'CHILD_PROCESS.json'),
          elapsed_seconds=time.monotonic()-start))
    return code


def csv_write(name,rows):
    with (ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def run():
    p=frozen();need(sorted(os.sched_getaffinity(0))==p['cpu_affinity'],'Four cores inherited before numeric import')
    start,cpu=time.monotonic(),time.process_time()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('D31 1800s wall')));signal.alarm(1800)
    write(ROOT/'STARTED.json',dict(process=identity(),source_sha256=sha(__file__),
          protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),numeric_imports_started=False))
    import numpy as np
    import torch
    c=module('d31_frozen_core',CORE);o=c.original
    sys.path.insert(0,str(WROOT/'input_v04'));import pub_01_s03_ss07_seawave_seen_model as sw
    o.configure(1024,'cuda:0');torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(LIMITS['CUDA_bytes']/torch.cuda.get_device_properties(0).total_memory)
    for path,digest in p['assets'].items():need(sha(path)==digest,'Bound source/expert/cache unchanged')
    for path,info in p['inputs'].items():need(stamp(path)==info,'Original TRAIN/VAL input stamp')
    signal_loader=o.Signals('cuda:0');prev=read(D30/'PROTOCOL_V01.json');valcache=read(D30/'CACHE_MANIFEST.json')
    models={(m['subject'],m['column']):m for m in prev['models']}
    # The only new VAL input is target-free EEG power, once per record, reused
    # across seeds. No new target/label normalization, expert forward or fit.
    val_power={}
    for row in p['val_rows']:
        raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
        x=((np.asarray(raw[:row['common_samples']],np.float32)-signal_loader.mean)/signal_loader.std).astype(np.float32)
        val_power[row['subject']]=np.mean(np.asarray(x,np.float64)**2,axis=1)
    counts=dict(T_model_records=0,W_model_records=0,T_input_windows=0,T_retained_windows=0,
                T_calls=0,W_calls=0,W_input_sample_times=0,optimizer_updates=0,
                TRAIN_EEG_reads=0,TRAIN_target_reads=0,VAL_EEG_reads=len(val_power),VAL_expert_NN_calls=0)
    manifest=[];all_blocks=[];fit_costs=[];alpha_rows=[];peak_reserved=peak_allocated=0
    for seed_index,seed in enumerate(SEEDS):
        o.configure(seed,'cuda:0');t=o.Strong(seed,'cuda:0').eval();w=sw.model(.65).to('cuda:0').eval()
        cache_dir=ROOT/f'cache/seed{seed}';cache_dir.mkdir(mode=0o700)
        records=[]
        for row in p['rows']:
            ss=row['subject'];raw_x,raw_y=signal_loader.raw(row)
            x_np=((np.asarray(raw_x,np.float32)-signal_loader.mean)/signal_loader.std).astype(np.float32)
            x=torch.from_numpy(np.ascontiguousarray(x_np)).to('cuda:0')
            matrix=np.empty((len(x_np),4),np.float64);matrix[:,2]=np.asarray(raw_y,np.float64)
            matrix[:,3]=np.mean(np.asarray(x_np,np.float64)**2,axis=1)
            counts['TRAIN_EEG_reads']+=1;counts['TRAIN_target_reads']+=1
            with torch.no_grad():
                tm=models[ss,'T'+str(seed)];wm=models[ss,'W'+str(seed)]
                t.network.load_state_dict(torch.load(tm['path'],map_location='cpu',weights_only=True)['model'],strict=True)
                matrix[:,0],keep,cost=c.predict_train(t,x,row,p['expected']['T_full_phase_native_windows'])
                w.load_state_dict(torch.load(wm['path'],map_location='cpu',weights_only=True),strict=True)
                def called(n):counts['W_calls']+=1;counts['W_input_sample_times']+=n
                matrix[:,1]=sw.continuous(w,x.T.contiguous(),called)
            for key,value in cost.items():counts[key]+=value
            counts['T_model_records']+=1;counts['W_model_records']+=1
            need(np.isfinite(matrix).all(),'Finite raw TRAIN cache')
            geom=next(g for g in p['geometries'] if g['record']==row['record'])
            need(int(keep.sum())==geom['all_Hann_valid_points'] and int(keep[:geom['nominal_points']].sum())==geom['supervised_valid_points'],'Exact cached versus supervised support')
            stem=ss+'_'+str(row['record_id']);wave_path=cache_dir/(stem+'_waves.npy');mask_path=cache_dir/(stem+'_valid.npy')
            for path,array in [(wave_path,matrix),(mask_path,keep)]:
                with path.open('xb') as f:np.save(f,array,allow_pickle=False)
            meta=dict(seed=seed,subject=ss,record=row['record'],row=row,waves_path=str(wave_path),
                valid_path=str(mask_path),waves_sha256=sha(wave_path),valid_sha256=sha(mask_path),
                columns=p['cache']['columns'],T_weight=tm,W_weight=wm)
            records.append(meta);manifest.append(meta);guard(torch)
            del raw_x,raw_y,x_np,x,matrix,keep
        del t,w;torch.cuda.empty_cache()
        write(ROOT/f'CACHE_seed{seed}.json',records)
        # All features are derived from the once-only authoritative cache;
        # no I/H feature tensor is persisted, and no expert is called again.
        raw_features=[];moments={a:[np.zeros(4),np.zeros(4),0] for a in ['I','H']}
        for meta in records:
            waves=np.load(meta['waves_path'],mmap_mode='r',allow_pickle=False);keep=np.load(meta['valid_path'],allow_pickle=False)
            ii,hh,iv,hv=c.features(waves,keep)
            raw_features.append(dict(meta=meta,waves=waves,keep=keep,I=ii,H=hh,I_known=iv,H_known=hv))
            for arm,feature,known in [('I',ii,iv),('H',hh,hv)]:
                moments[arm][0]+=feature[known].sum(0);moments[arm][1]+=(feature[known]**2).sum(0);moments[arm][2]+=int(known.sum())
        stats={arm:c.moments_finish(*moments[arm]) for arm in ['I','H']}
        need(stats['I']['count']==p['expected']['I_statistics_points'] and stats['H']['count']==p['expected']['H_statistics_points'],'Exact all-TRAIN statistics support')
        write(ROOT/f'TRAIN_STATS_seed{seed}.json',stats)
        for r in raw_features:
            for arm in ['I','H']:r[arm]=c.standardize(r[arm],r[arm+'_known'],stats[arm])
        def dataset_column(column):
            arrays=[r['waves'][:len(r['waves'])//512*512,column] for r in raw_features]
            return torch.from_numpy(np.concatenate(arrays).reshape(-1,512)).to('cuda:0')
        aa,bb,yy=[dataset_column(j) for j in range(3)]
        masks=torch.from_numpy(np.concatenate([r['keep'][:len(r['keep'])//512*512] for r in raw_features]).reshape(-1,512)).to('cuda:0')
        ff={arm:torch.from_numpy(np.concatenate([r[arm][:len(r[arm])//512*512] for r in raw_features]).reshape(-1,512,4)).to('cuda:0') for arm in ['I','H']}
        need(len(aa)==33531 and int(masks.sum())==p['expected']['valid_points_per_epoch'],'Exact shared batch geometry')
        params={arm:torch.nn.Parameter(torch.zeros(1 if arm=='K' else 5,dtype=torch.float64,device='cuda:0')) for arm in ['K','I','H']}
        optimizers={arm:torch.optim.Adam([params[arm]],lr=.001,weight_decay=.01) for arm in params}
        histories={arm:[] for arm in params};fit_start=time.monotonic();fit_cpu=time.process_time()
        for epoch in range(5):
            sums={arm:np.zeros(3) for arm in params};seen=0
            for first in range(0,len(aa),64):
                last=min(first+64,len(aa));seen+=last-first
                for arm in ['K','I','H']:
                    optimizer=optimizers[arm];optimizer.zero_grad(set_to_none=True)
                    feature=ff['I' if arm=='K' else arm][first:last]
                    loss,mse,correlation=c.objective(params[arm],feature,aa[first:last],bb[first:last],yy[first:last],masks[first:last])
                    need(bool(torch.isfinite(loss)),'Finite fixed hybrid objective');loss.backward()
                    need(bool(torch.isfinite(params[arm].grad).all()),'Finite gate gradients')
                    optimizer.step();counts['optimizer_updates']+=1
                    sums[arm]+=np.array([float(loss.detach()),float(mse.detach()),float(correlation.detach())])*(last-first)
                if counts['optimizer_updates']%150==0:guard(torch)
            need(seen==33531,'Keep tail batch59, no record-tail additions')
            for arm in params:
                folder=ROOT/f'fits/seed{seed}/{arm}';folder.mkdir(parents=True,exist_ok=True)
                histories[arm].append(dict(epoch=epoch,updates=524,windows=seen,
                    objective=float(sums[arm][0]/seen),MSE=float(sums[arm][1]/seen),Pearson=float(sums[arm][2]/seen)))
                # Small learned states remain server-only. No resume is implemented.
                with (folder/f'EPOCH_{epoch}_STATE.pt').open('xb') as stream:
                    torch.save(dict(epoch=epoch,parameters=params[arm].detach().cpu(),optimizer=optimizers[arm].state_dict(),
                        torch_rng=torch.get_rng_state(),CUDA_rng=torch.cuda.get_rng_state(),seed=seed,arm=arm),stream)
            print(json.dumps(dict(seed=seed,epoch=epoch,optimizer_updates=counts['optimizer_updates'])),flush=True)
        learned={arm:params[arm].detach().cpu().numpy().copy() for arm in params}
        train_alpha={s:[0.,0] for s in p['subjects']}
        for r in raw_features:
            values=c.alpha_numpy(learned['H'],r['H'])[r['keep']];acc=train_alpha[r['meta']['subject']]
            acc[0]+=float(values.sum());acc[1]+=len(values)
        train_alpha={s:v[0]/v[1] for s,v in train_alpha.items()}
        for arm in params:
            folder=ROOT/f'fits/seed{seed}/{arm}'
            write(folder/'FINAL_GATE.json',dict(seed=seed,arm=arm,epoch=4,parameters=learned[arm].tolist(),
                  TRAIN_stats=None if arm=='K' else stats[arm],H_personal_TRAIN_mean_alpha=train_alpha if arm=='H' else None))
            write(folder/'HISTORY.json',histories[arm])
            write(folder/'COMPLETED.json',dict(passed=True,seed=seed,arm=arm,epochs=5,updates=2620,
                  selected_epoch=4,selection='fixed beforehand; no VAL early stopping',
                  parameter_count=len(learned[arm]),final_gate_sha256=sha(folder/'FINAL_GATE.json'),
                  final_state_sha256=sha(folder/'EPOCH_4_STATE.pt'),history_sha256=sha(folder/'HISTORY.json')))
        fit_costs.append(dict(seed=seed,fits=3,elapsed_seconds=time.monotonic()-fit_start,CPU_seconds=time.process_time()-fit_cpu,
                             updates=7860,TRAIN_valid_presentations=15*p['expected']['valid_points_per_epoch']))
        # Freeze TRAIN means before any VAL scoring for this seed. No VAL alpha means.
        write(ROOT/f'H_PERSONAL_TRAIN_ALPHA_seed{seed}.json',train_alpha)
        del aa,bb,yy,masks,ff,params,optimizers,raw_features;torch.cuda.empty_cache()
        for row in p['val_rows']:
            vc=next(v for v in valcache['records'] if v['subject']==row['subject'])
            original=np.load(vc['waves_path'],mmap_mode='r',allow_pickle=False);keep=np.load(vc['valid_path'],allow_pickle=False)
            waves=np.column_stack((original[:,seed_index],original[:,seed_index+3],original[:,6],val_power[row['subject']]))
            ii,hh,iv,hv=c.features(waves,keep);ii=c.standardize(ii,iv,stats['I']);hh=c.standardize(hh,hv,stats['H'])
            alpha=dict(K=np.full(len(waves),c.alpha_numpy(learned['K'])),I=c.alpha_numpy(learned['I'],ii),
                       H=c.alpha_numpy(learned['H'],hh),H0=np.full(len(waves),c.alpha_numpy(learned['H'][:1])),
                       H_PERSONAL=np.full(len(waves),train_alpha[row['subject']]))
            for arm,a in alpha.items():
                need(np.isfinite(a).all() and np.min(a)>=.25 and np.max(a)<=.75,'Frozen alpha bounds')
                wave=waves[:,1]+a*(waves[:,0]-waves[:,1])
                for b in c.score(wave,waves[:,2],keep,row,vc['blocks']):all_blocks.append(dict(seed=seed,arm=arm,**b))
                values=a[keep]
                alpha_rows.append(dict(seed=seed,arm=arm,subject=row['subject'],points=len(values),
                    minimum=float(values.min()),q01=float(np.quantile(values,.01)),median=float(np.median(values)),
                    q99=float(np.quantile(values,.99)),maximum=float(values.max()),mean=float(values.mean())))
        guard(torch)
        peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved())
        peak_allocated=max(peak_allocated,torch.cuda.max_memory_allocated())
    for key in ['T_model_records','W_model_records','T_input_windows','T_retained_windows','T_calls','W_calls','W_input_sample_times','optimizer_updates','VAL_EEG_reads','VAL_expert_NN_calls']:
        need(counts[key]==p['expected'][key],'Frozen complete budget: '+key)
    need(len(all_blocks)==11280,'All15 fixed new output rules, original752 blocks')
    people=[];summary=[];stories=[]
    for seed in SEEDS:
        for arm in ['K','I','H','H0','H_PERSONAL']:
            rows=[r for r in all_blocks if r['seed']==seed and r['arm']==arm];ps=[]
            for subject in p['subjects']:
                bs=[r for r in rows if r['subject']==subject];sample=bs[0]
                pr=dict(seed=seed,arm=arm,subject=subject,story=sample['story'],source_family=sample['source_family'],blocks=len(bs),
                        r=float(np.mean([r['r'] for r in bs])),MSE=float(np.mean([r['MSE'] for r in bs])))
                people.append(pr);ps.append(pr)
            summary.append(dict(seed=seed,arm=arm,people=49,r=float(np.mean([r['r'] for r in ps])),MSE=float(np.mean([r['MSE'] for r in ps]))))
            for story in sorted({r['story'] for r in ps}):
                ss=[r for r in ps if r['story']==story];stories.append(dict(seed=seed,arm=arm,story=story,people=len(ss),
                    r=float(np.mean([r['r'] for r in ss])),MSE=float(np.mean([r['MSE'] for r in ss]))))
    csv_write('BLOCKS.csv',all_blocks);csv_write('PEOPLE.csv',people);csv_write('RULES.csv',summary)
    csv_write('STORIES.csv',stories);csv_write('VAL_ALPHA_DISTRIBUTIONS.csv',alpha_rows)
    write(ROOT/'CACHE_MANIFEST.json',dict(columns=p['cache']['columns'],records=manifest,never_download=True))
    write(ROOT/'FIT_COSTS.json',fit_costs);guard(torch)
    for path,info in p['inputs'].items():need(stamp(path)==info,'End original input identity')
    need(sha(__file__)==p['source_sha256'] and sha(CORE)==p['core_sha256'],'End frozen sources')
    write(ROOT/'COMPLETED.json',dict(passed=True,process=identity(),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),
          source_sha256=sha(__file__),core_sha256=sha(CORE),counts=counts,rules=summary,
          elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
          peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          peak_CUDA_reserved=max(peak_reserved,torch.cuda.max_memory_reserved()),peak_CUDA_allocated=max(peak_allocated,torch.cuda.max_memory_allocated()),
          cache_bytes=sum(x.stat().st_size for x in (ROOT/'cache').rglob('*') if x.is_file()),
          root_bytes_before_receipt=sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file()),
          real_VAL_expert_NN_calls=0,old_test_external_reads=0,expert_updates=0,new_gate_fits=9))
    signal.alarm(0)


if __name__=='__main__':
    need(len(sys.argv)==2 and sys.argv[1] in ['prepare','supervise','run'],'Explicit D31 action')
    try:result=globals()[sys.argv[1]]()
    except BaseException as error:
        if sys.argv[1]=='run' and ROOT.exists() and not (ROOT/'FAILURE.json').exists():
            write(ROOT/'FAILURE.json',dict(type=type(error).__name__,message=str(error),process=identity()))
        raise
    sys.exit(result or 0)
