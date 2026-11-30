"""D33 sole fixed fold0 orchestration. All payload computation stays on 2203."""
import argparse
import ast
from bisect import bisect_right
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

SATA=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=SATA/'s03_source_held_reliability_20261130'
PROTOCOL=ROOT/'PROTOCOL_V03.json'
FROZEN=ROOT/'FROZEN_V03.json'
ENGINEERING=ROOT/'ENGINEERING_V03.json'
D24=SATA/'s03_source_family_crossfit_20261106'
D27=SATA/'s03_seawave_seen_reference_20261106'
D29=SATA/'s03_personal_transformer_control_20261118'
D30=SATA/'s03_fixed_fusion_diagnostic_20261130'
D31=SATA/'s03_reliability_fusion_20261130'
D31_CORE=SATA/'s03_reliability_core_20261130.py'
PYTHON=HOME/'s03_strong_baselines_20261013/env01/bin/python'
SEEDS=[1024,2026,31415]
GPUS=['GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba']
GIB=1024**3
CUDA_CAP=dict(W_INITIAL=12*GIB,W_PERSONAL=2*GIB,T_PERSONAL=3*GIB,EVALUATE=8*GIB)
LIMITS=dict(root_bytes=16*GIB,SATA_reserve_bytes=64*GIB,worker_RSS_bytes=32*GIB,
    aggregate_RSS_bytes=256*GIB,max_workers=8,CPU_per_worker=4,GPU_reserve_bytes=4*GIB,
    wall_seconds=7*86400,fit_timeout_seconds=12*3600,evaluation_timeout_seconds=3600)


def need(ok,why):
    if not ok:raise RuntimeError(why)


def check_resume_policy(stage,resume):
    need(not(resume and stage=='T_PERSONAL'),'T resume forbidden: continuation gate failed; stop/report interrupted T fit')


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def stamp(path):
    s=Path(path).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)


def write(path,value):
    path=Path(path);need(path.is_relative_to(ROOT),'Only new D33 root writable')
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def immutable(path,value):
    if Path(path).exists():need(read(path)==value,'Append-only evidence matches')
    else:write(path,value)


def update(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.writing')
    need(path.is_relative_to(ROOT),'Only D33 status may be replaced')
    with temp.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def atomic_torch(path,value):
    import torch
    path=Path(path);temp=path.with_suffix('.writing')
    need(path.is_relative_to(ROOT),'Only D33 recoverable state may be replaced')
    with temp.open('xb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def identity(pid=None):
    pid=pid or os.getpid();v=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    env=Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
    gpu=next((s.split(b'=',1)[1].decode() for s in env if s.startswith(b'CUDA_VISIBLE_DEVICES=')), '')
    return dict(pid=pid,uid=Path(f'/proc/{pid}').stat().st_uid,startticks=int(v[19]),
        affinity=sorted(os.sched_getaffinity(pid)),GPU=gpu)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def tree_bytes(root,paths=None):
    total=0
    for path in (Path(root).rglob('*') if paths is None else paths):
        try:
            if path.is_file():total+=path.stat().st_size
        except FileNotFoundError:continue
    return total


def guard(torch=None,cap=None):
    need(shutil.disk_usage(ROOT).free>=LIMITS['SATA_reserve_bytes'],'Preserve64GiB SATA')
    need(tree_bytes(ROOT)<=LIMITS['root_bytes'],'D33 root16GiB incl temporary state')
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=LIMITS['worker_RSS_bytes'],'Worker RSS32GiB')
    if torch is not None:need(torch.cuda.max_memory_reserved()<=cap,'Stage reserved CUDA cap')


def nw(row,frame,hop):return (row['common_samples']-frame)//hop+1


def geometry(rows,frame,hop,batch):
    n=sum(nw(r,frame,hop) for r in rows)
    return dict(windows=n,steps=math.ceil(n/batch),tail=n%batch or batch,
        nominal_points=n*frame,records=len(rows))


def support(row):
    n=row['common_samples'];stop=((n-192)//96)*96+191;frames=n//512
    return dict(record=row['record'],frames=frames,nominal_points=frames*512,
        supervised_valid_points=min(frames*512,stop)-1,
        all_Hann_valid_points=stop-1,H_statistics_points=stop-2)


def physical_geometry(rows):
    counts=[nw(r,512,6) for r in rows];ends=[];n=0;valid=0;native=0
    for row,count in zip(rows,counts):
        n+=count;ends.append(n);stop=((row['common_samples']-192)//96)*96+191
        last_first=max(0,(stop-512)//6+1)
        invalid_tail=sum(max(0,j*6+512-stop) for j in range(last_first,count))
        valid+=count*512-1-invalid_tail
    for step in range(math.ceil(n/8)):
        first,last=step*8,min((step+1)*8,n)
        while first<last:
            i=bisect_right(ends,first);base=ends[i-1] if i else 0;end=min(last,ends[i])
            a=(first-base)*6;b=(end-base-1)*6
            lo=max(0,math.ceil((a-190)/96));hi=min(nw(rows[i],192,96)-1,(b+510)//96)
            native+=hi-lo+1;first=end
    return dict(physical512_spans=n,nominal_target_points=n*512,valid_target_points=valid,
        native192_windows=native,native192_input_sample_times=native*192,native_forward_batches=math.ceil(n/8))


def prediction_geometry(rows,total):
    calls=windows=retained=wc=wt=0
    for row in rows:
        n=row['common_samples'];count=nw(row,192,96);off=row['offset'];retained+=count
        for a in range(off//64*64,off+count,64):calls+=1;windows+=min(64,total-a)
        for a in range(0,n,4096):wc+=1;wt+=min(n,a+4096+124)-max(0,a-124)
    return dict(T_model_records=3*len(rows),W_model_records=3*len(rows),T_calls=3*calls,
        T_input_windows=3*windows,T_retained_windows=3*retained,W_calls=3*wc,W_input_sample_times=3*wt,
        EEG_reads=len(rows),target_reads=len(rows))


def source_files():
    files=[Path(__file__).parent/name for name in ['pub_01_s03_ss07_source_held.py','pub_01_s03_ss07_source_held_core.py','pub_01_s03_ss07_source_held_evaluate.py','pub_01_s03_ss07_source_held_launch.py']]
    files+=[D29/'input/pub_01_s03_ss07_personal_transformer_core.py',D31_CORE]
    files+=list((D27/'input_v04').glob('pub_01_s03_ss07_seawave_seen_*.py'))
    files+=list((D27/'author').glob('*.py'))
    files+=[HOME/'s03_strong_baselines_20261015/transformer_available01/input/pub_01_s03_method_models.py',
        HOME/'s03_strong_baselines_20261015/transformer_available01/training_seed1024_attempt04/config_frozen.json']
    return {str(f):sha(f) for f in sorted(set(files))}


def prepare():
    need(not PROTOCOL.exists(),'No protocol overwrite')
    ROOT.mkdir(mode=0o700,exist_ok=True)
    for name in ['fits','workers','cache','gates']:(ROOT/name).mkdir(mode=0o700,exist_ok=True)
    need(not list((ROOT/'fits').iterdir()) and not list((ROOT/'workers').iterdir()) and not list((ROOT/'cache').iterdir()),'No formal fits/predictions before new protocol')
    inv=read(D29/'INPUTS.json');old=read(D24/'FOLD_AND_BUDGET_CANDIDATE_V2.json')
    held=sorted(f['source_family'] for f in old['folds'][0]['families'])
    shared=sorted([r for r in inv['phases']['train'] if r['source_family'] not in held],key=lambda r:r['record'])
    personal={s:[r for r in inv['personal_train'][s] if r['source_family'] not in held] for s in inv['subjects']}
    cal=[r for s in inv['subjects'] for r in inv['personal_train'][s] if r['source_family'] in held]
    need((len(shared),sum(map(len,personal.values())),len(cal),sum(r['common_samples'] for r in cal))==(282,220,85,4595952),'Existing fold0 only')
    need(all(2<=len(personal[s])<=6 and 1<=sum(r['subject']==s for r in cal)<=3 for s in inv['subjects']),'All49 train and calibrate')
    jobs=[]
    physical={s:physical_geometry(personal[s]) for s in inv['subjects']}
    for stage,epochs in [('W_INITIAL',77),('T_PERSONAL',3),('W_PERSONAL',14)]:
        frame,hop,batch=(320,32,32) if stage=='W_INITIAL' else (512,6,8)
        for seed in SEEDS:
            for subject in ([None] if stage=='W_INITIAL' else inv['subjects']):
                geo=geometry(shared if subject is None else personal[subject],frame,hop,batch)
                key=f'{stage}_seed{seed}'+('_'+subject if subject else '')
                jobs.append(dict(key=key,stage=stage,seed=seed,subject=subject,epochs=epochs,updates=epochs*geo['steps'],
                    physical_per_epoch=physical[subject] if stage=='T_PERSONAL' else None,**geo))
    totals={stage:sum(j['updates'] for j in jobs if j['stage']==stage) for stage in ['W_INITIAL','T_PERSONAL','W_PERSONAL']}
    need(totals==dict(W_INITIAL=3628317,T_PERSONAL=2348478,W_PERSONAL=10959564),'Exact297 expert budget')
    geos=[support(r) for r in cal];frames=sum(g['frames'] for g in geos)
    need(frames==8938 and math.ceil(frames/64)==140 and frames%64==42,'Exact18 gate budget')
    prediction_expected=dict(CAL=prediction_geometry(cal,sum(nw(r,192,96) for r in inv['phases']['train'])),
        VAL=prediction_geometry(inv['phases']['val'],inv['VAL_native_windows']))
    need(prediction_expected['CAL']==dict(T_model_records=255,W_model_records=255,T_calls=2478,T_input_windows=158592,T_retained_windows=143241,W_calls=3480,W_input_sample_times=14587656,EEG_reads=85,target_reads=85),'Independent CAL native/global64/halo budget')
    need(prediction_expected['VAL']==dict(T_model_records=147,W_model_records=147,T_calls=1572,T_input_windows=100524,T_retained_windows=91500,W_calls=2256,W_input_sample_times=9328167,EEG_reads=49,target_reads=49),'Independent VAL native/global64/halo budget')
    assets=source_files();inputs={}
    for path in [D29/'INPUTS.json',D24/'FOLD_AND_BUDGET_CANDIDATE_V2.json',D31/'CACHE_MANIFEST.json',D30/'MIXED_BLOCKS.csv',
                 D30/'CACHE_MANIFEST.json',D30/'PROTOCOL_V01.json',ROOT/'COORDINATOR_DECISION.md']:
        assets[str(path)]=sha(path)
    engineering_paths=[ROOT/'FROZEN.json',ROOT/'PROTOCOL_V01.json',ROOT/'ENGINEERING_EXIT.json',
        ROOT/'T_RESUME_DIAGNOSTIC_V03.json',ROOT/'T_RESUME_DIAGNOSTIC_V03.py',ROOT/'T_RESUME_CHECK_V02.json',ROOT/'ENGINEERING_EXIT_V02.json',ROOT/'FROZEN_V02.json',ROOT/'PROTOCOL_V02.json']
    engineering_paths+=[ROOT/f'engineering/{key}/RESUME_CHECK.json' for key in ['W_INITIAL_seed1024','W_PERSONAL_seed1024_sub-001']]
    for path in engineering_paths:assets[str(path)]=sha(path)
    inherit=[]
    for seed in SEEDS:
        folder=D24/f'formal/seed{seed}_fold0';receipt=read(folder/'COMPLETED.json')
        need(set(receipt['fit_records'])=={r['record'] for r in shared},'Inherited complete shared family exclusion')
        need(receipt['original_VAL_reads']==receipt['OOF_label_reads']==receipt['old_test_reads']==0,'No inherited held/VAL selection')
        ref=read(D24/f'coordinator_upstream_audit_v03/seed{seed}_fold0.json')
        for name in ['FT.pt','READOUT.npz','UPSTREAM_FROZEN.json','COMPLETED.json']:
            path=folder/name;digest=sha(path);need(digest in json.dumps(ref),'Original audit identity');assets[str(path)]=digest
        inherit.append(dict(seed=seed,CLIP_updates=receipt['contrastive']['updates'],
            head_updates=sum(x['updates'] for x in receipt['head']),FT_updates=sum(x['updates'] for x in receipt['FT']),
            wall_seconds=receipt['wall_seconds'],CPU_seconds=receipt['total_CPU_seconds']))
    d31=read(D31/'CACHE_MANIFEST.json');calkeys={r['record'] for r in cal}
    iscache=[m for m in d31['records'] if m['record'] in calkeys]
    need(len(iscache)==255,'All85 IS caches per seed')
    oldmodels={(m['subject'],m['column']):m for m in read(D30/'PROTOCOL_V01.json')['models']}
    for m in iscache:
        need(m['T_weight']==oldmodels[m['subject'],'T'+str(m['seed'])] and m['W_weight']==oldmodels[m['subject'],'W'+str(m['seed'])],'IS and FULL expert identities match')
        for key in ['waves','valid']:
            path=m[key+'_path'];need(sha(path)==m[key+'_sha256'],'Actual IS cache binding');assets[path]=m[key+'_sha256']
    valcache=read(D30/'CACHE_MANIFEST.json')
    for m in valcache['records']:
        for key in ['waves','valid']:
            path=m[key+'_path'];need(sha(path)==m[key+'_sha256'],'Actual FULL cache binding');assets[path]=m[key+'_sha256']
    for r in shared+cal+inv['phases']['val']:
        for key in ['eeg_path','envelope_path']:
            path=r[key];need(stamp(path)==inv['inputs'][path],'Inherited public input stamp');inputs[path]=stamp(path)
    # Conservative frozen root bound includes an atomic write for every active worker.
    ns=sum(r['common_samples'] for r in cal);nv=sum(r['common_samples'] for r in inv['phases']['val'])
    storage=dict(T_recoverable_states=147*46*1024**2,W_recoverable_states=150*4*1024**2,
        atomic_inflight=8*46*1024**2,CAL_HELD_six_predictions_target_mask=ns*57+85*256,
        HELPER_VAL_six_predictions_target_mask=nv*57+49*256,
        CAL_VAL_shared_power=(ns+nv)*8+134*128,
        small_gates_receipts_logs=256*1024**2,IS_and_FULL_references_new_bytes=0,
        new_latent_files=0,new_normalized_EEG_files=0)
    storage['total_upper_bytes']=sum(storage.values());need(storage['total_upper_bytes']<LIMITS['root_bytes'],'Whole matrix disk upper bound')
    pool=sorted(os.sched_getaffinity(0))[:32];need(len(pool)==32,'Eight independent four-core worker slots')
    p=dict(task='PUB-01-S03_SS07',run='D33',patient_data='FORBIDDEN',fold=0,seeds=SEEDS,
        held_families=held,shared_train=shared,personal_train=personal,calibration=cal,val_rows=inv['phases']['val'],
        subjects=inv['subjects'],jobs=jobs,calibration_geometry=geos,expert_updates=totals,
        gate=dict(sources=['HELD','IS'],arms=['K','I','H'],epochs=5,batch=64,frame=512,hop=512,
            frames=frames,steps=140,tail=42,updates=12600,lr=.001,weight_decay=.01,
            supervised_valid_points_per_epoch=sum(g['supervised_valid_points'] for g in geos),
            I_statistics_points=sum(g['all_Hann_valid_points'] for g in geos),H_statistics_points=sum(g['H_statistics_points'] for g in geos),
            nominal_presentations=18*5*frames*512,valid_presentations=18*5*sum(g['supervised_valid_points'] for g in geos),
            objective='D31 .8*batch-valid-point MSE+.2*mean_window(1-r), clamp1e-5; fixed last epoch; no VAL selection',
            alpha='.25+.5*sigmoid(b+w*f), zero-init; I/H four target-free log features, past96 valid history, D31 normalization',
            statistics='Own85 CAL only, independently for HELD/IS and seed; all valid record points; H missing=>TRAINmean'),
        deployments=['FULL','HELPER'],seed_score_rows=90,new_optimization_updates=16948959,
        TRAIN_phase_native_windows=sum(nw(r,192,96) for r in inv['phases']['train']),
        VAL_phase_native_windows=inv['VAL_native_windows'],IS_cache=iscache,FULL_cache=valcache['records'],
        inherited_T_cost=inherit,assets=assets,inputs=inputs,storage=storage,limits=LIMITS,
        prediction_expected=prediction_expected,
        cpu_pool=pool,GPUS=GPUS,CUDA_caps=CUDA_CAP,
        checkpoints='One CURRENT per expert including optimizer/scheduler/RNG, every2048 and epoch/final; fixed endpoint no best/VAL',
        recovery=dict(T_resume_allowed=False,T_continuation_passed=False,
            T='Fresh original-origin only; if interrupted stop/report, no automatic retry or recovery',
            W='Validated exact continuation; explicitly registered manual resume only',
            evidence='V01 strict and V02 relative-moment gates remain failed; 13 engineering updates'),
        cache_schema='CAL/HELPER waves float64[N,7]:T1024,T2026,T31415,W1024,W2026,W31415,target; bool[N] Hann mask; shared power float64[N]',
        temporal_scope='T±190/W±124 offline; H gate strict past alone does not imply system causality',
        old_test_external_reads=0,scientific_status='Repeated-development single source-held calibration; no SOTA/novelty claim')
    write(PROTOCOL,p);write(FROZEN,dict(protocol_sha256=sha(PROTOCOL),sources=source_files()))
    print(json.dumps(dict(protocol_sha256=sha(PROTOCOL),expert_updates=totals,gate=p['gate'],storage=storage,inherited_T_cost=inherit,prediction_expected=p['prediction_expected'])),flush=True)


def frozen():
    f=read(FROZEN);p=read(PROTOCOL)
    need(sha(PROTOCOL)==f['protocol_sha256'],'Frozen actual protocol')
    need(source_files()==f['sources'],'Frozen actual implementation/dependencies')
    return p


def import_core(slot=0):
    p=frozen();os.sched_setaffinity(0,p['cpu_pool'][slot*4:slot*4+4])
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='4'
    import pub_01_s03_ss07_source_held_core as c
    return c


def engineering():
    p=frozen();need(not ENGINEERING.exists(),'Bounded engineering only once')
    # Reuse the finite actual V01 cases; do not repeat their real training.
    for path,digest in p['assets'].items():need(sha(path)==digest,'Bound old evidence/source/cache')
    cases=[read(ROOT/f'engineering/{key}/RESUME_CHECK.json') for key in ['W_INITIAL_seed1024','W_PERSONAL_seed1024_sub-001']]
    need(all(x['passed'] and all(x['checks'].values()) for x in cases),'Both W actual continuation exact')
    tr=read(ROOT/'T_RESUME_CHECK_V02.json')
    need(tr['passed'] is False and read(ROOT/'ENGINEERING_EXIT_V02.json')['exit_code']==1,'Actual T continuation gate remains failed')
    need(all(tr['instantaneous_exact'].values()) and all(tr['next_step_exact'].values()),'Preserved other exact state checks')
    checks=[]
    core_tree=ast.parse(Path(__file__).with_name('pub_01_s03_ss07_source_held_core.py').read_text())
    fit_node=next(n for n in core_tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit');first=fit_node.body[0]
    need(isinstance(first,ast.Expr) and ast.unparse(first.value)=="d.check_resume_policy(job['stage'], resume)",'First fit operation rejects T resume before loading/NN')
    for label in ['driver_policy','fit_first_statement']:
        try:
            if label=='driver_policy':check_resume_policy('T_PERSONAL',True)
            else:eval(compile(ast.Expression(first.value),'actual_fit_first_statement','eval'),dict(d=sys.modules[__name__],job=dict(stage='T_PERSONAL'),resume=True))
        except RuntimeError as exc:checks.append(dict(path=label,T_resume_rejected=True,error=str(exc),weight_reads=0,NN_calls=0))
        else:raise RuntimeError('T resume prohibition failed')
    for stage,resume in [('T_PERSONAL',False),('W_INITIAL',False),('W_PERSONAL',False),('W_INITIAL',True),('W_PERSONAL',True)]:check_resume_policy(stage,resume)
    # Simulate a concurrent rename and retain the renamed file as evidence.
    directory=ROOT/'STDLIB_GUARD_CHECK';directory.mkdir(mode=0o700)
    before=directory/'before.writing';before.write_bytes(b'guard123');paths=[before]
    os.rename(before,directory/'retained_after_rename.txt')
    need(tree_bytes(directory,paths)==0 and tree_bytes(directory)==8,'Concurrent disappearance is harmless; retained file counted')
    class Forbidden:
        def is_file(self):return True
        def stat(self):raise PermissionError('synthetic permission error must propagate')
    try:tree_bytes(directory,[Forbidden()])
    except PermissionError:pass
    else:raise RuntimeError('tree_bytes swallowed an unrelated filesystem error')
    os.sched_setaffinity(0,p['cpu_pool'][:4])
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='4'
    import numpy as np
    with np.load(D24/'formal/seed1024_fold0/READOUT.npz',allow_pickle=False) as z:mean,std=z['mean'].copy(),z['std'].copy()
    for seed in SEEDS:
        with np.load(D24/f'formal/seed{seed}_fold0/READOUT.npz',allow_pickle=False) as z:
            need(np.array_equal(mean,z['mean']) and np.array_equal(std,z['std']),'All seeds have identical common fold power transform')
    write(ENGINEERING,dict(passed=True,acceptance='FRESH_START_READY_WITH_T_RESUME_FORBIDDEN',process=identity(),
        fresh_start_ready=True,T_resume_allowed=False,T_continuation_passed=False,
        W_exact_continuation=cases,T_failed_continuation=tr,T_resume_rejection_checks=checks,tree_bytes_race_check=True,original_strict_T_gate_passed=False,
        loading_state_tolerance=0,
        formal_optimizer_or_precision_changed=False,new_expert_forward_calls=0,new_optimizer_updates=0,
        fold_normalization_three_seeds_bit_equal=True,
        inherited_actual_engineering_updates=13,total_engineering_updates=13,formal_updates=0,CAL_VAL_reads=0,
        engineering_weights_reused_formally=False,
        source_changes='V03 forbids T resume, fixes status/version binding and concurrent stat race; V01/V02 gates remain failed; training arithmetic unchanged'))


def devices():
    def rows(query):return [r.split(',') for r in subprocess.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader,nounits'],text=True).strip().splitlines() if r.strip()]
    memory={r[0].strip():[int(r[1])*1024**2,int(r[2])*1024**2] for r in rows('gpu=uuid,memory.used,memory.total')}
    clients={g:set() for g in GPUS}
    for r in rows('compute-apps=gpu_uuid,pid'):
        if r[0].strip() in clients:clients[r[0].strip()].add(int(r[1]))
    return memory,clients


def supervise():
    p=frozen();eng=read(ENGINEERING)
    need(eng['fresh_start_ready'] and eng['T_resume_allowed'] is False and eng['T_continuation_passed'] is False,'Fresh start ready; T continuation failed and disabled')
    review=read(ROOT/'EXECUTION_REVIEW.json');need(review['passed'] and review['protocol_sha256']==sha(PROTOCOL) and review['engineering_sha256']==sha(ENGINEERING),'Independent actual-source/engineering review')
    need(not (ROOT/'SUPERVISOR_STARTED.json').exists(),'Unique supervisor, no duplicate or automatic retry')
    for path,digest in p['assets'].items():need(sha(path)==digest,'Frozen source/asset/cache identity')
    for path,info in p['inputs'].items():need(stamp(path)==info,'Frozen raw input identity')
    memory,clients=devices();need(all(not clients[g] for g in GPUS),'Both GPUs initially idle')
    write(ROOT/'SUPERVISOR_STARTED.json',dict(process=identity(),protocol_sha256=sha(PROTOCOL),GPUS=memory,clients={g:sorted(s) for g,s in clients.items()}))
    pending=list(p['jobs']);active={};done=[];start=time.monotonic();error=None
    try:
        while pending or active:
            need(time.monotonic()-start<LIMITS['wall_seconds'],'Seven-day total wall bound')
            for key,case in list(active.items()):
                code=case['child'].poll()
                if code is None:
                    need(time.monotonic()-case['started']<LIMITS['fit_timeout_seconds'],'Twelve-hour per-fit wall cap')
                    continue
                code=case['child'].wait();receipt=dict(exit_code=code,true_Popen_wait=True,process=case['identity'],elapsed_seconds=time.monotonic()-case['started'])
                write(ROOT/f'workers/{key}_EXIT.json',receipt)
                del active[key]
                need(code==0 and read(ROOT/f'fits/{key}/COMPLETED.json')['passed'],'Formal worker actual complete/exit')
                done.append(key)
            guard();memory,clients=devices()
            owned={g:{a['child'].pid for a in active.values() if a['GPU']==g} for g in GPUS}
            need(all(clients[g]<=owned[g] for g in GPUS),'No foreign GPU compute clients')
            rss=0
            for a in active.values():
                path=Path(f"/proc/{a['child'].pid}/status")
                try:status_lines=path.read_text().splitlines()
                except FileNotFoundError:continue
                for line in status_lines:
                        if line.startswith('VmRSS:'):rss+=int(line.split()[1])*1024
            need(rss<=LIMITS['aggregate_RSS_bytes'],'Aggregate worker RSS256GiB')
            occupied={a['slot'] for a in active.values()}
            for job in list(pending):
                if len(active)>=8:break
                if job['stage']=='W_PERSONAL' and f"W_INITIAL_seed{job['seed']}" not in done:continue
                slot=next(s for s in range(8) if s not in occupied);cap=CUDA_CAP[job['stage']]
                choices=[]
                for gpu in GPUS:
                    peers=[a for a in active.values() if a['GPU']==gpu]
                    reserved=sum(CUDA_CAP[a['job']['stage']] for a in peers)
                    if len(peers)<4 and reserved+cap+4*GIB<=memory[gpu][1] and memory[gpu][1]-memory[gpu][0]>=cap+4*GIB:
                        choices.append((reserved,gpu))
                if not choices:continue
                gpu=min(choices)[1];key=job['key']
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')
                with (ROOT/f'workers/{key}.log').open('x') as log:
                    child=subprocess.Popen([str(PYTHON),'-B',str(Path(__file__).resolve()),'fit','--key',key,'--slot',str(slot)],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                me=identity(child.pid);write(ROOT/f'workers/{key}_PROCESS.json',dict(process=me,job=job,slot=slot,GPU=gpu))
                active[key]=dict(child=child,identity=me,job=job,slot=slot,GPU=gpu,started=time.monotonic());occupied.add(slot);pending.remove(job)
            update(ROOT/'QUEUE_STATUS.json',dict(completed=len(done),pending=len(pending),active=[dict(key=k,process=a['identity'],GPU=a['GPU'],slot=a['slot']) for k,a in active.items()],elapsed_seconds=time.monotonic()-start))
            if pending and not active:raise RuntimeError('No job is admissible under actual resource/dependency bounds')
            if active:time.sleep(5)
        need(len(done)==297,'All fixed expert fits completed')
        write(ROOT/'EXPERTS_COMPLETED.json',dict(passed=True,jobs=done,new_updates=16936359,elapsed_seconds=time.monotonic()-start))
        # One evaluation worker owns all once-only predictions and eighteen gates.
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPUS[0],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')
        with (ROOT/'EVALUATE.log').open('x') as log:
            child=subprocess.Popen([str(PYTHON),'-B',str(Path(__file__).resolve()),'evaluate'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            write(ROOT/'EVALUATE_PROCESS.json',identity(child.pid))
            try:code=child.wait(timeout=LIMITS['evaluation_timeout_seconds'])
            except subprocess.TimeoutExpired:
                child.terminate();code=child.wait(timeout=30)
        write(ROOT/'EVALUATE_EXIT.json',dict(exit_code=code,true_Popen_wait=True))
        need(code==0 and read(ROOT/'COMPLETED.json')['passed'],'All18 gates/90rules completed')
    except BaseException as exc:
        error=repr(exc)
        write(ROOT/'SUPERVISOR_FAILURE.json',dict(error=error,traceback=traceback.format_exc(),process=identity(),completed=done))
        for key,a in active.items():
            a['child'].terminate()
        for key,a in active.items():
            try:code=a['child'].wait(timeout=30)
            except subprocess.TimeoutExpired:a['child'].kill();code=a['child'].wait()
            write(ROOT/f'workers/{key}_EXIT.json',dict(exit_code=code,true_Popen_wait=True,process=a['identity'],cancelled_due_to_peer_engineering_failure=True,max_uncommitted_completed_updates=2048))
    write(ROOT/'EXIT.json',dict(exit_code=0 if error is None else 1,true_supervisor_completion=True,process=identity(),elapsed_seconds=time.monotonic()-start,error=error))
    return 0 if error is None else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','engineering','supervise','fit','evaluate'])
    parser.add_argument('--key');parser.add_argument('--slot',type=int,default=0);parser.add_argument('--resume',action='store_true');parser.add_argument('--attempt',type=int,default=1);args=parser.parse_args()
    if args.action=='fit':
        p=frozen();job=next(j for j in p['jobs'] if j['key']==args.key)
        check_resume_policy(job['stage'],args.resume)
        need((args.resume and args.attempt>=2) or (not args.resume and args.attempt==1),'Explicit new attempt identity for manual exact resume')
        stem=args.key+(f'_attempt{args.attempt}' if args.attempt>1 else '')
        if args.resume:need((ROOT/f'fits/{args.key}/CURRENT.pt').exists() and not (ROOT/f'fits/{args.key}/COMPLETED.json').exists(),'Only unfinished saved boundary may resume')
        registration=ROOT/f'workers/{stem}_PROCESS.json'
        deadline=time.monotonic()+10
        while True:
            try:registered=read(registration);break
            except (FileNotFoundError,json.JSONDecodeError):
                need(time.monotonic()<deadline,'Supervisor registration must complete before numeric imports');time.sleep(.05)
        me=identity()
        need(all(me[k]==registered['process'][k] for k in ['pid','uid','startticks']),'Actual registered worker identity')
        need(me['GPU']==registered['GPU'] and args.slot==registered['slot'],'Actual child GPU/slot before numeric imports')
        os.sched_setaffinity(0,p['cpu_pool'][args.slot*4:args.slot*4+4])
        write(ROOT/f'workers/{stem}_STARTED_BEFORE_IMPORT.json',dict(process=identity(),key=args.key,attempt=args.attempt,numeric_imports_started=False))
        core=import_core(args.slot)
        write(ROOT/f'workers/{stem}_STARTED.json',dict(process=identity(),key=args.key,attempt=args.attempt,numeric_imports_started=True))
        return core.fit(job,args.resume)
    if args.action=='evaluate':
        import_core();import pub_01_s03_ss07_source_held_evaluate as ev;return ev.run()
    return globals()[args.action]()


if __name__=='__main__':
    try:result=main()
    except BaseException as exc:
        if ROOT.exists():
            path=ROOT/f'FAILURE_{os.getpid()}.json'
            if not path.exists():write(path,dict(error=repr(exc),traceback=traceback.format_exc(),process=identity()))
        raise
    sys.exit(result if isinstance(result,int) else 0)
