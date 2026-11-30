"""D32: bounded TRAIN-only static objective/gradient/weight diagnosis.

No expert construction/call, optimizer, VAL arrays, candidate grid or new cache.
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
ROOT=BASE/'s03_reliability_gradient_diagnostic_20261130'
OLD=BASE/'s03_reliability_fusion_20261130'
CORE=BASE/'s03_reliability_gradient_core_20261130.py'
PYTHON=Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
SEEDS=[1024,2026,31415]
LIMITS=dict(RSS_bytes=4*1024**3,wall_seconds=300,root_bytes=128*1024**2,
            SATA_reserve_bytes=64*1024**3,new_cache_bytes=0)


def need(ok,reason):
    if not ok:raise RuntimeError(reason)


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def stamp(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)


def write(p,value):
    p=Path(p);need(p.is_relative_to(ROOT),'Only new D32 output writable')
    with p.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def identity(pid=None):
    pid=pid or os.getpid();s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,uid=Path(f'/proc/{pid}').stat().st_uid,startticks=int(s[19]),affinity=sorted(os.sched_getaffinity(pid)))


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def configure(cpus):
    os.sched_setaffinity(0,cpus)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
                      MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')


def guard():
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=LIMITS['RSS_bytes'],'4GiB RSS')
    need(sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())<=LIMITS['root_bytes'],'128MiB output')
    need(shutil.disk_usage(ROOT).free>=LIMITS['SATA_reserve_bytes'],'64GiB reserve')


def csv_write(name,rows,fields=None):
    fields=fields or list(rows[0])
    with (ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)


def prepare():
    need(not ROOT.exists(),'Do not overwrite/reprepare D32')
    previous=read(OLD/'PROTOCOL_V01.json');completed=read(OLD/'COMPLETED.json');exit=read(OLD/'EXIT.json')
    need(completed['passed'] and exit['exit_code']==0 and exit['true_Popen_wait'],'Completed immutable D31')
    assets={str(p):sha(p) for p in [Path(__file__).resolve(),CORE,OLD/'PROTOCOL_V01.json',OLD/'COMPLETED.json',OLD/'EXIT.json',
        BASE/'s03_reliability_core_20261130.py',BASE/'s03_personal_transformer_control_20261118/input/pub_01_s03_ss07_personal_transformer_core.py']}
    records={};states=[];input_stamps={}
    for seed in SEEDS:
        source=OLD/f'CACHE_seed{seed}.json';assets[str(source)]=sha(source);records[str(seed)]=read(source)
        need([m['record'] for m in records[str(seed)]]==[r['record'] for r in previous['rows']],'Exact original305 TRAIN order')
        for meta in records[str(seed)]:
            need(meta['row']['phase']=='train','TRAIN cache only')
            for key in ['waves','valid']:
                path=meta[key+'_path'];need(sha(path)==meta[key+'_sha256'],'Existing TRAIN cache binding')
                assets[path]=meta[key+'_sha256'];input_stamps[path]=stamp(path)
        stats=OLD/f'TRAIN_STATS_seed{seed}.json';assets[str(stats)]=sha(stats)
        for arm in ['K','I','H']:
            folder=OLD/f'fits/seed{seed}/{arm}';gate=folder/'FINAL_GATE.json';receipt=read(folder/'COMPLETED.json')
            need(sha(gate)==receipt['final_gate_sha256'] and receipt['selected_epoch']==4,'Fixed final parameters, no new selection')
            assets[str(gate)]=receipt['final_gate_sha256'];assets[str(folder/'COMPLETED.json')]=sha(folder/'COMPLETED.json')
            for endpoint in ['initial','final']:
                states.append(dict(seed=seed,arm=arm,state=endpoint,parameter_count=1 if arm=='K' else 5,
                                   final_parameters_path=str(gate),final_parameters_sha256=receipt['final_gate_sha256']))
    geometry=[];totals={}
    for frame in [512,3840]:
        for row in previous['rows']:
            n=row['common_samples'];stop=((n-192)//96)*96+191
            for start in range(0,n-frame+1,frame):
                valid=max(0,min(start+frame,stop)-max(1,start))
                geometry.append(dict(frame=frame,subject=row['subject'],record=row['record'],start=start,
                    stop=start+frame,nominal_points=frame,valid_points=valid,geometry_defined=valid>=2))
        rows=[r for r in geometry if r['frame']==frame]
        totals[str(frame)]=dict(windows=len(rows),nominal_points=len(rows)*frame,valid_points=sum(r['valid_points'] for r in rows),
            geometry_NA=sum(not r['geometry_defined'] for r in rows),raw_tail_points=sum(r['common_samples'] for r in previous['rows'])-len(rows)*frame)
    need(totals['512']['windows']==33531 and totals['512']['valid_points']==17167325 and totals['3840']['windows']==4334,'Independent complete-window geometry')
    cpus=sorted(os.sched_getaffinity(0))[:4];need(len(cpus)==4,'Four cores');configure(cpus)
    start,cpu=time.monotonic(),time.process_time();c=module('d32_prepare_core',CORE);synthetic=c.synthetic()
    synthetic.update(elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
                     process=identity(),source_sha256=sha(CORE))
    ROOT.mkdir(mode=0o700)
    csv_write('BLOCK_GEOMETRY.csv',geometry)
    p=dict(task='PUB-01-S03_SS07',run='D32',patient_data='FORBIDDEN',source_path=str(Path(__file__).resolve()),
        source_sha256=sha(__file__),core_path=str(CORE),core_sha256=sha(CORE),assets=assets,input_stamps=input_stamps,
        records=records,states=states,geometry=totals,block_geometry_sha256=sha(ROOT/'BLOCK_GEOMETRY.csv'),
        cpu_affinity=cpus,limits=LIMITS,new_cache_bytes=0,real_expert_NN_calls=0,optimizer_updates=0,VAL_array_reads=0,
        methods=['BATCH_STEP512','BATCH_WINDOW512','PERSON_WINDOW512','PERSON_BLOCK3840_CLAMP','PERSON_BLOCK3840_PHYSICAL_DEFINED'],
        MSE='batch total valid points for original512; person methods equal window/blocks within each person then49 mean',
        correlation='clamp sqrt(sumcenterX2*sumcenterY2) at1e-5; separate physical domain B>0,C>0 at3840',
        degeneracy='geometry valid<2: NA across all states; physical zero variance: undefined-domain count, retain clamp and MSE; if any person has no physical domain macro physical r/grad NA; physical P uses its named per-state domain, MSE retains common geometry; publish all18 intersection and per-state differences, never compare differing domains as uniform support',
        gradients='analytic raw MSE and1-r; .8/.2 weighted; cosine NA at zero norm; Adam .01theta term separate, no optimizer replay',
        vectors='SERVER_GRADIENTS.json and SERVER_PERSON_GRADIENTS.json stay2203, WD vectors reveal learned parameters; local norms/angles only',
        synthetic_tolerance=dict(autograd=1e-10,central_difference=1e-7),comparison_tolerance=1e-10)
    write(ROOT/'PROTOCOL_V01.json',p);write(ROOT/'SYNTHETIC_V01.json',synthetic)
    write(ROOT/'FROZEN.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),source_sha256=sha(__file__),
          core_sha256=sha(CORE),synthetic_sha256=sha(ROOT/'SYNTHETIC_V01.json'),real_array_decodes=0,real_expert_NN_calls=0,optimizer_updates=0))
    print(json.dumps(dict(root=str(ROOT),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),geometry=totals,synthetic=synthetic)),flush=True)


def frozen():
    p=read(ROOT/'PROTOCOL_V01.json');f=read(ROOT/'FROZEN.json')
    need(sha(ROOT/'PROTOCOL_V01.json')==f['protocol_sha256'],'Frozen protocol')
    need(sha(__file__)==p['source_sha256']==f['source_sha256'] and sha(CORE)==p['core_sha256']==f['core_sha256'],'Frozen sources')
    return p


def supervise():
    p=frozen();need(not (ROOT/'STARTED.json').exists(),'No duplicate/retry')
    configure(p['cpu_affinity']);write(ROOT/'SUPERVISOR_STARTED.json',dict(process=identity(),source_sha256=sha(__file__)))
    start=time.monotonic()
    with (ROOT/'RUN.log').open('x') as log:
        child=subprocess.Popen([str(PYTHON),'-B',str(Path(__file__).resolve()),'run'],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ))
        write(ROOT/'CHILD_PROCESS.json',identity(child.pid))
        try:code=child.wait(timeout=330)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:code=child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
    write(ROOT/'EXIT.json',dict(exit_code=code,true_Popen_wait=True,child=read(ROOT/'CHILD_PROCESS.json'),elapsed_seconds=time.monotonic()-start))
    return code


def run():
    p=frozen();need(sorted(os.sched_getaffinity(0))==p['cpu_affinity'] and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only, affinity before numeric imports')
    start,cpu=time.monotonic(),time.process_time()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('D32 300s')));signal.alarm(300)
    write(ROOT/'STARTED.json',dict(process=identity(),source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),numeric_imports_started=False))
    import numpy as np
    c=module('d32_run_core',CORE)
    for path,digest in p['assets'].items():need(sha(path)==digest,'Bound TRAIN input/source/stat/final parameter unchanged')
    with (ROOT/'BLOCK_GEOMETRY.csv').open() as f:geometry=list(csv.DictReader(f))
    labels={frame:np.asarray([r['subject'] for r in geometry if int(r['frame'])==frame]) for frame in [512,3840]}
    points={frame:np.asarray([int(r['valid_points']) for r in geometry if int(r['frame'])==frame]) for frame in [512,3840]}
    people_weights=[]
    for frame in [512,3840]:
        ids=labels[frame];counts=points[frame];subjects=sorted(set(ids));a_m={s:0. for s in subjects};a_r=dict(a_m);b_m=dict(a_m);b_r=dict(a_m)
        if frame==512:
            batches=math.ceil(len(ids)/64)
            for first in range(0,len(ids),64):
                last=min(first+64,len(ids));local_ids=ids[first:last];local_points=counts[first:last]
                for subject in subjects:
                    hit=local_ids==subject
                    a_m[subject]+=float(local_points[hit].sum()/local_points.sum())/batches
                    a_r[subject]+=float(hit.sum()/(last-first))/batches
                    b_m[subject]+=(last-first)/len(ids)*float(local_points[hit].sum()/local_points.sum())
                    b_r[subject]+=float(hit.sum())/len(ids)
        for subject in subjects:
            hit=ids==subject
            people_weights.append(dict(frame=frame,subject=subject,records=sum(m['subject']==subject for m in p['records']['1024']),
                windows=int(hit.sum()),valid_points=int(counts[hit].sum()),window_fraction=float(hit.mean()),
                valid_point_fraction=float(counts[hit].sum()/counts.sum()),person_macro=1/49,
                window_to_macro_ratio=float(hit.mean()*49),
                batch_step_MSE_coefficient=a_m[subject] if frame==512 else None,
                batch_step_Pearson_coefficient=a_r[subject] if frame==512 else None,
                batch_window_MSE_coefficient=b_m[subject] if frame==512 else None,
                batch_window_Pearson_coefficient=b_r[subject] if frame==512 else None))
    csv_write('PERSON_WEIGHTS.csv',people_weights)
    matrix=[];person_matrix=[];domain=[];degenerate=[];vectors=[];person_vectors=[];processed=0
    common_physical={frame:np.ones(len(labels[frame]),bool) for frame in [512,3840]}
    for seed in SEEDS:
        stats=read(OLD/f'TRAIN_STATS_seed{seed}.json')
        final={arm:np.asarray(read(OLD/f'fits/seed{seed}/{arm}/FINAL_GATE.json')['parameters'],np.float64) for arm in ['K','I','H']}
        parts={(arm,state,frame):[] for arm in ['K','I','H'] for state in ['initial','final'] for frame in [512,3840]}
        for meta in p['records'][str(seed)]:
            waves=np.load(meta['waves_path'],mmap_mode='r',allow_pickle=False);keep=np.load(meta['valid_path'],allow_pickle=False)
            n=meta['row']['common_samples'];stop=((n-192)//96)*96+191
            need(waves.shape==(n,4) and np.array_equal(keep,(np.arange(n)>=1)&(np.arange(n)<stop)),'Exact original cache shape/Hann support')
            ii,hh,iv,hv=c.production.features(waves,keep)
            ff={'I':c.production.standardize(ii,iv,stats['I']),'H':c.production.standardize(hh,hv,stats['H'])}
            for arm in ['K','I','H']:
                feature=ff['I' if arm=='K' else arm]
                for state in ['initial','final']:
                    parameters=np.zeros(1 if arm=='K' else 5) if state=='initial' else final[arm]
                    for frame in [512,3840]:
                        s=c.sufficient(waves,keep,feature,parameters,frame);parts[arm,state,frame].append(s)
                        marked=(~s['geometry'])|s['target_constant']|s['prediction_constant']|s['clamp_active']
                        for j in np.flatnonzero(marked):
                            degenerate.append(dict(seed=seed,arm=arm,state=state,frame=frame,subject=meta['subject'],record=meta['record'],
                                start=int(j*frame),valid_points=int(s['count'][j]),geometry_NA=not bool(s['geometry'][j]),
                                target_constant=bool(s['target_constant'][j]),prediction_constant=bool(s['prediction_constant'][j]),clamp_active=bool(s['clamp_active'][j])))
            processed+=1
            if processed%50==0:guard();print(json.dumps(dict(TRAIN_cache_records=processed)),flush=True)
        for arm in ['K','I','H']:
            for state in ['initial','final']:
                parameters=np.zeros(1 if arm=='K' else 5) if state=='initial' else final[arm]
                for frame in [512,3840]:
                    chunks=parts[arm,state,frame];s={k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
                    need(np.array_equal(s['count'],points[frame]),'Actual complete-window valid count equals frozen geometry')
                    common_physical[frame]&=s['physical']
                    domain.append(dict(seed=seed,arm=arm,state=state,frame=frame,windows=len(s['count']),
                        geometry_NA=int((~s['geometry']).sum()),physical_NA=int((~s['physical']).sum()),
                        target_constant=int(s['target_constant'].sum()),prediction_constant=int(s['prediction_constant'].sum()),clamp_active=int(s['clamp_active'].sum())))
                    methods=[]
                    if frame==512:
                        methods.extend([('BATCH_STEP512',c.combine_batches(s,False),None),('BATCH_WINDOW512',c.combine_batches(s,True),None)])
                    for physical in ([False] if frame==512 else [False,True]):
                        persons,vector=c.person_summaries(s,labels[frame],physical)
                        method='PERSON_WINDOW512' if frame==512 else ('PERSON_BLOCK3840_PHYSICAL_DEFINED' if physical else 'PERSON_BLOCK3840_CLAMP')
                        methods.append((method,vector,persons))
                        for row in persons:
                            prefix=dict(seed=seed,arm=arm,state=state,method=method,subject=row['subject'],windows=row['windows'],defined_correlation_windows=row['defined_correlation_windows'],valid_points=row['valid_points'])
                            if row['P'] is None:
                                person_matrix.append(dict(**prefix,MSE=row['MSE'],one_minus_r=None,r=None,gradient_MSE_norm=float(np.linalg.norm(row['gM'])),gradient_Pearson_loss_norm=None))
                            else:
                                item=np.concatenate(([row['MSE'],row['P']],row['gM'],row['gP']));desc,full=c.describe(item,parameters)
                                person_matrix.append(dict(**prefix,MSE=desc['MSE'],one_minus_r=desc['one_minus_r'],r=desc['r'],gradient_MSE_norm=desc['gradient_MSE_norm'],gradient_Pearson_loss_norm=desc['gradient_Pearson_loss_norm']))
                                person_vectors.append(dict(**prefix,**full))
                    for method,vector,persons in methods:
                        prefix=dict(seed=seed,arm=arm,state=state,method=method)
                        if vector is None:
                            # Same geometry, explicitly undefined full49 physical objective.
                            template,_=c.describe(np.zeros(2+2*len(parameters)),parameters)
                            desc={k:None for k in template};desc['MSE']=float(np.mean([x['MSE'] for x in persons]));desc['parameter_count']=len(parameters)
                            full=dict(physical_macro='NA: at least one person has no defined physical correlation window')
                        else:desc,full=c.describe(vector,parameters)
                        matrix.append(dict(**prefix,**desc));vectors.append(dict(**prefix,**full))
        guard()
    need(processed==915 and len(matrix)==90 and len(person_matrix)==2646,'Complete18 states x5 objectives and fixed49 person summaries')
    # Same initial physical prediction, distinct derivative parameterization.
    for seed in SEEDS:
        for method in p['methods']:
            rows=[r for r in matrix if r['seed']==seed and r['state']=='initial' and r['method']==method]
            for metric in ['MSE','r']:
                vals=[r[metric] for r in rows]
                need(all(v is None for v in vals) or max(vals)-min(vals)<=1e-10,'Initial K/I/H identical predictions/objective')
    undefined={}
    for row in degenerate:
        if row['geometry_NA'] or row['target_constant'] or row['prediction_constant']:
            key=(row['frame'],row['subject'],row['record'],row['start'])
            undefined.setdefault(key,[]).append(f"{row['seed']}_{row['arm']}_{row['state']}")
    common_rows=[];cursor={512:0,3840:0}
    for row in geometry:
        frame=int(row['frame']);key=(frame,row['subject'],row['record'],int(row['start']))
        common_rows.append(dict(**row,all18_physical_defined=bool(common_physical[frame][cursor[frame]]),
                                undefined_states=';'.join(undefined.get(key,[]))))
        cursor[frame]+=1
    for row in domain:
        frame=row['frame'];row['all18_common_physical_windows']=int(common_physical[frame].sum())
        row['defined_outside_all18_intersection']=row['windows']-row['physical_NA']-row['all18_common_physical_windows']
    csv_write('PHYSICAL_COMMON_SUPPORT.csv',common_rows)
    csv_write('OBJECTIVE_GRADIENTS.csv',matrix);csv_write('PERSON_DIAGNOSTICS.csv',person_matrix);csv_write('STATE_DOMAIN_COUNTS.csv',domain)
    csv_write('DEGENERATE_WINDOWS.csv',degenerate,fields=['seed','arm','state','frame','subject','record','start','valid_points','geometry_NA','target_constant','prediction_constant','clamp_active'])
    write(ROOT/'SERVER_GRADIENTS.json',dict(server_only=True,reason='WD term encodes deployable final parameters',states=vectors))
    write(ROOT/'SERVER_PERSON_GRADIENTS.json',dict(server_only=True,states=person_vectors))
    guard()
    for path,info in p['input_stamps'].items():need(stamp(path)==info,'End immutable cache stamps')
    write(ROOT/'COMPLETED.json',dict(passed=True,process=identity(),source_sha256=sha(__file__),core_sha256=sha(CORE),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),
        fixed_parameter_states=18,objective_rows=len(matrix),person_rows=len(person_matrix),cache_records=processed,geometry=p['geometry'],
        state_window_evaluations=18*(33531+4334),domain_counts=domain,degenerate_rows=len(degenerate),
        all18_common_physical_windows={str(frame):int(mask.sum()) for frame,mask in common_physical.items()},
        CPU_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        root_bytes_before_receipt=sum(q.stat().st_size for q in ROOT.rglob('*') if q.is_file()),
        full_vectors_server_only={n:dict(bytes=(ROOT/n).stat().st_size,sha256=sha(ROOT/n)) for n in ['SERVER_GRADIENTS.json','SERVER_PERSON_GRADIENTS.json']},
        new_cache_bytes=0,expert_NN_calls=0,optimizer_updates=0,VAL_array_reads=0,new_selection=False))
    signal.alarm(0)


if __name__=='__main__':
    need(len(sys.argv)==2 and sys.argv[1] in ['prepare','supervise','run'],'Explicit D32 action')
    try:result=globals()[sys.argv[1]]()
    except BaseException as error:
        if sys.argv[1]=='run' and ROOT.exists() and not (ROOT/'FAILURE.json').exists():
            write(ROOT/'FAILURE.json',dict(type=type(error).__name__,message=str(error),process=identity()))
        raise
    sys.exit(result or 0)
