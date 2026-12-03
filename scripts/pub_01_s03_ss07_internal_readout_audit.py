"""D38 independent saved-evidence audit and four predeclared representation spots.

No D38 scientific module is imported, no ridge is solved, no optimizer is used.
Original immutable model classes are used only for the four bounded EEG spots.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback

BASE = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT = BASE / 's03_internal_representation_readout_20261203'
OUT = ROOT / 'coordinator_audit_v01'
CORE = BASE / 's03_internal_readout_audit_core_20261203.py'
PYTHON = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python')
SEEDS = (1024, 2026, 31415)
ROLES = {'P': list(range(96, 98)), 'T': list(range(64)),
         'W': list(range(64, 96)), 'TW': list(range(96))}
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1., 10., 100.)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def who(pid=None):
    pid = os.getpid() if pid is None else pid
    p = Path('/proc') / str(pid)
    return dict(PID=pid, UID=p.stat().st_uid,
                startticks=int((p / 'stat').read_text().rsplit(')', 1)[1].split()[19]))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def rows(name):
    with (ROOT / (name + '.csv')).open(newline='') as stream:
        yield from csv.DictReader(stream)


def prepare():
    OUT.mkdir(exist_ok=False)
    plan = read(ROOT / 'COORDINATOR_AUDIT_PLAN_V01.json')
    protocol = read(ROOT / 'PROTOCOL_V01.json')
    write(OUT / 'FROZEN.json', dict(
        protocol_sha256=sha(ROOT / 'PROTOCOL_V01.json'),
        source_sha256=sha(__file__), core_sha256=sha(CORE),
        plan_sha256=sha(ROOT / 'COORDINATOR_AUDIT_PLAN_V01.json'),
        GPU=protocol['GPU'], CPUs=list(range(4)), RSS_cap=4 * 1024**3,
        CUDA_cap=4 * 1024**3, wall_cap=600,
        NN_atol=1e-12, NN_rtol=1e-12,
        scalar_atol=plan['scalar_atol'], scalar_rtol=plan['scalar_rtol'],
        normal_equation_atol=1e-7, model_refits=0, optimizer_updates=0,
        fixed_NN_geometry=plan['selections'], expected_T_calls=6,
        expected_T_windows=384, expected_W_calls=4, expected_W_samples=16880))
    print(json.dumps(dict(prepared=True, real_arrays=0, NN=0, fits=0)))


def frozen():
    f = read(OUT / 'FROZEN.json')
    for path, digest in [(ROOT / 'PROTOCOL_V01.json', f['protocol_sha256']),
                         (Path(__file__), f['source_sha256']), (CORE, f['core_sha256']),
                         (ROOT / 'COORDINATOR_AUDIT_PLAN_V01.json', f['plan_sha256'])]:
        if sha(path) != digest:
            raise RuntimeError('Frozen independent audit identity: ' + str(path))
    return f


def launch():
    f = frozen()
    if not read(ROOT / 'COMPLETED.json')['passed']:
        raise RuntimeError('Scientific completion required')
    done = read(ROOT / 'EXIT.json')
    if done['exit_code'] != 0 or not done['true_Popen_wait']:
        raise RuntimeError('Scientific true exit required')
    if (OUT / 'PROCESS.json').exists():
        raise RuntimeError('One audit launch only')
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader'], text=True, timeout=10)
    if any(s.split(',')[0].strip() == f['GPU'] for s in active.splitlines()):
        raise RuntimeError('Requested audit GPU busy')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=f['GPU'], OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    with (OUT / 'supervisor.log').open('xb') as log:
        proc = subprocess.Popen([str(PYTHON), str(Path(__file__)), 'supervise'],
                                env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    identity = who(proc.pid); write(OUT / 'PROCESS.json', identity); print(json.dumps(identity))


def supervise():
    f = frozen(); begin = time.monotonic()
    with (OUT / 'worker.log').open('xb') as log:
        proc = subprocess.Popen([str(PYTHON), str(Path(__file__)), 'run'],
                                stdout=log, stderr=subprocess.STDOUT)
    identity = who(proc.pid); write(OUT / 'WORKER_PROCESS.json', identity)
    def stop(signum, frame):
        raise RuntimeError('Audit supervisor signal ' + str(signum))
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        while proc.poll() is None:
            try:
                status = (Path('/proc') / str(proc.pid) / 'status').read_text()
                rss = int(next(s.split()[1] for s in status.splitlines() if s.startswith('VmRSS:'))) * 1024
            except (FileNotFoundError, StopIteration):
                proc.poll(); continue
            if rss > f['RSS_cap'] or time.monotonic() - begin > f['wall_cap']:
                raise RuntimeError('Audit RSS/wall limit')
            time.sleep(.5)
        code = proc.wait()
        write(OUT / 'EXIT.json', dict(**identity, exit_code=code, true_Popen_wait=True,
                                    wall_seconds=time.monotonic()-begin))
        if code != 0 or not read(OUT / 'COMPLETED.json')['passed']:
            raise RuntimeError('Audit worker failed')
        write(OUT / 'SUPERVISOR_EXIT.json', dict(exit_code=0, passed=True))
    except BaseException:
        error = traceback.format_exc()
        if proc.poll() is None:
            proc.terminate()
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill(); code = proc.wait()
        if not (OUT / 'EXIT.json').exists():
            write(OUT / 'EXIT.json', dict(**identity, exit_code=code, true_Popen_wait=True,
                                        wall_seconds=time.monotonic()-begin))
        write(OUT / 'FAILURE.json', dict(error=error, worker_exit=code))
        raise


def run():
    f = frozen(); os.sched_setaffinity(0, f['CPUs']); identity = who()
    until = time.monotonic() + 15
    while not (OUT / 'WORKER_PROCESS.json').exists():
        if time.monotonic() > until:
            raise RuntimeError('Audit worker not registered')
        time.sleep(.05)
    if identity != read(OUT / 'WORKER_PROCESS.json'):
        raise RuntimeError('Exact audit process identity')
    write(OUT / 'STARTED.json', dict(**identity, CPUs=sorted(os.sched_getaffinity(0)),
                                   GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                   protocol_sha256=f['protocol_sha256']))
    import numpy as np
    started, cpu = time.monotonic(), time.process_time()
    ac = module('independent_d38_moments', CORE)
    checks = 0; maximum = 0.; nnmax = 0.; counters = defaultdict(int)
    def check(ok, label):
        nonlocal checks
        checks += 1
        if not ok:
            raise AssertionError(label)
    def close(a, b, label, atol=None, rtol=None):
        nonlocal maximum, nnmax
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label+' shape/finite')
        error = float(np.max(np.abs(a-b))) if a.size else 0.
        maximum = max(maximum, error)
        aa = f['scalar_atol'] if atol is None else atol
        rr = f['scalar_rtol'] if rtol is None else rtol
        check(bool(np.all(np.abs(a-b) <= aa+rr*np.abs(b))), label)
        return error
    def loadz(meta):
        path = Path(meta['path'])
        check(path.stat().st_size == meta['bytes'] and sha(path) == meta['sha256'], 'Saved NPZ bytes')
        with np.load(path, allow_pickle=False) as z:
            result = {k:z[k].copy() for k in z.files}
        check(all(np.isfinite(v).all() for v in result.values()), 'All NPZ finite')
        return result
    def score(pred, y):
        pred = np.asarray(pred, np.float64)
        if pred.ndim == 1:
            pred = pred[:, None]
        y = np.asarray(y, np.float64)
        check(len(y) == 3840 and pred.shape[0] == 3840 and np.isfinite(pred).all() and np.isfinite(y).all(), 'Complete finite score')
        pp, yy = pred-pred.mean(0), y-y.mean()
        den = np.sqrt(np.sum(pp*pp, axis=0)*np.dot(yy, yy))
        r = np.zeros(pred.shape[1]); valid = (np.ptp(pred,axis=0)>0)&(np.ptp(y)>0)&(den>0)
        r[valid] = np.sum(pp[:,valid]*yy[:,None],axis=0)/den[valid]
        return r, np.mean((pred-y[:,None])**2, axis=0)
    p = read(ROOT / 'PROTOCOL_V01.json'); done = read(ROOT / 'COMPLETED.json')
    check(done['protocol_sha256'] == f['protocol_sha256'] and done['passed'], 'Completed frozen protocol')
    for name, value in p['expected_inference'].items():
        if name != 'target_reads':
            check(done['counts'][name] == value, 'Actual once-only inference budget '+name)
    for name in ['inner_candidate_scalar_predictions','outer_correction_scalar_predictions']:
        check(done['counts'][name] == p['expected_readouts'][name], 'Actual readout projection budget '+name)
    check(done['optimizer_updates']==0 and done['old_VAL_test_IS_external_reads']==0,
          'No optimizer or forbidden phase')
    for row in rows('SCALAR_BRIDGE'):
        check(row['mask_equal']=='True' and all(math.isfinite(float(row[k])) and
              float(row[k])>=0 for k in ['T_max_abs','W_max_abs','C_max_abs']),
              'Finite original scalar bridge receipt')
    for path, digest in p['sources'].items():
        check(sha(path) == digest, 'Actual frozen source '+path)
    for path, old in p['assets'].items():
        st = Path(path).stat()
        check(dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)==old, 'Original input stamp')
    records = {r['rid']:r for r in p['records']}
    segments = {(r['rid'],s['index']):(r,s) for r in p['records'] for s in r['segments']}
    check(len(records)==85 and len(segments)==1153 and tuple(p['seeds'])==SEEDS, 'Frozen all cohort')
    original = {}
    for rid, record in records.items():
        wave, mask = record['HELD']['waves'], record['HELD']['valid']
        for meta in [wave,mask]:
            check(sha(meta['path'])==meta['sha256'] and Path(meta['path']).stat().st_size==meta['bytes'], 'Original cache identity')
        x=np.load(wave['path'], mmap_mode='r', allow_pickle=False)
        keep=np.load(mask['path'], mmap_mode='r', allow_pickle=False)
        check(x.shape==(record['n'],7) and x.dtype==np.float64 and keep.shape==(record['n'],) and keep.dtype==np.bool_, 'Cache original schema')
        original[rid]=(x,keep)
    mm = read(ROOT / 'RECORD_MOMENTS_MANIFEST.json')['records']; moments={}
    check(len(mm)==255, '255 moments')
    for meta in mm:
        r=records[meta['rid']]; j=SEEDS.index(meta['seed']); z=loadz(meta)
        check(z['gram'].shape==(98,98) and np.all(np.triu(z['gram'],1)==0), 'Explicit lower Gram')
        key=(meta['seed'],meta['rid']); check(key not in moments, 'Unique moment identity')
        wave,keep=original[meta['rid']]
        yy=np.concatenate([wave[s['start']:s['stop'],6]-(wave[s['start']:s['stop'],j]+wave[s['start']:s['stop'],j+3])*.5 for s in r['segments']])
        xx=np.concatenate([wave[s['start']:s['stop']][:,[j,j+3]] for s in r['segments']])
        check(int(z['n'])==len(yy)==meta['points'], 'Moment same support')
        close(z['sx'][96:],xx.sum(0),'Original two-output sums')
        close(np.tril(z['gram'][96:,96:]),np.tril(xx.T@xx),'Original two-output Gram')
        close(z['xy'][96:,0],xx.T@yy,'Original two-output residual cross')
        for name,value in [('sy',yy.sum()),('yy',yy@yy),('ymin',yy.min()),('ymax',yy.max())]:
            close(z[name],np.array([value]),'Original residual '+name)
        z.update(subject=r['subject'],triangle='lower');moments[key]=z
    manifests=read(ROOT/'SERVER_ONLY_MODELS.json')['models'];models={};vectors=0
    check(len(manifests)==120,'120 saved decompositions')
    for meta in manifests:
        key=(meta['kind'],meta['seed'],meta['role'],tuple(meta['TRAIN_families']))
        check(key not in models,'Unique model identity')
        expected=[r for r in p['records'] if r['family'] in meta['TRAIN_families']]
        check(len(meta['TRAIN_families'])==(2 if meta['kind']=='inner' else 3), 'Exact nested TRAIN families')
        stats=ac.aggregate([moments[meta['seed'],r['rid']] for r in expected],ROLES[meta['role']]);z=loadz(meta)
        for name in ['xmean','xscale','ymean','yscale','constant_features']:
            close(z[name],np.atleast_1d(stats[name]),'Independent TRAIN '+name)
        check(bool(z['constant_responses'][0])==stats['constant_response'],'Constant response')
        check(stats['person_points']==meta['TRAIN_person_points'] and len(stats['person_points'])==meta['TRAIN_people'] and len(expected)==meta['TRAIN_records'], 'Exact TRAIN weighting/cohort')
        check(int(sum(stats['person_points'].values()))==meta['TRAIN_points'],'TRAIN points')
        if meta['kind']=='inner':
            close(z['alphas'],np.array(ALPHAS),'Unchanged inner grid',atol=0,rtol=0)
        e=ac.equation(stats,z['raw_weights'],z['raw_intercepts'],z['alphas'])
        check(e['normal_equation_max_abs']<=f['normal_equation_atol']*max(1.,e['normalized_rhs_max_abs']),'Independent normal equations')
        check(e['intercept_max_abs']<=f['scalar_atol'],'Independent unpenalized intercept')
        models[key]=(meta,z,stats);vectors+=len(z['alphas'])
    check(vectors==696,'All 696 coefficient vectors')
    inner=defaultdict(lambda:[0.,0.,0]);seen=set()
    for row in rows('INNER_SEGMENTS'):
        rid,sg,seed=int(row['rid']),int(row['segment']),int(row['seed']);role=row['role'];alpha=float(row['alpha']);outer=row['outer_family']
        r,s=segments[rid,sg];pair=tuple(row['TRAIN_pair'].split('__'))
        check(r['family']==row['validation_family'] and r['family']!=outer and set(pair)==set(p['families'])-{outer,r['family']}, 'All inner isolation')
        check(role in ROLES and seed in SEEDS and alpha in ALPHAS and row['subject']==r['subject'],'Inner identity')
        key=(outer,role,seed,alpha,rid,sg);check(key not in seen,'Unique inner segment');seen.add(key)
        rr,ms=float(row['r']),float(row['MSE']);check(math.isfinite(rr) and abs(rr)<=1.00000000001 and math.isfinite(ms) and ms>=0,'Finite inner metrics')
        v=inner[outer,role,seed,alpha,r['subject']];v[0]+=rr;v[1]+=ms;v[2]+=1
    check(len(seen)==373572 and len(inner)==19008,'Complete inner scalar coverage');del seen
    candidates={}
    for outer in p['families']:
        people=set(r['subject'] for r in p['records'] if r['family']!=outer)
        total=sum(len(r['segments']) for r in p['records'] if r['family']!=outer)
        for role in ROLES:
            for seed in SEEDS:
                for alpha in ALPHAS:
                    items={s:v for (o,ro,se,a,s),v in inner.items() if (o,ro,se,a)==(outer,role,seed,alpha)}
                    check(set(items)==people and sum(v[2] for v in items.values())==total,'Exact inner OOF support')
                    candidates[outer,role,seed,alpha]=(math.fsum(v[0]/v[2] for v in items.values())/len(items),math.fsum(v[1]/v[2] for v in items.values())/len(items))
    for row in rows('INNER_PEOPLE'):
        v=inner[row['outer_family'],row['role'],int(row['seed']),float(row['alpha']),row['subject']]
        check(v[2]==int(row['segments']),'Inner person count');close([float(row['r']),float(row['MSE'])],[v[0]/v[2],v[1]/v[2]],'Inner person aggregation')
    for row in rows('INNER_CANDIDATES'):
        close([float(row['r']),float(row['MSE'])],candidates[row['outer_family'],row['role'],int(row['seed']),float(row['alpha'])],'Inner candidate')
    for row in rows('INNER_SHARED_CANDIDATES'):
        vals=[candidates[row['outer_family'],row['role'],seed,float(row['alpha'])] for seed in SEEDS]
        close([float(row['r']),float(row['MSE'])],np.mean(vals,axis=0),'All shared inner candidates')
    choices=read(ROOT/'INNER_SELECTION_FROZEN.json');check(choices['all_inner_complete'] and not choices['outer_predictions_or_scores_created'],'Pre-outer freeze declaration')
    for outer in p['families']:
        for role in ROLES:
            values=[dict(alpha=a,r=math.fsum(candidates[outer,role,s,a][0] for s in SEEDS)/3,MSE=math.fsum(candidates[outer,role,s,a][1] for s in SEEDS)/3) for a in ALPHAS]
            win=min(values,key=lambda v:(-v['r'],v['MSE'],-v['alpha']))
            saved=choices['choices'][outer][role]
            check(win['alpha']==saved['selected']['alpha'],'Independent complete nested selection')
            for actual,prior in zip(values,saved['candidates']):
                close([actual[k] for k in ['alpha','r','MSE']],[prior[k] for k in ['alpha','r','MSE']],'Saved shared candidates')
            train=tuple(v for v in p['families'] if v!=outer)
            for seed in SEEDS:
                close(models['outer',seed,role,train][1]['alphas'],[win['alpha']],'Selected outer only')
    om=read(ROOT/'OOF_MANIFEST.json');check(sha(om['path'])==om['sha256'],'All OOF bytes')
    cache=np.load(om['path'],mmap_mode='r',allow_pickle=False)
    columns=[f'{role}_{seed}' for role in ROLES for seed in SEEDS]
    check(cache.shape==(4427520,12) and cache.dtype==np.float64 and om['columns']==columns,'OOF all twelve columns')
    outertable={}
    for row in rows('OUTER_SEGMENTS'):
        key=(row['rule'],int(row['rid']),int(row['segment']));check(key not in outertable,'Unique outer table');outertable[key]=row
    people=defaultdict(lambda:[0.,0.,0]);families=defaultdict(lambda:[0.,0.,0]);coverage=set()
    for span in om['segments']:
        rid,sg=span['rid'],span['segment'];r,s=segments[rid,sg];wave,keep=original[rid]
        check(all(span[k]==s[k] for k in ['start','stop','flat_start','flat_stop']) and span['family']==r['family'] and span['subject']==r['subject'],'Original OOF coordinates')
        check((rid,sg) not in coverage and keep[s['start']:s['stop']].all(),'OOF unique legal support');coverage.add((rid,sg))
        a,z=s['start'],s['stop'];base=(wave[a:z,:3]+wave[a:z,3:6])*.5;target=wave[a:z,6]
        values={f'C_{seed}':base[:,j] for j,seed in enumerate(SEEDS)}
        train=tuple(v for v in p['families'] if v!=r['family'])
        for j,seed in enumerate(SEEDS):
            values[f'MEAN_{seed}']=base[:,j]+models['outer',seed,'P',train][2]['ymean']
        cc=cache[s['flat_start']:s['flat_stop']]
        for j,col in enumerate(columns):values[col]=base[:,SEEDS.index(int(col.rsplit('_',1)[1]))]+cc[:,j]
        rr,ms=score(np.column_stack([values[k] for k in p['rules']]),target)
        for j,rule in enumerate(p['rules']):
            row=outertable[rule,rid,sg];close([float(row['r']),float(row['MSE'])],[rr[j],ms[j]],'Independent physical outer score')
            check(int(row['start'])==a and int(row['stop'])==z and row['subject']==r['subject'] and row['outer_family']==r['family'],'Outer scalar identity')
            for group,key in [(people,(rule,r['subject'])),(families,(rule,r['family'],r['subject']))]:
                v=group[key];v[0]+=rr[j];v[1]+=ms[j];v[2]+=1
    check(len(coverage)==1153 and len(outertable)==20754 and len(people)==882,'Complete outer coverage')
    def metric(v):return [v[0]/v[2],v[1]/v[2]]
    for row in rows('OUTER_PEOPLE'):
        v=people[row['rule'],row['subject']];check(v[2]==int(row['segments']),'Outer person segments');close([float(row['r']),float(row['MSE'])],metric(v),'Independent outer person')
    result={}
    for rule in p['rules']:
        values=[metric(v) for (k,s),v in people.items() if k==rule];check(len(values)==49,'All 49 people')
        result[rule]=np.mean(values,axis=0)
    for row in rows('RULES'):
        close([float(row['r']),float(row['MSE'])],result[row['rule']],'Independent rule')
    for row in rows('FAMILY'):
        values=[metric(v) for (k,fa,s),v in families.items() if (k,fa)==(row['rule'],row['family'])]
        check(len(values)==int(row['people']),'Family people');close([float(row['r']),float(row['MSE'])],np.mean(values,axis=0),'Independent family')
    for name in ['PAIR_PEOPLE','PAIR_SEEDS','PAIR_FAMILY']:
        for row in rows(name):
            left,right=row['left'],row['right']
            if name=='PAIR_PEOPLE': delta=np.array(metric(people[left,row['subject']]))-metric(people[right,row['subject']])
            elif name=='PAIR_SEEDS':delta=result[left]-result[right]
            else:
                a=[(s,metric(v)) for (k,fa,s),v in families.items() if (k,fa)==(left,row['family'])]
                delta=np.mean([np.array(v)-metric(families[right,row['family'],s]) for s,v in a],axis=0)
            close([float(row['delta_r']),float(row['delta_MSE'])],delta,'Independent '+name)
    # Finite raw EEG points: manual original layers, no D38 extraction routines.
    import torch
    torch.set_num_threads(4);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(f['CUDA_cap']/torch.cuda.get_device_properties(0).total_memory)
    method_path=next(x for x in p['sources'] if x.endswith('/pub_01_s03_method_models.py'))
    config_path=next(x for x in p['sources'] if x.endswith('/config_frozen.json'))
    author_path=next(x for x in p['sources'] if x.endswith('/EEGWaveRegressor.py'))
    method=module('d38_audit_original_encoder',method_path);author=module('d38_audit_original_wave',author_path)
    savedspots={(x['seed'],x['rid']):x for x in read(ROOT/'AUDIT_FEATURES_MANIFEST.json')['records']}
    def state(seed,subject,stage):
        meta=p['models'][f'{stage}_seed{seed}_{subject}'];st=Path(meta['path']).stat()
        check(dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)==meta['stamp'] and meta['actual_bytes_verified_once'] and meta['actual_state_sha256']==meta['state_sha256'],'Verified immutable expert bytes/stamp')
        check(sha(meta['receipt_path'])==meta['receipt_sha256'],'Expert receipt')
        v=torch.load(meta['path'],map_location='cpu',weights_only=True)
        check(v['key']==f'{stage}_seed{seed}_{subject}' and v['protocol_sha256']==p['D33_protocol_sha256'],'Expert checkpoint identity')
        return v['model']
    spot_receipts=[]
    with torch.no_grad():
        for spot in f['fixed_NN_geometry']:
            r=next(v for v in p['records'] if v['record']==spot['record']);row=r['row'];seed=spot['seed']
            saved=loadz(savedspots[seed,r['rid']]);check((int(saved['start']),int(saved['stop']))==(1,3841),'Predeclared spot coordinates')
            folder=BASE/f's03_source_family_crossfit_20261106/formal/seed{seed}_fold0'
            with np.load(folder/'READOUT.npz',allow_pickle=False) as z:mean,std=z['mean'].copy(),z['std'].copy()
            raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
            required=max(4220,max(b['record_native_stop']-1 for b in spot['T_global_batches'])*96+192)
            x=torch.from_numpy(np.ascontiguousarray(((np.asarray(raw[:required],np.float32)-mean)/std).astype(np.float32))).cuda()
            encoder=method.AuditoryTransformer(read(config_path)['transformer']).cuda().eval()
            weights=state(seed,row['subject'],'T_PERSONAL')
            encoder.load_state_dict({k[len('encoder.'):]:v for k,v in weights.items() if k.startswith('encoder.')},strict=True);del weights
            numerator=np.zeros((3840,64));denominator=np.zeros(3840);h=np.hanning(192)
            for batch in spot['T_global_batches']:
                padded=torch.zeros((batch['batch'],192,64),dtype=torch.float32,device='cuda')
                first,last=batch['record_native_start'],batch['record_native_stop'];local=row['offset']+first-batch['global_base']
                starts=np.arange(first,last)*96
                padded[local:local+len(starts)]=x[torch.as_tensor(starts[:,None]+np.arange(192),device='cuda')]
                initial=encoder.spatial(padded.transpose(1,2));hidden=initial
                for i,(conv,attention) in enumerate(zip(encoder.temporal,encoder.attend)):
                    hidden=conv(hidden+initial).transpose(1,2)
                    if i<len(encoder.temporal)-1:hidden=hidden+initial.transpose(1,2)
                    hidden=attention(hidden).transpose(1,2)
                native=hidden.transpose(1,2).cpu().numpy()
                for k in range(batch['retain_for_spot_start'],batch['retain_for_spot_stop']):
                    start=k*96;a=max(1,start);z=min(3841,start+192)
                    weight=h[a-start:z-start]
                    numerator[a-1:z-1]+=native[local+k-first,a-start:z-start].astype(np.float64)*weight[:,None]
                    denominator[a-1:z-1]+=weight
                counters['T_calls']+=1;counters['T_windows']+=len(padded)
            check(np.all(denominator>0),'Spot positive Hann support');tfeat=numerator/denominator[:,None]
            errt=close(tfeat,saved['features'][:,:64],'Manual T64 feature reconstruction',f['NN_atol'],f['NN_rtol'])
            del encoder,padded,hidden,initial,native
            wave=author.WaveNet_regressor(64,32,32,1,20,5,.65).cuda().eval()
            wave.load_state_dict(state(seed,row['subject'],'W_PERSONAL'),strict=True)
            value=wave.init_conv(x[:4220].T.contiguous()[None]);value=wave.residual_layer(value)
            value=wave.final_conv[1](wave.final_conv[0](value));wfeat=value[0,:,1:3841].T.cpu().numpy().astype(np.float64)
            errw=close(wfeat,saved['features'][:,64:],'Manual W32 feature reconstruction',f['NN_atol'],f['NN_rtol'])
            counters['W_calls']+=1;counters['W_samples']+=4220;counters['EEG_records']+=1
            together=np.column_stack((tfeat,wfeat));train=tuple(v for v in p['families'] if v!=r['family']);seg=r['segments'][0]
            old=original[r['rid']][0][1:3841];j=SEEDS.index(seed)
            close(saved['physical'],np.column_stack((old[:,j],old[:,j+3],(old[:,j]+old[:,j+3])*.5,old[:,6])),'Spot original physical scalar bindings')
            for ri,role in enumerate(ROLES):
                design=np.column_stack((old[:,j],old[:,j+3])) if role=='P' else together[:,ROLES[role]]
                m=models['outer',seed,role,train][1];prediction=(design@m['raw_weights']+m['raw_intercepts'])[:,0]
                close(prediction,cache[seg['flat_start']:seg['flat_stop'],ri*3+j],'Independent spot readout')
            nnmax=max(nnmax,errt,errw);spot_receipts.append(dict(record=r['record'],seed=seed,T_max_abs=errt,W_max_abs=errw))
            del wave,value,x,raw,saved,tfeat,wfeat,together
            torch.cuda.empty_cache()
    check(dict(counters)==dict(T_calls=6,T_windows=384,W_calls=4,W_samples=16880,EEG_records=4),'Predeclared finite NN budget')
    for name,expected in p['expected_table_rows'].items():
        check(sum(1 for _ in rows(name))==expected,'Exact full CSV rows '+name)
    check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=f['RSS_cap'] and torch.cuda.max_memory_reserved()<=f['CUDA_cap'],'Final audit resources')
    write(OUT/'COMPLETED.json',dict(passed=True,**identity,protocol_sha256=f['protocol_sha256'],source_sha256=f['source_sha256'],checks=checks,
          maximum_numeric_difference=maximum,maximum_NN_feature_difference=nnmax,
          saved_record_moments=255,TRAIN_sets=120,normal_equation_vectors=696,
          inner_scalar_rows=373572,outer_segment_rows=20754,outer_person_rows=882,
          model_refits=0,optimizer_updates=0,finite_NN_budget=dict(counters),spots=spot_receipts,
          full_EEG_NN_replay=False,all_inner_candidate_predictions_recomputed=False,
          wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu,
          peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          peak_CUDA_reserved=torch.cuda.max_memory_reserved()))
    print(json.dumps(read(OUT/'COMPLETED.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','run']);args=parser.parse_args()
    {'prepare':prepare,'launch':launch,'supervise':supervise,'run':run}[args.action]()
