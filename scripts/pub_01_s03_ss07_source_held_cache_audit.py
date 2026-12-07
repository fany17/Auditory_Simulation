"""Independent D33 saved-state/cache audit, never an expert NN replay.

Run only on 2203 after authentic full completion. --synthetic accesses no
research arrays, weights, targets, scores or production Python modules.
History uses direct FIR convolution rather than production prefix sums.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

os.sched_setaffinity(0, {40, 41, 42, 43})
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import numpy as np

BASE = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT = BASE/'s03_source_held_reliability_20261130'
OUT = ROOT/'coordinator_final_cache_audit_v01'
PROTOCOL_SHA = '504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2'
SEEDS = (1024, 2026, 31415)
TOLERANCE = 1e-8


def need(ok, why):
    if not ok:
        raise AssertionError(why)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def features(a, b, power, keep):
    q = np.column_stack((a*a, b*b, np.square(a-b), power))
    need(np.isfinite(q).all() and (q >= 0).all(), 'Finite target-free features')
    count = np.r_[0., np.convolve(keep.astype(float), np.ones(96), 'full')[:len(keep)-1]]
    past = np.zeros_like(q)
    for j in range(4):
        past[:, j] = np.r_[0., np.convolve(q[:, j]*keep, np.ones(96), 'full')[:len(keep)-1]]
    known = count > 0
    h = np.zeros_like(q)
    h[known] = np.log(past[known]/count[known, None] + 1e-8)
    return np.log(q + 1e-8), h, keep.copy(), keep & known


def standardize(x, known, stats):
    out = (x - np.asarray(stats['mean']))/np.asarray(stats['std'])
    out[~known] = 0
    out[:, np.asarray(stats['constant'], bool)] = 0
    return out


def alpha(theta, f=None):
    theta = np.asarray(theta, float)
    z = theta[0] if f is None else theta[0] + np.einsum('ij,j->i', f, theta[1:])
    return .25 + .5/(1. + np.exp(-np.clip(z, -700, 700)))


def synthetic():
    a = np.arange(1., 202.)/100
    b = np.cos(a); power = a/2
    keep = np.ones(len(a), bool); keep[[0, 7, 8, -1]] = False
    ii, hh, iv, hv = features(a, b, power, keep)
    expected = np.zeros_like(hh)
    for k in range(len(a)):
        ids = np.arange(max(0, k-96), k)
        ids = ids[keep[ids]]
        if len(ids):
            values = np.column_stack((a[ids]**2, b[ids]**2, (a[ids]-b[ids])**2, power[ids]))
            expected[k] = np.log(np.mean(values, axis=0) + 1e-8)
        need(hv[k] == bool(keep[k] and len(ids)), 'Hand-checked strict history mask')
    error = float(np.max(np.abs(hh-expected)))
    need(error < 1e-12, 'FIR equals explicit finite history')
    other_a = a.copy(); other_a[~keep] = 1e9
    need(np.array_equal(features(other_a, b, power, keep)[1], hh), 'Unknown endpoints excluded')
    prefix_error = float(np.max(np.abs(features(a[:73], b[:73], power[:73], keep[:73])[1]-hh[:73])))
    need(prefix_error < 1e-12, 'Record reset and numeric prefix invariance')
    stats = dict(mean=[1., 2., 3., 4.], std=[1., 2., 3., 4.], constant=[False]*4)
    need(np.all(standardize(hh, hv, stats)[~hv] == 0), 'Missing history uses fitted mean')
    need(alpha([0.]) == .5 and np.array_equal(alpha(np.zeros(5), ii), np.full(len(a), .5)), 'Fixed C initialization')
    return dict(passed=True, maximum_history_difference=error, maximum_prefix_difference=prefix_error, signal_reads=0,
                saved_model_reads=0, expert_NN_calls=0, optimizer_updates=0)


def table(path, keys):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    index = {tuple(str(r[k]) for k in keys): r for r in rows}
    need(len(index) == len(rows), 'Unique table keys: '+str(path))
    return index


def run():
    start = time.monotonic(); cpu = time.process_time()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Audit 600s limit')))
    signal.alarm(600)
    # Every entry condition is checked before any signal/cache/weight decoding.
    p = read(ROOT/'PROTOCOL_V03.json'); done = read(ROOT/'COMPLETED.json')
    need(sha(ROOT/'PROTOCOL_V03.json') == PROTOCOL_SHA == done['protocol_sha256'], 'Original frozen protocol')
    for name in ('SUPERVISOR_EXIT.json', 'EVALUATE_EXIT.json'):
        ex = read(ROOT/name)
        need(ex['true_Popen_wait'] and ex['exit_code'] == 0, 'True successful child exit: '+name)
    ex = read(ROOT/'EXIT.json')
    need(ex['true_supervisor_completion'] and ex['exit_code'] == 0 and done['passed'], 'Complete actual run')
    need(done['new_expert_fits'] == 297 and done['expert_updates'] == 16936359
         and done['gate_fits'] == 18 and done['counts']['gate_updates'] == 12600, 'Complete fixed budgets')
    need(p['recovery']['T_resume_allowed'] is False, 'Frozen T recovery limitation')
    OUT.mkdir(exist_ok=False)
    write(OUT/'STARTED.json', dict(protocol_sha256=PROTOCOL_SHA, source_sha256=sha(Path(__file__)),
          pid=os.getpid(), CPU_affinity=sorted(os.sched_getaffinity(0)), expert_NN_calls=0, optimizer_updates=0))
    for path, digest in read(ROOT/'FROZEN_V03.json')['sources'].items():
        need(sha(path) == digest, 'Actual executed source binding')
    for path, digest in p['assets'].items():
        need(sha(path) == digest, 'Frozen input/model/cache identity')
    for path, stamp in p['inputs'].items():
        s = Path(path).stat()
        need(stamp == dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns), 'Unchanged physical input')
    for phase, counts in p['prediction_expected'].items():
        for k, v in counts.items():
            need(done['counts'][phase+'_'+k] == v, 'Actual once-only inference budget')
    errors = {}
    def compare(label, actual, expected):
        err = float(np.max(np.abs(np.asarray(actual, float)-np.asarray(expected, float))))
        errors[label] = max(errors.get(label, 0.), err)
        need(math.isfinite(err) and err <= TOLERANCE, 'Numerical agreement: '+label)
    import torch
    torch.set_num_threads(4)
    # Decode only saved CPU states. No model construction, forward or optimizer.
    expert_receipts = {}; expert_updates = 0; inherited_updates = 0
    for job in p['jobs']:
        folder = ROOT/'fits'/job['key']; end = read(folder/'COMPLETED.json')
        ex = read(ROOT/'workers'/(job['key']+'_EXIT.json'))
        need(ex['true_Popen_wait'] and ex['exit_code'] == 0 and end['passed'], 'Every expert genuinely completed')
        need(sha(folder/'CURRENT.pt') == end['final_state_sha256'], 'Exact final expert bytes')
        state = torch.load(folder/'CURRENT.pt', map_location='cpu', weights_only=True)
        for key in ('key', 'stage', 'seed', 'subject'):
            need(state[key] == end[key] == job[key], 'Requested expert identity')
        need(state['protocol_sha256'] == end['protocol_sha256'] == PROTOCOL_SHA, 'Expert protocol')
        need(state['epoch'] == end['epoch'] == job['epochs'] and state['updates'] == end['updates'] == job['updates'], 'Fixed final expert budget')
        need(state['next_step'] == 0 and state['partial_windows'] == 0, 'Complete final epoch')
        if job['stage'] == 'W_INITIAL':
            need(state['initial_path'] is None and state['initial_sha256'] is None, 'Fresh shared W origin')
        else:
            initial = (BASE/f"s03_source_family_crossfit_20261106/formal/seed{job['seed']}_fold0/FT.pt"
                       if job['stage'] == 'T_PERSONAL' else ROOT/f"fits/W_INITIAL_seed{job['seed']}/CURRENT.pt")
            need(state['initial_path'] == str(initial) and state['initial_sha256'] == sha(initial), 'Exact original allowed stage initialization')
        rows = p['shared_train'] if job['stage'] == 'W_INITIAL' else p['personal_train'][job['subject']]
        need(set(end['actual_records']) == {x['record'] for x in rows}, 'Complete retained TRAIN access')
        need(not any(x['source_family'] in p['held_families'] for x in rows), 'Source exclusion')
        need(all(end[k] == 0 for k in ('CAL_reads', 'VAL_reads', 'old_test_external_reads', 'selection_reads')), 'No held/test selection in experts')
        need(len(state['history']) == job['epochs'], 'Every expert epoch retained')
        for epoch, hist in enumerate(state['history']):
            need(hist == read(folder/f'EPOCH_{epoch:03}.json'), 'Saved epoch byte-material agreement')
            need(hist['epoch'] == epoch and hist['updates'] == job['steps'] and hist['cumulative_updates'] == (epoch+1)*job['steps'], 'Exact epoch counters')
            need(hist['windows'] == job['windows'], 'Complete frozen epoch window presentations')
        for entry in state['optimizer']['state'].values():
            need(int(entry['step'].item()) == job['updates'], 'Every actual Adam counter')
            for value in entry.values():
                if isinstance(value, torch.Tensor): need(torch.isfinite(value).all().item(), 'Finite optimizer state')
        need(all(torch.isfinite(x).all().item() for x in state['model'].values()), 'Finite saved expert')
        if job['stage'] == 'T_PERSONAL':
            need(all(state['training'][k] == v*job['epochs'] for k,v in job['physical_per_epoch'].items()), 'Complete T physical/native budget')
        expert_receipts[job['key']] = end; expert_updates += job['updates']
        del state
    need(expert_updates == 16936359, 'All297 expert updates')
    for cost in p['inherited_T_cost']:
        inherited_updates += cost['CLIP_updates'] + cost['head_updates'] + cost['FT_updates']
    need(inherited_updates == 2026682, 'Corrected inherited fold0 cost')
    records = read(ROOT/'CACHE_MANIFEST.json')['records']
    need(len(records['CAL']) == 85 and len(records['VAL']) == 49, 'Complete CAL/VAL records')
    norm_path = BASE/'s03_source_family_crossfit_20261106/formal/seed1024_fold0/READOUT.npz'
    with np.load(norm_path, allow_pickle=False) as norm:
        mean, std = norm['mean'].copy(), norm['std'].copy()
    caches = {}; raw_reads = 0
    for phase, rows in [('CAL',p['calibration']), ('VAL',p['val_rows'])]:
        need([x['row'] for x in records[phase]] == rows, 'Exact record order and metadata')
        for m in records[phase]:
            row = m['row']; n = row['common_samples']; arrays = {}
            for key, meta in m['arrays'].items():
                need(sha(meta['path']) == meta['sha256'], 'Cache byte binding')
                arrays[key] = np.load(meta['path'], mmap_mode='r', allow_pickle=False)
                need(list(arrays[key].shape) == meta['shape'] and str(arrays[key].dtype) == meta['dtype'], 'Array schema binding')
            waves, keep, power = (arrays[k] for k in ('waves','valid','power'))
            need(waves.shape == (n,7) and waves.dtype == np.float64 and keep.shape == (n,)
                 and keep.dtype == np.bool_ and power.shape == (n,), 'Fixed cache schema')
            stop = ((n-192)//96)*96+191
            need(np.array_equal(keep, (np.arange(n)>0)&(np.arange(n)<stop)), 'Independent positive Hann domain')
            target = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)[:n]
            need(np.array_equal(waves[:,6], target.astype(float)), 'Original physical target')
            raw = np.load(row['eeg_path'], mmap_mode='r', allow_pickle=False)
            raw = raw.T if raw.shape[0] == 64 else raw
            x = ((np.asarray(raw[:n],np.float32)-mean)/std).astype(np.float32).astype(float)
            compare('fold0_power_all_records', power, np.einsum('ij,ij->i',x,x)/64)
            for bind in m['weights']:
                for kind in ('T','W'):
                    key = f"{kind}_PERSONAL_seed{bind['seed']}_{row['subject']}"
                    need(bind[kind]['sha256'] == expert_receipts[key]['final_state_sha256'], 'Prediction bound to exact requested expert')
            caches[phase,row['record']] = arrays
            raw_reads += 1
            del raw, x, target
    need(raw_reads == 134, 'All CAL/VAL physical power and target checks')
    all_gates = {}; state_count = 0
    frozen_gates = read(ROOT/'GATES_FROZEN.json')
    need(len(frozen_gates['receipts']) == 18 and frozen_gates['counts']['gate_updates'] == 12600, 'All gates frozen together before evaluation')
    for source in ('HELD','IS'):
        for j, seed in enumerate(SEEDS):
            base = ROOT/'gates'/source/f'seed{seed}'
            fitted = read(base/'STATS.json'); gates = {}
            for arm in ('K','I','H'):
                folder = base/arm; end = read(folder/'COMPLETED.json'); final = read(folder/'FINAL_GATE.json')
                need(end in frozen_gates['receipts'], 'Gate equals pre-evaluation frozen receipt')
                need(end['passed'] and end['updates']==700 and end['epochs']==5 and final['epoch']==4, 'Fixed gate endpoint')
                need(sha(folder/'FINAL_GATE.json')==end['final_gate_sha256'] and sha(folder/'EPOCH_4_STATE.pt')==end['final_state_sha256'], 'Exact gate bytes')
                theta = np.asarray(final['parameters'],float)
                need(theta.shape == ((1,) if arm=='K' else (5,)) and np.isfinite(theta).all(), 'Gate capacity')
                for epoch in range(5):
                    st = torch.load(folder/f'EPOCH_{epoch}_STATE.pt', map_location='cpu', weights_only=True)
                    need(st['epoch']==epoch and st['seed']==seed and st['source']==source and st['arm']==arm, 'Gate state identity')
                    group = st['optimizer']['param_groups'][0]
                    need(group['lr']==.001 and group['weight_decay']==.01 and tuple(group['betas'])==(.9,.999) and group['eps']==1e-8, 'Original gate Adam')
                    need(len(st['optimizer']['state'])==1 and int(next(iter(st['optimizer']['state'].values()))['step'])==(epoch+1)*140, 'Actual gate steps')
                    hist = read(folder/f'EPOCH_{epoch}.json')
                    need(hist['windows']==8938 and hist['updates']==140 and hist['cumulative_updates']==(epoch+1)*140, 'Gate full windows and tail batch')
                    if epoch==4: need(np.array_equal(st['parameters'].numpy(),theta), 'JSON coefficients equal actual saved state')
                    state_count += 1
                if arm!='K': need(final['stats']==fitted[arm], 'Statistics bound to gate')
                gates[arm] = theta
            sums = {a:[np.zeros(4),np.zeros(4),0] for a in ('I','H')}; histories=[]
            for m in records['CAL']:
                row=m['row']; cache=caches['CAL',row['record']]; waves=cache['waves']; keep=cache['valid']
                if source=='IS':
                    old=next(o for o in p['IS_cache'] if o['record']==row['record'] and o['seed']==seed)
                    oldwaves=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False)
                    oldmask=np.load(old['valid_path'],mmap_mode='r',allow_pickle=False)
                    need(np.array_equal(oldmask,keep) and np.array_equal(oldwaves[:,2],waves[:,6]), 'Same IS/HELD physical support and targets')
                    a,b=oldwaves[:,0],oldwaves[:,1]
                else: a,b=waves[:,j],waves[:,j+3]
                ii,hh,iv,hv=features(a,b,cache['power'],keep)
                for arm,ff,valid in [('I',ii,iv),('H',hh,hv)]:
                    sums[arm][0]+=ff[valid].sum(0);sums[arm][1]+=(ff[valid]**2).sum(0);sums[arm][2]+=int(valid.sum())
                histories.append((row['subject'],hh,hv,keep))
            stats={}
            for arm,(total,square,count) in sums.items():
                mu=total/count;sd=np.sqrt(np.maximum(square/count-mu*mu,0));constant=sd<=1e-12;sd[constant]=1
                need(count==fitted[arm]['count']==p['gate'][arm+'_statistics_points'], 'CAL-only statistic support')
                compare(arm+'_mean',mu,fitted[arm]['mean']);compare(arm+'_std',sd,fitted[arm]['std'])
                need(np.array_equal(constant,fitted[arm]['constant']), 'Constant feature handling')
                stats[arm]=dict(mean=mu,std=sd,constant=constant)
            acc={s:[0.,0] for s in p['subjects']}
            for subject,hh,hv,keep in histories:
                values=alpha(gates['H'],standardize(hh,hv,stats['H']))[keep]
                acc[subject][0]+=float(values.sum());acc[subject][1]+=len(values)
            personal={s:v[0]/v[1] for s,v in acc.items()}
            saved=read(base/'H_PERSONAL_CAL_ALPHA.json');bound=read(base/'H/FINAL_GATE.json')['H_personal_CAL_alpha']
            for s,v in personal.items():compare('personal_CAL_alpha',v,saved[s]);compare('bound_personal_alpha',v,bound[s])
            all_gates[source,seed]=(gates,stats,personal)
            del histories
    need(state_count==90 and not torch.cuda.is_initialized(), 'All gate states, CPU only')
    keys=('deployment','source','seed','arm')
    block_table=table(ROOT/'BLOCKS.csv',keys+('subject','start'))
    people_table=table(ROOT/'PEOPLE.csv',keys+('subject',))
    rule_table=table(ROOT/'RULES.csv',keys)
    story_table=table(ROOT/'STORIES.csv',keys+('story',))
    need((len(block_table),len(people_table),len(rule_table))==(67680,4410,90),'Complete matrix without duplicate rows')
    points=[]; scored=set()
    for deployment in ('FULL','HELPER'):
        for m in records['VAL']:
            row=m['row'];cache=caches['VAL',row['record']];keep=cache['valid'];waves=cache['waves']
            if deployment=='FULL':
                old=next(o for o in p['FULL_cache'] if o['subject']==row['subject'])
                waves=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False)
                need(np.array_equal(np.load(old['valid_path'],allow_pickle=False),keep), 'FULL and HELPER common mask')
                need(np.array_equal(waves[:,6],cache['waves'][:,6]) and m['blocks']==old['blocks'], 'Original FULL physical scoring coordinates')
            for j,seed in enumerate(SEEDS):
                a,b=waves[:,j],waves[:,j+3]
                predictions={('FIXED','T'):a,('FIXED','W'):b,('FIXED','C'):(a+b)/2,
                    ('FIXED','TT'):(a+waves[:,(j+1)%3])/2,('FIXED','WW'):(b+waves[:,(j+1)%3+3])/2}
                ii,hh,iv,hv=features(a,b,cache['power'],keep)
                for source in ('HELD','IS'):
                    gates,stats,personal=all_gates[source,seed]
                    weights=dict(K=alpha(gates['K']),I=alpha(gates['I'],standardize(ii,iv,stats['I'])),
                        H=alpha(gates['H'],standardize(hh,hv,stats['H'])),H0=alpha(gates['H'][:1]),H_PERSONAL=personal[row['subject']])
                    for arm,weight in weights.items():predictions[source,arm]=weight*a+(1-weight)*b
                for (source,arm),wave in predictions.items():
                    key=(deployment,source,str(seed),arm);results=[]
                    for block in m['blocks']:
                        if not block['eligible']:continue
                        start=block['start'];mask=keep[start:start+3840]
                        x=wave[start:start+3840][mask];y=waves[start:start+3840,6][mask]
                        need(len(x)==block['samples'],'Same eligible support')
                        values=dict(r=float(np.corrcoef(x,y)[0,1]),MSE=float(np.mean((x-y)**2)))
                        idx=key+(row['subject'],str(start));saved=block_table[idx]
                        need(saved['record']==row['record'] and int(saved['samples'])==len(x),'Exact block identity')
                        for metric,v in values.items():compare('block_'+metric,v,saved[metric])
                        results.append(values);scored.add(idx)
                    ps=dict(key=key,subject=row['subject'],story=row['story'],blocks=len(results))
                    saved=people_table[key+(row['subject'],)]
                    need(int(saved['blocks'])==len(results) and saved['story']==row['story'],'Person macro grouping')
                    for metric in ('r','MSE'):
                        ps[metric]=math.fsum(x[metric] for x in results)/len(results)
                        compare('person_'+metric,ps[metric],saved[metric])
                    points.append(ps)
    need(scored==set(block_table),'Every published block independently scored')
    rules=[]; scored_stories=set()
    for key,saved in rule_table.items():
        group=[x for x in points if x['key']==key];need(len(group)==49,'All49 people equally weighted')
        result=dict(zip(keys,key))
        for metric in ('r','MSE'):
            result[metric]=math.fsum(x[metric] for x in group)/49
            compare('rule_'+metric,result[metric],saved[metric])
        rules.append(result)
        for story in {x['story'] for x in group}:
            sg=[x for x in group if x['story']==story];saved_story=story_table[key+(story,)]
            scored_stories.add(key+(story,))
            need(int(saved_story['people'])==len(sg),'Story person denominator')
            for metric in ('r','MSE'):compare('story_'+metric,math.fsum(x[metric] for x in sg)/len(sg),saved_story[metric])
    need(scored_stories==set(story_table), 'Every published story independently aggregated')
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<4*1024**3,'Audit RSS4GiB')
    write(OUT/'COMPLETED.json',dict(passed=True,protocol_sha256=PROTOCOL_SHA,source_sha256=sha(Path(__file__)),
        production_completion_sha256=sha(ROOT/'COMPLETED.json'),maximum_absolute_errors=errors,numeric_tolerance=TOLERANCE,
        expert_states=297,gate_epoch_states=state_count,physical_power_target_records=134,calibration_source_seed_records=510,
        blocks=67680,people=4410,rules=rules,expert_NN_calls=0,optimizer_updates=0,
        limitation='Cached expert predictions verified by identity and arithmetic, not independently recomputed EEG-to-network outputs',
        elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--synthetic',action='store_true');args=parser.parse_args()
    if args.synthetic:
        result=synthetic();result['source_sha256']=sha(Path(__file__))
        print(json.dumps(result))
    else:
        run()
