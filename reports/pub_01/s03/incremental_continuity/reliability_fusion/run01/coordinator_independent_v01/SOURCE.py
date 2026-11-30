"""Independent D31 TRAIN-statistics, saved-state and VAL replay; zero expert NN.

Uses direct convolution for past96 moments (production uses prefix sums),
independent NumPy gates and correlations, and the original VAL EEG power.
Only server2203 authorized artifacts are accessed; no production imports.
"""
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
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch

BASE = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT = BASE / 's03_reliability_fusion_20261130'
D30 = BASE / 's03_fixed_fusion_diagnostic_20261130'
OUT = ROOT / 'coordinator_independent_v01'
GATE = '149c209b5ce6a799730744cbf173e670bc1c95b18a268fcb4cb6e7ccabe644d1'
NORM = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz')
SEEDS = (1024, 2026, 31415)
ARMS = ('K', 'I', 'H', 'H0', 'H_PERSONAL')
TOLERANCE = 1e-8


def need(ok, why):
    if not ok: raise AssertionError(why)


def read(p): return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''): h.update(part)
    return h.hexdigest()


def publish(name, value):
    with (OUT / name).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def table(name, keys):
    with (ROOT / name).open() as f: rows = list(csv.DictReader(f))
    values = {tuple(str(r[k]) for k in keys): r for r in rows}
    need(len(values) == len(rows), 'Unique rows: ' + name)
    return values


def features(waves, keep):
    a, b, power = waves[:, 0], waves[:, 1], waves[:, 3]
    q = np.stack([a*a, b*b, np.square(a-b), power], axis=1)
    need(np.isfinite(q).all() and (q >= 0).all(), 'Finite target-free basis')
    count = np.r_[0., np.convolve(keep.astype(float), np.ones(96), 'full')[:len(keep)-1]]
    past = np.zeros_like(q)
    for j in range(4):
        past[:, j] = np.r_[0., np.convolve(q[:, j]*keep, np.ones(96), 'full')[:len(keep)-1]]
    known = count > 0
    history = np.zeros_like(q)
    history[known] = np.log(past[known] / count[known, None] + 1e-8)
    current = np.log(q + 1e-8)
    return current, history, keep, keep & known


def standardize(feature, known, stats):
    out = (feature - np.array(stats['mean'])) / np.array(stats['std'])
    out[~known] = 0
    out[:, np.array(stats['constant'], bool)] = 0
    return out


def alpha(theta, feature=None):
    z = theta[0] if feature is None else theta[0] + np.einsum('ij,j->i', feature, theta[1:])
    return .25 + .5 / (1 + np.exp(-np.clip(z, -700, 700)))


def run():
    start, cpu = time.monotonic(), time.process_time()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Audit 300s cap')))
    signal.alarm(300)
    p = read(ROOT / 'PROTOCOL_V01.json'); done = read(ROOT / 'COMPLETED.json')
    exit_receipt = read(ROOT / 'EXIT.json')
    need(sha(ROOT / 'PROTOCOL_V01.json') == GATE == done['protocol_sha256'], 'Exact frozen matrix')
    need(done['passed'] and exit_receipt['true_Popen_wait'] and exit_receipt['exit_code'] == 0, 'Authentic successful exit')
    for name in ('source', 'core'):
        need(sha(Path(p[name+'_path'])) == p[name+'_sha256'] == done[name+'_sha256'], 'Executed source: '+name)
    need(done['counts']['optimizer_updates'] == 23580 and done['new_gate_fits'] == 9
         and done['real_VAL_expert_NN_calls'] == 0 and done['expert_updates'] == 0, 'Actual frozen budgets')
    OUT.mkdir(exist_ok=False)
    publish('STARTED.json', dict(protocol_sha256=GATE, source_sha256=sha(Path(__file__)), pid=os.getpid(),
            CPU_affinity=sorted(os.sched_getaffinity(0)), real_expert_NN_calls=0, new_fits=0))
    errors = {}
    def compare(label, actual, expected):
        error = float(np.max(np.abs(np.asarray(actual, float)-np.asarray(expected, float))))
        errors[label] = max(errors.get(label, 0.), error)
        need(math.isfinite(error) and error <= TOLERANCE, 'Numerical agreement: '+label)
    blocks_saved = table('BLOCKS.csv', ('seed', 'arm', 'subject', 'start'))
    people_saved = table('PEOPLE.csv', ('seed', 'arm', 'subject'))
    rules_saved = table('RULES.csv', ('seed', 'arm'))
    stories_saved = table('STORIES.csv', ('seed', 'arm', 'story'))
    need(tuple(map(len, (blocks_saved, people_saved, rules_saved, stories_saved))) == (11280, 735, 15, 75), 'Complete published matrix')
    with np.load(NORM, allow_pickle=False) as f: mean, std = f['mean'].copy(), f['std'].copy()
    need(sha(NORM) == p['assets'][str(NORM)], 'Original expert normalization')
    def power(row):
        path = Path(row['eeg_path']); st = path.stat()
        need(p['inputs'][str(path)] == dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns), 'Original EEG identity')
        raw = np.load(path, mmap_mode='r', allow_pickle=False)
        raw = raw.T if raw.shape[0] == 64 else raw
        x = ((np.asarray(raw[:row['common_samples']], np.float32)-mean)/std).astype(np.float32)
        return np.einsum('ij,ij->i', x.astype(float), x.astype(float)) / 64
    vc = {r['subject']: r for r in read(D30 / 'CACHE_MANIFEST.json')['records']}
    val_power = {r['subject']: power(r) for r in p['val_rows']}
    manifest = read(ROOT / 'CACHE_MANIFEST.json')['records']
    need(len(manifest) == 915, 'Complete once-per-seed TRAIN cache')
    all_points, rule_rows = [], []
    decoded_states = train_cache_records = train_target_reads = 0
    for seed_index, seed in enumerate(SEEDS):
        gates, fitted = {}, read(ROOT / f'TRAIN_STATS_seed{seed}.json')
        for arm in ('K', 'I', 'H'):
            folder = ROOT / f'fits/seed{seed}/{arm}'
            finish, final = read(folder / 'COMPLETED.json'), read(folder / 'FINAL_GATE.json')
            need(finish['passed'] and finish['updates'] == 2620 and finish['epochs'] == 5
                 and finish['selected_epoch'] == final['epoch'] == 4, 'Fixed terminal epoch')
            need(sha(folder/'FINAL_GATE.json') == finish['final_gate_sha256']
                 and sha(folder/'HISTORY.json') == finish['history_sha256']
                 and sha(folder/'EPOCH_4_STATE.pt') == finish['final_state_sha256'], 'Saved final binding')
            theta = np.asarray(final['parameters'], float)
            need(theta.shape == ((1,) if arm == 'K' else (5,)) and np.isfinite(theta).all(), 'Exact small gate')
            history = read(folder/'HISTORY.json')
            need(len(history) == 5 and all(h['epoch'] == e and h['updates'] == 524 and h['windows'] == 33531
                 for e, h in enumerate(history)), 'All fixed epochs and tail batches')
            for epoch in range(5):
                state = torch.load(folder/f'EPOCH_{epoch}_STATE.pt', map_location='cpu', weights_only=True)
                decoded_states += 1
                need(state['epoch'] == epoch and state['seed'] == seed and state['arm'] == arm, 'State identity')
                optimizer = state['optimizer']; group = optimizer['param_groups'][0]
                need(group['lr'] == .001 and group['weight_decay'] == .01 and tuple(group['betas']) == (.9, .999)
                     and group['eps'] == 1e-8 and not group['amsgrad'] and len(optimizer['state']) == 1, 'Frozen Adam')
                entry = next(iter(optimizer['state'].values()))
                need(float(entry['step']) == 524*(epoch+1) and torch.isfinite(state['parameters']).all().item(), 'Actual optimizer counter')
                if epoch == 4: need(np.array_equal(state['parameters'].numpy(), theta), 'JSON equals actual final tensors')
            gates[arm] = theta
            if arm != 'K': need(final['TRAIN_stats'] == fitted[arm], 'Stats bound to learned gate')
        sums = {a: [np.zeros(4), np.zeros(4), 0] for a in ('I', 'H')}
        personal = {s: [0., 0] for s in p['subjects']}
        records = [r for r in manifest if r['seed'] == seed]
        need(len(records) == 305 and [m['record'] for m in records] == [r['record'] for r in p['rows']], 'Exact TRAIN record order')
        for index, m in enumerate(records):
            row = p['rows'][index]; n = row['common_samples']
            need(m['row'] == row and m['columns'] == p['cache']['columns'], 'Cache metadata')
            wp, kp = Path(m['waves_path']), Path(m['valid_path'])
            need(sha(wp) == m['waves_sha256'] and sha(kp) == m['valid_sha256'], 'TRAIN cache bytes')
            waves, keep = np.load(wp, allow_pickle=False), np.load(kp, allow_pickle=False)
            need(waves.shape == (n, 4) and waves.dtype == np.float64 and keep.shape == (n,) and keep.dtype == np.bool_, 'TRAIN cache schema')
            stop = ((n-192)//96)*96+191
            need(np.array_equal(keep, (np.arange(n)>0)&(np.arange(n)<stop)), 'Independent positive Hann geometry')
            target = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)[:n]
            need(np.array_equal(waves[:, 2], np.asarray(target, float)), 'Raw TRAIN target coordinate equality')
            train_target_reads += 1
            if index in (0, 152, 304): compare('TRAIN_power_spotcheck', waves[:, 3], power(row))
            ii, hh, iv, hv = features(waves, keep)
            for arm, feature, known in [('I', ii, iv), ('H', hh, hv)]:
                sums[arm][0] += feature[known].sum(0)
                sums[arm][1] += np.square(feature[known]).sum(0)
                sums[arm][2] += int(known.sum())
            values = alpha(gates['H'], standardize(hh, hv, fitted['H']))[keep]
            acc = personal[row['subject']]; acc[0] += float(values.sum()); acc[1] += len(values)
            train_cache_records += 1
        independent_stats = {}
        for arm in ('I', 'H'):
            total, square, count = sums[arm]
            mu = total/count; sigma = np.sqrt(np.maximum(square/count-mu*mu, 0))
            constant = sigma <= 1e-12; sigma[constant] = 1
            need(count == fitted[arm]['count'] == p['expected'][arm+'_statistics_points'], 'TRAIN-only fit count')
            compare(arm+'_mean', mu, fitted[arm]['mean']); compare(arm+'_std', sigma, fitted[arm]['std'])
            need(np.array_equal(constant, fitted[arm]['constant']), 'Constant feature rule')
            independent_stats[arm] = dict(mean=mu, std=sigma, constant=constant)
        means = {s: v[0]/v[1] for s, v in personal.items()}
        saved_means = read(ROOT/f'H_PERSONAL_TRAIN_ALPHA_seed{seed}.json')
        final_means = read(ROOT/f'fits/seed{seed}/H/FINAL_GATE.json')['H_personal_TRAIN_mean_alpha']
        for subject, value in means.items():
            compare('TRAIN_personal_alpha', value, saved_means[subject])
            compare('Bound_personal_alpha', value, final_means[subject])
        for row in p['val_rows']:
            subject = row['subject']; m = vc[subject]
            original = np.load(m['waves_path'], allow_pickle=False); keep = np.load(m['valid_path'], allow_pickle=False)
            waves = np.column_stack([original[:, seed_index], original[:, seed_index+3], original[:, 6], val_power[subject]])
            ii, hh, iv, hv = features(waves, keep)
            weights = dict(K=alpha(gates['K']), I=alpha(gates['I'], standardize(ii, iv, independent_stats['I'])),
                H=alpha(gates['H'], standardize(hh, hv, independent_stats['H'])),
                H0=alpha(gates['H'][:1]), H_PERSONAL=means[subject])
            for arm, weight in weights.items():
                pred = weight*waves[:, 0] + (1-weight)*waves[:, 1]
                scores = []
                for block in m['blocks']:
                    if not block['eligible']: continue
                    a, z = block['start'], block['start']+3840; valid = keep[a:z]
                    x, y = pred[a:z][valid], waves[a:z, 2][valid]
                    need(len(x) == block['samples'], 'Original VAL score support')
                    result = dict(r=float(np.corrcoef(x, y)[0, 1]), MSE=float(np.square(x-y).mean()))
                    saved = blocks_saved[(str(seed), arm, subject, str(a))]
                    for metric, value in result.items(): compare('block_'+metric, value, saved[metric])
                    scores.append(result)
                pr = dict(seed=seed, arm=arm, subject=subject, story=row['story'], blocks=len(scores))
                for metric in ('r', 'MSE'):
                    pr[metric] = math.fsum(s[metric] for s in scores)/len(scores)
                    compare('person_'+metric, pr[metric], people_saved[(str(seed), arm, subject)][metric])
                all_points.append(pr)
        for arm in ARMS:
            points = [r for r in all_points if r['seed'] == seed and r['arm'] == arm]
            need(len(points) == 49, 'All49 macro mean')
            rr = dict(seed=seed, arm=arm)
            for metric in ('r', 'MSE'):
                rr[metric] = math.fsum(x[metric] for x in points)/49
                compare('rule_'+metric, rr[metric], rules_saved[(str(seed), arm)][metric])
            rule_rows.append(rr)
            for story in {r['story'] for r in points}:
                ps = [r for r in points if r['story'] == story]
                for metric in ('r', 'MSE'):
                    compare('story_'+metric, math.fsum(x[metric] for x in ps)/len(ps), stories_saved[(str(seed), arm, story)][metric])
        need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < 4*1024**3, 'Audit RSS cap')
    need(not torch.cuda.is_initialized() and decoded_states == 45 and train_cache_records == 915, 'CPU-only complete audit')
    means = {a: {m: math.fsum(r[m] for r in rule_rows if r['arm'] == a)/3 for m in ('r', 'MSE')} for a in ARMS}
    publish('COMPLETED.json', dict(passed=True, protocol_sha256=GATE, source_sha256=sha(Path(__file__)),
        production_completion_sha256=sha(ROOT/'COMPLETED.json'), independent_feature_method='direct FIR convolution, no production import',
        numeric_tolerance=TOLERANCE, maximum_absolute_errors=errors, decoded_epoch_states=decoded_states,
        TRAIN_records_recomputed=train_cache_records, raw_TRAIN_target_reads=train_target_reads,
        raw_TRAIN_power_spotchecks=9, raw_VAL_EEG_power_reads=49, VAL_blocks=11280, people_rows=735, story_rows=75,
        rules=rule_rows, group_means=means, people=all_points, CPU_seconds=time.process_time()-cpu,
        elapsed_seconds=time.monotonic()-start, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        new_expert_NN_calls=0, new_optimizer_updates=0, new_selection=False, independent_test=False, scientific_goal_achieved=False))
    signal.alarm(0)
    print(json.dumps(dict(passed=True, means=means, maximum_error=max(errors.values()))), flush=True)


if __name__ == '__main__':
    try: run()
    except BaseException as error:
        if OUT.exists() and not (OUT/'FAILURE.json').exists(): publish('FAILURE.json', dict(type=type(error).__name__, message=str(error)))
        raise
