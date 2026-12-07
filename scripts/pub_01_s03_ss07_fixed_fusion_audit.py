"""Independent D30 cache-to-metrics audit. Run only on server2203, zero NN.

Does not import D30 production code. Reconstructs the fixed matrix, temporal
support, arithmetic mixtures, correlations and person/story aggregations.
Targets are independently compared with the original authorized VAL arrays.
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

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_fusion_diagnostic_20261130')
OUT = ROOT / 'coordinator_cache_audit_v01'
PROTOCOL_SHA = '8ba37e1dc6860289d604201d90dd06a972634adef7c1cb16f1058b46eb304e7e'
MASK = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
SEEDS = (1024, 2026, 31415)
COLS = ('T1024', 'T2026', 'T31415', 'W1024', 'W2026', 'W31415', 'target')
TOL = 1e-10


def need(ok, why):
    if not ok:
        raise AssertionError(why)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def publish(name, value):
    with (OUT / name).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def table(name, keys):
    with (ROOT / name).open() as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(str(row[k]) for k in keys): row for row in rows}
    need(len(indexed) == len(rows), 'Unique table keys: ' + name)
    return indexed


def pearson(a, b):
    value = float(np.corrcoef(a, b)[0, 1])
    need(math.isfinite(value), 'Defined Pearson correlation')
    return value


def run():
    started, cpu0 = time.monotonic(), time.process_time()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Audit 300s cap')))
    signal.alarm(300)
    need(digest(ROOT / 'PROTOCOL_V01.json') == PROTOCOL_SHA, 'Exact pre-result protocol')
    protocol = read(ROOT / 'PROTOCOL_V01.json')
    completion = read(ROOT / 'COMPLETED.json')
    exit_receipt = read(ROOT / 'EXIT.json')
    need(completion['passed'] and completion['protocol_sha256'] == PROTOCOL_SHA
         and exit_receipt['true_Popen_wait'] and exit_receipt['exit_code'] == 0,
         'Actual production completion and supervisor exit')
    need(completion['counters'] == protocol['expected'], 'Exact actual inference budget')
    need(digest(Path(protocol['source_path'])) == protocol['source_sha256']
         == completion['source_sha256'], 'Executed source bytes')
    rules = []
    for i, seed in enumerate(SEEDS):
        for group, a, b in [('C', i, i + 3), ('TT', i, (i + 1) % 3),
                            ('WW', i + 3, (i + 1) % 3 + 3)]:
            rules.append(dict(rule=f'{group}_{seed}', group=group, seed=seed,
                              columns=[a, b], weights=[.5, .5]))
    need(protocol['rules'] == rules and protocol['cache']['columns'] == list(COLS),
         'Nine fixed output rules and six fixed model columns')
    OUT.mkdir(exist_ok=False)
    publish('STARTED.json', dict(protocol_sha256=PROTOCOL_SHA, source_sha256=digest(Path(__file__)),
            pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)), new_NN=0, new_fits=0))
    cache = read(ROOT / 'CACHE_MANIFEST.json')
    need(len(cache['records']) == 49 and cache['columns'] == list(COLS), 'Complete cache matrix')
    manifests = {m['subject']: m for m in cache['records']}
    need(len(manifests) == 49, 'Unique people')
    raw_mask = read(MASK)
    need(digest(MASK) == protocol['assets'][str(MASK)], 'Original score support source')
    single_table = table('SINGLE_BLOCKS.csv', ('rule', 'subject', 'start'))
    mixed_table = table('MIXED_BLOCKS.csv', ('rule', 'subject', 'start'))
    people_table = table('PEOPLE.csv', ('rule', 'subject'))
    rule_table = table('RULES.csv', ('rule',))
    story_table = table('STORIES.csv', ('rule', 'story'))
    need((len(single_table), len(mixed_table), len(people_table), len(rule_table), len(story_table))
         == (4512, 6768, 735, 15, 75), 'Complete published matrices')
    maximum_errors = {}

    def compare(key, actual, expected):
        error = abs(float(actual) - float(expected))
        maximum_errors[key] = max(error, maximum_errors.get(key, 0.))
        need(math.isfinite(error) and error <= TOL, 'Numeric agreement: ' + key)

    aggregates = {}
    block_counts = {rule: 0 for rule in COLS[:6] + tuple(r['rule'] for r in rules)}
    target_samples = cache_bytes = 0
    residual_rows = []
    for row in protocol['rows']:
        subject, n = row['subject'], row['common_samples']
        m = manifests[subject]
        need(m['record'] == row['record'] and m['samples'] == n and m['columns'] == list(COLS),
             'Cache record and coordinate binding')
        expected_models = [v for v in protocol['models'] if v['subject'] == subject]
        need(m['models'] == expected_models, 'Frozen six selected model identities')
        wp, vp = Path(m['waves_path']), Path(m['valid_path'])
        need(wp.parent == vp.parent == ROOT / 'cache' and not wp.is_symlink() and not vp.is_symlink(),
             'Only frozen D30 cache payloads')
        need(digest(wp) == m['waves_sha256'] and digest(vp) == m['valid_sha256'], 'Cache byte bindings')
        matrix, keep = np.load(wp, allow_pickle=False), np.load(vp, allow_pickle=False)
        need(matrix.shape == (n, 7) and matrix.dtype == np.float64 and matrix.flags.c_contiguous
             and keep.shape == (n,) and keep.dtype == np.bool_ and np.isfinite(matrix).all(),
             'Exact cache dtype, shape and finite values')
        # Derive original positive Hann support independently, without reading
        # the cached flag or production fusion routine to construct it.
        coverage = np.zeros(n, np.float64)
        for start in range(0, n - 191, 96):
            coverage[start:start + 192] += np.hanning(192)
        need(np.array_equal(keep, coverage > 1e-8), 'Independent native192/hop96 positive support')
        target_path = Path(row['envelope_path'])
        stat = target_path.stat()
        need(protocol['inputs'][str(target_path)] == dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns),
             'Original target identity')
        target = np.load(target_path, mmap_mode='r', allow_pickle=False).reshape(-1)[:n]
        need(np.array_equal(matrix[:, 6], np.asarray(target, np.float64)), 'Exact original target coordinates')
        target_samples += n
        cache_bytes += wp.stat().st_size + vp.stat().st_size
        blocks = [b for b in raw_mask['blocks'] if b['record'] == row['record']]
        need(m['blocks'] == [dict(**b, stop=b['start'] + 3840) for b in blocks], 'Exact block metadata')
        for block in blocks:
            if not block['eligible']:
                continue
            start = block['start']; stop = start + 3840
            data = matrix[start:stop][keep[start:stop]]
            need(len(data) == block['samples'], 'Exact scored sample count')
            y = data[:, 6]
            for col, rule in enumerate(COLS[:6]):
                values = dict(r=pearson(data[:, col], y), MSE=float(np.square(data[:, col] - y).mean()))
                saved = single_table[(rule, subject, str(start))]
                for metric, value in values.items():
                    compare('single_' + metric, value, saved[metric])
                    need(abs(value - float(saved['original_' + metric])) <= 1e-4, 'Original single-model gate')
                aggregates.setdefault((rule, subject), []).append(values)
                block_counts[rule] += 1
            for r in rules:
                a, b = (data[:, c] for c in r['columns'])
                mix = (a + b) / 2
                ea, eb = a - y, b - y
                covariance = np.cov(np.stack([a, b, y]), bias=True)
                values = dict(r=pearson(mix, y), MSE=float(np.square(mix - y).mean()),
                    residual_cross_moment=float(np.mean(ea * eb)), residual_corr=pearson(ea, eb),
                    prediction_corr=pearson(a, b), MSE_a=float(np.square(ea).mean()),
                    MSE_b=float(np.square(eb).mean()), mean_a=float(a.mean()), mean_b=float(b.mean()),
                    mean_y=float(y.mean()), variance_a=float(covariance[0, 0]),
                    variance_b=float(covariance[1, 1]), variance_y=float(covariance[2, 2]),
                    covariance_ab=float(covariance[0, 1]), covariance_ay=float(covariance[0, 2]),
                    covariance_by=float(covariance[1, 2]))
                saved = mixed_table[(r['rule'], subject, str(start))]
                need(saved['column_a'] == COLS[r['columns'][0]] and saved['column_b'] == COLS[r['columns'][1]],
                     'Fixed pair columns')
                for metric, value in values.items(): compare('mixture_' + metric, value, saved[metric])
                compare('MSE_identity', values['MSE'],
                        (values['MSE_a'] + values['MSE_b'] + 2 * values['residual_cross_moment']) / 4)
                aggregates.setdefault((r['rule'], subject), []).append(values)
                block_counts[r['rule']] += 1
                residual_rows.append(dict(rule=r['rule'], subject=subject,
                        residual_corr=values['residual_corr'], cross_moment=values['residual_cross_moment']))
        need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 4 * 1024**3, 'Audit RSS cap')
    need(target_samples == 2935045 and cache_bytes == 167310109, 'Exact target/cache coverage')
    need(set(block_counts.values()) == {752}, 'All fifteen rules cover original752 blocks')
    people = []
    for (rule, subject), blocks in aggregates.items():
        row = next(v for v in protocol['rows'] if v['subject'] == subject)
        point = dict(rule=rule, subject=subject, story=row['story'], blocks=len(blocks))
        saved = people_table[(rule, subject)]
        need(int(saved['blocks']) == len(blocks), 'Person block count')
        for metric in ('r', 'MSE'):
            point[metric] = math.fsum(b[metric] for b in blocks) / len(blocks)
            compare('person_' + metric, point[metric], saved[metric])
        people.append(point)
    summaries = []
    for rule in block_counts:
        points = [v for v in people if v['rule'] == rule]
        need(len(points) == 49, 'Fixed49 person macro')
        point = dict(rule=rule)
        for metric in ('r', 'MSE'):
            point[metric] = math.fsum(v[metric] for v in points) / 49
            compare('rule_' + metric, point[metric], rule_table[(rule,)][metric])
        summaries.append(point)
        for story in {r['story'] for r in protocol['rows']}:
            selected = [v for v in points if v['story'] == story]
            saved = story_table[(rule, story)]
            need(int(saved['people']) == len(selected), 'Story people count')
            for metric in ('r', 'MSE'):
                compare('story_' + metric, math.fsum(v[metric] for v in selected) / len(selected), saved[metric])
    by_rule = {r['rule']: r for r in summaries}
    groups = {}
    for group in ('T', 'W', 'C', 'TT', 'WW'):
        names = [f'{group}{seed}' if group in ('T', 'W') else f'{group}_{seed}' for seed in SEEDS]
        groups[group] = {metric: math.fsum(by_rule[name][metric] for name in names) / 3 for metric in ('r', 'MSE')}
    paired = [dict(seed=seed, **{f'C_minus_{ref}_r': by_rule[f'C_{seed}']['r'] - by_rule[
        f'{ref}{seed}' if ref in ('T', 'W') else f'{ref}_{seed}']['r'] for ref in ('T', 'W', 'TT', 'WW')}) for seed in SEEDS]
    publish('COMPLETED.json', dict(passed=True, source_sha256=digest(Path(__file__)),
        protocol_sha256=PROTOCOL_SHA, source_completion_sha256=digest(ROOT / 'COMPLETED.json'),
        cache_records=49, original_target_sample_times=target_samples, cache_NPY_bytes=cache_bytes,
        single_blocks=4512, mixed_blocks=6768, person_rows=735, story_rows=75, rules=summaries,
        group_means=groups, fixed_paired_differences=paired, maximum_absolute_errors=maximum_errors,
        numeric_tolerance=TOL, people=people, CPU_seconds=time.process_time()-cpu0,
        elapsed_seconds=time.monotonic()-started, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        new_NN_calls=0, new_training_updates=0, source_EEG_reads=0, original_VAL_target_reads=49,
        new_selection=False, independent_test=False, scientific_goal_achieved=False))
    signal.alarm(0)
    print(json.dumps(dict(passed=True, groups=groups, differences=paired,
                         maximum_error=max(maximum_errors.values()))), flush=True)


if __name__ == '__main__':
    try:
        run()
    except BaseException as error:
        if OUT.exists() and not (OUT / 'FAILURE.json').exists():
            publish('FAILURE.json', dict(type=type(error).__name__, message=str(error)))
        raise
