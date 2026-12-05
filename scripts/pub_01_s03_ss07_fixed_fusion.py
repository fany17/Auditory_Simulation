"""D30: nine predetermined equal mixtures, existing personal models, zero fitting.

Only server2203 public VAL. freeze/supervise use stdlib only. Numeric imports in
run occur after inherited four-core affinity has been checked. No retry/resume.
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

BASE = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME = Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT = BASE / 's03_fixed_fusion_diagnostic_20261130'
TROOT = BASE / 's03_personal_transformer_control_20261118'
WROOT = BASE / 's03_seawave_seen_reference_20261106'
MASK = HOME / 's03_incremental_continuity_20261101/block_eligibility/val.json'
PYTHON = HOME / 's03_strong_baselines_20261013/env01/bin/python'
SEEDS = [1024, 2026, 31415]
COLS = ['T1024', 'T2026', 'T31415', 'W1024', 'W2026', 'W31415', 'target']
GPU = 'GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
LIMITS = dict(wall_seconds=1800, RSS_bytes=16*1024**3, CUDA_bytes=8*1024**3,
              root_bytes=2*1024**3, cache_bytes=256*1024**2, SATA_reserve_bytes=64*1024**3)


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def stamp(p):
    s = Path(p).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def write(p, obj):
    p = Path(p)
    need(p.is_relative_to(ROOT), 'Only new D30 root writable')
    with p.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def identity(pid=None):
    pid = pid or os.getpid()
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, uid=Path(f'/proc/{pid}').stat().st_uid,
                startticks=int(fields[19]), affinity=sorted(os.sched_getaffinity(pid)))


def rules():
    out = []
    for i, seed in enumerate(SEEDS):
        j = (i+1) % 3
        for group, a, b in [('C', i, i+3), ('TT', i, j), ('WW', i+3, j+3)]:
            out.append(dict(rule=f'{group}_{seed}', group=group, seed=seed,
                            columns=[a, b], weights=[0.5, 0.5]))
    return out


def freeze():
    need(not ROOT.exists(), 'Never overwrite or rerun an existing D30 root')
    inv = read(TROOT/'INPUTS.json'); rows = inv['phases']['val']
    mask = read(MASK)
    need(len(rows) == 49 and mask['eligible_blocks'] == 752 and not mask['test_read'], 'Frozen cohort')
    need([r['record'] for r in rows] == mask['records'], 'Exact record order')
    calls_t = windows_t = retained_t = calls_w = times_w = 0
    for row in rows:
        n, off = row['common_samples'], row['offset']
        count = (n-192)//96+1
        for start in range(off//64*64, off+count, 64):
            calls_t += 1; windows_t += min(64, inv['VAL_native_windows']-start)
        retained_t += count
        for a in range(0, n, 4096):
            calls_w += 1; times_w += min(n, a+4096+124)-max(0, a-124)
    counts = dict(T_model_records=147, W_model_records=147,
                  T_native_windows=3*windows_t, T_retained_windows=3*retained_t,
                  T_forward_calls=3*calls_t, W_forward_calls=3*calls_w,
                  W_input_sample_times=3*times_w, optimizer_updates=0,
                  original_single_blocks=6*752, mixed_blocks=9*752)
    need(counts['T_native_windows'] == 100524 and counts['T_forward_calls'] == 1572,
         'Independent T geometry agrees with immutable prediction source')
    need(counts['W_forward_calls'] == 2256 and counts['W_input_sample_times'] == 9328167,
         'Independent core4096/halo124 geometry')
    assets = {str(Path(__file__).resolve()): sha(__file__), str(MASK): sha(MASK),
              str(TROOT/'INPUTS.json'): sha(TROOT/'INPUTS.json')}
    # Bind production code and all fixed transforms, including the original
    # native network source; raw scientific payloads use existing path/stamps.
    for p, digest in inv['assets'].items():
        need(sha(p) == digest, 'D29 frozen asset unchanged: '+p)
        assets[p] = digest
    for p in [TROOT/'input/pub_01_s03_ss07_personal_transformer_core.py',
              WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_model.py',
              WROOT/'input_v04/pub_01_s03_ss07_seawave_seen_data.py',
              TROOT/'report01/BLOCKS.csv', WROOT/'report01/BLOCKS.csv',
              TROOT/'report01/PEOPLE.csv', WROOT/'report01/PEOPLE.csv']:
        assets[str(p)] = sha(p)
    models = []
    for row in rows:
        for architecture, base in [('T', TROOT), ('W', WROOT)]:
            for seed in SEEDS:
                d = (base/f'fits/seed{seed}'/row['subject'] if architecture == 'T'
                     else base/f'formal/seed{seed}/personal'/row['subject'])
                receipt = read(d/'COMPLETED.json'); p = d/'SELECTED.pt'
                digest = receipt['selected_checkpoint_sha256' if architecture == 'T' else 'selected_sha256']
                need(sha(p) == digest, 'Existing selected checkpoint binding')
                assets[str(p)] = digest; assets[str(d/'COMPLETED.json')] = sha(d/'COMPLETED.json')
                models.append(dict(subject=row['subject'], record=row['record'],
                                   column=architecture+str(seed), seed=seed,
                                   path=str(p), sha256=digest,
                                   original_selected_epoch=receipt['selected_epoch']))
    inputs = {}
    for row in rows:
        for key in ['eeg_path', 'envelope_path']:
            p = row[key]; need(stamp(p) == inv['inputs'][p], 'Existing VAL payload stamp')
            inputs[p] = stamp(p)
    samples = sum(r['common_samples'] for r in rows)
    cache_bytes = samples*(7*8+1)+49*2*128
    need(cache_bytes < LIMITS['cache_bytes'] and shutil.disk_usage(BASE).free > LIMITS['SATA_reserve_bytes'], 'Storage budget')
    ROOT.mkdir(mode=0o700); (ROOT/'cache').mkdir(mode=0o700)
    protocol = dict(task='PUB-01-S03_SS07', run='D30', patient_data='FORBIDDEN',
        old_test_external_reads=0, new_fits=0, rows=rows, models=models, rules=rules(),
        cache=dict(columns=COLS, waves_dtype='float64', waves_order='C',
                   waves_shape='[common_samples,7]', valid_dtype='bool',
                   valid_definition='original sum(native192 Hann)>1e-8',
                   block_width=3840, score_eligible='original mask, no reselection',
                   expected_npy_bytes=cache_bytes, total_record_samples=samples),
        assets=assets, inputs=inputs, expected=counts, limits=LIMITS,
        cpu_affinity=sorted(os.sched_getaffinity(0))[:4], GPU=GPU,
        precision=dict(native='FP32', Ccap_Hann_scoring_cache='FP64',
                       matmul_TF32=False, cudnn_TF32=True),
        score_tolerance=1e-4, algebra_tolerance=1e-10,
        aggregation='eligible blocks arithmetic mean within person, then fixed49 mean',
        source_sha256=sha(__file__), source_path=str(Path(__file__).resolve()),
        scientific_status='REPEATED_SEEN_PERSON_DEVELOPMENT; ORDINARY_ENSEMBLE_DIAGNOSTIC')
    write(ROOT/'PROTOCOL_V01.json', protocol)
    write(ROOT/'FROZEN.json', dict(protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),
                                  source_sha256=sha(__file__), zero_NN=True, zero_fit=True))
    print(json.dumps(dict(root=str(ROOT), expected=counts, cache_npy_bytes=cache_bytes,
                         protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'))), flush=True)


def supervise():
    p = read(ROOT/'PROTOCOL_V01.json')
    need(sha(__file__) == p['source_sha256'], 'Frozen runner')
    os.sched_setaffinity(0, p['cpu_affinity'])
    need(len(os.sched_getaffinity(0)) == 4, 'Four CPU cores before child Python imports')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=p['GPU'], OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
               PYTHONDONTWRITEBYTECODE='1')
    started = time.monotonic()
    write(ROOT/'SUPERVISOR_STARTED.json', dict(process=identity(), source_sha256=sha(__file__)))
    with (ROOT/'RUN.log').open('x') as log:
        child = subprocess.Popen([str(PYTHON), '-B', str(Path(__file__).resolve()), 'run'],
                                  stdout=log, stderr=subprocess.STDOUT, env=env)
        write(ROOT/'CHILD_PROCESS.json', identity(child.pid))
        try:
            exit_code = child.wait(timeout=1860)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                exit_code = child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill(); exit_code = child.wait()
    write(ROOT/'EXIT.json', dict(exit_code=exit_code, true_Popen_wait=True,
                                 elapsed_seconds=time.monotonic()-started,
                                 child=read(ROOT/'CHILD_PROCESS.json')))
    return exit_code


def csv_write(name, rows):
    with (ROOT/name).open('x', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


def run():
    p = read(ROOT/'PROTOCOL_V01.json')
    need(sorted(os.sched_getaffinity(0)) == p['cpu_affinity'], 'Affinity before numeric imports')
    need(sha(__file__) == p['source_sha256'], 'Frozen runner bytes')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('D30 1800s budget')))
    signal.alarm(p['limits']['wall_seconds'])
    started = time.monotonic(); cpu0 = time.process_time()
    write(ROOT/'STARTED.json', dict(process=identity(), source_sha256=sha(__file__),
          protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'), numeric_libraries_imported=False))
    import numpy as np
    import torch
    torch.set_num_threads(4)
    core = module('d30_immutable_d29_core', TROOT/'input/pub_01_s03_ss07_personal_transformer_core.py')
    sys.path.insert(0, str(WROOT/'input_v04'))
    import pub_01_s03_ss07_seawave_seen_model as sw
    core.configure(1024, 'cuda:0')
    device = 'cuda:0'
    masks = read(MASK)['blocks']; by_record = {}
    for b in masks: by_record.setdefault(b['record'], []).append(b)
    for path, digest in p['assets'].items(): need(sha(path) == digest, 'Frozen asset: '+path)
    for path, info in p['inputs'].items(): need(stamp(path) == info, 'VAL payload identity')

    def corr(a, b):
        x, y = a-a.mean(), b-b.mean(); d = math.sqrt(float(x@x)*float(y@y))
        need(d > 0, 'Defined Pearson'); return float(x@y)/d

    def pair_stats(a, b, y):
        mix = .5*a+.5*b; ea, eb = a-y, b-y
        mse_a, mse_b, cross = float(ea@ea/len(y)), float(eb@eb/len(y)), float(ea@eb/len(y))
        mse = float(np.mean((mix-y)**2)); r = corr(mix, y)
        ca, cb, cy = a-a.mean(), b-b.mean(), y-y.mean()
        cov_ay, cov_by, cov_ab = float(ca@cy/len(y)), float(cb@cy/len(y)), float(ca@cb/len(y))
        va, vb, vy = float(ca@ca/len(y)), float(cb@cb/len(y)), float(cy@cy/len(y))
        from_moments = (cov_ay+cov_by)/math.sqrt((va+vb+2*cov_ab)*vy)
        mse_error = abs(mse-.25*(mse_a+mse_b+2*cross))
        r_error = abs(r-from_moments)
        need(mse_error <= 1e-10 and r_error <= 1e-10, 'Fixed mixture algebra')
        return dict(r=r, MSE=mse, residual_cross_moment=cross,
                    residual_corr=corr(ea, eb), prediction_corr=corr(a, b),
                    MSE_a=mse_a, MSE_b=mse_b, mean_a=float(a.mean()), mean_b=float(b.mean()),
                    mean_y=float(y.mean()), variance_a=va, variance_b=vb, variance_y=vy,
                    covariance_ab=cov_ab, covariance_ay=cov_ay, covariance_by=cov_by,
                    MSE_identity_error=mse_error, Pearson_moment_error=r_error)

    synthetic = pair_stats(np.array([1., -2., 3., 4., .5]),
                           np.array([2., 1., -.5, 3., -1.]), np.array([.1, .4, 1., -1., .3]))
    write(ROOT/'SYNTHETIC_ARITHMETIC.json', dict(passed=True, NN_calls=0, statistics=synthetic))
    refs = {}
    for architecture, root, field, value in [('T', TROOT, 'role', 'Transformer_personal'),
                                            ('W', WROOT, 'stage', 'personal')]:
        with (root/'report01/BLOCKS.csv').open() as f:
            for r in csv.DictReader(f):
                if r[field] == value:
                    refs[architecture+str(r['seed']), r['subject'], int(r['start'])] = r
    need(len(refs) == 4512, 'All original single-model blocks')
    signals = core.Signals(device)
    networks = {s:core.Strong(s, device).eval() for s in SEEDS}
    waves = {s:sw.model(.65).to(device).eval() for s in SEEDS}
    counters = dict(T_model_records=0, W_model_records=0, T_native_windows=0,
                    T_retained_windows=0, T_forward_calls=0, W_forward_calls=0,
                    W_input_sample_times=0, optimizer_updates=0,
                    original_single_blocks=0, mixed_blocks=0)
    singles, mixtures, cache_manifest, inference_costs = [], [], [], []
    max_r = max_mse = 0.

    def guard():
        need(time.monotonic()-started <= LIMITS['wall_seconds'], 'Wall budget')
        need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= LIMITS['RSS_bytes'], 'RSS budget')
        need(torch.cuda.max_memory_reserved() <= LIMITS['CUDA_bytes'], 'CUDA reserved budget')
        need(shutil.disk_usage(ROOT).free >= LIMITS['SATA_reserve_bytes'], 'SATA reserve')
        need(sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file()) <= LIMITS['root_bytes'], 'Root budget')
        need(sum(x.stat().st_size for x in (ROOT/'cache').iterdir()) <= LIMITS['cache_bytes'], 'Cache budget')

    for index, row in enumerate(p['rows']):
        subject, n = row['subject'], row['common_samples']
        selected = [m for m in p['models'] if m['subject'] == subject]
        matrix = np.empty((n, 7), dtype=np.float64)
        matrix[:, 6] = np.asarray(signals.raw(row)[1], dtype=np.float64)
        keep = None
        x, _ = signals.get(row)
        for column in range(6):
            m = next(m for m in selected if m['column'] == COLS[column]); seed = m['seed']
            wall0, cp0 = time.monotonic(), time.process_time()
            with torch.no_grad():
                checkpoint = torch.load(m['path'], map_location='cpu', weights_only=True)
                if column < 3:
                    net = networks[seed]; net.network.load_state_dict(checkpoint['model'], strict=True)
                    pred, costs = core.predict_record(net, signals, row)
                    wave, support = core.fuse_numpy(pred, row)
                    if keep is None: keep = support
                    need(np.array_equal(keep, support), 'Same Hann support across three T models')
                    counters['T_model_records'] += 1
                    counters['T_native_windows'] += costs['native192_windows']
                    counters['T_retained_windows'] += costs['retained_native192_windows']
                    counters['T_forward_calls'] += costs['native_forward_batches']
                else:
                    net = waves[seed]; net.load_state_dict(checkpoint, strict=True)
                    wc = dict(forward_calls=0, input_sample_times=0)
                    def count(length):
                        wc['forward_calls'] += 1; wc['input_sample_times'] += length
                    wave = sw.continuous(net, x.T.contiguous(), call=count)
                    counters['W_model_records'] += 1
                    counters['W_forward_calls'] += wc['forward_calls']
                    counters['W_input_sample_times'] += wc['input_sample_times']
                    costs = wc
                need(wave.shape == (n,) and np.isfinite(wave).all(), 'Full physical prediction')
                matrix[:, column] = wave
            torch.cuda.synchronize()
            inference_costs.append(dict(subject=subject, column=COLS[column],
                  elapsed_seconds=time.monotonic()-wall0, CPU_seconds=time.process_time()-cp0,
                  **costs))
            del checkpoint
            guard()
        blocks = by_record[row['record']]
        for b in blocks:
            if not b['eligible']: continue
            a, z = b['start'], b['start']+3840
            valid = keep[a:z]
            need(int(valid.sum()) == b['samples'], 'Original exact block support')
            data = matrix[a:z][valid]; y = data[:, 6]
            common = dict(subject=subject, record=row['record'], story=row['story'],
                          source_family=row['source_family'], start=a, samples=len(y))
            for col in range(6):
                s = dict(**common, rule=COLS[col], r=corr(data[:, col], y),
                         MSE=float(np.mean((data[:, col]-y)**2)))
                old = refs[COLS[col], subject, a]
                need(int(old['samples']) == len(y) and old['record'] == row['record'], 'Old score block binding')
                dr, dm = abs(s['r']-float(old['r'])), abs(s['MSE']-float(old['MSE']))
                # Emit mismatch evidence before applying the immutable gate.
                if max(dr, dm) > p['score_tolerance']:
                    write(ROOT/'SINGLE_SCORE_FAILURE.json', dict(actual=s, original=old, delta_r=dr, delta_MSE=dm))
                need(max(dr, dm) <= p['score_tolerance'], 'Original 1e-4 single-model block gate')
                max_r, max_mse = max(max_r, dr), max(max_mse, dm)
                s.update(original_r=float(old['r']), original_MSE=float(old['MSE']),
                         absolute_r_difference=dr, absolute_MSE_difference=dm)
                singles.append(s); counters['original_single_blocks'] += 1
            for rule in p['rules']:
                ca, cb = rule['columns']
                mixtures.append(dict(**common, rule=rule['rule'], group=rule['group'],
                         seed=rule['seed'], column_a=COLS[ca], column_b=COLS[cb],
                         **pair_stats(data[:, ca], data[:, cb], y)))
                counters['mixed_blocks'] += 1
        wp, vp = ROOT/f'cache/{subject}_waves.npy', ROOT/f'cache/{subject}_valid.npy'
        for path, array in [(wp, matrix), (vp, keep)]:
            with path.open('xb') as f: np.save(f, array, allow_pickle=False)
        meta = dict(subject=subject, record=row['record'], story=row['story'],
                    source_family=row['source_family'], samples=n, columns=COLS,
                    waves_path=str(wp), waves_sha256=sha(wp), valid_path=str(vp), valid_sha256=sha(vp),
                    source_payload_stamps={row[k]:p['inputs'][row[k]] for k in ['eeg_path','envelope_path']},
                    models=selected, blocks=[dict(**b, stop=b['start']+3840) for b in blocks])
        write(ROOT/f'cache/{subject}_MANIFEST.json', meta); cache_manifest.append(meta)
        signals.cache.clear(); del x, matrix
        guard()
        print(json.dumps(dict(completed_people=index+1, subject=subject, counters=counters)), flush=True)
    need(counters == p['expected'], 'Exact frozen once-per-model full-record NN budget')
    people = []
    for rule in COLS[:6]+[r['rule'] for r in p['rules']]:
        data = singles if rule in COLS[:6] else mixtures
        for row in p['rows']:
            bs = [b for b in data if b['rule'] == rule and b['subject'] == row['subject']]
            people.append(dict(rule=rule, subject=row['subject'], story=row['story'],
                         source_family=row['source_family'], blocks=len(bs),
                         r=float(np.mean([b['r'] for b in bs])), MSE=float(np.mean([b['MSE'] for b in bs]))))
    summary = []
    for rule in COLS[:6]+[r['rule'] for r in p['rules']]:
        data = [x for x in people if x['rule'] == rule]
        need(len(data) == 49, 'Fixed49 macro aggregation')
        summary.append(dict(rule=rule, people=49, r=float(np.mean([x['r'] for x in data])),
                            MSE=float(np.mean([x['MSE'] for x in data]))))
    stories = []
    for rule in [x['rule'] for x in summary]:
        for story in sorted({x['story'] for x in p['rows']}):
            data = [x for x in people if x['rule'] == rule and x['story'] == story]
            stories.append(dict(rule=rule, story=story, people=len(data),
                           r=float(np.mean([x['r'] for x in data])), MSE=float(np.mean([x['MSE'] for x in data]))))
    csv_write('SINGLE_BLOCKS.csv', singles); csv_write('MIXED_BLOCKS.csv', mixtures)
    csv_write('PEOPLE.csv', people); csv_write('RULES.csv', summary); csv_write('STORIES.csv', stories)
    # Architecture-specific cost rows have different columns; JSON preserves them.
    write(ROOT/'INFERENCE_COSTS.json', inference_costs)
    write(ROOT/'CACHE_MANIFEST.json', dict(columns=COLS, records=cache_manifest,
          bytes=sum(x.stat().st_size for x in (ROOT/'cache').iterdir()), never_download=True))
    guard()
    for path, info in p['inputs'].items(): need(stamp(path) == info, 'End VAL payload stamps')
    write(ROOT/'COMPLETED.json', dict(passed=True, process=identity(),
          protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'), source_sha256=sha(__file__),
          counters=counters, rules=summary, original_single_max_r_difference=max_r,
          original_single_max_MSE_difference=max_mse,
          MSE_identity_max_error=max(x['MSE_identity_error'] for x in mixtures),
          Pearson_moment_max_error=max(x['Pearson_moment_error'] for x in mixtures),
          elapsed_seconds=time.monotonic()-started, CPU_seconds=time.process_time()-cpu0,
          peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          peak_CUDA_reserved=torch.cuda.max_memory_reserved(),
          peak_CUDA_allocated=torch.cuda.max_memory_allocated(),
          cache_bytes=sum(x.stat().st_size for x in (ROOT/'cache').iterdir()),
          root_bytes_before_receipt=sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file()),
          old_test_external_reads=0, new_fits=0, optimizer_updates=0))
    signal.alarm(0)


if __name__ == '__main__':
    need(len(sys.argv) == 2 and sys.argv[1] in ['freeze', 'supervise', 'run'], 'Explicit D30 action')
    try:
        result = globals()[sys.argv[1]]()
    except BaseException as error:
        if sys.argv[1] == 'run' and ROOT.exists() and not (ROOT/'FAILURE.json').exists():
            write(ROOT/'FAILURE.json', dict(type=type(error).__name__, message=str(error), process=identity()))
        raise
    sys.exit(result or 0)
