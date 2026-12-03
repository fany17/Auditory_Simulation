"""D44 prospective independent cache/statistic audit and bounded model spots.

Only server2203; no optimization or full EEG replay. Production model is reused
only for the disclosed 12 selected/final saved-path checks, never scoring math.
"""
import argparse
from collections import defaultdict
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
HOME = Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT = BASE / 's03_long_window_joint_acoustics_20261203'
OUT = ROOT / 'coordinator_audit_v01'
OLD = BASE / 's03_seawave_seen_reference_20261106'
PYTHON = HOME / 's03_strong_baselines_20261013/env01/bin/python'
MASK = HOME / 's03_incremental_continuity_20261101/block_eligibility/val.json'
NORM = HOME / 's03_strong_baselines_20261015/transformer_available01/prepared/train_only_normalization.npz'
GPU = 'GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
SEEDS = (1024, 2026, 31415)
ROLES = ('L_E', 'L_EM')
CHECKS = 0
ERRORS = defaultdict(float)


def need(ok, message):
    global CHECKS
    CHECKS += 1
    if not ok:
        raise AssertionError(message)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stamp(p):
    s = Path(p).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def identity(pid=None):
    pid = os.getpid() if pid is None else pid
    p = Path('/proc') / str(pid)
    return dict(PID=pid, UID=p.stat().st_uid,
                startticks=int((p / 'stat').read_text().rsplit(')', 1)[1].split()[19]))


def write(p, value):
    p = Path(p)
    need(p.is_relative_to(OUT), 'Only independent audit outputs writable')
    with p.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def close(a, b, label, category='score', atol=2e-12, rtol=2e-11):
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label + ' shape/finite')
    error = np.abs(a - b)
    ERRORS[category] = max(ERRORS[category], float(error.max(initial=0)))
    need(bool(np.all(error <= atol + rtol * np.abs(b))), label)


def prepare(protocol_name):
    protocol = ROOT / protocol_name
    p = read(protocol)
    binding = ROOT / 'FORMAL_BINDING.json'
    need(read(binding)['protocol_sha256'] == sha(protocol), 'Prepared actual formal binding')
    need(not (ROOT / 'COMPLETED.json').exists(), 'Prospective freeze before full result')
    need(p['seeds'] == list(SEEDS) and p['roles'] == list(ROLES) and p['formal_updates'] == 1110960,
         'Only original six complete fits')
    inv = read(OLD / 'INVENTORY.json')
    model = [x for x in p['sources'] if Path(x).name == 'pub_01_s03_ss07_long_window_model.py']
    need(len(model) == 1, 'Exactly frozen model for disclosed spots')
    sources = [Path(__file__), Path(__file__).with_name('pub_01_s03_ss07_long_window_audit_core.py'),
               ROOT / 'COORDINATOR_AUDIT_PLAN.md', protocol, binding, MASK, NORM,
               OLD / 'INVENTORY.json', Path(model[0]), ROOT / 'FEATURE_MANIFEST.json', ROOT / 'TRAIN_TARGET_NORM.npz']
    OUT.mkdir(exist_ok=False)
    write(OUT / 'FROZEN.json', dict(protocol_path=str(protocol), protocol_sha256=sha(protocol),
          sources={str(x): sha(x) for x in sources}, model_source=model[0],
          spot_record=inv['phase_records']['val'][0]['record'], spot_start=0, spot_batch=8,
          maximum_NN_calls=12, maximum_NN_input_windows=96, arrays_read_at_prepare=0,
          score_atol=2e-12, score_rtol=2e-11, moments_atol=1e-9, moments_rtol=1e-10,
          feature_atol=2e-6, feature_relative_floor=1, NN_atol=1e-6, NN_rtol=1e-5,
          RSS_cap=8 * 1024**3, CUDA_cap=8 * 1024**3, wall_cap=1200, root_cap=64 * 1024**2,
          CPU_cores=[0, 1, 2, 3], optimizer_updates=0, full_EEG_replay=False))
    print(json.dumps(read(OUT / 'FROZEN.json')))


def bindings():
    f = read(OUT / 'FROZEN.json')
    for p, digest in f['sources'].items():
        need(sha(p) == digest, 'Actual independent bound source/input ' + p)
    p = read(f['protocol_path'])
    for name, digest in p['sources'].items():
        need(sha(name) == digest, 'Original frozen production source ' + name)
    for name, expected in p['inputs'].items():
        need(stamp(name) == expected, 'Original input stamp ' + name)
    return p, f


def features_and_stats(inv, core):
    import numpy as np
    m = read(ROOT / 'FEATURE_MANIFEST.json')
    need(len(m['features']) == 46 and m['target_stats_count'] == 24107520 and m['VAL_target_stats_fits'] == 0,
         'Original feature/statistic scope')
    bystory = {x['story']: x for x in m['features']}
    need(len(bystory) == 46, 'Unique original story features')
    for row in m['features']:
        need(stamp(row['path']) == row['stamp'] and sha(row['path']) == row['sha256'], 'Complete saved feature identity')
        need(stamp(row['original_path']) == row['original_stamp'], 'Once-hashed original audio unchanged')
        feature = np.load(row['path'], mmap_mode='r', allow_pickle=False)
        count = ((row['samples'] // 375 + 1) + 1) // 2
        need(feature.shape == (count, 10) and feature.dtype == np.float32 and np.isfinite(feature).all(), 'All46 Mel shape/dtype/finite')
    points = []
    for phase in ('train', 'val'):
        story = min(r['story'] for r in inv['phase_records'][phase])
        row = bystory[story]
        before = stamp(row['original_path'])
        with np.load(row['original_path'], allow_pickle=False) as archive:
            audio = archive['audio']
            need(audio.dtype == np.float32 and audio.shape == (row['samples'],) and int(archive['fs']) == 48000, 'Fixed real feature spot source')
        feature = np.load(row['path'], mmap_mode='r', allow_pickle=False)
        for k in (0, len(feature) // 2, len(feature) - 1):
            ref = core.frame_reference(audio, k)
            actual = feature[k]
            error = np.abs(actual.astype(np.float64) - ref.astype(np.float64))
            ERRORS['feature'] = max(ERRORS['feature'], float(error.max()))
            need(np.all(error <= 2e-6 * np.maximum(1, np.abs(ref))), 'Independent actual six-frame STFT/Mel/FIR check')
            points.append(dict(phase=phase, story=story, frame64=k, maximum_absolute_error=float(error.max())))
        need(stamp(row['original_path']) == before, 'Feature spot source unchanged during decode')
    stats = core.target_statistics(inv['phase_records']['train'], {s: r['path'] for s, r in bystory.items()})
    with np.load(ROOT / 'TRAIN_TARGET_NORM.npz', allow_pickle=False) as actual:
        need(int(actual['count']) == stats['count'] and np.array_equal(actual['constant'], stats['constant']), 'All original TRAIN-prefix weights and constant flags')
        close(actual['mean'], stats['mean'], 'Independent full TRAIN target mean', 'moment', 1e-9, 1e-10)
        close(actual['std'], stats['std'], 'Independent full TRAIN target std', 'moment', 1e-9, 1e-10)
    return stats, dict(feature_count=46, independent_audio_sources=2, independent_frame_checks=points,
                       TRAIN_statistics_points=stats['count'], VAL_statistics_fits=0, full_feature_reextraction=False)


def scored(saved, waves, rows, masks, targets, core, head=0):
    import numpy as np
    actual = {(x['record'], x['start']): x for x in saved['blocks']}
    need(len(actual) == len(saved['blocks']) == 752, 'Unique full original saved support')
    blocks = []
    for i, row in enumerate(rows):
        pred = waves[f'p{i:03}']
        need(pred.dtype == np.float64, 'Original stored FP64 physical cache dtype')
        pred = np.asarray(pred)
        if pred.ndim == 2:
            need(pred.shape == (3, row['common_samples']), 'Three physical cached branches')
            pred = pred[head]
        need(pred.shape == (row['common_samples'],) and np.isfinite(pred).all(), 'Full finite physical prediction')
        stop = ((row['common_samples'] - 192) // 96) * 96 + 191
        y = targets[row['envelope_path']]
        for b in masks[row['record']]:
            if not b['eligible']:
                continue
            lo, hi = max(1, b['start']), min(stop, b['start'] + 3840)
            got = actual[(row['record'], b['start'])]
            need(hi - lo == b['samples'] == got['samples'] and got['subject'] == row['subject'], 'Original positive mask and person coordinates')
            v = core.score(pred[lo:hi], y[lo:hi])
            for key in ('r', 'MSE'):
                close(v[key], got[key], 'Independent complete physical block ' + key)
            blocks.append(dict(v, subject=row['subject'], record=row['record'], start=b['start']))
    need(len(blocks) == 752, 'All original blocks independently scored')
    summary = core.aggregate(blocks)
    people = {x['subject']: x for x in saved['people']}
    need(len(people) == len(summary['people']) == 49, 'Full equal-person support')
    for row in summary['people']:
        got = people[row['subject']]
        need(row['blocks'] == got['blocks'], 'Actual block counts perperson')
        for key in ('r', 'MSE'):
            close(row[key], got[key], 'Independent person ' + key)
    for key in ('r', 'MSE'):
        close(summary[key], saved[key], 'Independent macro ' + key)
    return dict(r=summary['r'], MSE=summary['MSE'], blocks=752, people=49)


def history_checks(state, folder, done, seed):
    import numpy as np
    history = state['history']
    need(len(history) == done['epochs'] == 60 and state['updates'] == done['updates'] == 185160,
         'Exactly60 epochs and185160 optimizer steps')
    need(state['epoch'] == 60 and state['last_completed_epoch'] == 59 and state['next_step'] == 0, 'Terminal cursor after actual completed epoch')
    best, best_epoch, bad, lr = -math.inf, None, 0, 3e-4
    for epoch, row in enumerate(history):
        need(row == read(folder / f'EPOCH_{epoch:03}.json'), 'Full saved epoch trace identity')
        need(row['epoch'] == epoch and row['updates'] == (epoch + 1) * 3086 and row['windows'] == 24686, 'Complete no-early-stop passes')
        permutation = np.random.default_rng(np.random.SeedSequence([seed, 44, epoch])).permutation(24686)
        need(hashlib.sha256(permutation.tobytes()).hexdigest() == row['permutation_sha256'], 'Original paired-role window order')
        close(row['lr_used'], lr, 'Actual optimizer LR before epoch')
        r = row['VAL_r']
        need(math.isfinite(r) and math.isfinite(row['train_objective']), 'Finite genuine trace')
        if r > best:
            best, best_epoch, bad = r, epoch, 0
        else:
            bad += 1
        if bad > 2:
            candidate = max(lr * .5, 1e-7)
            if lr - candidate > 1e-8:
                lr = candidate
            bad = 0
        close(row['lr_next'], lr, 'Independent fixed Plateau transition')
        need(row['selected_epoch'] == best_epoch, 'Earliest strict best by envelope only')
        need(row['VAL'] == dict(records=49, calls=212, windows=1560, input_points=2995200), 'Every required VAL deployment budget')
    need(best_epoch == state['best_epoch'] == done['selected_epoch'], 'Final selected epoch')
    close(best, state['best_score'], 'Saved strict maximum')
    close(lr, state['optimizer']['param_groups'][0]['lr'], 'Final optimizer learning rate')
    sched = state['scheduler']
    need(sched['num_bad_epochs'] == bad and sched['last_epoch'] == 60 and sched['patience'] == 2, 'Saved scheduler actual terminal state')
    close(sched['best'], best, 'Scheduler best envelope metric')
    need(state['windows'] == done['windows'] == 1481160 and state['target_points'] == done['envelope_target_points'] == 2843827200, 'Actual supervised sample presentation budget')
    need(state['VAL'] == dict(records=2940, calls=12720, windows=93600, input_points=179712000), 'Full60-pass validation budget')


def state_equal(a, b, label):
    import torch
    need(a.keys() == b.keys(), label + ' keys')
    for key in a:
        need(torch.equal(a[key], b[key]) and bool(torch.isfinite(a[key]).all()), label + '/' + key)


def run():
    p, f = bindings()
    need(read(ROOT / 'COMPLETED.json')['passed'] and read(ROOT / 'EXIT.json')['exit_code'] == 0 and read(ROOT / 'SUPERVISOR_EXIT.json')['passed'], 'Actual complete original six-fit matrix')
    need(read(ROOT / 'FINALIZE_EXIT.json')['exit_code'] == 0 and read(ROOT / 'FINALIZE_EXIT.json')['true_Popen_wait'], 'Actual cached finalizer wait')
    need(sorted(os.sched_getaffinity(0)) == f['CPU_cores'] and os.environ['CUDA_VISIBLE_DEVICES'] == GPU, 'Own four-core/GPU binding')
    start, cpu = time.monotonic(), time.process_time()
    write(OUT / 'STARTED.json', dict(**identity(), protocol_sha256=f['protocol_sha256']))
    import numpy as np
    import torch
    import pub_01_s03_ss07_long_window_audit_core as core
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(f['CUDA_cap'] / torch.cuda.get_device_properties(0).total_memory)
    inv = read(OLD / 'INVENTORY.json')
    train, val = inv['phase_records']['train'], inv['phase_records']['val']
    stats, feature_receipt = features_and_stats(inv, core)
    masks = defaultdict(list)
    for b in read(MASK)['blocks']:
        if b['record'] in {x['record'] for x in val}:
            masks[b['record']].append(b)
    targets = {x['envelope_path']: np.load(x['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1) for x in val}
    spec = importlib.util.spec_from_file_location('d44_frozen_spot_model', f['model_source'])
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    first = val[0]
    need(first['record'] == f['spot_record'], 'Predefined spot record')
    raw = np.load(first['eeg_path'], mmap_mode='r', allow_pickle=False)
    raw = raw.T if raw.shape[0] == 64 else raw
    with np.load(NORM, allow_pickle=False) as norm:
        eeg = ((np.asarray(raw[:8 * 1920], dtype=np.float32) - norm['mean']) / norm['std']).astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(eeg.reshape(8, 1920, 64).transpose(0, 2, 1))).cuda()
    results, spots, chosen, initialization = [], [], {}, {}
    for role in ROLES:
        for seed in SEEDS:
            folder = ROOT / 'fits' / f'{role}_seed{seed}'
            done, exited = read(folder / 'COMPLETED.json'), read(folder / 'EXIT.json')
            need(done['passed'] and done['role'] == role and done['seed'] == seed and done['protocol_sha256'] == f['protocol_sha256'], 'Actual complete fit identity')
            need(exited['true_Popen_wait'] and exited['exit_code'] == 0 and all(exited[k] == v for k, v in done['process'].items()), 'Matching real worker exit0')
            need(done['old_test_reads'] == done['external_reads'] == 0 and done['fresh_only'] and not done['engineering_initializer_used'], 'Original fresh scope')
            need(done['formal_binding_sha256'] == sha(ROOT / 'FORMAL_BINDING.json'), 'Exact actual post-engineering binding')
            for name, key in [('CURRENT', 'CURRENT_sha256'), ('SELECTED', 'selected_sha256'), ('FINAL', 'final_sha256')]:
                need(sha(folder / (name + '.pt')) == done[key], 'Actual saved weight/state bytes')
            state = torch.load(folder / 'CURRENT.pt', map_location='cpu', weights_only=True)
            selected = torch.load(folder / 'SELECTED.pt', map_location='cpu', weights_only=True)
            final = torch.load(folder / 'FINAL.pt', map_location='cpu', weights_only=True)
            state_equal(state['best'], selected, 'Selected state')
            state_equal(state['model'], final, 'Final state')
            expected = 628131 if role == 'L_E' else 632001
            need(sum(q.numel() for q in final.values()) == done['parameters'] == expected, 'Actual full parameter count')
            need(len(state['optimizer']['state']) == len(final), 'All parameters had optimizer state')
            for value in state['optimizer']['state'].values():
                need(int(value['step']) == 185160, 'Actual perparameter185160 Adam updates')
                need(torch.isfinite(value['exp_avg']).all().item() and torch.isfinite(value['exp_avg_sq']).all().item() and (value['exp_avg_sq'] >= 0).all().item(), 'Finite actual Adam moments')
            need(set(state['RNG']) == {'python', 'numpy', 'torch', 'CUDA'}, 'Complete saved RNG materials; no continuation-equivalence claim')
            history_checks(state, folder, done, seed)
            need(done['Mel_scalar_targets'] == (28438272000 if role == 'L_EM' else 0), 'Distinct auxiliary-label cost')
            started = read(folder / 'STARTED.json')
            need(started['common_initial_sha256'] == done['common_initial_sha256'], 'Original paired initialization receipt')
            initialization[(role, seed)] = done['common_initial_sha256']
            caches = {}
            perfit = dict(role=role, seed=seed, selected_epoch=done['selected_epoch'])
            for label, weights, ckey, mkey in [('SELECTED', selected, 'best_cache', 'best_metrics'), ('FINAL', final, 'last_cache', 'last_metrics')]:
                cm = read(folder / (label + '_CACHE.json'))
                need(all(cm[k] == state[ckey][k] for k in state[ckey]), 'CURRENT cache descriptor')
                need(cm['epoch'] == (done['selected_epoch'] if label == 'SELECTED' else 59), 'Cache epoch bound to selected/final')
                need(sha(folder / cm['name']) == cm['sha256'] and (folder / cm['name']).stat().st_size == cm['bytes'], 'Actual complete cache SHA')
                need(cm['records'] == [dict(record=r['record'], key=f'p{i:03}', N=r['common_samples']) for i, r in enumerate(val)], 'Full original cache coordinate manifest')
                metrics = read(folder / (label + '_METRICS.json'))
                need(metrics == state[mkey], 'Saved score state binding')
                net = model.make(role, seed).cuda().eval()
                net.load_state_dict(weights, strict=True)
                with torch.no_grad():
                    output = net(x)
                with np.load(folder / cm['name'], allow_pickle=False) as waves:
                    need(set(waves.files) == {f'p{i:03}' for i in range(49)}, 'All and only original VAL cache records')
                    heads = ('fused', 'local', 'context') if label == 'SELECTED' else ('fused',)
                    for j, head in enumerate(heads):
                        v = scored(metrics['envelope'][head], waves, val, masks, targets, core, j)
                        perfit[label + '_' + head] = v
                    reconstructed = np.stack([output[h][0, 0].cpu().double().numpy() * stats['std'][0] + stats['mean'][0] for h in ('fused', 'local', 'context')])
                    close(reconstructed, waves['p000'][:, :1920], 'Predetermined saved-path first-window NN check', 'NN', 1e-6, 1e-5)
                spots.append(dict(role=role, seed=seed, state=label, record=first['record'], start=0, inspected_points=1920, actual_NN_windows=8, actual_NN_calls=1))
                caches[label] = cm
                del output, net
            manifest = read(folder / 'TRAIN_PREDICTION_MANIFEST.json')
            need(sha(manifest['path']) == manifest['sha256'] and stamp(manifest['path'])['bytes'] == manifest['bytes'], 'Whole required TRAIN prediction cache binding')
            affine = core.positive_affine(train, manifest['path'], manifest['segments'])
            status = read(folder / 'CALIBRATION_STATUS.json')
            need(affine['passed'] == status['valid'] == done['calibration_valid'], 'Original positive-affine acceptance, including failures')
            need(status['count'] == 24297126 and status['NN'] == dict(records=426, calls=1777, windows=12895, input_points=24758400), 'Exactly single selected TRAIN calibration deployment')
            perfit['calibration_valid'] = affine['passed']
            if affine['passed']:
                need(sha(folder / 'AFFINE.npz') == status['coefficient_sha256'], 'Actual TRAIN affine file')
                with np.load(folder / 'AFFINE.npz', allow_pickle=False) as got:
                    for key in ('a', 'b'):
                        close(float(got[key]), affine[key], 'Independent allTRAIN OLS ' + key, 'moment', 1e-9, 1e-10)
                    close(got['mean'], [affine['mean_prediction'], affine['mean_target']], 'Global TRAIN affine means', 'moment', 1e-9, 1e-10)
                    close(got['cross'][0, 0], affine['centered_xx'], 'Centered allTRAIN xx', 'moment', 1e-9, 1e-10)
                    close(got['cross'][0, 1], affine['centered_xy'], 'Centered allTRAIN xy', 'moment', 1e-9, 1e-10)
                    # Use bound production coefficients for strict score comparison;
                    # their independent two-pass audit was just performed above.
                    a, b = float(got['a']), float(got['b'])
                with np.load(folder / caches['SELECTED']['name'], allow_pickle=False) as wave:
                    calibrated = {key: a * wave[key][0] + b for key in wave.files}
                v = scored(read(folder / 'CALIBRATED_SELECTED_METRICS.json'), calibrated, val, masks, targets, core)
                close(v['r'], perfit['SELECTED_fused']['r'], 'Positive TRAIN affine preserves macro r')
                chosen[(role, seed)] = calibrated
                perfit['calibrated'] = v
            else:
                chosen[(role, seed)] = None
            results.append(perfit)
            del state, selected, final
    for seed in SEEDS:
        need(initialization[('L_E', seed)] == initialization[('L_EM', seed)], 'All three roles share intended common initial weights')
    ensembles = []
    published = {v['rule']: v for v in read(ROOT / 'ENSEMBLE_SUMMARY.json')['rules']}
    for role in ROLES:
        valid = all(chosen[(role, seed)] is not None for seed in SEEDS)
        row = published[role + '_3SEED']
        need(row['available'] == valid, 'No posthoc member exclusion after calibration failure')
        if not valid:
            ensembles.append(dict(rule=role + '_3SEED', available=False))
            continue
        wave = {f'p{i:03}': np.add.reduce([chosen[(role, seed)][f'p{i:03}'] for seed in SEEDS]) / 3 for i in range(49)}
        need(sha(ROOT / row['cache']['name']) == row['cache']['sha256'], 'Fixed ensemble cache bytes')
        with np.load(ROOT / row['cache']['name'], allow_pickle=False) as stored:
            need(set(stored.files) == set(wave), 'Complete ensemble support')
            for key in wave:
                close(wave[key], stored[key], 'Fixed1/3 physical waveform ensemble')
        v = scored(read(ROOT / (role + '_3SEED_METRICS.json')), wave, val, masks, targets, core)
        close(v['r'], row['r'], 'Published fixed ensemble macro r')
        close(v['MSE'], row['MSE'], 'Published fixed ensemble macro MSE')
        ensembles.append(dict(rule=role + '_3SEED', available=True, **v))
    need(len(spots) == 12, 'Exactly bounded12 calls/96 original first-batch windows')
    receipt = dict(passed=True, protocol_sha256=f['protocol_sha256'], checks=CHECKS,
                   maximum_absolute_errors=dict(ERRORS), features=feature_receipt, fits=results, ensembles=ensembles,
                   NN_spots=spots, actual_NN_calls=12, actual_NN_input_windows=96,
                   selected_final_fused_blocks=9024, selected_branch_additional_blocks=9024,
                   optimizer_updates=0, TRAIN_OLS_independent_recomputations=6, VAL_calibration_fits=0,
                   full_EEG_replay=False, all_intermediate_weights_replayed=False,
                   production_model_reused_only_for_NN_spots=True,
                   wall_seconds=time.monotonic() - start, CPU_seconds=time.process_time() - cpu,
                   RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                   CUDA_reserved=torch.cuda.max_memory_reserved(), process=identity())
    need(receipt['RSS_peak'] <= f['RSS_cap'] and receipt['CUDA_reserved'] <= f['CUDA_cap'], 'Audit actual resource bounds')
    write(OUT / 'COMPLETED.json', receipt)
    print(json.dumps(receipt))


def launch():
    _, f = bindings()
    need(not (OUT / 'PROCESS.json').exists(), 'Only one audit launch')
    need(read(ROOT / 'COMPLETED.json')['passed'] and read(ROOT / 'EXIT.json')['exit_code'] == 0, 'Complete original matrix before audit')
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True, timeout=10)
    need(not any(line.startswith(GPU) for line in clients.splitlines()), 'Audit GPU currently unoccupied')
    env = os.environ | {'CUDA_VISIBLE_DEVICES': GPU, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1'}
    start = time.monotonic()
    with (OUT / 'worker.log').open('xb') as log:
        child = subprocess.Popen([str(PYTHON), str(Path(__file__)), 'run'], env=env, stdout=log, stderr=subprocess.STDOUT)
    ident = identity(child.pid)
    write(OUT / 'PROCESS.json', ident)
    try:
        code = child.wait(timeout=f['wall_cap'])
    except BaseException:
        if child.poll() is None:
            child.terminate()
        try:
            code = child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            code = child.wait()
        write(OUT / 'EXIT.json', dict(**ident, exit_code=code, true_Popen_wait=True, supervisor_error=traceback.format_exc(), wall_seconds=time.monotonic() - start))
        raise
    write(OUT / 'EXIT.json', dict(**ident, exit_code=code, true_Popen_wait=True, wall_seconds=time.monotonic() - start))
    need(code == 0 and read(OUT / 'COMPLETED.json')['passed'], 'Independent original audit failed; preserve evidence')
    print(json.dumps(read(OUT / 'EXIT.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'launch', 'run'])
    parser.add_argument('--protocol', default='PROTOCOL_V01.json')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.protocol)
    elif args.action == 'launch':
        launch()
    else:
        os.sched_setaffinity(0, [0, 1, 2, 3])
        try:
            run()
        except BaseException:
            write(OUT / 'FAILURE.json', dict(error=traceback.format_exc(), process=identity()))
            raise
