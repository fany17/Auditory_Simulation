"""Independent D32 zero-initialized K derivative check, using covariance identities.

Server-only existing TRAIN caches. No production imports, gates, fit, or VAL.
Verifies the scalar direction that may justify the next objective experiment.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

BASE = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT = BASE / 's03_reliability_gradient_diagnostic_20261130'
OUT = ROOT / 'coordinator_kcheck_v01'
OLD = BASE / 's03_reliability_fusion_20261130'
TOL = 1e-10


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def save(name, obj):
    with (OUT / name).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def run():
    start, cpu = time.monotonic(), time.process_time()
    completed, exit_state = read(ROOT / 'COMPLETED.json'), read(ROOT / 'EXIT.json')
    assert completed['passed'] and exit_state['exit_code'] == 0 and exit_state['true_Popen_wait']
    assert not OUT.exists(), 'No automatic retry or overwrite'
    OUT.mkdir()
    save('STARTED.json', dict(source_sha256=digest(Path(__file__)), tolerance=TOL,
         production_completion_sha256=digest(ROOT / 'COMPLETED.json'),
         real_expert_NN_calls=0, optimizer_updates=0, VAL_array_reads=0))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120 seconds')))
    signal.alarm(120)
    refs = read(ROOT / 'SERVER_GRADIENTS.json')['states']
    with (ROOT / 'OBJECTIVE_GRADIENTS.csv').open() as f:
        scores = list(csv.DictReader(f))
    maximum = 0.0
    rows, cache_reads = [], 0
    for seed in (1024, 2026, 31415):
        metadata = read(OLD / f'CACHE_seed{seed}.json')
        values = {512: [], 3840: []}
        for meta in metadata:
            for key in ('waves', 'valid'):
                assert digest(Path(meta[key + '_path'])) == meta[key + '_sha256']
            wave = np.load(meta['waves_path'], mmap_mode='r', allow_pickle=False)
            mask = np.load(meta['valid_path'], allow_pickle=False)
            cache_reads += 1
            for frame in (512, 3840):
                for begin in range(0, len(wave) - frame + 1, frame):
                    valid = mask[begin:begin + frame]
                    t, w, y = wave[begin:begin + frame][valid, :3].T
                    n = len(y)
                    assert n >= 2
                    p, d = (t + w) / 2, t - w
                    pc, dc, yc = p - p.mean(), d - d.mean(), y - y.mean()
                    vp, vy = np.mean(pc * pc), np.mean(yc * yc)
                    cpy, cdy, cpd = np.mean(pc * yc), np.mean(dc * yc), np.mean(pc * dc)
                    mse = np.mean((p - y) ** 2)
                    gm = .25 * np.mean((p - y) * d)
                    defined = vp > 0 and vy > 0
                    if defined:
                        sd = np.sqrt(vp * vy)
                        r = cpy / sd
                        gp = -.125 * (cdy - cpy * cpd / vp) / sd
                    else:
                        r, gp = np.nan, np.nan
                    if n * np.sqrt(vp * vy) <= 1e-5:
                        rc = n * cpy / 1e-5
                        gpc = -.125 * n * cdy / 1e-5
                    else:
                        rc, gpc = r, gp
                    values[frame].append((meta['subject'], n, mse, 1 - rc, gm, gpc,
                                          1 - r, gp, defined))
        cases = {}
        data = np.array([r[1:8] for r in values[512]], dtype=np.float64)
        batches, weights = [], []
        for first in range(0, len(data), 64):
            batch = data[first:first + 64]
            points = batch[:, 0]
            batches.append([np.average(batch[:, 1], weights=points), batch[:, 2].mean(),
                            np.average(batch[:, 3], weights=points), batch[:, 4].mean()])
            weights.append(len(batch))
        cases['BATCH_STEP512'] = np.mean(batches, axis=0)
        cases['BATCH_WINDOW512'] = np.average(batches, axis=0, weights=weights)
        for frame, physical, name in (
            (512, False, 'PERSON_WINDOW512'),
            (3840, False, 'PERSON_BLOCK3840_CLAMP'),
            (3840, True, 'PERSON_BLOCK3840_PHYSICAL_DEFINED'),
        ):
            persons = []
            for subject in sorted({r[0] for r in values[frame]}):
                sample = [r for r in values[frame] if r[0] == subject]
                # Do not silently compare physical metrics on changed support.
                assert not physical or all(r[8] for r in sample), 'Undefined physical domain needs explicit separate review'
                indices = (2, 6, 4, 7) if physical else (2, 3, 4, 5)
                persons.append([np.mean([r[i] for r in sample]) for i in indices])
            assert len(persons) == 49
            cases[name] = np.mean(persons, axis=0)
        assert len(values[512]) == 33531 and len(values[3840]) == 4334
        for name, actual in cases.items():
            ref = next(r for r in refs if r['seed'] == seed and r['arm'] == 'K'
                       and r['state'] == 'initial' and r['method'] == name)
            expected = np.array([ref['gM'][0], ref['gP'][0]])
            score = next(r for r in scores if int(r['seed']) == seed and r['arm'] == 'K'
                         and r['state'] == 'initial' and r['method'] == name)
            delta = max(float(np.max(np.abs(actual[2:] - expected))),
                        abs(float(actual[0]) - float(score['MSE'])),
                        abs(float(actual[1]) - float(score['one_minus_r'])))
            maximum = max(maximum, delta)
            assert delta <= TOL, (seed, name, delta)
            rows.append(dict(seed=seed, method=name, MSE=float(actual[0]), r=float(1 - actual[1]),
                dMSE_db=float(actual[2]), dPearsonLoss_db=float(actual[3]),
                hybrid_derivative=float(.8 * actual[2] + .2 * actual[3]),
                maximum_gradient_difference=delta))
    signal.alarm(0)
    assert cache_reads == 915
    save('COMPLETED.json', dict(passed=True, source_sha256=digest(Path(__file__)),
        tolerance=TOL, maximum_gradient_difference=maximum, checked_K_initial_rows=len(rows),
        TRAIN_cache_records=cache_reads, rows=rows,
        method='Independent centered covariance identities; d alpha/db = 1/8 at zero',
        CPU_seconds=time.process_time() - cpu, elapsed_seconds=time.monotonic() - start,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        real_expert_NN_calls=0, optimizer_updates=0, VAL_array_reads=0, final_gate_file_reads=0))
    print(json.dumps(dict(passed=True, maximum_gradient_difference=maximum, rows=len(rows))), flush=True)


if __name__ == '__main__':
    try:
        run()
    except BaseException as error:
        if OUT.exists() and not (OUT / 'FAILURE.json').exists():
            save('FAILURE.json', dict(type=type(error).__name__, message=str(error)))
        raise
