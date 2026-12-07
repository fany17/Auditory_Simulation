"""D29 complete selected-weight replay using independent inference and scoring.

Uses direct functional Transformer inference, independent NumPy readout/Hann/
metrics, and the already frozen 147 selected states. The historical model class
is imported only for two synthetic implementation checks, never real inference.
No optimization, new selection, external data, or old test payload access.
"""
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

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')
OUT = ROOT / 'coordinator_full_replay_v02'
PROTOCOL = 'a3b8147de984afa4b01fd5f87e3ae8549ca882e9f344207d20dc382f5dc6c2c7'
OLD = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261015/transformer_available01')
SOURCE = OLD / 'input/pub_01_s03_method_models.py'
CONFIG = OLD / 'training_seed1024_attempt04/config_frozen.json'
NORM = OLD / 'prepared/train_only_normalization.npz'
MASK = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
DEVICE_UUID = 'GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
TOLERANCE = 1e-4
SEEDS = (1024, 2026, 31415)


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(pid=None):
    pid = os.getpid() if pid is None else pid
    path = Path('/proc') / str(pid)
    stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, uid=path.stat().st_uid, startticks=int(stat[19]))


def publish(path, value):
    require(path.is_relative_to(OUT), 'Only new replay evidence may be written')
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def supervise():
    require(sha(ROOT / 'PROTOCOL_V01.json') == PROTOCOL, 'Frozen matrix')
    require(read(ROOT / 'COMPLETED.json')['fit_count'] == 147, 'Formal matrix finished')
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader'], text=True)
    require(not any(line.strip().startswith(DEVICE_UUID) for line in clients.splitlines()),
            'Replay GPU has no existing compute client')
    OUT.mkdir(exist_ok=False)
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=DEVICE_UUID, OMP_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    argv = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker']
    with (OUT / 'console.log').open('x') as log:
        started = time.monotonic()
        child = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 preexec_fn=lambda: os.sched_setaffinity(0, {40, 41, 42, 43}))
        child_identity = identity(child.pid)
        publish(OUT / 'SUPERVISOR.json', dict(supervisor=identity(), worker=child_identity, argv=argv,
                protocol_sha256=PROTOCOL, source_sha256=sha(Path(__file__)), GPU=DEVICE_UUID))
        code = child.wait()
    result = read(OUT / 'COMPLETED.json') if (OUT / 'COMPLETED.json').exists() else {}
    publish(OUT / 'EXIT.json', dict(returncode=code, actual_Popen_wait=True,
            execution_completed=result.get('execution_completed', False),
            numerical_pass=result.get('passed', False), worker=child_identity,
            supervisor=identity(), elapsed_seconds=time.monotonic()-started))
    return code


def run():
    global np, torch, F
    import numpy as np
    import torch
    from torch.nn import functional as F

    start, cpu_start = time.monotonic(), time.process_time()
    os.sched_setaffinity(0, {40, 41, 42, 43})
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == DEVICE_UUID, 'Pinned original GPU')
    require(sha(ROOT / 'PROTOCOL_V01.json') == PROTOCOL, 'Exact frozen protocol')
    protocol, inv = read(ROOT / 'PROTOCOL_V01.json'), read(ROOT / 'INPUTS.json')
    require(sha(ROOT / 'INPUTS.json') == protocol['inputs_sha256'], 'Frozen cohort')
    for path, expected in inv['inputs'].items():
        s = Path(path).stat()
        require(dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns) == expected, 'Input metadata unchanged: ' + path)
    for path, expected in inv['assets'].items():
        require(sha(Path(path)) == expected, 'Asset unchanged: ' + path)
    for path, expected in protocol['sources'].items():
        require(sha(Path(path)) == expected, 'Actual trained source unchanged: ' + path)
    require(shutil.disk_usage(OUT).free >= 64 * 1024**3, 'SATA reserve')
    require(len(inv['subjects']) == 49 and inv['seeds'] == list(SEEDS), '147 exact cases')
    mask = read(MASK)['blocks']
    with np.load(NORM, allow_pickle=False) as z:
        mean, std = z['mean'].copy(), z['std'].copy()
    require(mean.shape == std.shape == (64,) and np.all(std > 0), 'Original TRAIN-only norm')
    cfg = read(CONFIG)['transformer']
    require((cfg['depth'], cfg['width'], cfg['heads'], cfg['latent_dim']) == (10, 64, 8, 8), 'Actual architecture')
    counters = dict(actual_record_passes=0, real_native_windows_including_padding=0,
                    real_retained_native_windows=0, real_forward_batches=0,
                    raw_record_sample_times=0, scored_target_sample_times=0,
                    synthetic_native_windows=0, synthetic_forward_batches=0)
    publish(OUT / 'STARTED.json', dict(process=identity(), protocol_sha256=PROTOCOL,
            source_sha256=sha(Path(__file__)), expected_models=147, expected_score_blocks=2256,
            tolerance_r_MSE=TOLERANCE, precision='FP32 native/cuDNN TF32 enabled, NumPy FP64 readout and scoring',
            maximum_real_native_windows=100524, maximum_synthetic_native_windows=130,
            new_training_updates=0, old_test_external_reads=0, raw_arrays_saved=False))

    def checkpoint(seed, subject):
        folder = ROOT / f'fits/seed{seed}/{subject}'
        done = read(folder / 'COMPLETED.json')
        receipt = read(ROOT / f'workers/{seed}_{subject}_EXIT.json')
        require(done['passed'] and receipt['returncode'] == 0 and receipt['actual_Popen_wait']
                and receipt['complete'], 'Authentic completed fit')
        with (folder / 'SELECTED.pt').open('rb') as stream:
            state = torch.load(stream, map_location='cpu', weights_only=True)
            stream.seek(0)
            digest = hashlib.sha256(stream.read()).hexdigest()
        require(digest == done['selected_checkpoint_sha256'], 'Actual selected tensor binding')
        require(state['seed'] == seed and state['subject'] == subject
                and state['epoch'] == done['selected_epoch'] and state['protocol_sha256'] == PROTOCOL,
                'Selected case and epoch')
        return state, done, read(folder / 'SELECTED_VAL.json'), digest

    class Direct:
        def __init__(self, state):
            # Preserve the native nn.Parameter dispatch metadata. With identical
            # strided inputs/values, plain-Tensor bias took a different linear
            # path in v01 (B64 output error 3.8e-6); Parameter restores exact
            # synthetic parity. Inference remains no_grad; there is no optimizer.
            self.state = {k: torch.nn.Parameter(v.to('cuda:0')) for k, v in state.items()}
            require(sum(v.numel() for v in self.state.values()) == 3372617, 'Full encoder and head')
            require(all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in self.state.values()),
                    'Finite FP32 selected tensors')

        def linear(self, x, key):
            return F.linear(x, self.state[key+'.weight'], self.state[key+'.bias'])

        def norm(self, x, key, shape):
            return F.layer_norm(x, shape, self.state[key+'.weight'], self.state[key+'.bias'], 1e-5)

        def conv(self, x, key, padding='same'):
            return F.conv1d(x, self.state[key+'.weight'], self.state[key+'.bias'], padding=padding)

        @torch.no_grad()
        def __call__(self, x):
            initial = self.conv(x.transpose(1, 2), 'encoder.spatial', 0)
            state = initial
            for j in range(10):
                key = f'encoder.temporal.{j}'
                state = F.leaky_relu(self.norm(self.conv(state+initial, key+'.filter'), key+'.norm', (64, 192)), .01).transpose(1, 2)
                if j < 9:
                    state = state + initial.transpose(1, 2)
                key = f'encoder.attend.{j}'
                qkv = self.linear(self.norm(state, key+'.before_attention', (64,)), key+'.qkv')
                q, k, v = qkv.reshape(len(x), 192, 3, 8, 8).permute(2, 0, 3, 1, 4).unbind(0)
                attention = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(64), dim=-1)
                message = (attention @ v).transpose(1, 2).reshape(len(x), 192, 64)
                state = state + self.linear(message, key+'.mix')
                ff = self.linear(self.norm(state, key+'.before_ff', (64,)), key+'.ff.0')
                state = state + self.linear(F.gelu(ff), key+'.ff.3')
                state = state.transpose(1, 2)
            latent = self.linear(state.transpose(1, 2), 'encoder.output').transpose(1, 2)
            raw = F.leaky_relu(self.conv(latent, 'head.0'), .01)[:, 0]
            return latent, raw

    first_state, _, _, _ = checkpoint(1024, inv['subjects'][0])
    spec = importlib.util.spec_from_file_location('d29_replay_synthetic_reference', SOURCE)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    encoder = reference.AuditoryTransformer(cfg).to('cuda:0').eval()
    head = torch.nn.Sequential(torch.nn.Conv1d(8, 1, 32, padding='same'), torch.nn.LeakyReLU(.01)).to('cuda:0').eval()
    encoder.load_state_dict({k[8:]: v for k, v in first_state['model'].items() if k.startswith('encoder.')}, strict=True)
    head.load_state_dict({k[5:]: v for k, v in first_state['model'].items() if k.startswith('head.')}, strict=True)
    direct = Direct(first_state['model'])
    generator = torch.Generator(device='cpu').manual_seed(112930)
    synthetic = []
    with torch.no_grad():
        for batch in (1, 64):
            x = torch.randn(batch, 192, 64, generator=generator).to('cuda:0')
            z, raw = direct(x)
            rz = encoder(x).transpose(1, 2)
            rr = head(rz)[:, 0]
            errors = dict(batch=batch, latent_max_abs=float((z-rz).abs().max()), head_max_abs=float((raw-rr).abs().max()))
            publish(OUT / f'SYNTHETIC_BATCH_{batch}.json', errors)
            require(max(errors['latent_max_abs'], errors['head_max_abs']) <= 1e-6, 'Independent functional inference parity')
            synthetic.append(errors)
            counters['synthetic_native_windows'] += 2*batch
            counters['synthetic_forward_batches'] += 2
    publish(OUT / 'FUNCTIONAL_CHECK.json', dict(passed=True, cases=synthetic, synthetic_windows=130,
            source_sha256=sha(SOURCE), new_training_updates=0))
    del direct, encoder, head, first_state, x, z, raw, rz, rr

    rows, all_blocks = [], []
    for seed in SEEDS:
        reference_dir = Path(inv['references'][str(seed)]['coefficient']).parent
        calibration = read(reference_dir / 'P_FT_BASELINE.json')['calibration']
        with np.load(reference_dir / 'TRAIN_TRANSFORMS.npz', allow_pickle=False) as f:
            transforms = {k: f[k].copy() for k in f.files}
        with np.load(reference_dir / 'Ccap_lambda0.01_COEFFICIENTS.npz', allow_pickle=False) as f:
            coefficients, bias = f['coef'].copy(), f['bias'].copy()
        require(coefficients.shape == (3264, 192) and bias.shape == (192,), 'Current-only fixed Ccap')

        def normalize(value, j):
            value = (value-transforms[f'mean_{j}'])/transforms[f'std_{j}']
            value[:, transforms[f'constant_{j}']] = 0
            return value

        for subject in inv['subjects']:
            require(time.monotonic()-start <= 1800, 'Bounded replay wall time')
            state, done, saved, weight_sha = checkpoint(seed, subject)
            require(state['fixed_Ccap_sha256'] == sha(reference_dir / 'Ccap_lambda0.01_COEFFICIENTS.npz')
                    and state['fixed_TRAIN_transforms_sha256'] == sha(reference_dir / 'TRAIN_TRANSFORMS.npz'),
                    'Selected readout provenance')
            decoder = Direct(state['model'])
            candidates = [r for r in inv['phases']['val'] if r['subject'] == subject]
            require(len(candidates) == 1, 'Original one VAL record per person')
            record = candidates[0]
            n = record['common_samples']
            eeg = np.load(record['eeg_path'], mmap_mode='r', allow_pickle=False)
            if eeg.shape[0] == 64:
                eeg = eeg.T
            target = np.load(record['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)
            require(eeg.shape[1] == 64 and len(eeg) >= n and len(target) >= n, 'Raw common support')
            normalized = np.asarray((np.asarray(eeg[:n], dtype=np.float32)-mean)/std, dtype=np.float32)
            require(np.isfinite(normalized).all(), 'Finite normalized raw EEG')
            count = (n-192)//96+1
            predictions = np.empty((count, 192), dtype=np.float64)
            offset = record['offset']
            for base in range((offset//64)*64, offset+count, 64):
                batch = min(64, inv['VAL_native_windows']-base)
                first, last = max(base, offset), min(base+batch, offset+count)
                indices = np.arange(first-offset, last-offset)
                padded = np.zeros((batch, 192, 64), dtype=np.float32)
                padded[first-base:last-base] = normalized[indices[:, None]*96+np.arange(192)]
                latent, head_prediction = decoder(torch.from_numpy(padded).to('cuda:0'))
                latent = latent[first-base:last-base].cpu().numpy().astype(np.float64)
                head_prediction = head_prediction[first-base:last-base].cpu().numpy().astype(np.float64)
                base_prediction = calibration['a']*head_prediction+calibration['b']
                zz = normalize(latent.reshape(len(indices), 1536), 0)
                features = np.concatenate((zz/math.sqrt(1536), normalize(base_prediction, 1)/math.sqrt(192),
                                           normalize(zz**2, 2)/math.sqrt(1536)), axis=1)
                prediction = base_prediction + features @ coefficients + bias
                prediction[indices < 4] = base_prediction[indices < 4]
                predictions[indices] = prediction
                counters['real_native_windows_including_padding'] += batch
                counters['real_retained_native_windows'] += len(indices)
                counters['real_forward_batches'] += 1
            hann = np.hanning(192)
            numerator, support = np.zeros(n), np.zeros(n)
            for i in range(count):
                numerator[i*96:i*96+192] += predictions[i]*hann
                support[i*96:i*96+192] += hann
            keep = support > 1e-8
            waveform = numerator.copy()
            waveform[keep] /= support[keep]
            reference_blocks = {(b['record'], b['start']): b for b in saved['blocks']}
            scored = []
            for block in mask:
                if block['record'] != record['record'] or not block['eligible']:
                    continue
                begin, end = block['start'], block['start']+3840
                use = keep[begin:end]
                require(int(use.sum()) == block['samples'], 'Original prediction-independent score support')
                p, y = waveform[begin:end][use], np.asarray(target[begin:end], dtype=np.float64)[use]
                pc, yc = p-p.mean(), y-y.mean()
                denominator = np.sqrt(np.sum(pc*pc)*np.sum(yc*yc))
                require(denominator > 0 and np.isfinite(denominator), 'Defined block Pearson')
                score = dict(r=float(np.sum(pc*yc)/denominator), MSE=float(np.mean((p-y)**2)))
                expected = reference_blocks[record['record'], begin]
                errors = {k: abs(score[k]-expected[k]) for k in score}
                value = dict(seed=seed, subject=subject, record=record['record'], story=record['story'],
                             source_family=record['source_family'], start=begin, samples=int(use.sum()),
                             **score, expected={k: expected[k] for k in score}, absolute_error=errors,
                             passed=max(errors.values()) <= TOLERANCE)
                scored.append(value)
                counters['scored_target_sample_times'] += int(use.sum())
            require(len(scored) == len(reference_blocks), 'Every original selected block replayed')
            row = dict(seed=seed, subject=subject, selected_epoch=done['selected_epoch'],
                       selected_checkpoint_sha256=weight_sha, blocks=len(scored),
                       r=float(np.mean([b['r'] for b in scored])), MSE=float(np.mean([b['MSE'] for b in scored])),
                       passed=all(b['passed'] for b in scored),
                       maximum_absolute_error={k:max(b['absolute_error'][k] for b in scored) for k in ('r', 'MSE')})
            rows.append(row)
            all_blocks.extend(scored)
            counters['actual_record_passes'] += 1
            counters['raw_record_sample_times'] += n
            publish(OUT / f'{seed}_{subject}.json', dict(summary=row, blocks=scored))
            require(torch.cuda.max_memory_reserved() <= 8*1024**3, '8GiB replay GPU cap')
            require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 16*1024**3, '16GiB replay RSS cap')
            del decoder, state
        print(dict(seed=seed, completed_models=len(rows), completed_blocks=len(all_blocks)), flush=True)

    require(len(rows) == 147 and len(all_blocks) == 2256, 'Complete selected matrix')
    require(counters['real_native_windows_including_padding'] == 100524
            and counters['real_retained_native_windows'] == 91500
            and counters['real_forward_batches'] == 1572, 'Exact independent inference budget')
    means = {k:float(np.mean([r[k] for r in rows])) for k in ('r', 'MSE')}
    seed_scores = [dict(seed=seed, **{k:float(np.mean([r[k] for r in rows if r['seed']==seed]))
                                    for k in ('r', 'MSE')}) for seed in SEEDS]
    final = dict(execution_completed=True, passed=all(r['passed'] for r in rows), process=identity(),
                 protocol_sha256=PROTOCOL, source_sha256=sha(Path(__file__)), counters=counters,
                 tolerance_r_MSE=TOLERANCE, people_macro_means=means, seed_scores=seed_scores,
                 original_report_means=read(ROOT / 'report01/SUMMARY.json')['role_means']['Transformer_personal'],
                 maximum_absolute_block_error={k:max(b['absolute_error'][k] for b in all_blocks) for k in ('r', 'MSE')},
                 failed_blocks=[b for b in all_blocks if not b['passed']],
                 wall_seconds=time.monotonic()-start, CPU_seconds=time.process_time()-cpu_start,
                 peak_CUDA_reserved=torch.cuda.max_memory_reserved(),
                 new_training_updates=0, old_test_external_reads=0, scientific_goal_achieved=False,
                 independence='Direct functional native inference; independent NumPy normalization/readout/Hann/scoring; original class used only on synthetic inputs.')
    publish(OUT / 'COMPLETED.json', final)
    print(final, flush=True)


if __name__ == '__main__':
    if '--worker' in sys.argv:
        try:
            run()
        except BaseException as exc:
            publish(OUT / 'FAILURE.json', dict(error=str(exc), traceback=traceback.format_exc(), process=identity()))
            raise
    else:
        raise SystemExit(supervise())
