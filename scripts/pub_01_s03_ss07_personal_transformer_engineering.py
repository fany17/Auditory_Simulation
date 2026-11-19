"""One bounded D29 engineering attempt; all optimized weights are discarded."""
import gc
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

import pub_01_s03_ss07_personal_transformer_core as c

START = time.monotonic()
CPU = time.process_time()
COUNTS = dict(native192_windows=0, native_forward_batches=0, optimizer_updates=0)
RESULT = {}


def guard():
    c.guard()
    c.need(time.monotonic() - START < 1200, 'Engineering 20min bound')
    c.need(COUNTS['native192_windows'] <= 92200 and COUNTS['optimizer_updates'] <= 12,
           'Frozen engineering neural/update budget')


def account(windows, batches=1, updates=0):
    COUNTS['native192_windows'] += windows
    COUNTS['native_forward_batches'] += batches
    COUNTS['optimizer_updates'] += updates
    guard()


def full_batch(signals, rows, first, last):
    pieces, coordinates = [], []
    for row in rows:
        a, b = max(first, row['offset']), min(last, row['offset'] + c.native_count(row))
        if a >= b:
            continue
        starts = np.arange(a - row['offset'], b - row['offset']) * c.NATIVE_HOP
        x, _ = signals.get(row)
        ids = torch.as_tensor(starts[:, None] + np.arange(c.NATIVE), device=x.device)
        pieces.append(x[ids])
        coordinates.append(torch.as_tensor(starts, device=x.device))
    return torch.cat(pieces).contiguous(), torch.cat(coordinates)


def formula_check(model):
    rng = np.random.default_rng(112022)
    zz = rng.normal(size=(4, 8, 192))
    pp = rng.normal(size=(4, 192))
    starts = np.array([0, 288, 384, 480])
    device = model.coef.device
    actual = model.from_latent(torch.tensor(zz, device=device), torch.tensor(pp, device=device),
                               torch.tensor(starts, device=device)).detach().cpu().numpy()
    def norm(value, j):
        out = (value - getattr(model, f'mean_{j}').cpu().numpy()) / getattr(model, f'std_{j}').cpu().numpy()
        out[:, getattr(model, f'constant_{j}').cpu().numpy()] = 0
        return out
    z = norm(zz.reshape(4, 1536), 0)
    base = model.calibration['a'] * pp + model.calibration['b']
    features = np.concatenate((z / math.sqrt(1536), norm(base, 1) / math.sqrt(192),
                               norm(z*z, 2) / math.sqrt(1536)), 1)
    expected = base.copy()
    expected[2:] += (features @ model.coef.cpu().numpy() + model.bias.cpu().numpy())[2:]
    error = float(abs(expected - actual).max())
    c.need(error <= 1e-10 and np.array_equal(expected[:2], actual[:2]), 'FP64 fixed Ccap and prefix fallback formula')
    p = torch.tensor(rng.normal(size=(8, 192)), device=device, requires_grad=True)
    wave, keep, _ = c.differentiable_fuse(p, 0)
    loss = wave[keep].square().sum()
    loss.backward()
    pred = p.detach().cpu().numpy()
    n = (len(pred) - 1) * 96 + 192
    summed, weights = np.zeros(n), np.zeros(n)
    for i, value in enumerate(pred):
        summed[i*96:i*96+192] += value * c.HANN
        weights[i*96:i*96+192] += c.HANN
    valid = weights > 1e-8
    summed[valid] /= weights[valid]
    analytic = np.zeros_like(pred)
    for i in range(len(pred)):
        idx = np.arange(i*96, i*96+192)
        good = valid[idx]
        analytic[i, good] = 2 * summed[idx[good]] * c.HANN[good] / weights[idx[good]]
    wave_error = float(abs(wave.detach().cpu().numpy()[valid] - summed[valid]).max())
    grad_error = float(abs(p.grad.cpu().numpy() - analytic).max())
    c.need(wave_error <= 1e-10 and grad_error <= 1e-10, 'Independent Hann numerator/denominator and native-prediction gradient')
    author = c.module_at('d29_author_objective', c.D27 / 'author/util.py')
    px = torch.tensor(rng.normal(size=(4, 512)), device=device)
    yy = torch.tensor(rng.normal(size=(4, 512)), device=device)
    reference = .8 * torch.nn.functional.mse_loss(px, yy) + .2 * author.pearson_loss(px, yy, axis=-1)
    loss_error = float(abs(reference - c.mixed_loss(px, yy)))
    c.need(loss_error <= 1e-10, 'Unmasked physical512 objective equals frozen D27 formula')
    return dict(FP64_Ccap_numpy_max_abs=error, prefix_original_head_fallback_exact=True,
                Hann_wave_max_abs=wave_error, native_prediction_gradient_max_abs=grad_error,
                unmasked_D27_objective_max_abs=loss_error, new_NN_for_formula_checks=0)


@torch.no_grad()
def full_bridge(seed, model, signals, manifest):
    model.eval()
    rows = manifest['phases']['val']
    folder = c.D8 / f'seed{seed}'
    zref = np.load(folder / 'val_latent.npy', mmap_mode='r', allow_pickle=False)
    pref = np.load(folder / 'val_P.npy', mmap_mode='r', allow_pickle=False)
    c.need(zref.shape == (30500, 8, 192) and pref.shape == (30500, 192), 'Existing same-seed FT cache shapes')
    out = np.empty((30500, 192), dtype=np.float64)
    max_p = max_z = 0.
    for first in range(0, 30500, 64):
        last = min(first + 64, 30500)
        x, starts = full_batch(signals, rows, first, last)
        prediction, z, p = model(x, starts, capture=True)
        out[first:last] = prediction.cpu().numpy()
        max_z = max(max_z, float(abs(z.cpu().numpy() - zref[first:last]).max()))
        max_p = max(max_p, float(abs(p.cpu().numpy() - pref[first:last]).max()))
        account(last - first)
    c.need(max_p <= 1e-6 and max_z <= 1e-5, 'Actual historical global64 FT latent/raw-head bridge')
    mask = c.read(c.MASK)['blocks']
    records = []
    for row in rows:
        first, last = row['offset'], row['offset'] + c.native_count(row)
        _, target = signals.raw(row)
        records.append(dict(subject=row['subject'], **c.scores(out[first:last], row, target,
                           [b for b in mask if b['record'] == row['record']])))
    saved = c.read(folder / 'Ccap_lambda0.01_METRICS.json')['metrics']['segments']
    reference = {(r['record'], r['start']): r for r in saved}
    actual = [b for r in records for b in r['blocks']]
    c.need(len(actual) == len(reference) == 752, 'All existing 752 original blocks')
    errors = {key: max(abs(b[key] - reference[(b['record'], b['start'])][key]) for b in actual)
              for key in ('r', 'MSE')}
    c.need(max(errors.values()) <= 1e-4, 'Original shared FT+Ccap epoch-minus1 block scores')
    # Exactly two B64-shaped calls for the first VAL record, one at each end.
    row = rows[0]
    n = c.native_count(row)
    padding_error = 0.
    x_record, _ = signals.get(row)
    tested = []
    for base in (row['offset']//64*64, (row['offset'] + n - 1)//64*64):
        batch = min(64, 30500 - base)
        first, last = max(base, row['offset']), min(base + batch, row['offset'] + n)
        starts = np.arange(first - row['offset'], last - row['offset']) * 96
        x = torch.zeros((batch, 192, 64), device=x_record.device)
        x[first-base:last-base] = x_record[torch.as_tensor(starts[:,None]+np.arange(192), device=x_record.device)]
        positions = torch.zeros(batch, dtype=torch.int64, device=x.device)
        positions[first-base:last-base] = torch.tensor(starts, device=x.device)
        value = model(x, positions)[first-base:last-base].cpu().numpy()
        delta = float(abs(value-out[first:last]).max())
        padding_error = max(padding_error, delta)
        account(batch)
        tested.append(dict(global_batch_start=base, global_batch_size=batch,
                           retained_windows=last-first, maximum_output_abs=delta))
    c.need(padding_error <= 1e-6, 'Record-only padding preserves shared-network incumbent wave')
    result = dict(seed=seed, passed=True, raw_head_max_abs=max_p, latent_max_abs=max_z,
                  original_752_blocks_max_abs=errors, isolated_person_padding=tested,
                  personal_padding_wave_max_abs=padding_error,
                  shared_r=c.aggregate(records)['r'], all_VAL_windows=30500)
    c.publish(c.ROOT / f'engineering/SEED_{seed}_INCUMBENT_BRIDGE.json', result)
    return result


def loader_check(signals, rows):
    grids = [c.Grid(rows, signals, frame=frame, batch=8) for frame in (192, 512)]
    checks = []
    for grid in grids:
        crossing = grid.counts[0] // 8
        for step in sorted({0, crossing, grid.batches-1}):
            for row, starts in grid.spans(step):
                x, y = signals.get(row)
                raw, target = signals.raw(row)
                for s in (int(starts[0]), int(starts[-1])):
                    expected = ((np.asarray(raw[s:s+grid.frame], np.float32)-signals.mean)/signals.std).astype(np.float32)
                    c.need(np.array_equal(x[s:s+grid.frame].cpu().numpy(), expected), 'Exact original TRAIN normalization and record-local indexing')
                    c.need(np.array_equal(y[s:s+grid.frame].cpu().numpy(), np.asarray(target[s:s+grid.frame], np.float32)), 'Exact actual target samples')
                checks.append(dict(frame=grid.frame, step=step, record=row['record'],
                                   count=len(starts), first_start=int(starts[0]), last_start=int(starts[-1])))
    return checks


def benchmark(path, batch, rows, signals):
    c.configure(1024, 'cuda:0')
    model = c.Strong(1024, 'cuda:0').train()
    grid = c.Grid(rows, signals, frame=192 if path == 'native192' else 512, batch=batch)
    opt = torch.optim.AdamW(model.network.parameters(), lr=1e-5, weight_decay=.01)
    author = c.module_at('d29_author_scheduler', c.D27 / 'author/cyclic_scheduler.py')
    sched = author.CyclicLRWithRestarts(opt, batch_size=batch, epoch_size=grid.windows,
        restart_period=10, t_mult=1.2, policy='cosine', min_lr=1e-7)
    sched.step()
    start_step = math.ceil(384/(6*batch))
    runs = []
    for i in range(3):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        if path == 'native192':
            x, y, starts = grid.native_batch(start_step+i)
            prediction = model(x, starts)
            loss = c.mixed_loss(prediction, y)
            info = dict(physical512_spans=0, native192_target_windows=len(x), nominal_target_points=y.numel(),
                        valid_target_points=y.numel(), native192_windows=len(x), native_forward_batches=1,
                        native192_input_sample_times=len(x)*192)
        else:
            prediction, y, keep, info = c.physical_batch(model, grid, start_step+i)
            loss = c.mixed_loss(prediction, y, keep)
        c.need(bool(torch.isfinite(loss)), 'Finite engineering mixed loss')
        loss.backward()
        grads = [p.grad for p in model.network.parameters()]
        c.need(all(g is not None for g in grads), 'Every native network parameter participates')
        c.need(bool(torch.stack([g.isfinite().all() for g in grads]).all()), 'Finite full network gradients')
        encoder_norm = float(torch.stack([p.grad.square().sum() for p in model.network.encoder.parameters()]).sum())
        head_norm = float(torch.stack([p.grad.square().sum() for p in model.network.head.parameters()]).sum())
        c.need(encoder_norm > 0 and head_norm > 0, 'Nonzero backbone and head gradients through fixed Ccap')
        c.need(all(not b.requires_grad and b.grad is None for b in model.buffers()), 'Ccap coefficients and TRAIN transforms remain frozen')
        opt.step()
        sched.batch_step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        account(info['native192_windows'], updates=1)
        runs.append(dict(index=i, warmup=i==0, seconds=elapsed, loss=float(loss.detach()),
                         encoder_gradient_squared_norm=encoder_norm, head_gradient_squared_norm=head_norm, **info))
    result = dict(path=path, batch=batch, steps=runs, timed_seconds_per_update=float(np.mean([r['seconds'] for r in runs[1:]])),
                  peak_cuda_allocated=torch.cuda.max_memory_allocated(), peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                  all_engineering_weights_discarded=True, formal_fits=0)
    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = c.read(c.ROOT / 'ENGINEERING_PROTOCOL_V01.json')
    c.need(p['frozen'] and p['inputs_sha256'] == c.sha(c.ROOT / 'INPUTS.json'), 'Actual frozen engineering protocol')
    for path, value in p['sources'].items():
        c.need(c.sha(path) == value, 'Engineering source drift: '+path)
    manifest = c.read(c.ROOT / 'INPUTS.json')
    c.inputs_unchanged(manifest)
    c.configure(1024, 'cuda:0')
    signals = c.Signals('cuda:0')
    bridges = []
    for seed in c.SEEDS:
        c.configure(seed, 'cuda:0')
        model = c.Strong(seed, 'cuda:0').eval()
        if seed == 1024:
            RESULT['formula'] = formula_check(model)
        bridges.append(full_bridge(seed, model, signals, manifest))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    RESULT['bridges'] = bridges
    rows = manifest['personal_train'][manifest['subjects'][0]][:2]
    RESULT['loader'] = loader_check(signals, rows)
    RESULT['benchmarks'] = [benchmark(path, batch, rows, signals)
                            for path in ('native192', 'physical512') for batch in (8, 64)]
    c.inputs_unchanged(manifest)
    guard()
    RESULT.update(passed=True, process=c.identity(), engineering_protocol_sha256=c.sha(c.ROOT / 'ENGINEERING_PROTOCOL_V01.json'),
                  counts=COUNTS, wall_seconds=time.monotonic()-START, CPU_seconds=time.process_time()-CPU,
                  runtime=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__, CUDA=torch.version.cuda),
                  formal_fits=0, all_engineering_updates_discarded=True, old_test_external_reads=0)
    c.publish(c.ROOT / 'engineering/COMPLETED.json', RESULT)
    print(c.read(c.ROOT / 'engineering/COMPLETED.json'), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        c.publish(c.ROOT / 'engineering/FAILURE.json', dict(error=str(exc), traceback=traceback.format_exc(),
                  partial_result=RESULT, counts=COUNTS, wall_seconds=time.monotonic()-START,
                  CPU_seconds=time.process_time()-CPU, automatic_retry=False, formal_fits=0))
        raise
