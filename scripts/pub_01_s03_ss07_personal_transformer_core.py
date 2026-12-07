"""D29 fixed native192 FT+Ccap, differentiable physical512 supervision.

Only authorized public TRAIN/VAL on server2203. No historical main is called.
The immutable D27 run is read as a cohort reference, never resumed or changed.
"""
from bisect import bisect_right
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HOME = Path('/home/fanyu/auditory_simulation_m6a/pub_01')
SATA = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT = SATA / 's03_personal_transformer_control_20261118'
D27 = SATA / 's03_seawave_seen_reference_20261106'
P = HOME / 's03_incremental_continuity_20261101'
D8 = HOME / 's03_finetuned_readout_transfer_20261101'
OLD = HOME / 's03_strong_baselines_20261015/transformer_available01'
NORM = OLD / 'prepared/train_only_normalization.npz'
MODEL_SOURCE = OLD / 'input/pub_01_s03_method_models.py'
CONFIG = OLD / 'training_seed1024_attempt04/config_frozen.json'
MASK = P / 'block_eligibility/val.json'
SEEDS = (1024, 2026, 31415)
FRAME, HOP, NATIVE, NATIVE_HOP = 512, 6, 192, 96
HANN = np.hanning(NATIVE)


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def stamp(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def publish(path, value):
    path = Path(path)
    need(path.is_relative_to(ROOT), 'Only the D29 output root is writable')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def update(path, value):
    path = Path(path)
    need(path.is_relative_to(ROOT), 'Only D29 live status is replaceable')
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def identity():
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=os.getpid(), uid=os.getuid(), startticks=int(fields[19]),
                GPU=os.environ.get('CUDA_VISIBLE_DEVICES', ''))


def configure(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if str(device).startswith('cuda'):
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


def guard():
    need(shutil.disk_usage(ROOT).free >= 64 * 1024**3, '64GiB SATA reserve')
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 16 * 1024**3, '16GiB RSS')
    if torch.cuda.is_initialized():
        need(torch.cuda.max_memory_reserved() <= 16 * 1024**3, '16GiB CUDA reserved')


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def inputs_unchanged(manifest):
    for path, expected in manifest['inputs'].items():
        need(stamp(path) == expected, 'Input identity changed: ' + path)
    for path, expected in manifest['assets'].items():
        need(sha(path) == expected, 'Frozen source/weight changed: ' + path)


def native_count(row):
    return (row['common_samples'] - NATIVE) // NATIVE_HOP + 1


class Signals:
    def __init__(self, device):
        self.device = device
        with np.load(NORM, allow_pickle=False) as n:
            self.mean, self.std = n['mean'].copy(), n['std'].copy()
        need(self.mean.shape == self.std.shape == (64,) and np.all(self.std > 0), 'Original TRAIN channel normalization')
        self.cache = {}

    def raw(self, row):
        x = np.load(row['eeg_path'], mmap_mode='r', allow_pickle=False)
        x = x.T if x.shape[0] == 64 else x
        y = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)
        n = row['common_samples']
        need(x.shape[1] == 64 and len(x) >= n and len(y) >= n, 'Common record-local support')
        return x[:n], y[:n]

    def get(self, row):
        if row['record'] not in self.cache:
            x, y = self.raw(row)
            x = ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)
            y = np.array(y, dtype=np.float32, copy=True)
            need(np.isfinite(x).all() and np.isfinite(y).all(), 'Finite TRAIN/VAL payload')
            self.cache[row['record']] = (
                torch.from_numpy(np.ascontiguousarray(x)).to(self.device),
                torch.from_numpy(y).to(self.device))
        return self.cache[row['record']]


class NativeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        m = module_at('d29_original_method_models', MODEL_SOURCE)
        self.encoder = m.AuditoryTransformer(read(CONFIG)['transformer'])
        self.head = nn.Sequential(nn.Conv1d(8, 1, 32, padding='same'), nn.LeakyReLU(.01))


class Strong(nn.Module):
    """Frozen Ccap is differentiable with respect to the original FT network."""
    def __init__(self, seed, device):
        super().__init__()
        self.network = NativeDecoder()
        checkpoint = torch.load(P / f'finetune/native_P_seed{seed}/best_validation.pt',
                                map_location='cpu', weights_only=True)
        need(checkpoint['seed'] == seed and checkpoint['epoch'] == 4, 'Actual same-seed complete FT')
        self.network.load_state_dict(checkpoint['model'], strict=True)
        source = D8 / f'seed{seed}'
        self.calibration = read(source / 'P_FT_BASELINE.json')['calibration']
        need(self.calibration['a'] > 0, 'Existing positive TRAIN affine map')
        with np.load(source / 'TRAIN_TRANSFORMS.npz', allow_pickle=False) as f:
            for j in range(3):
                for key in ('mean', 'std', 'constant'):
                    self.register_buffer(f'{key}_{j}', torch.from_numpy(f[f'{key}_{j}'].copy()))
        with np.load(source / 'Ccap_lambda0.01_COEFFICIENTS.npz', allow_pickle=False) as f:
            self.register_buffer('coef', torch.from_numpy(f['coef'].copy()))
            self.register_buffer('bias', torch.from_numpy(f['bias'].copy()))
        need(self.coef.shape == (3264, 192) and self.bias.shape == (192,), 'Original Ccap dimensions')
        need(sum(v.numel() for v in self.network.parameters()) == 3372617, 'Original full FT parameter count')
        self.to(device)

    def normalize(self, value, j):
        result = (value - getattr(self, f'mean_{j}')) / getattr(self, f'std_{j}')
        return result.masked_fill(getattr(self, f'constant_{j}'), 0)

    def from_latent(self, z, raw_p, starts):
        zz = self.normalize(z.to(torch.float64).flatten(1), 0)
        base = self.calibration['a'] * raw_p.to(torch.float64) + self.calibration['b']
        pp = self.normalize(base, 1)
        square = self.normalize(zz.square(), 2)
        features = torch.cat((zz / math.sqrt(1536), pp / math.sqrt(192), square / math.sqrt(1536)), 1)
        residual = features @ self.coef + self.bias
        # The inherited first4-native-window fallback is a physical coordinate.
        # Dense hop6 does NOT redefine first4 as the first24 sample times.
        return base + torch.where(starts[:, None] >= 384, residual, torch.zeros_like(residual))

    def forward(self, x, starts, capture=False):
        z = self.network.encoder(x).transpose(1, 2)
        p = self.network.head(z)[:, 0]
        result = self.from_latent(z, p, starts)
        return (result, z, p) if capture else result


class Grid:
    """A global optimizer batch may span records; a supervised span never does."""
    def __init__(self, rows, signals, frame=FRAME, hop=HOP, batch=8):
        self.rows, self.signals = rows, signals
        self.frame, self.hop, self.batch_size = frame, hop, batch
        self.counts = [(r['common_samples'] - frame) // hop + 1 for r in rows]
        need(all(n > 0 for n in self.counts), 'Nonempty record-local grid')
        self.ends = np.cumsum(self.counts).tolist()
        self.windows = self.ends[-1]
        self.batches = math.ceil(self.windows / batch)

    def spans(self, step):
        first, last = step * self.batch_size, min((step + 1) * self.batch_size, self.windows)
        need(first < last, 'Valid optimizer step')
        while first < last:
            i = bisect_right(self.ends, first)
            base = self.ends[i - 1] if i else 0
            end = min(last, self.ends[i])
            starts = np.arange(first - base, end - base, dtype=np.int64) * self.hop
            yield self.rows[i], starts
            first = end

    def native_batch(self, step):
        need(self.frame == NATIVE, 'Only the native192 engineering path')
        xs, ys, starts_all = [], [], []
        for row, starts in self.spans(step):
            x, y = self.signals.get(row)
            ids = torch.as_tensor(starts[:, None] + np.arange(NATIVE), device=x.device)
            xs.append(x[ids])
            ys.append(y[ids])
            starts_all.append(torch.as_tensor(starts, device=x.device))
        return torch.cat(xs).contiguous(), torch.cat(ys).to(torch.float64), torch.cat(starts_all)


def mixed_loss(pred, target, valid=None):
    need(pred.shape == target.shape and pred.ndim == 2, 'Windowwise mixed objective')
    if valid is None:
        valid = torch.ones_like(pred, dtype=torch.bool)
    w = valid.to(pred.dtype)
    count = w.sum(1, keepdim=True)
    need(bool((count >= 2).all()), 'Each fixed target has defined physical support')
    px = (pred - (pred * w).sum(1, keepdim=True) / count) * w
    ty = (target - (target * w).sum(1, keepdim=True) / count) * w
    denominator = torch.sqrt(px.square().sum(1) * ty.square().sum(1)).clamp_min(1e-5)
    r = torch.nan_to_num((px * ty).sum(1) / denominator, nan=0.)
    mse = ((pred - target).square() * w).sum() / w.sum()
    return .8 * mse - .2 * r.mean()


def differentiable_fuse(pred, first_native_index):
    """The exact original Hann192/hop96 formula; no invented edge values."""
    count = len(pred)
    length = (count - 1) * NATIVE_HOP + NATIVE
    hann = torch.as_tensor(HANN, dtype=pred.dtype, device=pred.device)
    numerator = F.fold((pred * hann).T[None], (1, length), (1, NATIVE), stride=(1, NATIVE_HOP)).flatten()
    weight = F.fold(hann[:, None].expand(NATIVE, count)[None], (1, length), (1, NATIVE),
                    stride=(1, NATIVE_HOP)).flatten()
    keep = weight > 1e-8
    wave = numerator / torch.where(keep, weight, torch.ones_like(weight))
    return wave, keep, first_native_index * NATIVE_HOP


def physical_batch(model, grid, step):
    need(grid.frame == FRAME, 'Physical512 target path')
    inputs, starts_tensor, plans, targets = [], [], [], []
    offset = 0
    for row, starts in grid.spans(step):
        first = max(0, math.ceil((int(starts[0]) - 190) / NATIVE_HOP))
        last = min(native_count(row) - 1, (int(starts[-1]) + 510) // NATIVE_HOP)
        indices = np.arange(first, last + 1, dtype=np.int64)
        native_starts = indices * NATIVE_HOP
        x, y = grid.signals.get(row)
        ix = torch.as_tensor(native_starts[:, None] + np.arange(NATIVE), device=x.device)
        inputs.append(x[ix])
        starts_tensor.append(torch.as_tensor(native_starts, device=x.device))
        ti = torch.as_tensor(starts[:, None] + np.arange(FRAME), device=y.device)
        targets.append(y[ti].to(torch.float64))
        plans.append((offset, offset + len(indices), first, starts))
        offset += len(indices)
    x = torch.cat(inputs).contiguous()
    starts = torch.cat(starts_tensor)
    pred = model(x, starts)
    values, masks = [], []
    for first, last, origin, targets_at in plans:
        wave, keep, wave_origin = differentiable_fuse(pred[first:last], origin)
        ix = torch.as_tensor(targets_at[:, None] - wave_origin + np.arange(FRAME), device=wave.device)
        # At original record edges the partial wave can be shorter than the
        # 512 target interval. Pad only the undefined mask, never a prediction.
        needed = int(ix.max()) + 1
        if needed > len(wave):
            wave = F.pad(wave, (0, needed - len(wave)))
            keep = F.pad(keep, (0, needed - len(keep)), value=False)
        values.append(wave[ix])
        masks.append(keep[ix])
    values, targets, masks = torch.cat(values), torch.cat(targets), torch.cat(masks)
    account = dict(physical512_spans=len(values), nominal_target_points=values.numel(),
                   valid_target_points=int(masks.sum()), native192_windows=len(x),
                   native192_input_sample_times=len(x) * NATIVE, native_forward_batches=1)
    return values, targets, masks, account


def fuse_numpy(pred, row):
    total = np.zeros(row['common_samples'], dtype=np.float64)
    weight = np.zeros_like(total)
    for i, value in enumerate(pred):
        start = i * NATIVE_HOP
        total[start:start + NATIVE] += value * HANN
        weight[start:start + NATIVE] += HANN
    keep = weight > 1e-8
    total[keep] /= weight[keep]
    return total, keep


def correlate(x, y):
    a, b = x - x.mean(), y - y.mean()
    norm = np.sqrt((a @ a) * (b @ b))
    need(np.isfinite(norm) and norm > 0, 'No undefined original score block')
    return float(a @ b / norm)


def scores(pred, row, target, mask):
    wave, keep = fuse_numpy(pred, row)
    blocks = []
    for block in mask:
        if not block['eligible']:
            continue
        start, end = block['start'], block['start'] + 3840
        valid = keep[start:end]
        need(int(valid.sum()) == block['samples'], 'Exact original positive Hann score support')
        p = wave[start:end][valid]
        y = np.asarray(target[start:end], dtype=np.float64)[valid]
        blocks.append(dict(record=row['record'], subject=row['subject'], story=row['story'],
                           source_family=row['source_family'], start=start, samples=len(p),
                           r=correlate(p, y), MSE=float(np.mean((p - y)**2))))
    need(blocks, 'Original eligible blocks')
    return dict(r=float(np.mean([b['r'] for b in blocks])),
                MSE=float(np.mean([b['MSE'] for b in blocks])), blocks=blocks)


@torch.no_grad()
def predict_record(model, signals, row):
    """Original global64 shapes/positions, without another person's payload.

    The native model has no cross-batch normalization or attention. Zero-filled
    slots retain the inherited GEMM/convolution shapes and batch positions.
    """
    model.eval()
    x, _ = signals.get(row)
    n = native_count(row)
    offset = row['offset']
    full_n = read(ROOT / 'INPUTS.json')['VAL_native_windows']
    outputs, native_calls, input_windows = [], 0, 0
    for base in range((offset // 64) * 64, offset + n, 64):
        batch = min(64, full_n - base)
        first, last = max(base, offset), min(base + batch, offset + n)
        local = np.arange(first - offset, last - offset)
        starts = local * NATIVE_HOP
        ix = torch.as_tensor(starts[:, None] + np.arange(NATIVE), device=x.device)
        padded = torch.zeros((batch, NATIVE, 64), dtype=x.dtype, device=x.device)
        padded[first - base:last - base] = x[ix]
        # Fallback applies only to retained slots; filler slots have no effect.
        coordinates = torch.zeros(batch, dtype=torch.int64, device=x.device)
        coordinates[first - base:last - base] = torch.as_tensor(starts, device=x.device)
        pred = model(padded, coordinates)
        outputs.append(pred[first - base:last - base].cpu().numpy())
        native_calls += 1
        input_windows += batch
    result = np.concatenate(outputs)
    need(result.shape == (n, NATIVE) and np.isfinite(result).all(), 'Complete individual VAL prediction')
    return result, dict(native_forward_batches=native_calls, native192_windows=input_windows,
                        retained_native192_windows=n, padding_native192_windows=input_windows - n)


def aggregate(records):
    need(len({r['subject'] for r in records}) == len(records), 'One frozen VAL record per person')
    return dict(r=float(np.mean([r['r'] for r in records])),
                MSE=float(np.mean([r['MSE'] for r in records])), records=records)
