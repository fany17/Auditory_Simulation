"""D44 independent numeric definitions; no production implementation imports.

Only called on server2203 after explicit artifact/source binding. No optimization.
"""
import math


def score(x, y):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or not x.size:
        raise ValueError('One nonempty common physical scoring interval required')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite physical scoring input')
    dx, dy = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(dx) * np.linalg.norm(dy)
    if not np.isfinite(denominator):
        raise ValueError('Nonfinite physical score statistic')
    r = float(np.sum(dx * dy) / denominator) if denominator > 0 else 0.0
    mse = float(np.sum((x - y) ** 2) / len(x))
    if not math.isfinite(r) or abs(r) > 1 + 1e-12 or not math.isfinite(mse):
        raise ValueError('Invalid physical score')
    return dict(r=r, MSE=mse)


def aggregate(blocks):
    people = {}
    for b in blocks:
        people.setdefault(b['subject'], []).append(b)
    if not people:
        raise ValueError('Empty participant support')
    person = []
    for subject in sorted(people):
        rows = people[subject]
        person.append(dict(subject=subject, blocks=len(rows),
                           r=math.fsum(x['r'] for x in rows) / len(rows),
                           MSE=math.fsum(x['MSE'] for x in rows) / len(rows)))
    return dict(r=math.fsum(x['r'] for x in person) / len(person),
                MSE=math.fsum(x['MSE'] for x in person) / len(person), people=person)


def frame_reference(audio, frame64):
    """One 64Hz frame: scalar band construction, explicit centered FFT and FIR.

    No scipy/librosa/production feature imports. Reflects the frozen *definition*,
    not a claim of hardware alignment or a full feature re-extraction.
    """
    import numpy as np
    if audio.ndim != 1 or audio.dtype != np.float32:
        raise ValueError('Original mono FP32 waveform required')
    n128 = len(audio) // 375 + 1
    if not 0 <= frame64 < (n128 + 1) // 2:
        raise ValueError('Output frame outside frozen geometry')
    upper_mel = 15.0 + math.log(5000.0 / 1000.0) * 27.0 / math.log(6.4)
    mel_edges = [i * upper_mel / 11 for i in range(12)]
    hz_edges = [m * (200.0 / 3) if m < 15 else
                1000 * math.exp((m - 15) * math.log(6.4) / 27)
                for m in mel_edges]
    weights = np.zeros((601, 10), dtype=np.float64)
    for k in range(601):
        frequency = k * 48000.0 / 1200
        for band in range(10):
            left, middle, right = hz_edges[band:band + 3]
            if left < frequency <= middle:
                weights[k, band] = (frequency - left) / (middle - left)
            elif middle < frequency < right:
                weights[k, band] = (right - frequency) / (right - middle)
            weights[k, band] *= 2.0 / (right - left)
    # firwin(41, .5, Kaiser(beta=5), scale=True), written independently.
    offset = np.arange(-20, 21, dtype=np.float64)
    taps = .5 * np.sinc(.5 * offset) * np.i0(5 * np.sqrt(1 - (offset / 20) ** 2)) / np.i0(5)
    taps /= taps.sum()
    window = np.array([.5 - .5 * math.cos(2 * math.pi * t / 1200) for t in range(1200)])
    answer = np.zeros(10, dtype=np.float64)
    for j, tap in enumerate(taps):
        frame128 = frame64 * 2 + 20 - j
        if not 0 <= frame128 < n128:
            continue
        a, b = frame128 * 375 - 600, frame128 * 375 + 600
        values = np.zeros(1200, dtype=np.float64)
        lo, hi = max(a, 0), min(b, len(audio))
        if lo < hi:
            values[lo - a:hi - a] = audio[lo:hi]
        transformed = np.fft.rfft(values * window)
        powers = transformed.real ** 2 + transformed.imag ** 2
        answer += tap * np.sum(powers[:, None] * weights, axis=0)
    return answer.astype(np.float32)


def target_statistics(records, feature_paths, chunk=16384):
    """Independent two-pass TRAIN prefix moments; no window-overlap weighting."""
    import numpy as np
    mel = {s: np.load(p, mmap_mode='r', allow_pickle=False) for s, p in feature_paths.items()}
    envelopes = {}
    count = 0
    sums = np.zeros(11, dtype=np.float64)
    for row in records:
        p = row['envelope_path']
        if p not in envelopes:
            envelopes[p] = np.load(p, mmap_mode='r', allow_pickle=False).reshape(-1)
        n = row['common_samples']
        last = n - (n - 1920) % 960
        if last < 1920:
            raise ValueError('Missing complete TRAIN window')
        for a in range(0, last, chunk):
            b = min(last, a + chunk)
            values = np.empty((b - a, 11), dtype=np.float64)
            values[:, 0] = envelopes[p][a:b]
            values[:, 1:] = mel[row['story']][a:b]
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite TRAIN statistics')
            count += b - a
            sums += np.sum(values, axis=0)
    if count != 24107520:
        raise ValueError('Original TRAIN union support differs')
    mean = sums / count
    squared = np.zeros(11, dtype=np.float64)
    for row in records:
        n = row['common_samples']
        last = n - (n - 1920) % 960
        for a in range(0, last, chunk):
            b = min(last, a + chunk)
            values = np.empty((b - a, 11), dtype=np.float64)
            values[:, 0] = envelopes[row['envelope_path']][a:b]
            values[:, 1:] = mel[row['story']][a:b]
            squared += np.sum((values - mean) ** 2, axis=0)
    variance = squared / count
    constant = variance == 0
    std = np.sqrt(variance)
    std[constant] = 1
    return dict(count=count, mean=mean, std=std, constant=constant)


def positive_affine(records, flat_path, segments):
    """Six authorized TRAIN OLS audits use saved predictions, never new NN."""
    import numpy as np
    if len(records) != 426 or len(segments) != len(records):
        raise ValueError('All and only 426 TRAIN prediction segments required')
    wave = np.load(flat_path, mmap_mode='r', allow_pickle=False)
    if wave.shape != (24297126,) or wave.dtype != np.float64:
        raise ValueError('Frozen full TRAIN physical FP64 cache required')
    total = 0
    sx, sy = [], []
    for row, segment in zip(records, segments):
        if segment['record'] != row['record'] or segment['start'] != total or segment['stop'] != total + row['common_samples'] or segment['target_path'] != row['envelope_path']:
            raise ValueError('Original TRAIN record ordering and common coordinates')
        x = wave[segment['start']:segment['stop']]
        y = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)
        n = row['common_samples']
        if x.shape != (n,) or x.dtype != np.float64 or not np.isfinite(x).all() or not np.isfinite(y[:n]).all():
            raise ValueError('Frozen complete TRAIN prediction/target support')
        total += n
        sx.append(float(np.sum(x, dtype=np.float64)))
        sy.append(float(np.sum(y[:n], dtype=np.float64)))
    if total != 24297126:
        raise ValueError('All 426 TRAIN records must enter global OLS')
    mx, my = math.fsum(sx) / total, math.fsum(sy) / total
    xx, xy = [], []
    for row, segment in zip(records, segments):
        x = wave[segment['start']:segment['stop']]
        y = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)[:len(x)]
        dx, dy = np.asarray(x, np.float64) - mx, np.asarray(y, np.float64) - my
        xx.append(float(np.dot(dx, dx)))
        xy.append(float(np.dot(dx, dy)))
    denominator = math.fsum(xx)
    if not math.isfinite(denominator) or denominator <= 0:
        return dict(passed=False, reason='zero_or_invalid_prediction_variance', count=total)
    a = math.fsum(xy) / denominator
    b = my - a * mx
    return dict(passed=math.isfinite(a) and math.isfinite(b) and a > 0,
                count=total, a=a, b=b, mean_prediction=mx, mean_target=my,
                centered_xx=denominator, centered_xy=math.fsum(xy))
