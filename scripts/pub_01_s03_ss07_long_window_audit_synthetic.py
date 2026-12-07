"""D44 audit-definition checks with synthetic numbers only, never task signals."""
import hashlib
import json
import os
from pathlib import Path
import time

os.sched_setaffinity(0, [4, 5, 6, 7])
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
start = time.monotonic()
import numpy as np
import librosa
from scipy import signal
import pub_01_s03_ss07_long_window_audit_core as core

random = np.random.default_rng(440044)
audio = random.normal(0, .1, 5397).astype(np.float32)
window = signal.windows.hann(1200, sym=False)
_, _, z = signal.stft(audio.astype(np.float64), fs=48000, window=window, nperseg=1200,
                      noverlap=825, nfft=1200, detrend=False, return_onesided=True,
                      boundary='zeros', padded=False, scaling='spectrum')
weights = librosa.filters.mel(sr=48000, n_fft=1200, n_mels=10, fmin=0, fmax=5000,
                             htk=False, norm='slaney', dtype=np.float64)
mel128 = (np.abs(z.T * window.sum()) ** 2) @ weights.T
reference = signal.resample_poly(mel128, 1, 2, axis=0,
                                 window=signal.firwin(41, .5, window=('kaiser', 5)), padtype='constant')
error = 0.0
for frame in (0, len(reference) // 2, len(reference) - 1):
    actual = core.frame_reference(audio, frame)
    difference = float(np.max(np.abs(actual.astype(np.float64) - reference[frame].astype(np.float32))))
    assert difference <= 2e-6 * max(1, float(np.max(np.abs(reference[frame]))))
    error = max(error, difference)
x = random.normal(size=31)
y = random.normal(size=31)
scored = core.score(x, y)
assert abs(scored['r'] - np.corrcoef(x, y)[0, 1]) < 2e-14
assert core.score(np.ones(31), y)['r'] == 0
try:
    core.score(np.array([np.nan, 1.]), np.array([1., 2.]))
except ValueError:
    rejected = True
else:
    raise AssertionError('Nonfinite score must be rejected')
summary = core.aggregate([dict(subject='a', r=.2, MSE=1), dict(subject='a', r=.4, MSE=3),
                          dict(subject='b', r=.8, MSE=8)])
assert abs(summary['r'] - .55) < 1e-15 and summary['MSE'] == 5
receipt = dict(passed=True, manual_frame_vs_scipy_stft_librosa_resample_maxabs=error,
               unbalanced_person_macro=True, constant_and_nonfinite_cases=True,
               actual_signals_read=0, model_imports=0, NN=0, optimizer_updates=0,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
               wall_seconds=time.monotonic() - start, CPU_affinity=sorted(os.sched_getaffinity(0)))
path = Path(__file__).parent / 'COORDINATOR_AUDIT_SYNTHETIC.json'
with path.open('x') as file:
    json.dump(receipt, file, indent=2, allow_nan=False)
    file.write('\n')
print(json.dumps(receipt))
