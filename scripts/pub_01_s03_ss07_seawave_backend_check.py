"""Explain D27's five frozen CPU-replay failures; no fits or threshold changes.

Run on 2203 only. Re-evaluate the four affected selected-model/record pairs
with the original author class on CPU and CUDA with cuDNN TF32 on/off.
The full independent replay and its original strict failures stay unchanged.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"
import numpy as np
import torch

ROOT = Path("/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_seawave_seen_reference_20261106")
GATE = "8442767e6fb1a220bab129d2c2163321e760610102fdefb986f43a06079f7476"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def score(pred, target):
    a, b = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    return dict(r=float(np.corrcoef(a, b)[0, 1]),
                MSE=math.fsum((float(x)-float(y))**2 for x, y in zip(a, b))/len(a))


def main():
    output = ROOT / "COORDINATOR_BACKEND_CHECK_20261118.json"
    assert not output.exists(), "Never overwrite or silently repeat a diagnostic"
    assert sha(ROOT / "PROTOCOL_V04.json") == GATE
    protocol = read(ROOT / "PROTOCOL_V04.json")
    for path, fingerprint in protocol["sources"].items():
        assert sha(Path(path)) == fingerprint, path
    replay = read(ROOT / "coordinator_full_replay_v01/COMPLETED.json")
    assert replay["execution_completed"] and len(replay["failed_blocks"]) == 5
    inv = read(ROOT / "INVENTORY.json")
    assert sha(ROOT / "INVENTORY.json") == protocol["inventory_sha256"]
    cases = sorted({(b["seed"], b["stage"], b["record"]) for b in replay["failed_blocks"]})
    assert len(cases) == 4
    os.sched_setaffinity(0, {40, 41, 42, 43})
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    author = ROOT / "author/EEGWaveRegressor.py"
    spec = importlib.util.spec_from_file_location("native_d27_diagnostic", author)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with np.load(protocol["train_only_norm"], allow_pickle=False) as norm:
        mean, std = norm["mean"].copy(), norm["std"].copy()
    rows, calls, presented = [], 0, 0
    wall, cpu = time.monotonic(), time.process_time()
    for seed, stage, record in cases:
        row = next(r for r in inv["phase_records"]["val"] if r["record"] == record)
        for path in (row["eeg_path"], row["envelope_path"], protocol["train_only_norm"]):
            st = Path(path).stat()
            assert inv["inputs"][path] == dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        base = ROOT / "formal" / f"seed{seed}"
        folder = base / "initial" if stage == "initial" else base / "personal" / row["subject"]
        checkpoint = folder / "SELECTED.pt"
        assert sha(checkpoint) == read(folder / "COMPLETED.json")["selected_sha256"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        raw = np.load(row["eeg_path"], mmap_mode="r", allow_pickle=False)
        eeg = raw.T if raw.shape[0] == 64 else raw
        target = np.load(row["envelope_path"], mmap_mode="r", allow_pickle=False).reshape(-1)
        n = row["common_samples"]
        x = torch.from_numpy(np.ascontiguousarray(((np.asarray(eeg[:n], np.float32)-mean)/std).astype(np.float32).T))
        failed = [b for b in replay["failed_blocks"] if (b["seed"], b["stage"], b["record"]) == (seed, stage, record)]
        modes = {}
        for name, device, tf32 in (("native_cpu", "cpu", False),
                                   ("native_cuda_tf32", "cuda", True),
                                   ("native_cuda_fp32", "cuda", False)):
            torch.backends.cudnn.allow_tf32 = tf32
            with contextlib.redirect_stdout(io.StringIO()):
                net = module.WaveNet_regressor(64, 32, 32, 1, 20, 5, .65).eval()
            net.load_state_dict(state, strict=True)
            net = net.to(device)
            source = x.to(device)
            pred = np.empty(n, np.float64)
            with torch.inference_mode():
                for start in range(0, n, 4096):
                    end = min(n, start+4096)
                    first, last = max(0, start-124), min(n, end+124)
                    y = net(source[None, :, first:last])[0, 0].cpu().numpy()
                    pred[start:end] = y[start-first:end-first]
                    calls += 1
                    presented += last-first
            assert np.isfinite(pred).all()
            entries = []
            for b in failed:
                first = max(1, b["start"])
                last = min(((n-192)//96)*96+191, b["start"]+3840)
                assert last-first == b["samples"]
                metrics = score(pred[first:last], target[first:last])
                entries.append(dict(start=b["start"], metrics=metrics,
                                    delta_from_saved={m:metrics[m]-b["expected"][m] for m in metrics},
                                    delta_from_independent_CPU={m:metrics[m]-b["observed"][m] for m in metrics}))
            modes[name] = entries
            del net, source
        rows.append(dict(seed=seed, stage=stage, record=record,
                         checkpoint_sha256=sha(checkpoint), modes=modes))
    result = dict(execution_completed=True, source_sha256=sha(Path(__file__)),
                  protocol_sha256=GATE, full_replay_sha256=sha(ROOT / "coordinator_full_replay_v01/COMPLETED.json"),
                  rows=rows, selected_models=4, full_record_backend_passes=12,
                  model_calls=calls, EEG_sample_time_presentations=presented,
                  new_fits=0, new_updates=0, new_test_reads=0, changed_tolerance=False,
                  original_full_replay_strict_pass=False, GPU=torch.cuda.get_device_name(),
                  torch_version=torch.__version__, CPU_seconds=time.process_time()-cpu,
                  wall_seconds=time.monotonic()-wall,
                  scope="Only the four pairs containing the five original failed blocks; not a new full-matrix replay.")
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
