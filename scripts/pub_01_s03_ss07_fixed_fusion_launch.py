"""One-time stdlib guard; exec the immutable D30 supervisor without a NN pilot."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_fusion_diagnostic_20261130')
PYTHON = '/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


frozen = json.loads((ROOT/'FROZEN.json').read_text())
assert digest(ROOT/'PROTOCOL_V01.json') == frozen['protocol_sha256'], 'Frozen actual protocol SHA'
protocol = json.loads((ROOT/'PROTOCOL_V01.json').read_text())
assert digest(protocol['source_path']) == frozen['source_sha256'] == protocol['source_sha256'], 'Frozen actual runner SHA'
assert not any((ROOT/name).exists() for name in ['LAUNCH_GUARD.json', 'STARTED.json', 'EXIT.json']), 'No rerun'
query = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader'], text=True)
clients = [line.strip() for line in query.splitlines() if line.strip()]
assert not any(line.split(',')[0].strip() == protocol['GPU'] for line in clients), 'Selected GPU must have zero existing compute clients'
assert shutil.disk_usage(ROOT).free >= protocol['limits']['SATA_reserve_bytes'], 'SATA reserve'
os.sched_setaffinity(0, protocol['cpu_affinity'])
assert len(os.sched_getaffinity(0)) == 4
with (ROOT/'LAUNCH_GUARD.json').open('x') as f:
    json.dump(dict(passed=True, GPU=protocol['GPU'], existing_compute_clients=clients,
                   protocol_sha256=frozen['protocol_sha256'], source_sha256=frozen['source_sha256'],
                   guard_source_sha256=digest(__file__), pid=os.getpid(), uid=os.getuid(),
                   affinity=sorted(os.sched_getaffinity(0)), real_NN_calls=0), f, indent=2)
    f.write('\n'); f.flush(); os.fsync(f.fileno())
os.execve(PYTHON, [PYTHON, '-B', protocol['source_path'], 'supervise'], dict(os.environ))
