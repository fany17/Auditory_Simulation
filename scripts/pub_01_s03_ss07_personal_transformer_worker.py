"""Durable owner of one D29 native training child's authentic wait status."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')
TRAIN_PY = '/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'
TRAIN = ROOT / 'input/pub_01_s03_ss07_personal_transformer_train.py'
GATED = "import os,sys;f=int(sys.argv[1]);t=os.read(f,1);os.close(f);(os.execv(sys.argv[2],sys.argv[2:]) if t==b'1' else sys.exit(74))"


def identity(pid):
    p = Path(f'/proc/{pid}')
    fields = (p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid, uid=p.stat().st_uid, startticks=int(fields[19]))


def publish(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def run(seed, subject, slot):
    label = f'{seed}_{subject}'
    folder = ROOT / f'fits/seed{seed}/{subject}'
    assert not folder.exists() and not (ROOT/f'workers/{label}_PROCESS.json').exists(), 'Never repeat a formal case'
    protocol = ROOT/'PROTOCOL_V01.json'
    fingerprint = hashlib.sha256(protocol.read_bytes()).hexdigest()
    approval = json.loads((ROOT/'FORMAL_EXECUTION_REVIEW.json').read_text())
    assert approval['passed'] and approval['protocol_sha256'] == fingerprint
    argv = [TRAIN_PY, '-B', str(TRAIN), '--seed', str(seed), '--subject', subject]
    started = time.monotonic()
    rd, wr = os.pipe()
    with (ROOT/f'workers/{label}.log').open('x') as log:
        try:
            worker = subprocess.Popen([TRAIN_PY,'-B','-c',GATED,str(rd),*argv],pass_fds=(rd,),
                                      stdout=log,stderr=subprocess.STDOUT)
            os.close(rd)
            rd = None
            who = identity(worker.pid)
            publish(ROOT/f'workers/{label}_PROCESS.json',dict(**who, argv=argv, slot=slot,
                    GPU=os.environ['CUDA_VISIBLE_DEVICES'], supervisor=identity(os.getpid()),
                    started_monotonic=started, protocol_sha256=fingerprint))
            assert os.write(wr,b'1') == 1
        finally:
            if rd is not None:
                os.close(rd)
            os.close(wr)
        code = worker.wait()
    complete = folder/'COMPLETED.json'
    passed, error = False, None
    try:
        data = json.loads(complete.read_text())
        passed = bool(data['passed'] and data['seed'] == seed and data['subject'] == subject
                      and all(data['process'][k] == who[k] for k in who)
                      and data['protocol_sha256'] == fingerprint)
    except (OSError,ValueError,KeyError) as exc:
        error = str(exc)
    publish(ROOT/f'workers/{label}_EXIT.json',dict(**who, returncode=code, complete=passed,
            actual_Popen_wait=True, completion_check_error=error,
            worker_wall_seconds_observed=time.monotonic()-started,
            supervisor=identity(os.getpid()), protocol_sha256=fingerprint))
    if code != 0 or not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--subject',required=True)
    cli.add_argument('--slot',type=int,required=True)
    a=cli.parse_args()
    run(a.seed,a.subject,a.slot)
