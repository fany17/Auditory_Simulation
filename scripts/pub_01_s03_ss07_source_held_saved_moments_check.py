"""Independent CPU audit of existing D33 Adam states. No models/data/updates."""
import os
os.environ.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_source_held_reliability_20261130')

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda: f.read(1024*1024), b''): h.update(v)
    return h.hexdigest()

def main():
    start = time.monotonic()
    torch.set_num_threads(4)
    source = ROOT/'T_RESUME_MOMENTS_V02.pt'
    receipt = json.loads((ROOT/'T_RESUME_CHECK_V02.json').read_text())
    assert sha(source) == receipt['moments_state_sha256']
    states = torch.load(source, map_location='cpu', weights_only=True)
    a, b = states['original'], states['replayed']
    assert a['param_groups'] == b['param_groups']
    assert a['state'].keys() == b['state'].keys()
    changes, fields, violations = [], 0, 0
    for pid in sorted(a['state']):
        assert a['state'][pid].keys() == b['state'][pid].keys()
        for key, tensor in a['state'][pid].items():
            other = b['state'][pid][key]
            assert tensor.dtype == other.dtype and tensor.shape == other.shape
            if key not in ('exp_avg', 'exp_avg_sq'):
                assert torch.equal(tensor, other)
                continue
            fields += 1
            assert tensor.dtype == torch.float32
            x, y = tensor.numpy().astype(np.float64), other.numpy().astype(np.float64)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            delta = np.abs(x-y)
            scale = np.maximum(np.abs(x), np.abs(y))
            bad = delta > (2.0**-21 * scale + 2.0**-147)
            violations += int(bad.sum())
            if np.any(delta):
                changes.append(dict(parameter_id=pid, field=key, changed=int(np.count_nonzero(delta)),
                    failed_elements=int(bad.sum()), maximum_absolute=float(delta.max()),
                    maximum_relative=float(np.divide(delta, scale, out=np.zeros_like(delta), where=scale>0).max())))
    assert fields == 332 and {(x['parameter_id'],x['field']) for x in changes} == {(164,'exp_avg'),(164,'exp_avg_sq')}
    for x in changes:
        old = next(r for r in receipt['moments'] if r['parameter']=='head.0.weight' and r['field']==x['field'])
        assert x['changed'] == old['different_elements']
        assert x['maximum_absolute'] == old['maximum_absolute_difference']
        assert x['maximum_relative'] == old['maximum_relative_difference']
    assert violations > 0 and receipt['passed'] is False
    result = dict(audit_passed=True, T_continuation_criterion_passed=False,
        scope='Independent saved Adam state comparison only; no renewed NN/optimizer or claims of future trajectory equivalence',
        source_sha256=sha(Path(__file__)), moments_sha256=sha(source), receipt_sha256=sha(ROOT/'T_RESUME_CHECK_V02.json'),
        moment_fields=fields, changes=changes, failed_elements=violations,
        parameter_groups_steps_other_fields_exact=True, signal_reads=0, model_constructions=0, NN_calls=0, optimizer_updates=0,
        elapsed_seconds=time.monotonic()-start)
    with (ROOT/'COORDINATOR_SAVED_MOMENTS_CHECK.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(result))

if __name__=='__main__': main()
