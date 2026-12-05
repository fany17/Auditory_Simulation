"""D34 coordinator: independent metadata/binding review, no scientific imports."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')
PROTOCOL_SHA = 'a765b234314ed542cfada690c5b162f3ce50ea9252d646e451bb73b64b6bafc6'
DECISION_SHA = '61f54297c700caa04e7f63ebc3eaee5fd519452df15e37567fa7a09bd0c16b21'
INPUTS_SHA = 'f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c'
MASK_SHA = 'c655eda48e136de39c686bcedd04049d4bfc4414bfd201d38119aea36f869c22'
RUNTIME = {
    '_run': 'f335e8f12e3478a828a85e0a7413db7d6ca80349d168484c5b76fedd7e908785',
    '_model': 'd58adefc4d13f839b3cbd5cae6825c63aea270f25189be240b508e40dcc7f55c',
    '_data': '15c08dfc5ff3ff0ff70dc4ce45292a5c503555d496fa0764b9bff1428e33e7f4',
    '_eval': '9e24870e45c06f8d332c5afe23b49dc429f9d51c81038a2dddc8621283fcaf1b',
}
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    return json.loads(Path(path).read_text())
def require(value, description):
    if not value:
        raise RuntimeError(description)

def main():
    protocol_path = ROOT / 'PROTOCOL_V02.json'
    p = read(protocol_path)
    require(sha(protocol_path) == PROTOCOL_SHA, 'Protocol version')
    require(read(ROOT/'FROZEN_V02.json')['protocol_sha256'] == PROTOCOL_SHA, 'Frozen')
    require(not (ROOT/'SUPERVISOR_PROCESS.json').exists(), 'Already launched')
    require(not (ROOT/'EXECUTION_REVIEW.json').exists(), 'Existing review is immutable')
    for path, expected in p['source_files'].items():
        require(sha(path) == expected, 'Changed source/asset: '+path)
    for suffix, expected in RUNTIME.items():
        path = ROOT/'input_v05'/('pub_01_s03_ss07_hq_decaf'+suffix+'.py')
        require(sha(path) == expected, 'Runtime binding')
    require(sha(ROOT/'COORDINATOR_EXECUTION_DECISION_FORMAL.md') == DECISION_SHA, 'Scientific decision')
    ip = ROOT.parent/'s03_personal_transformer_control_20261118/INPUTS.json'
    mp = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
    require(sha(ip) == INPUTS_SHA and sha(mp) == MASK_SHA, 'Prior manifest/mask identities')
    inputs = read(ip)
    rows = inputs['phases']
    paths = {r[k] for phase in ['train','val'] for r in rows[phase] for k in ['eeg_path','envelope_path']}
    require(set(p['array_stamps']) == paths and len(paths) == 521, 'Exact existing asset list')
    for path, expected in p['array_stamps'].items():
        stat = Path(path).stat()
        require(dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns) == expected, 'Changed array stamp')
    require(len(rows['train']) == 426 and len(rows['val']) == 49, 'Record support')
    require(len({r['subject'] for r in rows['val']}) == 49, 'Person support')
    eligible = [b for b in read(mp)['blocks'] if b['eligible']]
    require(len(eligible) == 752 and sum(b['samples'] for b in eligible) == 2887631, 'Original scoring support')
    def geometry(phase, length):
        tiles = [r['common_samples']//length for r in rows[phase]]
        return dict(windows=sum(tiles),calls=sum(math.ceil(n/64) for n in tiles),
                    forecaster_windows=sum(n-1 for n in tiles),
                    forecaster_calls=sum(math.ceil((n-1)/64) for n in tiles))
    ht,hv,dt,dv = [geometry(phase,length) for phase,length in [('train',320),('val',320),('train',224),('val',224)]]
    grid = sum((r['common_samples']-448)//89+1 for r in rows['train'])
    require(grid == 271064 and grid//64 == 4235, 'DECAF actual train grid')
    budget = {
        'update_cap': 3*(1000*6 + 2*10*(grid//64)),
        'raw_target_presentations_cap': 3*(1000*6*64*320 + 2*10*(grid//64)*64*224),
        'posttraining_EEG_windows_cap': 3*(ht['windows']+100*hv['windows'])+6*(dt['windows']+10*dv['windows']),
        'posttraining_EEG_calls_cap': 3*(ht['calls']+100*hv['calls'])+6*(dt['calls']+10*dv['calls']),
        'posttraining_forecaster_windows_cap': 3*(dt['forecaster_windows']+11*dv['forecaster_windows']),
        'posttraining_forecaster_calls_cap': 3*(dt['forecaster_calls']+11*dv['forecaster_calls']),
    }
    for key,value in budget.items():
        require(p[key] == value, 'Independent budget mismatch: '+key)
    receipt_paths = [
        ('engineering_v01/COMPLETED.json','ENGINEERING_WORKER_EXIT.json'),
        ('loss_correction_v02/COMPLETED.json','LOSS_CORRECTION_V02_EXIT.json'),
        ('geometry_check_v01/COMPLETED.json','GEOMETRY_CHECK_V01_EXIT.json'),
        ('finite_check_v01/COMPLETED.json','FINITE_CHECK_V01_EXIT.json'),
    ]
    evidence={}
    for completed, exitname in receipt_paths:
        c,x=read(ROOT/completed),read(ROOT/exitname)
        require(c['passed'] and x['exit_code'] == 0 and x['true_Popen_wait'], 'True engineering completion')
        evidence[completed] = dict(sha256=sha(ROOT/completed),exit_path=exitname,exit_sha256=sha(ROOT/exitname))
    require(read(ROOT/'engineering_v01/COMPLETED.json')['TRAIN_optimizer_updates'] == 12, 'Engineering update cap')
    finite=read(ROOT/'finite_check_v01/COMPLETED.json')
    require(len(finite['cases']) == 5 and all(c['rejected'] for c in finite['cases']) and finite['true_constant_r_zero'], 'Finite regression cases')
    for suffix in ['_run','_eval','_model','_data']:
        path=str(ROOT/'input_v05'/('pub_01_s03_ss07_hq_decaf'+suffix+'.py'))
        require(finite['source_files'][path] == RUNTIME[suffix], 'Finite regression runtime identity')
    require(p['resume_allowed'] is False and len(p['jobs']) == 9, 'Fresh nine-fit contract')
    value = dict(
        passed=True,review='PASS_WITH_LIMITATIONS',protocol_sha256=PROTOCOL_SHA,
        reviewed_at_UTC=datetime.now(timezone.utc).isoformat(),
        reviewer_source_sha256=sha(__file__),runtime_sha256=RUNTIME,
        source_assets_checked=len(p['source_files']),array_stamps_checked=len(paths),
        raw_array_hashing=False,scientific_array_reads=0,NN=0,optimizer_updates=0,
        independent_metadata_budgets=budget,evidence=evidence,
        manually_reviewed=[
            'Original full-model engineering, TRAIN-only normalization and matched current-branch initialization.',
            'Corrected DECAF smoothed-PCC derivative, including constant prediction/nonconstant target.',
            'HQ 100 validation checkpoints; DECAF deployment-only selection, maximum10/patience3.',
            'Cached raw sigmoid previous224 last192; same-current prior0/reverse; selected cache reuse.',
            'Original752 mask, positive TRAIN-only affine calibration, native and shared no-warmup diagnostics.',
            'Final finite guards and explicit cost assertions; proc disappearance/VmRSS exit race goes to normal poll/wait.',
            'Fresh-start-only and two bounded GPU workers; no author training main, old test or external data.'
        ],
        limitations=[
            'Engineering confirms execution, not performance; no formal fit has run at review time.',
            'Repeated internal development data; no independent SOTA or publication conclusion.',
            'Different training budgets and checkpoint opportunities remain disclosed.',
            'Offline window context, lag0 and dense warmup/normalization/calibration are adaptations.',
            'HQ zero-norm gradient uses a finite-limit guard, not equivalence to original NaN autograd.',
            'Fresh starts only; no next-step resume equivalence claim.',
            'Array binding uses exact existing paths and OS size/mtime, not content hashes.'
        ],
        authorized_action='Launch exactly the frozen input_v05 PROTOCOL_V02 nine-fit queue once; no new engineering/pilot/grid.'
    )
    with (ROOT/'EXECUTION_REVIEW.json').open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(value,indent=2))

if __name__ == '__main__':
    main()

