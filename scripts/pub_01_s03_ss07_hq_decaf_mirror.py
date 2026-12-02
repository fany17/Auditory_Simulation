"""D34 server-only whitelist pack: scalar evidence, never model/cache payloads."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def run():
    full=json.loads((ROOT/'COMPLETED.json').read_text())
    if not full['passed'] or full['neural_fits']!=9:raise RuntimeError('Complete matrix only')
    paths=[ROOT/name for name in ['COMPLETED.json','SUPERVISOR_EXIT.json','SUPERVISOR_PROCESS.json','QUEUE_STATE.json',
        'PROTOCOL_V02.json','FROZEN_V02.json','REPORT_V01_EXIT.json','REPORT_SOURCE_V01.py']]
    identities=[]
    for job in full['jobs']:
        folder=ROOT/'fits'/(job['role']+'_seed'+str(job['seed']))
        ex=json.loads((folder/'EXIT.json').read_text())
        if ex['exit_code']!=0 or not ex['true_Popen_wait']:raise RuntimeError('True worker exit0 required')
        for name in ['PREIMPORT.json','STARTED.json','PROGRESS.json','SELECTED.json','HISTORY.json','EXIT.json',
            'CACHE_MANIFEST.json','CALIBRATION_RECEIPT.json','COMPLETED.json','PARENT_OBSERVED_PROCESS.json','WORKER.log']:
            paths.append(folder/name)
        for mode in job['rules']:
            for kind in ['BLOCKS','PEOPLE','STORIES','NATIVE']:paths.append(folder/(mode+'_'+kind+'.csv'))
        for name in ['CURRENT.pt','SELECTED.pt','TRAIN_AFFINE.npz','SELECTED_CACHE.npz','prior0_CACHE.npz','reverse_CACHE.npz']:
            p=folder/name
            if p.exists():
                s=p.stat();identities.append(dict(server_path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha(p),server_only=True))
    with (ROOT/'SERVER_ONLY_ARTIFACTS.json').open('x') as f:json.dump(identities,f,indent=2);f.write('\n')
    paths.append(ROOT/'SERVER_ONLY_ARTIFACTS.json')
    paths.extend(p for p in (ROOT/'report_v01').iterdir() if p.suffix.lower() in ['.png','.csv','.json'])
    paths=sorted(set(paths));manifest=[]
    for p in paths:
        if not p.is_file() or p.suffix.lower() not in ['.json','.csv','.png','.log','.py']:raise RuntimeError('Whitelist only '+str(p))
        if p.name in ['TRAIN_AFFINE.json','TRAIN_NORM.json','FINAL_GATE.json']:raise RuntimeError('Deployable parameters forbidden')
        manifest.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    with (ROOT/'FINAL_LIGHT_MANIFEST_V01.json').open('x') as f:json.dump(dict(files=manifest,server_only_artifacts=len(identities),no_array_or_checkpoint_payloads=True),f,indent=2);f.write('\n')
    archive=ROOT/'FINAL_LIGHT_V01.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,p.relative_to(ROOT).as_posix())
        z.write(ROOT/'FINAL_LIGHT_MANIFEST_V01.json','FINAL_LIGHT_MANIFEST_V01.json')
    print(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(paths),server_only_artifact_count=len(identities))))


if __name__=='__main__':run()
