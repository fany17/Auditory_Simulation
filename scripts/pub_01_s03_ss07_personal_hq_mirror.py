"""D35 postcompletion allowlist, no tensors/weights/normalization/coefficients."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_hq_control_20261202')


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    p=read(ROOT/'PROTOCOL_V01.json');complete=read(ROOT/'COMPLETED.json')
    if not complete['passed'] or complete['completed']!=147 or read(ROOT/'EXIT.json')['exit_code']!=0:raise RuntimeError('Full147 complete first')
    if not read(ROOT/'report_v01/COMPLETED.json')['passed'] or read(ROOT/'REPORT_EXIT_V01.json')['exit_code']!=0:raise RuntimeError('Complete scalar report first')
    files=[]
    for name in ['SUMMARY.json','COMPLETED.json','SUPERVISOR_EXIT.json','EXIT.json','QUEUE.json','PROCESS.json',
                 'PROTOCOL_V01.json','FROZEN_V01.json','ADMISSION_4.json','ADMISSION_8.json','REPORT_EXIT_V01.json','REPORT_PROCESS_V01.json','REPORT_LOG_V01.txt']:
        files.append(ROOT/name)
    for f in sorted((ROOT/'report_v01').iterdir()):
        if not f.is_file() or f.suffix not in ['.json','.csv','.png']:raise RuntimeError('Unexpected scalar report payload '+str(f))
        files.append(f)
    for seed in p['seeds']:
        for subject in p['subjects']:
            folder=ROOT/'fits'/(str(seed)+'_'+subject);c=read(folder/'COMPLETED.json');ex=read(folder/'EXIT.json')
            if not c['passed'] or ex['exit_code']!=0 or not ex['true_Popen_wait']:raise RuntimeError('All actual exits')
            for name in ['PARENT_PROCESS.json','PREIMPORT.json','STARTED.json','PROGRESS.json','EPOCH_MINUS1.json',
                         'SELECTED.json','SELECTED_VAL.json','SELECTED_BLOCKS.csv','COMPLETED.json','EXIT.json','worker.log']:
                files.append(folder/name)
            for epoch in range(c['epochs']):files.append(folder/('EPOCH_'+str(epoch).zfill(3)+'.json'))
    rows=[]
    for f in files:
        if not f.is_file() or f.suffix not in ['.json','.csv','.png','.txt','.log'] or f.stat().st_size>2*1024**2:raise RuntimeError('Light allowlist boundary '+str(f))
        rows.append(dict(relative_path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
    if sum(r['bytes'] for r in rows)>32*1024**2:raise RuntimeError('Light total budget')
    manifest=dict(files=rows,files_count=len(rows),raw_bytes=sum(r['bytes'] for r in rows),
        production_protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),mirror_source_sha256=sha(Path(__file__)),
        payload_policy='Explicit scalar CSV/JSON/static PNG/text only; no PT/NPY/NPZ/current network/optimizer state/norm/affine coefficients; server-only paths and hashes allowed',
        expert_NN=0,optimizer_updates=0)
    with (ROOT/'LIGHT_RESULTS_V01.zip').open('xb') as out:
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f,row in zip(files,rows):z.write(f,row['relative_path'])
            z.writestr('LIGHT_MIRROR_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(files=len(rows),members=len(rows)+1,bytes=(ROOT/'LIGHT_RESULTS_V01.zip').stat().st_size,sha256=sha(ROOT/'LIGHT_RESULTS_V01.zip'),manifest=manifest)
    with (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))


if __name__=='__main__':run()
