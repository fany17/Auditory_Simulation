"""D38 explicit scalar whitelist; no generic JSON/model/prediction collection."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_internal_representation_readout_20261203')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    assert read(ROOT/'COMPLETED.json')['passed'] and read(ROOT/'EXIT.json')['exit_code']==0
    assert read(ROOT/'EXIT.json')['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed']
    assert read(ROOT/'report_v01/REPORT_COMPLETED.json')['passed']
    names=['COMPLETED.json','EXTRACTION_COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','PROCESS.json','WORKER_PROCESS.json','PREIMPORT.json','STARTED.json',
           'START_RESOURCE.json','PROGRESS.json','INNER_SELECTION_FROZEN.json','PROTOCOL_V01.json','FROZEN_V01.json',
           'REPORT_EXIT_V01.json','REPORT_LOG_V01.txt','worker.log','supervisor.log']
    tables=['SCALAR_BRIDGE','NORMAL_EQUATIONS','INNER_SEGMENTS','INNER_PEOPLE','INNER_CANDIDATES','INNER_SHARED_CANDIDATES','OUTER_SEGMENTS','OUTER_PEOPLE','RULES','FAMILY','PAIR_PEOPLE','PAIR_SEEDS','PAIR_FAMILY']
    files=[ROOT/n for n in names]+[ROOT/(n+'.csv') for n in tables]
    files+=sorted((ROOT/'report_v01').glob('*.json'))+sorted((ROOT/'report_v01').glob('*.png'))
    entries=[]
    for p in files:
        assert p.is_file() and p.suffix in ['.json','.csv','.png','.log','.txt']
        assert not any(word in p.name for word in ['MODEL','OOF','SERVER_ONLY'])
        entries.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(entries=entries,files=len(entries),raw_bytes=sum(e['bytes'] for e in entries),scientific_arrays=False,coefficients=False,TRAIN_statistics_arrays=False)
    archive=ROOT/'LIGHT_RESULTS_V01.zip'
    # Preserve the production root limit even with the temporary scalar mirror bundle.
    occupied=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    assert occupied+manifest['raw_bytes']+1024**2<1024**3
    with archive.open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for e in entries:z.write(ROOT/e['path'],e['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(zip_bytes=archive.stat().st_size,zip_sha256=sha(archive),files=len(entries),members=len(entries)+1,manifest=manifest)
    (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))
if __name__=='__main__':run()
