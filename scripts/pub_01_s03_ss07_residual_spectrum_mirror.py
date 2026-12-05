"""D36 scalar tables/figures and transparent EXIT1+finalize EXIT0 receipts."""
import hashlib
import json
from pathlib import Path
import zipfile
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def run():
    assert read(ROOT/'EXIT.json')['exit_code']==1 and read(ROOT/'finalize_v02/EXIT.json')['exit_code']==0
    assert read(ROOT/'finalize_v02/COMPLETED.json')['passed'] and read(ROOT/'REPORT_EXIT_V02.json')['exit_code']==0
    names=['COMPLETED.json','COVERAGE.json','PROTOCOL_V01.json','FROZEN_V01.json','PROCESS.json','PREIMPORT.json','EXIT.json','FAILURE.json','SUPERVISOR_FAILURE.json','worker.log',
           'SYNTHETIC_COMPLETED_V01.json','FINALIZER_IO_SYNTHETIC_V01_FAILED.json','FINALIZER_IO_CHECK_V01_SOURCE.py','FINALIZER_IO_SYNTHETIC_V02.json','REPORT_EXIT_V02.json','REPORT_LOG_V02.txt']
    files=[ROOT/n for n in names]
    files += [ROOT/'finalize_v02'/n for n in ['COMPLETED.json','EXIT.json','PROCESS.json','worker.log']]
    files += sorted((ROOT/'tables').glob('*.csv'))+sorted((ROOT/'report_v01').iterdir())
    rows=[]
    for f in files:
        assert f.is_file() and f.suffix in ['.json','.csv','.png','.log','.txt','.py']
        rows.append(dict(path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
    manifest=dict(files=rows,count=len(rows),raw_bytes=sum(r['bytes'] for r in rows),original_worker_exit=1,verified_finalize_exit=0,scientific_cache_or_weights_included=False,NN=0,optimizer_updates=0)
    with (ROOT/'LIGHT_RESULTS_V01.zip').open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for entry in rows:z.write(ROOT/entry['path'],entry['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    root_bytes=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    assert root_bytes<32*1024**2
    result=dict(files=len(rows),members=len(rows)+1,zip_bytes=(ROOT/'LIGHT_RESULTS_V01.zip').stat().st_size,zip_sha256=sha(ROOT/'LIGHT_RESULTS_V01.zip'),actual_root_bytes=root_bytes,manifest=manifest)
    with (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='manifest'}))
if __name__=='__main__':run()
