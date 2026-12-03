"""D48 explicit two-support scalar/static whitelist; all arrays/weights/norms remain2203."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_long_window_complement_20261204')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    assert read(ROOT/'COMPLETED.json')['passed'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed'] and read(ROOT/'EXIT.json')['true_Popen_wait'] and read(ROOT/'EXIT.json')['exit_code']==0
    assert read(ROOT/'REPORT_EXIT_V01.json')['exit_code']==0 and read(ROOT/'report_v01/COMPLETED.json')['passed']
    names=['COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','PROCESS.json','WORKER_PROCESS.json','PREIMPORT.json','STARTED.json','BRIDGE.json','REPORT_EXIT_V01.json','REPORT_LOG_V01.txt','worker.log','supervisor.log','CACHE_MANIFEST.json','INFERENCE_COSTS.json','ACTUAL_INPUT_READS.json','PROGRESS.json','SHARED_TRAINING_COST_REFERENCE.json']
    names += list(read(ROOT/'PROTOCOL_V01.json')['expected_rows'])
    names += ['report_v01/'+p.name for p in sorted((ROOT/'report_v01').iterdir()) if p.suffix in ['.json','.csv','.png']]
    assert len(names)==len(set(names));entries=[]
    for n in names:
        p=ROOT/n;assert p.suffix in ['.json','.csv','.png','.log','.txt'] and p.is_file();entries.append(dict(path=n,bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(files=len(entries),entries=entries,payloads_weights_or_deployable_coefficients=False,scope='Explicit complete scalar tables/exit/static-figure whitelist')
    target=ROOT/'LIGHT_RESULTS_V01.zip'
    with target.open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for e in entries:z.write(ROOT/e['path'],e['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(zip_bytes=target.stat().st_size,zip_sha256=sha(target),files=len(entries),members=len(entries)+1,manifest=manifest)
    with (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))
if __name__=='__main__':run()
