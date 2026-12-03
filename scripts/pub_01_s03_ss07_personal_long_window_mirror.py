"""D45 explicit lightweight completion whitelist; no weights, tensors, norms or a/b."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_long_window_20261204')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    c=read(ROOT/'COMPLETED.json');assert c['passed'] and c['fits']==147 and c['all_true_Popen_wait']
    assert read(ROOT/'EXIT.json')['exit_code']==read(ROOT/'SUPERVISOR_EXIT.json')['exit_code']==read(ROOT/'REPORT_EXIT_V01.json')['exit_code']==0
    names=['COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','FITS_COMPLETED.json','FINALIZE_PROCESS.json','FINALIZE_EXIT.json','PERSONAL_E3_METRICS.json','RULES.csv','PEOPLE.csv','BLOCKS.csv','GROUPS.csv','REPORT_EXIT_V01.json','REPORT_LOG_V01.txt']
    p=read(ROOT/'PROTOCOL_V01.json')
    for seed in p['seeds']:
        for subject in p['subjects']:
            prefix=f'fits/{seed}_{subject}/';done=read(ROOT/prefix/'COMPLETED.json');ex=read(ROOT/prefix/'EXIT.json')
            assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait']
            names += [prefix+n for n in ['COMPLETED.json','EXIT.json','PREIMPORT.json','STARTED.json','PARENT_PROCESS.json','BASELINE_BRIDGE.json','MINUS1_METRICS.json','SELECTED_METRICS.json','FINAL_METRICS.json','SELECTED_CACHE.json','FINAL_CACHE.json','worker.log']]
            names += [prefix+f'EPOCH_{i:03}.json' for i in range(done['epochs'])]
    names += ['report_v01/'+p.name for p in sorted((ROOT/'report_v01').iterdir()) if p.suffix in ['.json','.csv','.png']]
    assert len(names)==len(set(names));entries=[]
    for name in names:
        p=ROOT/name;assert p.suffix in ['.json','.csv','.png','.txt','.log'] and p.is_file();entries.append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(files=len(entries),entries=entries,scientific_payload_or_deployable_parameters=False,scope='Only explicit complete scalar/epoch/exit/static figure files; not generic JSON recursion')
    target=ROOT/'LIGHT_RESULTS_V01.zip'
    with target.open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for e in entries:z.write(ROOT/e['path'],e['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(files=len(entries),members=len(entries)+1,zip_bytes=target.stat().st_size,zip_sha256=sha(target),manifest=manifest)
    with (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))
if __name__=='__main__':run()
