"""D42 explicit lightweight completion-only whitelist, no payload or parameters."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_c6_heldout_20261203')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    assert read(ROOT/'COMPLETED.json')['passed'] and read(ROOT/'EXIT.json')['exit_code']==0 and read(ROOT/'EXIT.json')['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed']
    assert read(ROOT/'report_v01/COMPLETED.json')['passed']
    names=['COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','PROCESS.json','WORKER_PROCESS.json','PREIMPORT.json','STARTED.json','PROTOCOL_V01.json','FROZEN_V01.json','PROTOCOL_V02.json','FROZEN_V02.json','GROUP_SCHEMA_CORRECTION_V02.json','SYNTHETIC_V02.json','SYNTHETIC_EXIT_V02.json','T_BRIDGE.json','SYNTHETIC_V01.json','SYNTHETIC_EXIT_V01.json','CACHE_MANIFEST.json','ACTUAL_INPUT_READS.json','INFERENCE_COSTS.json','REPORT_EXIT_V01.json','REPORT_LOG_V01.txt','worker.log','supervisor.log']
    names += [n+'.csv' for n in ['BLOCKS','PEOPLE','RULES','GROUPS','PAIR_PEOPLE','PAIR_SUMMARY','C_SCORE_MEAN_REFERENCE','ORIGINAL_T_CHECKS']]
    names += ['report_v01/'+n for n in ['COMPLETED.json','01_ALL_TW_C_AND_C6.png','02_PAIRED_PEOPLE.png','03_GROUP_AND_COST.png']]
    entries=[]
    for name in names:
        p=ROOT/name;assert p.is_file() and p.suffix in ['.json','.csv','.png','.txt','.log'] and not p.is_relative_to(ROOT/'cache')
        entries.append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(entries=entries,files=len(entries),raw_bytes=sum(r['bytes'] for r in entries),scientific_arrays=False,weights_or_parameters=False,only_scalar_tables_static_figures_and_manifests=True)
    archive=ROOT/'LIGHT_RESULTS_V01.zip'
    occupied=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    assert occupied+manifest['raw_bytes']+1024**2<512*1024**2
    with archive.open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for e in entries:z.write(ROOT/e['path'],e['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(zip_bytes=archive.stat().st_size,zip_sha256=sha(archive),files=len(entries),members=len(entries)+1,manifest=manifest)
    (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))
if __name__=='__main__':run()
