"""D44 light-result whitelist. Scientific arrays and deployable parameters stay on2203."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    assert read(ROOT/'COMPLETED.json')['passed'] and read(ROOT/'EXIT.json')['exit_code']==0
    assert read(ROOT/'SUPERVISOR_EXIT.json')['all_true_Popen_wait'] and read(ROOT/'REPORT_EXIT_V01.json')['exit_code']==0
    names=['COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','FITS_COMPLETED.json','QUEUE.json','FINALIZE_PROCESS.json','FINALIZE_EXIT.json','ENSEMBLE_SUMMARY.json','L_E_3SEED_METRICS.json','L_EM_3SEED_METRICS.json','REPORT_EXIT_V01.json','REPORT_LOG_V01.txt']
    for role in ['L_E','L_EM']:
        for seed in [1024,2026,31415]:
            folder=f'fits/{role}_seed{seed}/'
            e=read(ROOT/folder/'EXIT.json');assert e['true_Popen_wait'] and e['exit_code']==0
            names += [folder+n for n in ['COMPLETED.json','EXIT.json','PREIMPORT.json','STARTED.json','PARENT_PROCESS.json','SELECTED_CACHE.json','FINAL_CACHE.json','SELECTED_METRICS.json','FINAL_METRICS.json','CALIBRATED_SELECTED_METRICS.json','CALIBRATION_STATUS.json','TRAIN_PREDICTION_MANIFEST.json','worker.log']]
            names += [folder+f'EPOCH_{i:03}.json' for i in range(60)]
    names += ['report_v01/'+p.name for p in sorted((ROOT/'report_v01').iterdir()) if p.suffix in ['.json','.csv','.png']]
    assert len(names)==len(set(names))
    entries=[]
    for name in names:
        p=ROOT/name;assert p.suffix in ['.json','.csv','.png','.log','.txt'] and p.is_file()
        entries.append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(files=len(entries),entries=entries,payloads_or_coefficients=False,scope='Explicit scalar metrics/epoch/exit/static plot whitelist; no generic recursive JSON copy')
    archive=ROOT/'LIGHT_RESULTS_V01.zip'
    with archive.open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for e in entries:z.write(ROOT/e['path'],e['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(zip_bytes=archive.stat().st_size,zip_sha256=sha(archive),files=len(entries),members=len(entries)+1,manifest=manifest)
    with (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))
if __name__=='__main__':run()
