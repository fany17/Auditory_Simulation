"""D43 explicit lightweight completion whitelist; no arrays, weights or norms."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_population_finetuning_20261203')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    assert read(ROOT/'COMPLETED.json')['passed'] and read(ROOT/'EXIT.json')['exit_code']==0
    assert read(ROOT/'SUPERVISOR_EXIT_000.json')['exit_code']==0 and read(ROOT/'SUPERVISOR_EXIT_000.json')['all_true_Popen_wait']
    assert read(ROOT/'report_v01/COMPLETED.json')['passed'] and read(ROOT/'REPORT_EXIT_V01.json')['exit_code']==0
    names=['COMPLETED.json','EXIT.json','SUPERVISOR_EXIT_000.json','PROCESS.json','QUEUE_000.json','ADMISSION_THREE_000.json','REPORT_EXIT_V01.json','REPORT_LOG_V01.txt']
    for seed in [1024,2026,31415]:
        folder='fits/seed'+str(seed)+'/'
        assert read(ROOT/folder/'attempts/000/EXIT.json')['true_Popen_wait'] and read(ROOT/folder/'attempts/000/EXIT.json')['exit_code']==0
        names += [folder+n for n in ['COMPLETED.json','MINUS1_VAL.json','SELECTED_VAL.json','FINAL_VAL.json','SELECTED_CACHE.json','FINAL_CACHE.json','BASELINE_BRIDGE.json','CHECKPOINT_IO.json']]
        names += [folder+'EPOCH_'+str(e).zfill(3)+'.json' for e in range(read(ROOT/folder/'COMPLETED.json')['complete_epochs'])]
        names += [folder+'attempts/000/'+n for n in ['EXIT.json','PREIMPORT.json','STARTED.json','PARENT_PROCESS.json','worker.log']]
    names += ['report_v01/'+n for n in ['MACRO.csv','MEAN.csv','PEOPLE.csv','BLOCKS.csv','GROUPS.csv','STRATA.csv','EPOCHS.csv','PAIR_PEOPLE.csv','PAIR_PEOPLE_MEAN.csv','PAIR_SUMMARY.csv','GROUP_PAIRS.csv','COST_LEDGER.json','IDENTITY_EXIT_BASELINE.json','SERVER_ONLY_ASSETS.json','COMPLETED.json','01_INITIAL_SELECTED_FINAL.png','02_TRAJECTORIES.png','03_PAIRED_PEOPLE.png','04_GROUPS_AND_COST.png']]
    assert len(names)==len(set(names))
    entries=[]
    for n in names:
        p=ROOT/n;assert p.suffix in ['.json','.csv','.txt','.log','.png'] and p.is_file()
        entries.append(dict(path=n,bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(files=len(entries),entries=entries,weights_norms_arrays_or_deployable_parameters=False)
    archive=ROOT/'LIGHT_RESULTS_V01.zip'
    assert sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+sum(x['bytes'] for x in entries)+1024**2<512*1024**2
    with archive.open('xb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for e in entries:z.write(ROOT/e['path'],e['path'])
            z.writestr('LIGHT_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(zip_bytes=archive.stat().st_size,zip_sha256=sha(archive),files=len(entries),members=len(entries)+1,manifest=manifest)
    with (ROOT/'LIGHT_MIRROR_RECEIPT_V01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'}))
if __name__=='__main__':run()
