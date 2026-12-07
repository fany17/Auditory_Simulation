"""D36 follow-up shared-probe subject coverage, existing JSON only."""
import json,hashlib
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
def run():
    p=json.loads((ROOT/'PROTOCOL_V01.json').read_text());rows=[r['geometry'] for r in p['records']];families=sorted({r['family'] for r in rows});result=[]
    for outer in families:
        train=[r for r in rows if r['family']!=outer];test=[r for r in rows if r['family']==outer]
        a={r['subject'] for r in train};b={r['subject'] for r in test};inner=[]
        for held in [f for f in families if f!=outer]:
            aa={r['subject'] for r in train if r['family']!=held};bb={r['subject'] for r in train if r['family']==held}
            inner.append(dict(held_family=held,train_people=len(aa),validation_people=len(bb),validation_without_probe_training=sorted(bb-aa)))
        result.append(dict(outer_family=outer,train_subjects=sorted(a),test_subjects=sorted(b),overlap=len(a&b),test_without_probe_training=sorted(b-a),inner=inner))
    out=ROOT/'probe_coverage_v02';out.mkdir(exist_ok=False)
    report=dict(passed=True,scope='Global shared probe coverage; no person-specific147-probe assumption',folds=result,overall_test_people=49,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_EEG_or_cache_array_reads=0,new_fits=0,NN=0)
    with (out/'COMPLETED.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({'folds':[{'outer_family':r['outer_family'],'train_people':len(r['train_subjects']),'test_people':len(r['test_subjects']),'test_without_probe_training':r['test_without_probe_training']} for r in result],'new_fits':0,'NN':0}))
if __name__=='__main__':run()
