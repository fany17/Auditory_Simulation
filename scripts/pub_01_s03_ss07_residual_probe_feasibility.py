"""D36 follow-up conditional ridge budget; JSON geometry only, no new fits."""
from collections import Counter
import hashlib,json
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
def run():
    p=json.loads((ROOT/'PROTOCOL_V01.json').read_text());rows=[]
    for record in p['records']:
        g=record['geometry'];points=0
        for i in range(g['segments']):
            a=g['start']+i*3840;z=a+3840;points+=max(0,z-max(a,96))
        rows.append(dict(subject=g['subject'],family=g['family'],record=g['record'],segments=g['segments'],usable_target_points=points))
    fams=sorted({r['family'] for r in rows});folds=[]
    for outer in fams:
        train=[r for r in rows if r['family']!=outer];test=[r for r in rows if r['family']==outer];inner=[]
        for held in [f for f in fams if f!=outer]:
            a=[r for r in train if r['family']!=held];b=[r for r in train if r['family']==held]
            inner.append(dict(held_family=held,train_records=len(a),train_people=len({r['subject'] for r in a}),train_points=sum(r['usable_target_points'] for r in a),validation_records=len(b),validation_people=len({r['subject'] for r in b}),validation_points=sum(r['usable_target_points'] for r in b)))
        folds.append(dict(outer_family=outer,train_records=len(train),train_people=len({r['subject'] for r in train}),train_points=sum(r['usable_target_points'] for r in train),test_records=len(test),test_people=len({r['subject'] for r in test}),test_points=sum(r['usable_target_points'] for r in test),inner=inner))
    dimension=64*13+1;segments=sum(r['segments'] for r in rows);points=sum(r['usable_target_points'] for r in rows)
    result=dict(passed=True,status='CONDITIONAL_BUDGET_ONLY_NOT_A_FROZEN_LAG_OR_LAMBDA_MATRIX',
        proposal='HELD fixedC plus train-only linear delayed EEG ridge residual probe and same-input direct-target control',
        conditional_EEG_lags=list(range(-96,1,8)),lag_definition='x[t+lag], inclusive -96..0; causal probe input, fullC itself remains offline',
        conditional_lambdas=[.01,1.,100.],lambda_definition='dimensionless penalty after train-only weighted feature standardization; base Gram normalized by train weight',
        channels=64,feature_dimension_with_intercept=dimension,records=85,people=49,families=fams,segments=segments,
        usable_target_points=points,removed_for_past_EEG_support=4427520-points,
        conditional_training_sets=16,conditional_responses=4,response_definition='3seed y-C targets plus one same-input direct y target shared across seeds',
        conditional_linear_response_lambda_solutions=16*4*3,selected_outer_outputs=4*4,
        Gram_bytes_per_segment=dimension*dimension*8,all_segment_Grams_RAM_bytes=segments*dimension*dimension*8,
        XTX_multiply_adds_upper=points*dimension*dimension,point_feature_values_if_materialized=points*dimension,
        folds=folds,geometry_rows=rows,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((ROOT/'PROTOCOL_V01.json').read_bytes()).hexdigest(),
        actual_EEG_or_cache_payload_reads=0,NN=0,new_fits=0,optimizer_updates=0)
    out=ROOT/'probe_feasibility_v01';out.mkdir(exist_ok=False)
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ['geometry_rows','folds']}))
if __name__=='__main__':run()
