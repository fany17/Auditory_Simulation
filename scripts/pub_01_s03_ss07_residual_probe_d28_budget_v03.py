"""Conditional existing D28 lead0..32 class budget, JSON-only no new fits."""
import hashlib,json
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
def run():
    p=json.loads((ROOT/'PROTOCOL_V01.json').read_text());rows=[]
    for r in p['records']:
        g=r['geometry'];points=sum(max(0,min(g['start']+(i+1)*3840,g['n']-32)-(g['start']+i*3840)) for i in range(g['segments']))
        rows.append(dict(subject=g['subject'],family=g['family'],record=g['record'],segments=g['segments'],usable_target_points=points))
    families=sorted({r['family'] for r in rows});folds=[]
    for outer in families:
        train=[r for r in rows if r['family']!=outer];test=[r for r in rows if r['family']==outer];inner=[]
        for held in [f for f in families if f!=outer]:
            a=[r for r in train if r['family']!=held];b=[r for r in train if r['family']==held]
            inner.append(dict(held_family=held,train_records=len(a),train_people=len({r['subject'] for r in a}),train_points=sum(r['usable_target_points'] for r in a),validation_records=len(b),validation_people=len({r['subject'] for r in b}),validation_points=sum(r['usable_target_points'] for r in b)))
        folds.append(dict(outer_family=outer,train_records=len(train),train_people=len({r['subject'] for r in train}),train_points=sum(r['usable_target_points'] for r in train),test_records=len(test),test_people=len({r['subject'] for r in test}),test_points=sum(r['usable_target_points'] for r in test),inner=inner))
    d=2113;n=sum(r['usable_target_points'] for r in rows);common=p['geometry']['common']
    result=dict(passed=True,status='RECOMMENDED_EXISTING_D28_FUNCTION_CLASS_CONDITIONAL_BUDGET_NOT_FORMAL_MATRIX',
        feature_class='64ch x original integer lead0..32, x[t+lead], plus TRAIN intercept; no end padding on common legal support',
        dimension_with_intercept=d,conditional_alphas=[1e-6,1e-5,1e-4,1e-3,1e-2,.1,1.,10.,100.],normalization='D33 fold0 EEG transform only; all probe column/target statistics fit each inner/outer TRAIN anew; no D28 norm/coefficients',
        records=85,people=49,segments=1153,usable_target_points=n,removed_for_future_support=4427520-n,
        training_sets=16,responses=4,linear_response_alpha_solutions=16*4*9,selected_outer_outputs=16,
        fitted_TRAIN_response_means=64,additional_scalar_baselines_reuse_these_means=True,
        Gram_bytes_per_record=d*d*8,all85_record_moments_RAM_bytes=85*d*d*8,
        forbidden_all_segment_Grams_RAM_bytes=1153*d*d*8,materialized_feature_bytes=n*d*8,
        XTX_multiply_adds_upper=n*d*d,normalized_EEG_RAM_FP64_bytes=common*64*8,
        coefficient_all_alpha_response_bytes=16*4*9*d*8,outer_OOF4column_FP64_bytes=n*4*8,
        proposed_CPU_cap=8,proposed_RAM_cap=16*1024**3,proposed_wall_cap=2*3600,proposed_persistent_root_cap=256*1024**2,
        implementation='Per-record/person-family sufficient moments in RAM; shared eigensystems; stream normalized-EEG design again only for validation projection/PCC, no3840block Grams/no disk feature cache',
        folds=folds,geometry_rows=rows,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        actual_EEG_or_cache_payload_reads=0,new_fits=0,NN=0)
    out=ROOT/'probe_d28_budget_v03';out.mkdir(exist_ok=False)
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ['folds','geometry_rows']}))
if __name__=='__main__':run()
