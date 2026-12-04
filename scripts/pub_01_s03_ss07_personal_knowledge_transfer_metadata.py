"""D50 conditional metadata only: stdlib JSON/source/stat, no payload/header/NN/fit."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

B=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');H=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
R=B/'s03_knowledge_transfer_20261204';D29=B/'s03_personal_transformer_control_20261118';W=B/'s03_seawave_seen_reference_20261106'
D30=B/'s03_fixed_fusion_diagnostic_20261130';D31=B/'s03_reliability_fusion_20261130';D32=B/'s03_reliability_gradient_diagnostic_20261130'
D44=B/'s03_long_window_joint_acoustics_20261203';D45=B/'s03_personal_long_window_20261204';D46=B/'s03_long_window_complement_20261204'
SEEDS=[1024,2026,31415];GIB=1024**3;MIB=1024**2


def read(p):
    p=Path(p);assert p.suffix=='.json';return json.loads(p.read_text())


def small_sha(p):
    p=Path(p);assert p.suffix in ['.json','.py','.md'];return hashlib.sha256(p.read_bytes()).hexdigest()


def stat(p):
    x=Path(p).stat();return dict(bytes=x.st_size,mtime_ns=x.st_mtime_ns)


def geom(rows):
    result=dict(records=len(rows),N=sum(r['common_samples'] for r in rows),windows=0,calls=0,input_points=0)
    for r in rows:
        n=(r['common_samples']+1919)//1920;result['windows']+=n;result['calls']+=(n+7)//8;result['input_points']+=n*1920
    return result


def main():
    begin=time.monotonic();sources={}
    def source(p,expected=None):
        value=small_sha(p)
        if expected is not None:assert value==expected,str(p)
        sources[str(p)]=value;return value
    inv=read(D29/'INPUTS.json');p30=read(D30/'PROTOCOL_V01.json');p31=read(D31/'PROTOCOL_V01.json');p32=read(D32/'PROTOCOL_V01.json');p45=read(D45/'PROTOCOL_V01.json');p46=read(D46/'PROTOCOL_V01.json');p49=read(R/'PROTOCOL_V01.json')
    source(D29/'INPUTS.json','f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c')
    assert source(D30/'PROTOCOL_V01.json',p31['assets'][str(D30/'PROTOCOL_V01.json')])==p46['sources'][str(D30/'PROTOCOL_V01.json')]
    subjects=inv['subjects'];train=[r for s in subjects for r in inv['personal_train'][s]];vals=inv['phases']['val']
    assert len(subjects)==49 and len(train)==305 and p31['rows']==train and p45['subjects']==subjects
    assert [r['record'] for r in p46['records']]==[r['record'] for r in vals]
    assert p31['cache']['columns']==['T','W','target','EEG_TRAIN_normalized_power']
    for path in [D31/'PROTOCOL_V01.json',D31/'CACHE_MANIFEST.json',D31/'COMPLETED.json',D31/'EXIT.json',D32/'PROTOCOL_V01.json',D32/'COMPLETED.json',D45/'PROTOCOL_V01.json',D45/'COMPLETED.json',D46/'PROTOCOL_V01.json',R/'PROTOCOL_V01.json',R/'COORDINATOR_NEXT_SCOPE.md']:
        source(path)
    # Original methods are read as source text, never imported (imports could read tensors).
    for path in [Path(p31['source_path']),Path(p31['core_path']),D29/'input/pub_01_s03_ss07_personal_transformer_core.py',D45/'input_v01/pub_01_s03_ss07_personal_long_window_core.py',D45/'input_v01/pub_01_s03_ss07_personal_long_window_train.py',D44/'input_v01/pub_01_s03_ss07_long_window_data.py']:
        source(path)
    manifest=read(D31/'CACHE_MANIFEST.json');assert len(manifest['records'])==915
    models={(m['subject'],m['column']):m for m in p30['models']};seen=set();cachebytes=0;cache_rows=[];selected=[];receipts={};weight_stats={}
    for m in manifest['records']:
        seed=m['seed'];row=m['row'];ss=m['subject'];key=(seed,m['record']);assert key not in seen;seen.add(key)
        assert row==next(r for r in inv['personal_train'][ss] if r['record']==m['record']) and row['phase']=='train'
        assert m['columns']==p31['cache']['columns'] and row['offset']+row['readout_windows']<=p31['expected']['T_full_phase_native_windows']
        assets=[]
        for field,width in [('waves',32),('valid',1)]:
            path=m[field+'_path'];now=stat(path);assert now==p32['input_stamps'][path]
            assert p32['assets'][path]==m[field+'_sha256'] and now['bytes']==row['common_samples']*width+128
            cachebytes+=now['bytes'];assets.append(dict(path=path,stamp=now,inherited_sha256=m[field+'_sha256'],current_rehash=False))
        for arch in ['T','W']:
            actual=m[arch+'_weight'];expected=models[ss,arch+str(seed)];assert actual==expected
            path=Path(actual['path']);folder=path.parent;rp=folder/'COMPLETED.json'
            if str(rp) not in receipts:
                done=read(rp);source(rp,p30['assets'][str(rp)]);receipts[str(rp)]=done
                pin=done['selected_checkpoint_sha256' if arch=='T' else 'selected_sha256'];assert pin==actual['sha256']==p31['assets'][str(path)]
                assert done['selected_epoch']==actual['original_selected_epoch'] and actual['subject']==ss and actual['record']==next(r['record'] for r in vals if r['subject']==ss)
                weight_stats[str(path)]=stat(path);selected.append(dict(architecture=arch,seed=seed,subject=ss,path=str(path),inherited_sha256=pin,selected_epoch=done['selected_epoch'],current_stat=weight_stats[str(path)],current_payload_rehash=False))
        cache_rows.append(dict(seed=seed,subject=ss,record=row['record'],N=row['common_samples'],T_phase_offset=row['offset'],T_phase_total=252454,assets=assets,T_weight_sha256=m['T_weight']['sha256'],W_weight_sha256=m['W_weight']['sha256']))
    assert cachebytes==p31['cache']['npy_bytes']==1706207388 and len(selected)==294
    for key in ['mean','std']:assert key not in p45['norms'][0]  # descriptors only; no numeric normalization decode.
    assert p45['norms'][0]['sha256']==p49['sources'][p45['norms'][0]['path']]
    assert p45['norms'][1]['sha256']==p49['sources'][p45['norms'][1]['path']]
    for a in p45['norms']:assert stat(a['path'])==a['stamp']
    E=[];reused=[];new=[];maximum_current=maximum_model=0;bank_overheads=set();one_bank_bytes=0;TRAIN_prediction_files=[]
    shared_manifests={}
    for seed in SEEDS:
        inherit=p45['inherit'][str(seed)];ef=D44/'fits'/f'L_E_seed{seed}';sm=read(ef/'TRAIN_PREDICTION_MANIFEST.json');shared_manifests[seed]=sm
        source(ef/'TRAIN_PREDICTION_MANIFEST.json');shared=next(e for e in p49['E'] if e['seed']==seed)
        assert sm['path']==shared['TRAIN_prediction'] and stat(sm['path'])==p49['payloads'][sm['path']]['stamp']
        assert stat(inherit['affine']['path'])==inherit['affine']['stamp'] and inherit['affine']['sha256']==p49['sources'][inherit['affine']['path']]
        assert inherit['initial']['sha256']==p49['payloads'][shared['weight']]['sha256']
        by_record={x['record']:x for x in sm['segments']}
        for ss in subjects:
            folder=D45/'fits'/f'{seed}_{ss}';done=read(folder/'COMPLETED.json');cm=read(folder/'SELECTED_CACHE.json');source(folder/'COMPLETED.json');source(folder/'SELECTED_CACHE.json')
            assert done['passed'] and done['seed']==seed and done['subject']==ss and done['initial_sha256']==inherit['initial']['sha256'] and cm['checkpoint_sha256']==done['selected_sha256'] and cm['fixed_affine_sha256']==inherit['affine']['sha256']
            assert done['protocol_sha256']==small_sha(D45/'PROTOCOL_V01.json')
            assert stat(folder/cm['name'])['bytes']==cm['bytes']
            current=stat(folder/'CURRENT.pt')['bytes'];model=stat(folder/'SELECTED.pt')['bytes'];maximum_current=max(maximum_current,current);maximum_model=max(maximum_model,model)
            n=next(r['common_samples'] for r in vals if r['subject']==ss);size=stat(folder/'BEST_BANK_0.npz')['bytes'];bank_overheads.add(size-n*24);one_bank_bytes+=size
            files=[p.name for p in folder.iterdir() if p.is_file() and (p.suffix=='.npy' or ('TRAIN' in p.name and ('PRED' in p.name or 'CACHE' in p.name)))]
            TRAIN_prediction_files.extend(dict(seed=seed,subject=ss,name=name) for name in files)
            row=dict(seed=seed,subject=ss,weight_path=str(folder/'SELECTED.pt'),weight_sha256=done['selected_sha256'],selected_epoch=done['selected_epoch'],VAL_raw_cache_path=str(folder/cm['name']),VAL_raw_cache_sha256=cm['sha256'],fixed_affine=inherit['affine'],old_personal_updates=done['updates'],old_personal_wall_seconds=done['wall_seconds'])
            own=inv['personal_train'][ss]
            if done['selected_epoch']==-1:
                assert done['selected_sha256']==inherit['initial']['sha256']
                for r in own:
                    a=by_record[r['record']];assert a['stop']-a['start']==r['common_samples'] and a['target_path']==r['envelope_path']
                row['TRAIN_source']='Reuse original same-weight D44 unaffined FP64 TRAIN fused by record segment, affine once';row['TRAIN_source_path']=sm['path'];reused.append(dict(seed=seed,subject=ss,**geom(own)))
            else:
                row['TRAIN_source']='No canonical personal TRAIN prediction container persisted by D45; one exact once-only deploy required';new.append(dict(seed=seed,subject=ss,**geom(own)))
            E.append(row)
    assert not TRAIN_prediction_files and len(E)==147 and len(reused)==11 and len(bank_overheads)==1
    perperson={};full=aux=union=validunion=0
    for ss in subjects:
        rows=inv['personal_train'][ss];windows=updates=0;valid=0;local_union=0
        for row in rows:
            n=row['common_samples'];stop=((n-192)//96)*96+191;starts=range(0,n-1920+1,960);ww=(n-1920)//960+1;windows+=ww
            valid+=sum(max(0,min(a+1920,stop)-max(a,1)) for a in starts);covered=(ww-1)*960+1920;union+=covered;validunion+=min(covered,stop)-1
            full+=n;aux+=stop-1
        updates=(windows+7)//8;perperson[ss]=dict(records=len(rows),windows=windows,updates=updates,auxiliary_valid_points=valid,original_PCC_points=windows*1920)
    assert (sum(x['windows'] for x in perperson.values()),sum(x['updates'] for x in perperson.values()))==(17505,2221)
    assert full==17232052 and aux==17216606
    sumkeys=lambda rows:{key:sum(x[key] for x in rows) for key in ['records','N','windows','calls','input_points']}
    total_E=sumkeys([dict(**geom(inv['personal_train'][s])) for seed in SEEDS for s in subjects]);new_E=sumkeys(new);reuse_E=sumkeys(reused)
    assert all(total_E[k]==new_E[k]+reuse_E[k] for k in total_E)
    validation={key:sum(p45['per_VAL'][ss][key] for ss in subjects)*126 for key in ['records','windows','calls','input_points']}
    forecasts={}
    for current_cap,model_cap,label in [(24,4,'Inherited_D45_upper_bounds'),(16,3,'Conditional_tighter_D49_bounds_NOT_frozen')]:
        parts=dict(teacher_FP64_q_and_bool_mask=full*9+256,all294_CURRENT_selected_final=294*(current_cap+2*model_cap)*MIB,
            four_VAL_banks_all294=2*4*one_bank_bytes,concurrent8_CURRENT_model_temporaries=8*(current_cap+model_cap)*MIB,
            concurrent8_VAL_bank_temporaries=8*max(p45['per_VAL'][ss]['N'] for ss in subjects)*24+8*next(iter(bank_overheads)),
            two_fixed_student_E3_ensemble_fused=2*(2935045*8+16384),lightweight_trajectory_source_header_margin=128*MIB)
        parts['total']=sum(parts.values());forecasts[label]=parts
    old_E_cost=read(B/'s03_long_window_seen_complement_20261204/COMPLETED.json')
    source(B/'s03_long_window_seen_complement_20261204/COMPLETED.json')
    teacher_E_projection=dict(source='Existing D47 E selected same model/deploy B8, cost fields only; no new seen array or performance reading',old_windows=3825,old_calls=561,old_model_records=144,old_forward_seconds=old_E_cost['E_forward_wall_seconds'],old_weight_loading_seconds=old_E_cost['weight_loading_seconds'],window_linear_forward_seconds=old_E_cost['E_forward_wall_seconds']/3825*new_E['windows'],approximate_loading_seconds=old_E_cost['weight_loading_seconds']/144*len({x['weight_sha256'] for x in E}),not_ETA=True,excludes_EEG_IO_TW_cache_read_mixing_and_hashing=True)
    capacity={}
    for name,base in [('B',B),('H',H)]:
        u=shutil.disk_usage(base);capacity[name]=dict(path=str(base),device_id=base.stat().st_dev,total=u.total,used=u.used,free=u.free,reserve=64*GIB,additional_after_reserve=u.free-64*GIB,forecast_admitted={k:u.free>=64*GIB+v['total'] for k,v in forecasts.items()})
    output=dict(observed_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='Only JSON/source/stat and metadata arithmetic; conditional personal G/D, not a protocol or authorization to execute',task='PUB-01-S03_SS07',sources=sources,
        source_cohort=dict(subjects=subjects,TRAIN_records=305,TRAIN_points=full,VAL_records=49,VAL_blocks=752,VAL_scored_points=2887631,record_phase_person_and_N_identical=True),
        T_W_reuse=dict(records=915,containers=1830,bytes=cachebytes,columns=manifest['columns'],T_column=0,W_column=1,target_column=2,power_column_not_teacher=3,all_cache_current_stamps_equal_D32_byte_verified_stamps=True,current_large_payload_rehash=False,full_selected_weight_bindings=selected,rows=cache_rows,teacher_model_identity_chain='D46->D30 model list/CACHE_MANIFEST; D31 exact same T/W model descriptors; D29/D27 selected receipts; D32 actual cache SHA+stamp'),
        E_reuse=dict(fits=147,selected_minus1=11,unique_selected_weight_SHA=len({x['weight_sha256'] for x in E}),logical_teacher_members_per_person=3,all_members_retained=True,canonical_personal_TRAIN_prediction_files=TRAIN_prediction_files,shared_minus1_reuse=reused,new_once_deploy=new,total_logical_geometry=total_E,new_NN_geometry=new_E,reused_geometry=reuse_E,fits_source=E,teacher_E_compute_projection=teacher_E_projection,shared_TRAIN_manifests={str(seed):dict(path=m['path'],inherited_sha256=m['sha256'],stamp=stat(m['path'])) for seed,m in shared_manifests.items()}),
        common_support=dict(allrecord_valid=aux,full_N=full,TRAIN_window_union=union,auxiliary_window_union=validunion,per_subject=perperson,auxiliary_presentations_all49_one_pass=sum(x['auxiliary_valid_points'] for x in perperson.values()),PCC_presentations_all49_one_pass=17505*1920),
        conditional_student=dict(roles=['G','D'],seeds=SEEDS,subjects=49,fits=294,start='Original shared D44 L_E selected perseed; not D45 personal E or D49 G/D',parameters_each=628131,epochs_cap=21,patience=5,initial_candidate=-1,lr=.00003,windows_all49_per_pass=17505,updates_all49_per_pass=2221,updates_cap=2*3*21*2221,TRAIN_windows_cap=2*3*21*17505,TRAIN_PCC_points_cap=2*3*21*17505*1920,TRAIN_auxiliary_points_cap=126*sum(x['auxiliary_valid_points'] for x in perperson.values()),VAL_NN_upper=validation,baseline_NN=0,baseline_cache='D44 raw3head and fixed affine, existing D45 MINUS1 evidence; 147 unique starts reused across two roles, not new baseline forward',new_student_OLS=0,new_teacher_OLS=0,old_PCC_only_control='Original D45 same147 personal E, also teacher E component; no duplicate training cost',actual_new_training=0),
        fixed_coordinate=dict(raw_network='u normalized envelope output',inverse_norm='z=sigma*u+mu unaffined physical value',deployment='p=a_seed*z+b_seed',normalized_deployment='v=(p-mu)/sigma=a_seed*u+c_seed; c_seed=(a_seed*mu+b_seed-mu)/sigma',true_target='y_n=(y-mu)/sigma',teacher='q=(T3+W3+E3)/3 physical; q_n=(q-mu)/sigma',normalized_auxiliary='MSE(v,y_n)=MSE(p,y)/sigma^2; teacher likewise. Using coefficient0.1 here preserves D49 original-norm units, with fixed deployment affine applied exactly once.',literal_physical_auxiliary='If0.1*MSE(p,y) is selected instead, equivalent normalized expression is0.1*sigma^2*MSE(v,y_n); do not silently drop sigma^2. Exact formal units/choice reserved for coordinator decision.',alternative_identity='MSE(p,y)=(a_seed*sigma)^2*MSE(u,(y-a_seed*mu-b_seed)/(a_seed*sigma))',PCC='Unchanged original model.objective(raw u, original y_n), all3heads/full1920; do not move affine into smoothed PCC',norms=p45['norms'],affines={str(s):p45['inherit'][str(s)]['affine'] for s in SEEDS},scalars_decoded=False,coefficient_refits=0),
        inherited_cost=dict(D45_personal_E_updates=sum(x['old_personal_updates'] for x in E),D45_personal_E_worker_seconds=sum(x['old_personal_wall_seconds'] for x in E),conditional_new_worker_seconds_linear_update_projection=sum(read(D45/'fits'/f'{seed}_{ss}'/'COMPLETED.json')['wall_seconds']/read(D45/'fits'/f'{seed}_{ss}'/'COMPLETED.json')['updates']*p45['per_subject'][ss]['updates']*21*2 for seed in SEEDS for ss in subjects),projection_is_not_ETA=True,teacher_E_once_deployment_additional_and_unmeasured=True,maximum_old_CURRENT_bytes=maximum_current,maximum_old_model_bytes=maximum_model,old_bank_container_overhead_bytes=next(iter(bank_overheads))),
        resource=dict(capacity=capacity,forecasts=forecasts,admission_blocked=not capacity['B']['forecast_admitted']['Inherited_D45_upper_bounds'],reserve_relaxation=False,old_files_deleted_or_moved=False,existing_assets_not_copied=True,no_full_teacher_components_or_student_TRAIN_prediction_cache_needed=True),
        limitations=['In-sample305 TRAIN teacher plus inherited VAL checkpoint selection, not OOF','Personal E is both old PCC-only control and one-third teacher; cannot treat as an independent teacher/control experiment','T/W halo and E true-tail/global anchors may extend outside student half-hop crop','294 fits/teacher creation only conditional: no new execution is authorized by this metadata','No old seen/heldout/external opening, no data/weight download'],array_or_weight_or_norm_values_decoded=0,new_NN=0,new_fit=0,new_score=0,wall_seconds=time.monotonic()-begin)
    target=R/'PERSONAL_KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json'
    with target.open('x') as f:json.dump(output,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(path=str(target),sha256=small_sha(target),reuse_T_W_cache_records=915,E_new_NN_geometry=new_E,E_shared_minus1_reuse_geometry=reuse_E,conditional_updates_cap=output['conditional_student']['updates_cap'],capacity=capacity,forecast_bytes={k:v['total'] for k,v in forecasts.items()},new_NN=0,new_fit=0)))

if __name__=='__main__':main()
