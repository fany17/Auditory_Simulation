"""D49 feasibility only: existing JSON/source/stat, no numeric payload open or NN."""
import hashlib,json,shutil,time
from pathlib import Path
H=Path('/home/fanyu/auditory_simulation_m6a/pub_01');B=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
R=B/'s03_shared_long_window_complement_20261204';D44=B/'s03_long_window_joint_acoustics_20261203';D8=H/'s03_finetuned_readout_transfer_20261101';D16=H/'s03_full_ft_token_normalization_20261102';W=B/'s03_seawave_seen_reference_20261106';D43=B/'s03_population_finetuning_20261203'
GIB=1024**3;MIB=1024**2;SEEDS=[1024,2026,31415]
def read(p):
    p=Path(p);assert p.suffix=='.json';return json.loads(p.read_text())
def sha_small(p):
    p=Path(p);assert p.suffix in ['.json','.py','.md'];return hashlib.sha256(p.read_bytes()).hexdigest()
def stat(p):
    s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def main():
    begin=time.monotonic();p8=read(D8/'PROTOCOL.json');p16=read(D16/'PROTOCOL.json');p48=read(R/'PROTOCOL_V01.json');p41=read(B/'s03_shared_c6_external_20261203/PROTOCOL_V02.json')
    inv=read(W/'INVENTORY.json');student=inv['phase_records']['train'];val=inv['phase_records']['val'];tr=p8['records']['train']
    by={r['record']:r for r in student};oldby={r['record']:r for r in tr};assert len(by)==426 and by.keys()==oldby.keys()
    for key in by:
        a,b=by[key],oldby[key];assert all(a[k]==b[k] for k in ['subject','common_samples','eeg_path','envelope_path'])
    sources={str(p):sha_small(p) for p in [D8/'PROTOCOL.json',D16/'PROTOCOL.json',R/'PROTOCOL_V01.json',B/'s03_shared_c6_external_20261203/PROTOCOL_V02.json',W/'INVENTORY.json',D44/'PROTOCOL_V01.json',D44/'FORMAL_BINDING.json',R/'COORDINATOR_D49_GEOMETRY.json']}
    T=[];E=[];WV=[];w_train_candidates=[]
    for seed in SEEDS:
        f=D8/f'seed{seed}';c=read(f/'CACHE_COMPLETED.json');tc=read(f/'FT_TRAIN_CACHE.json');t=next(v for v in p41['T'] if v['seed']==seed)
        assert c['checkpoint_sha']==t['checkpoint']['sha256'] and c['original_FT_unchanged'] and tc['phase']=='train' and tc['encoder_head_windows']==252454
        payload=[]
        for name,shape in [('train_latent.npy',[252454,8,192]),('train_P.npy',[252454,192])]:
            path=f/name;now=stat(path);old=p16['inputs'][str(path)];assert all(now[k]==old[k] for k in now)
            payload.append(dict(path=str(path),**now,shape_declared_by_original_source=shape,dtype='float32',inherited_sha256=old['sha256'],current_bytes_hashed=False))
        T.append(dict(seed=seed,checkpoint=t['checkpoint'],cache_receipt_sha256=sha_small(f/'CACHE_COMPLETED.json'),TRAIN_receipt_sha256=sha_small(f/'FT_TRAIN_CACHE.json'),payloads=payload,
            readout_assets=[dict(path=path,inherited_sha256=p41['sources'][path],current_stat=stat(path),coefficients_decoded=False) for path in t['assets'].values()]))
        ef=D44/f'fits/L_E_seed{seed}';ec=read(ef/'COMPLETED.json');em=read(ef/'TRAIN_PREDICTION_MANIFEST.json');es=stat(em['path'])
        assert em['points']==24297126 and em['bytes']==es['bytes']==24297126*8+128 and len(em['segments'])==426
        assert [s['record'] for s in em['segments']]==[r['record'] for r in student]
        for s,r in zip(em['segments'],student):assert s['stop']-s['start']==r['common_samples'] and s['target_path']==r['envelope_path']
        m=next(x for x in p48['models'] if x['seed']==seed);assert ec['selected_sha256']==m['weight']['sha256']
        E.append(dict(seed=seed,weight=m['weight'],affine=m['affine'],TRAIN_prediction=dict(path=em['path'],**es,inherited_sha256=em['sha256'],dtype=em['dtype'],points=em['points'],segments=426,unaffined_physical_fused=True),
            initializer=read(ef/'STARTED.json')['common_initial_sha256'],worker_seconds=ec['wall_seconds'],updates=ec['updates'],GPU_reserved=ec['maximum_CUDA_reserved'],RSS=ec['maximum_RSS']))
        wf=W/f'formal/seed{seed}/initial';listed=[x.name for x in wf.iterdir() if x.is_file() and x.suffix in ['.npz','.npy']];w_train_candidates.append(dict(seed=seed,initial_directory=str(wf),numeric_prediction_container_files=listed,canonical_TRAIN_prediction_manifest_present=any((wf/n).exists() for n in ['TRAIN_PREDICTION_MANIFEST.json','TRAIN_CACHE_MANIFEST.json'])))
        vf=D43/f'fits/seed{seed}';vc=read(vf/'COMPLETED.json');vm=read(vf/'SELECTED_CACHE.json');w=next(x for x in p41['W'] if x['seed']==seed)
        assert vc['selected_epoch']==-1 and vc['selected_sha256']==vc['initial_sha256']==w['sha256']
        assert [s['record'] for s in vm['records']]==[r['record'] for r in val]
        vp=vf/vm['name'];vs=stat(vp);assert vs['bytes']==vm['bytes']
        WV.append(dict(seed=seed,source='D43 unchanged initial selected-minus1 VAL cache',weight_sha256=w['sha256'],selected_epoch=-1,path=str(vp),**vs,inherited_sha256=vm['sha256'],records=49,reference_only_no_supervision=True))
    geom=read(R/'COORDINATOR_D49_GEOMETRY.json')
    # Explicit byte arithmetic from current exact container sizes, not payload reads.
    bank=max((D44/f'fits/L_E_seed{s}'/n).stat().st_size for s in SEEDS for n in ['BEST_BANK_0.npz','BEST_BANK_1.npz','LAST_BANK_0.npz','LAST_BANK_1.npz'])
    n=24297126;vn=2935045
    forecast=dict(teacher_FP64_npy=n*8+128,teacher_bool_mask_npy=n+128,
        six_students_four_VAL_banks=6*4*bank,six_final_TRAIN_predictions=6*(n*8+128),
        six_CURRENT_16MiB_plus_selected_final_3MiB_each=6*(16+3+3)*MIB,
        two_concurrent_VAL_bank_temporaries=2*bank,two_CURRENT_temporaries=2*16*MIB,two_model_temporaries=2*3*MIB,
        two_selected_three_student_fused_ensembles=2*(vn*8+16384),scalar_source_JSON_log_header_allowance=128*MIB)
    forecast['total']=sum(forecast.values());free=shutil.disk_usage(B).free;reserve=64*GIB
    output=dict(scope='JSON/source/stat only; no arrays/weights/norm/coefficients decoded, no NN/fit/new score',sources=sources,
        original_cohort=dict(TRAIN_records=426,VAL_records=49,VAL_blocks=752,TRAIN_points=24297126),
        record_join=dict(T_phase_order_equals_student_order=[r['record'] for r in tr]==[r['record'] for r in student],record_sets_and_subject_N_EEG_target_paths_identical=True,join_by_record_required=True,T_phase_windows=252454),
        T_reusable=T,E_reusable=E,W_TRAIN_cache_inspection=w_train_candidates,W_VAL_reusable=WV,
        teacher=dict(formula='(T3+W3+E3)/3, fixed original physical scales, not external-best EW6',stat_only=True,
            support='Perrecord original positive192 Hann [1,(readout_windows-1)*96+191); include first4 calibrated-P fallback; no fabricated endpoints',
            all_record_valid_points=24275628,student_auxiliary_valid_presentations_per_epoch=47396664,student_original_PCC_presentations_per_epoch=47397120,
            student_union_points=24107520,auxiliary_union_valid_points=24107064,all_records_payload=n*8,mask_payload=n,
            T_new_NN=0,E_new_NN=0,W_new_model_records=1278,W_new_calls=18528,W_new_input_sample_times=77165193,W_cache_status='No corresponding canonical initial TRAIN prediction container/manifest found; new once-only continuous pass required',
            intermediate_full_T_W_files_persisted=0,stream_perrecord_running_sum=True,teacher_statistics_refit=False,source_geometry_json=geom),
        student=dict(roles=['G','D'],seeds=SEEDS,parameters=628131,random_initialization='Original D44 model.make(L_E,seed), NOT teacher selected initialization',
            epochs_each=60,windows_per_epoch=24686,updates_per_epoch=3086,updates_each=185160,updates_six=1110960,
            auxiliary_valid_presentations_six=17062799040,VAL_passes=360,VAL_calls=76320,VAL_windows=561600,VAL_input_sample_times=1078272000,
            final_TRAIN_calibration_passes=6,calibration_records=2556,calibration_calls=10662,calibration_windows=77370,calibration_input_sample_times=148550400,new_student_positive_OLS_fits=6,
            G='L_P+0.1 MSE(fused_normalized,y_normalized) on same teacher-valid mask',D='L_P+0.1[.5 MSE(fused,y)+.5 MSE(fused,q)] same normalized coordinates/mask',
            original_PCC_control_reuse='Yes only preserve original source/model/common initializer/order/permutation/RNG/precision/loss/scheduler/VAL/selection; different new objectives do not imply bitwise old trajectory',
            projected_worker_seconds_from_twice_original_shared_E=2*sum(x['worker_seconds'] for x in E),projection_not_ETA=True,new_teacher_cost_additional=True),
        resource=dict(forecast_bytes=forecast,SATA_free_bytes=free,reserve_bytes=reserve,available_new_bytes=free-reserve,forecast_fits_current_reserve=free>=reserve+forecast['total'],
            existing_T_cache_bytes=sum(v['bytes'] for x in T for v in x['payloads']),existing_E_TRAIN_cache_bytes=sum(x['TRAIN_prediction']['bytes'] for x in E),old_assets_not_copied=True,
            old_475_GPU_cache_bytes=7080364460,max_new_D_teacher_FP32_and_mask_GPU_bytes=n*5,G_teacher_mask_GPU_bytes=n,old_E_peak_reserved=max(x['GPU_reserved'] for x in E),
            root_cap_candidate=4*GIB,worker_GPU_cap_candidate=12*GIB,worker_RSS_cap_candidate=8*GIB,max_workers_candidate=2,CPUs_per_worker=4,
            teacher_wall_guard_candidate_seconds=7200,fit_guard_candidate_seconds=86400,queue_guard_candidate_seconds=345600,
            no_deletion_or_moving_old_assets=True,forecast_requires_same_fixed_bank_shapes_and_no_extra_intermediate_or_TRAIN_copy=True),
        unresolved=['Current stat is not a new payload SHA/value audit','No exact new-objective GPU peak or runtime measured; candidates are conservative guards','Teacher is in-sample TRAIN, not OOF; no compression/generalization/novelty claim','No new scientific execution before concrete D49 decision and actual source review'],
        array_bytes_decoded=0,weight_or_coefficient_decodes=0,new_NN=0,new_fits=0,new_scores=0,wall_seconds=time.monotonic()-begin)
    target=R/'KNOWLEDGE_TRANSFER_FEASIBILITY_V01.json'
    with target.open('x') as f:json.dump(output,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(path=str(target),sha256=sha_small(target),record_join=output['record_join'],forecast=forecast,available_new_bytes=free-reserve,forecast_fits=output['resource']['forecast_fits_current_reserve'],projected_student_worker_seconds=output['student']['projected_worker_seconds_from_twice_original_shared_E'],new_NN=0,new_fits=0)))
if __name__=='__main__':main()
