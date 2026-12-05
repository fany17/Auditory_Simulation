"""Metadata/history-only OOF cost feasibility, server2203. No numeric payload.

Single/2fold/3fold are cost comparisons, never a training search or authorization.
"""
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time

SATA=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
ROOT=SATA/'s03_oof_calibration_feasibility_20261130'
D29=SATA/'s03_personal_transformer_control_20261118'
D27=SATA/'s03_seawave_seen_reference_20261106'
D24=SATA/'s03_source_family_crossfit_20261106'
BASE=HOME/'s03_incremental_continuity_20261101'
OLD=HOME/'s03_strong_baselines_20261015/transformer_available01'
SEEDS=[1024,2026,31415]
SINGLE={'audiobook_2','podcast_10','podcast_20','podcast_24','podcast_28'}
PINS={}


def read(p):
    p=Path(p);raw=p.read_bytes();PINS[str(p)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)


def write(name,value):
    with (ROOT/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def save(name,rows):
    with (ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def windows(row,frame,hop):return max(0,(row['common_samples']-frame)//hop+1)


def physical_valid(row):
    n=row['common_samples'];stop=((n-192)//96)*96+191;count=windows(row,512,6)
    invalid_right=sum(max(0,j*6+512-stop) for j in range(max(0,(stop-512)//6+1),count))
    return count*512-(1 if count else 0)-invalid_right


def color_families(rows,personal,subjects,k):
    by_subject={s:{r['source_family'] for r in personal if r['subject']==s} for s in subjects}
    family_points=Counter()
    for r in rows:family_points[r['source_family']]+=r['common_samples']
    target=set.union(*by_subject.values())
    order=sorted(target,key=lambda f:(-sum(f in ss for ss in by_subject.values()),-family_points[f],f))
    affected={f:[s for s in subjects if f in by_subject[s]] for f in order}
    remaining={s:len(by_subject[s]) for s in subjects};counts={s:[0]*k for s in subjects}
    loads=[0]*k;assignment={};nodes=0
    def dfs(i):
        nonlocal nodes
        nodes+=1
        if nodes>500000:raise RuntimeError('Metadata-only family coloring node budget; no implicit model search')
        if i==len(order):return all(all(n>0 for n in counts[s]) for s in subjects)
        family=order[i];used=max(assignment.values(),default=-1)
        choices=sorted(range(min(k,used+2)),key=lambda j:(loads[j],j))
        for color in choices:
            assignment[family]=color;loads[color]+=family_points[family]
            for s in affected[family]:remaining[s]-=1;counts[s][color]+=1
            possible=all(sum(n==0 for n in counts[s])<=remaining[s] for s in subjects)
            if possible and dfs(i+1):return True
            for s in affected[family]:remaining[s]+=1;counts[s][color]-=1
            loads[color]-=family_points[family];assignment.pop(family)
        return False
    assert dfs(0),'No feasible metadata coloring'
    for f in sorted(set(family_points)-target,key=lambda f:(-family_points[f],f)):
        j=min(range(k),key=lambda j:(loads[j],j));assignment[f]=j;loads[j]+=family_points[f]
    return [set(f for f,j in assignment.items() if j==i) for i in range(k)],nodes


def main():
    started,cpu=time.monotonic(),time.process_time()
    assert not ROOT.exists(),'Never overwrite previous feasibility evidence'
    inv=read(D29/'INPUTS.json');rows=inv['phases']['train'];subjects=inv['subjects']
    personal=[r for s in subjects for r in inv['personal_train'][s]]
    target_records={r['record'] for r in personal};idmap={r['record_id']:r for r in rows}
    assert (len(rows),len({r['subject'] for r in rows}),len({r['source_family'] for r in rows}))==(426,70,37)
    assert len(personal)==305 and len(target_records)==305 and len(subjects)==49
    clip=read(OLD/'prepared/train_windows.json');story_times=defaultdict(set);story_subjects=defaultdict(set);family_clip=Counter();story_family={}
    for r in clip:
        parent=idmap[r['record_id']];assert r['phase']=='train' and parent['story']==r['story'] and parent['subject']==r['subject']
        family=parent['source_family'];story_family[r['story']]=family
        family_clip[family]+=1;story_times[r['story']].add(r['start']);story_subjects[r['story']].add(r['subject'])
    family_plans=Counter()
    for story,times in story_times.items():family_plans[story_family[story]]+=(len(times)//128)*len(story_subjects[story])
    assert len(clip)==126341 and sum(family_plans.values())==820
    assert sum(windows(r,192,96) for r in rows)==252454
    assert sum(windows(r,320,32) for r in rows)==755187
    # Verify closed-form edge accounting on synthetic integer geometries.
    for n in range(512,900):
        row=dict(common_samples=n);stop=((n-192)//96)*96+191
        literal=sum(max(0,min(a+512,stop)-max(a,1)) for a in range(0,n-511,6))
        assert physical_valid(row)==literal
    ROOT.mkdir(mode=0o700)
    rates=defaultdict(list);history=[];personal_rates={};checkpoint_sizes=defaultdict(list);peaks=defaultdict(list)
    all_sources=[Path(__file__),BASE/'input/pub_01_s03_ss07_baseline.py',BASE/'input/pub_01_s03_ss07_finetune.py',
        OLD/'input/pub_01_s03_transformer_train_v2.py',HOME/'s03_finetuned_readout_transfer_20261101/input/pub_01_s03_ss07_ft_readout.py',
        D29/'input/pub_01_s03_ss07_personal_transformer_train.py',D27/'input_v04/pub_01_s03_ss07_seawave_seen_train.py',D27/'input_v04/pub_01_s03_ss07_seawave_seen_data.py']
    for p in all_sources:
        if p.exists():PINS[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for seed in SEEDS:
        for stage,rel,timekey in [('T_CLIP',f'baseline/pretrain_seed{seed}','seconds'),('T_HEAD',f'baseline/head_seed{seed}','seconds_including_cache'),('T_GLOBAL_FT',f'finetune/native_P_seed{seed}','seconds')]:
            folder=BASE/rel;d=read(folder/'completed.json');rate=d[timekey]/d['updates'];rates[stage].append(rate)
            history.append(dict(seed=seed,stage=stage,subject='',epochs=d['epochs'],selected_complete_epochs=d['selected_epoch']+1,updates=d['updates'],elapsed_seconds=d[timekey],seconds_per_update=rate,source=str(folder/'completed.json')))
            if 'peak_GPU_bytes' in d:peaks[stage].append(d['peak_GPU_bytes'])
            cp=folder/('latest.pt' if stage=='T_CLIP' else 'best_validation.pt')
            if cp.exists():checkpoint_sizes[stage].append(cp.stat().st_size)
        d=read(D27/f'formal/seed{seed}/initial/COMPLETED.json');rate=d['elapsed_seconds']/d['actual_updates'];rates['W_INITIAL'].append(rate)
        history.append(dict(seed=seed,stage='W_INITIAL',subject='',epochs=d['complete_epochs'],selected_complete_epochs=d['selected_epoch']+1,updates=d['actual_updates'],elapsed_seconds=d['elapsed_seconds'],seconds_per_update=rate,source=str(D27/f'formal/seed{seed}/initial/COMPLETED.json')))
        peaks['W_INITIAL'].append(d['peak_cuda_reserved'])
        checkpoint_sizes['W_INITIAL'].append((D27/f'formal/seed{seed}/initial/CURRENT.pt').stat().st_size)
        for subject in subjects:
            for stage,folder in [('T_PERSONAL',D29/f'fits/seed{seed}'/subject),('W_PERSONAL',D27/f'formal/seed{seed}/personal'/subject)]:
                d=read(folder/'COMPLETED.json');epochs=d['epochs'] if stage=='T_PERSONAL' else d['complete_epochs'];updates=d['updates'] if stage=='T_PERSONAL' else d['actual_updates'];seconds=d['elapsed_seconds'];rate=seconds/updates
                rates[stage].append(rate);personal_rates[stage,seed,subject]=rate
                history.append(dict(seed=seed,stage=stage,subject=subject,epochs=epochs,selected_complete_epochs=d['selected_epoch']+1,updates=updates,elapsed_seconds=seconds,seconds_per_update=rate,source=str(folder/'COMPLETED.json')))
                peaks[stage].append(d['peak_CUDA_reserved'] if stage=='T_PERSONAL' else d['peak_cuda_reserved'])
                checkpoint_sizes[stage].append((folder/'CURRENT.pt').stat().st_size)
    historical={stage:dict(complete_epochs=sum(h['epochs'] for h in history if h['stage']==stage),
        selected_complete_median=statistics.median(h['selected_complete_epochs'] for h in history if h['stage']==stage),
        selected_complete_range=[min(h['selected_complete_epochs'] for h in history if h['stage']==stage),max(h['selected_complete_epochs'] for h in history if h['stage']==stage)],
        actual_updates=sum(h['updates'] for h in history if h['stage']==stage),elapsed_worker_hours=sum(h['elapsed_seconds'] for h in history if h['stage']==stage)/3600,
        observed_seconds_per_update_range=[min(rates[stage]),max(rates[stage])],peak_GPU_bytes=max(peaks[stage]) if peaks[stage] else None) for stage in rates}
    budget_median={stage:int(historical[stage]['selected_complete_median']) for stage in rates}
    budget_caps=dict(T_CLIP=100,T_HEAD=250,T_GLOBAL_FT=5,T_PERSONAL=21,W_INITIAL=201,W_PERSONAL=21)
    assert budget_median==dict(T_CLIP=11,T_HEAD=250,T_GLOBAL_FT=5,W_INITIAL=77,T_PERSONAL=3,W_PERSONAL=14)
    old_folds=read(D24/'FOLD_AND_BUDGET_CANDIDATE_V2.json')['folds']
    reuse_families=[{r['source_family'] for r in fold['families']} for fold in old_folds]
    reuse_assets=[];reuse_chains=[]
    for fold_index,held in enumerate(reuse_families):
        expected={r['record'] for r in rows if r['source_family'] not in held}
        for seed in SEEDS:
            folder=D24/f'formal/seed{seed}_fold{fold_index}';d=read(folder/'COMPLETED.json')
            assert set(d['fit_records'])==expected and d['original_VAL_reads']==d['old_test_reads']==d['OOF_label_reads']==0
            reference=read(D24/f'coordinator_upstream_audit_v03/seed{seed}_fold{fold_index}.json')
            reuse_chains.append(dict(seed=seed,fold=fold_index,fit_records=len(expected),normalization_samples=d['normalization_samples'],
                CLIP_updates=d['contrastive'].get('updates'),head_updates=d['head'][-1]['updates'],FT_updates=d['FT'][-1]['updates'],
                shared_wall_seconds=d['wall_seconds'],CPU_seconds=d['total_CPU_seconds'],peak_RSS_bytes=d['peak_RSS_bytes'],
                peak_CUDA_reserved_bytes=d['total_peak_reserved'],original_VAL_reads=d['original_VAL_reads'],OOF_label_reads=d['OOF_label_reads']))
            # Original independent audit formats expose bindings in a file table;
            # keep the complete read-only audit hash, then use its actual values.
            for name in ['FT.pt','READOUT.npz','UPSTREAM_FROZEN.json','COMPLETED.json']:
                path=folder/name;digest=hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest in json.dumps(reference),'Existing audit must bind exact reusable asset: '+str(path)
                reuse_assets.append(dict(seed=seed,fold=fold_index,path=str(path),bytes=path.stat().st_size,sha256=digest,
                    reference=str(D24/f'coordinator_upstream_audit_v03/seed{seed}_fold{fold_index}.json'),
                    original_VAL_reads=0,OOF_label_reads=0))
    schemes=[('EXISTING_D24_FOLD0',[reuse_families[0]],0,True),('EXISTING_D24_3FOLD',reuse_families,0,True),
             ('NEW_SINGLE5',[SINGLE],0,False)]
    for k in [2,3]:
        folds,nodes=color_families(rows,personal,subjects,k);schemes.append((f'NEW_SOURCE_{k}FOLD',folds,nodes,False))
    families=[]
    for family in sorted({r['source_family'] for r in rows}):
        shared=[r for r in rows if r['source_family']==family];target=[r for r in personal if r['source_family']==family]
        families.append(dict(source_family=family,shared_records=len(shared),shared_subjects=len({r['subject'] for r in shared}),shared_samples=sum(r['common_samples'] for r in shared),target_records=len(target),target_subjects=len({r['subject'] for r in target}),target_samples=sum(r['common_samples'] for r in target),stories=';'.join(sorted({r['story'] for r in shared})),CLIP_metadata_windows=family_clip[family],CLIP_plans_per_epoch=family_plans[family]))
    coverage=[];fold_rows=[];members=[];stage_rows=[];storage=[];summary_rows=[];assignments={}
    for scheme,folds,nodes,reuse in schemes:
        assignments[scheme]=dict(search_nodes=nodes,calibration_families=[sorted(f) for f in folds],
            method='Existing D24 fixed native-window family partition, no new score selection' if reuse else 'coverage-constrained first feasible coloring, then shared-only-family sample balancing; no score used',
            shared_T_reused=reuse)
        if len(folds)>1:assert set.union(*folds)=={r['source_family'] for r in rows} and sum(map(len,folds))==37
        total_cal_target=0;persist_inputs=persist_head=persist_ft=0;total_oof_points=0
        for fold_index,held in enumerate(folds):
            train=[r for r in rows if r['source_family'] not in held];cal_shared=[r for r in rows if r['source_family'] in held]
            cal=[r for r in personal if r['source_family'] in held];personal_train=[r for r in personal if r['source_family'] not in held]
            assert not ({r['source_family'] for r in train}&held) and len(train)+len(cal_shared)==426
            assert len(personal_train)+len(cal)==305
            total_cal_target+=len(cal);total_oof_points+=sum(r['common_samples'] for r in cal)
            native=sum(windows(r,192,96) for r in train);clip_windows=sum(family_clip[f] for f in family_clip if f not in held)
            plans=sum(family_plans[f] for f in family_plans if f not in held);initial_w=sum(windows(r,320,32) for r in train)
            n_person_windows=n_person_steps=n_T_valid=0
            for subject in subjects:
                tr=[r for r in personal_train if r['subject']==subject];ca=[r for r in cal if r['subject']==subject]
                assert tr and ca,'Original49 each need TRAIN and calibration'
                nw=sum(windows(r,512,6) for r in tr);up=math.ceil(nw/8);n_person_windows+=nw;n_person_steps+=up;n_T_valid+=sum(physical_valid(r) for r in tr)
                coverage.append(dict(scheme=scheme,fold=fold_index,subject=subject,TRAIN_records=len(tr),calibration_records=len(ca),TRAIN_families=len({r['source_family'] for r in tr}),calibration_families=len({r['source_family'] for r in ca}),TRAIN_samples=sum(r['common_samples'] for r in tr),calibration_samples=sum(r['common_samples'] for r in ca),personal512_windows_per_epoch=nw,personal_updates_per_epoch=up))
            fold_rows.append(dict(scheme=scheme,fold=fold_index,held_families=';'.join(sorted(held)),shared_TRAIN_records=len(train),shared_calibration_records=len(cal_shared),shared_TRAIN_subjects=len({r['subject'] for r in train}),shared_TRAIN_samples=sum(r['common_samples'] for r in train),target_TRAIN_records=len(personal_train),target_calibration_records=len(cal),target_calibration_samples=sum(r['common_samples'] for r in cal),CLIP_windows=clip_windows,CLIP_batches=plans,native192_windows=native,native_B64_steps=math.ceil(native/64),W_initial_windows=initial_w,W_initial_B32_steps=math.ceil(initial_w/32),personal512_windows=n_person_windows,personal_B8_steps=n_person_steps,Ccap_fit_windows=native-4*len(train),Ccap_fixed_lambda=.01))
            if scheme=='NEW_SINGLE5':assert (len(train),sum(r['common_samples'] for r in train),len(cal),sum(r['common_samples'] for r in cal))==(359,20759234,49,2581296)
            if scheme=='EXISTING_D24_FOLD0':assert (len(train),len(personal_train),len(cal),sum(r['common_samples'] for r in cal),initial_w,n_person_windows,n_person_steps)==(282,220,85,4595952,502621,2087386,260942)
            for r in rows:members.append(dict(scheme=scheme,fold=fold_index,record=r['record'],subject=r['subject'],source_family=r['source_family'],story=r['story'],common_samples=r['common_samples'],expert_role='CALIBRATION_HELD' if r['source_family'] in held else 'TRAIN',target49=r['record'] in target_records))
            if not reuse:
                persist_inputs+=clip_windows*192*64*4+128
                persist_head+=3*(native*1536*4+128)+native*192*4+128
                persist_ft+=3*(native*(1536+192)*4+2*128)
            for budget,epochs in [('HISTORY_FIXED',budget_median),('FULL_CAP_FIXED',budget_caps)]:
                for stage in rates:
                    ep=epochs[stage];fits=147 if 'PERSONAL' in stage else 3
                    if reuse and stage in ['T_CLIP','T_HEAD','T_GLOBAL_FT']:ep=fits=0
                    per_epoch=plans if stage=='T_CLIP' else (math.ceil(native/64) if stage in ['T_HEAD','T_GLOBAL_FT'] else (math.ceil(initial_w/32) if stage=='W_INITIAL' else n_person_steps))
                    updates=3*ep*per_epoch
                    seconds=0.
                    if 'PERSONAL' in stage:
                        for seed in SEEDS:
                            for subject in subjects:
                                tr=[r for r in personal_train if r['subject']==subject]
                                seconds+=ep*math.ceil(sum(windows(r,512,6) for r in tr)/8)*personal_rates[stage,seed,subject]
                    else:seconds=ep*per_epoch*sum(rates[stage])
                    windows_per_epoch=plans*128 if stage=='T_CLIP' else (native if stage in ['T_HEAD','T_GLOBAL_FT'] else (initial_w if stage=='W_INITIAL' else n_person_windows))
                    frame=192 if stage in ['T_CLIP','T_HEAD','T_GLOBAL_FT'] else (320 if stage=='W_INITIAL' else 512)
                    stage_rows.append(dict(scheme=scheme,fold=fold_index,budget=budget,stage=stage,fits=fits,fixed_epochs=ep,updates=updates,window_presentations=3*ep*windows_per_epoch,nominal_sample_presentations=3*ep*windows_per_epoch*frame,T_personal_Hann_valid_presentations=3*ep*n_T_valid if stage=='T_PERSONAL' else None,elapsed_worker_hours_proxy=seconds/3600,elapsed_worker_hours_empirical_low=updates*min(rates[stage])/3600,elapsed_worker_hours_empirical_high=updates*max(rates[stage])/3600))
        if len(folds)>1:assert total_cal_target==305
        k=len(folds);NN_state=3*k*(49*max(checkpoint_sizes['T_PERSONAL'])+49*max(checkpoint_sizes['W_PERSONAL'])+max(checkpoint_sizes['W_INITIAL'])+
            (0 if reuse else max(checkpoint_sizes['T_CLIP'])+max(checkpoint_sizes['T_PERSONAL'])+1024**2))
        Ccap_coef=0 if reuse else 3*k*(3264*192+192)*8
        moments=0 if reuse else 3*k*(3264*3264+3264*192+3264+192)*8
        prediction=total_oof_points*57+total_cal_target*2*128
        final_only=int(math.ceil(1.1*NN_state))+Ccap_coef+moments+prediction+k*32*1024**2
        materialized=final_only+persist_inputs+persist_head+persist_ft
        storage.append(dict(scheme=scheme,folds=k,NN_final_state_allowance_bytes=int(math.ceil(1.1*NN_state)),Ccap_coefficients_bytes=Ccap_coef,Ccap_moment_artifacts_bytes=moments,OOF_predictions_target_mask_bytes=prediction,light_metadata_allowance_bytes=k*32*1024**2,RAM_stream_persistent_total_bytes=final_only,legacy_normalized_EEG_cache_bytes=persist_inputs,pretrained_encoder_head_latent_target_bytes=persist_head,post_FT_latent_P_cache_bytes=persist_ft,fully_materialized_total_bytes=materialized,calibration_target_records=total_cal_target,calibration_samples=total_oof_points))
        for budget in ['HISTORY_FIXED','FULL_CAP_FIXED']:
            rs=[r for r in stage_rows if r['scheme']==scheme and r['budget']==budget]
            summary_rows.append(dict(scheme=scheme,budget=budget,neural_stage_fits=sum(r['fits'] for r in rs),Ccap_ridge_fits=0 if reuse else 3*k,
                inherited_T_shared_chains=3*k if reuse else 0,updates=sum(r['updates'] for r in rs),elapsed_worker_hours_proxy=sum(r['elapsed_worker_hours_proxy'] for r in rs),elapsed_worker_hours_empirical_low=sum(r['elapsed_worker_hours_empirical_low'] for r in rs),elapsed_worker_hours_empirical_high=sum(r['elapsed_worker_hours_empirical_high'] for r in rs),shared_worker_hours=sum(r['elapsed_worker_hours_proxy'] for r in rs if 'PERSONAL' not in r['stage']),personal_worker_hours=sum(r['elapsed_worker_hours_proxy'] for r in rs if 'PERSONAL' in r['stage']),ideal_shared2_plus_personal8_hours=sum(r['elapsed_worker_hours_proxy']/(8 if 'PERSONAL' in r['stage'] else 2) for r in rs),note='No new speed measured; historical elapsed includes validation/I/O/concurrency; ideal division is scenario, not measured calendar or guarantee'))
    save('FAMILIES.csv',families);save('SUBJECT_FOLD_COVERAGE.csv',coverage);save('FOLDS.csv',fold_rows);save('RECORD_MEMBERSHIP.csv',members)
    save('HISTORICAL_STAGE_COSTS.csv',history);save('PROJECTED_STAGE_BUDGETS.csv',stage_rows);save('SCENARIO_TOTALS.csv',summary_rows);save('DISK_BUDGETS.csv',storage)
    save('REUSABLE_D24_T_ASSETS.csv',reuse_assets)
    save('INHERITED_D24_T_CHAINS.csv',reuse_chains)
    write('FAMILY_ASSIGNMENTS.json',assignments);write('HISTORICAL_SUMMARY.json',historical)
    sources=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),metadata_or_source_hashes=PINS,
                 old_prepared_EEG_bytes=(OLD/'prepared/train_eeg.npy').stat().st_size,
                 old_prepared_EEG_expected_bytes=len(clip)*192*64*4+128,
                 shape_formulas=dict(EEG_window_float32=[192,64],encoder_latent_float32=[8,192],native_target_or_P_float32=[192],Ccap_float64=[3264,192]),
                 caveat='All .stat calls/JSON/source reads only; no numpy import, tensor decode, raw signal, feature or parameter values read')
    write('SOURCES_AND_SHAPES.json',sources)
    free=shutil.disk_usage(ROOT).free;reserve=64*1024**3
    summary=dict(status='FEASIBILITY_ONLY; NO TRAINING AUTHORIZED',shared_TRAIN_records=426,shared_subjects=70,shared_families=37,target_records=305,target_subjects=49,target_families=20,
        full_shared_samples=sum(r['common_samples'] for r in rows),full_target_samples=sum(r['common_samples'] for r in personal),CLIP_eligible_windows=126341,CLIP_batches_per_epoch=820,
        proposed_fixed_history_budget=budget_median,full_cap_budget=budget_caps,historical=historical,folds=fold_rows,scenarios=summary_rows,storage=storage,
        SATA_free_bytes=free,SATA_reserve_bytes=reserve,SATA_available_after_reserve_bytes=free-reserve,
        source_sha256=sources['source_sha256'],source_metadata_reads=len(PINS),neural_NN_calls=0,new_fits=0,optimizer_updates=0,
        raw_array_reads=0,model_parameter_decodes=0,old_VAL_array_reads=0,test_external_reads=0,
        elapsed_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu)
    write('SUMMARY.json',summary);print(json.dumps({k:v for k,v in summary.items() if k not in ['historical','folds']}))


if __name__=='__main__':main()
