"""JSON/source/stat-only population FT cost preparation; no array imports or model work."""
import datetime,hashlib,json,math,os,shutil,statistics,subprocess
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_population_ft_preparation_20261203')
OLD=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_seawave_seen_reference_20261106')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def summarize(rows):
    updates=sum(x['actual']['optimizer_updates'] for x in rows)
    wall=sum(x['committed_elapsed_seconds'] for x in rows)
    cpu=sum(x['committed_CPU_seconds'] for x in rows)
    per=[x['committed_elapsed_seconds']/x['actual']['optimizer_updates'] for x in rows]
    return dict(fits=len(rows),actual_updates=updates,wall_seconds=wall,CPU_seconds=cpu,
        weighted_seconds_per_update=wall/updates,fit_ratio_min=min(per),fit_ratio_median=statistics.median(per),fit_ratio_max=max(per),
        peak_cuda_reserved_min=min(x['peak_cuda_reserved'] for x in rows),peak_cuda_reserved_max=max(x['peak_cuda_reserved'] for x in rows))
def main():
    ROOT.mkdir(exist_ok=False)
    inv=load(OLD/'INVENTORY.json');cost=load(OLD/'report01/FIT_COSTS.json')
    rows=inv['phase_records'];tr=rows['train'];val=rows['val']
    assert len(tr)==426 and len(val)==49
    ntr=sum(x['common_samples'] for x in tr);nv=sum(x['common_samples'] for x in val)
    windows=sum((x['common_samples']-512)//6+1 for x in tr);steps=math.ceil(windows/8)
    unique=sum(((x['common_samples']-512)//6)*6+512 for x in tr)
    calls=points=0
    for r in val:
        n=r['common_samples']
        for a in range(0,n,4096):
            calls+=1;points+=min(n,min(n,a+4096)+124)-max(0,a-124)
    assert (windows,steps,windows%8,unique)==(4013433,501680,1,24296154)
    initial=[x for x in cost if x['stage']=='initial'];personal=[x for x in cost if x['stage']=='personal']
    pstats=summarize(personal);istats=summarize(initial)
    byseed={str(seed):summarize([x for x in personal if x['seed']==seed]) for seed in [1024,2026,31415]}
    fixed=[]
    for seed in [1024,2026,31415]:
        d=OLD/'formal'/f'seed{seed}'/'initial';v=load(d/'COMPLETED.json')
        fixed.append(dict(seed=seed,path=str(d/'SELECTED.pt'),original_selected_sha256=v['selected_sha256'],
            selected_epoch=v['selected_epoch'],COMPLETED_sha256=sha(d/'COMPLETED.json'),
            files={p.name:p.stat().st_size for p in d.glob('*.pt')}))
    gib=1024**3;cap=steps*30*3
    valpass=max(x['actual']['validation_calls']//x['actual']['validation_passes'] for x in initial)
    assert calls==valpass==752 and points==3109389
    # Existing cost ratios include old validation, saves, initialization and concurrency.
    estimation=dict(method='Historical matched personal FT total worker wall/update times new scientific updates; includes old overhead, not new measured pure GPU throughput or calendar ETA.',
        cap_updates=cap,three_seed_30epoch_worker_hours=cap*pstats['weighted_seconds_per_update']/3600,
        per_seed_30epoch_worker_hours={k:steps*30*v['weighted_seconds_per_update']/3600 for k,v in byseed.items()},
        weighted_reference_seconds_per_epoch=steps*pstats['weighted_seconds_per_update'],
        historical_fit_ratio_median_cap_hours=cap*pstats['fit_ratio_median']/3600,
        historical_fit_ratio_range_cap_hours=[cap*pstats[k]/3600 for k in ['fit_ratio_min','fit_ratio_max']],
        not_a_wall_limit_or_runtime_commitment=True,initial_different_B32_L320_not_used_for_matched_FT_estimate=True)
    memory=dict(TRAIN_FP32_EEG_and_target_bytes=ntr*65*4,VAL_FP32_EEG_and_target_bytes=nv*65*4,
        combined_device_payload_bytes=(ntr+nv)*65*4,combined_device_payload_GiB=(ntr+nv)*65*4/gib,
        rejected_full_materialized_TRAIN_X_bytes=windows*64*512*4,unfold_is_view=True,
        peak_cuda_reserved_old_initial=istats['peak_cuda_reserved_max'],
        old_initial_reservation_above_combined_payload=istats['peak_cuda_reserved_max']-(ntr+nv)*65*4,
        proposed_per_worker_CUDA_cap_GiB=12,proposed_RSS_cap_GiB=8,
        proposed_two_workers_on_one_GPU_cap_GiB=24,actual_new_population_peak_measured=False)
    # The scheduler stores d+2 increments as Python floats (pickle binary float payload 9B).
    inc=windows//8+2;oldinc=initial[0]['training_geometry']['windows']//32+2
    current=max(x['files']['CURRENT.pt'] for x in fixed)
    disk=dict(scheduler_increment_floats=inc,scheduler_float_pickle_payload_bytes_lower=inc*9,
        old_initial_increment_floats=oldinc,estimated_CURRENT_bytes_from_old_plus_increment_delta=current+(inc-oldinc)*9,
        estimation_excludes_new_history_and_metadata_growth=True,proposed_CURRENT_cap_bytes=16*1024**2,
        three_CURRENT_plus_three_atomic_temporary_cap_bytes=6*16*1024**2,
        SELECTED_and_FINAL_three_seed_bytes=sum(x['files']['SELECTED.pt']+x['files']['FINAL.pt'] for x in fixed),
        optional_three_selected_FP64_VAL_wave_bytes=3*nv*8,
        proposed_root_cap_bytes=512*1024**2,new_persistent_normalized_EEG_or_windows=False)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    out=dict(date=now,mode='PREPARATION_ONLY',computation_host='server2203',source_sha256=sha(__file__),
        scientific_arrays_read=0,new_NN_calls=0,optimizer_updates=0,weights_decoded=0,new_fits=0,
        inputs={str(p):sha(p) for p in [OLD/'INVENTORY.json',OLD/'report01/FIT_COSTS.json',OLD/'PROTOCOL_V04.json']},
        cohort=dict(TRAIN_records=len(tr),TRAIN_people=len({x['subject'] for x in tr}),VAL_records=len(val),VAL_people=len({x['subject'] for x in val}),TRAIN_common_points=ntr,VAL_common_points=nv),
        geometry=dict(frame=512,hop=6,batch=8,windows_per_epoch=windows,updates_per_epoch=steps,tail=1,
            unique_target_coordinates_per_epoch=unique,target_presentations_per_epoch=windows*512,
            unique_TRAIN_points_excluded_by_window_tails=ntr-unique,three_seed_30epoch_update_cap=cap,
            minimum_five_epochs_all_seeds_updates=steps*5*3,
            VAL_calls_per_pass=calls,VAL_input_points_per_pass=points,VAL_max_passes_including_minus1=93,
            VAL_call_cap=calls*93,VAL_input_points_cap=points*93),
        initial_assets=fixed,historical_matched_personal=pstats,historical_matched_personal_per_seed=byseed,
        historical_initial_different_operator=istats,estimation=estimation,memory=memory,persistent_budget=disk,
        resources=dict(SATA_free_bytes=shutil.disk_usage(ROOT).free,SATA_after_64GiB_reserve=shutil.disk_usage(ROOT).free-64*gib,
            MemAvailable=[x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable')],
            GPUs=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True).splitlines()),
        notes=['No new population performance estimated.','Original TRAIN/VAL only; no old test/external payloads opened.','No paper-exact population entry exists; proposed operator inherits explicitly documented D27 FT adaptation.'])
    (ROOT/'FEASIBILITY.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
