"""2203 stdlib-only candidate interfaces; no author import, arrays, NN or fit.

This enumerates metadata and coordinate contracts. It cannot launch training.
The alternatives below are not an experiment freeze.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_interfaces_20261202')
INPUT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118/INPUTS.json')
BLOCKS = Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
INPUT_SHA = 'f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c'
HQ_COMMIT = 'cad9ddc55953a6e5d33609fa63136e65e9f9b853'
DECAF_COMMIT = 'f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def csv_out(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def native_intervals(n, role, length=320, shift=0):
    if role == 'HQ':
        return [(a, a + length) for a in range(0, n - length + 1, length)]
    return [(a + 224, a + 448) for a in range(0, n - 448 - shift + 1, 448)]


def dense_chunks(n, length):
    """Full record coverage, full input windows, disjoint retained output.

    Final right-aligned input overlaps earlier input; only previously unwritten
    suffix is retained. No padding, zero-history fabrication or target access.
    """
    if n < length:
        raise ValueError('short record needs a separately approved policy')
    starts = list(range(0, n - length + 1, length))
    if starts[-1] + length < n:
        starts.append(n - length)
    end = 0; rows = []
    for a in starts:
        rows.append((a, a + length, end, a + length))
        end = a + length
    assert end == n
    return rows


def covered(intervals, start, stop):
    return sum(max(0, min(b, stop) - max(a, start)) for a, b in intervals)


def parameter_counts():
    # Derived from fixed constructors, not imported/instantiated author models.
    d = 128; inner = 1024
    attention = 4 * (d*d + d) + 2*d
    ff = d*inner*9 + inner + inner*d + d + 2*d
    eeg = 64*d*7 + d + 8*(attention+ff) + 71*d+d + d+1
    subject = 71*d+d
    gru = 2*(3*d*d + 3*d*d + 6*d)
    forecaster = (d*7+d) + 2*d + gru + 2*d + 4*(d*d+d) + (d*d+d) + (d*224+224)
    dead_forecaster = 2*d + 4*(d*d+d)
    fusion = 2*16*5+16 + 16*8*3+8 + 8+1
    assert (eeg, forecaster, fusion) == (11094273, 311136, 577)
    return [dict(role='HQ', declared=eeg, output_active=eeg, inactive=0),
            dict(role='DECAF_EEG', declared=eeg, output_active=eeg-subject, inactive=subject),
            dict(role='DECAF_FULL', declared=eeg+forecaster+fusion,
                 output_active=eeg-subject+forecaster-dead_forecaster+fusion,
                 inactive=subject+dead_forecaster)]


def selftest():
    cases = 0
    for n in [320, 321, 447, 448, 449, 1001, 60000]:
        for length in [224, 320]:
            if n < length: continue
            chunks = dense_chunks(n, length)
            assert chunks[0][2] == 0 and chunks[-1][3] == n
            for i, (a,b,u,v) in enumerate(chunks):
                assert b-a == length and a <= u < v <= b and 0 <= a < b <= n
                if i: assert chunks[i-1][3] == u
            cases += 1
    assert native_intervals(1000, 'DECAF') == [(224,448),(672,896)]
    assert covered(native_intervals(1000, 'DECAF'), 1, 960) == 448
    assert native_intervals(640, 'HQ') == [(0,320),(320,640)]
    assert len(native_intervals(480, 'DECAF', shift=32)) == 1
    assert len(native_intervals(479, 'DECAF', shift=32)) == 0
    assert all(x['declared']-x['output_active'] == x['inactive'] for x in parameter_counts())
    return dict(passed=True, dense_coordinate_cases=cases, native_and_shift_cases=5,
                author_imports=0, NN=0, optimizer_updates=0)


def deployment():
    """Separate additive receipt: shared native/dense selected-checkpoint pass.

    Only full 320/224 tiles are required on these existing 752 blocks. DECAF's
    raw EEG prediction for tile k-1 is the ordinary deploy past input at tile k;
    reuse it before current-window minmax, not the previous fused prediction.
    """
    data=json.loads(INPUT.read_text()); assert sha(INPUT)==INPUT_SHA
    mask=json.loads(BLOCKS.read_text()); rows=[]
    by_record={r['record']:r for r in data['phases']['val']}
    for b in mask['blocks']:
        if not b['eligible']: continue
        n=by_record[b['record']]['common_samples'];stop=((n-192)//96)*96+191
        z=min(b['start']+3840,stop)
        assert z <= n//320*320 and z <= n//224*224
    for phase,records in [('TRAIN',data['phases']['train']),('VAL',data['phases']['val'])]:
        for r in records:
            n=r['common_samples'];h=n//320;d=n//224
            rows.append(dict(phase=phase,record=r['record'],HQ_current_320=h,
                DECAF_current_224=d,DECAF_forecaster_calls=d-1,
                DECAF_first_tile_EEG_only=1,DECAF_raw_EEG_prediction_reuse=d-1,
                DECAF_native_scored_windows=n//448,
                HQ_batch64_calls=math.ceil(h/64),DECAF_batch64_calls=math.ceil(d/64)))
    folder=ROOT/'deployment_geometry_v01';folder.mkdir(exist_ok=False)
    csv_out(folder/'DEPLOYMENT_PASSES.csv',rows)
    totals={phase:{k:sum(r[k] for r in rows if r['phase']==phase) for k in rows[0] if k not in ['phase','record']} for phase in ['TRAIN','VAL']}
    info=dict(status='CANDIDATE_ONLY_NO_REAL_INFERENCE',source_sha256=sha(Path(__file__)),
        input_sha256=sha(INPUT),block_sha256=sha(BLOCKS),all_752_blocks_full_tiles_sufficient=True,
        geometry=totals,
        selected_checkpoint_passes=dict(
            HQ_VAL_one_per_seed=1,DECAF_VAL_at_most_per_seed_per_role=10,
            TRAIN_scale_calibration_one_per_selected_checkpoint=1,
            native_and_physical_share_same_raw_predictions=True,
            HQ_validation_selection_proposal='fixed final1000, no new VAL search',
            DECAF_validation_selection_proposal='max10/patience3, actual predicted past, physical49-person mean r'),
        reuse_contract='eval/dropout-off only; previous raw sigmoid EEG tile before minmax; no previous fused feedback; current/past EEG standardized separately',
        first_tile_policy='EEG-only current prediction, no available past; include in primary physical score; explicitly an adaptation',
        excluded_unscored_record_tails='Incomplete224/320 tails omitted; all original752 blocks remain fully supported',
        author_imports=0,scientific_array_reads=0,NN=0,optimizer_updates=0)
    save(folder/'COMPLETED.json',info);print(json.dumps(info))


def intervention_budget():
    """Additive budget receipt; no array reads or model execution."""
    prior=json.loads((ROOT/'deployment_geometry_v01/COMPLETED.json').read_text())
    data=json.loads(INPUT.read_text());assert sha(INPUT)==INPUT_SHA
    geom=prior['geometry'];tr=geom['TRAIN'];va=geom['VAL']
    expert_batches=3*(tr['HQ_batch64_calls']+va['HQ_batch64_calls'])+6*tr['DECAF_batch64_calls']+60*va['DECAF_batch64_calls']
    extra_reverse_windows=3*va['DECAF_forecaster_calls']
    extra_reverse_batches=3*sum(math.ceil((r['common_samples']//224-1)/64) for r in data['phases']['val'])
    frozen=dict(status='CANDIDATE_INTERVENTIONS_ONLY_NOT_EXECUTED',source_sha256=sha(Path(__file__)),
        original_geometry_receipt_sha256=sha(ROOT/'deployment_geometry_v01/COMPLETED.json'),
        selected_model_deployments=['ORIGINAL_PAST','PRIOR_WEIGHT_ZERO_FROZEN_CURRENT','REVERSE_PAST192'],
        epoch_selection_uses='ORIGINAL_PAST only; never interventions',
        fallback_points=49*223,
        expert_EEG_windows_total_cap=3*(tr['HQ_current_320']+va['HQ_current_320'])+6*tr['DECAF_current_224']+60*va['DECAF_current_224'],
        expert_EEG_record_local_B64_calls_total_cap=expert_batches,
        extra_reverse_forecaster_windows=extra_reverse_windows,extra_reverse_forecaster_B64_calls=extra_reverse_batches,
        original_posttraining_forecaster_windows_cap=3*tr['DECAF_forecaster_calls']+30*va['DECAF_forecaster_calls'],
        posttraining_forecaster_windows_with_reverse_cap=3*tr['DECAF_forecaster_calls']+33*va['DECAF_forecaster_calls'],
        extra_expert_EEG_forwards_for_interventions=0,extra_neural_fits_for_interventions=0,
        intervention_scale='same original selected model TRAIN affine, no intervention-specific recalibration',
        selected_cache_upper_bound_bytes=3*8*sum(r['common_samples'] for r in data['phases']['val'])*(1+1+2),
        actual_NN=0,actual_optimizer_updates=0,actual_scientific_array_reads=0)
    save(ROOT/'INTERVENTION_BUDGET_V01.json',frozen);print(json.dumps(frozen))


def run():
    started = time.monotonic()
    assert sha(INPUT) == INPUT_SHA
    data = json.loads(INPUT.read_text()); mask = json.loads(BLOCKS.read_text())
    assert data['patient_data'] == 'FORBIDDEN'
    train, val = data['phases']['train'], data['phases']['val']
    assert len(train) == 426 and len(val) == 49 and mask['eligible_blocks'] == 752
    # One manifest row = one original recording group; do not re-group by story.
    for phase in [train, val]:
        assert len({r['record'] for r in phase}) == len(phase)
        assert len({(r['subject'], r['story']) for r in phase}) == len(phase)
    out = ROOT/'metadata_v01'; out.mkdir(exist_ok=False)
    save(out/'SYNTHETIC_CHECK.json', selftest())
    record_rows=[]; by_record={r['record']:r for r in val}
    for phase_name, records in [('TRAIN',train),('VAL',val)]:
        for r in records:
            n=r['common_samples']; subject_id=int(r['subject'].split('-')[-1])
            assert 1 <= subject_id <= 71 and n >= 640
            record_rows.append(dict(phase=phase_name, record=r['record'], subject=r['subject'], story=r['story'],
                source_family=r['source_family'], samples=n, conditioner_zero_index=subject_id-1,
                HQ_native_5s_windows=n//320, HQ_native_10s_windows=n//640,
                DECAF_train_windows_shift0=(n-448)//89+1,
                DECAF_train_windows_shift32=(n-448-32)//89+1,
                DECAF_native_windows_shift0=n//448,
                DECAF_native_windows_shift32=(n-32)//448,
                dense_HQ_320_calls=len(dense_chunks(n,320)), dense_DECAF_224_calls=len(dense_chunks(n,224))))
    csv_out(out/'RECORD_GEOMETRY.csv', record_rows)
    train_rows=[r for r in record_rows if r['phase']=='TRAIN']
    val_rows=[r for r in record_rows if r['phase']=='VAL']
    budget=[]
    for variant, length, epochs in [('HQ_PAPER_5s',320,1000),('HQ_CODE_10s',640,1000)]:
        steps=len(train)//64; budget.append(dict(candidate=variant, roles=1, seeds=3, epochs_cap=epochs,
            windows_per_epoch=len(train), steps_per_epoch=steps, dropped_windows_per_epoch=len(train)%64,
            updates_per_seed=steps*epochs, updates_all_seeds=steps*epochs*3,
            current_target_points_per_seed=steps*64*length*epochs,
            EEG_time_points_per_seed=steps*64*length*epochs, warmup_steps=0, peak_lr=0.0005))
    for shift in [0,32]:
        count=sum(r['DECAF_train_windows_shift'+str(shift)] for r in train_rows); steps=count//64
        budget.append(dict(candidate='DECAF_EACH_ROLE_SHIFT_'+str(shift), roles=2, seeds=3, epochs_cap=10,
            windows_per_epoch=count, steps_per_epoch=steps, dropped_windows_per_epoch=count%64,
            updates_per_seed=steps*10, updates_all_seeds=steps*10*3,
            current_target_points_per_seed=steps*64*224*10,
            EEG_time_points_per_seed=steps*64*224*10, warmup_steps=steps*3,
            peak_lr=128**(-0.5)*(steps*3)**(-0.5)))
    csv_out(out/'TRAIN_BUDGETS.csv',budget)
    # Original Hann-valid target support. This reads only JSON indices, not y/EEG.
    block_rows=[]
    for b in mask['blocks']:
        if not b['eligible']: continue
        r=by_record[b['record']]; n=r['common_samples']; stop=((n-192)//96)*96+191
        a=max(b['start'],1); z=min(b['start']+3840,stop); assert z-a==b['samples']
        row=dict(record=r['record'],subject=r['subject'],story=r['story'],start=b['start'],valid_samples=z-a)
        for length in [320,640]:
            row['HQ_native_'+str(length)+'_missing']=z-a-covered(native_intervals(n,'HQ',length),a,z)
        for shift in [0,32]:
            row['DECAF_native_shift'+str(shift)+'_missing']=z-a-covered(native_intervals(n,'DECAF',shift=shift),a,z)
        row['dense_shift0_missing']=0
        # If EEG is requested at target t+32, raw EEG ends at N. No padding allowed here.
        row['dense_shift32_unavailable_EEG_target_points']=max(0,z-max(a,n-32))
        block_rows.append(row)
    csv_out(out/'BLOCK_SUPPORT.csv',block_rows)
    params=parameter_counts(); csv_out(out/'PARAMETER_FORMULAS.csv',params)
    # Storage admission proposal: CURRENT + SELECTED + one atomic-write allowance,
    # Adam state conservatively allocated for every declared parameter, overhead1MiB.
    state_bound=sum(3*(3*r['declared']*4+1024**2)*3 for r in params)
    input_ram=4*65*sum(r['common_samples'] for r in train+val)
    val_prediction_ram=8*9*sum(r['common_samples'] for r in val)
    # Attention matrices and FF activations are lower bounds, not measured VRAM.
    activation=[]
    for length in [224,320,640]:
        activation.append(dict(sequence_length=length, B=64,
            one_attention_matrix_all8layers_bytes=64*2*length*length*8*4,
            one_FF_hidden_all8layers_bytes=64*length*1024*8*4,
            status='LOWER_COMPONENT_COUNTS_NOT_PEAK_VRAM'))
    disk=shutil.disk_usage(ROOT)
    def query(args):
        try:
            p=subprocess.run(args,text=True,capture_output=True,timeout=10)
            return dict(returncode=p.returncode,stdout=p.stdout.strip(),stderr=p.stderr.strip())
        except (OSError,subprocess.TimeoutExpired) as e:return dict(error=str(e))
    resources=dict(captured_UTC=datetime.now(timezone.utc).isoformat(),disk_total=disk.total,disk_free=disk.free,
        required_reserve_bytes=64*1024**3, available_after_reserve=disk.free-64*1024**3,
        checkpoint_upper_bound_bytes=state_bound, input_full_float32_RAM_bytes=input_ram,
        nine_VAL_float64_predictions_bytes=val_prediction_ram,
        proposed_new_root_limit_bytes=8*1024**3, proposed_RAM_cap_per_worker_bytes=16*1024**3,
        proposed_GPU_cap_per_worker_bytes=16*1024**3, proposed_concurrency=2,
        gpus=query(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits']),
        compute_clients=query(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits']),
        meminfo=[x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemTotal:','MemAvailable:'))],
        admission='CANDIDATE_ONLY; real peak and wall unknown, no NN pilot authorized in this preparation')
    save(out/'RESOURCE_BUDGET.json',resources);csv_out(out/'ACTIVATION_COMPONENTS.csv',activation)
    source_receipts={name:dict(path=str(ROOT/name),sha256=sha(ROOT/name)) for name in
        ['SOURCE_ACQUISITION_COMPLETED.json','HQ_SOURCE_INDEX.csv','DECAF_SOURCE_REUSE_COMPLETED.json','DECAF_NECESSARY_SOURCE_INDEX.csv']}
    summary=dict(status='CANDIDATE_INTERFACE_METADATA_ONLY_NOT_TRAINING_FREEZE',task='PUB-01-S03_SS07',
        patient_data='FORBIDDEN',captured_UTC=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha(Path(__file__)),inputs=dict(path=str(INPUT),sha256=sha(INPUT)),
        blocks=dict(path=str(BLOCKS),sha256=sha(BLOCKS)),source_receipts=source_receipts,
        HQ_commit=HQ_COMMIT,DECAF_commit=DECAF_COMMIT,
        counts={phase:dict(records=len(rs),people=len({r['subject'] for r in rs}),samples=sum(r['common_samples'] for r in rs)) for phase,rs in [('TRAIN',train),('VAL',val)]},
        subject_max=max(int(r['subject'].split('-')[-1]) for r in train+val),
        VAL_unseen_subjects=sorted({r['subject'] for r in val}-{r['subject'] for r in train}),
        blocks_count=len(block_rows),block_valid_points=sum(r['valid_samples'] for r in block_rows),
        support_missing={key:dict(points=sum(r[key] for r in block_rows),blocks=sum(r[key]>0 for r in block_rows)) for key in block_rows[0] if key.endswith('_missing') or key.endswith('_points')},
        native_VAL_windows={key:sum(r[key] for r in val_rows) for key in ['HQ_native_5s_windows','HQ_native_10s_windows','DECAF_native_windows_shift0','DECAF_native_windows_shift32']},
        dense_VAL_calls_per_seed={key:sum(r[key] for r in val_rows) for key in ['dense_HQ_320_calls','dense_DECAF_224_calls']},
        TRAIN_budget=budget,parameter_counts=params,
        recommended_candidate_updates_cap=18000+2*42350*3,
        author_imports=0,author_commands_executed=0,scientific_array_reads=0,NN=0,optimizer_updates=0,
        new_dataset_or_weight_downloads=0,elapsed_seconds=time.monotonic()-started)
    save(out/'COMPLETED.json',summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['metadata','selftest','deployment','intervention']);args=parser.parse_args()
    if args.action=='selftest': print(json.dumps(selftest()))
    elif args.action=='deployment':deployment()
    elif args.action=='intervention':intervention_budget()
    else:run()
