"""D34 next-scope metadata only: D29 ordered B8 grid, HQ320 contributors."""
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')
INPUT=ROOT.parent/'s03_personal_transformer_control_20261118/INPUTS.json'


def run():
    d=json.loads(INPUT.read_text());out=ROOT/'next_personal_feasibility_v01';out.mkdir(exist_ok=False)
    assert hashlib.sha256(INPUT.read_bytes()).hexdigest()=='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c'
    people=[];record_rows=[];total_native=0;missing=0;tail_records=0;affected_windows=0
    for subject,rows in d['personal_train'].items():
        ends=[];count=0;native=0;maximum=0;target_valid=0;target_nominal=0;tail_points=0;tail_spans=0
        for r in rows:
            n=r['common_samples'];c=(n-512)//6+1;count+=c;ends.append(count);stop=((n-192)//96)*96+191
            tail_start=n//320*320;valid=0;points=0;spans=0
            for a in range(0,n-512+1,6):
                z=min(a+512,stop);u=max(a,1);valid+=max(0,z-u)
                q=max(0,z-max(u,tail_start));points+=q;spans+=q>0
            target_valid+=valid;target_nominal+=c*512;tail_points+=points;tail_spans+=spans
            record_rows.append(dict(subject=subject,record=r['record'],samples=n,physical512_spans=c,
                native320_full_tiles=n//320,partial_tail_points=n%320,
                tail_affected_supervision_spans=spans,tail_affected_valid_target_presentations=points,
                legal_full_tail_input_start=n-320,legal_tail_retained_start=tail_start,
                native320_tail_needed=n%320>0))
            tail_records+=n%320>0
        for step in range(math.ceil(count/8)):
            first=step*8;last=min(first+8,count);q=0
            while first<last:
                j=bisect_right(ends,first);base=ends[j-1] if j else 0;end=min(last,ends[j]);a=(first-base)*6;z=(end-1-base)*6+512
                # Tile id floor(N/320) is the legal right-aligned tail adapter,
                # retaining only [floor(N/320)*320,N), never overwriting earlier tiles.
                q+=(z-1)//320-a//320+1;first=end
            native+=q;maximum=max(maximum,q)
        old=d['budgets']['8'][subject]
        assert (count,math.ceil(count/8),target_nominal,target_valid)==tuple(old[k] for k in ['physical512_spans','optimizer_updates','nominal_target_points','valid_target_points'])
        people.append(dict(subject=subject,records=len(rows),windows=count,updates=math.ceil(count/8),
            nominal_target_points=target_nominal,valid_target_points=target_valid,
            native320_unique_inputs_across_ordered_B8_batches=native,native320_input_sample_times=native*320,
            max_native_inputs_in_one_optimizer_batch=maximum,
            tail_affected_spans=tail_spans,tail_affected_valid_target_presentations=tail_points))
        total_native+=native;missing+=tail_points;affected_windows+=tail_spans
    for name,records in [('PEOPLE_BUDGET.csv',people),('RECORD_TAILS.csv',record_rows)]:
        with (out/name).open('x',newline='') as f:w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    masks=json.loads(Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json').read_text())
    lookup={r['record']:r for r in d['phases']['val']}
    for b in masks['blocks']:
        if b['eligible']:assert b['start']+3840<=lookup[b['record']]['common_samples']//320*320
    weight_bytes=11094273*4;full_state_bytes=3*weight_bytes+1024**2
    free=shutil.disk_usage(ROOT).free;reserve=64*1024**3
    result=dict(status='METADATA_FEASIBILITY_ONLY_NO_NEW_MATRIX_AUTHORIZED',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),people=len(people),records=len(record_rows),
        unique_personal_TRAIN_points=sum(r['samples'] for r in record_rows),
        per_all49_one_pass={k:sum(r[k] for r in people) for k in ['windows','updates','nominal_target_points','valid_target_points','native320_unique_inputs_across_ordered_B8_batches','native320_input_sample_times']},
        all147_21epoch_cap={k:63*sum(r[k] for r in people) for k in ['windows','updates','nominal_target_points','valid_target_points','native320_unique_inputs_across_ordered_B8_batches','native320_input_sample_times']},
        ordered_B8_not_shuffled=True,max_native_inputs_in_one_batch=max(r['max_native_inputs_in_one_optimizer_batch'] for r in people),
        TRAIN_records_with_partial320_tail=tail_records,tail_affected_supervision_spans_per_pass=affected_windows,
        tail_affected_valid_target_presentations_per_pass=missing,
        VAL_all752_unchanged_by_tail_adapter=True,
        tail_adapter='input[N-320:N] only for leftover target suffix; do not alter earlier full320 tiles; no padding/no changed N',
        missing_without_adapter_not_silently_dropped=True,
        GPU_time_projection='UNMEASURED: B64/320 timing is not B<=max6 native-window timing; no new NN allowed here',
        declared_HQ_model_bytes=weight_bytes,checkpoint_budget=dict(
            all147_CURRENT_full_and_SELECTED_model_bytes=147*(full_state_bytes+weight_bytes),
            eight_atomic_full_state_allowance_bytes=8*full_state_bytes,
            alternative_both_full_state_bytes=147*2*full_state_bytes),
        SATA_free=free,SATA_reserve=reserve,SATA_available_after_reserve=free-reserve,
        current_ROOT_proposal_bytes=32*1024**3,
        scientific_array_reads=0,NN=0,optimizer_updates=0,new_fits=0,old_test_external_reads=0)
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':run()
