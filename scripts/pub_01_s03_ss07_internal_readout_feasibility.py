"""Read-only existing source/JSON geometry; never imports scientific libraries."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import time

SATA=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
D33=SATA/'s03_source_held_reliability_20261130'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    begin=time.monotonic();p=read(D33/'PROTOCOL_V03.json');rows=p['calibration']
    source_defs=[
        ('T encoder',HOME/'s03_strong_baselines_20261015/transformer_available01/input/pub_01_s03_method_models.py',[(13,44),(47,64)]),
        ('T native/physical bridge',SATA/'s03_personal_transformer_control_20261118/input/pub_01_s03_ss07_personal_transformer_core.py',[(152,202),(306,317)]),
        ('T global64 native calls',SATA/'s03_reliability_core_20261130.py',[(83,106)]),
        ('W author',SATA/'s03_seawave_seen_reference_20261106/author/EEGWaveRegressor.py',[(119,160)]),
        ('W original continuous',SATA/'s03_seawave_seen_reference_20261106/input_v04/pub_01_s03_ss07_seawave_seen_model.py',[(61,78)]),
        ('W geometry',SATA/'s03_seawave_seen_reference_20261106/input_v04/pub_01_s03_ss07_seawave_seen_data.py',[(23,23)]),
        ('D33 fold and personal starts',D33/'input_v03/pub_01_s03_ss07_source_held_core.py',[(31,45),(119,144)]),
        ('D33 fixed bindings and one-pass prediction',D33/'input_v03/pub_01_s03_ss07_source_held_evaluate.py',[(27,88)]),
    ]
    sources=[]
    for role,path,ranges in source_defs:
        text=path.read_text();lines=text.splitlines()
        assert all(1<=a<=z<=len(lines) for a,z in ranges)
        sources.append(dict(role=role,path=str(path),sha256=sha(path),bytes=path.stat().st_size,line_ranges=ranges))
    sums=dict(T_model_records=0,W_model_records=0,T_calls=0,T_input_windows=0,T_retained_windows=0,W_calls=0,W_input_sample_times=0)
    total=valid=segments=points=0;maximum_record=maximum_W_input=0;binding_keys=set()
    for row in rows:
        n=row['common_samples'];native=(n-192)//96+1;offset=row['offset'];full=p['TRAIN_phase_native_windows']
        assert 0<=offset and offset+native<=full
        total+=n;valid+=(native-1)*96+190;maximum_record=max(maximum_record,n)
        stop=(native-1)*96+191;blocks=(stop-1)//3840;segments+=blocks;points+=blocks*3840
        for seed in p['seeds']:
            sums['T_model_records']+=1;sums['W_model_records']+=1;sums['T_retained_windows']+=native
            for start in range(offset//64*64,offset+native,64):sums['T_calls']+=1;sums['T_input_windows']+=min(64,full-start)
            for start in range(0,n,4096):
                size=min(n,min(n,start+4096)+124)-max(0,start-124)
                sums['W_calls']+=1;sums['W_input_sample_times']+=size;maximum_W_input=max(maximum_W_input,size)
            for stage in ['T_PERSONAL','W_PERSONAL']:binding_keys.add(f'{stage}_seed{seed}_{row["subject"]}')
    assert sums=={k:v for k,v in p['prediction_expected']['CAL'].items() if k in sums}
    assert (len(rows),len({r['subject'] for r in rows}),total,valid,segments,points)==(85,49,4595952,4591702,1153,4427520)
    bindings=[]
    for key in sorted(binding_keys):
        folder=D33/'fits'/key;receipt=read(folder/'COMPLETED.json');state=folder/'CURRENT.pt'
        assert receipt['passed'] and state.is_file()
        bindings.append(dict(key=key,metadata_path=str(folder/'COMPLETED.json'),metadata_sha256=sha(folder/'COMPLETED.json'),state_path=str(state),state_bytes=state.stat().st_size,previously_audited_state_sha256=receipt['final_state_sha256'],state_rehashed_or_decoded_now=False))
    d33=read(D33/'COMPLETED.json');gates=read(D33/'GATE_COSTS.json');d30=read(SATA/'s03_fixed_fusion_diagnostic_20261130/COMPLETED.json')
    nongate=d33['elapsed_seconds']-sum(x['elapsed_seconds'] for x in gates)
    fraction=(sums['T_calls']+sums['W_calls'])/(sums['T_calls']+sums['W_calls']+p['prediction_expected']['VAL']['T_calls']+p['prediction_expected']['VAL']['W_calls'])
    cfg=read(HOME/'s03_strong_baselines_20261015/transformer_available01/training_seed1024_attempt04/config_frozen.json')['transformer'];assert cfg['width']==64 and cfg['latent_dim']==8
    result=dict(scope='source and existing JSON only; conditional feasibility, not frozen experiment protocol',source_protocol_sha256=sha(D33/'PROTOCOL_V03.json'),sources=sources,conditional_geometry=sums,
        records=85,people=49,physical_record_points=total,Hann_valid_points=valid,segments=segments,segment_points=points,
        representations=dict(T_preprojection_channels=64,W_preprojection_channels=32,T_native_window=192,T_hop=96,W_CORE=4096,W_halo=124,T_effective_physical_radius=190,W_effective_physical_radius=124),
        storage=dict(full_FP32_all3seed_bytes=total*96*3*4,segment_FP32_all3seed_bytes=points*96*3*4,full_FP64_all3seed_bytes=total*96*3*8,segment_FP64_all3seed_bytes=points*96*3*8,
            native_T_all_retained_FP32_bytes=sums['T_retained_windows']*192*64*4,T_one_global64_preprojection_FP32_bytes=64*192*64*4,W_maximum_input_length=maximum_W_input,W_one_preprojection_FP32_bytes=maximum_W_input*32*4,
            maximum_record_points=maximum_record,one_record_T_FP64_accumulation_bytes=maximum_record*64*8,outer_12role_corrections_FP64_bytes=points*12*8),
        conditional_readout=dict(roles=['T64','W32','TW96','physical_TW2'],feature_dims=[64,32,96,2],parameters_including_intercept=[65,33,97,3],three_seed_all_roles_parameters=3*(65+33+97+3),actual_decompositions=10*4*3,actual_inner_coefficient_vectors=6*9*4*3,actual_outer_vectors=4*4*3,all_actual_vectors=6*9*4*3+4*4*3,
            all_coefficients_raw_bytes=(6*9*3+4*3)*(65+33+97+3)*8,inner_segment_rows=3459*9*4*3,inner_person_rows=6336*3,inner_candidate_seed_rows=4*9*4*3,
            outer_rules=18,outer_segment_rows=1153*18,outer_person_rows=49*18,outer_family_rows=4*18,
            shared_inner_lambdas_per_outer_per_role=True,fit_authorized_now=False),
        measured_references=dict(D33_full_CAL_VAL_gates_wall=d33['elapsed_seconds'],D33_gate_wall=sum(x['elapsed_seconds'] for x in gates),D33_non_gate_residual_wall=nongate,D33_CPU_seconds=d33['CPU_seconds'],D33_peak_RSS=d33['peak_RSS_bytes'],D33_peak_CUDA_reserved=d33['peak_CUDA_reserved'],D30_VAL_only_full_scalar_wall=d30['elapsed_seconds'],CAL_call_fraction=fraction,heuristic_CAL_scalar_wall=nongate*fraction,feature_hook_transfer_Hann_time_measured=False),
        current_resources=dict(SATA_free_bytes=shutil.disk_usage(SATA).free,MemAvailable_bytes=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024,SATA_reserve_bytes=64*1024**3),
        fixed_personal_checkpoints=dict(count=len(bindings),each_stage=147,each_seed=98,receipt_identity_list_sha256=hashlib.sha256(json.dumps(bindings,sort_keys=True).encode()).hexdigest(),
            state_bytes_total=sum(b['state_bytes'] for b in bindings),CURRENT_template=str(D33/'fits/{T_PERSONAL|W_PERSONAL}_seed{seed}_{subject}/CURRENT.pt'),
            source_receipts_template=str(D33/'fits/{key}/COMPLETED.json'),previously_audited_weight_SHA_referenced=True,state_rehashed_or_decoded_now=False),
        scientific_arrays_read=0,checkpoint_tensor_decodes=0,new_NN=0,new_fits=0,wall_seconds=time.monotonic()-begin)
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
