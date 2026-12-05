"""D44 V02 adds the explicitly requested real-tail deployment/calibration budget. JSON only."""
import hashlib,json,math
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01');ROOT=BASE/'s03_long_window_audio_metadata_20261203'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    prior=ROOT/'INTERFACE_GEOMETRY.json';p=json.loads(prior.read_text());assert p['scientific_arrays_opened']==0
    phases={}
    for phase in ['train','val']:
        rows=[x for x in p['records'] if x['phase']==phase]
        nw=sum((x['common_samples']+1919)//1920 for x in rows)
        tails=sum(x['common_samples']%1920>0 for x in rows)
        calls=sum(math.ceil(math.ceil(x['common_samples']/1920)/8) for x in rows)
        common=sum(x['common_samples'] for x in rows)
        phases[phase]=dict(records=len(rows),full_plus_true_tail_windows=nw,true_tail_windows=tails,record_B8_calls=calls,
            input_sample_times=nw*1920,physical_output_points=common,
            repeated_input_due_to_true_tail=sum((1920-x['common_samples']%1920)%1920 for x in rows),
            original_Hann_positive_target_points=sum(((x['common_samples']-192)//96)*96+190 for x in rows))
    # Pure scalar parameter count for the fully explicit coordinator structure.
    adapter=(64*96+96)+(64*192+192)+(192*96+96)+2*96
    temporal8=8*((192*9+192)+(96*192+192)+(192*96+96)+2*96)
    concat=(480*96+96)+2*96
    context2=2*((96*31+96)+2*96+(3*96*96+3*96)+(96*96+96)+2*96+(96*384+384)+(384*96+96))
    backbone=adapter+temporal8+concat+context2
    pars=dict(adapter=adapter,temporal8=temporal8,concatenate_projection=concat,context2=context2,backbone=backbone,
        scalar_outputs_all3heads_per_target=2*(96+1)+(192+1),L_E=backbone+387,L_EM=backbone+11*387,delta=10*387,
        paper_reported_64ch_parameters=631425,explicit_adaptation_difference_to_paper=backbone+11*387-631425)
    assert pars['L_E']==628131 and pars['L_EM']==632001
    tr=phases['train'];val=phases['val'];nval=p['phase_geometry']['val']['common_points'];train=p['phase_geometry']['train']
    result=dict(passed=True,source_sha256=sha(__file__),prior_geometry_sha256=sha(prior),scientific_arrays_opened=0,NN=0,optimizer_updates=0,
        real_audio_preprocessing_executed=False,stage='SPEC_BUDGET_ONLY_NOT_TRAINING',
        architecture_parameter_formula=pars,TRAIN_per_epoch=dict(windows=24686,global_B8_steps=3086,tail=6,point_presentations=47397120),
        deployment=phases,
        fixed60epochs_two_roles_three_seeds=dict(fits=6,optimizer_updates=3086*60*6,window_presentations=24686*60*6,
            EEG_and_envelope_points_each=47397120*60*6,Mel_scalar_targets_joint3seeds=47397120*60*3*10,
            VAL_passes=360,VAL_record_B8_calls=val['record_B8_calls']*360,VAL_windows=val['full_plus_true_tail_windows']*360,
            VAL_input_points=val['input_sample_times']*360,VAL_true_tail_windows=val['true_tail_windows']*360),
        six_selected_global_TRAIN_positive_affine=dict(fits=6,extra_optimizer_updates=0,passes=6,
            model_records=426*6,record_B8_calls=tr['record_B8_calls']*6,native30s_windows=tr['full_plus_true_tail_windows']*6,
            input_sample_times=tr['input_sample_times']*6,raw_common_target_points=tr['physical_output_points']*6,
            proposed_original_Hann_valid_target_points=tr['original_Hann_positive_target_points']*6,
            support_policy='Proposed old Hann positive support, otherwise allN count given explicitly; formal protocol must choose once',
            coefficients='One global positive slope/intercept per selected model, TRAIN-only sufficient moments, no person/story/VAL fits',
            nonpositive_slope_or_degenerate_variance_policy='Not yet frozen; raw prediction/MSE must remain available, no silent valid calibration'),
        frozen_three_seed_mean_rules=dict(rules=2,new_NN=0,new_optimization=0,expert_members_each=3,
            selected_full_wave_outputs_per_rule=nval,raw_and_affine_metrics_use_same_selected_cache=True),
        proposed_persistent_bytes=dict(unique_FP32_Mel=p['proposed_unique_10band_FP32_Mel_bytes'],
            original_GPU_EEG_envelope=p['original_EEG_plus_envelope_FP32_payload_bytes'],
            all_record_GPU_Mel_if_copied=p['per_record_Mel_FP32_duplicate_bytes'],
            all_record_GPU_EEG_env_Mel_if_copied=p['original_EEG_plus_envelope_FP32_payload_bytes']+p['per_record_Mel_FP32_duplicate_bytes'],
            fused_all_outputs_FP32_selected_plus_last=(3*1+3*11)*nval*4*2,
            all_envelope_FP32_selected_plus_last=6*nval*4*2,
            two_physical_ensemble_FP64_VAL_waves=2*nval*8,
            six_current_model_Adam_best_raw_FP32_lower_estimate=(pars['L_E']*3+pars['L_EM']*3)*4*4,
            recommended_writer_root_with_rolling_predictions_and_unique_Mel=4*1024**3,
            no_persistent_fullTRAIN_predictions_for_affine=True,actual_new_model_CPU_GPU_peak_or_runtime_measured=False),
        notes=['V01 full30s-prefix-only geometry preserved; V02 accounts for tail suffix deployment required by later coordinator SPEC.',
            'VAL real tail does not add or remove original752 score blocks; complete record output is now reconstructed.',
            'TRAIN global shuffled batch count3086 differs from per-record deployment batches; do not confuse counters.',
            'No extraction, engineering or training launch is authorized by this metadata execution.'])
    q=ROOT/'INTERFACE_BUDGET_V02.json'
    with q.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
if __name__=='__main__':main()
