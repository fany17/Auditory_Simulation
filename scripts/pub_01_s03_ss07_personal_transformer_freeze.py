"""Freeze one actual D29 formal matrix after existing engineering evidence."""
import os
from pathlib import Path
import time

import pub_01_s03_ss07_personal_transformer_core as c


def main():
    c.need(not (c.ROOT/'PROTOCOL_V01.json').exists(),'Fresh formal freeze, never replace')
    inv=c.read(c.ROOT/'INPUTS.json')
    c.inputs_unchanged(inv)
    engineer=c.read(c.ROOT/'engineering/COMPLETED.json')
    exit=c.read(c.ROOT/'engineering/EXIT.json')
    independent=c.read(c.ROOT/'engineering/PHYSICAL_BATCH_INDEPENDENT_CHECK.json')
    sizing=c.read(c.ROOT/'engineering/CHECKPOINT_SIZING.json')
    c.need(engineer['passed'] and engineer['formal_fits']==0 and exit['returncode']==0
           and exit['actual_Popen_wait'] and exit['complete'],'Actual bounded engineering succeeded')
    c.need(independent['passed'] and independent['actual_NN_windows']==0 and sizing['passed'],
           'Actual independent synthetic geometry/gradient and checkpoint sizing')
    cpu=sorted(os.sched_getaffinity(0))[:32]
    c.need(len(cpu)==32,'8workers × 4 fixed CPUs')
    total=inv['totals_per_seed_all49_pass']['8']
    c.need((total['physical512_spans'],total['optimizer_updates'],total['Hann_undefined_target_presentations'])
           == (2846186,355800,78176),'Exact D27 B8 geometry and explicit Hann exclusions')
    codes=sorted((c.ROOT/'input').glob('pub_01_s03_ss07_personal_transformer_*.py'))
    c.need(len(codes)==10,'The actual reviewed10 source files')
    sources=codes+[c.ROOT/'PLAN_V01.md',c.D27/'report01/PEOPLE.csv',c.D27/'report01/FIT_COSTS.json']
    evidence=[c.ROOT/'ENGINEERING_PROTOCOL_V01.json',c.ROOT/'engineering/COMPLETED.json',
              c.ROOT/'engineering/EXIT.json',c.ROOT/'engineering/PHYSICAL_BATCH_INDEPENDENT_CHECK.json',
              c.ROOT/'engineering/CHECKPOINT_SIZING.json']
    inherited={}
    for seed in c.SEEDS:
        stages={}
        for label,folder in [('pretrain',c.P/f'baseline/pretrain_seed{seed}'),
                             ('head',c.P/f'baseline/head_seed{seed}'),
                             ('global_FT',c.P/f'finetune/native_P_seed{seed}')]:
            f=folder/'completed.json'
            stages[label]=dict(path=str(f),sha256=c.sha(f),actual=c.read(f))
        inherited[str(seed)]=stages
    nominal_unique=sum(((r['common_samples']-512)//6)*6+512
                       for rows in inv['personal_train'].values() for r in rows)
    valid_unique=sum(min(((r['common_samples']-512)//6)*6+512,
                        (c.native_count(r)-1)*96+191)-1
                     for rows in inv['personal_train'].values() for r in rows)
    val_input=val_batches=0
    for r in inv['phases']['val']:
        for start in range((r['offset']//64)*64,r['offset']+c.native_count(r),64):
            val_batches+=1
            val_input+=min(64,30500-start)
    p=dict(frozen=True,task='PUB-01-S03_SS07',round='D29',patient_data='FORBIDDEN',
        scientific_status='REPEATED_SOURCE_TRAIN_VAL_DEVELOPMENT_ONLY',created_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        inputs_sha256=c.sha(c.ROOT/'INPUTS.json'),sources={str(f):c.sha(f) for f in sources},
        engineering={str(f):c.sha(f) for f in evidence},
        seeds=list(c.SEEDS),subjects=inv['subjects'],formal_fits=147,
        settings=dict(frame=512,hop=6,batch=8,epochs=21,patience=5,lr=1e-5,weight_decay=.01),
        native_settings=dict(frame=192,hop=96,conv_dropout=.2,attention_dropout=.5,
                             Ccap_fixed=True,Ccap_lambda=.01,history_inputs=0,prefix_fallback_start_lt=384),
        supervision=dict(MSE_weight=.8,negative_Pearson_weight=.2,Pearson_denominator_min=1e-5,
                         invalid_original_Hann_points_masked=True,share_dropout_per_unique_native_window_in_optimizer_batch=True),
        scheduler=dict(name='Audited D27 author CyclicLRWithRestarts',restart_period=10,t_mult=1.2,min_lr=1e-7,
                       step_order='scheduler.step at epoch start, optimizer.step then scheduler.batch_step'),
        selection=dict(own_person_VAL_only=True,epoch_minus1_eligible=True,strictly_higher_person_macro_block_r=True,
                       original_VAL_people=49,blocks_per_seed=752,no_new_lambda_selection=True),
        incumbent_block_absolute_tolerance=1e-4,
        budget_per_seed_all49_pass=total,
        maximum_training={k:v*63 for k,v in total.items() if k in
                           ('physical512_spans','optimizer_updates','nominal_target_points','valid_target_points',
                            'Hann_undefined_target_presentations','native192_windows','native192_input_sample_times')},
        unique_training_target_sample_times=nominal_unique,unique_valid_training_target_sample_times=valid_unique,
        validation_per_seed_all49_pass=dict(native192_windows_including_padding=val_input,
                                           retained_native192_windows=30500,forward_batches=val_batches),
        maximum_validation_native192_windows=val_input*3*22,maximum_validation_forward_batches=val_batches*3*22,
        resources=dict(maximum_workers=8,maximum_workers_per_GPU=4,stages=[2,4,8],
                       progress_before_expansion=100,CPU_threads_per_worker=4,CPU_affinity_pool=cpu,
                       worker_RSS_GiB=16,worker_CUDA_reserved_GiB=8,minimum_free_GPU_MiB=8192,
                       root_cap_GiB=10,SATA_reserve_GiB=64),
        checkpoint_sizing=sizing,
        checkpoint_every_optimizer_updates=2048,automatic_retry=False,resume_implemented_or_validated=False,
        inherited_training=inherited,inherited_Ccap_training_metadata=str(c.D8/'COMPLETED.json'),
        primary_comparison='personal Transformer minus frozen personal Sea-Wave',
        secondary_comparison='personal Transformer minus original same-seed shared FT+Ccap',
        old_test_external_reads=0,new_data_downloads=0,no_PR_merge=True,no_server_Git=True,
        scientific_goal_achieved=False)
    c.publish(c.ROOT/'PROTOCOL_V01.json',p)
    print(dict(protocol_sha256=c.sha(c.ROOT/'PROTOCOL_V01.json'),maximum_training=p['maximum_training'],
               validation=p['validation_per_seed_all49_pass'],unique_target_samples=nominal_unique,
               unique_valid_target_samples=valid_unique),flush=True)


if __name__=='__main__':
    main()
