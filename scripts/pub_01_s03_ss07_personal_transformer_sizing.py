"""Actual Torch/Adam checkpoint serialization sizes; no neural forward."""
import io
import time

import torch

import pub_01_s03_ss07_personal_transformer_core as c
from pub_01_s03_ss07_personal_transformer_train import rng_state, scheduler_state


def main():
    started=time.monotonic()
    torch.set_num_threads(1)
    cp=torch.load(c.P/'finetune/native_P_seed1024/best_validation.pt',map_location='cpu',weights_only=True)
    weights=cp['model']
    need_count=sum(x.numel() for x in weights.values())
    c.need(need_count==3372617,'Only existing trainable network state, no Ccap buffers')
    parameters=[torch.nn.Parameter(v.clone()) for v in weights.values()]
    opt=torch.optim.AdamW(parameters,lr=1e-5,weight_decay=.01)
    for v in parameters:
        v.grad=torch.zeros_like(v)
    # This initializes actual Adam moment/step storage on temporary copies. It is
    # a zero-gradient tensor-sizing operation, never a model forward or a fit.
    opt.step()
    for v in parameters:
        v.grad=None
    model={k:v.detach().clone() for k,v in zip(weights,parameters)}
    author=c.module_at('d29_sizing_author_schedule',c.D27/'author/cyclic_scheduler.py')
    sched=author.CyclicLRWithRestarts(opt,batch_size=8,epoch_size=74305,
        restart_period=10,t_mult=1.2,policy='cosine',min_lr=1e-7)
    common=dict(model=model,optimizer=opt.state_dict(),RNG=rng_state(),scheduler=scheduler_state(sched),
                metadata_reserve='.'*(512*1024),seed=1024,subject='sub-001')
    def size(payload):
        stream=io.BytesIO()
        torch.save(payload,stream)
        actual=stream.tell()
        stream.seek(0)
        recovered=torch.load(stream,map_location='cpu',weights_only=True)
        c.need(recovered.keys()==payload.keys(),'Actual safe checkpoint decode')
        return actual
    active=size(dict(common,best_model={k:v.clone() for k,v in weights.items()},final_state_complete=False))
    final=size(dict(common,selected_external='SELECTED.pt',final_state_complete=True))
    selected=size(dict(model={k:v.clone() for k,v in weights.items()},seed=1024,subject='sub-001',epoch=20))
    per_case=max(active,final+selected)
    bound=147*per_case+8*per_case+256*1024**2
    cap=10*1024**3
    c.need(bound<cap,'147-case and8 concurrent atomic writers below10GiB')
    c.publish(c.ROOT/'engineering/CHECKPOINT_SIZING.json',dict(
        passed=True,source_sha256=c.sha(__file__),train_source_sha256=c.sha(__import__('pub_01_s03_ss07_personal_transformer_train').__file__),
        network_parameters=need_count,actual_Adam_initialized_parameters=len(opt.state),
        active_CURRENT_bytes=active,completed_CURRENT_bytes=final,SELECTED_bytes=selected,
        per_checkpoint_metadata_allowance_bytes=512*1024,matrix_cases=147,concurrent_atomic_writers=8,
        metadata_report_allowance_bytes=256*1024**2,conservative_peak_root_bytes=bound,
        formal_root_cap_bytes=cap,remaining_bound_slack_bytes=cap-bound,
        actual_checkpoint_safe_load_passed=True,Ccap_and_TRAIN_buffer_copies_in_checkpoint=False,
        actual_NN_forwards=0,actual_fits=0,temporary_zero_gradient_optimizer_initializations=1,
        all_temporary_parameters_discarded=True,wall_seconds=time.monotonic()-started,
        recovery_execution_not_tested=True))
    print(c.read(c.ROOT/'engineering/CHECKPOINT_SIZING.json'),flush=True)


if __name__=='__main__':
    main()
