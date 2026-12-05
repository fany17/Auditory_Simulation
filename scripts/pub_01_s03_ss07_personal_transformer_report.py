"""D29 scalar-only report after every authentic formal worker exit."""
from collections import defaultdict
import csv
import os
from pathlib import Path
import time

import numpy as np

import pub_01_s03_ss07_personal_transformer_core as c
from pub_01_s03_ss07_personal_transformer_train import verify


def csv_rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started=time.monotonic()
    verify()
    inv=c.read(c.ROOT/'INPUTS.json')
    c.inputs_unchanged(inv)
    trained=c.read(c.ROOT/'TRAINING_COMPLETED.json')
    c.need(trained['passed'] and trained['fit_count']==147,'All formal training completed')
    out=c.ROOT/'report01'
    out.mkdir(exist_ok=False)
    costs,epochs,people,blocks=[],[],[],[]
    shared={}
    for seed in c.SEEDS:
        source=c.read(inv['references'][str(seed)]['existing_shared_metrics'])['metrics']['segments']
        for subject in inv['subjects']:
            selected=[b for b in source if b['subject']==subject]
            shared[seed,subject]=dict(r=float(np.mean([b['r'] for b in selected])),
                                      MSE=float(np.mean([b['MSE'] for b in selected])))
            people.append(dict(seed=seed,subject=subject,role='Transformer_shared',blocks=len(selected),**shared[seed,subject]))
            folder=c.ROOT/f'fits/seed{seed}/{subject}'
            completed=c.read(folder/'COMPLETED.json')
            exit=c.read(c.ROOT/f'workers/{seed}_{subject}_EXIT.json')
            c.need(completed['passed'] and exit['returncode']==0 and exit['complete'] and exit['actual_Popen_wait'],
                   'Every fit has authentic successful exit')
            c.need(c.sha(folder/'SELECTED.pt')==completed['selected_checkpoint_sha256']
                   and c.sha(folder/'CURRENT.pt')==completed['final_CURRENT_sha256'],'Final actual checkpoint binding')
            result=c.read(folder/'SELECTED_VAL.json')
            c.need(len(result['blocks'])==len(selected),'Exact common VAL block count per person')
            people.append(dict(seed=seed,subject=subject,role='Transformer_personal',blocks=len(selected),
                               r=result['r'],MSE=result['MSE']))
            blocks.extend(dict(seed=seed,role='Transformer_personal',**b) for b in result['blocks'])
            for p in sorted(folder.glob('EPOCH_*.json')):
                row=c.read(p)
                epochs.append(dict(seed=seed,subject=subject,epoch=row['epoch'],r=row['r'],MSE=row['MSE'],
                                   updates=row['updates'],stale=row.get('stale',0),
                                   selected=row['epoch']==completed['selected_epoch']))
            a=completed['training'];v=completed['validation']
            costs.append(dict(seed=seed,subject=subject,epochs=completed['epochs'],updates=completed['updates'],
                selected_epoch=completed['selected_epoch'],selected_prefix_updates=completed['selected_prefix_updates'],
                physical512_spans=a['physical512_spans'],nominal_target_points=a['nominal_target_points'],
                valid_target_points=a['valid_target_points'],training_native192_windows=a['native192_windows'],
                training_native192_input_sample_times=a['native192_input_sample_times'],
                training_native_forward_batches=a['native_forward_batches'],
                validation_native192_windows=v['native192_windows'],validation_padding_windows=v['padding_native192_windows'],
                validation_forward_batches=v['native_forward_batches'],CPU_seconds=completed['CPU_seconds'],
                worker_elapsed_seconds=completed['elapsed_seconds'],supervisor_observed_worker_wall_seconds=exit['worker_wall_seconds_observed'],
                peak_CUDA_reserved=completed['peak_CUDA_reserved'],
                CURRENT_bytes=completed['checkpoint_bytes']['CURRENT.pt'],SELECTED_bytes=completed['checkpoint_bytes']['SELECTED.pt']))
    sw=csv_rows(c.D27/'report01/PEOPLE.csv')
    for row in sw:
        if row['stage']=='personal':
            people.append(dict(seed=int(row['seed']),subject=row['subject'],role='SeaWave_personal',
                               blocks=int(row['blocks']),r=float(row['r']),MSE=float(row['MSE'])))
    c.need(len(people)==441 and len(blocks)==2256 and len(costs)==147,'Complete output matrix')
    index={(p['seed'],p['subject'],p['role']):p for p in people}
    pairs=[]
    for seed in c.SEEDS:
        for subject in inv['subjects']:
            t=index[seed,subject,'Transformer_personal']
            for other in ('Transformer_shared','SeaWave_personal'):
                ref=index[seed,subject,other]
                pairs.append(dict(seed=seed,subject=subject,comparison='Transformer_personal-minus-'+other,
                                  delta_r=t['r']-ref['r'],delta_MSE=t['MSE']-ref['MSE']))
    roles=('Transformer_shared','Transformer_personal','SeaWave_personal')
    seed_scores=[dict(seed=seed,role=role,people=49,blocks=752,
                     r=float(np.mean([r['r'] for r in people if r['seed']==seed and r['role']==role])),
                     MSE=float(np.mean([r['MSE'] for r in people if r['seed']==seed and r['role']==role])))
                 for seed in c.SEEDS for role in roles]
    summary=dict(scientific_status='REPEATED_DEVELOPMENT_VAL_ONLY',task='PUB-01-S03_SS07',
                 protocol_sha256=c.sha(c.ROOT/'PROTOCOL_V01.json'),fits=147,seeds=list(c.SEEDS),
                 seed_scores=seed_scores,
                 role_means={role:{key:float(np.mean([r[key] for r in seed_scores if r['role']==role]))
                                   for key in ('r','MSE')} for role in roles},
                 totals={key:sum(r[key] for r in costs) for key in
                         ('epochs','updates','physical512_spans','nominal_target_points','valid_target_points',
                          'training_native192_windows','training_native192_input_sample_times','training_native_forward_batches',
                          'validation_native192_windows','validation_padding_windows','validation_forward_batches',
                          'CPU_seconds','worker_elapsed_seconds','supervisor_observed_worker_wall_seconds','CURRENT_bytes','SELECTED_bytes')},
                 selected_epoch_minus1_cases=sum(r['selected_epoch']==-1 for r in costs),
                 reported_validation_blocks=2256,inherited_shared_FT_and_Ccap_cost_not_zero=True,
                 inherited_training_source=str(c.P),inherited_D27_costs=str(c.D27/'report01/FIT_COSTS.json'),
                 new_engineering_cost=c.read(c.ROOT/'engineering/COMPLETED.json')['counts'],
                 formal_resource_pilot_updates_included=True,
                 independent_selected_weight_replay_performed=False,scientific_goal_achieved=False,
                 limitations=['Seen-person, repeatedly used development VAL; no independent test or external reopening.',
                              'Original Transformer192 global context/Hann max±190 vs SeaWave±124; no pure architecture attribution.',
                              'Hann undefined training endpoints masked; nominal512 targets and actual valid targets separately counted.',
                              'Original Transformer dropout and fixed global Ccap differ from SeaWave personal dropout.',
                              'Native windows share dropout within optimizer batch; repeated target presentations are not independent data.',
                              'Checkpoint material saved; no automatic retry or tested resume capability.'])
    for name,rows in [('PEOPLE.csv',people),('BLOCKS.csv',blocks),('PAIRS.csv',pairs),
                      ('SEED_SCORES.csv',seed_scores),('FIT_COSTS.csv',costs),('EPOCHS.csv',epochs)]:
        write_csv(out/name,rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#777777','#2679b5','#c15c3d']
    fig,ax=plt.subplots(figsize=(7,4))
    for i,role in enumerate(roles):
        values=[r['r'] for r in seed_scores if r['role']==role]
        ax.bar(i,np.mean(values),color=colors[i],alpha=.75)
        ax.scatter(i+np.linspace(-.12,.12,3),values,color='black',s=25,zorder=3)
    ax.set_xticks(range(3),['Shared Transformer','Personal Transformer','Personal Sea-Wave'])
    ax.set_ylabel('Person-macro Pearson r');ax.set_title('Repeated development VAL, three fixed seeds')
    fig.tight_layout();fig.savefig(out/'01_MATCHED_PERSONAL_REFERENCE.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,other in zip(axes,('Transformer_shared','SeaWave_personal')):
        for i,seed in enumerate(c.SEEDS):
            v=[r['delta_r'] for r in pairs if r['seed']==seed and r['comparison'].endswith(other)]
            ax.scatter(np.arange(49),v,s=13,alpha=.6,label=str(seed))
        ax.axhline(0,color='black',lw=.8);ax.set_xlabel('Frozen person order');ax.set_ylabel('Personal Transformer delta r')
        ax.set_title('Relative to '+other.replace('_',' '));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'02_PERSONAL_PAIRED_DIFFERENCES.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,key,title in zip(axes,('epochs','selected_epoch'),('Actual complete epochs','Selected epoch (−1 is shared fallback)')):
        values=np.array([[next(r[key] for r in costs if r['seed']==seed and r['subject']==s) for s in inv['subjects']] for seed in c.SEEDS])
        image=ax.imshow(values,aspect='auto');ax.set_yticks(range(3),c.SEEDS);ax.set_xlabel('Frozen person order');ax.set_title(title);fig.colorbar(image,ax=ax)
    fig.tight_layout();fig.savefig(out/'03_PERSONAL_TRAINING_SELECTION.png',dpi=180);plt.close(fig)
    summary['report_scalar_render_wall_seconds']=time.monotonic()-started
    c.publish(out/'SUMMARY.json',summary)


if __name__=='__main__':
    main()
