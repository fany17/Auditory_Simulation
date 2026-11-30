"""D29 descriptive saved-scalar diagnostics only; no signals, weights or NN."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')
OUT=ROOT/'diagnostics_v01'


def read(p):return json.loads(Path(p).read_text())
def csvread(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mean(v):return float(np.mean(v))


def main():
    started=time.monotonic();cpu=time.process_time();OUT.mkdir(exist_ok=False)
    audit=read(ROOT/'saved_audit_v01/SAVED_EVIDENCE_AUDIT.json');assert audit['passed']
    inv=read(ROOT/'INPUTS.json');subjects=inv['subjects'];seeds=inv['seeds']
    cases=csvread(ROOT/'saved_audit_v01/CASES.csv')
    valmap={r['subject']:r for r in inv['phases']['val']}
    trainfamilies={r['source_family'] for r in inv['phases']['train']}
    people={}
    for row in csvread(ROOT/'report01/PEOPLE.csv'):
        people[int(row['seed']),row['subject'],row['role']]={k:float(row[k]) for k in ('r','MSE')}
    histories={}
    detail=[]
    for item in cases:
        seed=int(item['seed']);subject=item['subject'];folder=ROOT/f'fits/seed{seed}/{subject}'
        history=[read(p) for p in sorted(folder.glob('EPOCH_[0-9][0-9][0-9].json'))]
        initial=read(folder/'EPOCH_MINUS1.json');histories[seed,subject]=(initial,history)
        t=people[seed,subject,'Transformer_personal'];s=people[seed,subject,'Transformer_shared'];w=people[seed,subject,'SeaWave_personal']
        story=valmap[subject]['story'];best=int(item['selected_epoch']);updates=int(item['updates']);prefix=int(item['selected_prefix_updates'])
        detail.append(dict(seed=seed,subject=subject,story=story,source_family=valmap[subject]['source_family'],
            family_seen_in_TRAIN=valmap[subject]['source_family'] in trainfamilies,
            complete_epochs=len(history),selected_epoch=best,actual_updates=updates,
            selected_prefix_updates=prefix,updates_after_selected=updates-prefix,
            shared_r=s['r'],first_epoch_r=history[0]['r'],selected_r=t['r'],last_r=history[-1]['r'],SeaWave_personal_r=w['r'],
            selected_minus_shared_r=t['r']-s['r'],last_minus_shared_r=history[-1]['r']-s['r'],
            selected_minus_last_r=t['r']-history[-1]['r'],Transformer_minus_SeaWave_r=t['r']-w['r'],
            selected_MSE=t['MSE'],shared_MSE=s['MSE'],last_MSE=history[-1]['MSE'],SeaWave_personal_MSE=w['MSE'],
            selected_minus_shared_MSE=t['MSE']-s['MSE'],Transformer_minus_SeaWave_MSE=t['MSE']-w['MSE'],
            first_train_objective=history[0]['train_objective'],last_train_objective=history[-1]['train_objective'],
            train_objective_change=history[-1]['train_objective']-history[0]['train_objective']))
    csvwrite(OUT/'CASE_DIAGNOSTICS.csv',detail)
    stories=sorted({v['story'] for v in valmap.values()})
    storyrows=[]
    for story in stories:
        for seed in seeds:
            chosen=[r for r in detail if r['story']==story and r['seed']==seed]
            storyrows.append(dict(story=story,seed=seed,people=len(chosen),
                shared_r=mean([r['shared_r'] for r in chosen]),Transformer_personal_r=mean([r['selected_r'] for r in chosen]),
                SeaWave_personal_r=mean([r['SeaWave_personal_r'] for r in chosen]),
                Transformer_minus_SeaWave_r=mean([r['Transformer_minus_SeaWave_r'] for r in chosen]),
                Transformer_minus_SeaWave_MSE=mean([r['Transformer_minus_SeaWave_MSE'] for r in chosen]),
                personal_minus_shared_r=mean([r['selected_minus_shared_r'] for r in chosen]),
                personal_minus_shared_MSE=mean([r['selected_minus_shared_MSE'] for r in chosen])))
    csvwrite(OUT/'STORY_BY_SEED.csv',storyrows)
    trajectory=[];maxepoch=max(len(h) for _,h in histories.values())-1
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex='col',gridspec_kw={'height_ratios':[3,1]})
    for column,seed in enumerate(seeds):
        current=[];selected=[];active=[]
        for epoch in range(-1,maxepoch+1):
            rs=[];bests=[];count=0
            for subject in subjects:
                ini,history=histories[seed,subject]
                if epoch<0:now=ini['r'];best=ini['r']
                else:
                    now=history[min(epoch,len(history)-1)]['r']
                    best=max([ini['r']]+[v['r'] for v in history[:epoch+1]])
                    count+=int(epoch<len(history))
                rs.append(now);bests.append(best)
            trajectory.append(dict(seed=seed,epoch=epoch,fixed_people=49,actual_training_cases=count,
                                   current_last_observation_carried_forward_r=mean(rs),best_to_date_r=mean(bests)))
            current.append(mean(rs));selected.append(mean(bests));active.append(count)
        x=np.arange(-1,maxepoch+1);sw=mean([people[seed,s,'SeaWave_personal']['r'] for s in subjects])
        ax=axes[0,column];ax.plot(x,selected,color='#2474a8',label='Best so far (selection)')
        ax.plot(x,current,'--',color='#777777',label='Current / last held after stop')
        ax.axhline(sw,color='#be5f3a',lw=1,label='Frozen personal Sea-Wave')
        ax.set_title(f'Seed {seed}, fixed49 people');ax.set_ylabel('Person-macro VAL r');ax.legend(fontsize=7)
        axes[1,column].bar(x[1:],active[1:],color='#aaaaaa',width=.8)
        axes[1,column].set_ylabel('Actually training');axes[1,column].set_xlabel('Epoch (−1 is shared incumbent)')
        axes[1,column].set_yticks([0,25,49]);axes[1,column].set_ylim(0,51)
    fig.suptitle('Saved validation trajectories; no extra epochs: last observation carried forward after actual stop',fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'04_ADAPTATION_TRAJECTORIES.png',dpi=180);plt.close(fig)
    csvwrite(OUT/'FIXED_COHORT_TRAJECTORIES.csv',trajectory)
    fig,axes=plt.subplots(1,3,figsize=(14,4.2));colors=plt.get_cmap('tab10')
    for j,seed in enumerate(seeds):
        rows=[next(v for v in storyrows if v['story']==story and v['seed']==seed) for story in stories]
        axes[0].scatter(np.arange(len(stories))+(j-1)*.16,[r['Transformer_minus_SeaWave_r'] for r in rows],label=str(seed),s=34)
        axes[1].scatter(np.arange(len(stories))+(j-1)*.16,[r['Transformer_minus_SeaWave_MSE'] for r in rows],label=str(seed),s=34)
    for ax in axes[:2]:
        ax.axhline(0,color='black',lw=.7);ax.set_xticks(range(len(stories)),[s.replace('audiobook_','') for s in stories]);ax.set_xlabel('VAL story');ax.legend(fontsize=8)
    axes[0].set_ylabel('Personal Transformer minus Sea-Wave r');axes[1].set_ylabel('Personal Transformer minus Sea-Wave MSE')
    personrows=[]
    for i,story in enumerate(stories):
        members=[s for s in subjects if valmap[s]['story']==story];xr=[];ym=[]
        for subject in members:
            chosen=[r for r in detail if r['subject']==subject]
            a=mean([r['Transformer_minus_SeaWave_r'] for r in chosen]);b=mean([r['Transformer_minus_SeaWave_MSE'] for r in chosen]);xr.append(a);ym.append(b)
            personrows.append(dict(subject=subject,story=story,mean3seed_Transformer_minus_SeaWave_r=a,
                                   mean3seed_Transformer_minus_SeaWave_MSE=b))
        axes[2].scatter(xr,ym,color=colors(i),label=f"{story.replace('audiobook_','')} (n={len(members)})",s=23,alpha=.8)
    axes[2].axhline(0,color='black',lw=.7);axes[2].axvline(0,color='black',lw=.7)
    axes[2].set_xlabel('Person mean3seed delta r');axes[2].set_ylabel('Person mean3seed delta MSE');axes[2].legend(fontsize=7)
    fig.suptitle('Descriptive heterogeneity only: one VAL story per person; no causal attribution',fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'05_STORY_PERSON_HETEROGENEITY.png',dpi=180);plt.close(fig)
    csvwrite(OUT/'PERSON_MEAN3SEED.csv',personrows)
    seed_summary=[]
    for seed in seeds:
        rows=[r for r in detail if r['seed']==seed]
        seed_summary.append(dict(seed=seed,
            r_improved_vs_shared=sum(r['selected_minus_shared_r']>1e-12 for r in rows),
            fallback=sum(r['selected_epoch']==-1 for r in rows),
            r_better_than_SeaWave=sum(r['Transformer_minus_SeaWave_r']>0 for r in rows),
            MSE_lower_than_shared=sum(r['selected_minus_shared_MSE']<0 for r in rows),
            MSE_lower_than_SeaWave=sum(r['Transformer_minus_SeaWave_MSE']<0 for r in rows),
            mean_last_r=mean([r['last_r'] for r in rows]),mean_selected_minus_last_r=mean([r['selected_minus_last_r'] for r in rows]),
            mean_first_epoch_r=mean([r['first_epoch_r'] for r in rows]),
            mean_train_objective_change=mean([r['train_objective_change'] for r in rows])))
    csvwrite(OUT/'SEED_DIAGNOSTICS.csv',seed_summary)
    group_summary=[]
    for seen in (True,False):
        rows=[r for r in detail if r['family_seen_in_TRAIN']==seen]
        group_summary.append(dict(source_family_seen_in_TRAIN=seen,unique_people=len({r['subject'] for r in rows}),cases=len(rows),
            personal_minus_shared_r=mean([r['selected_minus_shared_r'] for r in rows]),
            Transformer_minus_SeaWave_r=mean([r['Transformer_minus_SeaWave_r'] for r in rows]),
            Transformer_minus_SeaWave_MSE=mean([r['Transformer_minus_SeaWave_MSE'] for r in rows])))
    start=read(ROOT/'LAUNCH.json')['time'];end=read(ROOT/'QUEUE_STATUS.json')['time']
    cn=timezone(timedelta(hours=8))
    result=dict(descriptive_only=True,new_NN_windows=0,new_weight_or_signal_reads=0,new_fits=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_audit_sha256=hashlib.sha256((ROOT/'saved_audit_v01/SAVED_EVIDENCE_AUDIT.json').read_bytes()).hexdigest(),
        selected_epoch_histogram=dict(Counter(str(r['selected_epoch']) for r in detail)),
        complete_epoch_range=[min(r['complete_epochs'] for r in detail),max(r['complete_epochs'] for r in detail)],
        mean_selected_epoch=mean([r['selected_epoch'] for r in detail]),median_selected_epoch=float(np.median([r['selected_epoch'] for r in detail])),
        actual_updates=sum(r['actual_updates'] for r in detail),selected_prefix_updates=sum(r['selected_prefix_updates'] for r in detail),
        updates_after_selected=sum(r['updates_after_selected'] for r in detail),
        fraction_updates_after_selected=sum(r['updates_after_selected'] for r in detail)/sum(r['actual_updates'] for r in detail),
        train_objective_decreased_cases=sum(r['train_objective_change']<0 for r in detail),
        last_r_lower_than_shared_cases=sum(r['last_minus_shared_r']<0 for r in detail),
        mean_selected_minus_last_r=mean([r['selected_minus_last_r'] for r in detail]),
        seed_summary=seed_summary,source_family_groups=group_summary,
        story_counts={story:sum(v['story']==story for v in valmap.values()) for story in stories},
        story_mean3seed=[dict(story=s,people=next(v['people'] for v in storyrows if v['story']==s),
                           delta_r=mean([v['Transformer_minus_SeaWave_r'] for v in storyrows if v['story']==s]),
                           delta_MSE=mean([v['Transformer_minus_SeaWave_MSE'] for v in storyrows if v['story']==s])) for s in stories],
        person_mean3seed_better_r=sum(r['mean3seed_Transformer_minus_SeaWave_r']>0 for r in personrows),
        person_mean3seed_lower_MSE=sum(r['mean3seed_Transformer_minus_SeaWave_MSE']<0 for r in personrows),
        first_formal_launch_China=datetime.fromtimestamp(start,cn).isoformat(),
        all147_training_status_China=datetime.fromtimestamp(end,cn).isoformat(),
        training_calendar_wall_seconds=end-start,
        fixed_cohort_display_rule='Carry forward last observation only for display after actual stop; no virtual training or scoring.',
        limitations=['Personal own-VAL best-minus-current is affected by selection itself, not an independent overfitting test.',
                     'Story and person are confounded here; five stories and shared recordings do not provide independent replication.',
                     'Scalar r/MSE heterogeneity does not prove complementary errors or useful ensembling.'],
        CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started)
    with (OUT/'DIAGNOSTICS.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
