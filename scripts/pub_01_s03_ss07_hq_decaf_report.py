"""D34 final scalar-only analysis; refuses before all9 actual worker EXIT0.

No PT/NPY/NPZ or signal/cache arrays are opened. No NN, optimizer or new fit.
"""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')
OLD=ROOT.parent/'s03_source_held_reliability_20261130'
SEEDS=[1024,2026,31415]
METHODS=['HQ','DECAF_EEG','DECAF_FULL','FULL_PRIOR0','FULL_REVERSE','C','D33_K']
COLORS=['#4477AA','#228833','#CC6677','#AA3377','#EEAA33','#777777','#332288']
LABELS=['HQ','DECAF EEG','DECAF full','Full current only','Full reversed past','Frozen C','D33 held K']


def read(path):return json.loads(Path(path).read_text())
def table(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def csv_write(path,rows):
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
def save(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def run():
    started=time.monotonic();summary=read(ROOT/'COMPLETED.json');exit_info=read(ROOT/'SUPERVISOR_EXIT.json')
    if not summary.get('passed') or summary['neural_fits']!=9 or not exit_info.get('all_true_Popen_wait'):
        raise RuntimeError('Complete formal matrix required; no intermediate performance analysis')
    jobs=summary['jobs']
    for job in jobs:
        ex=read(ROOT/'fits'/(job['role']+'_seed'+str(job['seed']))/'EXIT.json')
        if ex['exit_code']!=0 or not ex['true_Popen_wait']:raise RuntimeError('All9 true worker exits required')
    out=ROOT/'report_v01';out.mkdir(exist_ok=False);rules=[];people=[];histories={};costs=[]
    for job in jobs:
        role,seed=job['role'],job['seed'];folder=ROOT/'fits'/(role+'_seed'+str(seed));histories[(role,seed)]=read(folder/'HISTORY.json')
        for mode,metrics in job['rules'].items():
            method=role if mode=='original' else ('FULL_PRIOR0' if mode=='prior0' else 'FULL_REVERSE')
            rules.append(dict(method=method,seed=seed,r=metrics['r'],MSE=metrics['MSE'],
                no_warmup_r=metrics['no_warmup_r'],native_r=metrics['native_person_macro_r']))
            for row in table(folder/(mode+'_PEOPLE.csv')):
                people.append(dict(method=method,seed=seed,subject=row['subject'],story=row['story'],r=float(row['r']),MSE=float(row['MSE'])))
        costs.append(dict(role=role,seed=seed,epochs=job['epochs'],selected_epoch=job['selected_epoch'],updates=job['updates'],
            worker_wall_seconds=job['wall_seconds'],worker_CPU_seconds=job['CPU_seconds'],
            post_EEG_calls=job['prediction_counts']['EEG_calls'],post_EEG_windows=job['prediction_counts']['EEG_windows'],
            post_forecaster_calls=job['prediction_counts']['forecaster_calls'],post_forecaster_windows=job['prediction_counts']['forecaster_windows'],
            RSS=job['peak_RSS'],GPU_allocated=job['CUDA_peak_allocated'],GPU_reserved=job['CUDA_peak_reserved']))
    old_people=table(OLD/'PEOPLE.csv')
    for method,source,arm in [('C','FIXED','C'),('D33_K','HELD','K')]:
        for seed in SEEDS:
            rows=[r for r in old_people if r['deployment']=='FULL' and r['source']==source and r['arm']==arm and int(r['seed'])==seed]
            if len(rows)!=49:raise RuntimeError('Frozen baseline row identity')
            rules.append(dict(method=method,seed=seed,r=float(np.mean([float(r['r']) for r in rows])),
                MSE=float(np.mean([float(r['MSE']) for r in rows])),no_warmup_r='',native_r=''))
            people.extend(dict(method=method,seed=seed,subject=r['subject'],story=r['story'],r=float(r['r']),MSE=float(r['MSE'])) for r in rows)
    if len(rules)!=21 or len(people)!=1029:raise RuntimeError('Complete method/seed/person matrix')
    csv_write(out/'RULES.csv',rules);csv_write(out/'PEOPLE.csv',people);csv_write(out/'COSTS.csv',costs)
    means=[]
    for method in METHODS:
        rows=[r for r in rules if r['method']==method]
        means.append(dict(method=method,r=float(np.mean([r['r'] for r in rows])),MSE=float(np.mean([r['MSE'] for r in rows]))))
    csv_write(out/'METHOD_MEANS.csv',means)
    pairs=[('DECAF_FULL','DECAF_EEG'),('DECAF_FULL','FULL_PRIOR0'),('DECAF_FULL','FULL_REVERSE'),('HQ','C'),('DECAF_FULL','C'),('DECAF_FULL','D33_K')]
    delta_rows=[];person_deltas=[];story_deltas=[];leave_out=[]
    for left,right in pairs:
        for seed in SEEDS:
            a={r['subject']:r for r in people if r['method']==left and r['seed']==seed}
            b={r['subject']:r for r in people if r['method']==right and r['seed']==seed}
            if a.keys()!=b.keys() or len(a)!=49:raise RuntimeError('Paired people')
            for subject in a:
                if a[subject]['story']!=b[subject]['story']:raise RuntimeError('Paired story identity')
                person_deltas.append(dict(left=left,right=right,seed=seed,subject=subject,story=a[subject]['story'],
                    delta_r=a[subject]['r']-b[subject]['r'],delta_MSE=a[subject]['MSE']-b[subject]['MSE']))
            rows=[r for r in person_deltas if r['left']==left and r['right']==right and r['seed']==seed]
            delta_rows.append(dict(left=left,right=right,seed=seed,delta_r=float(np.mean([r['delta_r'] for r in rows])),
                delta_MSE=float(np.mean([r['delta_MSE'] for r in rows]))))
        rows=[r for r in person_deltas if r['left']==left and r['right']==right]
        for story in sorted({r['story'] for r in rows}):
            group=[r for r in rows if r['story']==story];other=[r for r in rows if r['story']!=story]
            story_deltas.append(dict(left=left,right=right,story=story,people=len(group)//3,
                delta_r=float(np.mean([r['delta_r'] for r in group])),delta_MSE=float(np.mean([r['delta_MSE'] for r in group]))))
            leave_out.append(dict(left=left,right=right,removed_story=story,remaining_people=len(other)//3,
                delta_r=float(np.mean([r['delta_r'] for r in other])),delta_MSE=float(np.mean([r['delta_MSE'] for r in other]))))
    csv_write(out/'PAIR_DELTAS.csv',delta_rows);csv_write(out/'PERSON_DELTAS.csv',person_deltas)
    csv_write(out/'STORY_DELTAS.csv',story_deltas);csv_write(out/'LEAVE_ONE_STORY_OUT.csv',leave_out)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    def finish(fig,name):fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig)
    x=np.arange(len(METHODS));fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,metric in zip(axes,['r','MSE']):
        ax.bar(x,[r[metric] for r in means],color=COLORS,alpha=.75)
        for j,method in enumerate(METHODS):
            vals=[r[metric] for r in rules if r['method']==method];ax.scatter(j+np.linspace(-.12,.12,3),vals,s=22,c='black',zorder=3)
        ax.set_xticks(x,LABELS,rotation=35,ha='right');ax.set_ylabel('49-person macro '+metric);ax.set_title('Selected checkpoints; all3 seeds shown')
    finish(fig,'01_MAIN_PERFORMANCE')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,key in zip(axes,['delta_r','delta_MSE']):
        for j,(left,right) in enumerate(pairs):
            vals=[r[key] for r in delta_rows if r['left']==left and r['right']==right]
            ax.bar(j,np.mean(vals),color='#4477AA',alpha=.65);ax.scatter(j+np.linspace(-.12,.12,3),vals,c='black',s=25,zorder=3)
        ax.axhline(0,c='gray',lw=1);ax.set_ylabel(key);ax.set_xticks(range(len(pairs)),[a+'\nminus '+b for a,b in pairs],rotation=25,ha='right')
    finish(fig,'02_PAIRED_SEED_CONTRASTS')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8));base=next(r['r'] for r in means if r['method']=='C')
    for ax,role,color in zip(axes,['HQ','DECAF_EEG','DECAF_FULL'],COLORS):
        for seed in SEEDS:
            h=[r for r in histories[(role,seed)] if 'VAL' in r];ax.plot([r['epoch'] for r in h],[r['VAL']['r'] for r in h],lw=1,alpha=.8,label=str(seed))
        ax.axhline(base,c='gray',ls='--',lw=1,label='Frozen C');ax.set_title(role);ax.set_xlabel('Completed epoch');ax.set_ylabel('Deployment VAL r');ax.legend(fontsize=7)
    finish(fig,'03_VALIDATION_SELECTION')
    stories=sorted({r['story'] for r in story_deltas});matrix=np.array([[next(r['delta_r'] for r in story_deltas if r['left']==a and r['right']==b and r['story']==s) for a,b in pairs] for s in stories])
    fig,ax=plt.subplots(figsize=(10,4));limit=max(float(np.abs(matrix).max()),1e-9)
    im=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto');ax.set_yticks(range(5),stories)
    ax.set_xticks(range(len(pairs)),[a+'\nminus '+b for a,b in pairs],rotation=25,ha='right');fig.colorbar(im,ax=ax,label='Person-weighted story delta r;3seed mean')
    for i in range(5):
        for j in range(len(pairs)):ax.text(j,i,f'{matrix[i,j]:+.4f}',ha='center',va='center',fontsize=8)
    finish(fig,'04_STORY_HETEROGENEITY')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for j,role in enumerate(['HQ','DECAF_EEG','DECAF_FULL']):
        rows=[r for r in rules if r['method']==role]
        for k,key in enumerate(['r','no_warmup_r','native_r']):axes[0].scatter([j+(k-1)*.16]*3,[r[key] for r in rows],label=key if j==0 else None,s=25)
    axes[0].set_xticks(range(3),['HQ','DECAF EEG','DECAF full']);axes[0].set_ylabel('Correlation (different aggregation for native)');axes[0].legend(fontsize=8)
    a={r['subject']:np.mean([q['r'] for q in people if q['method']=='DECAF_EEG' and q['subject']==r['subject']]) for r in people if r['method']=='DECAF_EEG'}
    b={r['subject']:np.mean([q['r'] for q in people if q['method']=='DECAF_FULL' and q['subject']==r['subject']]) for r in people if r['method']=='DECAF_FULL'}
    axes[1].scatter(list(a.values()),[b[s] for s in a],s=22,alpha=.8);lo=min(min(a.values()),min(b.values()));hi=max(max(a.values()),max(b.values()))
    axes[1].plot([lo,hi],[lo,hi],c='gray',ls='--');axes[1].set_xlabel('Matched EEG r, mean3seed');axes[1].set_ylabel('Full DECAF r, mean3seed')
    finish(fig,'05_SUPPORT_AND_PEOPLE')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,key,title in zip(axes,['worker_wall_seconds','updates','post_EEG_calls'],['Fit body worker hours','Formal optimizer updates','Extra EEG inference calls']):
        values=[sum(r[key] for r in costs if r['role']==role)/(3600 if key=='worker_wall_seconds' else 1) for role in ['HQ','DECAF_EEG','DECAF_FULL']]
        ax.bar(range(3),values,color=COLORS[:3]);ax.set_xticks(range(3),['HQ','EEG','Full']);ax.set_title(title)
    finish(fig,'06_ACTUAL_COSTS')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,role in zip(axes,['HQ','DECAF_EEG','DECAF_FULL']):
        for seed in SEEDS:
            h=histories[(role,seed)];ax.plot([r['epoch'] for r in h],[r['TRAIN_loss_mean_batches'] for r in h],label=str(seed),lw=1)
        ax.set_title(role);ax.set_xlabel('Epoch');ax.set_ylabel('TRAIN objective; role-specific scale');ax.legend(fontsize=7)
    finish(fig,'07_TRAINING_OBJECTIVES')
    final=dict(passed=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),method_means=means,
        seed_rules=21,people_rows=1029,paired_seed_rows=len(delta_rows),story_rows=len(story_deltas),
        figures=7,NN=0,optimizer_updates=0,PT_NPY_NPZ_reads=0,new_fits=0,
        elapsed_seconds=time.monotonic()-started,exploratory_repeated_development=True,
        inherited_C_and_D33K_source=str(OLD/'PEOPLE.csv'),
        limitations=['No independent test/SOTA inference','Three initialization seeds are not new stimuli','Only5 shared stories; leave-one-story sensitivity is descriptive','Native PCC aggregation differs from60sec blocks'])
    save(out/'COMPLETED.json',final);print(json.dumps(final))


if __name__=='__main__':run()
