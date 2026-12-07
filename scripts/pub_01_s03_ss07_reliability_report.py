"""D31 descriptive report from scalar evidence; zero NN/weight/signal reads."""
import csv
import hashlib
import json
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_reliability_fusion_20261130')
D30=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_fusion_diagnostic_20261130')
SEEDS=[1024,2026,31415]


def main():
    wall,cpu=time.monotonic(),time.process_time()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report01';out.mkdir()
    def load(path):
        with Path(path).open() as f:return list(csv.DictReader(f))
    def mean(rows,key):return float(np.mean([float(r[key]) for r in rows]))
    def save(name,rows):
        with (out/name).open('x',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    done=json.loads((ROOT/'COMPLETED.json').read_text());ex=json.loads((ROOT/'EXIT.json').read_text())
    assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait']
    rules=load(ROOT/'RULES.csv');people=load(ROOT/'PEOPLE.csv');alphas=load(ROOT/'VAL_ALPHA_DISTRIBUTIONS.csv')
    old_rules=load(D30/'RULES.csv');old_people=load(D30/'PEOPLE.csv')
    lookup={(int(r['seed']),r['arm']):r for r in rules}
    person={(int(r['seed']),r['arm'],r['subject']):r for r in people}
    for group in ['C','TT','WW']:
        for seed in SEEDS:
            row=next(r for r in old_rules if r['rule']==f'{group}_{seed}');lookup[seed,group]=row
            for r in old_people:
                if r['rule']==f'{group}_{seed}':person[seed,group,r['subject']]=r
    groups=[]
    for arm in ['C','TT','WW','K','I','H','H0','H_PERSONAL']:
        groups.append(dict(arm=arm,r=mean([lookup[s,arm] for s in SEEDS],'r'),MSE=mean([lookup[s,arm] for s in SEEDS],'MSE')))
    contrasts=[]
    for seed in SEEDS:
        for arm,reference in [('K','C'),('I','C'),('H','C'),('H','K'),('H','I'),('H','H0'),('H','H_PERSONAL')]:
            a,b=lookup[seed,arm],lookup[seed,reference]
            contrasts.append(dict(seed=seed,contrast=arm+'-'+reference,delta_r=float(a['r'])-float(b['r']),delta_MSE=float(a['MSE'])-float(b['MSE'])))
    subjects=sorted({r['subject'] for r in people});pcontrast=[]
    for subject in subjects:
        example=person[1024,'H',subject];row=dict(subject=subject,story=example['story'],source_family=example['source_family'])
        for arm,reference in [('K','C'),('I','C'),('H','C'),('H','K'),('H','I'),('H','H0'),('H','H_PERSONAL')]:
            for metric in ['r','MSE']:
                row[arm+'_minus_'+reference+'_'+metric]=float(np.mean([float(person[s,arm,subject][metric])-float(person[s,reference,subject][metric]) for s in SEEDS]))
        pcontrast.append(row)
    scontrast=[]
    for story in sorted({r['story'] for r in pcontrast}):
        rs=[r for r in pcontrast if r['story']==story]
        scontrast.append(dict(story=story,people=len(rs),**{k:mean(rs,k) for k in rs[0] if '_minus_' in k}))
    history=[]
    for seed in SEEDS:
        for arm in ['K','I','H']:
            rows=json.loads((ROOT/f'fits/seed{seed}/{arm}/HISTORY.json').read_text())
            for r in rows:history.append(dict(seed=seed,arm=arm,**r))
    alpha_macro=[]
    for seed in SEEDS:
        for arm in ['K','I','H','H0','H_PERSONAL']:
            rows=[r for r in alphas if int(r['seed'])==seed and r['arm']==arm]
            count=sum(int(r['points']) for r in rows)
            alpha_macro.append(dict(seed=seed,arm=arm,valid_points=count,mean_person_alpha=mean(rows,'mean'),
                mean_point_alpha=sum(float(r['mean'])*int(r['points']) for r in rows)/count,
                minimum=min(float(r['minimum']) for r in rows),maximum=max(float(r['maximum']) for r in rows)))
    save('GROUP_MEANS.csv',groups);save('CONTRASTS.csv',contrasts);save('PERSON_CONTRASTS_MEAN3.csv',pcontrast)
    save('STORY_CONTRASTS_MEAN3.csv',scontrast);save('TRAIN_HISTORY.csv',history);save('ALPHA_MACRO.csv',alpha_macro)
    colors=dict(C='#777777',K='#4477AA',I='#228833',H='#CC6677',H0='#AA3377',H_PERSONAL='#CCBB44')
    arms=['C','K','I','H','H0','H_PERSONAL']
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,metric,title in zip(axs,['r','MSE'],['Person-macro Pearson r','Person-macro MSE']):
        for j,arm in enumerate(arms):
            vals=[float(lookup[s,arm][metric]) for s in SEEDS]
            ax.scatter(j+np.arange(3)*.1-.1,vals,s=30,color=colors[arm]);ax.hlines(np.mean(vals),j-.2,j+.2,color=colors[arm],lw=2.2)
        ax.set_xticks(range(6),['C 0.5','K static','I current','H past96','H zero','H TRAINmean'],rotation=15)
        ax.set_ylabel(title);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Fixed epoch4; all49 people; 3 frozen expert seeds; no VAL selection')
    fig.savefig(out/'01_FIXED_ENDPOINT_PERFORMANCE.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,5.3),layout='constrained');stories=sorted({r['story'] for r in pcontrast})
    for ax,reference in zip(axs,['C','I']):
        for j,story in enumerate(stories):
            rows=[r for r in pcontrast if r['story']==story]
            ax.scatter([r[f'H_minus_{reference}_r'] for r in rows],[r[f'H_minus_{reference}_MSE'] for r in rows],label=story,s=27,color=plt.get_cmap('tab10')(j))
        ax.axhline(0,color='0.5',lw=.8);ax.axvline(0,color='0.5',lw=.8)
        ax.set(xlabel=f'H - {reference}: Pearson r',ylabel=f'H - {reference}: MSE',title='Per-person mean of three expert seeds')
        ax.spines[['top','right']].set_visible(False)
    axs[1].legend(fontsize=8);fig.savefig(out/'02_PERSON_HETEROGENEITY.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    for ax,seed in zip(axs,SEEDS):
        for arm in ['K','I','H']:
            rows=[r for r in history if r['seed']==seed and r['arm']==arm]
            ax.plot([r['epoch'] for r in rows],[r['objective'] for r in rows],'-o',label=arm,color=colors[arm],markersize=3)
        ax.set(xlabel='Actual epoch',ylabel='Recorded training hybrid objective',title=f'Seed {seed}',xticks=range(5))
        ax.spines[['top','right']].set_visible(False)
    axs[2].legend();fig.suptitle('Window-count weighted batch losses along changing weights; no VAL curves')
    fig.savefig(out/'03_FIXED_TRAINING_TRAJECTORIES.png',dpi=180);plt.close(fig)
    amap={(int(r['seed']),r['arm'],r['subject']):r for r in alphas}
    fig,axs=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
    for ax,seed in zip(axs,SEEDS):
        x=[float(amap[seed,'I',s]['mean']) for s in subjects];y=[float(amap[seed,'H',s]['mean']) for s in subjects]
        ax.scatter(x,y,s=23,color=colors['H']);lo=min(x+y);hi=max(x+y)
        ax.plot([lo,hi],[lo,hi],':',color='0.5');ax.axhline(.5,color='0.7',lw=.7);ax.axvline(.5,color='0.7',lw=.7)
        ax.set(xlabel='I: per-person VAL mean alpha',ylabel='H: per-person VAL mean alpha',title=f'Seed {seed}')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Descriptive alpha only; no threshold or person selection')
    fig.savefig(out/'04_GATE_ALPHA_MEANS.png',dpi=180);plt.close(fig)
    summary=dict(groups=groups,contrasts=contrasts,story_contrasts=scontrast,alpha_macro=alpha_macro,
        history_contribution_gate=all(float(lookup[s,'H']['r'])>float(lookup[s,r]['r']) for s in SEEDS for r in ['C','K','I']),
        K_all3_above_C=all(float(lookup[s,'K']['r'])>float(lookup[s,'C']['r']) for s in SEEDS),
        I_all3_above_C=all(float(lookup[s,'I']['r'])>float(lookup[s,'C']['r']) for s in SEEDS),
        person_H_r_above_C=sum(r['H_minus_C_r']>0 for r in pcontrast),person_H_r_above_I=sum(r['H_minus_I_r']>0 for r in pcontrast),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),expert_NN_calls=0,new_fits=0,optimizer_updates=0,weight_or_signal_reads=0,
        elapsed_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary))


if __name__=='__main__':main()
