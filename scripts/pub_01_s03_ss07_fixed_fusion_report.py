"""D30 descriptive tables/figures from frozen scalar outputs only, on 2203."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

ROOT = Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_fusion_diagnostic_20261130')
OUT = ROOT/'report01'
SEEDS = [1024, 2026, 31415]


def main():
    wall, cpu = time.monotonic(), time.process_time()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def load(name):
        with (ROOT/name).open() as f: return list(csv.DictReader(f))
    def mean(rows, key): return float(np.mean([float(r[key]) for r in rows]))
    def save(name, rows):
        with (OUT/name).open('x', newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    done=json.loads((ROOT/'COMPLETED.json').read_text())
    exit_receipt=json.loads((ROOT/'EXIT.json').read_text())
    assert done['passed'] and exit_receipt['exit_code']==0 and exit_receipt['true_Popen_wait']
    OUT.mkdir()
    scores=load('RULES.csv');people=load('PEOPLE.csv');blocks=load('MIXED_BLOCKS.csv')
    lookup={r['rule']:r for r in scores};pmap={(r['rule'],r['subject']):r for r in people}
    subjects=sorted({r['subject'] for r in people})
    contrasts=[]
    for seed in SEEDS:
        a=lookup[f'C_{seed}']
        for other in [f'TT_{seed}',f'WW_{seed}',f'W{seed}',f'T{seed}']:
            b=lookup[other]
            differences=[float(pmap[f'C_{seed}',s]['r'])-float(pmap[other,s]['r']) for s in subjects]
            contrasts.append(dict(seed=seed,contrast='C-'+other,delta_r=float(a['r'])-float(b['r']),
                    delta_MSE=float(a['MSE'])-float(b['MSE']),r_positive_people=sum(x>0 for x in differences),people=49))
    mean_people=[]
    for subject in subjects:
        example=pmap['C_1024',subject]
        row=dict(subject=subject,story=example['story'],source_family=example['source_family'])
        for other in ['TT','WW','W','T']:
            for key in ['r','MSE']:
                row[f'C_minus_{other}_{key}']=float(np.mean([
                    float(pmap[f'C_{seed}',subject][key])-float(pmap[f'{other}_{seed}' if other in ['TT','WW'] else f'{other}{seed}',subject][key]) for seed in SEEDS]))
        mean_people.append(row)
    residual=[]
    for rule in [f'{g}_{s}' for g in ['C','TT','WW'] for s in SEEDS]:
        person=[]
        for subject in subjects:
            bs=[r for r in blocks if r['rule']==rule and r['subject']==subject]
            person.append({key:mean(bs,key) for key in ['MSE_a','MSE_b','MSE','residual_cross_moment','residual_corr','prediction_corr']})
        r=dict(rule=rule,**{k:mean(person,k) for k in person[0]})
        r['MSE_gain_over_better_component']=min(r['MSE_a'],r['MSE_b'])-r['MSE']
        residual.append(r)
    group=[]
    for group_name in ['T','W','C','TT','WW']:
        names=[f'{group_name}{s}' if group_name in ['T','W'] else f'{group_name}_{s}' for s in SEEDS]
        group.append(dict(group=group_name,**{key:mean([lookup[n] for n in names],key) for key in ['r','MSE']}))
    story_contrasts=[]
    for story in sorted({r['story'] for r in mean_people}):
        rows=[r for r in mean_people if r['story']==story]
        story_contrasts.append(dict(story=story,people=len(rows),**{k:mean(rows,k) for k in rows[0] if k.startswith('C_minus_')}))
    save('CONTRASTS.csv',contrasts);save('PERSON_MEAN3_COMBINATIONS.csv',mean_people)
    save('RESIDUAL_MACRO.csv',residual);save('GROUP_MEANS.csv',group);save('STORY_CONTRASTS.csv',story_contrasts)
    colors=dict(T='#4477AA',W='#228833',C='#CC6677',TT='#66CCEE',WW='#AA3377')
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for ax,key,label in zip(axs,['r','MSE'],['Person-macro Pearson r','Person-macro MSE']):
        for j,g in enumerate(['T','W','C','TT','WW']):
            vals=[float(lookup[f'{g}{s}' if g in ['T','W'] else f'{g}_{s}'][key]) for s in SEEDS]
            ax.scatter(np.arange(3)*.10+j-.10,vals,color=colors[g],marker='o',s=35)
            ax.hlines(np.mean(vals),j-.2,j+.2,color=colors[g],lw=2.5)
        ax.set_xticks(range(5),['T single','W single','T+W','T+T','W+W']);ax.set_ylabel(label)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Fixed 0.5 mixtures; all 49 people; shared models across three combinations')
    fig.savefig(OUT/'01_FIXED_RULE_PERFORMANCE.png',dpi=180);plt.close(fig)
    stories=sorted({r['story'] for r in mean_people});cmap=plt.get_cmap('tab10')
    fig,axs=plt.subplots(1,2,figsize=(11,5.2),layout='constrained')
    for ax,other in zip(axs,['WW','TT']):
        for j,story in enumerate(stories):
            rs=[r for r in mean_people if r['story']==story]
            ax.scatter([r[f'C_minus_{other}_r'] for r in rs],[r[f'C_minus_{other}_MSE'] for r in rs],label=story,color=cmap(j),s=28,alpha=.85)
        ax.axhline(0,color='0.5',lw=.8);ax.axvline(0,color='0.5',lw=.8)
        ax.set(xlabel=f'C - {other}: Pearson r',ylabel=f'C - {other}: MSE',title='Three-combination mean per person')
        ax.spines[['top','right']].set_visible(False)
    axs[1].legend(fontsize=8,loc='best');fig.savefig(OUT/'02_PAIRED_PERSON_DIFFERENCES.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.8,5.4),layout='constrained')
    for row in residual:
        g=row['rule'].split('_')[0]
        ax.scatter(row['residual_corr'],row['MSE_gain_over_better_component'],color=colors[g],s=45)
        ax.annotate(row['rule'],(row['residual_corr'],row['MSE_gain_over_better_component']),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.axhline(0,color='0.5',lw=.8)
    ax.set(xlabel='Mean centered residual correlation (blocks -> people)',ylabel='Better component MSE - mixture MSE',title='Fixed mixtures: residual dependence and actual MSE change')
    ax.spines[['top','right']].set_visible(False);fig.savefig(OUT/'03_RESIDUAL_COMPLEMENTARITY.png',dpi=180);plt.close(fig)
    costs=json.loads((ROOT/'INFERENCE_COSTS.json').read_text());cost_summary={}
    for architecture in ['T','W']:
        rows=[x for x in costs if x['column'].startswith(architecture)]
        cost_summary[architecture]=dict(model_records=len(rows),CPU_seconds=sum(x['CPU_seconds'] for x in rows),
                elapsed_seconds=sum(x['elapsed_seconds'] for x in rows))
    summary=dict(group_means=group,contrasts=contrasts,residual_macro=residual,story_contrasts=story_contrasts,
        all_three_C_r_above_WW=all(float(lookup[f'C_{s}']['r'])>float(lookup[f'WW_{s}']['r']) for s in SEEDS),
        all_three_C_r_above_W=all(float(lookup[f'C_{s}']['r'])>float(lookup[f'W{s}']['r']) for s in SEEDS),
        person_mean3_C_r_above_WW=sum(r['C_minus_WW_r']>0 for r in mean_people),
        person_mean3_C_MSE_below_WW=sum(r['C_minus_WW_MSE']<0 for r in mean_people),
        measured_load_and_inference_costs=cost_summary,NN_calls=0,optimizer_updates=0,weight_or_signal_reads=0,
        source_sha256=digest(__file__),inputs={name:digest(ROOT/name) for name in ['RULES.csv','PEOPLE.csv','MIXED_BLOCKS.csv','INFERENCE_COSTS.json','COMPLETED.json','EXIT.json']},
        elapsed_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu)
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
