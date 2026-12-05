"""D37 completion-gated scalar-only reporting; no arrays, model decode or refit."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_probe_20261203')
OUT=ROOT/'report_v01'
SEEDS=[1024,2026,31415]

def read(p):return json.loads(p.read_text())
def rows(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def write(name,value):(OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def run():
    begun=time.monotonic()
    complete=read(ROOT/'COMPLETED.json');exit=read(ROOT/'EXIT.json');supervisor=read(ROOT/'SUPERVISOR_EXIT.json')
    assert complete['passed'] and exit['exit_code']==0 and exit['true_Popen_wait'] and supervisor['passed']
    assert complete['actual_training_sets']==10 and complete['coefficient_vectors_actual']==232
    OUT.mkdir(exist_ok=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    rules=rows('RULES');people=rows('OUTER_PEOPLE');pairs=rows('PAIR_PEOPLE');families=rows('FAMILY')
    choices=read(ROOT/'INNER_SELECTION_FROZEN.json')['choices']
    byrule={r['rule']:r for r in rules}
    categories=[('C','C'),('C + TRAIN mean','C_MEAN'),('C + EEG residual','C_EEG')]
    summary=[]
    for label,prefix in categories:
        summary.append(dict(role=label,r=float(np.mean([float(byrule[prefix+str(s)]['r']) for s in SEEDS])),MSE=float(np.mean([float(byrule[prefix+str(s)]['MSE']) for s in SEEDS]))))
    for role in ['EEG_Y','TRAIN_Y_MEAN']:
        summary.append(dict(role=role,r=float(byrule[role]['r']),MSE=float(byrule[role]['MSE'])))
    write('ROLE_SUMMARY.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    colors=['#4c78a8','#9d755d','#f58518','#54a24b','#bab0ac']
    for ax,metric in zip(axes,['r','MSE']):
        ax.bar(range(5),[r[metric] for r in summary],color=colors)
        for i,(_,prefix) in enumerate(categories):
            ax.scatter(np.full(3,i),[float(byrule[prefix+str(s)][metric]) for s in SEEDS],s=23,c='black',zorder=4)
        ax.set_xticks(range(5),[r['role'] for r in summary],rotation=22,ha='right');ax.set_ylabel('49-person macro '+metric)
    fig.suptitle('Nested source-family OOF: seed dots, equal-seed bars; same 1,153 segments')
    fig.tight_layout();save(fig,'01_OUTER_MAIN')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    pair_summary=[]
    for ax,right in zip(axes,['C','C_MEAN']):
        for i,s in enumerate(SEEDS):
            rr=[r for r in pairs if r['seed']==str(s) and r['right']==right+str(s)]
            assert len(rr)==49
            delta=np.array([float(r['delta_r']) for r in sorted(rr,key=lambda r:r['subject'])])
            ax.scatter(np.arange(49),delta,s=19,label=str(s),alpha=.8)
            pair_summary.append(dict(seed=s,right=right,people=49,positive=int((delta>0).sum()),negative=int((delta<0).sum()),zero=int((delta==0).sum()),mean_delta_r=float(delta.mean()),median_delta_r=float(np.median(delta)),minimum=float(delta.min()),maximum=float(delta.max())))
        ax.axhline(0,c='black',lw=.8);ax.set_xlabel('Subject order (49 people)');ax.set_ylabel('Physical macro r difference');ax.set_title('C + EEG residual minus '+right);ax.legend(title='Seed')
    fig.tight_layout();save(fig,'02_PAIRED_PEOPLE');write('PAIR_SUMMARY.json',pair_summary)
    fs=sorted(choices)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,metric in zip(axes,['r','MSE']):
        for i,s in enumerate(SEEDS):
            values=[]
            for f in fs:
                a=next(r for r in families if r['family']==f and r['rule']=='C_EEG'+str(s));b=next(r for r in families if r['family']==f and r['rule']=='C'+str(s))
                values.append(float(a[metric])-float(b[metric]))
            ax.bar(np.arange(4)+(i-1)*.24,values,.24,label=str(s))
        ax.axhline(0,c='black',lw=.8);ax.set_xticks(range(4),[f.replace('audiobook_','book ') for f in fs]);ax.set_ylabel('C + EEG residual minus C: '+metric);ax.legend(title='Seed')
    coverage=[next(r['people'] for r in families if r['family']==f and r['rule']=='C1024') for f in fs]
    fig.suptitle('Family-conditional people macro: '+ ' / '.join(coverage)+' people; overlapping populations')
    fig.tight_layout();save(fig,'03_FAMILY_EFFECTS')
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for ax,f in zip(axes.flat,fs):
        choice=choices[f]
        for key,color in [('residual','#f58518'),('direct','#54a24b')]:
            cand=choice[key+'_all'];ax.semilogx([x['alpha'] for x in cand],[x['r'] for x in cand],'-o',ms=4,color=color,label=key)
            ax.scatter([choice[key]['alpha']],[choice[key]['r']],marker='*',s=130,color=color,edgecolor='black',zorder=5)
        ax.set_title('Held outer: '+f);ax.set_ylabel('Inner physical person-macro r');ax.set_xlabel('Mean-Gram ridge lambda');ax.legend()
    fig.suptitle('Inner-only selection: 3 residual seeds share lambda; direct target selects independently')
    fig.tight_layout();save(fig,'04_INNER_SELECTION')
    # LOFO sensitivity is descriptive aggregation of saved OOF scores, never selection/refitting.
    seg=rows('OUTER_SEGMENTS');lofo=[]
    for dropped in fs:
        for s in SEEDS:
            person_values={}
            for r in seg:
                if r['outer_family']==dropped or r['rule'] not in ['C'+str(s),'C_EEG'+str(s)]:continue
                person_values.setdefault((r['rule'],r['subject']),[]).append(float(r['r']))
            subjects=sorted({subject for rule,subject in person_values})
            delta=[np.mean(person_values['C_EEG'+str(s),subject])-np.mean(person_values['C'+str(s),subject]) for subject in subjects]
            lofo.append(dict(dropped_family=dropped,seed=s,people=len(subjects),delta_r=float(np.mean(delta))))
    write('LOFO_DESCRIPTIVE.json',lofo)
    # Finite/true-constant flags describe production scores, not new evaluations.
    degenerate=dict(constant_prediction_rows=sum(r['constant_prediction']=='True' for r in seg),constant_target_rows=sum(r['constant_target']=='True' for r in seg),outer_rows=len(seg))
    write('REPORT_COMPLETED.json',dict(passed=True,scalar_only=True,EEG_reads=0,cache_array_reads=0,model_decodes=0,refits=0,expert_NN=0,figures=4,degenerate=degenerate,wall_seconds=time.monotonic()-begun,original_EXIT=exit['exit_code'],protocol_sha256=complete['protocol_sha256']))
    print(json.dumps(dict(passed=True,figures=4,wall_seconds=time.monotonic()-begun)))

if __name__=='__main__':run()
