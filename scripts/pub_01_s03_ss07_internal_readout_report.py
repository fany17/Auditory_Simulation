"""D38 completion-gated scalar-only figures; no feature/model/prediction decode."""
import csv
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_internal_representation_readout_20261203');OUT=ROOT/'report_v01'
SEEDS=[1024,2026,31415];ROLES=['C','MEAN','P','T','W','TW'];LABELS=['C','C + TRAIN mean','C + outputs P2','C + T64','C + W32','C + TW96']
def read(p):return json.loads(p.read_text())
def rows(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def write(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def save(fig,name):fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def run():
    begun=time.monotonic();done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json')
    assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed']
    assert done['counts']['decompositions']==120 and done['counts']['coefficient_vectors']==696
    OUT.mkdir(exist_ok=False);plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    rules=rows('RULES');index={r['rule']:r for r in rules};summary=[]
    for role,label in zip(ROLES,LABELS):summary.append(dict(role=role,label=label,r=float(np.mean([float(index[f'{role}_{s}']['r']) for s in SEEDS])),MSE=float(np.mean([float(index[f'{role}_{s}']['MSE']) for s in SEEDS]))))
    write('ROLE_SUMMARY.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(13,4.6));colors=['#4c78a8','#bab0ac','#9d755d','#e45756','#54a24b','#f58518']
    for ax,metric in zip(axes,['r','MSE']):
        ax.bar(range(6),[v[metric] for v in summary],color=colors)
        for i,role in enumerate(ROLES):ax.scatter([i]*3,[float(index[f'{role}_{s}'][metric]) for s in SEEDS],c='black',s=21,zorder=4)
        ax.set_xticks(range(6),LABELS,rotation=28,ha='right');ax.set_ylabel('49-person macro '+metric)
    fig.suptitle('Same C anchor and 1,153 OOF segments: equal-seed bars, seed dots');fig.tight_layout();save(fig,'01_OUTER_MAIN')
    pairs=rows('PAIR_PEOPLE');pair_summary=[];fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for ax,ref in zip(axes.flat,['C','P','T','W']):
        for s in SEEDS:
            group=sorted([v for v in pairs if v['seed']==str(s) and v['right']==f'{ref}_{s}'],key=lambda x:x['subject']);assert len(group)==49
            values=np.array([float(v['delta_r']) for v in group]);ax.scatter(range(49),values,s=14,label=str(s),alpha=.8)
            pair_summary.append(dict(seed=s,reference=ref,people=49,positive=int((values>0).sum()),negative=int((values<0).sum()),zero=int((values==0).sum()),mean_delta_r=float(values.mean()),median_delta_r=float(np.median(values)),minimum=float(values.min()),maximum=float(values.max())))
        ax.axhline(0,c='black',lw=.8);ax.set_title('TW minus '+ref);ax.set_xlabel('Fixed subject order');ax.set_ylabel('Person physical r difference');ax.legend(title='Seed')
    fig.tight_layout();save(fig,'02_PAIRED_PEOPLE');write('PAIR_SUMMARY.json',pair_summary)
    family=rows('PAIR_FAMILY');families=sorted({v['family'] for v in family});fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for ax,ref in zip(axes.flat,['C','P','T','W']):
        for j,s in enumerate(SEEDS):
            values=[float(next(v['delta_r'] for v in family if v['seed']==str(s) and v['right']==f'{ref}_{s}' and v['family']==f)) for f in families]
            ax.bar(np.arange(4)+(j-1)*.24,values,.24,label=str(s))
        ax.axhline(0,c='black',lw=.8);ax.set_title('TW minus '+ref);ax.set_xticks(range(4),[f.replace('audiobook_','book ') for f in families]);ax.set_ylabel('Family people-macro r difference');ax.legend(title='Seed')
    fig.suptitle('Family-conditional support: 44 / 4 / 7 / 23 people, overlapping groups');fig.tight_layout();save(fig,'03_FAMILY_EFFECTS')
    selection=read(ROOT/'INNER_SELECTION_FROZEN.json')['choices'];fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for ax,f in zip(axes.flat,families):
        for role in ['P','T','W','TW']:
            values=selection[f][role];cand=values['candidates'];line=ax.semilogx([v['alpha'] for v in cand],[v['r'] for v in cand],'-o',ms=3,label=role)[0]
            ax.scatter([values['selected']['alpha']],[values['selected']['r']],s=90,marker='*',color=line.get_color(),edgecolor='black',zorder=5)
        ax.set_title('Outer held '+f);ax.set_xlabel('Mean-Gram ridge lambda');ax.set_ylabel('Inner physical people-macro r');ax.legend()
    fig.suptitle('Each role selects independently; three seeds share its lambda');fig.tight_layout();save(fig,'04_INNER_SELECTION')
    eq=rows('NORMAL_EQUATIONS');fig,ax=plt.subplots(figsize=(8,4.6));dims=[2,64,32,96]
    for i,(role,dim) in enumerate(zip(['P','T','W','TW'],dims)):
        group=[float(v['effective_df']) for v in eq if v['kind']=='outer' and v['role']==role];assert len(group)==12
        ax.scatter(np.full(12,i),group,s=25,alpha=.75);ax.plot([i-.22,i+.22],[dim,dim],c='black',lw=1.5)
    ax.set_xticks(range(4),['P2','T64','W32','TW96']);ax.set_ylabel('Selected ridge effective df (intercept excluded)');ax.set_title('12 outer fits per role; black line = feature dimension\nDifferent capacity is disclosed, not matched by lambda')
    fig.tight_layout();save(fig,'05_EFFECTIVE_CAPACITY')
    seg=rows('OUTER_SEGMENTS');lofo=[]
    for dropped in families:
        for s in SEEDS:
            for ref in ['C','P','T','W']:
                values={}
                for v in seg:
                    if v['outer_family']!=dropped and v['rule'] in [f'TW_{s}',f'{ref}_{s}']:values.setdefault((v['rule'],v['subject']),[]).append(float(v['r']))
                subjects=sorted({subject for rule,subject in values});delta=[np.mean(values[f'TW_{s}',subject])-np.mean(values[f'{ref}_{s}',subject]) for subject in subjects]
                lofo.append(dict(dropped_family=dropped,seed=s,reference=ref,people=len(subjects),delta_r=float(np.mean(delta))))
    write('LOFO_DESCRIPTIVE.json',lofo)
    write('REPORT_COMPLETED.json',dict(passed=True,figures=5,wall_seconds=time.monotonic()-begun,scientific_array_reads=0,model_decodes=0,NN=0,refits=0,constant_prediction_rows=sum(v['constant_prediction']=='True' for v in seg),constant_target_rows=sum(v['constant_target']=='True' for v in seg)))
    print(json.dumps(dict(passed=True,figures=5,wall_seconds=time.monotonic()-begun)))
if __name__=='__main__':run()
