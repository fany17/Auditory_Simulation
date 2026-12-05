"""D39 completion-gated scalar plots; no waveform arrays or selection."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_multiseed_waveform_20261203')
OUT=ROOT/'report_v01';RULES=['C_1024','C_2026','C_31415','T3','W3','C6'];SEEDS=[1024,2026,31415]
def read(p):return json.loads(p.read_text())
def rows(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def save(fig,name):fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def run():
    done=read(ROOT/'COMPLETED.json');assert done['passed'] and read(ROOT/'EXIT.json')['exit_code']==0 and read(ROOT/'EXIT.json')['true_Popen_wait']
    OUT.mkdir(exist_ok=False);rules=rows('RULES');reference=rows('ORIGINAL_SCORE_MEAN_REFERENCE');pairs=rows('PAIR_PEOPLE');groups=rows('GROUPS');lofo=rows('LOFO_PAIRS')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7));colors=['#9ecae1']*3+['#4c78a8','#54a24b','#f58518']
    for i,support in enumerate(['CAL','FULL']):
        for ax,metric in zip(axes[i],['r','MSE']):
            selected={r['rule']:r for r in rules if r['support']==support};ax.bar(range(6),[float(selected[r][metric]) for r in RULES],color=colors)
            old=next(r for r in reference if r['support']==support);ax.axhline(float(old[metric]),c='#444444',ls='--',lw=1,label='mean original C scores (not C6)')
            if support=='FULL':ax.axhline(float(np.mean([r[metric] for r in done['published_K_reference']])),c='#b279a2',ls=':',lw=1,label='published K score mean (no new K)')
            ax.set_xticks(range(6),['C1024','C2026','C31415','T3','W3','C6'],rotation=20);ax.set_title(support+' — '+('source-held CAL' if support=='CAL' else 'previously exposed FULL VAL'));ax.set_ylabel('49-person macro '+metric);ax.legend(fontsize=7)
    fig.suptitle('Average waveforms before scoring; 2 / 3 / 6 experts, not matched compute');fig.tight_layout();save(fig,'01_TWO_SUPPORT_MAIN')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,support in zip(axes,['CAL','FULL']):
        for seed in SEEDS:
            values=sorted([r for r in pairs if r['support']==support and r['left']=='C6' and r['right']==f'C_{seed}'],key=lambda r:r['subject']);assert len(values)==49
            ax.scatter(range(49),[float(r['delta_r']) for r in values],s=17,label='vs C'+str(seed),alpha=.8)
        ax.axhline(0,c='black',lw=.8);ax.set_title(support);ax.set_xlabel('Fixed 49-person order');ax.set_ylabel('C6 minus original C: person r difference');ax.legend()
    fig.suptitle('One six-expert system; paired references are not independent seed replications');fig.tight_layout();save(fig,'02_C6_PAIRED_PEOPLE')
    fig,axes=plt.subplots(2,2,figsize=(13,7))
    for col,support in enumerate(['CAL','FULL']):
        names=sorted({r['group'] for r in groups if r['support']==support});index={(r['rule'],r['group']):r for r in groups if r['support']==support}
        for j,seed in enumerate(SEEDS):
            values=[float(index['C6',g]['r'])-float(index[f'C_{seed}',g]['r']) for g in names]
            axes[0,col].bar(np.arange(len(names))+(j-1)*.24,values,.24,label='vs C'+str(seed))
            selected=[next(r for r in lofo if r['support']==support and r['dropped_group']==g and r['left']=='C6' and r['right']==f'C_{seed}') for g in names]
            axes[1,col].plot(range(len(names)),[float(r['delta_r']) for r in selected],'-o',ms=4,label='vs C'+str(seed))
        labels=[g.replace('audiobook_','book ').replace('podcast_','pod ') for g in names]
        for row in range(2):
            ax=axes[row,col];ax.axhline(0,c='black',lw=.8);ax.set_xticks(range(len(names)),labels,rotation=20,ha='right');ax.set_ylabel('C6 minus original C: macro r');ax.legend(fontsize=8)
        axes[0,col].set_title(support+' group-conditional people macro');axes[1,col].set_title(support+' drop one group, recompute people macro')
    fig.suptitle('Groups share people; dropped-group support and missing people are explicitly tabulated');fig.tight_layout();save(fig,'03_GROUP_AND_LOFO')
    (OUT/'COMPLETED.json').write_text(json.dumps(dict(passed=True,canonical_figures=3,scientific_array_reads=0,NN=0,fits=0,weight_search=False),indent=2)+'\n')
if __name__=='__main__':run()
