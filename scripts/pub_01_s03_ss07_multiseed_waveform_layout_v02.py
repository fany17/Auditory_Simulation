"""Only figures1/3: keep legends clear of bar heights; all score values unchanged."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_fixed_multiseed_waveform_20261203')
def rows(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def run():
    assert json.loads((ROOT/'EXIT.json').read_text())['exit_code']==0
    out=ROOT/'figure_layout_v02';out.mkdir(exist_ok=False);rules=rows('RULES');reference=rows('ORIGINAL_SCORE_MEAN_REFERENCE');done=json.loads((ROOT/'COMPLETED.json').read_text());names=['C_1024','C_2026','C_31415','T3','W3','C6']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7));colors=['#9ecae1']*3+['#4c78a8','#54a24b','#f58518']
    for i,support in enumerate(['CAL','FULL']):
        for ax,metric in zip(axes[i],['r','MSE']):
            selected={r['rule']:r for r in rules if r['support']==support};ax.bar(range(6),[float(selected[r][metric]) for r in names],color=colors)
            old=next(r for r in reference if r['support']==support);ax.axhline(float(old[metric]),c='#444444',ls='--',lw=1,label='mean original C scores (not C6)')
            if support=='FULL':ax.axhline(float(np.mean([r[metric] for r in done['published_K_reference']])),c='#b279a2',ls=':',lw=1,label='published K score mean (no new K)')
            ax.set_xticks(range(6),['C1024','C2026','C31415','T3','W3','C6'],rotation=20);ax.set_title(support+' — '+('source-held CAL' if support=='CAL' else 'previously exposed FULL VAL'));ax.set_ylabel('49-person macro '+metric);ax.legend(loc='lower left',fontsize=7)
    fig.suptitle('Average waveforms before scoring; 2 / 3 / 6 experts, not matched compute');fig.tight_layout();fig.savefig(out/'01_TWO_SUPPORT_MAIN_V02.png',dpi=180,bbox_inches='tight');plt.close(fig)
    groups=rows('GROUPS');lofo=rows('LOFO_PAIRS');fig,axes=plt.subplots(2,2,figsize=(13,7.6));seeds=[1024,2026,31415]
    for col,support in enumerate(['CAL','FULL']):
        keys=sorted({r['group'] for r in groups if r['support']==support});index={(r['rule'],r['group']):r for r in groups if r['support']==support}
        for j,seed in enumerate(seeds):
            values=[float(index['C6',g]['r'])-float(index[f'C_{seed}',g]['r']) for g in keys];axes[0,col].bar(np.arange(len(keys))+(j-1)*.24,values,.24,label='vs C'+str(seed))
            values=[float(next(r['delta_r'] for r in lofo if r['support']==support and r['dropped_group']==g and r['left']=='C6' and r['right']==f'C_{seed}')) for g in keys];axes[1,col].plot(range(len(keys)),values,'-o',ms=4,label='vs C'+str(seed))
        for row in range(2):
            ax=axes[row,col];ax.axhline(0,c='black',lw=.8);ax.set_xticks(range(len(keys)),[g.replace('audiobook_','book ').replace('podcast_','pod ') for g in keys],rotation=20,ha='right');ax.set_ylabel('C6 minus original C: macro r')
        axes[0,col].set_title(support+' group-conditional people macro');axes[1,col].set_title(support+' drop one group, recompute people macro')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,fontsize=9)
    fig.suptitle('Groups share people; dropped-group support and missing people are explicitly tabulated');fig.tight_layout(rect=[0,0,1,.915]);fig.savefig(out/'03_GROUP_AND_LOFO_V02.png',dpi=180,bbox_inches='tight');plt.close(fig)
    (out/'COMPLETED.json').write_text(json.dumps(dict(passed=True,figures=[1,3],original_V01_preserved=True,scalar_values_changed=False,scientific_array_reads=0,NN=0,fits=0),indent=2)+'\n')
if __name__=='__main__':run()
