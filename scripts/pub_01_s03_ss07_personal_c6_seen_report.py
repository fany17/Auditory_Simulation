"""D40 scalar-only plots; requires full production completion and real exit."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_c6_seen_transfer_20261203')
OUT=ROOT/'report_v01'
ORDER=['T1024','T2026','T31415','W1024','W2026','W31415','C_1024','C_2026','C_31415','T3','W3','C6']
RIGHT=['C_1024','C_2026','C_31415','T3','W3']
COLORS=['#4c78a8','#72b7b2','#b279a2','#54a24b','#e45756']

def read(p):return json.loads(p.read_text())
def rows(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def save(fig,name):fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def run():
    done=read(ROOT/'COMPLETED.json');exit=read(ROOT/'EXIT.json')
    assert done['passed'] and exit['exit_code']==0 and exit['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed']
    assert done['table_rows']['BLOCKS.csv']==7152 and done['optimizer_updates']==0
    OUT.mkdir(exist_ok=False);rules={r['rule']:r for r in rows('RULES')};pairs=rows('PAIR_PEOPLE');stories=rows('STORIES');costs=read(ROOT/'INFERENCE_COSTS.json')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(14,4.8));colors=['#4c78a8']*3+['#54a24b']*3+['#aaaaaa']*3+['#4c78a8','#54a24b','#f58518']
    for ax,metric in zip(axes,['r','MSE']):
        ax.bar(range(12),[float(rules[r][metric]) for r in ORDER],color=colors)
        ref=float(np.mean([float(rules[r][metric]) for r in RIGHT[:3]]));ax.axhline(ref,c='#333333',ls='--',lw=1,label='mean C scores (not C6)')
        ax.set_xticks(range(12),[r.replace('C_','C') for r in ORDER],rotation=50,ha='right');ax.set_ylabel('48-person macro '+metric);ax.legend(loc='lower left',fontsize=8)
    fig.suptitle('Fixed old test_seen: same people, different records; previously exposed internal evidence');fig.tight_layout();save(fig,'01_ALL_TW_C_AND_C6')
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for j,right in enumerate(RIGHT):
        selected=sorted([r for r in pairs if r['right']==right],key=lambda r:r['subject']);assert len(selected)==48
        for ax,key in zip(axes,['delta_r','delta_MSE']):ax.scatter(np.arange(48)+(j-2)*.1,[float(r[key]) for r in selected],s=16,color=COLORS[j],alpha=.75,label='C6 - '+right)
    for ax,key in zip(axes,['r','MSE']):ax.axhline(0,c='black',lw=.8);ax.set_ylabel('Person paired difference: '+key)
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.23),ncol=5,fontsize=8);axes[-1].set_xlabel('Fixed 48-person order; sub-001 has no test_seen record')
    fig.suptitle('One C6 system, five fixed references; r higher / MSE lower is better',y=1.02);fig.tight_layout();save(fig,'02_PAIRED_PEOPLE')
    fig,axes=plt.subplots(2,2,figsize=(13,8));names=sorted({r['story'] for r in stories});index={(r['rule'],r['story']):r for r in stories}
    labels=[g.replace('audiobook_','book ').replace('podcast_','pod ') for g in names]
    for j,right in enumerate(RIGHT):
        for ax,metric in zip(axes[0],['r','MSE']):ax.bar(np.arange(5)+(j-2)*.15,[float(index['C6',g][metric])-float(index[right,g][metric]) for g in names],.15,color=COLORS[j],label='vs '+right)
    for ax,metric in zip(axes[0],['r','MSE']):ax.axhline(0,c='black',lw=.8);ax.set_xticks(range(5),labels,rotation=20,ha='right');ax.set_ylabel('Story people macro C6 difference: '+metric)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.96),ncol=5,fontsize=8)
    wall=[sum(r['wall_seconds'] for r in costs if r['column'].startswith(kind)) for kind in ['T','W']]
    axes[1,0].bar(['T: 144 model-records','W: 144 model-records'],wall,color=['#4c78a8','#54a24b']);axes[1,0].set_ylabel('Measured expert inference wall seconds');axes[1,0].set_title('Actual once-only computation, not inherited training')
    axes[1,1].bar(['single','C_s','T3 / W3','C6'],[1,2,3,6],color=['#999999','#aaaaaa','#72b7b2','#f58518']);axes[1,1].set_ylabel('Experts per deployed system');axes[1,1].set_title('Different compute; no independent C6 seed repeats')
    fig.suptitle('Five stories confounded with people; six experts and prior training must remain explicit',y=1.01);fig.tight_layout(rect=(0,0,1,.92));save(fig,'03_STORY_AND_COST')
    (OUT/'COMPLETED.json').write_text(json.dumps(dict(passed=True,canonical_figures=3,scientific_array_reads=0,NN=0,fits=0,weight_search=False),indent=2)+'\n')
if __name__=='__main__':run()
