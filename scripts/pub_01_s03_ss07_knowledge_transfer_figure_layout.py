"""D49 finite figures and scalar descriptions, only completed JSON/CSV."""
import csv
import json
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_knowledge_transfer_20261204');O=R/'report_v01'
E=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203')
SEEDS=[1024,2026,31415];C={'E':'#6b7280','G':'#2563eb','D':'#d97706','T3':'#8b5cf6','W3':'#0891b2','E3':'#6b7280','C6':'#047857','ETW9':'#dc2626','G3':'#2563eb','D3':'#d97706'}


def read(p):return json.loads(Path(p).read_text())
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(O/name,dpi=170,bbox_inches='tight');plt.close(fig)


def main():
    assert read(O/'COMPLETED.json')['passed'] and read(R/'EXIT.json')['exit_code']==0
    pairs=csvread(O/'PAIR_PEOPLE.csv');groups=csvread(O/'PAIR_STORIES.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(14.2,8.8));names=sorted({x['subject'] for x in pairs});pos=np.arange(49)
    for right,colour in [('G3',C['G']),('ETW9',C['ETW9'])]:
        values={x['subject']:x for x in pairs if x['left']=='D3' and x['right']==right}
        for j,key in enumerate(['delta_r','delta_MSE']):ax[0,j].plot(pos,[float(values[n][key]) for n in names],'.-',color=colour,label='D3 − '+right,lw=.9,ms=4)
    for j,key in enumerate(['delta_r','delta_MSE']):
        ax[0,j].axhline(0,color='black',lw=.8);ax[0,j].set_xticks(pos[::4],[n.replace('sub-','') for n in names[::4]]);ax[0,j].set_xlabel('Original subject ID');ax[0,j].set_ylabel(key+' (positive r / negative MSE preferred)');ax[0,j].legend(loc='lower left',fontsize=8)
        gs=sorted({x['story'] for x in groups});width=.35
        for k,right in enumerate(['G3','ETW9']):
            v={x['story']:x for x in groups if x['left']=='D3' and x['right']==right};ax[1,j].bar(np.arange(len(gs))+(k-.5)*width,[float(v[g][key]) for g in gs],width,label='D3 − '+right,color=C['G'] if k==0 else C['ETW9'])
        ax[1,j].axhline(0,color='black',lw=.8);ax[1,j].set_xticks(range(len(gs)),gs,rotation=20,ha='right');ax[1,j].set_ylabel(key);ax[1,j].legend(loc='lower left',fontsize=8)
    ax[1,1].legend(loc='upper left',fontsize=8)
    fig.suptitle('All 49 people and five story groups; person–story confounding, no independent group test');fig.tight_layout();save(fig,'04_PEOPLE_AND_STORIES_V02.png')

if __name__=='__main__':main()
