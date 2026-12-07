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
    start=time.monotonic();rules={x['rule']:x for x in read(O/'SUMMARY.json')['rules']};history=csvread(O/'HISTORY.csv');pairs=csvread(O/'PAIR_PEOPLE.csv');groups=csvread(O/'PAIR_STORIES.csv');cost=read(O/'COST_LEDGER.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(13.8,8.8));xx=np.arange(3)
    for j,role in enumerate(['E','G','D']):
        for col,key in enumerate(['r','MSE']):
            values=[rules[f'{role}{seed}'][key] for seed in SEEDS];ax[0,col].bar(xx+(j-1)*.25,values,.24,color=C[role],label=role+' selected calibrated')
    for col,key in enumerate(['r','MSE']):
        ax[0,col].set_xticks(xx,[str(x) for x in SEEDS]);ax[0,col].set_ylabel('49-person macro '+key);ax[0,col].set_title('Matched single students: '+key);ax[0,col].legend(loc='upper left',bbox_to_anchor=(0,1.17),ncol=1,fontsize=8)
        names=['T3','W3','E3','C6','ETW9','G3','D3'];values=[rules[x][key] for x in names]
        ax[1,col].bar(names,values,color=[C[x] for x in names]);ax[1,col].set_ylabel('49-person macro '+key);ax[1,col].set_title('Fixed shared systems; 3 / 6 / 9 members')
        for i,v in enumerate(values):ax[1,col].text(i,v,f'{v:.6f}',ha='center',va='bottom',fontsize=8,rotation=20)
        ax[1,col].margins(y=.18)
    fig.suptitle('D49: same 49-person / 752-block VAL; repeated development, not a blind test',y=1.02);fig.tight_layout(h_pad=4);save(fig,'01_MATCHED_AND_ENSEMBLE.png')
    fig,ax=plt.subplots(2,3,figsize=(15.3,8),sharex=True)
    epoch_rows=[]
    for j,seed in enumerate(SEEDS):
        for role in ['E','G','D']:
            values=[read(E/'fits'/f'L_E_seed{seed}'/f'EPOCH_{e:03}.json') for e in range(60)] if role=='E' else [x for x in history if x['role']==role and int(x['seed'])==seed]
            for rr,key in enumerate(['VAL_r','VAL_MSE']):ax[rr,j].plot(range(60),[float(x[key]) for x in values],color=C[role],label=role,lw=1.5)
        ax[0,j].set_title('Seed '+str(seed));ax[0,j].set_ylabel('Raw physical fused macro r');ax[1,j].set_ylabel('Raw physical fused macro MSE');ax[1,j].set_xlabel('Completed epoch (0–59)');ax[0,j].legend(ncol=3,loc='lower left')
        for role in ['G','D']:
            done=read(R/'fits'/f'{role}_seed{seed}'/'COMPLETED.json');epoch_rows.append(done)
            ax[0,j].scatter(done['selected_epoch'],done['selected_r'],c=C[role],s=34,marker='o',edgecolors='white',zorder=5)
    fig.suptitle('All 60 epochs retained; markers = earliest strict macro-r maxima. No early stopping.');fig.tight_layout();save(fig,'02_ALL_TRAJECTORIES.png')
    fig,ax=plt.subplots(3,3,figsize=(15.2,10),sharex=True)
    for j,seed in enumerate(SEEDS):
        for role in ['G','D']:
            h=[x for x in history if x['role']==role and int(x['seed'])==seed]
            ax[0,j].plot(range(60),[float(x['train_objective']) for x in h],color=C[role],label=role+' total')
            ax[1,j].plot(range(60),[float(x['train_PCC']) for x in h],color=C[role],label=role+' PCC')
            ax[2,j].plot(range(60),[float(x['train_true_MSE']) for x in h],color=C[role],label=role+' true MSE')
            if role=='D':ax[2,j].plot(range(60),[float(x['train_teacher_MSE']) for x in h],color=C[role],ls='--',label='D teacher MSE')
        ax[0,j].set_title('Seed '+str(seed));ax[0,j].set_ylabel('Online total, window weighted');ax[1,j].set_ylabel('Online PCC, window weighted');ax[2,j].set_ylabel('Normalized MSE, valid-point weighted');ax[2,j].set_xlabel('Completed epoch');ax[2,j].legend(fontsize=8)
    ax[0,0].legend(fontsize=8);ax[1,0].legend(fontsize=8)
    fig.suptitle('Evolving training weights: differently weighted epoch means are NOT a static objective identity');fig.tight_layout();save(fig,'03_ONLINE_LOSSES.png')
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
    fig.suptitle('All 49 people and five story groups; person–story confounding, no independent group test');fig.tight_layout();save(fig,'04_PEOPLE_AND_STORIES.png')
    fit=cost['new_six_students'];fig,ax=plt.subplots(2,2,figsize=(14,8.4));labels=[x['role']+str(x['seed']) for x in fit]
    ax[0,0].bar(labels,[x['wall_seconds']/3600 for x in fit],color=[C[x['role']] for x in fit]);ax[0,0].set_ylabel('Measured worker wall (hours)');ax[0,0].set_title('Six fresh fits; selected TRAIN OLS included');ax[0,0].tick_params(axis='x',rotation=20)
    phases=['New W teacher','Student VAL','Selected TRAIN'];calls=[18528,76320,10662];ax[0,1].bar(phases,calls,color=['#7c3aed','#64748b','#059669']);ax[0,1].set_ylabel('Actual architecture-specific calls');ax[0,1].set_title('Calls are not equal FLOPs / latency')
    for i,n in enumerate(calls):ax[0,1].text(i,n,str(n),ha='center',va='bottom')
    x=np.arange(6);ax[1,0].bar(x-.16,[f['maximum_CUDA_reserved']/1024**3 for f in fit],.32,label='CUDA reserved',color='#2563eb');ax[1,0].bar(x+.16,[f['maximum_RSS']/1024**3 for f in fit],.32,label='Host RSS',color='#d97706');ax[1,0].set_xticks(x,labels,rotation=20);ax[1,0].axhline(12,ls='--',c='#2563eb',lw=.8);ax[1,0].axhline(8,ls=':',c='#d97706',lw=.8);ax[1,0].set_ylabel('GiB');ax[1,0].set_title('Peak per-worker resources (caps 12 / 8 GiB)');ax[1,0].legend(loc='upper left',fontsize=8)
    ax[1,1].axis('off');teacher=cost['new_teacher'];ax[1,1].text(0,1,'New optimizer updates: 1,110,960\nNew W teacher: 18,528 calls; 77,165,193 input points\nNew teacher T / E NN: 0 / 0\nTeacher science wall: %.3f s\nSix-fit worker wall: %.3f h\nSelected TRAIN OLS wall (included): %.3f s\n\nDeployment: 1 student / 3-seed student ensemble\nversus 9-member teacher; no measured latency claim.\nAll old T/W/E training, readout and caches are inherited.'%(teacher['wall_seconds'],cost['new_worker_wall_seconds']/3600,cost['student_selected_calibration_wall_seconds']),va='top',fontsize=10)
    fig.suptitle('D49 current measured costs; old teacher/control costs remain in COST_LEDGER');fig.tight_layout();save(fig,'05_COST_AND_DEPLOYMENT.png')
    counters={}
    for left,right in [('D3','G3'),('D3','ETW9'),('G3','ETW9')]:
        vals=[x for x in groups if x['left']==left and x['right']==right];counters[left+'-'+right]=dict(r_negative=[x for x in vals if float(x['delta_r'])<0],MSE_worse=[x for x in vals if float(x['delta_MSE'])>0])
    info=dict(passed=True,figures=[p.name for p in sorted(O.glob('*.png'))],group_counterexamples=counters,fit_rows=epoch_rows,teacher=teacher,wall_seconds=time.monotonic()-start,new_NN=0,new_OLS=0,scientific_array_reads=0)
    (O/'FIGURE_DIAGNOSTICS.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(figures=info['figures'],wall_seconds=info['wall_seconds'])))

if __name__=='__main__':main()
