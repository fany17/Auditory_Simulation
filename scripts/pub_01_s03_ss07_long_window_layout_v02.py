"""D44 two requested layout/text-only replacements; preserve V01 figures and scalar values."""
import csv,json,os
from pathlib import Path
os.environ['OMP_NUM_THREADS']='4'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203')
R=ROOT/'report_v01'
def read(n):return json.loads((R/n).read_text())
def rows(n):
    with (R/n).open() as f:return list(csv.DictReader(f))
def main():
    summary=read('COMPLETED.json');ledger=read('COST_LEDGER.json');refs=rows('REFERENCE.csv');fits=rows('FIT_SUMMARY.csv');roles=['L_E','L_EM'];seeds=[1024,2026,31415];rc={'L_E':'#4477AA','L_EM':'#CC6677'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'})
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    ax[0].barh(np.arange(len(refs)),[float(x['r']) for x in refs],color=['#999999']*7+[rc[x] for x in roles]);ax[0].set_yticks(range(len(refs)),[x['system'] for x in refs]);ax[0].set_xlabel('Same VAL-support macro r');ax[0].grid(axis='x',alpha=.2)
    for role in roles:
        single=next(x for x in summary['means'] if x['role']==role and x['state']=='SELECTED_CALIBRATED' and x['head']=='fused');e=next(x for x in summary['ensembles'] if x['rule']==role+'_3SEED')
        ax[1].plot([1,3],[single['r'],e['r']],'o-',color=rc[role],label=role)
    ax[1].set_xticks([1,3],['Mean single-seed score','One3-seed waveform system']);ax[1].set_ylabel('Envelope macro r');ax[1].legend();ax[1].grid(alpha=.2)
    fig.suptitle('Previously reported references: unequal training/context; C6 uses6 personal experts')
    fig.tight_layout();fig.savefig(R/'05_ENSEMBLES_AND_REFERENCES_V02.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for i,role in enumerate(roles):
        cc=[x for x in fits if x['role']==role];ax[0].bar(np.arange(3)+(i-.5)*.35,[float(x['wall_seconds'])/60 for x in cc],width=.35,color=rc[role],label=role)
    ax[0].set_xticks(range(3),seeds);ax[0].set_ylabel('Fit scientific wall (minutes)');ax[0].legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False)
    ax[1].bar(['Fit wall sum','CPU sum','Queue elapsed'],[ledger['worker_seconds']/3600,ledger['CPU_seconds']/3600,ledger['queue_seconds']/3600],color=['#4477AA','#999999','#228833']);ax[1].set_ylabel('Hours (different overlapping intervals)')
    ax[2].bar(['Checkpoint writes\ncumulative','Current root\npersistent'],[ledger['cumulative_checkpoint_bytes']/1024**3,ledger['root_bytes_before_report']/1024**3],color=['#CC6677','#4477AA']);ax[2].set_ylabel('GiB; writes are not retained disk usage')
    fig.suptitle('Fresh neural weights,1110960 updates +4 discarded engineering; inherited preprocessing/norm not free')
    fig.tight_layout();fig.savefig(R/'06_COSTS_V02.png');plt.close(fig)
    print(json.dumps(dict(changed=['05_ENSEMBLES_AND_REFERENCES_V02.png','06_COSTS_V02.png'],new_NN=0,new_fits=0,scalar_tables_changed=False,original_figures_preserved=True)))
if __name__=='__main__':main()
