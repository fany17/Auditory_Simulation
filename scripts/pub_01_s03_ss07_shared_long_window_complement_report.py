"""D48 completion-gated JSON/CSV-only figures and costs; no arrays or NN."""
import csv,hashlib,json,os,time
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_shared_long_window_complement_20261204')
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9'];SUPPORTS=['EXTERNAL','HELDOUT'];NEW=RULES[4:]
def read(p):return json.loads(Path(p).read_text())
def table(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def run():
    done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json');assert done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed']
    assert not (Path('/proc')/str(read(ROOT/'PROCESS.json')['PID'])).exists()
    begin=time.monotonic();cpu=time.process_time();os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report_v01';out.mkdir(exist_ok=False);p=read(ROOT/'PROTOCOL_V01.json');rules=table(ROOT/'RULES.csv');pairs=table(ROOT/'PAIR_SUMMARY.csv');pp=table(ROOT/'PAIR_PEOPLE.csv');stories=table(ROOT/'STORIES.csv');ps=table(ROOT/'PAIR_STORIES.csv');costs=read(ROOT/'INFERENCE_COSTS.json')
    shared=[read(Path(m['weight']['path']).parent/'COMPLETED.json') for m in p['models']]
    ledger=dict(current_scientific_wall_seconds=done['wall_seconds'],current_CPU_seconds=done['CPU_seconds'],current_true_wait_seconds=ex['wall_seconds'],current_E_forward_seconds=done['E_forward_seconds'],weight_loading=done['weight_loading'],maximum_RSS=done['maximum_RSS'],maximum_CUDA_reserved=done['maximum_CUDA_reserved'],
        E_budget=done['E_budget'],EEG_records=455,old_TW_cache_containers=910,old_cache_bytes=515620148,E3=done['E3'],new_T_W_NN=0,new_fits=0,new_calibration=0,post_arrays_read=0,post_NN=0,
        support_costs={s:{k:sum(float(c[k]) for c in costs if c['support']==s) for k in ['calls','windows','input_points','wall_seconds']} for s in SUPPORTS},
        inherited_TW_shared=read(ROOT/'SHARED_TRAINING_COST_REFERENCE.json'),inherited_E_shared=dict(fits=3,updates=sum(c['updates'] for c in shared),worker_seconds=sum(c['wall_seconds'] for c in shared),TRAIN_calibration_seconds=sum(c['TRAIN_calibration']['wall_seconds'] for c in shared),calibration_included=True),
        unused_D45_personal_weights=False,full_D44_campaign=dict(fits=6,updates=1110960,worker_seconds=20947.717270649,discarded_engineering_updates=4),
        components_not_equal_compute=True,supports_pooled=False,protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),source_sha256=sha(__file__))
    save(out/'COST_LEDGER.json',ledger)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'})
    colors=['#AAAAAA']*3+['#555555','#4477AA','#228833','#AA3377'];cc=colors[4:]
    fig,ax=plt.subplots(2,2,figsize=(13,9))
    for i,s in enumerate(SUPPORTS):
        for j,metric in enumerate(['r','MSE']):
            vals=[float(next(x[metric] for x in rules if x['support']==s and x['rule']==r)) for r in RULES]
            a=ax[i,j];a.bar(range(7),vals,color=colors);a.axhline(vals[3],color='black',ls='--',lw=1);a.set_xticks(range(7),[r+'\n'+str(p['members'][r])+' experts' for r in RULES],rotation=15,ha='right',fontsize=8);a.set_ylabel(s+' equal-person macro '+metric);a.grid(axis='y',alpha=.2)
    fig.suptitle('Two previously exposed supports kept separate; seven single shared systems; dashed=C6')
    fig.tight_layout();fig.savefig(out/'01_TWO_SUPPORTS.png');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(14,8))
    for i,s in enumerate(SUPPORTS):
        subjects=sorted({x['subject'] for x in pp if x['support']==s})
        for j,metric in enumerate(['delta_r','delta_MSE']):
            a=ax[i,j]
            for k,left in enumerate(NEW):
                vals=[next(x for x in pp if x['support']==s and x['left']==left and x['right']=='C6' and x['subject']==sub) for sub in subjects]
                a.plot(range(len(subjects)),[float(x[metric]) for x in vals],'o-',lw=.9,color=cc[k],label=left)
            a.axhline(0,color='grey');a.set_xticks(range(len(subjects)),[v.replace('sub-','') for v in subjects],rotation=90,fontsize=8);a.set_ylabel(s+' new-C6 '+metric);a.grid(axis='y',alpha=.2)
    ax[0,0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.15),frameon=False,fontsize=8)
    fig.suptitle('All person counterexamples, perperson means across original records; no independent seed repeats',y=1.02)
    fig.tight_layout();fig.savefig(out/'02_ALL_PEOPLE.png');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(15,9))
    for i,s in enumerate(SUPPORTS):
        groups=sorted({x['group'] for x in ps if x['support']==s})
        for j,metric in enumerate(['delta_r','delta_MSE']):
            a=ax[i,j]
            for k,left in enumerate(NEW):
                vals=[next(x for x in ps if x['support']==s and x['left']==left and x['right']=='C6' and x['group']==g) for g in groups]
                a.bar(np.arange(len(groups))+(k-1)*.25,[float(x[metric]) for x in vals],width=.25,color=cc[k],label=left)
            a.axhline(0,color='grey');a.set_xticks(range(len(groups)),groups,rotation=60,ha='right',fontsize=7);a.set_ylabel(s+' group person-macro new-C6 '+metric);a.grid(axis='y',alpha=.2)
    ax[0,0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.15),frameon=False,fontsize=8)
    fig.suptitle('Original20 clips and9 targets are not independent families; group subsets recompute person macros',y=1.02)
    fig.tight_layout();fig.savefig(out/'03_ALL_TARGET_GROUPS.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    ax[0].bar(range(7),[p['members'][r] for r in RULES],color=colors);ax[0].set_xticks(range(7),RULES,rotation=30,ha='right');ax[0].set_ylabel('Shared experts per full system')
    ax[1].bar(SUPPORTS,[ledger['support_costs'][s]['calls'] for s in SUPPORTS],color=['#4477AA','#228833']);ax[1].set_ylabel('Actual new E recordB8 calls')
    ax[2].bar(['Science total','E NN sum','True wait'],[done['wall_seconds'],done['E_forward_seconds'],ex['wall_seconds']],color=['#4477AA','#AA3377','#999999']);ax[2].set_ylabel('Seconds; component vs total stages')
    for a in ax:a.grid(axis='y',alpha=.2)
    fig.suptitle('Three shared E checkpoints reused across1365 model-records; old T/W inference and training not free')
    fig.tight_layout();fig.savefig(out/'04_ACTUAL_AND_INHERITED_COST.png');plt.close(fig)
    save(out/'COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),rules=rules,pairs=pairs,stories=stories,story_pairs=ps,ledger=ledger,new_NN=0,new_fits=0,new_calibration=0,scientific_waveform_arrays_decoded=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu));print(read(out/'COMPLETED.json'))
if __name__=='__main__':run()
