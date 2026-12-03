"""D47 completion-gated scalar reporting. No signals, waves, weights or calibration."""
import csv,hashlib,json,os,time
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_seen_complement_20261204')
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9'];NEW=RULES[4:]
def read(p):return json.loads(Path(p).read_text())
def table(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csv_write(p,values):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,list(values[0]));w.writeheader();w.writerows(values)
def run():
    done=read(ROOT/'COMPLETED.json');e=read(ROOT/'EXIT.json');assert done['passed'] and e['true_Popen_wait'] and e['exit_code']==0 and read(ROOT/'SUPERVISOR_EXIT.json')['passed']
    assert not (Path('/proc')/str(read(ROOT/'PROCESS.json')['PID'])).exists()
    begin=time.monotonic();cpu=time.process_time();os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report_v01';out.mkdir(exist_ok=False);p=read(ROOT/'PROTOCOL_V02.json');rules=table(ROOT/'RULES.csv');pairs=table(ROOT/'PAIR_SUMMARY.csv');stories=table(ROOT/'STORIES.csv');pp=table(ROOT/'PAIR_PEOPLE.csv');ps=table(ROOT/'PAIR_STORIES.csv')
    old=json.loads((ROOT/'HISTORICAL_TW_COST_REFERENCE.json').read_text());p45=read(Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_long_window_20261204/PROTOCOL_V01.json'))
    cases=[read(Path(m['weight']['path']).parent/'COMPLETED.json') for m in p['models']]
    shared=[read(Path(p45['inherit'][str(seed)]['initial']['path']).parent/'COMPLETED.json') for seed in [1024,2026,31415]]
    component=dict(T3=dict(calls=1314,input_points=83991*192),W3=dict(calls=1800,input_points=7623909),E3=dict(calls=done['calls'],input_points=done['input_points']))
    combinations=dict(T3=['T3'],W3=['W3'],E3=['E3'],C6=['T3','W3'],ET6=['E3','T3'],EW6=['E3','W3'],ETW9=['E3','T3','W3'])
    deployment=[dict(rule=rule,expert_members=p['members'][rule],NN_calls=sum(component[c]['calls'] for c in combinations[rule]),input_points=sum(component[c]['input_points'] for c in combinations[rule]),components='+'.join(combinations[rule])) for rule in RULES]
    csv_write(out/'DEPLOYMENT_GEOMETRY.csv',deployment)
    ledger=dict(current_scientific_wall_seconds=done['wall_seconds'],current_CPU_seconds=done['CPU_seconds'],current_true_wait_seconds=e['wall_seconds'],current_maximum_RSS=done['maximum_RSS'],current_maximum_CUDA_reserved=done['maximum_CUDA_reserved'],
        new_E_model_records=144,new_E_calls=561,new_E_windows=3825,new_E_input_points=7344000,E_forward_seconds=done['E_forward_wall_seconds'],E_weight_loading_seconds=done['weight_loading_seconds'],
        current_fits=0,current_new_calibration=0,current_weight_search=False,post_waveform_reads=0,post_original_signal_or_target_reads=0,post_NN=0,
        E3_bytes=done['E3']['bytes'],E3_payload_bytes=done['E3']['payload_bytes'],old_containers=96,old_cache_bytes=137063487,deployment_geometry=deployment,
        inherited_TW=old,inherited_E_shared=dict(fits=3,updates=sum(v['updates'] for v in shared),worker_seconds=sum(v['wall_seconds'] for v in shared),TRAIN_calibration_seconds=sum(v['TRAIN_calibration']['wall_seconds'] for v in shared),calibration_included_in_worker=True),
        inherited_E_personal48=dict(fits=len(cases),updates=sum(v['updates'] for v in cases),epochs=sum(v['epochs'] for v in cases),worker_seconds=sum(v['wall_seconds'] for v in cases),selected_minus1=sum(v['selected_epoch']==-1 for v in cases)),
        full_D44_research_campaign=dict(fits=6,updates=1110960,worker_seconds=20947.717270649,discarded_engineering_updates=4,unused_EM_not_checkpoint_ancestors=True),
        no_refitting_or_recalibration=True,NN_call_and_input_geometry_not_latency_or_FLOPs=True,report_source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'PROTOCOL_V02.json'))
    save(out/'COST_LEDGER.json',ledger)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'});colors=['#AAAAAA']*3+['#555555','#4477AA','#228833','#AA3377']
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for a,metric in zip(ax,['r','MSE']):
        vals=[float(next(x[metric] for x in rules if x['rule']==rule)) for rule in RULES];a.bar(range(7),vals,color=colors);a.axhline(vals[3],color='black',lw=1,ls='--');a.set_xticks(range(7),[r+'\n'+str(p['members'][r])+' experts' for r in RULES],rotation=15,ha='right',fontsize=8);a.set_ylabel('48-person macro '+metric);a.grid(axis='y',alpha=.2)
    fig.suptitle('Seven single systems on old exposed seen records; dashed=C6; correlation gains with worse overall MSE')
    fig.tight_layout();fig.savefig(out/'01_SEVEN_SYSTEMS.png');plt.close(fig)
    subjects=sorted({x['subject'] for x in pp});groups=sorted({x['group'] for x in ps});cc=['#4477AA','#228833','#AA3377'];fig,ax=plt.subplots(2,2,figsize=(14,8))
    for j,left in enumerate(NEW):
        people=[x for x in pp if x['left']==left and x['right']=='C6'];gg=[next(x for x in ps if x['left']==left and x['right']=='C6' and x['group']==g) for g in groups]
        for i,metric in enumerate(['delta_r','delta_MSE']):
            ax[i,0].plot(range(48),[float(next(x[metric] for x in people if x['subject']==s)) for s in subjects],'.-',color=cc[j],lw=.9,label=left)
            ax[i,1].bar(np.arange(5)+(j-1)*.24,[float(x[metric]) for x in gg],width=.24,color=cc[j],label=left)
    for i,metric in enumerate(['delta_r','delta_MSE']):
        for k in range(2):ax[i,k].axhline(0,color='grey');ax[i,k].set_ylabel('Fixed formula - C6 '+('r (higher better)' if i==0 else 'MSE (lower better)'));ax[i,k].grid(axis='y',alpha=.2)
        ax[i,1].set_xticks(range(5),[g+'\nn='+next(x['people'] for x in ps if x['group']==g) for g in groups],rotation=20,ha='right',fontsize=8)
    ax[0,0].legend(ncol=3,fontsize=8);ax[1,0].set_xticks(range(48),[s.replace('sub-','') for s in subjects],rotation=90,fontsize=7)
    fig.suptitle('All person/story counterexamples retained; people and content confounded, no new independent cohorts')
    fig.tight_layout();fig.savefig(out/'02_PEOPLE_AND_STORIES.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for a,key,label in zip(ax,['expert_members','NN_calls','input_points'],['Experts per target person','Componentwise full48 deployment NN calls','Input sample-times (different architectures)']):
        v=[x[key] for x in deployment];a.bar(range(7),v,color=colors);a.set_xticks(range(7),RULES,rotation=30,ha='right');a.set_ylabel(label);a.grid(axis='y',alpha=.2)
    fig.suptitle('Only E is newly inferred; T/W reused; full6/6/9 expert deployment cost is not equal-compute or latency')
    fig.tight_layout();fig.savefig(out/'03_DEPLOYMENT_COST.png');plt.close(fig)
    save(out/'COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),rules=rules,pairs=pairs,stories=stories,story_pairs=ps,rows=dict(DEPLOYMENT_GEOMETRY=7),ledger=ledger,
        new_NN=0,new_fits=0,new_calibration=0,scientific_waveform_arrays_decoded=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu))
    print(read(out/'COMPLETED.json'))
if __name__=='__main__':run()
