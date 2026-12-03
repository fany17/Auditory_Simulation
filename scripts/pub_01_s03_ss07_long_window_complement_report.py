"""D46 completion-gated scalar figures and raw-moment MSE identities. No waveform reads."""
import csv,hashlib,json,os,time
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_complement_20261204')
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
    out=ROOT/'report_v01';out.mkdir(exist_ok=False);p=read(ROOT/'PROTOCOL_V01.json');rules=table(ROOT/'RULES.csv');pairs=table(ROOT/'PAIR_SUMMARY.csv');stories=table(ROOT/'STORIES.csv');pp=table(ROOT/'PAIR_PEOPLE.csv');ps=table(ROOT/'PAIR_STORIES.csv');moments=table(ROOT/'MOMENTS.csv');raw=table(ROOT/'BLOCKS.csv')
    lookup={(b['rule'],b['record'],int(b['start'])):b for b in raw};weights=dict(T3=[0,1,0],W3=[0,0,1],E3=[1,0,0],C6=[0,.5,.5],ET6=[.5,.5,0],EW6=[.5,0,.5],ETW9=[1/3,1/3,1/3]);decomposition=[];maxdiff=0.
    # Only previously saved scalar sums; no predictions/target arrays or fitted coefficients.
    for m in moments:
        n=int(m['count']);labels=['e','t','w'];sy=float(m['sum_y']);yy=float(m['cross_y_y']);mu=np.array([(float(m['sum_'+x])-sy)/n for x in labels]);res=np.empty((3,3))
        for i,a in enumerate(labels):
            for j,b in enumerate(labels):
                key='cross_'+labels[min(i,j)]+'_'+labels[max(i,j)]
                res[i,j]=(float(m[key])-float(m['cross_'+a+'_y'])-float(m['cross_'+b+'_y'])+yy)/n
        for rule in RULES:
            w=np.array(weights[rule]);mse=float(w@res@w);diag=float(np.sum(w*w*np.diag(res)));cross=mse-diag;bias2=float((w@mu)**2);variance=mse-bias2
            actual=float(lookup[rule,m['record'],int(m['start'])]['MSE']);maxdiff=max(maxdiff,abs(mse-actual))
            assert np.isfinite([mse,diag,cross,bias2,variance]).all() and abs(mse-actual)<=1e-12
            decomposition.append(dict(rule=rule,subject=m['subject'],group=m['group'],record=m['record'],start=int(m['start']),samples=n,MSE_from_moments=mse,MSE_saved=actual,diagonal_residual_power=diag,cross_residual_power=cross,bias_squared=bias2,centered_residual_variance=variance))
    macro=[]
    fields=['MSE_from_moments','diagonal_residual_power','cross_residual_power','bias_squared','centered_residual_variance']
    for rule in RULES:
        rows=[x for x in decomposition if x['rule']==rule];by=[]
        for subject in sorted({x['subject'] for x in rows}):
            a=[x for x in rows if x['subject']==subject];by.append({k:float(np.mean([x[k] for x in a])) for k in fields})
        macro.append(dict(rule=rule,people=49,**{k:float(np.mean([x[k] for x in by])) for k in fields}))
    for m in macro:assert abs(m['MSE_from_moments']-float(next(x['MSE'] for x in rules if x['rule']==m['rule'])))<=1e-12
    csv_write(out/'MSE_DECOMPOSITION.csv',decomposition);csv_write(out/'MSE_DECOMPOSITION_MACRO.csv',macro)
    deployment=[dict(rule=r,expert_members=p['deployment_budget'][r]['members'],NN_calls=p['deployment_budget'][r]['calls'],input_points=p['deployment_budget'][r]['input_points'],components='+'.join(p['deployment_budget'][r]['components'])) for r in RULES];csv_write(out/'DEPLOYMENT_GEOMETRY.csv',deployment)
    ledger=dict(current_scientific_wall_seconds=done['wall_seconds'],current_CPU_seconds=done['CPU_seconds'],current_true_wait_seconds=e['wall_seconds'],current_maximum_RSS=done['maximum_RSS'],current_input_container_bytes=done['input_container_bytes'],current_arrays=99,
        current_NN=0,current_fits=0,current_new_calibration=0,current_weight_search=False,current_new_waveform_cache=False,post_waveform_reads=0,post_original_signal_or_target_reads=0,
        deployment_geometry=p['deployment_budget'],component_geometry=p['component_deployment_geometry'],inherited_E_shared_and_personal=p['training_cost_reference'],
        zero_current_NN_not_free_deployment=True,NN_call_and_input_geometry_not_latency_or_FLOPs=True,
        raw_moment_MSE_identity_max_abs=maxdiff,report_source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'))
    save(out/'COST_LEDGER.json',ledger)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'});colors=['#AAAAAA']*3+['#555555','#4477AA','#228833','#AA3377']
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for a,metric in zip(ax,['r','MSE']):
        vals=[float(next(x[metric] for x in rules if x['rule']==rule)) for rule in RULES];a.bar(range(7),vals,color=colors);a.axhline(vals[3],color='black',lw=1,ls='--');a.set_xticks(range(7),[r+'\n'+str(p['members'][r])+' experts' for r in RULES],rotation=15,ha='right',fontsize=8);a.set_ylabel('49-person macro '+metric);a.grid(axis='y',alpha=.2)
    fig.suptitle('Seven single systems on old development VAL; dashed=C6; all3 fixed additions improve both overall metrics')
    fig.tight_layout();fig.savefig(out/'01_SEVEN_SYSTEMS.png');plt.close(fig)
    subjects=sorted({x['subject'] for x in pp});groups=sorted({x['group'] for x in ps});cc=['#4477AA','#228833','#AA3377'];fig,ax=plt.subplots(2,2,figsize=(14,8))
    for j,left in enumerate(NEW):
        people=[x for x in pp if x['left']==left and x['right']=='C6'];gg=[next(x for x in ps if x['left']==left and x['right']=='C6' and x['group']==g) for g in groups]
        for i,metric in enumerate(['delta_r','delta_MSE']):
            ax[i,0].plot(range(49),[float(next(x[metric] for x in people if x['subject']==s)) for s in subjects],'.-',color=cc[j],lw=.9,label=left)
            ax[i,1].bar(np.arange(5)+(j-1)*.24,[float(x[metric]) for x in gg],width=.24,color=cc[j],label=left)
    for i,metric in enumerate(['delta_r','delta_MSE']):
        for k in range(2):ax[i,k].axhline(0,color='grey');ax[i,k].set_ylabel('Fixed formula - C6 '+('r (higher better)' if i==0 else 'MSE (lower better)'));ax[i,k].grid(axis='y',alpha=.2)
        ax[i,1].set_xticks(range(5),[g+'\nn='+next(x['people'] for x in ps if x['group']==g) for g in groups],rotation=20,ha='right',fontsize=8)
    ax[0,0].legend(ncol=3,fontsize=8);ax[1,0].set_xticks(range(49),[s.replace('sub-','') for s in subjects],rotation=90,fontsize=7)
    fig.suptitle('All person/story counterexamples retained; people and content confounded, no new independent cohorts')
    fig.tight_layout();fig.savefig(out/'02_PEOPLE_AND_STORIES.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5));mixed=['C6','ET6','EW6','ETW9']
    for field,col,label in [('diagonal_residual_power','#4477AA','Diagonal terms'),('cross_residual_power','#CC6677','Cross terms'),('MSE_from_moments','black','Total MSE')]:ax[0].plot(range(4),[next(x[field] for x in macro if x['rule']==r) for r in mixed],'o-',color=col,label=label)
    bias=[next(x['bias_squared'] for x in macro if x['rule']==r) for r in mixed];var=[next(x['centered_residual_variance'] for x in macro if x['rule']==r) for r in mixed]
    ax[1].bar(range(4),bias,color='#EEAA33',label='Squared block residual bias');ax[1].bar(range(4),var,bottom=bias,color='#4477AA',label='Centered block residual variance')
    for a in ax:a.set_xticks(range(4),mixed);a.set_ylabel('Macro MSE contributions (same person weighting)');a.grid(axis='y',alpha=.2);a.legend(loc='upper center',bbox_to_anchor=(.5,-.18),fontsize=8,frameon=False)
    fig.suptitle('Raw scalar error identities only: shared -target can dominate cross terms; no learnable EEG mechanism claim')
    fig.tight_layout();fig.savefig(out/'03_MSE_ALGEBRA.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for a,key,label in zip(ax,['expert_members','NN_calls','input_points'],['Experts per target person','Componentwise full49 deployment NN calls','Input sample-times (different architectures)']):
        v=[x[key] for x in deployment];a.bar(range(7),v,color=colors);a.set_xticks(range(7),RULES,rotation=30,ha='right');a.set_ylabel(label);a.grid(axis='y',alpha=.2)
    fig.suptitle('Current diagnostic uses0NN; future6/6/9 expert deployment is not free or equal-compute; no latency measured')
    fig.tight_layout();fig.savefig(out/'04_DEPLOYMENT_COST.png');plt.close(fig)
    save(out/'COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),rules=rules,pairs=pairs,stories=stories,story_pairs=ps,rows=dict(MSE_DECOMPOSITION=len(decomposition),MSE_DECOMPOSITION_MACRO=7,DEPLOYMENT_GEOMETRY=7),ledger=ledger,
        MSE_algebra_max_abs=maxdiff,new_NN=0,new_fits=0,new_calibration=0,scientific_waveform_arrays_decoded=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu))
    print(read(out/'COMPLETED.json'))
if __name__=='__main__':run()
