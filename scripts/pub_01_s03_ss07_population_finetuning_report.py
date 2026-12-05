"""D43 completion-gated scalar tables and figures; never loads EEG, weights or wave caches."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_population_finetuning_20261203')
OLD=ROOT.parent/'s03_seawave_seen_reference_20261106'
SEEDS=[1024,2026,31415]
STATES=['MINUS1','SELECTED','FINAL']

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def csv_write(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def extinct(ident):
    p=Path('/proc')/str(ident['PID'])/'stat'
    try:return int(p.read_text().rsplit(')',1)[1].split()[19])!=ident['startticks']
    except FileNotFoundError:return True

def gate():
    p=read(ROOT/'PROTOCOL_V02.json');comp=read(ROOT/'COMPLETED.json');ex=read(ROOT/'SUPERVISOR_EXIT_000.json')
    assert comp['passed'] and comp['seeds']==SEEDS and comp['protocol_sha256']==sha(ROOT/'PROTOCOL_V02.json')
    assert read(ROOT/'EXIT.json')['exit_code']==ex['exit_code']==0 and ex['all_true_Popen_wait']
    assert extinct(read(ROOT/'PROCESS.json'))
    result=[]
    for seed in SEEDS:
        f=ROOT/'fits'/f'seed{seed}';v=read(f/'COMPLETED.json');attempt=read(f/'attempts/000/EXIT.json')
        assert v['passed'] and v['seed']==seed and v['protocol_sha256']==comp['protocol_sha256']
        assert attempt['exit_code']==0 and attempt['true_Popen_wait'] and all(attempt[k]==v['process'][k] for k in ['PID','UID','startticks']) and extinct(v['process'])
        assert len(v['attempts'])==1 and not v['attempts'][0]['resume']
        assert v['updates']==v['complete_epochs']*501680 and v['next_step']==0 and v['last_completed_epoch']==v['complete_epochs']-1
        assert len(v['accessed_records'])==475 and v['record_read_count']==475+49*v['VAL_passes']
        result.append(v)
    assert sum(v['updates'] for v in result)==comp['updates']<=p['scientific_update_cap']
    assert sum(v['VAL_calls'] for v in result)==comp['VAL_calls']<=p['validation']['calls_cap']
    return p,result

def run():
    p,costs=gate();wall=time.monotonic();cpu=time.process_time()
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report_v01';out.mkdir(exist_ok=False)
    inv=read(OLD/'INVENTORY.json');metadata={r['record']:r for r in inv['phase_records']['val']};people_meta={r['subject']:r for r in metadata.values()}
    macro=[];people=[];blocks=[];groups=[];strata=[];epochs=[];paired=[];identities=[];server_assets=[]
    raw={}
    for c in costs:
        seed=c['seed'];f=ROOT/'fits'/f'seed{seed}';h=[read(q) for q in sorted(f.glob('EPOCH_*.json'))]
        assert len(h)==c['complete_epochs'] and [x['epoch'] for x in h]==list(range(len(h)))
        # Check scalar-record selection boundary, not a substitute for independent state audit.
        best=read(f/'MINUS1_VAL.json')['r'];selected=-1;stale=0
        for x in h:
            if x['r']>best:best=x['r'];selected=x['epoch'];stale=0
            else:stale+=1
            assert x['stale']==stale and x['selected_epoch']==selected
            assert x['updates']==(x['epoch']+1)*501680
        assert selected==c['selected_epoch'] and abs(best-c['selected_r'])<1e-15
        for state in STATES:
            a=read(f/(state+'_VAL.json'));raw[seed,state]=a
            assert len(a['people'])==49 and len(a['blocks'])==752
            assert abs(float(np.mean([x['r'] for x in a['people']]))-a['r'])<1e-12
            macro.append(dict(seed=seed,state=state,epoch=-1 if state=='MINUS1' else c['selected_epoch'] if state=='SELECTED' else c['last_completed_epoch'],r=a['r'],MSE=a['MSE']))
            for b in a['blocks']:
                m=metadata[b['record']];blocks.append(dict(seed=seed,state=state,story=m['story'],**b))
            for x in a['people']:
                m=people_meta[x['subject']];people.append(dict(seed=seed,state=state,story=m['story'],source_family=m['source_family'],**x))
            for story in sorted({m['story'] for m in metadata.values()}):
                subset=[x for x in a['people'] if people_meta[x['subject']]['story']==story]
                groups.append(dict(seed=seed,state=state,story=story,people=len(subset),r=float(np.mean([x['r'] for x in subset])),MSE=float(np.mean([x['MSE'] for x in subset]))))
            for label,matched in [('TRAIN_family',True),('unseen_family',False)]:
                subset=[x for x in a['people'] if (people_meta[x['subject']]['source_family'] in inv['train_source_families'])==matched]
                strata.append(dict(seed=seed,state=state,stratum=label,people=len(subset),r=float(np.mean([x['r'] for x in subset])),MSE=float(np.mean([x['MSE'] for x in subset]))))
        for x in [dict(epoch=-1,updates=0,windows=0,target_presentations=0,train_objective=None,r=raw[seed,'MINUS1']['r'],MSE=raw[seed,'MINUS1']['MSE'],stale=0,selected_epoch=-1,VAL_calls=752,VAL_input_points=3109389,worker_seconds=None)]+h:epochs.append(dict(seed=seed,**x))
        initial={x['subject']:x for x in raw[seed,'MINUS1']['people']}
        for x in raw[seed,'FINAL']['people']:
            y=initial[x['subject']];m=people_meta[x['subject']]
            paired.append(dict(seed=seed,subject=x['subject'],story=m['story'],initial_r=y['r'],final_r=x['r'],delta_r=x['r']-y['r'],initial_MSE=y['MSE'],final_MSE=x['MSE'],delta_MSE=x['MSE']-y['MSE']))
        bridge=read(f/'BASELINE_BRIDGE.json');bridge.pop('checks')
        identities.append(dict(seed=seed,process=c['process'],exit=read(f/'attempts/000/EXIT.json'),baseline_bridge=bridge,selected_epoch=c['selected_epoch'],initial_sha256=c['initial_sha256'],selected_sha256=c['selected_sha256'],FINAL_sha256=c['final_sha256'],CURRENT_sha256=c['CURRENT_sha256']))
        for name,key in [('CURRENT.pt','CURRENT_sha256'),('SELECTED.pt','selected_sha256'),('FINAL.pt','final_sha256')]:
            q=f/name;server_assets.append(dict(path=str(q),bytes=q.stat().st_size,sha256=c[key],identity_source='Production COMPLETED; not rehashed/redecoded by scalar report',server_only=True))
        for state in ['SELECTED','FINAL']:
            v=read(f/(state+'_CACHE.json'));q=f/v['name'];assert q.stat().st_size==v['bytes']
            server_assets.append(dict(path=str(q),bytes=v['bytes'],sha256=v['sha256'],state=state,seed=seed,identity_source='Production cache manifest; not array decoded',server_only=True))
    means=[]
    for state in STATES:means.append(dict(state=state,r=float(np.mean([x['r'] for x in macro if x['state']==state])),MSE=float(np.mean([x['MSE'] for x in macro if x['state']==state]))))
    pairmean=[]
    for subject in sorted(people_meta):
        r=[x for x in paired if x['subject']==subject]
        pairmean.append(dict(subject=subject,story=people_meta[subject]['story'],**{k:float(np.mean([x[k] for x in r])) for k in ['initial_r','final_r','delta_r','initial_MSE','final_MSE','delta_MSE']}))
    pairsummary=[]
    for seed in SEEDS+['seed_mean']:
        rows=pairmean if seed=='seed_mean' else [x for x in paired if x['seed']==seed]
        pairsummary.append(dict(seed=seed,people=49,delta_r=float(np.mean([x['delta_r'] for x in rows])),delta_MSE=float(np.mean([x['delta_MSE'] for x in rows])),
            positive_r=sum(x['delta_r']>0 for x in rows),negative_r=sum(x['delta_r']<0 for x in rows),positive_MSE=sum(x['delta_MSE']>0 for x in rows),negative_MSE=sum(x['delta_MSE']<0 for x in rows)))
    group_pairs=[]
    for seed in SEEDS:
        for story in sorted({x['story'] for x in groups}):
            a=next(x for x in groups if x['seed']==seed and x['story']==story and x['state']=='MINUS1');b=next(x for x in groups if x['seed']==seed and x['story']==story and x['state']=='FINAL')
            group_pairs.append(dict(seed=seed,story=story,people=a['people'],delta_r=b['r']-a['r'],delta_MSE=b['MSE']-a['MSE']))
    oldcost=[x for x in read(OLD/'report01/FIT_COSTS.json') if x['stage']=='initial']
    ledger=dict(new_updates=sum(c['updates'] for c in costs),new_epochs=sum(c['complete_epochs'] for c in costs),new_train_windows=sum(c['train_windows'] for c in costs),
        new_target_and_EEG_presentations_each=sum(c['target_presentations'] for c in costs),new_VAL_passes=sum(c['VAL_passes'] for c in costs),
        new_VAL_calls=sum(c['VAL_calls'] for c in costs),new_VAL_input_points=sum(c['VAL_input_points'] for c in costs),
        new_worker_seconds=sum(c['wall_seconds'] for c in costs),new_CPU_seconds=sum(c['CPU_seconds'] for c in costs),
        new_true_wait_worker_seconds=sum(x['exit']['wall_seconds'] for x in identities),queue_seconds=read(ROOT/'SUPERVISOR_EXIT_000.json')['wall_seconds'],
        checkpoint_cumulative_bytes_written=sum(c['checkpoint_bytes_written'] for c in costs),checkpoint_write_seconds=sum(c['checkpoint_write_seconds'] for c in costs),
        inherited_initial_updates=sum(x['actual']['optimizer_updates'] for x in oldcost),inherited_selected_prefix_updates=sum(x['used_prefix']['optimizer_updates'] for x in oldcost),
        inherited_initial_worker_seconds=sum(x['committed_elapsed_seconds'] for x in oldcost),inherited_initial_CPU_seconds=sum(x['committed_CPU_seconds'] for x in oldcost),
        actual_record_views=sum(c['record_read_count'] for c in costs),complete_access_records_each=475,attempts_each=1,resumes=0,uncommitted_optimizer_updates=0,
        actual_checkpoint_max_bytes=max(c['CURRENT_bytes'] for c in costs),maximum_GPU_reserved=max(c['maximum_CUDA'] for c in costs),maximum_RSS=max(c['maximum_RSS'] for c in costs),
        root_bytes=sum(q.stat().st_size for q in ROOT.rglob('*') if q.is_file()),scientific_updates_hard_cap=p['scientific_update_cap'],
        wall_intervals_overlap=True,worker_wall_not_equal_GPU_active_time=True,pure_real_optimizer_updates=0,old_test_reads=0,external_reads=0,
        source_FIT_COSTS_sha256=sha(OLD/'report01/FIT_COSTS.json'))
    tables=dict(MACRO=macro,MEAN=means,PEOPLE=people,BLOCKS=blocks,GROUPS=groups,STRATA=strata,EPOCHS=epochs,PAIR_PEOPLE=paired,PAIR_PEOPLE_MEAN=pairmean,PAIR_SUMMARY=pairsummary,GROUP_PAIRS=group_pairs)
    for name,rows in tables.items():csv_write(out/(name+'.csv'),rows)
    save(out/'COST_LEDGER.json',ledger);save(out/'IDENTITY_EXIT_BASELINE.json',identities);save(out/'SERVER_ONLY_ASSETS.json',server_assets)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'})
    colors=['#4477AA','#CC6677','#228833']
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for k,metric in enumerate(['r','MSE']):
        for j,seed in enumerate(SEEDS):
            v=[next(x[metric] for x in macro if x['seed']==seed and x['state']==st) for st in STATES]
            ax[k].plot(range(3),v,'o-',color=colors[j],label=str(seed))
        ax[k].set_xticks(range(3),['Initial (-1)','Selected','Last (epoch4)']);ax[k].set_ylabel('49-person macro '+metric);ax[k].grid(alpha=.2)
    ax[0].legend(title='Seed',loc='lower left');fig.suptitle('All three selected checkpoints fall back to initial; MSE is not the selection metric')
    fig.tight_layout();fig.savefig(out/'01_INITIAL_SELECTED_FINAL.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for j,seed in enumerate(SEEDS):
        h=[x for x in epochs if x['seed']==seed]
        for k,metric in enumerate(['r','MSE']):ax[k].plot([x['epoch'] for x in h],[x[metric] for x in h],'o-',color=colors[j],label=str(seed))
        ht=h[1:];ax[2].plot([x['epoch'] for x in ht],[x['train_objective'] for x in ht],'o-',color=colors[j])
    for k in range(3):ax[k].set_xlabel('Epoch (-1 = initial)');ax[k].grid(alpha=.2)
    ax[0].set_ylabel('VAL macro r');ax[1].set_ylabel('VAL macro MSE');ax[2].set_ylabel('Online TRAIN mixed objective');ax[0].legend(title='Seed')
    fig.suptitle('Five legal non-improving epochs; online objective is not fixed-weight TRAIN rescoring')
    fig.tight_layout();fig.savefig(out/'02_TRAJECTORIES.png');plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(14,7),sharex=True);names=sorted(people_meta)
    for j,seed in enumerate(SEEDS):
        rows={x['subject']:x for x in paired if x['seed']==seed}
        for k,metric in enumerate(['delta_r','delta_MSE']):ax[k].plot(range(49),[rows[x][metric] for x in names],'.-',color=colors[j],alpha=.65,lw=.8,label=str(seed))
    for k,metric in enumerate(['delta_r','delta_MSE']):
        ax[k].plot(range(49),[x[metric] for x in pairmean],color='black',lw=2,label='Seed-mean per person');ax[k].axhline(0,color='grey',lw=1);ax[k].grid(alpha=.2)
    ax[0].set_ylabel('Last - initial r (higher is better)');ax[1].set_ylabel('Last - initial MSE (lower is better)')
    ax[1].set_xticks(range(49),[x.replace('sub-','') for x in names],rotation=90,fontsize=7);ax[1].set_xlabel('Participant (same49 across seeds)');ax[0].legend(ncol=4)
    fig.suptitle('Last checkpoint paired changes: person-level exceptions are retained')
    fig.tight_layout();fig.savefig(out/'03_PAIRED_PEOPLE.png');plt.close(fig)
    stories=sorted({x['story'] for x in groups});fig,ax=plt.subplots(2,2,figsize=(13,8))
    for j,seed in enumerate(SEEDS):
        gp=[next(x for x in group_pairs if x['seed']==seed and x['story']==st) for st in stories]
        for k,m in enumerate(['delta_r','delta_MSE']):ax[0,k].bar(np.arange(len(stories))+(j-1)*.24,[x[m] for x in gp],width=.24,color=colors[j],label=str(seed))
    for k in range(2):
        ax[0,k].axhline(0,color='grey',lw=1);ax[0,k].set_xticks(range(len(stories)),[st+'\nn='+str(next(x['people'] for x in groups if x['story']==st)) for st in stories],rotation=20,ha='right',fontsize=8)
    ax[0,0].set_ylabel('Last - initial macro r');ax[0,1].set_ylabel('Last - initial macro MSE');ax[0,0].legend(title='Seed')
    ax[1,0].bar(['Inherited initial\nworker sum','New FT\nworker sum','New FT\nqueue elapsed'],[ledger['inherited_initial_worker_seconds']/3600,ledger['new_worker_seconds']/3600,ledger['queue_seconds']/3600],color=['#999999','#4477AA','#228833'])
    ax[1,0].set_ylabel('Hours (different overlapping intervals)')
    ax[1,1].bar(['Historical FT\nmax projection','Actual5 epochs\nworker sum'],[193.99028976183456,ledger['new_worker_seconds']/3600],color=['#BBBBBB','#4477AA']);ax[1,1].set_ylabel('Worker hours; projection was not ETA')
    fig.suptitle('Five story groups confound person and content; costs include inherited training')
    fig.tight_layout();fig.savefig(out/'04_GROUPS_AND_COST.png');plt.close(fig)
    summary=dict(passed=True,means=means,paired=pairsummary,group_pairs=group_pairs,selected_minus1=sum(c['selected_epoch']==-1 for c in costs),
        last_epoch=c['last_completed_epoch'],ledger=ledger,rows={n:len(v) for n,v in tables.items()},
        source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'PROTOCOL_V02.json'),NN=0,new_optimizer_updates=0,arrays_decoded=0,
        wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,independent_audit_claimed=False)
    save(out/'COMPLETED.json',summary);print(json.dumps(summary))
if __name__=='__main__':run()
