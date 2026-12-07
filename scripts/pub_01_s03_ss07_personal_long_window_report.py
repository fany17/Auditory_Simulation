"""D45 complete-matrix scalar postprocessing; no tensor, signal or coefficient decoding."""
import csv,hashlib,json,os,time
from pathlib import Path
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_long_window_20261204')
BASE=ROOT.parent;D44=BASE/'s03_long_window_joint_acoustics_20261203';D30=BASE/'s03_fixed_fusion_diagnostic_20261130';D39=BASE/'s03_fixed_multiseed_waveform_20261203'
SEEDS=[1024,2026,31415]
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def write_csv(p,values):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in values for k in row)));w.writeheader();w.writerows(values)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gate():
    for n in ['COMPLETED.json','EXIT.json','SUPERVISOR_EXIT.json','FINALIZE_EXIT.json']:assert (ROOT/n).is_file(),'All147 complete trueEXIT gate'
    d=read(ROOT/'COMPLETED.json');assert d['passed'] and d['fits']==147 and d['all_true_Popen_wait']
    assert read(ROOT/'EXIT.json')['exit_code']==read(ROOT/'FINALIZE_EXIT.json')['exit_code']==read(ROOT/'SUPERVISOR_EXIT.json')['exit_code']==0
    assert read(ROOT/'FINALIZE_EXIT.json')['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['all_true_Popen_wait']
    assert not (Path('/proc')/str(read(ROOT/'PROCESS.json')['PID'])).exists(),'Original parent has exited'
    return d,read(ROOT/'PROTOCOL_V01.json')
def run():
    done,p=gate();begin=time.monotonic();cpu=time.process_time();os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report_v01';out.mkdir(exist_ok=False)
    def mean(rows,k):return float(np.mean([float(x[k]) for x in rows]))
    cases=[];epochs=[];hist={};identities=[];assets=[];metadata={};personal={};initial={};final={}
    for seed in SEEDS:
        for subject in p['subjects']:
            folder=ROOT/'fits'/f'{seed}_{subject}';c=read(folder/'COMPLETED.json');e=read(folder/'EXIT.json')
            assert c['passed'] and c['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json') and e['exit_code']==0 and e['true_Popen_wait'] and all(e[k]==c['process'][k] for k in ['PID','UID','startticks'])
            assert not (Path('/proc')/str(e['PID'])).exists()
            assert c['updates']==c['epochs']*p['per_subject'][subject]['updates'] and c['windows']==c['epochs']*p['per_subject'][subject]['windows']
            assert c['last_completed_epoch']==c['epochs']-1 and c['next_step']==p['per_subject'][subject]['updates']
            a=read(folder/'MINUS1_METRICS.json');b=read(folder/'SELECTED_METRICS.json');z=read(folder/'FINAL_METRICS.json');initial[seed,subject]=a;personal[seed,subject]=b;final[seed,subject]=z
            sample=a['raw']['fused']['blocks'][0];metadata[subject]=dict(story=sample['story'],source_family=sample['source_family'])
            h=[dict(epoch=-1,r=a['raw']['fused']['r'],fixed_MSE=a['fixed_fused']['MSE'],updates=0)];best=h[0]['r'];selected=-1;stale=0
            for i in range(c['epochs']):
                row=read(folder/f'EPOCH_{i:03}.json')
                if row['r']>best:best=row['r'];selected=i;stale=0
                else:stale+=1
                assert (row['best_epoch'],row['stale'])==(selected,stale)
                flat={k:v for k,v in row.items() if not isinstance(v,dict)}
                for name in ['branch_r','branch_raw_MSE','validation']:
                    flat.update({name+'_'+k:v for k,v in row[name].items()})
                epochs.append(dict(seed=seed,subject=subject,**flat));h.append(row)
            assert selected==c['selected_epoch'] and best==c['selected_r'];hist[seed,subject]=h
            bridge=read(folder/'BASELINE_BRIDGE.json');assert bridge['passed'] and bridge['new_NN']==0
            assert max(v for x in bridge['max_abs'].values() for v in x.values())<=1e-12
            cases.append(dict(**{k:v for k,v in c.items() if k not in ['process','actual_records','validation']},Popen_wait_seconds=e['wall_seconds'],**{'VAL_'+k:v for k,v in c['validation'].items()}))
            identities.append(dict(seed=seed,subject=subject,process=c['process'],exit=e,baseline_max_abs=bridge['max_abs'],initial_sha256=c['initial_sha256'],selected_sha256=c['selected_sha256'],final_sha256=c['final_sha256'],CURRENT_sha256=c['CURRENT_sha256']))
            for name,key in [('CURRENT.pt','CURRENT_sha256'),('SELECTED.pt','selected_sha256'),('FINAL.pt','final_sha256')]:assets.append(dict(seed=seed,subject=subject,path=str(folder/name),bytes=(folder/name).stat().st_size,sha256=c[key],server_only=True,identity_source='Production receipt; not redecoded or rehashed'))
            for state in ['SELECTED','FINAL']:
                m=read(folder/(state+'_CACHE.json'));assert (folder/m['name']).stat().st_size==m['bytes'];assets.append(dict(m,state=state,path=str(folder/m['name']),server_only=True))
    macro=table(ROOT/'RULES.csv');people=table(ROOT/'PEOPLE.csv');blocks=table(ROOT/'BLOCKS.csv');groups=table(ROOT/'GROUPS.csv')
    assert len(macro)==36 and len(people)==1764 and len(blocks)==27072 and len(groups)==180
    em=read(ROOT/'PERSONAL_E3_METRICS.json');macro.append(dict(seed='single_system',state='PERSONAL_E3',head='fixed_fused',r=em['r'],MSE=em['MSE']))
    people.extend(dict(seed='single_system',state='PERSONAL_E3',head='fixed_fused',**x) for x in em['people'])
    for b in em['blocks']:blocks.append(dict(seed='single_system',state='PERSONAL_E3',**{k:v for k,v in b.items() if k!='head'},head='fixed_fused'))
    for story in sorted({x['story'] for x in em['blocks']}):
        pp=[x for x in em['people'] if metadata[x['subject']]['story']==story];groups.append(dict(seed='single_system',state='PERSONAL_E3',head='fixed_fused',story=story,people=len(pp),r=mean(pp,'r'),MSE=mean(pp,'MSE')))
    tw=table(D30/'PEOPLE.csv');c6=table(D39/'PEOPLE.csv');shared=read(D44/'L_E_3SEED_METRICS.json');refs=[];pair=[]
    for seed in SEEDS:
        for subject in p['subjects']:
            ours=personal[seed,subject];base=initial[seed,subject]
            for name,source in [('SHARED_E',None),('T_PERSONAL','T'),('W_PERSONAL','W')]:
                if source:
                    rows=[x for x in tw if x['rule']==source+str(seed) and x['subject']==subject];assert len(rows)==1 and rows[0]['story']==metadata[subject]['story'];rr=float(rows[0]['r']);mm=float(rows[0]['MSE'])
                else:rr=base['raw']['fused']['r'];mm=base['fixed_fused']['MSE']
                refs.append(dict(reference=name,seed=seed,subject=subject,**metadata[subject],r=rr,MSE=mm))
                pair.append(dict(reference=name,seed=seed,subject=subject,**metadata[subject],delta_r=ours['raw']['fused']['r']-rr,delta_MSE=ours['fixed_fused']['MSE']-mm))
    pairsummary=[];pairmean=[];grouppair=[]
    for ref in ['SHARED_E','T_PERSONAL','W_PERSONAL']:
        for subject in p['subjects']:
            a=[x for x in pair if x['reference']==ref and x['subject']==subject];pairmean.append(dict(reference=ref,seed='seed_mean',subject=subject,**metadata[subject],delta_r=mean(a,'delta_r'),delta_MSE=mean(a,'delta_MSE')))
        for seed in SEEDS+['seed_mean']:
            a=[x for x in (pairmean if seed=='seed_mean' else pair) if x['reference']==ref and x['seed']==seed]
            pairsummary.append(dict(reference=ref,seed=seed,people=49,delta_r=mean(a,'delta_r'),delta_MSE=mean(a,'delta_MSE'),positive_r=sum(x['delta_r']>0 for x in a),negative_r=sum(x['delta_r']<0 for x in a),lower_MSE=sum(x['delta_MSE']<0 for x in a),higher_MSE=sum(x['delta_MSE']>0 for x in a)))
            for story in sorted({x['story'] for x in a}):
                pp=[x for x in a if x['story']==story];grouppair.append(dict(reference=ref,seed=seed,story=story,people=len(pp),delta_r=mean(pp,'delta_r'),delta_MSE=mean(pp,'delta_MSE')))
    epairs=[]
    for subject in p['subjects']:
        ours=next(x for x in em['people'] if x['subject']==subject)
        for ref in ['SHARED_E3','C6']:
            if ref=='SHARED_E3':a=next(x for x in shared['people'] if x['subject']==subject)
            else:
                subset=[x for x in c6 if x['support']=='FULL' and x['rule']=='C6' and x['subject']==subject];assert len(subset)==1;a=subset[0]
            epairs.append(dict(reference=ref,subject=subject,**metadata[subject],delta_r=float(ours['r'])-float(a['r']),delta_MSE=float(ours['MSE'])-float(a['MSE'])))
    esummary=[]
    for ref in ['SHARED_E3','C6']:
        a=[x for x in epairs if x['reference']==ref];esummary.append(dict(reference=ref,people=49,delta_r=mean(a,'delta_r'),delta_MSE=mean(a,'delta_MSE'),positive_r=sum(x['delta_r']>0 for x in a),negative_r=sum(x['delta_r']<0 for x in a),lower_MSE=sum(x['delta_MSE']<0 for x in a),higher_MSE=sum(x['delta_MSE']>0 for x in a)))
    means=[]
    for state in ['MINUS1','SELECTED','FINAL']:
        for head in ['fused','local','context','fixed_fused']:
            a=[x for x in macro if x['state']==state and x['head']==head];means.append(dict(method=state+'_'+head,seed_rows=3,r=mean(a,'r'),MSE=mean(a,'MSE')))
    for ref in ['T_PERSONAL','W_PERSONAL']:
        a=[x for x in refs if x['reference']==ref];means.append(dict(method=ref,seed_rows=3,r=mean(a,'r'),MSE=mean(a,'MSE')))
    oldc=[x for x in c6 if x['support']=='FULL' and x['rule']=='C6'];assert len(oldc)==49
    for name,a in [('SHARED_E3',shared),('PERSONAL_E3',em),('C6',dict(r=mean(oldc,'r'),MSE=mean(oldc,'MSE')))]:means.append(dict(method=name,seed_rows=1,r=a['r'],MSE=a['MSE']))
    used_shared=[read(D44/'fits'/f'L_E_seed{seed}'/'COMPLETED.json') for seed in SEEDS];campaign=read(D44/'report_v01/COST_LEDGER.json')
    ledger=dict(new_updates=done['updates'],new_epochs=done['epochs'],new_train_windows=done['windows'],new_train_points=done['target_points'],selected_minus1=done['selected_minus1'],new_worker_seconds=sum(x['wall_seconds'] for x in cases),new_CPU_seconds=sum(x['CPU_seconds'] for x in cases),Popen_wait_seconds=sum(x['Popen_wait_seconds'] for x in cases),queue_seconds=read(ROOT/'SUPERVISOR_EXIT.json')['wall_seconds'],
        validation={k:sum(x['VAL_'+k] for x in cases) for k in ['records','calls','windows','input_points']},checkpoint_bytes=sum(x['checkpoint_bytes'] for x in cases),checkpoint_seconds=sum(x['checkpoint_seconds'] for x in cases),root_bytes_before_report=sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file()),
        maximum_RSS=max(x['maximum_RSS'] for x in cases),maximum_CUDA_reserved=max(x['maximum_CUDA_reserved'] for x in cases),
        inherited_used_shared_updates=sum(x['updates'] for x in used_shared),inherited_used_shared_worker_seconds=sum(x['wall_seconds'] for x in used_shared),inherited_used_shared_CPU_seconds=sum(x['CPU_seconds'] for x in used_shared),inherited_used_shared_TRAIN_calibration_seconds=sum(x['TRAIN_calibration']['wall_seconds'] for x in used_shared),
        whole_D44_campaign_updates=campaign['updates'],whole_D44_campaign_worker_seconds=campaign['worker_seconds'],whole_D44_engineering_discarded_updates=4,
        inherited_shared_cost_includes_calibration=True,new_calibrations=0,new_real_engineering_updates=0,new_baseline_NN=0,postprocessor_NN=0,postprocessor_optimizer=0,postprocessor_signal_or_tensor_decodes=0,old_test_reads=0,external_reads=0,
        reference_sources={str(x):sha(x) for x in [D30/'PEOPLE.csv',D39/'PEOPLE.csv',D44/'L_E_3SEED_METRICS.json']})
    tables=dict(MACRO=macro,MEAN=means,PEOPLE=people,BLOCKS=blocks,GROUPS=groups,EPOCHS=epochs,CASES=cases,REFERENCE_PEOPLE=refs,PAIR_PEOPLE=pair,PAIR_PEOPLE_MEAN=pairmean,PAIR_SUMMARY=pairsummary,GROUP_PAIRS=grouppair,ENSEMBLE_PAIRS=epairs,ENSEMBLE_SUMMARY=esummary)
    for name,values in tables.items():write_csv(out/(name+'.csv'),values)
    save(out/'COST_LEDGER.json',ledger);save(out/'IDENTITY_EXIT.json',identities);save(out/'SERVER_ONLY_ASSETS.json',assets)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'});colors=['#4477AA','#CC6677','#228833']
    show=['MINUS1_fixed_fused','SELECTED_fixed_fused','T_PERSONAL','W_PERSONAL','SHARED_E3','PERSONAL_E3','C6'];labels=['Shared E\nmean3 scores','Personal E\nmean3 scores','Personal T\nmean3 scores','Personal W\nmean3 scores','Shared E3\n1 system','Personal E3\n1 system','C6\n1 system']
    fig,ax=plt.subplots(1,2,figsize=(14,4))
    for a,k in zip(ax,['r','MSE']):
        a.bar(range(7),[next(x[k] for x in means if x['method']==m) for m in show],color=['#88CCEE','#4477AA','#228833','#CC6677','#999999','#AA3377','#777777']);a.set_xticks(range(7),labels,rotation=20,ha='right',fontsize=8);a.set_ylabel('49-person macro '+k)
    fig.suptitle('Fixed TRAIN-affine fused metrics;1/3/6 experts and different time permissions are disclosed');fig.tight_layout();fig.savefig(out/'01_PERFORMANCE.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for a,seed in zip(ax,SEEDS):
        for subject in p['subjects']:
            h=hist[seed,subject];base=h[0]['r'];a.plot([x['epoch'] for x in h],[x['r']-base for x in h],lw=.7,alpha=.25,color='#4477AA');sel=next(x for x in cases if x['seed']==seed and x['subject']==subject)['selected_epoch'];v=next(x for x in h if x['epoch']==sel);a.scatter([sel],[v['r']-base],s=10,color='#AA3377')
        a.axhline(0,color='grey');a.set_xlabel('Completed epoch (-1 cached baseline)');a.set_title(str(seed));a.grid(alpha=.2)
    ax[0].set_ylabel('Own r minus own shared baseline');fig.suptitle('All147 trajectories; -1 protection is a selection floor, not unbiased generalization');fig.tight_layout();fig.savefig(out/'02_ALL_TRAJECTORIES.png');plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(14,7),sharex=True)
    for j,ref in enumerate(['SHARED_E','T_PERSONAL','W_PERSONAL']):
        for a,k in zip(ax,['delta_r','delta_MSE']):a.plot(range(49),[next(x[k] for x in pairmean if x['reference']==ref and x['subject']==subject) for subject in p['subjects']],'.-',lw=1,color=colors[j],label=ref)
    for a in ax:a.axhline(0,color='grey');a.grid(alpha=.2)
    ax[0].set_ylabel('Personal E - reference r');ax[1].set_ylabel('Personal E - reference fixed MSE');ax[0].legend(ncol=3);ax[1].set_xticks(range(49),[s.replace('sub-','') for s in p['subjects']],rotation=90,fontsize=7);fig.suptitle('Per-person seed-mean scalar differences; no person selection or waveform averaging here');fig.tight_layout();fig.savefig(out/'03_PEOPLE.png');plt.close(fig)
    stories=sorted({x['story'] for x in grouppair});fig,ax=plt.subplots(1,2,figsize=(13,4))
    for j,ref in enumerate(['SHARED_E','T_PERSONAL','W_PERSONAL']):
        gg=[next(x for x in grouppair if x['reference']==ref and x['seed']=='seed_mean' and x['story']==s) for s in stories]
        for a,k in zip(ax,['delta_r','delta_MSE']):a.bar(np.arange(5)+(j-1)*.24,[x[k] for x in gg],width=.24,color=colors[j],label=ref)
    for a in ax:a.axhline(0,color='grey');a.set_xticks(range(5),[s+'\nn='+str(sum(metadata[x]['story']==s for x in p['subjects'])) for s in stories],rotation=20,ha='right',fontsize=8)
    ax[0].set_ylabel('Personal E - reference r');ax[1].set_ylabel('Personal E - reference MSE');ax[0].legend(fontsize=8);fig.suptitle('Five story groups confound person and content; repeated seeds are not new cohorts');fig.tight_layout();fig.savefig(out/'04_STORIES.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for j,seed in enumerate(SEEDS):
        a=[x for x in cases if x['seed']==seed];ax[0].scatter([x['updates'] for x in a],[x['wall_seconds'] for x in a],color=colors[j],s=12,label=str(seed));ax[1].plot(range(5,22),[sum(x['epochs']==i for x in a) for i in range(5,22)],color=colors[j]);ax[2].plot(range(-1,21),[sum(x['selected_epoch']==i for x in a) for i in range(-1,21)],color=colors[j])
    ax[0].set_xlabel('Actual new updates');ax[0].set_ylabel('Fit scientific wall seconds');ax[0].legend(fontsize=8);ax[1].set_xlabel('Complete executed epochs');ax[1].set_ylabel('People');ax[2].set_xlabel('Selected epoch (-1 fallback)');ax[2].set_ylabel('People');fig.suptitle('Actual147 costs and all selection/early-stop outcomes, not upper-cap cost');fig.tight_layout();fig.savefig(out/'05_COST_AND_SELECTION.png');plt.close(fig)
    summary=dict(passed=True,rows={k:len(v) for k,v in tables.items()},means=means,pairs=pairsummary,ensemble_pairs=esummary,ledger=ledger,source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),new_NN=0,new_optimizer=0,arrays_decoded=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu)
    save(out/'COMPLETED.json',summary);print(json.dumps(summary))
if __name__=='__main__':run()
