"""D44 completion-gated scalar postprocessing. No signals, tensor caches or model imports."""
import csv,hashlib,json,os,time
from pathlib import Path
os.environ['OMP_NUM_THREADS']='4'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203')
SEEDS=[1024,2026,31415];ROLES=['L_E','L_EM'];HEADS=['fused','local','context']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    assert rows
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def mean(rows,k):return float(np.mean([x[k] for x in rows]))

def run():
    start=time.monotonic();cpu=time.process_time()
    done=read(ROOT/'COMPLETED.json');exits=read(ROOT/'FITS_COMPLETED.json')['exits']
    assert done['passed'] and done['fits']==6 and done['updates']==1110960 and done['epochs']==360
    assert read(ROOT/'EXIT.json')['exit_code']==0 and read(ROOT/'SUPERVISOR_EXIT.json')['all_true_Popen_wait']
    assert read(ROOT/'FINALIZE_EXIT.json')['true_Popen_wait'] and read(ROOT/'FINALIZE_EXIT.json')['exit_code']==0
    out=ROOT/'report_v01';out.mkdir(exist_ok=False)
    macro=[];people=[];blocks=[];groups=[];epochs=[];mel=[];melpeople=[];melblocks=[];identities=[];assets=[];costs=[]
    raw={};cal={};metadata={};fitted={}
    def add(role,seed,state,head,a,epoch):
        key=dict(role=role,seed=seed,state=state,head=head,epoch=epoch)
        assert len(a['people'])==49 and len(a['blocks'])==752 and abs(mean(a['people'],'r')-a['r'])<1e-12
        macro.append(dict(**key,r=a['r'],MSE=a['MSE']))
        for b in a['blocks']:
            metadata[b['subject']]=dict(story=b['story'],source_family=b['source_family'])
            blocks.append(dict(**{k:v for k,v in key.items() if k!='head'},**b))
        for x in a['people']:people.append(dict(**key,**metadata[x['subject']],**x))
        for story in sorted({b['story'] for b in a['blocks']}):
            pp=[x for x in a['people'] if metadata[x['subject']]['story']==story]
            groups.append(dict(**key,story=story,people=len(pp),r=mean(pp,'r'),MSE=mean(pp,'MSE')))
    for role in ROLES:
        for seed in SEEDS:
            folder=ROOT/'fits'/f'{role}_seed{seed}';c=read(folder/'COMPLETED.json');e=read(folder/'EXIT.json')
            assert c['passed'] and c['updates']==185160 and c['epochs']==60
            assert e['true_Popen_wait'] and e['exit_code']==0 and all(e[k]==c['process'][k] for k in ['PID','UID','startticks'])
            assert exits[f'{role}_seed{seed}']==e and not Path('/proc/'+str(e['PID'])).exists()
            assert len(c['actual_records'])==475 and c['old_test_reads']==c['external_reads']==0
            costs.append(c);fitted[role,seed]=c
            identities.append(dict(role=role,seed=seed,process=c['process'],exit=e,selected_epoch=c['selected_epoch'],common_initial_sha256=c['common_initial_sha256'],selected_sha256=c['selected_sha256'],final_sha256=c['final_sha256'],CURRENT_sha256=c['CURRENT_sha256']))
            history=[read(folder/f'EPOCH_{i:03}.json') for i in range(60)]
            best=None;idx=None
            for h in history:
                assert h['updates']==(h['epoch']+1)*3086 and h['windows']==24686
                if best is None or h['VAL_r']>best:best=h['VAL_r'];idx=h['epoch']
                assert h['selected_epoch']==idx
                flat={k:v for k,v in h.items() if not isinstance(v,dict)}
                for name in ['branch_r','branch_MSE','mean_Mel_r']:
                    for head,v in (h[name] or {}).items():flat[name+'_'+head]=v
                flat.update({'VAL_'+k:v for k,v in h['VAL'].items()})
                epochs.append(dict(role=role,seed=seed,**flat))
            assert idx==c['selected_epoch'] and best==c['selected_r']
            for state in ['SELECTED','FINAL']:
                a=read(folder/(state+'_METRICS.json'));raw[role,seed,state]=a;ep=c['selected_epoch'] if state=='SELECTED' else 59
                for head in HEADS:add(role,seed,state,head,a['envelope'][head],ep)
                if role=='L_EM':
                    for head,m in a['Mel'].items():
                        for band in range(10):mel.append(dict(role=role,seed=seed,state=state,head=head,band=band,r=m['band_r'][band],MSE=m['band_MSE'][band]))
                        for person in m['people']:
                            for band in range(10):melpeople.append(dict(seed=seed,state=state,head=head,subject=person['subject'],band=band,r=person['r'][band],MSE=person['MSE'][band]))
                    for b in a['Mel_blocks']:
                        for band in range(10):melblocks.append(dict(seed=seed,state=state,subject=b['subject'],record=b['record'],head=b['head'],start=b['start'],band=band,r=b['r'][band],MSE=b['MSE'][band]))
                m=read(folder/(state+'_CACHE.json'));p=folder/m['name'];assert p.stat().st_size==m['bytes']
                assets.append(dict(role=role,seed=seed,state=state,path=str(p),bytes=m['bytes'],sha256=m['sha256'],evidence='Production cache manifest, not decoded or rehashed'))
            assert c['calibration_valid']
            cal[role,seed]=read(folder/'CALIBRATED_SELECTED_METRICS.json')
            add(role,seed,'SELECTED_CALIBRATED','fused',cal[role,seed],c['selected_epoch'])
            assert abs(cal[role,seed]['r']-c['selected_r'])<=1e-10
            for name,key in [('CURRENT.pt','CURRENT_sha256'),('SELECTED.pt','selected_sha256'),('FINAL.pt','final_sha256')]:
                p=folder/name;assets.append(dict(role=role,seed=seed,path=str(p),bytes=p.stat().st_size,sha256=c[key],evidence='Production COMPLETED, no state decoding'))
            m=read(folder/'TRAIN_PREDICTION_MANIFEST.json')
            assets.append(dict(role=role,seed=seed,TRAIN_prediction_manifest=str(folder/'TRAIN_PREDICTION_MANIFEST.json'),manifest_sha256=sha(folder/'TRAIN_PREDICTION_MANIFEST.json'),affine_path=c['TRAIN_calibration']['coefficient_path'],affine_sha256=c['TRAIN_calibration']['coefficient_sha256'],server_only=True))
    for role in ROLES:
        for seed in SEEDS:assert fitted[role,seed]['common_initial_sha256']==fitted['L_E',seed]['common_initial_sha256']
    ensembles=read(ROOT/'ENSEMBLE_SUMMARY.json')['rules']
    for e in ensembles:
        assert e['available'];role=e['rule'];a=read(ROOT/(role+'_METRICS.json'));add(role,'single_system','ENSEMBLE','fused',a,None)
        p=ROOT/e['cache']['name'];assets.append(dict(path=str(p),**e['cache'],server_only=True))
    means=[]
    for role,state,head in sorted({(x['role'],x['state'],x['head']) for x in macro}):
        a=[x for x in macro if (x['role'],x['state'],x['head'])==(role,state,head)]
        means.append(dict(role=role,state=state,head=head,seed_rows=len(a),r=mean(a,'r'),MSE=mean(a,'MSE')))
    paired=[]
    for seed in SEEDS:
        aa={x['subject']:x for x in cal['L_E',seed]['people']};bb={x['subject']:x for x in cal['L_EM',seed]['people']}
        for subject in sorted(aa):
            a,b=aa[subject],bb[subject]
            paired.append(dict(seed=seed,subject=subject,**metadata[subject],E_r=a['r'],EM_r=b['r'],delta_r=b['r']-a['r'],E_MSE=a['MSE'],EM_MSE=b['MSE'],delta_MSE=b['MSE']-a['MSE']))
    pairmean=[]
    for subject in sorted(metadata):
        a=[x for x in paired if x['subject']==subject]
        pairmean.append(dict(seed='seed_mean',subject=subject,**metadata[subject],**{k:mean(a,k) for k in ['E_r','EM_r','delta_r','E_MSE','EM_MSE','delta_MSE']}))
    pairsummary=[]
    for seed in SEEDS+['seed_mean']:
        a=pairmean if seed=='seed_mean' else [x for x in paired if x['seed']==seed]
        pairsummary.append(dict(seed=seed,people=len(a),delta_r=mean(a,'delta_r'),delta_MSE=mean(a,'delta_MSE'),positive_r=sum(x['delta_r']>0 for x in a),negative_r=sum(x['delta_r']<0 for x in a),higher_MSE=sum(x['delta_MSE']>0 for x in a),lower_MSE=sum(x['delta_MSE']<0 for x in a)))
    grouppairs=[]
    for seed in SEEDS+['seed_mean']:
        a=pairmean if seed=='seed_mean' else [x for x in paired if x['seed']==seed]
        for story in sorted({x['story'] for x in a}):
            rows=[x for x in a if x['story']==story]
            grouppairs.append(dict(seed=seed,story=story,people=len(rows),delta_r=mean(rows,'delta_r'),delta_MSE=mean(rows,'delta_MSE')))
    stages=[]
    for c in costs:
        stages.append(dict(role=c['role'],seed=c['seed'],epoch=c['selected_epoch'],selected_r=c['selected_r'],final_r=c['final_r'],delta_final_selected=c['final_r']-c['selected_r'],selected_raw_MSE=c['selected_raw_MSE'],selected_calibrated_MSE=c['selected_calibrated_MSE'],final_raw_MSE=c['final_raw_MSE'],wall_seconds=c['wall_seconds'],CPU_seconds=c['CPU_seconds'],maximum_RSS=c['maximum_RSS'],maximum_CUDA_reserved=c['maximum_CUDA_reserved'],checkpoint_bytes=c['checkpoint_bytes'],checkpoint_seconds=c['checkpoint_seconds']))
    refs=[dict(system=n,r=r,expert_members=k,scope=sc) for n,r,k,sc in [('D29 shared T',.18233993960,1,'shared'),('D43 shared W selected',.16281958495170823,1,'shared'),('D29 personal T',.21414059473,1,'personal'),('D27 personal W',.21658594842,1,'personal'),('D30 mean C',.231533661038,2,'personal; mean3 scalar'),('D33 mean K',.231595782112,2,'personal; mean3 scalar'),('D39 fixed C6',.239610235008,6,'personal; single6-expert system')]]
    for e in ensembles:refs.append(dict(system=e['rule'],r=e['r'],expert_members=3,scope='D44 shared; single3-expert system'))
    ledger=dict(updates=sum(x['updates'] for x in costs),epochs=360,engineering_discarded_updates=4,
        train_windows=sum(x['windows'] for x in costs),train_EEG_and_env_points_each=sum(x['envelope_target_points'] for x in costs),Mel_scalar_targets=sum(x['Mel_scalar_targets'] for x in costs),
        worker_seconds=sum(x['wall_seconds'] for x in costs),CPU_seconds=sum(x['CPU_seconds'] for x in costs),true_wait_worker_seconds=sum(x['wall_seconds'] for x in exits.values()),queue_seconds=read(ROOT/'SUPERVISOR_EXIT.json')['wall_seconds'],
        VAL={k:sum(x['VAL'][k] for x in costs) for k in costs[0]['VAL']},TRAIN_calibration={k:sum(x['TRAIN_calibration']['NN'][k] for x in costs) for k in costs[0]['TRAIN_calibration']['NN']},
        TRAIN_calibration_points=sum(x['TRAIN_calibration']['count'] for x in costs),TRAIN_calibration_seconds=sum(x['TRAIN_calibration']['wall_seconds'] for x in costs),
        cumulative_checkpoint_bytes=sum(x['checkpoint_bytes'] for x in costs),checkpoint_seconds=sum(x['checkpoint_seconds'] for x in costs),
        root_bytes_before_report=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()),maximum_RSS=max(x['maximum_RSS'] for x in costs),maximum_CUDA_reserved=max(x['maximum_CUDA_reserved'] for x in costs),
        actual_record_read_events=sum(x['actual_record_reads'] for x in costs),allowed_unique_records_per_fit=475,
        feature_exit=read(ROOT/'FEATURE_EXIT.json'),engineering_exit=read(ROOT/'ENGINEERING_EXIT.json'),
        inherited_EEG_norm_and_input_assets='Existing D27 TRAIN statistics and original64Hz preprocessing; no pretrained expert initialization; extraction/preprocessing historical costs not attributed as zero.',
        pretrained_expert_updates=0,model_initialization='fresh paired backbone; engineering states discarded',
        wall_intervals_overlap=True,worker_seconds_not_GPU_active_seconds=True,old_test_reads=0,external_reads=0,new_report_NN=0,new_report_optimizer=0,new_report_arrays_decoded=0)
    tables=dict(MACRO=macro,MEAN=means,PEOPLE=people,BLOCKS=blocks,GROUPS=groups,EPOCHS=epochs,MEL_BANDS=mel,MEL_PEOPLE=melpeople,MEL_BLOCKS=melblocks,PAIR_PEOPLE=paired,PAIR_PEOPLE_MEAN=pairmean,PAIR_SUMMARY=pairsummary,GROUP_PAIRS=grouppairs,FIT_SUMMARY=stages,REFERENCE=refs)
    for n,rows in tables.items():table(out/(n+'.csv'),rows)
    save(out/'COST_LEDGER.json',ledger);save(out/'IDENTITY_EXIT.json',identities);save(out/'SERVER_ONLY_ASSETS.json',assets)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight'})
    colors=['#4477AA','#CC6677','#228833'];rc={'L_E':'#4477AA','L_EM':'#CC6677'}
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for j,seed in enumerate(SEEDS):
        for k,metric in enumerate(['selected_r','selected_calibrated_MSE','selected_raw_MSE']):
            ax[k].plot([0,1],[fitted[role,seed][metric] for role in ROLES],'o-',color=colors[j],label=str(seed))
    for k in range(3):ax[k].set_xticks([0,1],['Envelope only','Envelope + Mel']);ax[k].grid(alpha=.2)
    ax[0].set_ylabel('Selected envelope macro r');ax[1].set_ylabel('Selected TRAIN-calibrated MSE');ax[2].set_ylabel('Selected uncalibrated physical MSE');ax[0].legend(title='Seed')
    fig.suptitle('Same30s architecture: EM lowers r and calibrated MSE in all3 seeds; metrics disagree')
    fig.tight_layout();fig.savefig(out/'01_PRIMARY_AND_SCALE.png');plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(15,8))
    for i,role in enumerate(ROLES):
        for j,seed in enumerate(SEEDS):
            h=[x for x in epochs if x['role']==role and x['seed']==seed]
            for k,metric in enumerate(['VAL_r','train_objective','lr_used']):ax[i,k].plot(range(60),[x[metric] for x in h],color=colors[j],label=str(seed))
            c=fitted[role,seed];ax[i,0].scatter([c['selected_epoch']],[c['selected_r']],color=colors[j],marker='*',s=90)
        for k in range(3):ax[i,k].set_xlabel('Completed epoch (0-based)');ax[i,k].grid(alpha=.2)
        ax[i,0].set_ylabel(role+' VAL macro r');ax[i,1].set_ylabel(role+' online TRAIN PCC loss');ax[i,2].set_ylabel(role+' learning rate');ax[i,2].set_yscale('log')
    ax[0,0].legend(title='Seed');fig.suptitle('All60 epochs retained; stars mark legal env-r selection, not Mel selection or convergence')
    fig.tight_layout();fig.savefig(out/'02_FULL_TRAJECTORIES.png');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(14,8));subjects=sorted(metadata);stories=sorted({x['story'] for x in pairmean})
    for j,seed in enumerate(SEEDS):
        a=[x for x in paired if x['seed']==seed]
        for i,metric in enumerate(['delta_r','delta_MSE']):
            ax[i,0].plot(range(49),[next(x[metric] for x in a if x['subject']==s) for s in subjects],'.-',color=colors[j],lw=.8,alpha=.7,label=str(seed))
            gg=[next(x for x in grouppairs if x['seed']==seed and x['story']==s) for s in stories]
            ax[i,1].bar(np.arange(5)+(j-1)*.24,[x[metric] for x in gg],width=.24,color=colors[j])
    for i,metric in enumerate(['delta_r','delta_MSE']):
        ax[i,0].plot(range(49),[x[metric] for x in pairmean],color='black',lw=1.6,label='Seed mean')
        for k in range(2):ax[i,k].axhline(0,color='grey');ax[i,k].grid(axis='y',alpha=.2);ax[i,k].set_ylabel('EM - E '+('r (higher better)' if i==0 else 'calibrated MSE (lower better)'))
        ax[i,1].set_xticks(range(5),[s+'\nn='+str(sum(x['story']==s for x in pairmean)) for s in stories],rotation=20,ha='right',fontsize=8)
    ax[0,0].legend(ncol=4,fontsize=8);ax[1,0].set_xticks(range(49),[s.replace('sub-','') for s in subjects],rotation=90,fontsize=7)
    fig.suptitle('Same49 people across seeds; five story groups confound content and person, not independent replications')
    fig.tight_layout();fig.savefig(out/'03_PEOPLE_AND_STORIES.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for i,role in enumerate(ROLES):
        for j,seed in enumerate(SEEDS):ax[i].plot(range(3),[raw[role,seed,'SELECTED']['envelope'][h]['r'] for h in HEADS],'o-',color=colors[j],label=str(seed))
        ax[i].set_xticks(range(3),HEADS);ax[i].set_ylabel(role+' selected raw envelope r');ax[i].grid(alpha=.2)
    for j,head in enumerate(HEADS):
        a=[mean([x for x in mel if x['state']=='SELECTED' and x['head']==head and x['band']==b],'r') for b in range(10)]
        ax[2].plot(range(1,11),a,'o-',label=head)
    ax[2].set_xticks(range(1,11));ax[2].set_xlabel('Slaney Mel band (low to high)');ax[2].set_ylabel('L_EM selected mean3-seed Mel r');ax[2].legend();ax[0].legend(title='Seed');fig.suptitle('Branch and auxiliary diagnostics; checkpoint selected only by fused envelope r')
    fig.tight_layout();fig.savefig(out/'04_BRANCH_AND_MEL.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    names=[x['system'] for x in refs];yy=np.arange(len(names))
    ax[0].barh(yy,[x['r'] for x in refs],color=['#999999']*7+[rc[x] for x in ROLES]);ax[0].set_yticks(yy,names);ax[0].set_xlabel('Same VAL-support macro r');ax[0].grid(axis='x',alpha=.2)
    for role in ROLES:
        single=next(x for x in means if x['role']==role and x['state']=='SELECTED_CALIBRATED' and x['head']=='fused');e=next(x for x in ensembles if x['rule']==role+'_3SEED')
        ax[1].plot([1,3],[single['r'],e['r']],'o-',color=rc[role],label=role)
    ax[1].set_xticks([1,3],['Mean single-seed score','One3-seed waveform system']);ax[1].set_ylabel('Envelope macro r');ax[1].legend();ax[1].grid(alpha=.2)
    fig.suptitle('Published references are not equal-training/equal-context controls; C6 uses6 personal experts')
    fig.tight_layout();fig.savefig(out/'05_ENSEMBLES_AND_REFERENCES.png');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for i,role in enumerate(ROLES):
        cc=[x for x in costs if x['role']==role];ax[0].bar(np.arange(3)+(i-.5)*.35,[x['wall_seconds']/60 for x in cc],width=.35,color=rc[role],label=role)
    ax[0].set_xticks(range(3),SEEDS);ax[0].set_ylabel('Fit scientific wall (minutes)');ax[0].legend()
    ax[1].bar(['Fit wall sum','CPU sum','Queue elapsed'],[ledger['worker_seconds']/3600,ledger['CPU_seconds']/3600,ledger['queue_seconds']/3600],color=['#4477AA','#999999','#228833']);ax[1].set_ylabel('Hours (different overlapping intervals)')
    ax[2].bar(['Checkpoint writes\ncumulative','Current root\npersistent'],[ledger['cumulative_checkpoint_bytes']/1024**3,ledger['root_bytes_before_report']/1024**3],color=['#CC6677','#4477AA']);ax[2].set_ylabel('GiB; writes are not retained disk usage')
    fig.suptitle('Fresh neural weights,1110960 updates +4 discarded engineering; inherited preprocessing/norm not free')
    fig.tight_layout();fig.savefig(out/'06_COSTS.png');plt.close(fig)
    summary=dict(passed=True,source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),formal_binding_sha256=sha(ROOT/'FORMAL_BINDING.json'),
        rows={k:len(x) for k,x in tables.items()},means=means,pairs=pairsummary,group_pairs=grouppairs,ensembles=ensembles,ledger=ledger,
        NN=0,optimizer=0,arrays_decoded=0,calibration_fits=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu)
    save(out/'COMPLETED.json',summary);print(json.dumps(summary))
if __name__=='__main__':run()
