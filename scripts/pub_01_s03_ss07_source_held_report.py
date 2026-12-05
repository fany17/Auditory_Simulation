"""D33 completed scalar reports/figures and explicit lightweight evidence package.

No scientific arrays, checkpoint decoding, gate parameters, fits, or expert NN.
"""
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_source_held_reliability_20261130'
OUT=ROOT/'report01'
SEEDS=[1024,2026,31415]
ARMS=['K','I','H','H0','H_PERSONAL']


def read(p):return json.loads(Path(p).read_text())


def table(p):
    with Path(p).open() as f:return list(csv.DictReader(f))


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def save(name,rows):
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    start,cpu=time.monotonic(),time.process_time()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='4'
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    done=read(ROOT/'COMPLETED.json');protocol=read(ROOT/'PROTOCOL_V03.json')
    assert done['passed'] and all(read(ROOT/p)['exit_code']==0 for p in ['EXIT.json','EVALUATE_EXIT.json','SUPERVISOR_EXIT.json'])
    assert all(read(ROOT/p)['true_Popen_wait'] for p in ['EVALUATE_EXIT.json','SUPERVISOR_EXIT.json'])
    OUT.mkdir(exist_ok=False)
    rules=table(ROOT/'RULES.csv');people=table(ROOT/'PEOPLE.csv');stories=table(ROOT/'STORIES.csv')
    assert (len(rules),len(people),len(table(ROOT/'BLOCKS.csv')))==(90,4410,67680)
    groups=defaultdict(list)
    for r in rules:groups[r['deployment'],r['source'],r['arm']].append(r)
    means=[]
    for (dep,source,arm),rs in groups.items():
        means.append(dict(deployment=dep,source=source,arm=arm,seeds=3,
            **{f'{m}_mean':float(np.mean([float(r[m]) for r in rs])) for m in ['r','MSE']},
            r_seed_min=min(float(r['r']) for r in rs),r_seed_max=max(float(r['r']) for r in rs),
            MSE_seed_min=min(float(r['MSE']) for r in rs),MSE_seed_max=max(float(r['MSE']) for r in rs)))
    save('RULE_MEANS.csv',means)
    rm={(r['deployment'],r['source'],int(r['seed']),r['arm']):r for r in rules}
    pm={(r['deployment'],r['source'],int(r['seed']),r['arm'],r['subject']):r for r in people}
    subjects=protocol['subjects'];subject_story={s:pm['FULL','FIXED',1024,'C',s]['story'] for s in subjects}
    pairs=[(s,a,'FIXED','C') for s in ['HELD','IS'] for a in ARMS]
    pairs += [('HELD',a,'IS',a) for a in ['K','I','H']]
    pairs += [('HELD','H','HELD',a) for a in ['K','I','H0','H_PERSONAL']]
    bootstrap=np.random.default_rng(20261202).integers(0,49,size=(20000,49))
    comparison=[];person_delta=[];story_delta=[];seed_delta=[]
    for dep in ['FULL','HELPER']:
        for source,a,ref_source,b in pairs:
            common=dict(deployment=dep,source=source,arm=a,reference_source=ref_source,reference_arm=b)
            matrix={m:np.array([[float(pm[dep,source,s,a,p][m])-float(pm[dep,ref_source,s,b,p][m]) for p in subjects] for s in SEEDS]) for m in ['r','MSE']}
            av={m:values.mean(0) for m,values in matrix.items()}
            intervals={m:np.quantile(values[bootstrap].mean(1),[.025,.975]) for m,values in av.items()}
            comparison.append(dict(**common,people=49,delta_r=float(av['r'].mean()),delta_MSE=float(av['MSE'].mean()),
                r_positive_people=int((av['r']>0).sum()),MSE_better_people=int((av['MSE']<0).sum()),
                r_positive_seeds=sum(float(rm[dep,source,s,a]['r'])>float(rm[dep,ref_source,s,b]['r']) for s in SEEDS),
                MSE_better_seeds=sum(float(rm[dep,source,s,a]['MSE'])<float(rm[dep,ref_source,s,b]['MSE']) for s in SEEDS),
                delta_r_person_bootstrap_low=float(intervals['r'][0]),delta_r_person_bootstrap_high=float(intervals['r'][1]),
                delta_MSE_person_bootstrap_low=float(intervals['MSE'][0]),delta_MSE_person_bootstrap_high=float(intervals['MSE'][1])))
            for j,s in enumerate(SEEDS):seed_delta.append(dict(**common,seed=s,delta_r=float(matrix['r'][j].mean()),delta_MSE=float(matrix['MSE'][j].mean())))
            for j,s in enumerate(subjects):person_delta.append(dict(**common,subject=s,story=subject_story[s],delta_r=float(av['r'][j]),delta_MSE=float(av['MSE'][j])))
            for story in sorted(set(subject_story.values())):
                ids=[i for i,s in enumerate(subjects) if subject_story[s]==story]
                keep=[i for i,s in enumerate(subjects) if subject_story[s]!=story]
                story_delta.append(dict(**common,story=story,people=len(ids),delta_r=float(av['r'][ids].mean()),delta_MSE=float(av['MSE'][ids].mean()),
                    leave_this_story_out_delta_r=float(av['r'][keep].mean()),leave_this_story_out_delta_MSE=float(av['MSE'][keep].mean())))
    for name,rows in [('COMPARISONS.csv',comparison),('SEED_DELTAS.csv',seed_delta),('PERSON_DELTAS.csv',person_delta),('STORY_DELTAS.csv',story_delta)]:save(name,rows)
    costs=[];epochs=[]
    for job in protocol['jobs']:
        folder=ROOT/'fits'/job['key'];c=read(folder/'COMPLETED.json');e=read(ROOT/'workers'/(job['key']+'_EXIT.json'))
        assert c['passed'] and e['exit_code']==0 and e['true_Popen_wait'] and c['updates']==job['updates'] and c['epoch']==job['epochs']
        complete_mtime=(folder/'COMPLETED.json').stat().st_mtime_ns;exit_mtime=(ROOT/'workers'/(job['key']+'_EXIT.json')).stat().st_mtime_ns
        process_mtime=(ROOT/'workers'/(job['key']+'_PROCESS.json')).stat().st_mtime_ns
        costs.append(dict(key=job['key'],stage=job['stage'],seed=job['seed'],subject=job['subject'] or '',epochs=c['epoch'],updates=c['updates'],
            fit_body_wall_seconds=c['wall_prior'],fit_body_CPU_seconds=c['CPU_prior'],parent_Popen_elapsed_seconds=e['elapsed_seconds'],
            process_receipt_to_complete_seconds=(complete_mtime-process_mtime)/1e9,
            completion_receipt_to_wait_receipt_seconds=max(0,(exit_mtime-complete_mtime)/1e9),
            completion_receipt_mtime_ns=complete_mtime,wait_receipt_mtime_ns=exit_mtime,
            peak_CUDA_reserved=c['peak_CUDA_reserved'],peak_RSS_bytes=c['peak_RSS_bytes'],
            final_state_bytes=c['final_state_bytes'],final_state_sha256=c['final_state_sha256'],initial_sha256=c['initial_sha256'],
            CAL_reads=c['CAL_reads'],VAL_reads=c['VAL_reads'],selection_reads=c['selection_reads'],old_test_external_reads=c['old_test_external_reads']))
        for path in sorted(folder.glob('EPOCH_*.json')):
            h=read(path);epochs.append(dict(key=job['key'],stage=job['stage'],seed=job['seed'],subject=job['subject'] or '',epoch=h['epoch'],
                updates=h['updates'],cumulative_updates=h['cumulative_updates'],windows=h['windows'],train_objective=h['train_objective'],elapsed_seconds=h['elapsed_seconds']))
    assert len(costs)==297 and len(epochs)==2730 and sum(r['updates'] for r in costs)==16936359
    save('EXPERT_COSTS.csv',costs);save('EXPERT_EPOCHS.csv',epochs)
    stage_costs=[]
    for stage in ['W_INITIAL','T_PERSONAL','W_PERSONAL']:
        rs=[r for r in costs if r['stage']==stage]
        stage_costs.append(dict(stage=stage,fits=len(rs),epochs=sum(r['epochs'] for r in rs),updates=sum(r['updates'] for r in rs),
            fit_body_worker_hours=sum(r['fit_body_wall_seconds'] for r in rs)/3600,fit_body_CPU_hours=sum(r['fit_body_CPU_seconds'] for r in rs)/3600,
            Popen_sum_hours=sum(r['parent_Popen_elapsed_seconds'] for r in rs)/3600,
            completion_to_wait_receipt_sum_hours=sum(r['completion_receipt_to_wait_receipt_seconds'] for r in rs)/3600,
            max_CUDA_reserved_bytes=max(r['peak_CUDA_reserved'] for r in rs),max_RSS_bytes=max(r['peak_RSS_bytes'] for r in rs),final_states_bytes=sum(r['final_state_bytes'] for r in rs)))
    save('STAGE_COSTS.csv',stage_costs)
    gate_history=[]
    for source in ['HELD','IS']:
        for seed in SEEDS:
            for arm in ['K','I','H']:
                for path in sorted((ROOT/f'gates/{source}/seed{seed}/{arm}').glob('EPOCH_*.json')):
                    gate_history.append(dict(source=source,seed=seed,arm=arm,**read(path)))
    assert len(gate_history)==90;save('GATE_HISTORY.csv',gate_history)
    # Aggregate alpha summaries only. Individual deployable personal constants
    # and FINAL_GATE/norm/parameter payloads remain on the server.
    raw_alpha=table(ROOT/'ALPHA_DISTRIBUTIONS.csv');alpha_summary=[]
    for dep in ['FULL','HELPER']:
        for source in ['HELD','IS']:
            for arm in ARMS:
                rs=[r for r in raw_alpha if r['deployment']==dep and r['source']==source and r['arm']==arm]
                values=np.array([float(r['mean']) for r in rs]);weights=np.array([int(r['points']) for r in rs])
                alpha_summary.append(dict(deployment=dep,source=source,arm=arm,person_seed_records=len(rs),
                    all_points_min=min(float(r['minimum']) for r in rs),all_points_max=max(float(r['maximum']) for r in rs),
                    mean_of_person_record_means=float(values.mean()),valid_points_weighted_mean=float(np.average(values,weights=weights)),
                    person_record_mean_q01=float(np.quantile(values,.01)),person_record_mean_q25=float(np.quantile(values,.25)),
                    person_record_mean_median=float(np.median(values)),person_record_mean_q75=float(np.quantile(values,.75)),person_record_mean_q99=float(np.quantile(values,.99))))
    save('ALPHA_AGGREGATES.csv',alpha_summary)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    colors={'HELD':'#176B91','IS':'#C66B45'}
    labels=[f'{s} {a}' for s in ['HELD','IS'] for a in ARMS]
    fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for i,dep in enumerate(['FULL','HELPER']):
        for j,m in enumerate(['r','MSE']):
            ax=axs[i,j]
            for n,(source,arm) in enumerate((s,a) for s in ['HELD','IS'] for a in ARMS):
                rs=[r for r in seed_delta if r['deployment']==dep and r['source']==source and r['arm']==arm and r['reference_source']=='FIXED' and r['reference_arm']=='C']
                values=np.array([r['delta_'+m] for r in rs])*1e4
                ax.scatter(values,np.full(3,n)+np.array([-.13,0,.13]),c=colors[source],s=22,alpha=.75)
                ax.plot(float(values.mean()),n,'k|',ms=15)
            ax.axvline(0,c='0.5',lw=.7);ax.set_yticks(range(10),labels);ax.invert_yaxis()
            ax.set(title=f'{dep}: fixed seed deltas vs its C',xlabel=f'Delta {m} x 10^4 (r: higher; MSE: lower)')
    fig.suptitle('Every learned rule / intervention; points are three fixed seeds, not confidence intervals')
    fig.savefig(OUT/'01_ALL_LEARNED_DELTAS.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for ax,m in zip(axs,['r','MSE']):
        for dep,offset,col in [('FULL',-.14,'#176B91'),('HELPER',.14,'#C66B45')]:
            rs=[next(r for r in means if r['deployment']==dep and r['source']=='FIXED' and r['arm']==a) for a in ['T','W','C','TT','WW']]
            values=[r[m+'_mean'] for r in rs];ax.bar(np.arange(5)+offset,values,width=.27,color=col,alpha=.8,label=dep)
            ax.errorbar(np.arange(5)+offset,values,yerr=[[r[m+'_mean']-r[m+'_seed_min'] for r in rs],[r[m+'_seed_max']-r[m+'_mean'] for r in rs]],fmt='none',ecolor='black',capsize=3)
        ax.set_xticks(range(5),['T','W','C','TT','WW']);ax.set(ylabel=m,title='Fixed controls: mean and three-seed range');ax.legend()
    fig.suptitle('HELPER uses reduced source-held training and fixed endpoints; not a matched training-budget ablation')
    fig.savefig(OUT/'02_EXPERT_DEPLOYMENT_CONTROLS.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    story_names=sorted(set(subject_story.values()));palette=dict(zip(story_names,plt.cm.tab10.colors))
    for col,(rs,ra,title) in enumerate([('FIXED','C','HELD K - fixed C'),('IS','K','HELD K - IS K')]):
        rows=[r for r in person_delta if r['deployment']=='FULL' and r['source']=='HELD' and r['arm']=='K' and r['reference_source']==rs and r['reference_arm']==ra]
        rows.sort(key=lambda r:r['delta_r'])
        for row,m in enumerate(['r','MSE']):
            ax=axs[row,col]
            for name in story_names:
                ids=[i for i,r in enumerate(rows) if r['story']==name];ax.scatter(ids,[rows[i]['delta_'+m]*1e4 for i in ids],color=palette[name],s=23,label=name)
            ax.axhline(0,c='0.5',lw=.7);ax.set(title=title,ylabel=f'Person delta {m} x 10^4',xlabel='All49 people, sorted by delta r; seed mean')
    axs[0,1].legend(fontsize=7,ncol=2);fig.suptitle('Small macro gains coexist with heterogeneous person effects; no people selected')
    fig.savefig(OUT/'03_PERSON_HETEROGENEITY.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    show=[('K','FIXED','C'),('I','FIXED','C'),('H','FIXED','C'),('H','HELD','K'),('H','HELD','I'),('H','HELD','H0'),('H','HELD','H_PERSONAL'),('K','IS','K')]
    for ax,m in zip(axs,['r','MSE']):
        arr=np.array([[next(r['delta_'+m] for r in story_delta if r['deployment']=='FULL' and r['source']=='HELD' and r['arm']==a and r['reference_source']==s and r['reference_arm']==b and r['story']==name)*1e4 for a,s,b in show] for name in story_names])
        lim=float(np.abs(arr).max());im=ax.imshow(arr,cmap='coolwarm',vmin=-lim,vmax=lim,aspect='auto')
        ax.set_xticks(range(len(show)),[f'{a}-{s}:{b}' for a,s,b in show],rotation=55,ha='right');ax.set_yticks(range(len(story_names)),[f'{name} (n={sum(v==name for v in subject_story.values())})' for name in story_names]);ax.set_title('FULL story mean delta '+m+' x 10^4')
        for i in range(len(story_names)):
            for j in range(len(show)):ax.text(j,i,f'{arr[i,j]:+.2f}',ha='center',va='center',fontsize=7)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('All five development stories; story and person composition remain confounded')
    fig.savefig(OUT/'04_STORY_AND_HISTORY_CONTRASTS.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for i,source in enumerate(['HELD','IS']):
        for j,seed in enumerate(SEEDS):
            ax=axs[i,j]
            for arm,col in zip(['K','I','H'],['#176B91','#C66B45','#557744']):
                rs=sorted([r for r in gate_history if r['source']==source and r['seed']==seed and r['arm']==arm],key=lambda r:r['epoch'])
                ax.plot([r['epoch']+1 for r in rs],[r['objective'] for r in rs],'o-',ms=3,label=arm,c=col)
            ax.set(title=f'{source} seed{seed}',xlabel='Fixed complete epoch',ylabel='Online batch-window-weighted objective');ax.set_xticks(range(1,6));ax.legend()
    fig.suptitle('Training trajectory is not fixed-parameter epoch rescoring; no VAL selection')
    fig.savefig(OUT/'05_FIXED_GATE_TRAINING.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,5.3),layout='constrained')
    for ax,dep in zip(axs,['FULL','HELPER']):
        boxes=[]
        for source in ['HELD','IS']:
            for arm in ARMS:
                r=next(r for r in alpha_summary if r['deployment']==dep and r['source']==source and r['arm']==arm)
                boxes.append(dict(label=source+' '+arm,med=r['person_record_mean_median'],q1=r['person_record_mean_q25'],q3=r['person_record_mean_q75'],whislo=r['person_record_mean_q01'],whishi=r['person_record_mean_q99'],fliers=[]))
        ax.bxp(boxes,showfliers=False);ax.axhline(.5,c='black',ls='--',lw=.7);ax.tick_params(axis='x',rotation=65);ax.set(title=dep,ylabel='Record-mean alpha: T share; all3 seeds pooled')
    fig.suptitle('Boxes: person-record mean quartiles; whiskers 1-99 percentiles; no deployment parameters exported')
    fig.savefig(OUT/'06_ALPHA_DISTRIBUTIONS.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    x=np.arange(3)
    axs[0].bar(x,[r['fit_body_worker_hours'] for r in stage_costs],color=['#176B91','#557744','#C66B45']);axs[0].set_xticks(x,[r['stage'] for r in stage_costs],rotation=15);axs[0].set(ylabel='Summed fit-body worker hours',title='Actual body time includes training/checkpoint I/O')
    axs[1].bar(x,[r['completion_to_wait_receipt_sum_hours'] for r in stage_costs],color='0.65');axs[1].set_xticks(x,[r['stage'] for r in stage_costs],rotation=15);axs[1].set(ylabel='Summed receipt-to-wait hours (proxy)',title='Finished workers awaiting parent reap; not GPU training')
    fig.suptitle('Do not equate worker-hour sums, CPU hours, Popen elapsed, and42.44h queue calendar')
    fig.savefig(OUT/'07_COST_AND_DELAYED_REAP.png',dpi=180);plt.close(fig)
    summary=dict(status='COMPLETE_SCALAR_REPORT; independent numerical audit separate',means=means,comparisons=comparison,stage_costs=stage_costs,
        bootstrap=dict(seed=20261202,replicates=20000,unit='49 person paired seed-means; same resample for all contrasts',
            limitations='Exploratory repeated VAL; conditional on5 shared stories, no stimulus-cluster or multiplicity correction; not independent generalization evidence'),
        expert_fits=297,expert_epochs=len(epochs),expert_updates=16936359,gate_fits=18,gate_updates=12600,engineering_updates=13,
        queue_calendar_seconds=read(ROOT/'EXIT.json')['elapsed_seconds'],evaluation=done,gate_costs=read(ROOT/'GATE_COSTS.json'),
        inherited_fold0_T=protocol['inherited_T_cost'],
        original_alpha_table_server_path=str(ROOT/'ALPHA_DISTRIBUTIONS.csv'),original_alpha_table_sha256=sha(ROOT/'ALPHA_DISTRIBUTIONS.csv'),
        cache_or_checkpoint_array_reads=0,FINAL_GATE_reads=0,expert_NN_calls=0,optimizer_updates=0,
        source_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu)
    write('SUMMARY.json',summary)
    # Explicit allowlist: do not mirror FINAL_GATE, STATS, personal calibration
    # constants, alpha lookup tables, PT, NPY, or any scientific array payload.
    files=[ROOT/n for n in ['RULES.csv','PEOPLE.csv','STORIES.csv','BLOCKS.csv','COMPLETED.json','EVALUATE_EXIT.json','SUPERVISOR_EXIT.json','EXIT.json',
        'EXPERTS_COMPLETED.json','GATES_FROZEN.json','GATE_COSTS.json','CACHE_MANIFEST.json','CACHE_CAL.json','CACHE_VAL.json','EVALUATE_PROCESS.json',
        'SUPERVISOR_PROCESS.json','SUPERVISOR_STARTED.json','LAUNCHER_STARTED.json','PREDICT_STATUS.json','QUEUE_STATUS.json','EVALUATE.log']]
    files+=list((ROOT/'fits').glob('*/COMPLETED.json'))+list((ROOT/'fits').glob('*/EPOCH_*.json'))
    files+=list((ROOT/'workers').glob('*.json'))+list((ROOT/'gates').glob('*/*/*/COMPLETED.json'))+list((ROOT/'gates').glob('*/*/*/EPOCH_*.json'))
    files+=list(OUT.glob('*'))
    manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(files))]
    assert all(Path(m['path']).suffix in ['.json','.csv','.png','.log'] and 'FINAL_GATE' not in m['path'] for m in manifest)
    write('LIGHT_MANIFEST.json',manifest)
    with zipfile.ZipFile(ROOT/'FINAL_LIGHT_V01.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):z.write(p,str(p.relative_to(ROOT)))
        z.write(OUT/'LIGHT_MANIFEST.json','report01/LIGHT_MANIFEST.json')
    print(json.dumps(dict(expert_fits=len(costs),epochs=len(epochs),rules=len(rules),figures=7,stage_costs=stage_costs,
        primary=next(r for r in comparison if r['deployment']=='FULL' and r['source']=='HELD' and r['arm']=='K' and r['reference_source']=='FIXED'),
        archive_files=len(manifest)+1,zip_bytes=(ROOT/'FINAL_LIGHT_V01.zip').stat().st_size,zip_sha256=sha(ROOT/'FINAL_LIGHT_V01.zip'))),flush=True)


if __name__=='__main__':main()
