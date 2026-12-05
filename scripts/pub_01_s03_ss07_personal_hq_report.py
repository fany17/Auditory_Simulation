"""D35 final scalar tables/figures. Requires complete147 and authentic EXIT0.

No signals, model states, normalization, coefficients or prediction arrays.
All postprocessing runs on2203; exploratory uncertainty is person-clustered.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_personal_hq_control_20261202'
D34=BASE/'s03_hq_decaf_strong_20261202'
D30=BASE/'s03_fixed_fusion_diagnostic_20261130'
SEEDS=[1024,2026,31415]
METHODS=['HQ_PERSONAL','HQ_SHARED','T_PERSONAL','W_PERSONAL','C','D33_K']
COLORS=['#4477AA','#88CCEE','#228833','#CC6677','#777777','#AA3377']


def read(path):return json.loads(Path(path).read_text())
def table(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def csv_write(path,rows):
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate():
    if not all((ROOT/name).exists() for name in ['COMPLETED.json','SUPERVISOR_EXIT.json','EXIT.json']):raise RuntimeError('Complete matrix and actual EXIT0 required before scalar report')
    complete=read(ROOT/'COMPLETED.json');supervisor=read(ROOT/'SUPERVISOR_EXIT.json');ex=read(ROOT/'EXIT.json');p=read(ROOT/'PROTOCOL_V01.json')
    if not complete.get('passed') or complete['completed']!=147 or not complete.get('all_true_Popen_wait') or supervisor['exit_code']!=0 or not supervisor['all_true_Popen_wait'] or ex['exit_code']!=0:
        raise RuntimeError('No intermediate performance analysis; all147 authentic complete/EXIT0 required')
    parent=read(ROOT/'PROCESS.json');stat=Path('/proc')/str(parent['PID'])/'stat'
    try:
        line=stat.read_text();fields=line[line.rindex(')')+2:].split()
        if int(fields[19])==parent['startticks']:raise RuntimeError('Original supervisor has not actually exited')
    except FileNotFoundError:pass
    jobs=[(seed,subject) for seed in p['seeds'] for subject in p['subjects']]
    for seed,subject in jobs:
        f=ROOT/'fits'/(str(seed)+'_'+subject);x=read(f/'EXIT.json');c=read(f/'COMPLETED.json')
        if x['exit_code']!=0 or not x['true_Popen_wait'] or not c['passed'] or (c['seed'],c['subject'])!=(seed,subject):raise RuntimeError('All147 actual worker identity and exit')
        if c['protocol_sha256']!=sha(ROOT/'PROTOCOL_V01.json'):raise RuntimeError('Original production binding')
    return p,jobs


def run():
    p,jobs=gate();started=time.monotonic()
    os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report_v01';out.mkdir(exist_ok=False)
    people=[];blocks=[];costs=[];epochs=[];identities=[];histories={}
    old=table(D34/'report_v01/PEOPLE.csv');tw=table(D30/'PEOPLE.csv')
    for seed,subject in jobs:
        f=ROOT/'fits'/(str(seed)+'_'+subject);c=read(f/'COMPLETED.json');selected=read(f/'SELECTED.json')
        own=table(f/'SELECTED_BLOCKS.csv');initial=read(f/'EPOCH_MINUS1.json');story=own[0]['story']
        if len(own)!=len(initial['blocks']) or {int(b['start']) for b in own}!={b['start'] for b in initial['blocks']}:raise RuntimeError('Same initial/selected block support')
        if selected['epoch']!=c['selected_epoch'] or not selected['final']:raise RuntimeError('Final selection metadata')
        people.append(dict(method='HQ_PERSONAL',seed=seed,subject=subject,story=story,r=c['selected_r'],MSE=c['selected_MSE']))
        for b in own:
            if b['subject']!=subject:raise RuntimeError('Own selected block identity')
            blocks.append(dict(seed=seed,**b))
        h=[dict(epoch=-1,r=initial['r'],MSE=initial['MSE'],updates=0)]
        for ep in range(c['epochs']):
            row=read(f/('EPOCH_'+str(ep).zfill(3)+'.json'));h.append(row);epochs.append(dict(seed=seed,subject=subject,**row))
        histories[seed,subject]=h
        costs.append(dict(seed=seed,subject=subject,epochs=c['epochs'],selected_epoch=c['selected_epoch'],updates=c['updates'],selected_prefix_updates=c['selected_prefix_updates'],
            worker_wall_seconds=c['wall_seconds'],CPU_seconds=c['CPU_seconds'],Popen_wait_wall_seconds=read(f/'EXIT.json')['wall_seconds'],
            CUDA_peak_allocated=c['CUDA_peak_allocated'],CUDA_peak_reserved=c['CUDA_peak_reserved'],RSS_peak=c['RSS_peak'],
            initial_prediction_max_abs=c['initial_replay']['prediction_max_abs'],initial_r_max_abs=c['initial_replay']['block_max_abs']['r'],initial_MSE_max_abs=c['initial_replay']['block_max_abs']['MSE'],
            CURRENT_bytes=c['CURRENT_bytes'],SELECTED_bytes=c['SELECTED_bytes'],selected_cache_bytes=c['selected_cache_bytes'],
            **{'TRAIN_'+k:v for k,v in c['training'].items()},**{'VAL_'+k:v for k,v in c['validation'].items()}))
        identities.append(dict(seed=seed,subject=subject,selected_epoch=c['selected_epoch'],selected_checkpoint_sha256=c['selected_checkpoint_sha256'],
            selected_cache_sha256=c['selected_cache_sha256'],checkpoint_server_path=str(f/'SELECTED.pt'),cache_server_path=str(f/'SELECTED_CACHE.npz'),server_only=True,
            CURRENT_server_path=str(f/'CURRENT.pt'),CURRENT_bytes=c['CURRENT_bytes']))
        for method,source in [('HQ_SHARED','HQ'),('C','C'),('D33_K','D33_K')]:
            rows=[r for r in old if r['method']==source and int(r['seed'])==seed and r['subject']==subject]
            if len(rows)!=1 or rows[0]['story']!=story:raise RuntimeError('Frozen shared/C/K person identity')
            b=rows[0];people.append(dict(method=method,seed=seed,subject=subject,story=story,r=float(b['r']),MSE=float(b['MSE'])))
            if method=='HQ_SHARED' and max(abs(float(b[k])-initial[k]) for k in ['r','MSE'])>p['incumbent_block_absolute_tolerance']:raise RuntimeError('Initial shared person replication')
        for method,tag in [('T_PERSONAL','T'),('W_PERSONAL','W')]:
            rows=[r for r in tw if r['rule']==tag+str(seed) and r['subject']==subject]
            if len(rows)!=1 or rows[0]['story']!=story:raise RuntimeError('Frozen T/W person identity')
            b=rows[0];people.append(dict(method=method,seed=seed,subject=subject,story=story,r=float(b['r']),MSE=float(b['MSE'])))
    if len(people)!=882 or len(blocks)!=2256:raise RuntimeError('Complete6method/3seed/49person and2256new blocks')
    rules=[]
    for method in METHODS:
        for seed in SEEDS:
            rows=[r for r in people if r['method']==method and r['seed']==seed]
            rules.append(dict(method=method,seed=seed,people=len(rows),r=float(np.mean([r['r'] for r in rows])),MSE=float(np.mean([r['MSE'] for r in rows]))))
    means=[dict(method=m,**{k:float(np.mean([r[k] for r in rules if r['method']==m])) for k in ['r','MSE']}) for m in METHODS]
    pairs=[];pd=[];stories=[];los=[];uncertainty=[]
    rng=np.random.default_rng(20261202)
    for right in METHODS[1:]:
        for seed in SEEDS:
            a={r['subject']:r for r in people if r['method']=='HQ_PERSONAL' and r['seed']==seed}
            b={r['subject']:r for r in people if r['method']==right and r['seed']==seed}
            for subject in sorted(a):
                pd.append(dict(left='HQ_PERSONAL',right=right,seed=seed,subject=subject,story=a[subject]['story'],delta_r=a[subject]['r']-b[subject]['r'],delta_MSE=a[subject]['MSE']-b[subject]['MSE']))
            rows=[r for r in pd if r['right']==right and r['seed']==seed]
            pairs.append(dict(left='HQ_PERSONAL',right=right,seed=seed,delta_r=float(np.mean([r['delta_r'] for r in rows])),delta_MSE=float(np.mean([r['delta_MSE'] for r in rows]))))
        rows=[r for r in pd if r['right']==right]
        for story in sorted({r['story'] for r in rows}):
            group=[r for r in rows if r['story']==story];rest=[r for r in rows if r['story']!=story]
            stories.append(dict(right=right,story=story,people=len(group)//3,delta_r=float(np.mean([r['delta_r'] for r in group])),delta_MSE=float(np.mean([r['delta_MSE'] for r in group]))))
            los.append(dict(right=right,removed_story=story,people=len(rest)//3,delta_r=float(np.mean([r['delta_r'] for r in rest])),delta_MSE=float(np.mean([r['delta_MSE'] for r in rest]))))
        person=np.array([[np.mean([r[k] for r in rows if r['subject']==subject]) for k in ['delta_r','delta_MSE']] for subject in p['subjects']])
        boot=person[rng.integers(0,49,size=(10000,49))].mean(1)
        for j,k in enumerate(['delta_r','delta_MSE']):
            ci=np.quantile(boot[:,j],[.025,.975]);uncertainty.append(dict(right=right,metric=k,mean=float(person[:,j].mean()),CI_low=float(ci[0]),CI_high=float(ci[1]),
                positive_people=int((person[:,j]>0).sum()),negative_people=int((person[:,j]<0).sum()),zero_people=int((person[:,j]==0).sum()),
                bootstrap_people=49,replicates=10000,note='Exploratory person clusters with3seed averaged first; repeated development VAL, story-person confounding; not confirmatory independent evidence'))
    for filename,rows in [('PEOPLE',people),('BLOCKS',blocks),('RULES',rules),('METHOD_MEANS',means),('COSTS',costs),('EPOCHS',epochs),('PAIR_DELTAS',pairs),('PERSON_DELTAS',pd),('STORY_DELTAS',stories),('LEAVE_ONE_STORY_OUT',los),('PERSON_BOOTSTRAP_EXPLORATORY',uncertainty)]:csv_write(out/(filename+'.csv'),rows)
    save(out/'SERVER_ONLY_ARTIFACTS.json',identities)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    figures=[]
    def finish(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig);figures.append(name+'.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,k in zip(axes,['r','MSE']):
        ax.bar(range(6),[r[k] for r in means],color=COLORS,alpha=.8)
        for j,m in enumerate(METHODS):ax.scatter(j+np.linspace(-.12,.12,3),[r[k] for r in rules if r['method']==m],c='black',s=22)
        ax.set_xticks(range(6),METHODS,rotation=25,ha='right');ax.set_ylabel('49-person macro '+k)
    finish(fig,'01_MAIN_PERFORMANCE')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,k in zip(axes,['delta_r','delta_MSE']):
        for j,m in enumerate(METHODS[1:]):
            v=[r[k] for r in pairs if r['right']==m];ax.bar(j,np.mean(v),color=COLORS[j+1],alpha=.8);ax.scatter(j+np.linspace(-.12,.12,3),v,c='black',s=24)
        ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(5),METHODS[1:],rotation=25,ha='right');ax.set_ylabel('Personal HQ minus reference '+k)
    finish(fig,'02_PAIRED_SEED_DELTAS')
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,seed in zip(axes,SEEDS):
        for subject in p['subjects']:
            h=histories[seed,subject];initial=h[0]['r'];ax.plot([r['epoch'] for r in h],[r['r']-initial for r in h],color='#4477AA',alpha=.2,lw=.7)
            selected=next(r['selected_epoch'] for r in costs if r['seed']==seed and r['subject']==subject);s=next(r for r in h if r['epoch']==selected)
            ax.scatter(selected,s['r']-initial,s=9,c='#AA3377',alpha=.6)
        ax.axhline(0,c='gray',lw=1);ax.set_title(str(seed)+';49 real trajectories');ax.set_xlabel('Executed epoch (-1 baseline)');ax.set_ylabel('Own VAL r minus own baseline')
    finish(fig,'03_ADAPTATION_TRAJECTORIES')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,ref in zip(axes,['HQ_SHARED','C']):
        a=[];b=[]
        for s in p['subjects']:
            a.append(np.mean([r['r'] for r in people if r['method']==ref and r['subject']==s]));b.append(np.mean([r['r'] for r in people if r['method']=='HQ_PERSONAL' and r['subject']==s]))
        ax.scatter(a,b,s=24,c=COLORS[0]);lo=min(a+b);hi=max(a+b);ax.plot([lo,hi],[lo,hi],c='gray',ls='--');ax.set_xlabel(ref+' r,3seed mean');ax.set_ylabel('Personal HQ r,3seed mean')
    finish(fig,'04_PERSON_HETEROGENEITY')
    names=sorted({r['story'] for r in stories});matrix=np.array([[next(r['delta_r'] for r in stories if r['story']==s and r['right']==m) for m in METHODS[1:]] for s in names])
    fig,ax=plt.subplots(figsize=(10,4));lim=max(float(np.abs(matrix).max()),1e-9);im=ax.imshow(matrix,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(5),METHODS[1:],rotation=20,ha='right');ax.set_yticks(range(len(names)),names);fig.colorbar(im,ax=ax,label='Personal HQ minus reference delta r')
    for i in range(len(names)):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:+.4f}',ha='center',va='center',fontsize=8)
    finish(fig,'05_STORY_SENSITIVITY')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for seed,col in zip(SEEDS,COLORS[:3]):
        group=[r for r in costs if r['seed']==seed]
        axes[0].scatter([r['updates']/1000 for r in group],[r['worker_wall_seconds']/3600 for r in group],s=18,color=col,label=str(seed))
        vals=[r['epochs'] for r in group];axes[1].plot(range(1,22),[sum(v==k for v in vals) for k in range(1,22)],label=str(seed),color=col)
        vals=[r['selected_epoch'] for r in group];axes[2].plot(range(-1,21),[sum(v==k for v in vals) for k in range(-1,21)],label=str(seed),color=col)
    axes[0].set_xlabel('Actual updates (thousands)');axes[0].set_ylabel('Fit body worker hours');axes[0].legend(fontsize=8)
    axes[1].set_xlabel('Executed complete epochs');axes[1].set_ylabel('People');axes[2].set_xlabel('Selected epoch (-1 fallback)');axes[2].set_ylabel('People')
    finish(fig,'06_ACTUAL_COST_AND_SELECTION')
    fig,axes=plt.subplots(2,1,figsize=(11,4.5))
    for left in [0,320,640]:axes[0].broken_barh([(left,320)],(1,1),facecolors='#88CCEE',edgecolors='white')
    axes[0].broken_barh([(186,512)],(0, .6),facecolors='#4477AA');axes[0].set_xlim(0,960);axes[0].set_yticks([.3,1.5],['One512 target span','Global320 inputs']);axes[0].set_xlabel('Record-local sample index; example phase only')
    axes[0].set_title('Valid-mask input reuse; no Hann/no padding; native EEG future up to319points')
    n=1001;prefix=n//320*320
    axes[1].broken_barh([(0,prefix)],(1,1),facecolors='#88CCEE');axes[1].broken_barh([(n-320,320)],(0,.6),facecolors='#EEAA33')
    axes[1].broken_barh([(prefix,n-prefix)],(2.2,.5),facecolors='#4477AA');axes[1].axvline(prefix,c='gray',ls='--');axes[1].set_xlim(600,1020)
    axes[1].set_yticks([.3,1.5,2.45],['True tail input','Unchanged prefix','Only appended suffix']);axes[1].set_xlabel('Synthetic N=1001 geometry; actual supervision also masks original Hann endpoints')
    finish(fig,'07_NATIVE_PHYSICAL_GEOMETRY')
    upstream=[r for r in table(D34/'report_v01/COSTS.csv') if r['role']=='HQ']
    inherited=dict(fits=3,updates=sum(int(r['updates']) for r in upstream),worker_wall_seconds=sum(float(r['worker_wall_seconds']) for r in upstream),
        scope='Original D34 shared HQ only, all426 TRAIN normalization and fixed3 TRAIN affine; no DECAF weights; no new calibration',input_protocol_sha256=p['original_D34_protocol_sha256'])
    save(out/'INHERITED_HQ_COST.json',inherited)
    save(out/'COMPLETED.json',dict(passed=True,methods=6,rules=18,people=882,new_blocks=2256,fit_costs=147,epoch_rows=len(epochs),figures=figures,
        source_sha256=sha(__file__),production_protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),elapsed_seconds=time.monotonic()-started,
        real_array_reads=0,model_state_decodes=0,expert_NN=0,optimizer_updates=0,
        uncertainty='Exploratory person bootstrap averaging3seeds within person; story-person confounded; repeated development VAL; no confirmatory/SOTA inference'))
    print(json.dumps(read(out/'COMPLETED.json')))


if __name__=='__main__':run()
