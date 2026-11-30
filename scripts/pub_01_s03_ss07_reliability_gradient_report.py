"""D32 scalar-only summaries/figures; published VAL metric CSV only, no arrays."""
import csv
import hashlib
import json
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_reliability_gradient_diagnostic_20261130')
BASE=ROOT.parent
METHODS=['BATCH_STEP512','BATCH_WINDOW512','PERSON_WINDOW512','PERSON_BLOCK3840_CLAMP','PERSON_BLOCK3840_PHYSICAL_DEFINED']
SHORT=['step512','window512','person512','person3840 C','person3840 R']
SEEDS=[1024,2026,31415]


def main():
    wall,cpu=time.monotonic(),time.process_time()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def load(path):
        with Path(path).open() as f:return list(csv.DictReader(f))
    def save(name,rows):
        with (out/name).open('x',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    completed=json.loads((ROOT/'COMPLETED.json').read_text());exit=json.loads((ROOT/'EXIT.json').read_text())
    assert completed['passed'] and exit['exit_code']==0
    out=ROOT/'report01';out.mkdir()
    rows=load(ROOT/'OBJECTIVE_GRADIENTS.csv');weights=load(ROOT/'PERSON_WEIGHTS.csv')
    lookup={(int(r['seed']),r['arm'],r['state'],r['method']):r for r in rows}
    # These are already-published metric tables, not new VAL data or gradients.
    old=load(BASE/'s03_reliability_fusion_20261130/RULES.csv')
    ref=load(BASE/'s03_fixed_fusion_diagnostic_20261130/RULES.csv')
    val={(int(r['seed']),r['arm']):float(r['r']) for r in old}
    C={s:float(next(r['r'] for r in ref if r['rule']==f'C_{s}')) for s in SEEDS}
    delta=[];k_initial=[]
    for seed in SEEDS:
        for arm in ['K','I','H']:
            for method in METHODS:
                a,b=lookup[seed,arm,'initial',method],lookup[seed,arm,'final',method]
                delta.append(dict(seed=seed,arm=arm,method=method,
                    **{'TRAIN_final_minus_initial_'+m:float(b[m])-float(a[m]) for m in ['MSE','r','objective']},
                    published_VAL_r_minus_C=val[seed,arm]-C[seed]))
        for method in METHODS:
            r=lookup[seed,'K','initial',method]
            k_initial.append(dict(seed=seed,method=method,MSE=float(r['MSE']),r=float(r['r']),
                 dMSE_db=float(r['bias_dMSE']),dPearson_loss_db=float(r['bias_dPearson_loss']),
                 weighted_MSE_derivative=.8*float(r['bias_dMSE']),weighted_Pearson_derivative=.2*float(r['bias_dPearson_loss']),
                 weighted_combined_derivative=float(r['bias_weighted_combined_derivative']),weighted_norm_ratio=float(r['weighted_norm_ratio'])))
    save('FIXED_PARAMETER_DELTAS.csv',delta);save('K_INITIAL_SIGNED_GRADIENTS.csv',k_initial)
    fig,axs=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
    for ax,seed in zip(axs,SEEDS):
        rs=[r for r in k_initial if r['seed']==seed];x=np.arange(5)
        ax.bar(x-.14,[r['weighted_MSE_derivative'] for r in rs],width=.28,color='#4477AA',label='.8 dMSE/db')
        ax.bar(x+.14,[r['weighted_Pearson_derivative'] for r in rs],width=.28,color='#CC6677',label='.2 d(1-r)/db')
        ax.plot(x,[r['weighted_combined_derivative'] for r in rs],'ko-',markersize=3,label='sum')
        ax.axhline(0,color='0.5',lw=.8);ax.set_xticks(x,SHORT,rotation=45,ha='right')
        ax.set(title=f'K initial, seed{seed}',ylabel='Signed derivative with respect to bias b')
        ax.spines[['top','right']].set_visible(False)
    axs[2].legend(fontsize=8);fig.suptitle('Negative static derivative favors increasing T weight; not an Adam update')
    fig.savefig(out/'01_K_SIGNED_COMPONENT_GRADIENTS.png',dpi=180);plt.close(fig)
    rs=[r for r in weights if r['frame']=='512'];x=np.arange(len(rs))
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for ax,prefix,title in zip(axs,['batch_step','batch_window'],['Original batch step equal','Batch window-count weighted']):
        for component,color,style in [('MSE','#4477AA','-'),('Pearson','#CC6677','--')]:
            ax.plot(x,[49*float(r[f'{prefix}_{component}_coefficient']) for r in rs],style,color=color,label=component,lw=1.4)
        ax.scatter(x,[float(r['window_to_macro_ratio']) for r in rs],s=10,color='0.65',label='window fraction ratio')
        ax.axhline(1,color='0.3',lw=.8);ax.set(title=title,xlabel='All49 people in fixed order',ylabel='Coefficient / (1/49)')
        ax.spines[['top','right']].set_visible(False)
    axs[1].legend(fontsize=8);fig.suptitle('Input-geometry weights; no person selected by influence or score')
    fig.savefig(out/'02_PERSON_OBJECTIVE_WEIGHTS.png',dpi=180);plt.close(fig)
    profiles=[(s,a,e) for s in SEEDS for a in ['K','I','H'] for e in ['initial','final']]
    labels=[f'{s} {a} {e[:1]}' for s,a,e in profiles]
    ratios=np.asarray([[float(lookup[s,a,e,m]['weighted_norm_ratio']) for m in METHODS] for s,a,e in profiles])
    cosines=np.asarray([[float(lookup[s,a,e,m]['cosine_MSE_Pearson']) for m in METHODS] for s,a,e in profiles])
    fig,axs=plt.subplots(1,2,figsize=(12,8.5),layout='constrained')
    for ax,data,title in zip(axs,[np.log10(ratios),cosines],['log10(||.8 gMSE|| / ||.2 gPearson||)','Cosine of raw MSE and Pearson-loss gradients']):
        im=ax.imshow(data,aspect='auto',cmap='coolwarm',vmin=-1 if 'Cosine' in title else None,vmax=1 if 'Cosine' in title else None)
        ax.set_xticks(range(5),SHORT,rotation=35,ha='right');ax.set_yticks(range(18),labels,fontsize=8);ax.set_title(title,fontsize=10)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('All18 fixed parameter states; full vector/WD terms stay on2203')
    fig.savefig(out/'03_ALL_STATE_GRADIENT_SCALES.png',dpi=180);plt.close(fig)
    profiles=[(s,a) for s in SEEDS for a in ['K','I','H']]
    fig,axs=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    for ax,metric,title in zip(axs,['objective','r'],['Static TRAIN objective: final - initial','Static TRAIN r: final - initial']):
        array=np.asarray([[next(r[f'TRAIN_final_minus_initial_{metric}'] for r in delta if r['seed']==s and r['arm']==a and r['method']==m) for m in METHODS] for s,a in profiles])
        lim=float(np.max(np.abs(array)));im=ax.imshow(array,aspect='auto',cmap='coolwarm',vmin=-lim,vmax=lim)
        ax.set_xticks(range(5),SHORT,rotation=35,ha='right');ax.set_yticks(range(9),[f'{s} {a}' for s,a in profiles]);ax.set_title(title,fontsize=10)
        for j in range(9):
            for k in range(5):ax.text(k,j,f'{array[j,k]:+.1e}',ha='center',va='center',fontsize=7,color='black')
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('Fixed snapshots reevaluated on TRAIN; published VAL deltas stay negative')
    fig.savefig(out/'04_STATIC_TRAIN_CHANGES.png',dpi=180);plt.close(fig)
    initial=[r for r in rows if r['state']=='initial'];final=[r for r in rows if r['state']=='final']
    summary=dict(K_initial_negative_combined_all15=all(r['weighted_combined_derivative']<0 for r in k_initial),
        K_initial_weighted_norm_ratio_range=[min(r['weighted_norm_ratio'] for r in k_initial),max(r['weighted_norm_ratio'] for r in k_initial)],
        all_state_weighted_norm_ratio_range=[min(float(r['weighted_norm_ratio']) for r in rows),max(float(r['weighted_norm_ratio']) for r in rows)],
        TRAIN_objective_improved_states_methods=sum(r['TRAIN_final_minus_initial_objective']<0 for r in delta),total_state_method_changes=len(delta),
        TRAIN_r_improved_states_methods=sum(r['TRAIN_final_minus_initial_r']>0 for r in delta),
        person_window_ratio_range=[min(float(r['window_to_macro_ratio']) for r in rs),max(float(r['window_to_macro_ratio']) for r in rs)],
        actual_step_MSE_person_ratio_range=[min(49*float(r['batch_step_MSE_coefficient']) for r in rs),max(49*float(r['batch_step_MSE_coefficient']) for r in rs)],
        K_initial=k_initial,fixed_parameter_changes=delta,
        cache_or_parameter_reads=0,expert_NN_calls=0,optimizer_updates=0,VAL_array_reads=0,
        published_VAL_scalar_tables_read=2,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        elapsed_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary))


if __name__=='__main__':main()
