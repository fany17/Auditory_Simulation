"""D36 scalar report V02: original EXIT1 plus independent finalize EXIT0, no cache IO."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
def read(p):return json.loads(p.read_text())
def table(name):
    with (ROOT/'tables'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def value(x):return float(x) if x!='NA' else float('nan')


def run():
    if not (ROOT/'COMPLETED.json').exists() or not (ROOT/'EXIT.json').exists():raise RuntimeError('Complete real diagnostic/EXIT required first')
    completed=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json')
    seal=read(ROOT/'finalize_v02/COMPLETED.json');finish=read(ROOT/'finalize_v02/EXIT.json')
    if not completed['passed'] or ex['exit_code']!=1 or not ex['true_Popen_wait'] or not seal['passed'] or finish['exit_code']!=0 or not finish['true_Popen_wait']:raise RuntimeError('Original completed calculation with cleanup EXIT1 and distinct actual finalize EXIT0 required')
    if seal['original_COMPUTATION_COMPLETED_sha256']!=hashlib.sha256((ROOT/'COMPLETED.json').read_bytes()).hexdigest() or seal['original_exit_sha256']!=hashlib.sha256((ROOT/'EXIT.json').read_bytes()).hexdigest():raise RuntimeError('Sealed original failed process binding')
    for entry in seal['table_files']:
        path=Path(entry['path'])
        if path.stat().st_size!=entry['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise RuntimeError('Read-only finalized table identity')
    started=time.monotonic();os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'report_v01';out.mkdir(exist_ok=False)
    macro=table('MACRO_BANDS');means=table('EQUAL_SEED_MEAN');family=table('FAMILY_FIXED49_CONTRIBUTION');bias=table('MACRO_BANDS_BIAS');person=table('PERSON_BANDS')
    bands=['0–0.5','0.5–1','1–2','2–4','4–8','8–16','16–32'];seeds=[1024,2026,31415];colors=['#4477AA','#CC6677']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    figures=[]
    def finish(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig);figures.append(name+'.png')
        total=sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file())
        if total>32*1024**2:raise RuntimeError('Persistent root32MiB includes scalar figures')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,method in zip(axes,['T','W','C']):
        for source,color in zip(['HELD','IS'],colors):
            rows=sorted([r for r in means if r['source']==source],key=lambda r:int(r['band']))
            ax.plot(range(7),[value(r['err_'+method+'_target_ratio']) for r in rows],color=color,lw=2,label=source+' energy mean')
            for seed in seeds:
                rows=sorted([r for r in macro if r['source']==source and int(r['seed'])==seed],key=lambda r:int(r['band']))
                ax.plot(range(7),[value(r['err_'+method+'_target_ratio']) for r in rows],color=color,alpha=.25,lw=.7)
        ax.set_xticks(range(7),bands,rotation=35,ha='right');ax.set_yscale('log');ax.set_title(method);ax.set_xlabel('Frequency band (Hz)');ax.set_ylabel('Residual / target tapered power');ax.legend(fontsize=7)
    finish(fig,'01_RESIDUAL_TARGET_POWER')
    fig,ax=plt.subplots(figsize=(10,4))
    for source,color in zip(['HELD','IS'],colors):
        rows=sorted([r for r in means if r['source']==source],key=lambda r:int(r['band']))
        ax.plot(range(7),[value(r['signed_residual_spectral_corr']) for r in rows],color=color,lw=2,label=source+' equal-seed energies')
        for seed in seeds:
            rows=sorted([r for r in macro if r['source']==source and int(r['seed'])==seed],key=lambda r:int(r['band']))
            ax.plot(range(7),[value(r['signed_residual_spectral_corr']) for r in rows],color=color,lw=.7,alpha=.3)
    ax.axhline(0,c='gray',lw=1);ax.set_ylim(-1.05,1.05);ax.set_xticks(range(7),bands);ax.set_ylabel('Pooled signed spectral correlation (not MSC)');ax.set_xlabel('Frequency band (Hz)');ax.legend(fontsize=8)
    finish(fig,'02_SIGNED_RESIDUAL_SPECTRAL_CORRELATION')
    names=sorted({r['family'] for r in family});fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,source in zip(axes,['HELD','IS']):
        bottom=np.zeros(7)
        for name,color in zip(names,['#4477AA','#66CCEE','#CC6677','#EECC66']):
            vals=[]
            for band in range(7):
                a=[float(r['err_C_power']) for r in family if r['source']==source and r['family']==name and int(r['band'])==band]
                total=next(float(r['err_C_power']) for r in means if r['source']==source and int(r['band'])==band)
                vals.append(float(np.mean(a))/total if total>0 else np.nan)
            ax.bar(range(7),vals,bottom=bottom,color=color,label=name);bottom+=vals
        ax.set_xticks(range(7),bands,rotation=30,ha='right');ax.set_ylim(0,1.05);ax.set_title(source);ax.set_ylabel('Fraction of C error power: fixed49-person contributions');ax.legend(fontsize=7)
    finish(fig,'03_FAMILY_CONTRIBUTIONS')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,source in zip(axes,['HELD','IS']):
        raw=[];bs=[]
        for method in ['T','W','C']:
            rows=[r for r in bias if r['source']==source]
            raw.append(np.mean([float(r['raw_MSE_'+method]) for r in rows]));bs.append(np.mean([float(r['segment_bias_square_'+method]) for r in rows]))
        variance=np.array(raw)-bs
        if (variance<-2e-12).any():raise RuntimeError('Raw variance decomposition scalar identity')
        ax.bar(range(3),np.maximum(variance,0),color='#4477AA',label='Mean centered no-taper MSE')
        ax.bar(range(3),bs,bottom=np.maximum(variance,0),color='#EEAA33',label='Mean segment bias squared')
        ax.set_xticks(range(3),['T','W','C']);ax.set_title(source);ax.set_ylabel('Raw physical segment MSE (different from tapered energy)');ax.legend(fontsize=7)
    finish(fig,'04_RAW_MSE_AND_BIAS')
    fig,ax=plt.subplots(figsize=(6,5));subjects=sorted({r['subject'] for r in person});pairs=[]
    for subject in subjects:
        values=[]
        for source in ['HELD','IS']:
            rows=[r for r in person if r['subject']==subject and r['source']==source]
            den=sum(float(r['target_power']) for r in rows)/3;num=sum(float(r['err_C_power']) for r in rows)/3
            values.append(num/den if den>0 else np.nan)
        pairs.append(values)
    pairs=np.array(pairs);ax.scatter(pairs[:,1],pairs[:,0],s=25,c=colors[0]);lo=float(np.nanmin(pairs));hi=float(np.nanmax(pairs));ax.plot([lo,hi],[lo,hi],c='gray',ls='--')
    ax.set_xlabel('IS C total residual / target tapered power');ax.set_ylabel('HELD C total residual / target tapered power');ax.set_title('49people;3seed energies averaged before ratio')
    finish(fig,'05_PERSON_SOURCE_HETEROGENEITY')
    # Complete descriptive compact table, never infer new decoder performance.
    compact=[]
    for source in ['HELD','IS']:
        rows=[r for r in means if r['source']==source];target=sum(float(r['target_power']) for r in rows)
        for method in ['T','W','C']:
            power=sum(float(r['err_'+method+'_power']) for r in rows)
            compact.append(dict(source=source,method=method,total_tapered_residual_power=power,total_tapered_target_power=target,residual_target_ratio=power/target if target>0 else 'NA'))
    per_seed=[]
    for source in ['HELD','IS']:
        for seed in seeds:
            rows=[r for r in macro if r['source']==source and int(r['seed'])==seed]
            target=sum(float(r['target_power']) for r in rows)
            cross=sum(float(r['err_TW_cross']) for r in rows)
            denominator=np.sqrt(sum(float(r['err_T_power']) for r in rows)*sum(float(r['err_W_power']) for r in rows))
            for method in ['T','W','C']:
                power=sum(float(r['err_'+method+'_power']) for r in rows)
                per_seed.append(dict(source=source,seed=seed,method=method,total_target_power=target,total_residual_power=power,residual_target_ratio=power/target if target>0 else 'NA',signed_TW_residual_spectral_corr=cross/denominator if denominator>0 else 'NA'))
    with (out/'TOTAL_POWER_BY_SEED.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,list(per_seed[0]));writer.writeheader();writer.writerows(per_seed)
    with (out/'TOTAL_POWER.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,list(compact[0]));w.writeheader();w.writerows(compact)
    result=dict(passed=True,figures=figures,total_power=compact,elapsed_seconds=time.monotonic()-started,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_scientific_worker_exit=1,finalization_exit=0,scientific_arrays_read=0,checkpoint_decodes=0,NN=0,optimizer_updates=0,root_bytes=sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file()),
        interpretation='CAL descriptive energy ratios and pooled signed correlation; no VAL score, new output selection, MSC or residual EEG-predictability claim')
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__':run()
