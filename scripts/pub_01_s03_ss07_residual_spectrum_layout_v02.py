"""Two D36 figure layout repairs and scalar digest only; no cache/FFT."""
import csv,json,hashlib,os
from pathlib import Path
os.sched_setaffinity(0,[0,1,2,3]);os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
def table(name):
    with (ROOT/'tables'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def run():
    assert json.loads((ROOT/'finalize_v02/EXIT.json').read_text())['exit_code']==0
    out=ROOT/'figure_layout_v02';out.mkdir(exist_ok=False)
    means=table('EQUAL_SEED_MEAN');family=table('FAMILY_FIXED49_CONTRIBUTION');bias=table('MACRO_BANDS_BIAS');person=table('PERSON_BANDS');lofo=table('LEAVE_ONE_FAMILY_OUT')
    bands=['0–0.5','0.5–1','1–2','2–4','4–8','8–16','16–32'];names=sorted({r['family'] for r in family})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,source in zip(axes,['HELD','IS']):
        bottom=np.zeros(7)
        for name,color in zip(names,['#4477AA','#66CCEE','#CC6677','#EECC66']):
            vals=[]
            for band in range(7):
                a=[float(r['err_C_power']) for r in family if r['source']==source and r['family']==name and int(r['band'])==band]
                den=next(float(r['err_C_power']) for r in means if r['source']==source and int(r['band'])==band)
                vals.append(float(np.mean(a))/den)
            ax.bar(range(7),vals,bottom=bottom,color=color,label=name);bottom+=vals
        ax.set_xticks(range(7),bands,rotation=30,ha='right');ax.set_ylim(0,1.05);ax.set_title(source+'; fixed49-person contributions');ax.set_ylabel('Fraction of C residual power');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'03_FAMILY_CONTRIBUTIONS_V02.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True);allraw=[float(r['raw_MSE_'+m]) for r in bias for m in ['T','W','C']]
    for ax,source in zip(axes,['HELD','IS']):
        rows=[r for r in bias if r['source']==source];raw=[np.mean([float(r['raw_MSE_'+m]) for r in rows]) for m in ['T','W','C']];bs=[np.mean([float(r['segment_bias_square_'+m]) for r in rows]) for m in ['T','W','C']]
        variance=np.array(raw)-bs;assert min(variance)>-2e-12
        ax.bar(range(3),variance,color='#4477AA',label='Mean centered MSE (no taper)');ax.bar(range(3),bs,bottom=variance,color='#EEAA33',label='Mean segment bias squared')
        ax.set_xticks(range(3),['T','W','C']);ax.set_ylim(0,max(allraw)*1.15);ax.set_title(source+'; raw no-taper MSE');ax.set_ylabel('Raw physical segment MSE');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'04_RAW_MSE_AND_BIAS_V02.png',dpi=180);plt.close(fig)
    band_digest=[]
    for r in means:
        band_digest.append(dict(source=r['source'],band=int(r['band']),target_power=float(r['target_power']),C_residual_target_ratio=float(r['err_C_target_ratio']),C_prediction_target_ratio=float(r['pred_C_power'])/float(r['target_power']),signed_residual_spectral_corr=float(r['signed_residual_spectral_corr'])))
    subjects=sorted({r['subject'] for r in person});positive=0;different=[]
    for subject in subjects:
        vals={}
        for source in ['HELD','IS']:
            rows=[r for r in person if r['subject']==subject and r['source']==source]
            vals[source]=sum(float(r['err_C_power']) for r in rows)/sum(float(r['target_power']) for r in rows)
        positive+=vals['HELD']>vals['IS'];different.append(dict(subject=subject,**vals))
    loo=[]
    for source in ['HELD','IS']:
        for seed in [1024,2026,31415]:
            for name in names:
                rows=[r for r in lofo if r['source']==source and int(r['seed'])==seed and r['removed_family']==name]
                pt=sum(float(r['target_power']) for r in rows);pT=sum(float(r['err_T_power']) for r in rows);pW=sum(float(r['err_W_power']) for r in rows);x=sum(float(r['err_TW_cross']) for r in rows)
                loo.append(dict(source=source,seed=seed,removed_family=name,remaining_people=int(rows[0]['people']),C_total_residual_target_ratio=sum(float(r['err_C_power']) for r in rows)/pt,signed_residual_spectral_corr=x/np.sqrt(pT*pW)))
    result=dict(passed=True,canonical_layout_figures=['03_FAMILY_CONTRIBUTIONS_V02.png','04_RAW_MSE_AND_BIAS_V02.png'],
        original_V01_preserved=True,change='Shorter unclipped vertical labels and shared raw-MSE panel scale; numeric tables unchanged',
        band_digest=band_digest,person_HELD_ratio_above_IS=positive,people=49,people_source_ratios=different,leave_one_family_out_total=loo,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),real_cache_reads=0,FFT_recomputations=0,NN=0,optimizer_updates=0)
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ['people_source_ratios','leave_one_family_out_total']}))
if __name__=='__main__':run()
