"""D34 scalar diagnostics and one presentation correction, no NN/array payload."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_strong_20261202')


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def run():
    root_summary=json.loads((ROOT/'COMPLETED.json').read_text());assert root_summary['neural_fits']==9
    src=ROOT/'report_v01';out=ROOT/'report_addendum_v02';out.mkdir(exist_ok=False)
    rules=table(src/'RULES.csv');people=table(src/'PEOPLE.csv');pairs=table(src/'PERSON_DELTAS.csv');cost=table(src/'COSTS.csv')
    diagnostics=[]
    for left,right in dict.fromkeys((r['left'],r['right']) for r in pairs):
        rows=[r for r in pairs if r['left']==left and r['right']==right];by={}
        for r in rows:by.setdefault(r['subject'],[]).append(r)
        avg=[{k:float(np.mean([float(r[k]) for r in group])) for k in ['delta_r','delta_MSE']} for group in by.values()]
        diagnostics.append(dict(left=left,right=right,people=len(avg),r_positive=sum(r['delta_r']>0 for r in avg),
            r_negative=sum(r['delta_r']<0 for r in avg),MSE_better=sum(r['delta_MSE']<0 for r in avg),
            mean_delta_r=float(np.mean([r['delta_r'] for r in avg])),mean_delta_MSE=float(np.mean([r['delta_MSE'] for r in avg]))))
    roles=[];endpoints=[]
    for role in ['HQ','DECAF_EEG','DECAF_FULL']:
        rows=[r for r in cost if r['role']==role]
        roles.append(dict(role=role,worker_h=sum(float(r['worker_wall_seconds']) for r in rows)/3600,
            CPU_h=sum(float(r['worker_CPU_seconds']) for r in rows)/3600,epochs=sum(int(r['epochs']) for r in rows),
            updates=sum(int(r['updates']) for r in rows),Popen_h=sum(json.loads((ROOT/'fits'/(r['role']+'_seed'+r['seed'])/'EXIT.json').read_text())['wall_seconds'] for r in rows)/3600))
    for job in root_summary['jobs']:
        folder=ROOT/'fits'/(job['role']+'_seed'+str(job['seed']));hist=json.loads((folder/'HISTORY.json').read_text())
        cal=json.loads((folder/'CALIBRATION_RECEIPT.json').read_text())
        endpoints.append(dict(role=job['role'],seed=job['seed'],epochs=job['epochs'],selected=job['selected_epoch'],
            first_TRAIN_loss=hist[0]['TRAIN_loss_mean_batches'],last_TRAIN_loss=hist[-1]['TRAIN_loss_mean_batches'],
            first_VAL_r=next(r['VAL']['r'] for r in hist if 'VAL' in r),selected_r=job['selected_uncalibrated']['r'],last_VAL_r=job['last_uncalibrated']['r'],
            constant_target_window_presentations=sum(r['constant_target_windows'] for r in hist),calibration_points=cal['TRAIN_points'],
            variance_degenerate=cal['variance_degenerate'],positive_slope_clipped=cal['positive_slope_clipped'],TRAIN_calibration_fit_MSE=cal['TRAIN_fit_MSE']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4));palette={'r':'#4477AA','no_warmup_r':'#EE7733','native_r':'#228833'}
    for j,role in enumerate(['HQ','DECAF_EEG','DECAF_FULL']):
        rows=[r for r in rules if r['method']==role]
        for k,key in enumerate(['r','no_warmup_r','native_r']):axes[0].scatter([j+(k-1)*.16]*3,[float(r[key]) for r in rows],color=palette[key],label=key if j==0 else None,s=25)
    axes[0].set_xticks(range(3),['HQ','DECAF EEG','DECAF full']);axes[0].set_ylabel('Correlation (native uses different aggregation)');axes[0].legend(fontsize=8)
    subjects=sorted({r['subject'] for r in people});a=[];b=[]
    for sub in subjects:
        a.append(np.mean([float(r['r']) for r in people if r['method']=='DECAF_EEG' and r['subject']==sub]))
        b.append(np.mean([float(r['r']) for r in people if r['method']=='DECAF_FULL' and r['subject']==sub]))
    axes[1].scatter(a,b,s=22,alpha=.8);lo=min(min(a),min(b));hi=max(max(a),max(b));axes[1].plot([lo,hi],[lo,hi],c='gray',ls='--')
    axes[1].set_xlabel('Matched EEG r, mean3seed');axes[1].set_ylabel('Full DECAF r, mean3seed')
    fig.tight_layout();fig.savefig(out/'05_SUPPORT_AND_PEOPLE_V02.png',dpi=180);plt.close(fig)
    result=dict(passed=True,presentation_correction='V01 fig05 colors cycled across roles while legend described only first role; V02 fixes metric colors, values unchanged; original preserved',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_scalar_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [src/'RULES.csv',src/'PEOPLE.csv',src/'PERSON_DELTAS.csv',src/'COSTS.csv']},
        paired_people=diagnostics,cost_by_role=roles,endpoints=endpoints,
        total_worker_h=sum(r['worker_h'] for r in roles),total_CPU_h=sum(r['CPU_h'] for r in roles),
        total_Popen_h=sum(r['Popen_h'] for r in roles),queue_h=root_summary['wall_seconds']/3600,
        NN=0,optimizer_updates=0,PT_NPY_NPZ_reads=0,new_fits=0)
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':run()
