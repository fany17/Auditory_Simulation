"""D35 saved-scalar trajectory/cost diagnostics only, after full completion."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_hq_control_20261202')
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def mean(v):return statistics.mean(v)


def run():
    started=time.monotonic();p=read(ROOT/'PROTOCOL_V01.json');summary=read(ROOT/'SUMMARY.json')
    assert read(ROOT/'COMPLETED.json')['passed'] and read(ROOT/'EXIT.json')['exit_code']==0
    assert read(ROOT/'report_v01/COMPLETED.json')['passed']
    costs=table(ROOT/'report_v01/COSTS.csv');rows=[]
    for seed in p['seeds']:
        group=[]
        for subject in p['subjects']:
            folder=ROOT/'fits'/(str(seed)+'_'+subject);c=read(folder/'COMPLETED.json')
            assert read(folder/'EXIT.json')['exit_code']==0
            history=[read(folder/('EPOCH_'+str(i).zfill(3)+'.json')) for i in range(c['epochs'])]
            first,last=history[0],history[-1]
            group.append(dict(seed=seed,subject=subject,epochs=c['epochs'],selected_epoch=c['selected_epoch'],selected_prefix_updates=c['selected_prefix_updates'],
                initial_r=c['initial_r'],selected_r=c['selected_r'],last_r=last['r'],initial_MSE=c['initial_MSE'],selected_MSE=c['selected_MSE'],last_MSE=last['MSE'],
                last_minus_initial_r=last['r']-c['initial_r'],selected_minus_last_r=c['selected_r']-last['r'],
                first_epoch_online_TRAIN_loss=first['TRAIN_objective_window_weighted_batch_loss'],last_epoch_online_TRAIN_loss=last['TRAIN_objective_window_weighted_batch_loss'],
                online_TRAIN_loss_change=last['TRAIN_objective_window_weighted_batch_loss']-first['TRAIN_objective_window_weighted_batch_loss']))
        rows+=group
    seed_rows=[]
    for seed in p['seeds']:
        group=[r for r in rows if r['seed']==seed];cost=[r for r in costs if int(r['seed'])==seed]
        seed_rows.append(dict(seed=seed,selected_epoch_counts=dict(sorted(collections.Counter(r['selected_epoch'] for r in group).items())),
            executed_epoch_counts=dict(sorted(collections.Counter(r['epochs'] for r in group).items())),
            selected_prefix_updates=sum(r['selected_prefix_updates'] for r in group),
            last_r=mean(r['last_r'] for r in group),last_MSE=mean(r['last_MSE'] for r in group),
            last_r_below_initial=sum(r['last_minus_initial_r']<0 for r in group),online_TRAIN_loss_decreased=sum(r['online_TRAIN_loss_change']<0 for r in group),
            worker_hours=sum(float(r['worker_wall_seconds']) for r in cost)/3600,
            CPU_hours=sum(float(r['CPU_seconds']) for r in cost)/3600,
            Popen_wait_hours=sum(float(r['Popen_wait_wall_seconds']) for r in cost)/3600))
    inherited=read(ROOT/'report_v01/INHERITED_HQ_COST.json')
    result=dict(passed=True,seeds=seed_rows,mean_last_r=mean(r['last_r'] for r in seed_rows),mean_last_MSE=mean(r['last_MSE'] for r in seed_rows),
        last_r_below_initial=sum(r['last_minus_initial_r']<0 for r in rows),online_TRAIN_loss_decreased=sum(r['online_TRAIN_loss_change']<0 for r in rows),
        selected_strict_improvement=sum(r['selected_epoch']>=0 for r in rows),fallback_minus1=sum(r['selected_epoch']==-1 for r in rows),
        mean_online_TRAIN_loss_change=mean(r['online_TRAIN_loss_change'] for r in rows),
        worker_hours=summary['fit_body_worker_seconds']/3600,CPU_hours=summary['fit_CPU_seconds']/3600,queue_hours=summary['queue_wall_seconds']/3600,
        Popen_wait_worker_hours=summary['Popen_wait_worker_seconds']/3600,Popen_minus_fit_body_seconds=summary['Popen_wait_worker_seconds']-summary['fit_body_worker_seconds'],
        training_update_fraction_of_cap=summary['updates']/p['upper_3seeds_21passes']['updates'],
        selected_prefix_updates=sum(r['selected_prefix_updates'] for r in rows),
        inherited_shared_HQ_updates=inherited['updates'],inherited_shared_HQ_worker_hours=inherited['worker_wall_seconds']/3600,
        total_HQ_lineage_updates=summary['updates']+inherited['updates'],total_HQ_lineage_worker_hours=(summary['fit_body_worker_seconds']+inherited['worker_wall_seconds'])/3600,
        max_GPU_allocated=max(int(r['CUDA_peak_allocated']) for r in costs),max_GPU_reserved=max(int(r['CUDA_peak_reserved']) for r in costs),max_RSS=max(int(r['RSS_peak']) for r in costs),
        total_CURRENT_bytes=sum(int(r['CURRENT_bytes']) for r in costs),total_SELECTED_bytes=sum(int(r['SELECTED_bytes']) for r in costs),total_selected_cache_bytes=sum(int(r['selected_cache_bytes']) for r in costs),
        initial_reproduction_prediction_maxabs=max(float(r['initial_prediction_max_abs']) for r in costs),initial_reproduction_r_maxabs=max(float(r['initial_r_max_abs']) for r in costs),initial_reproduction_MSE_maxabs=max(float(r['initial_MSE_max_abs']) for r in costs),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-started,
        expert_NN=0,optimizer_updates=0,real_array_reads=0,
        interpretation='Online TRAIN loss is window-count-weighted batch objective along changing weights, not a fixed-parameter epoch rescore. Last/selected use already saved VAL scalars. Selection includes minus1 and reuses development VAL; no confirmatory inference.')
    out=ROOT/'scalar_diagnostics_v01';out.mkdir(exist_ok=False)
    with (out/'TRAJECTORY_ENDPOINTS.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'COMPLETED.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':run()
