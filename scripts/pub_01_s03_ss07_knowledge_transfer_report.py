"""Completion-gated scalar-only D49 tables/figures; no tensors/weights/NN/OLS."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_knowledge_transfer_20261204')
SEEDS=[1024,2026,31415];HEADS=['fused','local','context']


def need(x,msg):
    if not x:raise RuntimeError(msg)


def read(p):return json.loads(Path(p).read_text())


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def group(rows,key):
    result={}
    for r in rows:result.setdefault(r[key],[]).append(r)
    return result


def mean(rows,key):
    values=[float(r[key]) for r in rows];need(values and all(math.isfinite(v) for v in values),'Finite complete scalar mean')
    return sum(values)/len(values)


def csv_write(path,rows):
    need(rows,'Nonempty expected table '+str(path))
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)


def run():
    begin=time.monotonic();p=read(ROOT/'PROTOCOL_V01.json');done=read(ROOT/'COMPLETED.json');fit_done=read(ROOT/'FITS_COMPLETED.json')
    need(done['passed'] and done['updates']==1110960 and done['epochs']==360 and read(ROOT/'EXIT.json')['exit_code']==0 and read(ROOT/'SUPERVISOR_EXIT.json')['passed'],'Only full root completion/true exits')
    need(read(ROOT/'FINALIZE_EXIT.json')['exit_code']==0 and read(ROOT/'FINALIZE_EXIT.json')['true_Popen_wait'],'True finalize Popen.wait')
    for role in ['G','D']:
        for seed in SEEDS:
            folder=ROOT/'fits'/f'{role}_seed{seed}';x=read(folder/'EXIT.json');f=read(folder/'COMPLETED.json')
            need(x['true_Popen_wait'] and x['exit_code']==0 and f['passed'] and f['updates']==185160 and f['epochs']==60,'All six true fit exits')
            need(f['process']=={k:x[k] for k in ['PID','UID','startticks']},'Same actual worker')
    target=ROOT/'report_v01';target.mkdir(exist_ok=False)
    inv=read(Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_seawave_seen_reference_20261106/INVENTORY.json'))
    rows={r['record']:r for r in inv['phase_records']['val']};blocks=[];rules=[];people=[];stories=[];history=[];fit_cost=[];available={}
    def add(rule,values,source,available_flag=True):
        if not available_flag:
            rules.append(dict(rule=rule,available=False,r=None,MSE=None,source=source,people=49,blocks=752));available[rule]=False;return
        need(len(values)==752 and len({(b['record'],int(b['start'])) for b in values})==752,'Full unique original blocks '+rule)
        augmented=[]
        for b in values:
            record=b['record'];need(record in rows and math.isfinite(float(b['r'])) and math.isfinite(float(b['MSE'])),'Only finite old support')
            augmented.append(dict(rule=rule,subject=b['subject'],record=record,story=rows[record]['story'],source_family=rows[record]['source_family'],start=int(b['start']),samples=int(b['samples']),r=float(b['r']),MSE=float(b['MSE'])))
        persons=[dict(rule=rule,subject=s,blocks=len(v),r=mean(v,'r'),MSE=mean(v,'MSE')) for s,v in sorted(group(augmented,'subject').items())]
        need(len(persons)==49,'Fixed49 people '+rule)
        blocks.extend(augmented);people.extend(persons);rules.append(dict(rule=rule,available=True,r=mean(persons,'r'),MSE=mean(persons,'MSE'),source=source,people=49,blocks=752));available[rule]=True
        for story,v in sorted(group(augmented,'story').items()):
            person=[dict(subject=s,r=mean(bs,'r'),MSE=mean(bs,'MSE')) for s,bs in group(v,'subject').items()]
            stories.append(dict(rule=rule,story=story,people=len(person),blocks=len(v),r=mean(person,'r'),MSE=mean(person,'MSE')))
    for role in ['G','D']:
        for seed in SEEDS:
            folder=ROOT/'fits'/f'{role}_seed{seed}';result=read(folder/'COMPLETED.json');fit_cost.append(result)
            for label in ['SELECTED','FINAL']:
                metric=read(folder/(label+'_METRICS.json'))['envelope']
                for head in HEADS:add(f'{role}{seed}_{label}_{head.upper()}',metric[head]['blocks'],str(folder/(label+'_METRICS.json')))
            cal=folder/'CALIBRATED_SELECTED_METRICS.json'
            add(f'{role}{seed}',read(cal)['blocks'] if result['calibration_valid'] else [],str(cal),result['calibration_valid'])
            for epoch in range(60):history.append(dict(role=role,seed=seed,**read(folder/f'EPOCH_{epoch:03}.json')))
    with (ROOT/'REFERENCE_BRIDGE.csv').open() as f:bridge=list(csv.DictReader(f))
    need(len(bridge)==7520,'All original bridges retained')
    for arch in ['T','W','E']:
        for seed in SEEDS:add(f'{arch}{seed}',[b for b in bridge if b['architecture']==arch and int(b['seed'])==seed],str(ROOT/'REFERENCE_BRIDGE.csv'))
    refs=read(ROOT/'REFERENCE_METRICS.json')
    for rule in ['T3','W3','E3','C6','ETW9']:add(rule,refs[rule]['blocks'],str(ROOT/'REFERENCE_METRICS.json'))
    ensemble=read(ROOT/'ENSEMBLE_SUMMARY.json')['rules']
    for rule in ['G3','D3']:
        valid=next(r['available'] for r in ensemble if r['rule']==rule)
        add(rule,read(ROOT/(rule+'_METRICS.json'))['blocks'] if valid else [],str(ROOT/(rule+'_METRICS.json')),valid)
    need(len(rules)==58 and len(history)==360,'Complete prescribed saved-score and trajectory views')
    pairs=[]
    for seed in SEEDS:
        pairs.append((f'D{seed}',f'G{seed}'))
        for role in ['G','D']:
            for other in ['E','T','W']:pairs.append((f'{role}{seed}',f'{other}{seed}'))
    for role in ['G3','D3']:
        for ref in ['T3','W3','E3','C6','ETW9']:pairs.append((role,ref))
    pairs.append(('D3','G3'));need(len(pairs)==32,'Fixed32 main contrasts, no weight/seed search')
    pindex={(b['rule'],b['subject']):b for b in people};sindex={(b['rule'],b['story']):b for b in stories};paired=[];pair_people=[];pair_stories=[]
    for left,right in pairs:
        if not (available[left] and available[right]):
            paired.append(dict(left=left,right=right,available=False,people=49,delta_r=None,delta_MSE=None,reason='Required selected TRAIN calibration failed; no subset comparison'));continue
        current=[]
        for subject in sorted({b['subject'] for b in people if b['rule']==left}):
            a,b=pindex[left,subject],pindex[right,subject];current.append(dict(left=left,right=right,subject=subject,delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']))
        pair_people.extend(current);paired.append(dict(left=left,right=right,available=True,people=49,delta_r=mean(current,'delta_r'),delta_MSE=mean(current,'delta_MSE'),positive_r=sum(b['delta_r']>0 for b in current),negative_r=sum(b['delta_r']<0 for b in current),MSE_better=sum(b['delta_MSE']<0 for b in current),MSE_worse=sum(b['delta_MSE']>0 for b in current)))
        for story in sorted({b['story'] for b in stories if b['rule']==left}):
            a,b=sindex[left,story],sindex[right,story];need(a['people']==b['people'],'Same story-person support');pair_stories.append(dict(left=left,right=right,story=story,people=a['people'],delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']))
    # CSV values are scalar copies or arithmetic on already saved scalar scores.
    flat_history=[]
    for h in history:
        row={k:v for k,v in h.items() if not isinstance(v,(dict,list))}
        for key in ['branch_r','branch_MSE']:
            for head,value in h[key].items():row[key+'_'+head]=value
        flat_history.append(row)
    tables=dict(BLOCKS=blocks,PEOPLE=people,RULES=rules,STORIES=stories,PAIR_PEOPLE=pair_people,PAIR_SUMMARY=paired,PAIR_STORIES=pair_stories,HISTORY=flat_history)
    for name,values in tables.items():csv_write(target/(name+'.csv'),values)
    teacher=read(ROOT/'TEACHER_COMPLETED.json');supervisor=read(ROOT/'SUPERVISOR_EXIT.json');pccold=[]
    for seed in SEEDS:pccold.append(read(Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_long_window_joint_acoustics_20261203/fits')/f'L_E_seed{seed}'/'COMPLETED.json'))
    cost=dict(new_teacher=teacher,new_six_students=fit_cost,new_optimizer_updates=sum(f['updates'] for f in fit_cost),new_worker_wall_seconds=sum(f['wall_seconds'] for f in fit_cost),new_worker_CPU_seconds=sum(f['CPU_seconds'] for f in fit_cost),supervisor=supervisor,
        teacher_new_W_calls=teacher['counters']['W_calls'],teacher_new_T_E_NN=0,student_selected_calibration_included_in_fit_wall=True,student_selected_calibration_wall_seconds=sum(f['TRAIN_calibration']['wall_seconds'] for f in fit_cost),
        old_PCC_control_cost=pccold,old_T_W_E_training_and_cache_cost_is_inherited_not_free=True,projected_resource_budget=p['forecast'],formal_engineering_updates=0,postprocessing_new_NN=0,postprocessing_OLS=0)
    (target/'COST_LEDGER.json').write_text(json.dumps(cost,indent=2,allow_nan=False)+'\n')
    summary=dict(rules=rules,pairs=paired,table_rows={k:len(v) for k,v in tables.items()},calibration_failed=[f'{f["role"]}{f["seed"]}' for f in fit_cost if not f['calibration_valid']],
        new_updates=1110960,teacher_new_W_calls=18528,scientific_array_reads=0,new_NN=0,new_OLS=0,wall_seconds=time.monotonic()-begin)
    (target/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    need(sum(f.stat().st_size for f in target.iterdir())<32*1024**2,'Bounded scalar report footprint')
    (target/'COMPLETED.json').write_text(json.dumps(dict(passed=True,protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),scientific_array_reads=0,new_NN=0,new_OLS=0,table_rows=summary['table_rows']),indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':run()
