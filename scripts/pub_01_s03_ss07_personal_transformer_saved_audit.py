"""Independent D29 saved-evidence audit. No production imports, signal or NN.

Decode trusted owned tensor checkpoints on2203 only to check identities, Adam
steps, selected fallback and final-state binding. Never instantiate a model.
"""
import ast
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import traceback

import torch

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')
OUT=ROOT/'saved_audit_v01'
EXPECTED='a3b8147de984afa4b01fd5f87e3ae8549ca882e9f344207d20dc382f5dc6c2c7'
START=time.monotonic();CPU=time.process_time();ASSERTIONS=0;HASHES={}


def need(ok,reason):
    global ASSERTIONS
    ASSERTIONS+=1
    if not ok:raise AssertionError(reason)


def near(a,b,reason,tol=1e-12):
    need(math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=tol,reason)


def read(path):return json.loads(Path(path).read_text())


def digest(path):
    path=Path(path)
    if str(path) not in HASHES:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for part in iter(lambda:f.read(1048576),b''):h.update(part)
        HASHES[str(path)]=h.hexdigest()
    return HASHES[str(path)]


def csv_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def key(row):return tuple(row[k] for k in ('pid','uid','startticks'))


def original_live(row):
    p=Path(f"/proc/{row['pid']}")
    try:
        f=(p/'stat').read_text().rsplit(')',1)[1].split()
        return (row['pid'],p.stat().st_uid,int(f[19]))==key(row) and f[0] not in ('Z','X')
    except (FileNotFoundError,ProcessLookupError):return False


def geometry(rows):
    total=steps=native=nominal=valid=unique=0;offset=0
    for row in rows:
        length=row['common_samples'];count=(length-512)//6+1
        original=list(range(0,length-192+1,96))
        positive_first=[s+1 for s in original];positive_last=[s+190 for s in original]
        for i in range(count):
            a=i*6;valid+=max(0,min(a+512,original[-1]+191)-max(a,1))
        start=0
        while start<count:
            end=min(count,start+8-(offset+start)%8)
            # Enumerate the complete original native grid's positive supports
            # by bisect, independent of production neighbour-range formulas.
            native+=max(0,bisect_right(positive_first,(end-1)*6+511)-bisect_left(positive_last,start*6))
            start=end
        total+=count;nominal+=count*512;unique+=(count-1)*6+512;offset+=count
    steps=(total+7)//8
    return dict(physical512_spans=total,optimizer_updates=steps,nominal_target_points=nominal,
                valid_target_points=valid,native192_windows=native,native192_input_sample_times=native*192,
                native_forward_batches=steps,unique_target_sample_times=unique)


def simulate(initial,history,updates_per_epoch):
    best_epoch=-1;best=initial;stale=0
    for i,row in enumerate(history):
        need(stale<5,'No epoch after patience exhausted')
        need(row['epoch']==i and row['updates']==(i+1)*updates_per_epoch,'Sequential complete epoch/update budget')
        need(math.isfinite(row['r']) and math.isfinite(row['MSE']) and row['MSE']>=0,'Finite saved scores')
        if row['r']>best:best=row['r'];best_epoch=i;stale=0
        else:stale+=1
        need(row['stale']==stale,'Actual strict higher-r stale counter')
    need(len(history)==21 or stale==5,'Only original patience5 or21epoch ceiling')
    need(5<=len(history)<=21,'Complete personal epoch budget')
    return best_epoch,best,stale


def selfcheck():
    h=[dict(epoch=i,updates=(i+1)*3,r=.2,MSE=.1,stale=i+1) for i in range(5)]
    need(simulate(.2,h,3)[0]==-1,'Tie preserves epoch-minus1')
    bad=[dict(x) for x in h];bad[-1]['stale']=4
    caught=False
    try:simulate(.2,bad,3)
    except AssertionError:caught=True
    need(caught,'Incorrect patience evidence rejected')
    bad=[dict(x) for x in h];bad[0]['updates']=4
    caught=False
    try:simulate(.2,bad,3)
    except AssertionError:caught=True
    need(caught,'Incorrect optimizer count rejected')


def block_mean(data,label,eligibility,record,subject):
    blocks=data['blocks'];seen=set()
    for b in blocks:
        k=(b['record'],b['start']);need(k not in seen,label+' unique block');seen.add(k)
        expected=eligibility[k]
        need(b['record']==record and b['subject']==subject,label+' exact individual record')
        need(expected['eligible'] and b['samples']==expected['samples'],label+' fixed eligible support')
        need(math.isfinite(b['r']) and -1<=b['r']<=1 and math.isfinite(b['MSE']) and b['MSE']>=0,label+' finite block metrics')
    for metric in ('r','MSE'):near(statistics.fmean(b[metric] for b in blocks),data[metric],label+' block mean '+metric)
    need(seen=={k for k,v in eligibility.items() if k[0]==record and v['eligible']},label+' all expected blocks')


def audit():
    torch.set_num_threads(1)
    selfcheck()
    protocol=read(ROOT/'PROTOCOL_V01.json');inv=read(ROOT/'INPUTS.json')
    need(digest(ROOT/'PROTOCOL_V01.json')==EXPECTED,'Exact formal protocol')
    need(digest(ROOT/'INPUTS.json')==protocol['inputs_sha256'],'Actual frozen cohort')
    review=read(ROOT/'FORMAL_EXECUTION_REVIEW.json')
    need(review['passed'] and review['protocol_sha256']==EXPECTED,'Original independent execution approval')
    for file,h in protocol['sources'].items():need(digest(file)==h,'Immutable formal source '+file)
    for file,h in protocol['engineering'].items():need(digest(file)==h,'Frozen engineering '+file)
    for file,h in inv['assets'].items():need(digest(file)==h,'Inherited asset '+file)
    for file,expected in inv['inputs'].items():
        actual=Path(file).stat();need((actual.st_size,actual.st_mtime_ns)==(expected['bytes'],expected['mtime_ns']),'Frozen input metadata '+file)
    source=read('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_seawave_seen_reference_20261106/INVENTORY.json')
    need(inv['phases']==source['phase_records'] and inv['subjects']==source['subjects'],'Exact D27 cohort/order')
    need(len(inv['subjects'])==49 and inv['seeds']==[1024,2026,31415],'Three original seeds and49 people')
    names=inv['subjects'];seeds=inv['seeds'];geos={}
    for subject in names:
        rows=[r for r in inv['phases']['train'] if r['subject']==subject]
        need(rows==inv['personal_train'][subject] and all(r['phase']=='train' for r in rows),'Only exact own TRAIN')
        geos[subject]=geometry(rows)
        for k in ('physical512_spans','optimizer_updates','nominal_target_points','valid_target_points','native192_windows','native192_input_sample_times'):
            need(geos[subject][k]==inv['budgets']['8'][subject][k],'Independent per-case geometry '+k)
    mask=read('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
    eligible={(b['record'],b['start']):b for b in mask['blocks']}
    original_weights={}
    shared={}
    for seed in seeds:
        original_weights[seed]=torch.load(inv['references'][str(seed)]['checkpoint'],map_location='cpu',weights_only=True)['model']
        for b in read(inv['references'][str(seed)]['existing_shared_metrics'])['metrics']['segments']:
            shared[seed,b['record'],b['start']]=b
    expected_cases={f'{seed}_{subject}' for seed in seeds for subject in names}
    need({p.name.removesuffix('_PROCESS.json') for p in (ROOT/'workers').glob('*_PROCESS.json')}==expected_cases,'Exactly147 registrations')
    need({p.name.removesuffix('_EXIT.json') for p in (ROOT/'workers').glob('*_EXIT.json')}==expected_cases,'Exactly147 exits')
    need(not list((ROOT/'workers').glob('*FAILURE.json')) and not (ROOT/'QUEUE_FAILURE.json').exists(),'No hidden formal failure')
    details=[];all_blocks={};all_people={};all_epochs={};hash_rows=[];flat_costs={};maximum_incumbent_error=0.
    total_cost=defaultdict(float);stops=defaultdict(int)
    for seed in seeds:
      for subject in names:
        label=f'{seed}_{subject}';folder=ROOT/f'fits/seed{seed}/{subject}'
        registered=read(ROOT/f'workers/{label}_PROCESS.json');exit=read(ROOT/f'workers/{label}_EXIT.json');end=read(folder/'COMPLETED.json')
        need(end['passed'] and end['seed']==seed and end['subject']==subject,'Successful exact case')
        need(key(end['process'])==key(registered)==key(exit),'Actual worker identity binding')
        need(end['process']['GPU']==registered['GPU'] and registered['argv'][-4:]==['--seed',str(seed),'--subject',subject],'Actual registered argv/GPU')
        need(exit['returncode']==0 and exit['complete'] and exit['actual_Popen_wait'] and exit['completion_check_error'] is None,'Authentic successful wait')
        need(key(exit['supervisor'])==key(registered['supervisor']),'True supervisor binding')
        need(not original_live(registered) and not original_live(registered['supervisor']),'Original worker and supervisor no longer live')
        need(end['protocol_sha256']==exit['protocol_sha256']==registered['protocol_sha256']==EXPECTED,'Exact case protocol')
        need(end['old_test_external_reads']==0 and end['Ccap_and_statistics_fixed'] and end['original_complete_shared_FT_reused'],'Actual declared data/model boundary')
        initial=read(folder/'EPOCH_MINUS1.json');selected=read(folder/'SELECTED_VAL.json')
        val_record=next(v['record'] for v in inv['phases']['val'] if v['subject']==subject)
        block_mean(initial,label+' incumbent',eligible,val_record,subject);block_mean(selected,label+' selected',eligible,val_record,subject)
        need(initial['passed'] and initial['epoch']==-1 and initial['updates']==0,'Real eligible incumbent')
        for b in initial['blocks']:
            ref=shared[seed,b['record'],b['start']]
            for m in ('r','MSE'):
                d=abs(ref[m]-b[m]);maximum_incumbent_error=max(maximum_incumbent_error,d)
                need(d<=1e-4,'Original incumbent block tolerance')
        paths=sorted(p for p in folder.glob('EPOCH_*.json') if re.fullmatch(r'EPOCH_\d{3}\.json',p.name))
        history=[read(p) for p in paths]
        best,score,stale=simulate(initial['r'],history,geos[subject]['optimizer_updates'])
        need(end['epochs']==len(history) and end['updates']==history[-1]['updates'],'Real total epoch/update count')
        need(end['selected_epoch']==best and end['selected_prefix_updates']==(best+1)*geos[subject]['optimizer_updates'],'Exact selected point/cost')
        near(end['selected_r'],score,'Selected r');near(selected['r'],score,'Selected block aggregate r')
        chosen=initial if best==-1 else history[best]
        near(selected['MSE'],chosen['MSE'],'r-selected MSE retained');near(end['selected_MSE'],selected['MSE'],'Completed MSE')
        if best==-1:need(selected['blocks']==initial['blocks'],'Fallback block evidence unchanged')
        for row in history:
            for k,v in row['complete_pass_accounting'].items():need(v==geos[subject][k],'Actual full pass accounting '+k)
            all_epochs[seed,subject,row['epoch']]=row
        all_epochs[seed,subject,-1]=initial
        for k,v in end['training'].items():need(v==len(history)*geos[subject][k],'Cumulative training accounting '+k)
        for k,v in end['validation'].items():need(v==(len(history)+1)*initial['validation_cost'][k],'Real initial+epoch validation cost '+k)
        need(end['peak_CUDA_reserved']<=8*1024**3 and 0<=end['CPU_seconds']<=end['elapsed_seconds']*4.1,'Resource bounds and valid CPU/wall cost')
        need(exit['worker_wall_seconds_observed']>=end['elapsed_seconds'],'Supervisor wall includes real worker lifetime')
        for name,field in [('SELECTED.pt','selected_checkpoint_sha256'),('CURRENT.pt','final_CURRENT_sha256')]:
            need(digest(folder/name)==end[field] and (folder/name).stat().st_size==end['checkpoint_bytes'][name],'Final artifact byte binding '+name)
            hash_rows.append(dict(case=label,artifact=name,bytes=(folder/name).stat().st_size,sha256=end[field]))
        # Trusted owned checkpoint tensors only; no model constructed or run.
        cp=torch.load(folder/'SELECTED.pt',map_location='cpu',weights_only=True)
        cur=torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)
        for obj in (cp,cur):
            need(obj['seed']==seed and obj['subject']==subject and obj['protocol_sha256']==EXPECTED,'Decoded checkpoint metadata')
            need(obj['model'].keys()==original_weights[seed].keys(),'Only original trainable network keys')
            need(sum(v.numel() for v in obj['model'].values())==3372617,'Decoded network parameter count')
            for k,v in obj['model'].items():need(v.shape==original_weights[seed][k].shape and v.dtype==original_weights[seed][k].dtype and bool(torch.isfinite(v).all()),'Finite actual network tensor '+k)
        need(cp['epoch']==best and cp['fixed_Ccap_sha256']==digest(inv['references'][str(seed)]['coefficient']),'Selected metadata/fixed readout binding')
        need(cp['fixed_TRAIN_transforms_sha256']==cur['fixed_TRAIN_transforms_sha256']==digest(inv['references'][str(seed)]['train_transform']),'Actual fixed TRAIN-transform binding')
        need(cur['final_state_complete'] and cur['selected_external']=='SELECTED.pt' and 'best_model' not in cur,'Completed CURRENT compact binding')
        need(cur['selected_checkpoint_sha256']==end['selected_checkpoint_sha256'] and cur['updates']==end['updates'] and cur['epoch']==end['epochs'] and cur['next_step']==0,'Actual final cursor')
        need(cur['best_epoch']==best and cur['best_score']==score and cur['best_metrics']==selected,'Actual final selection state')
        need(cur['history']==history and cur['training']==end['training'] and cur['validation']==end['validation'],'Actual decoded history/counters')
        need(len(cur['optimizer']['state'])==166 and all(int(v['step'])==end['updates'] for v in cur['optimizer']['state'].values()),'All166 actual Adam counters')
        for v in cur['optimizer']['state'].values():
            need(bool(torch.isfinite(v['exp_avg']).all()) and bool(torch.isfinite(v['exp_avg_sq']).all()),'Finite actual Adam moments')
        need(all(k in cur for k in ('RNG','scheduler')) and len(cur['RNG']['numpy']['values'])==624,'Saved RNG/scheduler material only, not tested resume')
        if best==-1:
            need(all(torch.equal(v,original_weights[seed][k]) for k,v in cp['model'].items()),'Actual fallback weights equal original shared weight')
        if best==len(history)-1:
            need(all(torch.equal(v,cur['model'][k]) for k,v in cp['model'].items()),'Last-selected weights equal final weights')
        timing=[]
        for line in (ROOT/f'workers/{label}.log').read_text().splitlines():
            if line.startswith('{'):
                value=ast.literal_eval(line)
                if value.get('event')=='worker_timing':timing.append(value)
        need(len(timing)==1,'One actual worker final timing line')
        timing[0].pop('event');need(timing[0]==end,'Actual worker timing matches final receipt')
        for metric in ('r','MSE'):
            all_people[seed,subject,'Transformer_shared',metric]=initial[metric]
            all_people[seed,subject,'Transformer_personal',metric]=selected[metric]
        for b in selected['blocks']:all_blocks[seed,b['record'],b['start']]=b
        row=dict(seed=seed,subject=subject,epochs=len(history),selected_epoch=best,stop_stale=stale,
                 updates=end['updates'],selected_prefix_updates=end['selected_prefix_updates'],
                 shared_r=initial['r'],selected_r=selected['r'],last_r=history[-1]['r'],
                 shared_MSE=initial['MSE'],selected_MSE=selected['MSE'],last_MSE=history[-1]['MSE'],
                 delta_r=selected['r']-initial['r'],selected_minus_last_r=selected['r']-history[-1]['r'],
                 actual_worker_seconds=end['elapsed_seconds'],CPU_seconds=end['CPU_seconds'],
                 stop='CEILING21' if len(history)==21 else 'PATIENCE5',
                 selected_checkpoint_sha256=end['selected_checkpoint_sha256'],CURRENT_sha256=end['final_CURRENT_sha256'])
        details.append(row);stops[row['stop']]+=1
        a=end['training'];v=end['validation']
        flat_costs[seed,subject]=dict(epochs=end['epochs'],updates=end['updates'],selected_epoch=best,
            selected_prefix_updates=end['selected_prefix_updates'],physical512_spans=a['physical512_spans'],
            nominal_target_points=a['nominal_target_points'],valid_target_points=a['valid_target_points'],
            training_native192_windows=a['native192_windows'],training_native192_input_sample_times=a['native192_input_sample_times'],
            training_native_forward_batches=a['native_forward_batches'],validation_native192_windows=v['native192_windows'],
            validation_padding_windows=v['padding_native192_windows'],validation_forward_batches=v['native_forward_batches'],
            CPU_seconds=end['CPU_seconds'],worker_elapsed_seconds=end['elapsed_seconds'],
            supervisor_observed_worker_wall_seconds=exit['worker_wall_seconds_observed'],peak_CUDA_reserved=end['peak_CUDA_reserved'],
            CURRENT_bytes=end['checkpoint_bytes']['CURRENT.pt'],SELECTED_bytes=end['checkpoint_bytes']['SELECTED.pt'])
        for k in ('epochs','updates','CPU_seconds'):total_cost[k]+=end[k]
        total_cost['worker_elapsed_seconds']+=end['elapsed_seconds']
        total_cost['supervisor_observed_worker_wall_seconds']+=exit['worker_wall_seconds_observed']
        for k,v in end['training'].items():total_cost[k]+=v
        for k,v in end['validation'].items():total_cost['validation_'+k]+=v
        del cp,cur
    sw=csv_rows(Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_seawave_seen_reference_20261106/report01/PEOPLE.csv'))
    for row in sw:
        if row['stage']=='personal':
            for m in ('r','MSE'):all_people[int(row['seed']),row['subject'],'SeaWave_personal',m]=float(row[m])
    report=ROOT/'report01';summary=read(report/'SUMMARY.json')
    need(digest(report/'SUMMARY.json')==read(ROOT/'COMPLETED.json')['report_summary_sha256'],'Original complete report binding')
    people=csv_rows(report/'PEOPLE.csv');need(len(people)==441,'Complete three-role people table')
    need(len({(int(r['seed']),r['subject'],r['role']) for r in people})==441,'Unique complete people keys')
    for row in people:
        for m in ('r','MSE'):near(row[m],all_people[int(row['seed']),row['subject'],row['role'],m],'Independent people table '+m)
    btable=csv_rows(report/'BLOCKS.csv');need(len(btable)==len(all_blocks)==2256,'All2256 selected blocks')
    need({(int(r['seed']),r['record'],int(r['start'])) for r in btable}==set(all_blocks),'Unique complete block keys')
    for row in btable:
        b=all_blocks[int(row['seed']),row['record'],int(row['start'])]
        need(int(row['samples'])==b['samples'] and row['subject']==b['subject'],'Block identity/support')
        for m in ('r','MSE'):near(row[m],b[m],'Independent block table '+m)
    etable=csv_rows(report/'EPOCHS.csv');need(len(etable)==len(all_epochs)==1400,'All1253trained+147incumbent rows')
    need({(int(r['seed']),r['subject'],int(r['epoch'])) for r in etable}==set(all_epochs),'Unique complete epoch keys')
    for row in etable:
        k=(int(row['seed']),row['subject'],int(row['epoch']));old=all_epochs[k]
        for m in ('r','MSE'):near(row[m],old[m],'Actual epoch table '+m)
        need(int(row['updates'])==old['updates'],'Actual epoch table update')
        chosen=next(d['selected_epoch'] for d in details if (d['seed'],d['subject'])==k[:2])
        need((row['selected']=='True')==(k[2]==chosen),'Actual epoch selection marker')
    pairs=csv_rows(report/'PAIRS.csv')
    need(len(pairs)==len({(r['seed'],r['subject'],r['comparison']) for r in pairs})==294,'All294 unique paired contrasts')
    for row in pairs:
        seed=int(row['seed']);subject=row['subject'];other=row['comparison'].split('minus-',1)[1]
        for m in ('r','MSE'):near(row['delta_'+m],all_people[seed,subject,'Transformer_personal',m]-all_people[seed,subject,other,m],'Independent paired contrast '+m)
    sc=csv_rows(report/'SEED_SCORES.csv')
    need(len(sc)==len({(r['seed'],r['role']) for r in sc})==9,'All9 unique seed-role summaries')
    for row in sc:
        for m in ('r','MSE'):
            mean=statistics.fmean(all_people[int(row['seed']),s,row['role'],m] for s in names)
            near(row[m],mean,'Independent seed summary '+m)
    for role,values in summary['role_means'].items():
        for m,value in values.items():near(value,statistics.fmean(all_people[seed,s,role,m] for seed in seeds for s in names),'Independent full role mean '+m)
    mapping={'physical512_spans':'physical512_spans','nominal_target_points':'nominal_target_points','valid_target_points':'valid_target_points',
             'training_native192_windows':'native192_windows','training_native192_input_sample_times':'native192_input_sample_times',
             'training_native_forward_batches':'native_forward_batches','validation_native192_windows':'validation_native192_windows',
             'validation_padding_windows':'validation_padding_native192_windows','validation_forward_batches':'validation_native_forward_batches',
             'epochs':'epochs','updates':'updates','CPU_seconds':'CPU_seconds','worker_elapsed_seconds':'worker_elapsed_seconds',
             'supervisor_observed_worker_wall_seconds':'supervisor_observed_worker_wall_seconds'}
    for output,actual in mapping.items():near(summary['totals'][output],total_cost[actual],'Independent total '+output,tol=1e-7)
    for artifact,k in [('CURRENT.pt','CURRENT_bytes'),('SELECTED.pt','SELECTED_bytes')]:
        need(sum(r['bytes'] for r in hash_rows if r['artifact']==artifact)==summary['totals'][k],'Complete actual storage total')
    costs=csv_rows(report/'FIT_COSTS.csv')
    need(len(costs)==147 and {(int(r['seed']),r['subject']) for r in costs}==set(flat_costs),'Every actual per-case cost row')
    for row in costs:
        for k,value in flat_costs[int(row['seed']),row['subject']].items():
            if isinstance(value,int):need(int(row[k])==value,'Exact per-case cost '+k)
            else:near(row[k],value,'Exact per-case cost '+k,tol=1e-7)
    fallback=sum(d['selected_epoch']==-1 for d in details)
    need(fallback==summary['selected_epoch_minus1_cases']==8,'All fallback cases')
    inherited=[];inherit_updates=0
    for seed,stages in protocol['inherited_training'].items():
        for label,item in stages.items():
            need(digest(item['path'])==item['sha256'] and read(item['path'])==item['actual'],'Exact inherited training metadata')
            record=dict(seed=int(seed),stage=label,epochs=item['actual']['epochs'],updates=item['actual']['updates'],
                        wall_seconds=item['actual'].get('seconds',item['actual'].get('seconds_including_cache')),source=item['path'])
            inherited.append(record);inherit_updates+=record['updates']
    d8=read(protocol['inherited_Ccap_training_metadata'])
    d8_cost=read(Path(protocol['inherited_Ccap_training_metadata']).with_name('COST.json'))
    need(d8['new_ridge_fits']==27 and d8_cost['NN_updates']==0,'Inherited global readout cost not erased')
    training=read(ROOT/'TRAINING_COMPLETED.json');end=read(ROOT/'COMPLETED.json');status=read(ROOT/'QUEUE_STATUS.json')
    need(training['passed'] and set(training['cases'])==expected_cases and len(training['cases'])==147,'All original case keys completed')
    need(end['passed'] and status['completed']==147 and status['pending']==0 and not status['active'] and not status['errors'],'Authentic final queue status')
    need(key(training['process'])==key(end['process'])==key(read(ROOT/'FORMAL_LEASE.json')['process']) and not original_live(end['process']),'Original queue identity/end')
    affinity=read(ROOT/'AFFINITY_ENFORCER_COMPLETED.json');need(affinity['signals_sent']==affinity['actual_NN_windows']==affinity['optimizer_updates']==0,'Resource auxiliary separated')
    for filename,rows in [('CASES.csv',details),('ARTIFACT_BINDINGS.csv',hash_rows),('INHERITED_COSTS.csv',inherited)]:
        with (OUT/filename).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(passed=True,audit_kind='Independent saved evidence and tensor metadata audit, no production imports',
                protocol_sha256=EXPECTED,source_sha256=digest(__file__),assertions=ASSERTIONS,cases=147,
                trained_epochs=1253,total_updates=int(total_cost['updates']),incumbent_plus_epoch_rows=1400,
                selected_blocks=2256,final_artifact_bindings=294,decoded_checkpoint_pairs=147,
                optimizer_parameter_counters_per_case=166,fallback_cases=fallback,stop_counts=dict(stops),
                maximum_saved_incumbent_block_error=maximum_incumbent_error,
                original_shared_inherited_optimizer_updates=inherit_updates,inherited_Ccap_ridge_solutions=27,
                independent_role_means=summary['role_means'],audit_CPU_seconds=time.process_time()-CPU,
                audit_wall_seconds=time.monotonic()-START,raw_signal_payload_reads=0,neural_model_instantiations=0,
                new_NN_forward_windows=0,new_training_updates=0,raw_to_prediction_replay_performed=False,
                tensor_checkpoint_decoding_performed=True,resume_execution_tested=False,
                synthetic_expected_error_rejections=2,
                numerical_replay_owner='Coordinator chat01a134e4-2036-7e02-81e9-1289a07606f2',scientific_goal_achieved=False)
    with (OUT/'SAVED_EVIDENCE_AUDIT.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    try:audit()
    except BaseException as exc:
        with (OUT/'FAILURE.json').open('x') as f:json.dump(dict(passed=False,error=str(exc),traceback=traceback.format_exc(),
            assertions=ASSERTIONS,CPU_seconds=time.process_time()-CPU,wall_seconds=time.monotonic()-START,
            raw_signal_payload_reads=0,new_NN_forward_windows=0),f,indent=2)
        raise
