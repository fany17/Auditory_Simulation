"""D39 fixed waveform arithmetic, original-C gate first, no NN/fit/arrays saved."""
from collections import defaultdict
import csv
import os
import resource
import time
import numpy as np
import pub_01_s03_ss07_multiseed_waveform as d

RULES=['C_1024','C_2026','C_31415','T3','W3','C6']
PAIRS=[(left,right) for left in ['T3','W3','C6'] for right in RULES[:3]]+[('C6','T3'),('C6','W3')]

def scores(pred,y):
    a=np.asarray(pred,np.float64);b=np.asarray(y,np.float64)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('Finite complete physical score vectors')
    aa=a-a.mean();bb=b-b.mean();constant_a=bool(np.ptp(a)==0);constant_b=bool(np.ptp(b)==0)
    r=0. if constant_a or constant_b else float((aa@bb)/(np.sqrt(aa@aa)*np.sqrt(bb@bb)))
    mse=float(np.mean((a-b)**2))
    if not np.isfinite([r,mse]).all():raise RuntimeError('No nonfinite score coercion')
    return dict(r=r,MSE=mse,constant_prediction=constant_a,constant_target=constant_b)

def waveform(data,rule):
    if rule in RULES[:3]:
        j=RULES.index(rule);return (data[:,j]+data[:,j+3])*.5
    if rule=='T3':return data[:,:3].mean(1,dtype=np.float64)
    if rule=='W3':return data[:,3:6].mean(1,dtype=np.float64)
    if rule=='C6':return data[:,:6].mean(1,dtype=np.float64)
    raise RuntimeError('Only six frozen rules')

def aggregate(blocks):
    groups=defaultdict(list)
    for row in blocks:groups[row['subject']].append(row)
    people=[dict(subject=s,blocks=len(v),r=float(np.mean([r['r'] for r in v])),MSE=float(np.mean([r['MSE'] for r in v]))) for s,v in sorted(groups.items())]
    if not people:raise RuntimeError('Nonempty person support')
    return people,dict(people=len(people),r=float(np.mean([r['r'] for r in people])),MSE=float(np.mean([r['MSE'] for r in people])))

def csv_write(name,rows):
    if not rows:raise RuntimeError('Complete nonempty output table')
    with (d.ROOT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)

def run(p):
    begin=time.monotonic();cpu=time.process_time();loaded={};blocks=[];bridge=[];max_r=max_mse=0.;counts=defaultdict(int)
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),scientific_array_reads_before_receipt=0))
    for support,records in p['supports'].items():
        for record in records:
            for name in ['waves','valid']:
                meta=record[name]
                if d.sha(meta['path'])!=meta['sha256']:raise RuntimeError('Original cached bytes')
                counts['input_hash_bytes']+=meta['bytes']
            waves=np.load(record['waves']['path'],mmap_mode='r',allow_pickle=False);valid=np.load(record['valid']['path'],mmap_mode='r',allow_pickle=False)
            if waves.dtype!=np.float64 or waves.shape!=(record['n'],7) or valid.dtype!=np.bool_ or valid.shape!=(record['n'],) or not np.isfinite(waves).all():raise RuntimeError('Same seven physical columns and mask schema')
            loaded[support,record['record']]=(waves,valid);counts['cached_wave_files']+=1;counts['cached_mask_files']+=1;counts['cached_target_columns']+=1
            for block in record['blocks']:
                a,z=block['start'],block['stop'];mask=valid[a:z]
                if int(mask.sum())!=block['samples'] or block['samples']<2:raise RuntimeError('Exact original mask/count per block')
                data=waves[a:z][mask];target=data[:,6]
                for rule in RULES[:3]:
                    result=scores(waveform(data,rule),target);old=block['reference_C'][rule]
                    dr=abs(result['r']-old['r']);dm=abs(result['MSE']-old['MSE']);max_r=max(max_r,dr);max_mse=max(max_mse,dm)
                    if dr>p['score_atol']+p['score_rtol']*abs(old['r']) or dm>p['score_atol']+p['score_rtol']*abs(old['MSE']):raise RuntimeError('Prespecified old C identity before new rules')
                    common=dict(support=support,rule=rule,subject=record['subject'],record=record['record'],group=record['group'],start=a,stop=z,samples=block['samples'])
                    blocks.append(dict(common,**result));bridge.append(dict(support=support,rule=rule,subject=record['subject'],record=record['record'],start=a,r_difference=dr,MSE_difference=dm))
            d.guard()
    d.write(d.ROOT/'ORIGINAL_C_BRIDGE.json',dict(passed=True,blocks=len(bridge),max_r_difference=max_r,max_MSE_difference=max_mse,all_old_C_passed_before_new_rule_scores=True,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json')))
    # Only now score all three new, predetermined systems on those same mmap arrays.
    for support,records in p['supports'].items():
        for record in records:
            waves,valid=loaded[support,record['record']]
            for block in record['blocks']:
                a,z=block['start'],block['stop'];data=waves[a:z][valid[a:z]]
                for rule in RULES[3:]:
                    result=scores(waveform(data,rule),data[:,6]);blocks.append(dict(support=support,rule=rule,subject=record['subject'],record=record['record'],group=record['group'],start=a,stop=z,samples=block['samples'],**result))
            d.guard()
    people=[];rules=[];groups=[];paired_people=[];paired=[];lofo=[];lofo_pair=[];missing=[];references=[]
    for support,records in p['supports'].items():
        all_subjects=sorted({r['subject'] for r in records});index={}
        for rule in RULES:
            selected=[r for r in blocks if r['support']==support and r['rule']==rule];pr,macro=aggregate(selected)
            if len(pr)!=49:raise RuntimeError('All49 people retained for each system')
            rules.append(dict(support=support,rule=rule,**macro));people.extend(dict(support=support,rule=rule,**r) for r in pr)
            index[rule]={r['subject']:r for r in pr}
            for group in sorted({r['group'] for r in records}):
                gp,gm=aggregate([r for r in selected if r['group']==group]);groups.append(dict(support=support,rule=rule,group=group,**gm))
        for left,right in PAIRS:
            drs=[];dms=[]
            for subject in all_subjects:
                a=index[left][subject];b=index[right][subject];dr=a['r']-b['r'];dm=a['MSE']-b['MSE'];drs.append(dr);dms.append(dm)
                paired_people.append(dict(support=support,left=left,right=right,subject=subject,delta_r=dr,delta_MSE=dm))
            paired.append(dict(support=support,left=left,right=right,people=49,delta_r=float(np.mean(drs)),delta_MSE=float(np.mean(dms)),positive_r=int(np.sum(np.asarray(drs)>0)),negative_r=int(np.sum(np.asarray(drs)<0)),zero_r=int(np.sum(np.asarray(drs)==0))))
        for dropped in sorted({r['group'] for r in records}):
            sub_index={}
            for rule in RULES:
                pr,macro=aggregate([r for r in blocks if r['support']==support and r['rule']==rule and r['group']!=dropped]);sub_index[rule]={r['subject']:r for r in pr};lofo.append(dict(support=support,dropped_group=dropped,rule=rule,**macro))
            present=sorted(sub_index[RULES[0]]);missing.append(dict(support=support,dropped_group=dropped,people=len(present),missing_subjects=sorted(set(all_subjects)-set(present))))
            for left,right in PAIRS:
                lofo_pair.append(dict(support=support,dropped_group=dropped,left=left,right=right,people=len(present),delta_r=float(np.mean([sub_index[left][s]['r']-sub_index[right][s]['r'] for s in present])),delta_MSE=float(np.mean([sub_index[left][s]['MSE']-sub_index[right][s]['MSE'] for s in present]))))
        original=[r for r in rules if r['support']==support and r['rule'] in RULES[:3]]
        references.append(dict(support=support,reference='mean of three original C scores, NOT C6',r=float(np.mean([r['r'] for r in original])),MSE=float(np.mean([r['MSE'] for r in original]))))
    outputs={'BLOCKS.csv':blocks,'PEOPLE.csv':people,'RULES.csv':rules,'GROUPS.csv':groups,'PAIR_PEOPLE.csv':paired_people,'PAIR_SUMMARY.csv':paired,'LOFO.csv':lofo,'LOFO_PAIRS.csv':lofo_pair,'ORIGINAL_C_CHECKS.csv':bridge,'ORIGINAL_SCORE_MEAN_REFERENCE.csv':references}
    for name,rows in outputs.items():
        if len(rows)!=p['expected_rows'][name]:raise RuntimeError('Complete predefined output rows '+name)
        csv_write(name,rows)
    d.write(d.ROOT/'LOFO_MISSING_PEOPLE.json',missing);d.frozen();d.guard()
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),rules=rules,counts=dict(counts),table_rows={k:len(v) for k,v in outputs.items()},old_C_max_r_difference=max_r,old_C_max_MSE_difference=max_mse,all_old_C_passed_before_new_scores=True,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,root_bytes_before_receipt=d.tree_bytes(),new_NN=0,optimizer_updates=0,linear_solutions=0,EEG_reads=0,original_target_array_reads=0,scientific_arrays_saved=False,weight_search=False,independent_seed_repeats_for_C6=0,published_K_reference=p['published_K_reference']))
    print(d.read(d.ROOT/'COMPLETED.json'))
