"""D48 all old bridges across both supports before any new shared E forward."""
import csv,os,resource,time
import numpy as np
import pub_01_s03_ss07_shared_long_window_complement as d
from pub_01_s03_ss07_long_window_seen_complement_run import normalize,physical,validate_cache
from pub_01_s03_ss07_long_window_complement_run import scores,waveform,aggregate,columns

def convert(support,raw,n,mean,std):
    if support=='EXTERNAL':d.need(raw.dtype==np.float32 and raw.shape==(64,n),'Original already-gained external64xN FP32; no extra mapping/gain')
    else:d.need(support=='HELDOUT','Only the two frozen supports')
    return normalize(raw,n,mean,std)

def write_csv(name,rows):
    d.need(bool(rows),'Complete nonempty output')
    with (d.ROOT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarize(support,p,blocks):
    people=[];rules=[];stories=[];lookup={};groups=sorted({x['group'] for x in blocks});bygroup={}
    for rule in d.RULES:
        bb=[x for x in blocks if x['rule']==rule];pp,macro=aggregate(bb)
        d.need(len(pp)==p['geometry']['people'] and len(bb)==p['geometry']['blocks'],'Complete original per-support people/blocks')
        rules.append(dict(support=support,rule=rule,expert_members=dict(T3=3,W3=3,E3=3,C6=6,ET6=6,EW6=6,ETW9=9)[rule],**macro))
        people.extend(dict(support=support,rule=rule,group='ALL_TARGET_GROUPS',**x) for x in pp);lookup[rule]={x['subject']:x for x in pp}
        for group in groups:
            gg,gm=aggregate([x for x in bb if x['group']==group]);stories.append(dict(support=support,rule=rule,group=group,**gm));bygroup[rule,group]={x['subject']:x for x in gg}
    pairpeople=[];pairs=[];pairstories=[]
    for left,right in d.PAIRS:
        d.need(set(lookup[left])==set(lookup[right]),'Identical full person support')
        one=[]
        for subject in sorted(lookup[left]):
            a,b=lookup[left][subject],lookup[right][subject];x=dict(support=support,left=left,right=right,subject=subject,group='ALL_TARGET_GROUPS',delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']);one.append(x);pairpeople.append(x)
        rr=np.array([x['delta_r'] for x in one]);mm=np.array([x['delta_MSE'] for x in one])
        pairs.append(dict(support=support,left=left,right=right,people=len(one),delta_r=float(rr.mean()),delta_MSE=float(mm.mean()),positive_r=int((rr>0).sum()),negative_r=int((rr<0).sum()),zero_r=int((rr==0).sum()),lower_MSE=int((mm<0).sum()),higher_MSE=int((mm>0).sum()),equal_MSE=int((mm==0).sum())))
        for group in groups:
            a,b=bygroup[left,group],bygroup[right,group];d.need(set(a)==set(b),'Identical group person support')
            pairstories.append(dict(support=support,left=left,right=right,group=group,people=len(a),delta_r=float(np.mean([a[s]['r']-b[s]['r'] for s in a])),delta_MSE=float(np.mean([a[s]['MSE']-b[s]['MSE'] for s in a]))))
    return {'BLOCKS.csv':blocks,'PEOPLE.csv':people,'RULES.csv':rules,'STORIES.csv':stories,'PAIR_PEOPLE.csv':pairpeople,'PAIR_SUMMARY.csv':pairs,'PAIR_STORIES.csv':pairstories}

def run(p):
    begin=time.monotonic();cpu=time.process_time();loaded={};blocks={k:[] for k in p['supports']};checks=[];maxr=maxm=0.
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),protocol_sha256=d.sha(d.PROTOCOL),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),E_weights_or_EEG_loaded=False,support_order=list(p['supports'])))
    for support,sp in p['supports'].items():
        for row in sp['records']:
            waves=np.load(row['waves']['path'],mmap_mode='r',allow_pickle=False);valid=np.load(row['valid']['path'],mmap_mode='r',allow_pickle=False);validate_cache(waves,valid,row['n']);loaded[support,row['record']]=(waves,valid)
            zero=np.zeros(row['n'],np.float64)
            for b in row['blocks']:
                x=columns(waves,valid,zero,b);common=dict(support=support,subject=row['subject'],record=row['record'],group=row['group'],source_family=row['source_family'],start=b['start'],stop=b['stop'],samples=b['samples'])
                for rule in ['T3','W3','C6']:
                    result=scores(waveform(x,rule),x[:,3]);old=b['reference'][rule];dr=abs(result['r']-old['r']);dm=abs(result['MSE']-old['MSE']);maxr=max(maxr,dr);maxm=max(maxm,dm)
                    d.need(dr<=p['score_absolute_tolerance'] and dm<=p['score_absolute_tolerance'],'Both complete prior-support bridges before E loading')
                    blocks[support].append(dict(rule=rule,**common,**result));checks.append(dict(support=support,rule=rule,subject=row['subject'],record=row['record'],start=b['start'],r_difference=dr,MSE_difference=dm))
            d.guard()
    d.need(len(checks)==6480 and len(loaded)==455,'All two-support old control bridges before any E/EEG')
    write_csv('BRIDGE_CHECKS.csv',checks);bridge_end=time.monotonic()
    d.write(d.ROOT/'BRIDGE.json',dict(passed=True,blocks=len(checks),maximum_r_difference=maxr,maximum_MSE_difference=maxm,all_supports_before_E_weights_or_EEG=True,elapsed_seconds=bridge_end-begin,protocol_sha256=d.sha(d.PROTOCOL)))
    import torch
    import pub_01_s03_ss07_long_window_model as model
    import pub_01_s03_ss07_long_window_data as data
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(p['CUDA_cap']/torch.cuda.get_device_properties(0).total_memory)
    with np.load(p['norms'][0]['path'],allow_pickle=False) as f:eeg_mean=f['mean'].copy();eeg_std=f['std'].copy()
    with np.load(p['norms'][1]['path'],allow_pickle=False) as f:
        env_mean=float(f['mean'][0]);env_std=float(f['std'][0]);d.need(int(f['count'])==24107520,'Original TRAIN envelope stats')
    nets={};affine={};weight_times=[]
    for m in p['models']:
        seed=m['seed'];t=time.monotonic();net=model.make('L_E',seed);net.load_state_dict(torch.load(m['weight']['path'],map_location='cpu',weights_only=True),strict=True);nets[seed]=net.cuda().eval();weight_times.append(dict(seed=seed,wall_seconds=time.monotonic()-t))
        with np.load(m['affine']['path'],allow_pickle=False) as f:affine[seed]=(float(f['a']),float(f['b']))
        d.need(sum(v.numel() for v in net.parameters())==628131,'Full original shared E network')
    costs=[];manifests={};accesses=[];outputs={name:[] for name in ['BLOCKS.csv','PEOPLE.csv','RULES.csv','STORIES.csv','PAIR_PEOPLE.csv','PAIR_SUMMARY.csv','PAIR_STORIES.csv']}
    for support,sp in p['supports'].items():
        support_begin=time.monotonic();predicted={};cache_rows=[]
        for row in sp['records']:
            t=time.monotonic();raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);x=torch.from_numpy(convert(support,raw,row['n'],eeg_mean,eeg_std)).cuda();del raw;load_seconds=time.monotonic()-t
            accesses.append(dict(support=support,record=row['record'],EEG_path=row['eeg_path']));sumwave=np.zeros(row['n'],np.float64)
            for seed in d.SEEDS:
                cost=dict(support=support,subject=row['subject'],record=row['record'],seed=seed,calls=0,windows=0,input_points=0,tail_inputs=row['budget']['tail_inputs'])
                def call(n):cost['calls']+=1;cost['windows']+=n;cost['input_points']+=n*1920
                torch.cuda.synchronize();t=time.monotonic();prediction,gate=data.deploy(nets[seed],x,1,call);torch.cuda.synchronize();elapsed=time.monotonic()-t
                d.need(all(cost[k]==row['budget'][k] for k in ['calls','windows','input_points']),'Exact perrecord original true-tail E budget')
                sumwave+=physical(prediction[0,0],env_mean,env_std,*affine[seed]);del prediction
                cost.update(wall_seconds=elapsed,gate_mean=float(gate));costs.append(cost);d.guard();d.need(torch.cuda.max_memory_reserved()<=p['CUDA_cap'],'Actual GPU reserved cap')
            e=sumwave/3.;d.need(e.dtype==np.float64 and e.shape==(row['n'],) and np.isfinite(e).all(),'One finite physical mean3 shared E')
            predicted[row['E3_key']]=e;cache_rows.append(dict(index=len(cache_rows),key=row['E3_key'],record=row['record'],subject=row['subject'],group=row['group'],samples=row['n'],EEG_path=row['eeg_path'],EEG_stamp=p['inputs'][row['eeg_path']],EEG_loading_seconds=load_seconds));del x
            d.write(d.ROOT/'PROGRESS.json',dict(process=d.identity(),support=support,total_records=len(accesses),model_records=len(costs),calls=sum(v['calls'] for v in costs),windows=sum(v['windows'] for v in costs)),live=True)
        path=d.ROOT/(support+'_E3.npz');temp=path.with_name(path.name+'.writing')
        with temp.open('xb') as f:np.savez(f,**predicted);f.flush();os.fsync(f.fileno())
        temp.replace(path);d.need(sum(v.nbytes for v in predicted.values())==sp['geometry']['E3_payload_bytes'],'Exact support E3 payload')
        manifests[support]=dict(path=str(path),sha256=d.sha(path),bytes=path.stat().st_size,payload_bytes=sp['geometry']['E3_payload_bytes'],records=cache_rows,source_old_protocol_sha256=sp['old_protocol_sha256'],dtype='float64',server_only=True,support_wall_seconds=time.monotonic()-support_begin)
        for row in sp['records']:
            waves,valid=loaded[support,row['record']];e=predicted[row['E3_key']]
            for b in row['blocks']:
                x=columns(waves,valid,e,b);common=dict(support=support,subject=row['subject'],record=row['record'],group=row['group'],source_family=row['source_family'],start=b['start'],stop=b['stop'],samples=b['samples'])
                for rule in ['E3','ET6','EW6','ETW9']:blocks[support].append(dict(rule=rule,**common,**scores(waveform(x,rule),x[:,3])))
        tables=summarize(support,sp,blocks[support])
        for name,v in tables.items():outputs[name].extend(v)
        actual={k:sum(c[k] for c in costs if c['support']==support) for k in ['calls','windows','input_points','tail_inputs']};d.need(all(actual[k]==sp['geometry'][k] for k in actual),'Exact full support E geometry');del predicted
    for name,v in outputs.items():d.need(len(v)==p['expected_rows'][name],'Exact two-support complete table '+name);write_csv(name,v)
    manifest=dict(protocol_sha256=d.sha(d.PROTOCOL),supports=manifests,models=p['models'],norms=p['norms'],fixed_scale='Inverse original TRAIN target norm -> original perseed a,b once -> physical mean3; no new fitting',server_only=True)
    d.write(d.ROOT/'CACHE_MANIFEST.json',manifest);d.write(d.ROOT/'INFERENCE_COSTS.json',costs);d.write(d.ROOT/'ACTUAL_INPUT_READS.json',dict(records=accesses,EEG_record_reads=455,old_cache_containers=910,original_target_reads=0,TRAIN_CAL_VAL_seen_reads=0,new_T_W_NN=0))
    actual=dict(model_records=len(costs),**{k:sum(v[k] for v in costs) for k in ['calls','windows','input_points','tail_inputs']},payload_bytes=sum(v['payload_bytes'] for v in manifests.values()))
    d.need(actual==p['E_budget'] and len(accesses)==len({v['EEG_path'] for v in accesses})==455,'Exact sole E budget and original455 inputs');d.frozen();d.guard()
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.PROTOCOL),rules=outputs['RULES.csv'],table_rows={n:len(v) for n,v in outputs.items()}|{'BRIDGE_CHECKS.csv':len(checks)},
        E_budget=actual,E3={k:{a:b for a,b in v.items() if a!='records'} for k,v in manifests.items()},bridge_max_r=maxr,bridge_max_MSE=maxm,all6480_bridges_before_any_E=True,bridge_elapsed_seconds=bridge_end-begin,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,E_forward_seconds=sum(v['wall_seconds'] for v in costs),weight_loading=weight_times,maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,maximum_CUDA_reserved=torch.cuda.max_memory_reserved(),root_bytes_before_receipt=d.tree_bytes(),
        new_shared_E_weights_loaded=3,new_T_W_NN=0,new_fits=0,new_calibration=0,weight_search=False,EEG_record_reads=455,original_target_reads=0,TRAIN_CAL_VAL_seen_reads=0,supports_pooled=False,support=p['support']))
    print(d.read(d.ROOT/'COMPLETED.json'))
