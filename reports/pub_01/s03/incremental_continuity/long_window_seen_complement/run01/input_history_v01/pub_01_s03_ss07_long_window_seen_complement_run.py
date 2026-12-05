"""D47 original control bridge -> fixed personal E only -> frozen seven rules."""
import csv,os,resource,time
import numpy as np
import pub_01_s03_ss07_long_window_seen_complement as d
from pub_01_s03_ss07_long_window_complement_run import scores,waveform,aggregate,columns

def normalize(raw,n,mean,std):
    raw=raw.T if raw.shape[0]==64 else raw
    d.need(raw.ndim==2 and raw.shape[1]==64 and len(raw)>=n,'Original64-channel EEG direction/common prefix')
    d.need(mean.shape==std.shape==(64,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),'Fixed TRAIN EEG stats')
    # Preserve D44: crop common prefix, convert raw to FP32, then original norm dtype.
    x=((np.asarray(raw[:n],np.float32)-mean)/std).astype(np.float32)
    d.need(np.isfinite(x).all(),'Finite normalized common-prefix EEG')
    return np.ascontiguousarray(x.T)

def physical(fused,mean,std,a,b):
    d.need(np.isfinite([mean,std,a,b]).all() and std>0 and a>0,'Frozen positive TRAIN scales, no fitting')
    result=(np.asarray(fused,np.float64)*std+mean)*a+b
    d.need(np.isfinite(result).all(),'Finite once-transformed physical output');return result

def validate_cache(waves,valid,n):
    d.need(waves.dtype==np.float64 and waves.shape==(n,7) and valid.dtype==np.bool_ and valid.shape==(n,),'Exact D40 physical cache/mask schema')
    d.need(np.isfinite(waves).all(),'Finite cached predictions and target')

def write_csv(name,rows):
    d.need(bool(rows),'Complete nonempty table')
    with (d.ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(p,blocks):
    people=[];rules=[];stories=[];lookup={};storymap={r['subject']:r['story'] for r in p['records']}
    for rule in d.RULES:
        bb=[x for x in blocks if x['rule']==rule];pp,macro=aggregate(bb)
        d.need(len(pp)==48 and len(bb)==596,'Every rule exact48 people/596 blocks')
        rules.append(dict(rule=rule,expert_members=p['members'][rule],**macro));people.extend(dict(rule=rule,group=storymap[x['subject']],**x) for x in pp);lookup[rule]={x['subject']:x for x in pp}
        for group in sorted(set(storymap.values())):
            _,v=aggregate([b for b in bb if b['group']==group]);stories.append(dict(rule=rule,group=group,**v))
    pairpeople=[];pairs=[];pairstories=[]
    for left,right in p['pairs']:
        one=[]
        for subject in sorted(storymap):
            a,b=lookup[left][subject],lookup[right][subject];v=dict(left=left,right=right,subject=subject,group=storymap[subject],delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']);one.append(v);pairpeople.append(v)
        rr=np.array([x['delta_r'] for x in one]);mm=np.array([x['delta_MSE'] for x in one])
        pairs.append(dict(left=left,right=right,people=48,delta_r=float(rr.mean()),delta_MSE=float(mm.mean()),positive_r=int((rr>0).sum()),negative_r=int((rr<0).sum()),zero_r=int((rr==0).sum()),lower_MSE=int((mm<0).sum()),higher_MSE=int((mm>0).sum()),equal_MSE=int((mm==0).sum())))
        for group in sorted(set(storymap.values())):
            a=[x for x in one if x['group']==group];pairstories.append(dict(left=left,right=right,group=group,people=len(a),delta_r=float(np.mean([x['delta_r'] for x in a])),delta_MSE=float(np.mean([x['delta_MSE'] for x in a]))))
    return {'BLOCKS.csv':blocks,'PEOPLE.csv':people,'RULES.csv':rules,'STORIES.csv':stories,'PAIR_PEOPLE.csv':pairpeople,'PAIR_SUMMARY.csv':pairs,'PAIR_STORIES.csv':pairstories}

def run(p):
    begin=time.monotonic();cpu=time.process_time();loaded={};blocks=[];checks=[];maxr=maxm=0.
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),protocol_sha256=d.sha(d.PROTOCOL),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),E_weights_loaded=False))
    for row in p['records']:
        waves=np.load(row['waves']['path'],mmap_mode='r',allow_pickle=False);valid=np.load(row['valid']['path'],mmap_mode='r',allow_pickle=False);validate_cache(waves,valid,row['n']);loaded[row['record']]=(waves,valid)
        for b in row['blocks']:
            x=columns(waves,valid,np.zeros(row['n'],np.float64),b);common=dict(subject=row['subject'],record=row['record'],group=row['story'],source_family=row['source_family'],start=b['start'],stop=b['stop'],samples=b['samples'])
            for rule in ['T3','W3','C6']:
                result=scores(waveform(x,rule),x[:,3]);old=b['reference'][rule];dr=abs(result['r']-old['r']);dm=abs(result['MSE']-old['MSE']);maxr=max(maxr,dr);maxm=max(maxm,dm)
                d.need(dr<=p['score_absolute_tolerance'] and dm<=p['score_absolute_tolerance'],'Original three complete controls before weight loads/E forward')
                blocks.append(dict(rule=rule,**common,**result));checks.append(dict(rule=rule,subject=row['subject'],record=row['record'],start=b['start'],r_difference=dr,MSE_difference=dm))
        d.guard()
    d.need(len(checks)==1788 and len(loaded)==48,'Complete old control bridge')
    write_csv('BRIDGE_CHECKS.csv',checks);bridge_end=time.monotonic()
    d.write(d.ROOT/'BRIDGE.json',dict(passed=True,blocks=1788,maximum_r_difference=maxr,maximum_MSE_difference=maxm,bridge_before_E_weights_or_forward=True,elapsed_seconds=bridge_end-begin,protocol_sha256=d.sha(d.PROTOCOL)))
    # No E model or original EEG has been opened before the durable complete bridge.
    import torch
    import pub_01_s03_ss07_long_window_model as model
    import pub_01_s03_ss07_long_window_data as data
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(p['CUDA_cap']/torch.cuda.get_device_properties(0).total_memory)
    with np.load(p['norms'][0]['path'],allow_pickle=False) as f:eeg_mean=f['mean'].copy();eeg_std=f['std'].copy()
    with np.load(p['norms'][1]['path'],allow_pickle=False) as f:
        env_mean=float(f['mean'][0]);env_std=float(f['std'][0]);d.need(int(f['count'])==24107520,'Original TRAIN target union count')
    affine={}
    for seed in d.SEEDS:
        with np.load(p['affines'][str(seed)]['path'],allow_pickle=False) as f:affine[seed]=(float(f['a']),float(f['b']))
    net=model.make('L_E',1024).cuda().eval();d.need(sum(x.numel() for x in net.parameters())==628131,'Original full model, no shortened branch')
    predicted={};costs=[];cache_rows=[];raw_reads=[]
    for row in p['records']:
        start=time.monotonic();raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);x=torch.from_numpy(normalize(raw,row['n'],eeg_mean,eeg_std)).cuda();del raw
        raw_reads.append(row['record']);load_seconds=time.monotonic()-start;sumwave=np.zeros(row['n'],np.float64);ms=[m for m in p['models'] if m['record']==row['record']]
        d.need([m['seed'] for m in ms]==d.SEEDS and all(m['subject']==row['subject'] for m in ms),'Actual same-person ordered three checkpoints')
        for m in ms:
            t=time.monotonic();state=torch.load(m['weight']['path'],map_location='cpu',weights_only=True);net.load_state_dict(state,strict=True);del state;net.eval();weight_seconds=time.monotonic()-t
            c=dict(subject=row['subject'],record=row['record'],seed=m['seed'],calls=0,windows=0,input_points=0)
            def call(n):c['calls']+=1;c['windows']+=n;c['input_points']+=n*1920
            torch.cuda.synchronize();t=time.monotonic();prediction,gate=data.deploy(net,x,1,call);torch.cuda.synchronize();elapsed=time.monotonic()-t
            d.need(all(c[k]==row['budget'][k] for k in ['calls','windows','input_points']),'Exact real recordB8/true-tail budget')
            sumwave+=physical(prediction[0,0],env_mean,env_std,*affine[m['seed']]);del prediction
            c.update(wall_seconds=elapsed,weight_loading_seconds=weight_seconds,selected_epoch=m['selected_epoch'],weight_sha256=m['weight']['sha256'],gate_mean=float(gate));costs.append(c)
            d.need(torch.cuda.max_memory_reserved()<=p['CUDA_cap'],'Actual bounded GPU reserved');d.guard()
        e=sumwave/3.;d.need(e.dtype==np.float64 and e.shape==(row['n'],) and np.isfinite(e).all(),'Finite one fixed physical E3')
        predicted[row['E3_key']]=e;cache_rows.append(dict(subject=row['subject'],record=row['record'],story=row['story'],source_family=row['source_family'],key=row['E3_key'],samples=row['n'],eeg_path=row['eeg_path'],eeg_stamp=p['inputs'][row['eeg_path']],EEG_loading_seconds=load_seconds,models=ms,norms=p['norms'],target_source='old D40 waves seventh column only'))
        d.write(d.ROOT/'PROGRESS.json',dict(process=d.identity(),records=len(raw_reads),model_records=len(costs),calls=sum(v['calls'] for v in costs),windows=sum(v['windows'] for v in costs),new_scores_started=False),live=True)
        del x;d.guard()
    cache=d.ROOT/'E3.npz';tmp=cache.with_name(cache.name+'.writing')
    with tmp.open('xb') as f:np.savez(f,**predicted);f.flush();os.fsync(f.fileno())
    tmp.replace(cache)
    d.need(sum(x.nbytes for x in predicted.values())==p['geometry']['E3_payload_bytes'],'Exact original E3 payload budget')
    manifest=dict(protocol_sha256=d.sha(d.PROTOCOL),path=str(cache),sha256=d.sha(cache),bytes=cache.stat().st_size,payload_bytes=p['geometry']['E3_payload_bytes'],dtype='float64',records=cache_rows,physical_scale='inverse original target norm then original perseed positive TRAIN affine once, then mean3',server_only=True)
    d.write(d.ROOT/'CACHE_MANIFEST.json',manifest)
    for row in p['records']:
        waves,valid=loaded[row['record']];e=predicted[row['E3_key']]
        for b in row['blocks']:
            x=columns(waves,valid,e,b);common=dict(subject=row['subject'],record=row['record'],group=row['story'],source_family=row['source_family'],start=b['start'],stop=b['stop'],samples=b['samples'])
            for rule in ['E3','ET6','EW6','ETW9']:blocks.append(dict(rule=rule,**common,**scores(waveform(x,rule),x[:,3])))
    outputs=summarize(p,blocks)
    for name,values in outputs.items():d.need(len(values)==p['expected_rows'][name],'Exact complete table '+name);write_csv(name,values)
    actual={k:sum(c[k] for c in costs) for k in ['calls','windows','input_points']}
    d.need(len(costs)==144 and len(raw_reads)==len(set(raw_reads))==48 and all(actual[k]==p['geometry'][k] for k in actual),'Complete sole E inference and input allowlist')
    d.write(d.ROOT/'INFERENCE_COSTS.json',costs);d.write(d.ROOT/'ACTUAL_INPUT_READS.json',dict(records=raw_reads,EEG_record_reads=48,old_waveform_containers=96,separate_target_reads=0,TRAIN_CAL_VAL_reads=0,other21_seen_reads=0,heldout_external_reads=0))
    d.frozen();d.guard()
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.PROTOCOL),rules=outputs['RULES.csv'],table_rows={n:len(v) for n,v in outputs.items()}|{'BRIDGE_CHECKS.csv':len(checks)},
        bridge_max_r=maxr,bridge_max_MSE=maxm,bridge_before_E_weights_or_forward=True,bridge_elapsed_seconds=bridge_end-begin,new_E_model_records=144,**actual,
        E3=dict(path=str(cache),sha256=manifest['sha256'],bytes=manifest['bytes'],payload_bytes=manifest['payload_bytes']),EEG_record_reads=48,old_cache_containers=96,new_T_W_NN=0,new_fits=0,new_calibration=0,weight_search=False,
        original_target_file_reads=0,TRAIN_CAL_VAL_reads=0,other21_seen_reads=0,heldout_external_reads=0,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,
        E_forward_wall_seconds=sum(v['wall_seconds'] for v in costs),weight_loading_seconds=sum(v['weight_loading_seconds'] for v in costs),maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,maximum_CUDA_reserved=torch.cuda.max_memory_reserved(),root_bytes_before_receipt=d.tree_bytes(),
        seed_independent_repeats=False,support=p['support']))
    print(d.read(d.ROOT/'COMPLETED.json'))
