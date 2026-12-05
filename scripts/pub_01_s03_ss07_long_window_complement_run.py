"""D46 all old bridges first, then exactly three fixed physical waveform formulas."""
from collections import defaultdict
import csv,os,resource,time
import numpy as np
import pub_01_s03_ss07_long_window_complement as d

def scores(pred,target):
    a=np.asarray(pred,np.float64);b=np.asarray(target,np.float64)
    d.need(a.ndim==1 and a.shape==b.shape and len(a)>=2 and np.isfinite(a).all() and np.isfinite(b).all(),'Finite aligned physical score vectors')
    aa=a-a.mean();bb=b-b.mean();ca=bool(np.ptp(a)==0);cb=bool(np.ptp(b)==0)
    r=0. if ca or cb else float((aa@bb)/(np.sqrt(aa@aa)*np.sqrt(bb@bb)));mse=float(np.mean((a-b)**2))
    d.need(np.isfinite([r,mse]).all(),'No nonfinite coercion');return dict(r=r,MSE=mse,constant_prediction=ca,constant_target=cb)
def waveform(columns,rule):
    # Frozen order e,t,w,y; no additional a/b, normalization or learned weights.
    e,t,w=columns[:,0],columns[:,1],columns[:,2]
    if rule=='T3':return t
    if rule=='W3':return w
    if rule=='E3':return e
    if rule=='C6':return (t+w)*.5
    if rule=='ET6':return (e+t)*.5
    if rule=='EW6':return (e+w)*.5
    if rule=='ETW9':return (e+t+w)/3.
    raise RuntimeError('Only seven frozen rules')
def aggregate(blocks):
    byperson=defaultdict(list)
    for b in blocks:byperson[b['subject']].append(b)
    d.need(bool(byperson),'Nonempty person support')
    people=[dict(subject=s,blocks=len(rows),r=float(np.mean([x['r'] for x in rows])),MSE=float(np.mean([x['MSE'] for x in rows]))) for s,rows in sorted(byperson.items())]
    return people,dict(people=len(people),r=float(np.mean([x['r'] for x in people])),MSE=float(np.mean([x['MSE'] for x in people])))
def write_csv(name,rows):
    d.need(bool(rows),'Complete nonempty CSV')
    with (d.ROOT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
def columns(waves,valid,e,block):
    a,z=block['start'],block['stop'];mask=valid[a:z];d.need(int(mask.sum())==block['samples'] and block['samples']>=2,'Exact old positive-mask block geometry')
    x=np.asarray(waves[a:z][mask],np.float64)
    return np.column_stack([e[a:z][mask],x[:,:3].mean(1,dtype=np.float64),x[:,3:6].mean(1,dtype=np.float64),x[:,6]])
def validate(waves,valid,e,n):
    d.need(waves.dtype==np.float64 and waves.shape==(n,7) and valid.dtype==np.bool_ and valid.shape==(n,) and e.dtype==np.float64 and e.shape==(n,),'Original uncoerced physical FP64 seven columns + E3/mask schema')
    d.need(np.isfinite(waves).all() and np.isfinite(e).all(),'Finite complete old cache predictions and cached target')

def run(p):
    begin=time.monotonic();cpu=time.process_time();loaded={};blocks=[];checks=[];moments=[];maxr=maxm=0.
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),protocol_sha256=d.sha(d.PROTOCOL),CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),new_scores_started=False))
    with np.load(p['E3']['path'],allow_pickle=False) as original:
        d.need(set(original.files)=={r['E3_key'] for r in p['records']},'Exact49 E3 keys; mapped by original actual record/person')
        for row in p['records']:
            waves=np.load(row['waves']['path'],mmap_mode='r',allow_pickle=False);valid=np.load(row['valid']['path'],mmap_mode='r',allow_pickle=False);e=original[row['E3_key']]
            validate(waves,valid,e,row['n'])
            loaded[row['record']]=(waves,valid,e)
            for b in row['blocks']:
                x=columns(waves,valid,e,b);common=dict(subject=row['subject'],record=row['record'],group=row['story'],source_family=row['source_family'],start=b['start'],stop=b['stop'],samples=b['samples'])
                for rule in d.RULES[:4]:
                    result=scores(waveform(x,rule),x[:,3]);old=b['reference'][rule];dr=abs(result['r']-old['r']);dm=abs(result['MSE']-old['MSE']);maxr=max(maxr,dr);maxm=max(maxm,dm)
                    d.need(dr<=p['score_absolute_tolerance'] and dm<=p['score_absolute_tolerance'],'All four old controls before any new scores')
                    blocks.append(dict(rule=rule,**common,**result));checks.append(dict(rule=rule,subject=row['subject'],record=row['record'],start=b['start'],r_difference=dr,MSE_difference=dm))
            d.guard()
    d.need(len(checks)==3008 and len(loaded)==49,'Complete old control bridge before new fixed rules')
    write_csv('BRIDGE_CHECKS.csv',checks)
    bridge_time=time.monotonic();d.write(d.ROOT/'BRIDGE.json',dict(passed=True,blocks=3008,maximum_r_difference=maxr,maximum_MSE_difference=maxm,all_old_controls_passed_before_new_scores=True,protocol_sha256=d.sha(d.PROTOCOL),elapsed_seconds=bridge_time-begin))
    # This is the first evaluation of ET6/EW6/ETW9; the full bridge is already durably saved.
    for row in p['records']:
        waves,valid,e=loaded[row['record']]
        for b in row['blocks']:
            x=columns(waves,valid,e,b);common=dict(subject=row['subject'],record=row['record'],group=row['story'],source_family=row['source_family'],start=b['start'],stop=b['stop'],samples=b['samples'])
            for rule in d.RULES[4:]:blocks.append(dict(rule=rule,**common,**scores(waveform(x,rule),x[:,3])))
            sums=x.sum(0,dtype=np.float64);cross=x.T@x;labels=['e','t','w','y']
            m=dict(**common,count=len(x));m.update({'sum_'+label:float(sums[i]) for i,label in enumerate(labels)})
            m.update({'cross_'+labels[i]+'_'+labels[j]:float(cross[i,j]) for i in range(4) for j in range(i,4)})
            d.need(np.isfinite(sums).all() and np.isfinite(cross).all(),'Finite raw4sum/10symmetric-cross moments');moments.append(m)
        d.guard()
    people=[];rules=[];stories=[];lookup={};storymap={r['subject']:r['story'] for r in p['records']}
    for rule in d.RULES:
        bb=[x for x in blocks if x['rule']==rule];pp,macro=aggregate(bb);d.need(len(pp)==49 and len(bb)==752,'Every rule complete752 blocks and49 people')
        rules.append(dict(rule=rule,expert_members=p['members'][rule],**macro));people.extend(dict(rule=rule,group=storymap[x['subject']],**x) for x in pp);lookup[rule]={x['subject']:x for x in pp}
        for group in sorted(set(storymap.values())):
            _,m=aggregate([x for x in bb if x['group']==group]);stories.append(dict(rule=rule,group=group,**m))
    pairpeople=[];pairs=[];pairstories=[]
    for left,right in p['pairs']:
        one=[]
        for subject in sorted(storymap):
            a,b=lookup[left][subject],lookup[right][subject];v=dict(left=left,right=right,subject=subject,group=storymap[subject],delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']);one.append(v);pairpeople.append(v)
        rr=np.array([x['delta_r'] for x in one]);mm=np.array([x['delta_MSE'] for x in one])
        pairs.append(dict(left=left,right=right,people=49,delta_r=float(rr.mean()),delta_MSE=float(mm.mean()),positive_r=int((rr>0).sum()),negative_r=int((rr<0).sum()),zero_r=int((rr==0).sum()),lower_MSE=int((mm<0).sum()),higher_MSE=int((mm>0).sum()),equal_MSE=int((mm==0).sum())))
        for group in sorted(set(storymap.values())):
            a=[x for x in one if x['group']==group];pairstories.append(dict(left=left,right=right,group=group,people=len(a),delta_r=float(np.mean([x['delta_r'] for x in a])),delta_MSE=float(np.mean([x['delta_MSE'] for x in a]))))
    outputs={'BLOCKS.csv':blocks,'PEOPLE.csv':people,'RULES.csv':rules,'STORIES.csv':stories,'PAIR_PEOPLE.csv':pairpeople,'PAIR_SUMMARY.csv':pairs,'PAIR_STORIES.csv':pairstories,'MOMENTS.csv':moments}
    for name,rows in outputs.items():d.need(len(rows)==p['expected_rows'][name],'Exact frozen table rows '+name);write_csv(name,rows)
    d.need(len(checks)==p['expected_rows']['BRIDGE_CHECKS.csv'],'Complete original bridge table');d.frozen();d.guard()
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.PROTOCOL),rules=rules,table_rows={name:len(rows) for name,rows in outputs.items()}|{'BRIDGE_CHECKS.csv':len(checks)},
        containers_read=99,input_container_bytes=p['geometry']['input_bytes'],bridge_max_r=maxr,bridge_max_MSE=maxm,bridge_finished_before_new_scores=True,bridge_elapsed_seconds=bridge_time-begin,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,root_bytes_before_receipt=d.tree_bytes(),
        new_NN=0,new_fits=0,new_calibration=0,linear_solutions=0,weight_search=False,original_EEG_reads=0,original_target_file_reads=0,TRAIN_CAL_reads=0,test_external_reads=0,new_waveform_cache=False,
        seed_independent_repeats=False,support='POST-HOC INTERNAL EXPLORATORY original49VAL; same752mask',moments='Raw[e,t,w,cached_target]4sums+10cross perblock; not EEG information mechanism'))
    print(d.read(d.ROOT/'COMPLETED.json'))
