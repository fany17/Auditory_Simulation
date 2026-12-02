"""D37 fresh shared nested-family probe, raw FP64, no expert NN/old norm."""
from collections import defaultdict
import csv
import itertools
import io
import os
from pathlib import Path
import resource
import platform
import time
import numpy as np
import scipy
import pub_01_s03_ss07_residual_probe as d
import pub_01_s03_ss07_residual_probe_core as c


class Tables:
    def __init__(self):self.files={};self.writers={};self.counts=defaultdict(int);self.max_row_bytes=0
    def row(self,name,row):
        if name not in self.files:
            f=(d.ROOT/(name+'.csv')).open('x',newline='');w=csv.DictWriter(f,list(row));w.writeheader();self.files[name]=f;self.writers[name]=w
        buffer=io.StringIO(newline='');csv.DictWriter(buffer,self.writers[name].fieldnames).writerow(row);size=len(buffer.getvalue().encode())
        if size>512:raise RuntimeError('Frozen scalar row512B bound')
        self.max_row_bytes=max(self.max_row_bytes,size)
        self.writers[name].writerow(row);self.counts[name]+=1
    def close(self):c.safe_close(self.files.values())


class Data:
    def __init__(self,p,counters):
        self.records=p['records'];self.cache={};self.counter=counters
        for r in self.records:
            raw=np.load(r['EEG_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
            if raw.ndim!=2 or raw.shape[1]!=64 or len(raw)<r['n']:raise RuntimeError('Original EEG shape')
            raw=np.asarray(raw[:r['n']],np.float64)
            if not np.isfinite(raw).all():raise RuntimeError('Finite raw FP64 CAL EEG; no old normalization')
            for key in ['waves','valid']:
                asset=r['HELD'][key]
                if d.sha(asset['path'])!=asset['sha256']:raise RuntimeError('Original HELD cache bytes')
                self.counter['cache_hash_bytes']+=asset['bytes']
            waves=np.load(r['HELD']['waves']['path'],mmap_mode='r',allow_pickle=False);mask=np.load(r['HELD']['valid']['path'],mmap_mode='r',allow_pickle=False)
            if waves.shape!=(r['n'],7) or waves.dtype!=np.float64 or mask.shape!=(r['n'],) or mask.dtype!=np.bool_:raise RuntimeError('HELD physical column schema')
            if not np.isfinite(waves).all():raise RuntimeError('Finite physical HELD target/predictions')
            for segment in r['segments']:
                a,z=segment['start'],segment['stop']
                if not mask[a:z].all() or z-a!=3840 or z-1+32>=r['n']:raise RuntimeError('Same full legal3840 targets and lead32')
            self.cache[r['rid']]=(raw,waves)
            self.counter['EEG_record_opens']+=1;self.counter['HELD_wave_opens']+=1;self.counter['HELD_mask_opens']+=1
            self.counter['EEG_common_sample_times_checked']+=r['n'];d.guard()
            d.progress('INPUTS',records=len(self.cache),counts=self.counter)
    def values(self,r,a,z):
        raw,waves=self.cache[r['rid']];y=waves[a:z,6];base=(waves[a:z,:3]+waves[a:z,3:6])*.5
        return raw,y,base
    def design(self,r,a,z,phase):
        raw=self.cache[r['rid']][0];x=c.design(raw,a,z)
        self.counter[phase+'_design_calls']+=1;self.counter[phase+'_feature_target_points']+=z-a;self.counter[phase+'_feature_scalar_elements']+=x.size
        return x


def save_model(folder,stats,beta,intercept,alphas,ids,meta):
    folder.mkdir(exist_ok=False,parents=True);path=folder/'MODEL.npz';temp=folder/'MODEL.npz.writing'
    with temp.open('xb') as f:
        np.savez_compressed(f,raw_weights=beta,raw_intercepts=intercept,alphas=np.asarray(alphas),response_indices=np.asarray(ids),**c.stats_arrays(stats));f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    info=dict(meta,model_path=str(path),model_sha256=d.sha(path),model_bytes=path.stat().st_size,server_only=True,
        feature_count=beta.shape[0],coefficient_vectors=beta.shape[1],TRAIN_people=stats['TRAIN_people'],TRAIN_records=stats['TRAIN_records'],TRAIN_points=stats['TRAIN_points'],TRAIN_person_points=stats['TRAIN_person_points'],weight_sum=stats['weight_sum'])
    d.write(folder/'IDENTITY.json',info)
    return info


def run(p):
    started=time.monotonic();cpu=time.process_time();tables=Tables();counts=defaultdict(int)
    raw_moments={};models=[];inner_models={};inner_acc={};outer_acc={};family_acc={};rules=p['rules']
    d.write(d.ROOT/'STARTED.json',dict(**d.ident(os.getpid()),CPUs=sorted(os.sched_getaffinity(0)),
        OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
        numpy_version=np.__version__,scipy_version=scipy.__version__,python_version=platform.python_version(),
        protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),real_EEG_reads_before_this_receipt=0))
    data=Data(p,counts)
    def accumulate(acc,key,r,mse):
        q=acc.setdefault(key,[0.,0.,0]);q[0]+=float(r);q[1]+=float(mse);q[2]+=1
    def expected_set(families):return next(s for s in p['training_sets'] if s['families']==list(families))
    def fit(families,alphas,ids,kind):
        rows=[r for r in p['records'] if r['family'] in families];stats=c.weighted_train([(r['subject'],raw_moments[r['rid']]) for r in rows]);ref=expected_set(families)
        if stats['TRAIN_people']!=ref['people'] or stats['TRAIN_points']!=ref['points'] or stats['TRAIN_person_points']!=ref['subject_points']:raise RuntimeError('Actual TRAIN-only equal-person membership and geometry')
        eigen=c.decompose(stats);beta,intercept,error=c.solve(stats,eigen,alphas,ids);key='__'.join(families)
        meta=dict(key=key,kind=kind,TRAIN_families=list(families),record_ids=[r['rid'] for r in rows],protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),normalized_equation_max_abs=float(error.max()),smallest_eigenvalue=float(eigen[0].min()))
        info=save_model(d.ROOT/'models'/kind/key,stats,beta,intercept,alphas,ids,meta);models.append(info)
        counts['actual_decompositions']+=1;counts['actual_coefficient_vectors']+=len(ids)
        for j,(alpha,response) in enumerate(zip(alphas,ids)):tables.row('NORMAL_EQUATIONS',dict(kind=kind,key=key,vector=j,response=int(response),alpha=float(alpha),maximum_abs=float(error[j])))
        ymean=stats['ymean'].copy();del stats,eigen;d.guard()
        return dict(beta=beta,intercept=intercept,ymean=ymean,identity=info)
    try:
        for r in p['records']:
            m=c.Moments(c.FEATURES)
            for seg in r['segments']:
                a,z=seg['start'],seg['stop'];x=data.design(r,a,z,'MOMENT');raw,y,base=data.values(r,a,z)
                response=np.column_stack((y[:,None]-base,y));m.add(x,response);counts['moment_response_values']+=response.size
                counts['Gram_lower_product_terms']+=(z-a)*c.FEATURES*(c.FEATURES+1)//2
                counts['Gram_full_equivalent_product_terms']+=(z-a)*c.FEATURES*c.FEATURES
            if m.n!=len(r['segments'])*3840:raise RuntimeError('Complete record moments')
            raw_moments[r['rid']]=m;d.progress('MOMENTS',counts=counts,records=len(raw_moments));d.guard()
        families=p['families'];alphas=np.repeat(c.ALPHAS,4);ids=np.tile(np.arange(4),9)
        for pair in itertools.combinations(families,2):
            model=fit(pair,alphas,ids,'inner');inner_models[pair]=model
            held=[f for f in families if f not in pair]
            for val in held:
                outer=next(f for f in held if f!=val)
                for r in p['records']:
                    if r['family']!=val:continue
                    for seg in r['segments']:
                        a,z=seg['start'],seg['stop'];x=data.design(r,a,z,'INNER');raw,y,base=data.values(r,a,z)
                        predicted=(x.T@model['beta']+model['intercept']).reshape(z-a,9,4)
                        predicted[:,:,:3]+=base[:,None,:];counts['inner_candidate_scalar_predictions']+=predicted.size
                        rr,mm,pc,yc=c.scores(predicted.reshape(z-a,36),y)
                        for j,alpha in enumerate(c.ALPHAS):
                            for response in range(4):
                                k=j*4+response;key=(outer,j,response,r['subject']);accumulate(inner_acc,key,rr[k],mm[k])
                                tables.row('INNER_SEGMENTS',dict(outer_family=outer,TRAIN_pair='__'.join(pair),validation_family=val,rid=r['rid'],subject=r['subject'],segment=seg['index'],start=a,stop=z,response=response,alpha=float(alpha),r=float(rr[k]),MSE=float(mm[k]),constant_prediction=bool(pc[k]),constant_target=bool(yc[k])))
                        d.guard()
                d.progress('INNER_SCORES',counts=counts,TRAIN_pair=list(pair),validation_family=val)
        if counts['actual_decompositions']!=6 or counts['actual_coefficient_vectors']!=216 or counts['inner_candidate_scalar_predictions']!=478172160:raise RuntimeError('Six unique inner fits and complete12 logical validation geometry')
        choices={}
        for outer in families:
            candidate_residual=[];candidate_direct=[]
            for j,alpha in enumerate(c.ALPHAS):
                response_metrics=[]
                for response in range(4):
                    group=[(s,v) for (o,a,q,s),v in inner_acc.items() if (o,a,q)==(outer,j,response)]
                    ref=expected_set(tuple(f for f in families if f!=outer))
                    if len(group)!=ref['people'] or sum(v[2] for s,v in group)*3840!=ref['points']:raise RuntimeError('Complete inner OOF people and segment support')
                    rmean=float(np.mean([v[0]/v[2] for s,v in group]));mmean=float(np.mean([v[1]/v[2] for s,v in group]));response_metrics.append((rmean,mmean))
                    for subject,v in group:tables.row('INNER_PEOPLE',dict(outer_family=outer,response=response,alpha=float(alpha),subject=subject,segments=v[2],r=v[0]/v[2],MSE=v[1]/v[2]))
                    tables.row('INNER_CANDIDATES',dict(outer_family=outer,response=response,alpha=float(alpha),people=len(group),r=rmean,MSE=mmean))
                candidate_residual.append(dict(alpha=float(alpha),r=float(np.mean([v[0] for v in response_metrics[:3]])),MSE=float(np.mean([v[1] for v in response_metrics[:3]]))))
                candidate_direct.append(dict(alpha=float(alpha),r=response_metrics[3][0],MSE=response_metrics[3][1]))
            choices[outer]=dict(residual=c.choose(candidate_residual),direct=c.choose(candidate_direct),residual_all=candidate_residual,direct_all=candidate_direct)
        d.write(d.ROOT/'INNER_SELECTION_FROZEN.json',dict(choices=choices,all_inner_complete=True,outer_predictions_or_scores_created=False,
            protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),actual_inner_decompositions=6,actual_inner_vectors=216))
        # No outer candidates generated, scored or examined before this freeze.
        cache_path=d.ROOT/'OOF_FOUR_COLUMNS.npy';cache=np.lib.format.open_memmap(cache_path,mode='w+',dtype=np.float64,shape=(4427520,4));written=set();cache_manifest=[]
        for outer in families:
            train=tuple(f for f in families if f!=outer);choice=choices[outer]
            selected_alphas=[choice['residual']['alpha']]*3+[choice['direct']['alpha']];model=fit(train,selected_alphas,[0,1,2,3],'outer')
            for r in p['records']:
                if r['family']!=outer:continue
                for seg in r['segments']:
                    a,z=seg['start'],seg['stop'];x=data.design(r,a,z,'OUTER');raw,y,base=data.values(r,a,z)
                    prediction=x.T@model['beta']+model['intercept'];counts['outer_four_column_scalar_predictions']+=prediction.size
                    first,last=seg['flat_start'],seg['flat_stop'];cache[first:last]=prediction
                    key=(r['rid'],seg['index'])
                    if key in written:raise RuntimeError('Unique outer OOF coverage')
                    written.add(key);cache_manifest.append(dict(rid=r['rid'],record=r['record'],subject=r['subject'],family=outer,segment=seg['index'],start=a,stop=z,flat_start=first,flat_stop=last,model_sha256=model['identity']['model_sha256']))
                    all_pred=np.column_stack((base,base+model['ymean'][:3],base+prediction[:,:3],prediction[:,3],np.full(z-a,model['ymean'][3])))
                    rr,mm,pc,yc=c.scores(all_pred,y)
                    difference=np.abs(rr[:3]-rr[3:6]);bound=c.SCORE_ATOL+c.SCORE_RTOL*np.abs(rr[:3])
                    if (difference>bound).any():raise RuntimeError('Only-intercept PCC invariant')
                    counts['intercept_r_checks']+=3;counts['outer_rule_scalar_presentations']+=all_pred.size
                    for j,rule in enumerate(rules):
                        tables.row('OUTER_SEGMENTS',dict(rule=rule,outer_family=outer,rid=r['rid'],subject=r['subject'],segment=seg['index'],start=a,stop=z,r=float(rr[j]),MSE=float(mm[j]),constant_prediction=bool(pc[j]),constant_target=bool(yc[j])))
                        accumulate(outer_acc,(rule,r['subject']),rr[j],mm[j]);accumulate(family_acc,(rule,outer,r['subject']),rr[j],mm[j])
                    d.guard()
            d.progress('OUTER_COMPLETE',counts=counts,outer_family=outer)
        cache.flush();del cache
        if len(written)!=1153 or counts['actual_decompositions']!=10 or counts['actual_coefficient_vectors']!=232 or counts['OUTER_feature_target_points']!=4427520:raise RuntimeError('Actual10/232 complete OOF geometry')
        for (rule,subject),v in sorted(outer_acc.items()):tables.row('OUTER_PEOPLE',dict(rule=rule,subject=subject,segments=v[2],r=v[0]/v[2],MSE=v[1]/v[2]))
        rules_summary=[]
        for rule in rules:
            group=[v for (key,s),v in outer_acc.items() if key==rule]
            if len(group)!=49:raise RuntimeError('All49 people for each11 outputs')
            metric=dict(rule=rule,people=49,r=float(np.mean([v[0]/v[2] for v in group])),MSE=float(np.mean([v[1]/v[2] for v in group])))
            tables.row('RULES',metric);rules_summary.append(metric)
            for family in families:
                group=[v for (key,f,s),v in family_acc.items() if (key,f)==(rule,family)]
                tables.row('FAMILY',dict(rule=rule,family=family,people=len(group),r=float(np.mean([v[0]/v[2] for v in group])),MSE=float(np.mean([v[1]/v[2] for v in group]))))
        for seed in p['seeds']:
            left='C_EEG'+str(seed)
            for right in ['C'+str(seed),'C_MEAN'+str(seed)]:
                deltas=[]
                for subject in sorted(p['subjects']):
                    a=outer_acc[left,subject];b=outer_acc[right,subject]
                    if a[2]!=b[2]:raise RuntimeError('Paired correction and base support')
                    dr=a[0]/a[2]-b[0]/b[2];dm=a[1]/a[2]-b[1]/b[2];deltas.append((dr,dm))
                    tables.row('PAIR_PEOPLE',dict(seed=seed,left=left,right=right,subject=subject,delta_r=dr,delta_MSE=dm))
                tables.row('PAIR_SEEDS',dict(seed=seed,left=left,right=right,people=49,delta_r=float(np.mean([q[0] for q in deltas])),delta_MSE=float(np.mean([q[1] for q in deltas]))))
                for family in families:
                    group=[]
                    for (rule,f,subject),a in family_acc.items():
                        if (rule,f)!=(left,family):continue
                        b=family_acc[right,family,subject];group.append((a[0]/a[2]-b[0]/b[2],a[1]/a[2]-b[1]/b[2]))
                    tables.row('PAIR_FAMILY',dict(seed=seed,left=left,right=right,family=family,people=len(group),delta_r=float(np.mean([q[0] for q in group])),delta_MSE=float(np.mean([q[1] for q in group]))))
        tables.close()
        if tables.counts['OUTER_SEGMENTS']!=12683 or tables.counts['OUTER_PEOPLE']!=539:raise RuntimeError('Full11 rules outer tables')
        d.write(d.ROOT/'OOF_MANIFEST.json',dict(path=str(cache_path),sha256=d.sha(cache_path),shape=[4427520,4],dtype='float64',
            columns=['residual1024','residual2026','residual31415','direct_target'],net_array_bytes=141680640,segments=cache_manifest,server_only=True))
        d.write(d.ROOT/'SERVER_ONLY_MODELS.json',models)
        d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),rules=rules_summary,
            records=85,people=49,segments=1153,unique_target_points=4427520,counts=dict(counts),table_rows=dict(tables.counts),
            actual_training_sets=10,logical_training_sets=16,coefficient_vectors_actual=232,coefficient_vector_logical_uses=448,
            wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            scalar_CSV_max_row_bytes=tables.max_row_bytes,
            root_bytes_before_receipt=d.tree_bytes(),OOF_manifest_sha256=d.sha(d.ROOT/'OOF_MANIFEST.json'),
            expert_NN=0,old_norm_reused=False,old_VAL_test_external_reads=0,upstream_scale_refits=0,outer_grid_scored=False,
            inner_choices_frozen_sha256=d.sha(d.ROOT/'INNER_SELECTION_FROZEN.json'),coefficients_training_statistics_predictions_server_only=True))
        print(d.read(d.ROOT/'COMPLETED.json'))
    finally:tables.close()
