"""D38 once-only HELD extraction, four nested shared readouts, full18-rule OOF."""
from collections import defaultdict
import csv
import io
import itertools
import os
from pathlib import Path
import resource
import time
import numpy as np
import torch

import pub_01_s03_ss07_internal_readout as d
import pub_01_s03_ss07_internal_readout_core as c


class Tables:
    def __init__(self):self.files={};self.writers={};self.counts=defaultdict(int);self.max_row=0
    def row(self,name,row):
        if name not in self.files:
            f=(d.ROOT/(name+'.csv')).open('x',newline='');w=csv.DictWriter(f,list(row));w.writeheader();self.files[name]=f;self.writers[name]=w
        b=io.StringIO(newline='');csv.DictWriter(b,self.writers[name].fieldnames).writerow(row);size=len(b.getvalue().encode())
        if size>512:raise RuntimeError('Frozen512B scalar row')
        self.max_row=max(size,self.max_row);self.writers[name].writerow(row);self.counts[name]+=1
    def close(self):c.ridge.safe_close(self.files.values())


def npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.writing')
    if path.exists():raise RuntimeError('No overwrite server-only array')
    with temp.open('xb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    return dict(path=str(path),sha256=d.sha(path),bytes=path.stat().st_size,server_only=True)


def save_moment(path,m):
    arrays={key:getattr(m,key) for key in ['gram','sx','xy','sy','yy','xmin','xmax','ymin','ymax']};arrays['n']=np.array(m.n,np.int64)
    return npz(path,**arrays)


def accumulate(group,key,r,mse):
    value=group.setdefault(key,[0.,0.,0]);value[0]+=float(r);value[1]+=float(mse);value[2]+=1


@torch.no_grad()
def extract(p,tables,counts):
    started=time.monotonic();cpu=time.process_time();c.configure();features=np.empty((3,4427520,96),np.float64)
    models={s:(c.old.Strong(s,'cuda:0').eval(),c.old.w.model(.65).cuda().eval()) for s in p['seeds']}
    current={s:None for s in p['seeds']};moments={s:{} for s in p['seeds']};original={};moments_manifest=[];audit_manifest=[]
    with np.load(d.SATA/'s03_source_family_crossfit_20261106/formal/seed1024_fold0/READOUT.npz',allow_pickle=False) as f:mean,std=f['mean'].copy(),f['std'].copy()
    first_records={f:next(r['rid'] for r in p['records'] if r['family']==f) for f in p['families']}
    for record in p['records']:
        row=record['row'];rid=record['rid'];n=record['n'];arrays=record['HELD']
        for key in ['waves','valid']:
            meta=arrays[key]
            if d.sha(meta['path'])!=meta['sha256']:raise RuntimeError('Original HELD cache SHA')
            counts['HELD_cache_hash_bytes']+=meta['bytes']
        waves=np.load(arrays['waves']['path'],mmap_mode='r',allow_pickle=False);keep=np.load(arrays['valid']['path'],allow_pickle=False)
        if waves.shape!=(n,7) or waves.dtype!=np.float64 or keep.shape!=(n,) or keep.dtype!=np.bool_ or not np.isfinite(waves).all():raise RuntimeError('Original HELD target/output schema')
        original[rid]=(waves,keep);x=c.normalized(row,mean,std);counts['EEG_reads']+=1;counts['HELD_wave_reads']+=1;counts['HELD_mask_reads']+=1
        for j,seed in enumerate(p['seeds']):
            t,w=models[seed]
            if current[seed]!=row['subject']:
                t.network.load_state_dict(c.checkpoint(p,seed,row['subject'],'T_PERSONAL'),strict=True)
                w.load_state_dict(c.checkpoint(p,seed,row['subject'],'W_PERSONAL'),strict=True);current[seed]=row['subject']
            if any(layer.training for model in [t,w] for layer in model.modules()):raise RuntimeError('Every expert module eval')
            twave,support,tf=c.extract_t(t,x,row,p['TRAIN_phase_native_windows'],counts);wwave,wf=c.extract_w(w,x,counts)
            if not np.isfinite(wf).all():raise RuntimeError('Finite original W32 preprojection feature')
            if not np.array_equal(support,keep):raise RuntimeError('Original HELD mask unchanged')
            errors=[]
            for predicted,old in [(twave,waves[:,j]),(wwave,waves[:,j+3]),((twave+wwave)*.5,(waves[:,j]+waves[:,j+3])*.5)]:
                error=np.abs(predicted-old);errors.append(float(error.max()))
                if not np.isfinite(predicted).all() or (error>p['scalar_bridge_atol']+p['scalar_bridge_rtol']*np.abs(old)).any():raise RuntimeError('Prespecified full physical scalar identity bridge')
            tables.row('SCALAR_BRIDGE',dict(seed=seed,rid=rid,subject=row['subject'],record=row['record'],T_max_abs=errors[0],W_max_abs=errors[1],C_max_abs=errors[2],mask_equal=True))
            m=c.ridge.Moments(98,1)
            for seg in record['segments']:
                a,z=seg['start'],seg['stop'];first,last=seg['flat_start'],seg['flat_stop']
                if z-a!=3840 or not keep[a:z].all():raise RuntimeError('Original complete3840 target support')
                features[j,first:last,:64]=tf[a:z];features[j,first:last,64:]=wf[a:z]
                design=np.empty((98,3840),np.float64,order='F');design[:96]=features[j,first:last].T;design[96]=waves[a:z,j];design[97]=waves[a:z,j+3]
                if not np.isfinite(design).all():raise RuntimeError('Finite complete98-column record moment feature')
                response=(waves[a:z,6]-(waves[a:z,j]+waves[a:z,j+3])*.5)[:,None];m.add(design,response)
                counts['record_moment_segment_calls']+=1;counts['record_moment_points']+=3840;counts['Gram_lower_product_terms']+=3840*98*99//2
                if rid==first_records[record['family']] and seg['index']==record['segments'][0]['index']:
                    info=npz(d.ROOT/f'audit_features/seed{seed}_{rid}.npz',features=features[j,first:last],physical=np.column_stack((waves[a:z,j],waves[a:z,j+3],(waves[a:z,j]+waves[a:z,j+3])*.5,waves[a:z,6])),start=np.array(a),stop=np.array(z))
                    audit_manifest.append(dict(info,seed=seed,rid=rid,record=record['record'],family=record['family'],start=a,stop=z,columns='features[T64,W32]; physical[T,W,C,y]'))
            if m.n!=sum(s['stop']-s['start'] for s in record['segments']):raise RuntimeError('Same original moment target points')
            moments[seed][rid]=m
            info=save_moment(d.ROOT/f'record_moments/seed{seed}_{rid}.npz',m);moments_manifest.append(dict(info,seed=seed,rid=rid,subject=record['subject'],family=record['family'],points=m.n,columns='T64,W32,Tphysical,Wphysical',response='y-C_s',Gram_layout='FP64 lower triangle authoritative; upper zero'))
            del tf,wf,twave,wwave,design,response
        del x;d.guard()
        if torch.cuda.max_memory_reserved()>p['CUDA_cap']:raise RuntimeError('Formal CUDA cap')
        d.update(d.ROOT/'PROGRESS.json',dict(phase='FEATURES',records=counts['EEG_reads'],counts=dict(counts)))
    for key,expected in p['expected_inference'].items():
        if key=='target_reads':continue
        if counts[key]!=expected:raise RuntimeError('Once-only exact expert budget '+key)
    if features.nbytes!=10201006080 or len(moments_manifest)!=255 or len(audit_manifest)!=12:raise RuntimeError('Feature RAM and retained finite audit budget')
    d.write(d.ROOT/'RECORD_MOMENTS_MANIFEST.json',dict(records=moments_manifest,count=255,raw_statistics_server_only=True,extra_XTX_traversals=0))
    d.write(d.ROOT/'AUDIT_FEATURES_MANIFEST.json',dict(records=audit_manifest,count=12,full_feature_cache_persisted=False))
    d.write(d.ROOT/'EXTRACTION_COMPLETED.json',dict(passed=True,counts=dict(counts),feature_RAM_bytes=features.nbytes,wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu,CUDA_peak_reserved=torch.cuda.max_memory_reserved(),record_moments_bytes=sum(v['bytes'] for v in moments_manifest),audit_feature_bytes=sum(v['bytes'] for v in audit_manifest)))
    del models;torch.cuda.empty_cache()
    return features,moments,original


def run(p):
    started=time.monotonic();cpu=time.process_time();tables=Tables();counts=defaultdict(int);model_manifest=[];inner={};inner_acc={};outer_acc={};family_acc={}
    d.write(d.ROOT/'STARTED.json',dict(**d.identity(),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),expert_NN_before_receipt=0))
    try:features,moments,original=extract(p,tables,counts)
    except BaseException:tables.close();raise
    def expected(families):return next(s for s in p['training_sets'] if s['families']==list(families))
    def matrix(record,seg,seed,role):
        a,z=seg['start'],seg['stop'];j=p['seeds'].index(seed);waves=original[record['rid']][0]
        if role=='P':return np.column_stack((waves[a:z,j],waves[a:z,j+3]))
        f=features[j,seg['flat_start']:seg['flat_stop']]
        return f[:,:64] if role=='T' else f[:,64:] if role=='W' else f
    def fit(families,seed,role,alphas,kind):
        records=[r for r in p['records'] if r['family'] in families];stats=c.ridge.weighted_train([(r['subject'],c.subset(moments[seed][r['rid']],role)) for r in records]);ref=expected(families)
        if stats['TRAIN_people']!=ref['people'] or stats['TRAIN_points']!=ref['points'] or stats['TRAIN_person_points']!=ref['subject_points']:raise RuntimeError('Actual TRAIN-only shared person weights')
        eig=c.ridge.decompose(stats);beta,intercept,error=c.ridge.solve(stats,eig,alphas,[0]*len(alphas));key='__'.join(families)
        info=npz(d.ROOT/f'models/{kind}/seed{seed}_{role}/{key}.npz',raw_weights=beta,raw_intercepts=intercept,alphas=np.asarray(alphas),**c.ridge.stats_arrays(stats))
        info.update(seed=seed,role=role,TRAIN_families=list(families),TRAIN_people=stats['TRAIN_people'],TRAIN_records=stats['TRAIN_records'],TRAIN_points=stats['TRAIN_points'],TRAIN_person_points=stats['TRAIN_person_points'],coefficient_vectors=len(alphas),kind=kind)
        model_manifest.append(info);counts['decompositions']+=1;counts['coefficient_vectors']+=len(alphas)
        for index,alpha in enumerate(alphas):tables.row('NORMAL_EQUATIONS',dict(kind=kind,seed=seed,role=role,key=key,vector=index,alpha=alpha,maximum_abs=float(error[index]),effective_df=float(np.sum(eig[0]/(eig[0]+alpha)))))
        return dict(beta=beta,intercept=intercept,ymean=float(stats['ymean'][0]),identity=info)
    try:
        for pair in itertools.combinations(p['families'],2):
            held=[f for f in p['families'] if f not in pair]
            for seed in p['seeds']:
                for role in c.ROLES:
                    model=fit(pair,seed,role,c.ridge.ALPHAS.tolist(),'inner');inner[pair,seed,role]=model
                    for val in held:
                        outer=next(f for f in held if f!=val)
                        for record in p['records']:
                            if record['family']!=val:continue
                            j=p['seeds'].index(seed);waves=original[record['rid']][0]
                            for seg in record['segments']:
                                a,z=seg['start'],seg['stop'];base=(waves[a:z,j]+waves[a:z,j+3])*.5;y=waves[a:z,6]
                                pred=matrix(record,seg,seed,role)@model['beta']+model['intercept']+base[:,None]
                                rr,mm,pc,yc=c.ridge.scores(pred,y);counts['inner_candidate_scalar_predictions']+=pred.size
                                for k,alpha in enumerate(c.ridge.ALPHAS):
                                    accumulate(inner_acc,(outer,seed,role,k,record['subject']),rr[k],mm[k])
                                    tables.row('INNER_SEGMENTS',dict(outer_family=outer,TRAIN_pair='__'.join(pair),validation_family=val,seed=seed,role=role,rid=record['rid'],subject=record['subject'],segment=seg['index'],alpha=float(alpha),r=float(rr[k]),MSE=float(mm[k]),constant_prediction=bool(pc[k]),constant_target=bool(yc[k])))
                        d.guard()
            d.update(d.ROOT/'PROGRESS.json',dict(phase='INNER',TRAIN_pair=list(pair),counts=dict(counts)))
        if (counts['decompositions'],counts['coefficient_vectors'])!=(72,648):raise RuntimeError('Unique72 inner decompositions/648 vectors')
        choices={}
        for outer in p['families']:
            choices[outer]={}
            for role in c.ROLES:
                candidates=[]
                for k,alpha in enumerate(c.ridge.ALPHAS):
                    per_seed=[]
                    for seed in p['seeds']:
                        group=[(subject,value) for (o,s,r,index,subject),value in inner_acc.items() if (o,s,r,index)==(outer,seed,role,k)];ref=expected(tuple(f for f in p['families'] if f!=outer))
                        if len(group)!=ref['people'] or sum(v[2] for subject,v in group)*3840!=ref['points']:raise RuntimeError('All inner OOF person support')
                        metric=dict(outer_family=outer,seed=seed,role=role,alpha=float(alpha),people=len(group),r=float(np.mean([v[0]/v[2] for subject,v in group])),MSE=float(np.mean([v[1]/v[2] for subject,v in group])))
                        tables.row('INNER_CANDIDATES',metric);per_seed.append(metric)
                        for subject,v in group:tables.row('INNER_PEOPLE',dict(outer_family=outer,seed=seed,role=role,alpha=float(alpha),subject=subject,segments=v[2],r=v[0]/v[2],MSE=v[1]/v[2]))
                    candidate=dict(alpha=float(alpha),r=float(np.mean([v['r'] for v in per_seed])),MSE=float(np.mean([v['MSE'] for v in per_seed])))
                    tables.row('INNER_SHARED_CANDIDATES',dict(outer_family=outer,role=role,**candidate));candidates.append(candidate)
                choices[outer][role]=dict(selected=c.ridge.choose(candidates),candidates=candidates)
        d.write(d.ROOT/'INNER_SELECTION_FROZEN.json',dict(choices=choices,all_inner_complete=True,outer_predictions_or_scores_created=False,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),inner_decompositions=72,inner_vectors=648))
        path=d.ROOT/'OOF_TWELVE_CORRECTIONS.npy'
        if path.exists():raise RuntimeError('No overwrite unique OOF')
        cache=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(4427520,12));written=set();oof_manifest=[]
        for outer in p['families']:
            train=tuple(f for f in p['families'] if f!=outer);selected={(seed,role):fit(train,seed,role,[choices[outer][role]['selected']['alpha']],'outer') for seed in p['seeds'] for role in c.ROLES}
            for record in p['records']:
                if record['family']!=outer:continue
                waves=original[record['rid']][0]
                for seg in record['segments']:
                    a,z=seg['start'],seg['stop'];base=(waves[a:z,:3]+waves[a:z,3:6])*.5;y=waves[a:z,6];result={};correction=np.empty((3840,12))
                    for j,seed in enumerate(p['seeds']):
                        means=[selected[seed,role]['ymean'] for role in c.ROLES]
                        if len(set(means))!=1:raise RuntimeError('Role-independent same TRAIN residual intercept control')
                        result[f'C_{seed}']=base[:,j];result[f'MEAN_{seed}']=base[:,j]+means[0]
                        for ri,role in enumerate(c.ROLES):
                            model=selected[seed,role];value=(matrix(record,seg,seed,role)@model['beta']+model['intercept'])[:,0]
                            correction[:,ri*3+j]=value;result[f'{role}_{seed}']=base[:,j]+value
                    cache[seg['flat_start']:seg['flat_stop']]=correction;counts['outer_correction_scalar_predictions']+=correction.size
                    pred=np.column_stack([result[rule] for rule in p['rules']]);rr,mm,pc,yc=c.ridge.scores(pred,y)
                    for j in range(3):
                        if abs(rr[j]-rr[j+3])>c.ridge.SCORE_ATOL+c.ridge.SCORE_RTOL*abs(rr[j]):raise RuntimeError('Intercept PCC invariant')
                    for k,rule in enumerate(p['rules']):
                        tables.row('OUTER_SEGMENTS',dict(rule=rule,outer_family=outer,rid=record['rid'],subject=record['subject'],segment=seg['index'],start=a,stop=z,r=float(rr[k]),MSE=float(mm[k]),constant_prediction=bool(pc[k]),constant_target=bool(yc[k])))
                        accumulate(outer_acc,(rule,record['subject']),rr[k],mm[k]);accumulate(family_acc,(rule,outer,record['subject']),rr[k],mm[k])
                    key=(record['rid'],seg['index'])
                    if key in written:raise RuntimeError('Unique all12-column OOF coverage')
                    written.add(key);oof_manifest.append(dict(rid=record['rid'],record=record['record'],family=outer,subject=record['subject'],segment=seg['index'],start=a,stop=z,flat_start=seg['flat_start'],flat_stop=seg['flat_stop']))
                    d.guard()
            d.update(d.ROOT/'PROGRESS.json',dict(phase='OUTER',outer_family=outer,counts=dict(counts)))
        cache.flush();del cache
        if len(written)!=1153 or (counts['decompositions'],counts['coefficient_vectors'])!=(120,696):raise RuntimeError('Complete120/696 budget')
        for (rule,subject),v in sorted(outer_acc.items()):tables.row('OUTER_PEOPLE',dict(rule=rule,subject=subject,segments=v[2],r=v[0]/v[2],MSE=v[1]/v[2]))
        rules=[]
        for rule in p['rules']:
            group=[v for (key,subject),v in outer_acc.items() if key==rule]
            if len(group)!=49:raise RuntimeError('Every rule all49 people')
            metric=dict(rule=rule,people=49,r=float(np.mean([v[0]/v[2] for v in group])),MSE=float(np.mean([v[1]/v[2] for v in group])));rules.append(metric);tables.row('RULES',metric)
            for family in p['families']:
                group=[v for (key,f,subject),v in family_acc.items() if (key,f)==(rule,family)]
                tables.row('FAMILY',dict(rule=rule,family=family,people=len(group),r=float(np.mean([v[0]/v[2] for v in group])),MSE=float(np.mean([v[1]/v[2] for v in group]))))
        for seed in p['seeds']:
            for reference in ['C','MEAN','P','T','W']:
                left=f'TW_{seed}';right=f'{reference}_{seed}';deltas=[]
                for subject in p['subjects']:
                    a=outer_acc[left,subject];b=outer_acc[right,subject];dr=a[0]/a[2]-b[0]/b[2];dm=a[1]/a[2]-b[1]/b[2];deltas.append((dr,dm));tables.row('PAIR_PEOPLE',dict(seed=seed,left=left,right=right,subject=subject,delta_r=dr,delta_MSE=dm))
                tables.row('PAIR_SEEDS',dict(seed=seed,left=left,right=right,people=49,delta_r=float(np.mean([v[0] for v in deltas])),delta_MSE=float(np.mean([v[1] for v in deltas]))))
                for family in p['families']:
                    group=[]
                    for (rule,f,subject),a in family_acc.items():
                        if (rule,f)!=(left,family):continue
                        b=family_acc[right,family,subject];group.append((a[0]/a[2]-b[0]/b[2],a[1]/a[2]-b[1]/b[2]))
                    tables.row('PAIR_FAMILY',dict(seed=seed,left=left,right=right,family=family,people=len(group),delta_r=float(np.mean([v[0] for v in group])),delta_MSE=float(np.mean([v[1] for v in group]))))
        tables.close()
        for name,expected_rows in p['expected_table_rows'].items():
            if tables.counts[name]!=expected_rows:raise RuntimeError('Frozen complete table rows '+name)
        d.write(d.ROOT/'SERVER_ONLY_MODELS.json',dict(models=model_manifest,count=120,raw_coefficients_and_statistics_server_only=True))
        d.write(d.ROOT/'OOF_MANIFEST.json',dict(path=str(path),sha256=d.sha(path),shape=[4427520,12],dtype='float64',columns=[f'{role}_{seed}' for role in c.ROLES for seed in p['seeds']],segments=oof_manifest,server_only=True))
        d.guard();d.formal_frozen()
        d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),rules=rules,records=85,people=49,segments=1153,target_points=4427520,counts=dict(counts),table_rows=dict(tables.counts),wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CUDA_peak_reserved=torch.cuda.max_memory_reserved(),root_bytes_before_receipt=d.tree_bytes(),scalar_CSV_max_row_bytes=tables.max_row,full_feature_cache_persisted=False,record_moments_saved=255,finite_audit_feature_segments_saved=12,old_VAL_test_IS_external_reads=0,optimizer_updates=0,all_inner_choices_frozen_before_outer=True))
        print(d.read(d.ROOT/'COMPLETED.json'))
    finally:tables.close()
