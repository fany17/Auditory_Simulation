"""D36 streaming CAL-only spectra, FP64 energies; no torch/checkpoints/VAL."""
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import resource
import time
import numpy as np
import pub_01_s03_ss07_residual_spectrum as d
import pub_01_s03_ss07_residual_spectrum_core as c


class Tables:
    def __init__(self):self.handles={};self.counts=defaultdict(int);self.NA=defaultdict(int);self.max_bytes=defaultdict(int)
    def row(self,name,row,cap=512):
        # Persist enough digits for FP64 roundtrip; NA stays explicit, not NaN.
        values={k:(format(float(v),'.17g') if isinstance(v,(float,np.floating)) else v) for k,v in row.items()}
        buf=io.StringIO(newline='');csv.writer(buf).writerow(values.values());line=buf.getvalue()
        size=len(line.encode());self.max_bytes[name]=max(self.max_bytes[name],size)
        if size>cap:raise RuntimeError('Frozen wide CSV line bound '+name+' '+str(size))
        if name not in self.handles:
            f=(d.ROOT/'tables'/(name+'.csv')).open('x',newline='');csv.writer(f).writerow(values.keys());self.handles[name]=f
        self.handles[name].write(line);self.counts[name]+=1;self.NA[name]+=sum(x=='NA' for x in values.values())
    def close(self):
        for f in self.handles.values():f.flush();f.close()


def add(mapping,key,E,B):
    if key not in mapping:mapping[key]=[np.zeros((7,8)),np.zeros(9),0]
    s=mapping[key];s[0]+=E;s[1]+=B;s[2]+=1


def merged(stats):return [sum((s[0] for s in stats),np.zeros((7,8))),sum((s[1] for s in stats),np.zeros(9)),sum(s[2] for s in stats)]


def emit(tables,name,meta,E,B):
    for band in range(7):tables.row(name,dict(meta,band=band,**c.fields(E[band])))
    tables.row(name+'_BIAS',dict(meta,**dict(zip(c.BIAS,map(float,B)))))


def run(p):
    start=time.monotonic();cpu=time.process_time();audit=c.fresh_audit();seen=set();hashed_bytes=0
    (d.ROOT/'tables').mkdir(exist_ok=False);tables=Tables();record_stats={};person_stats={};pf_stats={}
    masks_verified=0;segment_instances=0;record_source_seed=0
    def load(path):
        nonlocal hashed_bytes
        if path not in p['cache_assets'] or path in seen:raise RuntimeError('Read each allowed CAL asset once only')
        expected=p['cache_assets'][path]
        if d.sha(path)!=expected['sha256']:raise RuntimeError('Actual CAL cache byte identity '+path)
        seen.add(path);hashed_bytes+=expected['bytes']
        return np.load(path,mmap_mode='r',allow_pickle=False)
    try:
        for record in p['records']:
            g=record['geometry'];rid=g['rid'];subject=g['subject'];family=g['family'];n=g['n']
            held=load(record['HELD']['waves']['path']);keep=load(record['HELD']['valid']['path'])
            if held.shape!=(n,7) or held.dtype!=np.float64 or keep.shape!=(n,) or keep.dtype!=np.bool_:raise RuntimeError('Original HELD schema')
            if not np.isfinite(held).all():raise RuntimeError('Finite HELD physical cache')
            intervals=c.spans(keep);segments=c.segment_geometry(keep);masks_verified+=1
            if intervals!=[(g['start'],g['stop'])] or len(segments)!=g['segments'] or int(keep.sum())!=g['valid']:raise RuntimeError('Actual mask versus frozen metadata')
            tables.row('RECORD_GEOMETRY',dict(rid=rid,subject=subject,family=family,n=n,start=g['start'],stop=g['stop'],valid=g['valid'],segments=len(segments),points=g['points'],tail=g['tail']),cap=384)
            for j,seed in enumerate(p['seeds']):
                old=record['IS'][str(seed)];iswaves=load(old['waves_path']);ismask=load(old['valid_path']);masks_verified+=1
                if iswaves.shape!=(n,4) or iswaves.dtype!=np.float64 or ismask.dtype!=np.bool_ or ismask.shape!=(n,):raise RuntimeError('Original IS schema')
                if not np.array_equal(ismask,keep) or not np.array_equal(iswaves[:,2],held[:,6]) or not np.isfinite(iswaves[:,:3]).all():raise RuntimeError('Same CAL target/mask and finite IS predictions')
                for source in ['HELD','IS']:
                    t=held[:,j] if source=='HELD' else iswaves[:,0]
                    w=held[:,j+3] if source=='HELD' else iswaves[:,1];y=held[:,6]
                    record_source_seed+=1
                    for k,(a,z) in enumerate(segments):
                        E,B=c.compute(t[a:z],w[a:z],y[a:z],audit);segment_instances+=1
                        meta=dict(source=source,seed=seed,rid=rid,segment=k,start=a,stop=z)
                        for band in range(7):tables.row('SEGMENT_BANDS',dict(meta,band=band,**c.fields(E[band])))
                        tables.row('SEGMENT_BIAS',dict(meta,**dict(zip(c.BIAS,map(float,B)))),cap=384)
                        add(record_stats,(source,seed,rid),E,B);add(person_stats,(source,seed,subject),E,B);add(pf_stats,(source,seed,subject,family),E,B)
                    del t,w,y
                del iswaves,ismask
            del held,keep
        if len(seen)!=len(p['cache_assets']) or masks_verified!=340 or record_source_seed!=510 or segment_instances!=6918:raise RuntimeError('Exact once-only cache/condition/segment count')
        if tables.counts['SEGMENT_BANDS']!=48426:raise RuntimeError('Complete seven bands')
        family_names=sorted(p['geometry']['families']);subjects=sorted(p['geometry']['people_segments']);macros={};coverage=[]
        for (source,seed,rid),s in sorted(record_stats.items()):
            g=p['records'][rid]['geometry'];emit(tables,'RECORD_BANDS',dict(source=source,seed=seed,rid=rid,subject=g['subject'],family=g['family'],segments=s[2]),s[0]/s[2],s[1]/s[2])
        for (source,seed,subject),s in sorted(person_stats.items()):emit(tables,'PERSON_BANDS',dict(source=source,seed=seed,subject=subject,segments=s[2]),s[0]/s[2],s[1]/s[2])
        for source in ['HELD','IS']:
            for seed in p['seeds']:
                base=[person_stats[source,seed,s] for s in subjects];E,B=c.equal_person_pool(base);macros[source,seed]=(E,B)
                emit(tables,'MACRO_BANDS',dict(source=source,seed=seed,people=49,segments=1153),E,B)
                for band in range(7):
                    f=c.fields(E[band])
                    for method in ['T','W','C']:
                        tables.row('MACRO_METHODS',dict(source=source,seed=seed,method=method,band=band,target_power=f['target_power'],prediction_power=f['pred_'+method+'_power'],residual_power=f['err_'+method+'_power'],residual_target_ratio=f['err_'+method+'_target_ratio'],signed_TW_residual_spectral_corr=f['signed_residual_spectral_corr']))
                contributions=[];bias_contributions=[]
                for family in family_names:
                    group=[s for (a,b,h,f),s in pf_stats.items() if (a,b,f)==(source,seed,family)]
                    EF,BF=c.equal_person_pool(group)
                    emit(tables,'FAMILY_BANDS',dict(source=source,seed=seed,family=family,people=len(group),segments=sum(s[2] for s in group)),EF,BF)
                    contribution=np.zeros((7,8));bias_contribution=np.zeros(9)
                    for subject in subjects:
                        s=pf_stats.get((source,seed,subject,family))
                        if s is not None:
                            den=person_stats[source,seed,subject][2];contribution+=s[0]/den/49;bias_contribution+=s[1]/den/49
                    contributions.append(contribution)
                    bias_contributions.append(bias_contribution)
                    emit(tables,'FAMILY_FIXED49_CONTRIBUTION',dict(source=source,seed=seed,family=family,fixed_people=49),contribution,bias_contribution)
                    left=[];missing=[]
                    for subject in subjects:
                        candidates=[s for (a,b,h,f),s in pf_stats.items() if (a,b,h)==(source,seed,subject) and f!=family]
                        if candidates:left.append(merged(candidates))
                        else:missing.append(subject)
                    EL,BL=c.equal_person_pool(left)
                    emit(tables,'LEAVE_ONE_FAMILY_OUT',dict(source=source,seed=seed,removed_family=family,people=len(left),segments=sum(s[2] for s in left)),EL,BL)
                    coverage.append(dict(source=source,seed=seed,removed_family=family,remaining_people=len(left),missing_people=missing))
                c.close(sum(contributions,np.zeros((7,8))),E,audit)
                c.close(sum(bias_contributions,np.zeros(9)),B,audit)
        for source in ['HELD','IS']:
            E=np.mean([macros[source,seed][0] for seed in p['seeds']],axis=0);B=np.mean([macros[source,seed][1] for seed in p['seeds']],axis=0)
            emit(tables,'EQUAL_SEED_MEAN',dict(source=source,seeds=3,people_per_seed=49),E,B)
        tables.close()
        if d.tree_bytes()>p['root_cap']:raise RuntimeError('Actual output root cap')
        d.write(d.ROOT/'COVERAGE.json',dict(original=p['geometry'],leave_one_family_out=coverage))
        d.write(d.ROOT/'COMPLETED.json',dict(passed=True,conditions=18,source_seed_pairs=6,records=85,people=49,segments=1153,segment_source_seed_instances=segment_instances,
            source_seed_records=record_source_seed,cache_paths_read=len(seen),mask_arrays_verified=masks_verified,hashed_cache_bytes=hashed_bytes,
            table_rows=dict(tables.counts),NA_cells=dict(tables.NA),max_CSV_row_bytes=dict(tables.max_bytes),identities=audit,
            source_sha256=d.sha(Path(__file__)),protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
            RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,root_bytes_before_receipt=d.tree_bytes(),NN=0,optimizer_updates=0,new_scale_fits=0,
            VAL_test_external_reads=0,frequency_or_person_selection=False,interpretation='Descriptive pooled signed residual spectral correlation, not MSC, not residual EEG predictability or SOTA evidence'))
        print(json.dumps(d.read(d.ROOT/'COMPLETED.json')))
    finally:tables.close()
