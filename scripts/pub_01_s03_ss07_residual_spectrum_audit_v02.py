"""Independent D36 v02: joint completion after preserved post-compute cleanup failure.
Same predetermined raw-cache spot checks and full CSV aggregation as v01.
No production imports, torch, EEG/checkpoints, fitting, or VAL/test data.
"""
import os
os.sched_setaffinity(0,[0,1,2,3])
os.environ.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
import csv,hashlib,json,math,time,resource
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_spectrum_20261203')
OUT=ROOT/'coordinator_audit_v02'
ATOL=2e-11
RTOL=2e-9
EN=['target_power','pred_T_power','pred_W_power','pred_C_power','err_T_power','err_W_power','err_C_power','err_TW_cross']
BI=['bias_T','bias_W','bias_C','segment_bias_square_T','segment_bias_square_W','segment_bias_square_C','raw_MSE_T','raw_MSE_W','raw_MSE_C']
checks=0
max_abs=0.
max_fraction=0.
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text())
def ck(a,b,label):
 global checks,max_abs,max_fraction
 if isinstance(a,str) and a=='NA':
  assert isinstance(b,str) and b=='NA',label
  checks+=1;return
 assert not(isinstance(b,str) and b=='NA'),label
 aa=np.asarray(a,dtype=float);bb=np.asarray(b,dtype=float)
 assert aa.shape==bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all(),label
 delta=np.abs(aa-bb);bound=ATOL+RTOL*np.maximum(np.abs(aa),np.abs(bb))
 checks+=aa.size;max_abs=max(max_abs,float(delta.max(initial=0)));max_fraction=max(max_fraction,float((delta/bound).max(initial=0)))
 assert np.all(delta<=bound),(label,float(delta.max(initial=0)),float((delta/bound).max(initial=0)))
def vals(row,names):return np.array([float(row[k]) for k in names])
def loadcsv(name):
 with (ROOT/'tables'/f'{name}.csv').open(newline='') as f:return list(csv.DictReader(f))
def extras(E):
 r={EN[i]:float(x) for i,x in enumerate(E)}
 for i,k in enumerate(['T','W','C']):r['err_'+k+'_target_ratio']=float(E[4+i]/E[0]) if E[0]>0 else 'NA'
 r['signed_residual_spectral_corr']=float(E[7]/math.sqrt(E[4]*E[5])) if E[4]>0 and E[5]>0 else 'NA'
 return r
def compareE(row,E,label):
 for k,v in extras(E).items():ck(v,row[k],label+':'+k)
def spectrum(t,w,y):
 N=3840
 raw=np.stack([y,t,w,(t+w)*.5])
 residual=np.stack([t-y,w-y,(t+w)*.5-y])
 allseries=np.concatenate([raw,residual])
 centered=allseries-allseries.mean(axis=1)[:,None]
 window=np.hanning(N)
 F=np.fft.rfft(centered*window,axis=1)
 fold=np.ones(N//2+1);fold[1:-1]=2
 powers=np.square(F.real)+np.square(F.imag)
 cross=F[4].real*F[5].real+F[4].imag*F[5].imag
 perbin=np.vstack([powers,cross])*fold/(N*np.dot(window,window))
 freq=np.arange(N//2+1)*(64/N)
 bands=[(0,.5),(.5,1),(1,2),(2,4),(4,8),(8,16),(16,32)]
 energy=[]
 for i,(lo,hi) in enumerate(bands):
  use=(freq>=lo)&((freq<hi) if i<6 else(freq<=hi))
  energy.append(perbin[:,use].sum(axis=1))
 E=np.array(energy)
 ck(E[:,:7].sum(axis=0),np.sum((centered*window)**2,axis=1)/np.dot(window,window),'independent Parseval')
 ck(E[:,6],.25*(E[:,4]+E[:,5]+2*E[:,7]),'independent cross identity')
 bias=residual.mean(axis=1)
 B=np.r_[bias,bias*bias,np.mean(residual*residual,axis=1)]
 return E,B
def aggregate(records):
 count=sum(x[2] for x in records)
 return (sum((x[0] for x in records),np.zeros((7,8))),sum((x[1] for x in records),np.zeros(9)),count)
def meanperson(records):
 return np.mean([x[0]/x[2] for x in records],axis=0),np.mean([x[1]/x[2] for x in records],axis=0)
def main():
 start=time.monotonic();cpu=time.process_time()
 assert not OUT.exists(),'Unique audit root, no automatic retry'
 p=js(ROOT/'PROTOCOL_V01.json');done=js(ROOT/'COMPLETED.json');ex=js(ROOT/'EXIT.json')
 assert done['passed'] and ex['exit_code']==1 and ex['true_Popen_wait']
 final=js(ROOT/'finalize_v02/COMPLETED.json');fexit=js(ROOT/'finalize_v02/EXIT.json');review=js(ROOT/'FINALIZATION_REVIEW_V02.json')
 assert final['passed'] and fexit['exit_code']==0 and fexit['true_Popen_wait'] and review['passed']
 assert final['original_exit_code']==1 and final['scientific_original_process_failed_cleanup'] and final['original_failure_not_overwritten']
 assert final['original_exit_sha256']==sha(ROOT/'EXIT.json') and final['original_FAILURE_sha256']==sha(ROOT/'FAILURE.json')
 assert final['original_COMPUTATION_COMPLETED_sha256']==sha(ROOT/'COMPLETED.json')
 assert final['production_protocol_sha256']==review['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json')
 assert final['finalizer_source_sha256']==review['finalizer_source_sha256']==sha(ROOT/'input_v01/pub_01_s03_ss07_residual_spectrum_finalize_v02.py')
 assert 'finally:tables.close()' in js(ROOT/'FAILURE.json')['error'] and js(ROOT/'FAILURE.json')['error'].rstrip().endswith('ValueError: I/O operation on closed file.')
 assert final['real_cache_reads']==final['FFT_recomputations']==final['NN']==final['optimizer_updates']==0
 assert len(final['table_files'])==len(done['table_rows'])
 for table in final['table_files']:
  assert Path(table['path']).is_relative_to(ROOT/'tables')
  assert sha(table['path'])==table['sha256'] and Path(table['path']).stat().st_size==table['bytes']
 assert sha(ROOT/'PROTOCOL_V01.json')==js(ROOT/'FROZEN_V01.json')['protocol_sha256']==done['protocol_sha256']
 for fn,h in p['sources'].items():assert sha(fn)==h,fn
 OUT.mkdir()
 source_sha=sha(__file__)
 (OUT/'FROZEN.json').write_text(json.dumps(dict(source_sha256=source_sha,protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),atol=ATOL,rtol=RTOL,scope='24 predetermined first-family-segment raw-cache checks plus all6918 segment identities and full record/person/family/macro CSV reaggregation',NN=0,updates=0),indent=2)+'\n')
 try:
  rows=loadcsv('SEGMENT_BANDS');biasrows=loadcsv('SEGMENT_BIAS')
  assert len(rows)==48426 and len(biasrows)==6918
  seg={}
  for r in rows:
   key=(r['source'],int(r['seed']),int(r['rid']),int(r['segment']))
   if key not in seg:seg[key]=[np.zeros((7,8)),None,set(),int(r['start']),int(r['stop'])]
   item=seg[key];b=int(r['band'])
   assert b not in item[2] and 0<=b<7
   item[2].add(b);item[0][b]=vals(r,EN)
   assert item[3:]==[int(r['start']),int(r['stop'])]
   compareE(r,item[0][b],'segment ratio')
   ck(item[0][b,6],.25*(item[0][b,4]+item[0][b,5]+2*item[0][b,7]),'every CSV cross identity')
  for r in biasrows:
   key=(r['source'],int(r['seed']),int(r['rid']),int(r['segment']))
   assert seg[key][1] is None
   seg[key][1]=vals(r,BI)
  assert len(seg)==6918
  records={}
  for key,item in seg.items():
   source,seed,rid,k=key;g=p['records'][rid]['geometry']
   assert item[2]==set(range(7)) and item[1] is not None
   assert item[3:]==[g['start']+3840*k,g['start']+3840*(k+1)] and 0<=k<g['segments']
   kr=(source,seed,rid)
   if kr not in records:records[kr]=[np.zeros((7,8)),np.zeros(9),0]
   records[kr][0]+=item[0];records[kr][1]+=item[1];records[kr][2]+=1
  assert len(records)==510
  first={}
  for entry in p['records']:
   g=entry['geometry'];first.setdefault(g['family'],entry)
  assert len(first)==4
  raw_checks=[]
  for family,entry in sorted(first.items()):
   g=entry['geometry'];rid=g['rid'];a=g['start'];z=a+3840
   m=entry['HELD']['waves'];assert sha(m['path'])==m['sha256']
   held=np.load(m['path'],mmap_mode='r',allow_pickle=False)
   mm=entry['HELD']['valid'];assert sha(mm['path'])==mm['sha256']
   keep=np.load(mm['path'],mmap_mode='r',allow_pickle=False);assert keep[a:z].all()
   for j,seed in enumerate(p['seeds']):
    m=entry['IS'][str(seed)]
    assert sha(m['waves_path'])==m['waves_sha256'] and sha(m['valid_path'])==m['valid_sha256']
    isdata=np.load(m['waves_path'],mmap_mode='r',allow_pickle=False)
    ismask=np.load(m['valid_path'],mmap_mode='r',allow_pickle=False);assert ismask[a:z].all()
    ck(held[a:z,6],isdata[a:z,2],'spot target coordinates')
    for source,x,y,target in [('HELD',held[a:z,j],held[a:z,j+3],held[a:z,6]),('IS',isdata[a:z,0],isdata[a:z,1],isdata[a:z,2])]:
     E,B=spectrum(x,y,target);stored=seg[source,seed,rid,0]
     ck(E,stored[0],'raw-cache independent spectral energies')
     ck(B,stored[1],'raw-cache independent raw bias/MSE')
     raw_checks.append(dict(source=source,seed=seed,rid=rid,family=family,start=a,stop=z))
   del held,keep,isdata,ismask
  byperson=defaultdict(list);byfamily=defaultdict(list)
  for key,v in records.items():
   source,seed,rid=key;g=p['records'][rid]['geometry']
   byperson[source,seed,g['subject']].append(v)
   byfamily[source,seed,g['subject'],g['family']].append(v)
  people={k:aggregate(v) for k,v in byperson.items()}
  personfamily={k:aggregate(v) for k,v in byfamily.items()}
  subjects=sorted(p['geometry']['people_segments']);families=sorted(first)
  expected={name:{} for name in ['RECORD_BANDS','PERSON_BANDS','MACRO_BANDS','FAMILY_BANDS','FAMILY_FIXED49_CONTRIBUTION','LEAVE_ONE_FAMILY_OUT','EQUAL_SEED_MEAN']}
  for (source,seed,rid),v in records.items():expected['RECORD_BANDS'][source,seed,str(rid)]=(v[0]/v[2],v[1]/v[2])
  for (source,seed,sub),v in people.items():expected['PERSON_BANDS'][source,seed,sub]=(v[0]/v[2],v[1]/v[2])
  for source in ['HELD','IS']:
   for seed in p['seeds']:
    macro=meanperson([people[source,seed,s] for s in subjects]);expected['MACRO_BANDS'][source,seed,'']=macro
    for family in families:
     group=[v for (so,se,sub,fa),v in personfamily.items() if (so,se,fa)==(source,seed,family)]
     expected['FAMILY_BANDS'][source,seed,family]=meanperson(group)
     CE=np.zeros((7,8));CB=np.zeros(9);left=[]
     for sub in subjects:
      v=personfamily.get((source,seed,sub,family))
      if v is not None:CE+=v[0]/people[source,seed,sub][2]/49;CB+=v[1]/people[source,seed,sub][2]/49
      rest=[v for (so,se,su,fa),v in personfamily.items() if (so,se,su)==(source,seed,sub) and fa!=family]
      if rest:left.append(aggregate(rest))
     expected['FAMILY_FIXED49_CONTRIBUTION'][source,seed,family]=(CE,CB)
     expected['LEAVE_ONE_FAMILY_OUT'][source,seed,family]=meanperson(left)
   expected['EQUAL_SEED_MEAN'][source,0,'']=(np.mean([expected['MACRO_BANDS'][source,s,''][0] for s in p['seeds']],axis=0),np.mean([expected['MACRO_BANDS'][source,s,''][1] for s in p['seeds']],axis=0))
  fields={'RECORD_BANDS':'rid','PERSON_BANDS':'subject','FAMILY_BANDS':'family','FAMILY_FIXED49_CONTRIBUTION':'family','LEAVE_ONE_FAMILY_OUT':'removed_family'}
  table_counts={}
  for name,mapping in expected.items():
   rs=loadcsv(name);bs=loadcsv(name+'_BIAS');table_counts[name]=len(rs)
   assert len(rs)==len(mapping)*7 and len(bs)==len(mapping)
   used=set()
   for r in rs:
    key=(r['source'],int(r.get('seed',0)),r.get(fields.get(name,''),''))
    pair=key+(int(r['band']),);assert pair not in used;used.add(pair)
    compareE(r,mapping[key][0][int(r['band'])],name)
   used=set()
   for r in bs:
    key=(r['source'],int(r.get('seed',0)),r.get(fields.get(name,''),''))
    assert key not in used;used.add(key);ck(vals(r,BI),mapping[key][1],name+' bias')
  method_rows=loadcsv('MACRO_METHODS')
  assert len(method_rows)==126 and len({(r['source'],r['seed'],r['method'],r['band']) for r in method_rows})==126
  for r in method_rows:
   E=expected['MACRO_BANDS'][r['source'],int(r['seed']),''][0][int(r['band'])]
   j=['T','W','C'].index(r['method']);v=extras(E)
   for field,value in [('target_power',E[0]),('prediction_power',E[1+j]),('residual_power',E[4+j]),('residual_target_ratio',v['err_'+r['method']+'_target_ratio']),('signed_TW_residual_spectral_corr',v['signed_residual_spectral_corr'])]:ck(value,r[field],'method table')
  assert len(raw_checks)==24
  result=dict(passed=True,original_scientific_exit_code=ex['exit_code'],finalization_exit_code=fexit['exit_code'],original_cleanup_failure_preserved=True,source_sha256=source_sha,protocol_sha256=sha(ROOT/'PROTOCOL_V01.json'),checks=checks,max_absolute_difference=max_abs,max_tolerance_fraction=max_fraction,atol=ATOL,rtol=RTOL,raw_cache_segment_checks=raw_checks,raw_cache_segments=24,CSV_segment_instances=6918,CSV_band_rows=48426,all_aggregate_table_rows=table_counts,scientific_scope='Raw-cache spectrum checked on predetermined first segment of first record for each of4 families x2 sources x3 seeds; all remaining per-segment cache spectra not recomputed. All supplied segment identities and published aggregates independently reconstructed.',wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,NN=0,updates=0,VAL_test_external_reads=0)
  (OUT/'COMPLETED.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result))
 except BaseException:
  import traceback
  (OUT/'FAILURE.json').write_text(json.dumps(dict(error=traceback.format_exc(),source_sha256=source_sha),indent=2)+'\n')
  raise
if __name__=='__main__':main()
