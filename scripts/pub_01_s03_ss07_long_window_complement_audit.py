"""D46 independent fixed-waveform audit. Server2203 only; no producer imports/NN/fit."""
import argparse,csv,hashlib,json,math,os,resource,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_long_window_complement_20261204'
OUT=ROOT/'coordinator_audit_v01'
D39=BASE/'s03_fixed_multiseed_waveform_20261203'
D45=BASE/'s03_personal_long_window_20261204'
PYTHON='/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9']
PAIRS=[(a,b) for a in RULES[4:] for b in RULES[:4]]+[('ETW9','ET6'),('ETW9','EW6')]
CHECKS=0;MAX_SCORE=0.;MAX_MOMENT=0.
def need(ok,msg):
 global CHECKS
 CHECKS+=1
 if not ok: raise RuntimeError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def stamp(p):
 s=Path(p).stat();return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
def identity(pid=None):
 p=Path('/proc')/str(os.getpid() if pid is None else pid);a=(p/'stat').read_text().rsplit(')',1)[1].split()
 return dict(PID=int(p.name),UID=p.stat().st_uid,startticks=int(a[19]))
def rows(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def close(x,y,moment=False):
 global MAX_SCORE,MAX_MOMENT
 a=float(x);b=float(y);need(math.isfinite(a) and math.isfinite(b),'Finite comparison')
 error=abs(a-b)
 if moment:MAX_MOMENT=max(MAX_MOMENT,error);limit=5e-8+2e-12*abs(b)
 else:MAX_SCORE=max(MAX_SCORE,error);limit=1e-12
 need(error<=limit,'Frozen absolute score / FP64 moment tolerance')
def score(x,y):
 import numpy as np
 need(x.ndim==y.ndim==1 and x.shape==y.shape and len(x)>1,'Full scalar interval')
 need(np.isfinite(x).all() and np.isfinite(y).all(),'Finite cached waveforms')
 constant_x=bool(np.ptp(x)==0);constant_y=bool(np.ptp(y)==0)
 a=x-x.mean();b=y-y.mean()
 r=0. if constant_x or constant_y else float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)))
 mse=float(np.sum(np.square(x-y))/len(x));need(math.isfinite(r) and math.isfinite(mse),'Finite score')
 return dict(r=r,MSE=mse,constant_prediction=constant_x,constant_target=constant_y)
def family_waves(old,e):
 import numpy as np
 # Direct nine-member coefficients, independent of producer nested averaging.
 t=np.add.reduce(old[:,:3],axis=1);w=np.add.reduce(old[:,3:6],axis=1)
 return dict(T3=t/3,W3=w/3,E3=e,C6=(t+w)/6,ET6=(t+3*e)/6,EW6=(w+3*e)/6,ETW9=(t+w+3*e)/9)
def average(v):return math.fsum(v)/len(v)
def aggregate(blocks):
 subjects=sorted({a['subject'] for a in blocks});out=[]
 for subject in subjects:
  v=[a for a in blocks if a['subject']==subject]
  out.append(dict(subject=subject,blocks=len(v),r=average([a['r'] for a in v]),MSE=average([a['MSE'] for a in v])))
 return out,dict(people=len(out),r=average([a['r'] for a in out]),MSE=average([a['MSE'] for a in out]))
def compare_table(name,expected,keys):
 actual=rows(ROOT/name);need(len(actual)==len(expected),'Complete rows '+name)
 def key(a):return tuple(str(a[k]) for k in keys)
 lookup={key(a):a for a in actual};need(len(lookup)==len(actual),'Unique keys '+name)
 need(set(lookup)=={key(a) for a in expected},'Exact key set '+name)
 for e in expected:
  a=lookup[key(e)]
  for k,v in e.items():
   need(k in a,'Required column '+name+':'+k)
   if isinstance(v,bool):need(a[k].lower()==str(v).lower(),'Boolean '+k)
   elif isinstance(v,int):need(int(a[k])==v,'Integer '+k)
   elif isinstance(v,float):close(a[k],v,moment=name=='MOMENTS.csv' and k.startswith(('sum_','cross_')))
   else:need(a[k]==str(v),'Identity '+k)
 return dict(file=name,rows=len(actual),sha256=sha(ROOT/name))
def pure():
 import numpy as np
 x=np.array([-2.,-1.,1.,2.]);y=x.copy();q=score(x,y);close(q['r'],1.);close(q['MSE'],0.)
 q=score(np.ones(4),y);close(q['r'],0.)
 try:score(np.array([0.,float('nan')]),np.array([1.,2.]))
 except RuntimeError:pass
 else:raise RuntimeError('Nonfinite failed rejection')
 old=np.stack([x,x+1,x-1,-x,-x+2,-x-2,y],1);e=x*.7+3
 w=family_waves(old,e);close(float(np.max(np.abs(w['ETW9']-(2*w['C6']+e)/3))),0.)
 need(not np.allclose(w['ETW9'],(w['C6']+e)/2),'Nine experts != unequal family weights')
 a,b=aggregate([dict(subject='a',r=0.,MSE=1.),dict(subject='a',r=1.,MSE=3.),dict(subject='b',r=1.,MSE=8.)])
 close(b['r'],.75);close(b['MSE'],5.)
 return dict(passed=True,checks=CHECKS,new_NN=0,new_optimizer=0,real_array_reads=0)
def freeze():
 need(not (ROOT/'COMPLETED.json').exists() and not (ROOT/'STARTED.json').exists(),'Freeze before new scores')
 OUT.mkdir()
 pins={str(Path(__file__).resolve()):sha(__file__)}
 for p in [ROOT/'PROTOCOL_V01.json',D39/'PROTOCOL_V01.json',D39/'BLOCKS.csv',D45/'PROTOCOL_V01.json',D45/'PERSONAL_E3_METRICS.json',D45/'coordinator_audit_v01/COMPLETED.json']:
  pins[str(p)]=sha(p)
 formal=read(ROOT/'PROTOCOL_V01.json')
 for path,h in formal['sources'].items():need(sha(path)==h,'Actual producer source/small pin');pins[path]=h
 p39=read(D39/'PROTOCOL_V01.json');payload={}
 for r in p39['supports']['FULL']:
  for k in ['waves','valid']:
   a=r[k];need(Path(a['path']).stat().st_size==a['bytes'],'Known cache byte size')
   payload[a['path']]=dict(stamp=stamp(a['path']),sha256=a['sha256'])
 e=D45/'PERSONAL_E3.npz';need(e.stat().st_size==23492142,'Exact E3 bytes')
 payload[str(e)]=dict(stamp=stamp(e),sha256='11270baa7947474bfa2db4720649ee1daa986e745b026c4d2f5136ff4ca67343')
 write(OUT/'FROZEN.json',dict(passed=True,pins=pins,payload=payload,pure=pure(),rules=RULES,pairs=PAIRS,score_atol=1e-12,moment_atol=5e-8,moment_rtol=2e-12,NN=0,optimizer=0,original_EEG_and_target_reads=0))
 print(json.dumps({'passed':True,'source_sha256':sha(__file__),'frozen_sha256':sha(OUT/'FROZEN.json')}))
def run():
 import numpy as np
 start=time.monotonic();cpu=time.process_time();f=read(OUT/'FROZEN.json')
 for p,h in f['pins'].items():need(sha(p)==h,'Result-before audit/source pin '+p)
 for p,x in f['payload'].items():need(stamp(p)==x['stamp'],'Frozen input stamp '+p)
 completed=read(ROOT/'COMPLETED.json');exit0=read(ROOT/'EXIT.json')
 need(completed['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json'),'Original completed protocol binding')
 start_receipt=read(ROOT/'STARTED.json')
 for k in ['PID','UID','startticks']:need(exit0[k]==start_receipt[k],'Same true worker exit '+k)
 need(completed['passed'] and exit0['exit_code']==0 and exit0['true_Popen_wait'],'Original complete and true exit')
 p39=read(D39/'PROTOCOL_V01.json');p45=read(D45/'PROTOCOL_V01.json');full=p39['supports']['FULL']
 need([a['subject'] for a in full]==p45['subjects'],'Same original49 order')
 old={(a['rule'],a['record'],int(a['start'])):a for a in rows(D39/'BLOCKS.csv') if a['support']=='FULL' and a['rule'] in ['T3','W3','C6']}
 for b in read(D45/'PERSONAL_E3_METRICS.json')['blocks']:old['E3',b['record'],b['start']]=b
 need(len(old)==3008,'Original four full control block identities')
 allblocks=[];moments=[];bridge_rows=[];bridge_count=0;payload_files=0
 with np.load(D45/'PERSONAL_E3.npz',allow_pickle=False) as ens:
  need(set(ens.files)=={f'p{i:03}' for i in range(49)},'Exact E3 record keys')
  for i,row in enumerate(full):
   a=np.load(row['waves']['path'],mmap_mode='r',allow_pickle=False);valid=np.load(row['valid']['path'],mmap_mode='r',allow_pickle=False);e=ens[f'p{i:03}'];payload_files+=2
   need(a.dtype==e.dtype==np.float64 and a.shape==(row['n'],7) and e.shape==(row['n'],) and valid.dtype==np.bool_ and valid.shape==(row['n'],),'Exact physical schema')
   need(np.isfinite(a).all() and np.isfinite(e).all(),'Full finite caches')
   for block in row['blocks']:
    lo,hi=block['start'],block['stop'];m=valid[lo:hi];need(int(m.sum())==block['samples'],'Original positive mask support')
    data=a[lo:hi][m];ee=e[lo:hi][m];target=data[:,6];waves=family_waves(data,ee)
    base=dict(subject=row['subject'],record=row['record'],group=row['group'],start=lo,stop=hi,samples=block['samples'])
    for rule in RULES:
     s=score(waves[rule],target);allblocks.append(dict(rule=rule,**base,**s))
     if rule in RULES[:4]:
      ref=old[rule,row['record'],lo];close(s['r'],ref['r']);close(s['MSE'],ref['MSE']);need(ref['subject']==row['subject'] and int(ref['samples'])==block['samples'],'Original reference identity');bridge_count+=1
      bridge_rows.append(dict(rule=rule,subject=row['subject'],record=row['record'],start=lo,r_difference=abs(s['r']-float(ref['r'])),MSE_difference=abs(s['MSE']-float(ref['MSE']))))
    z=[ee,waves['T3'],waves['W3'],target];labels=['e','t','w','y'];moment=dict(base,count=block['samples'])
    for j,label in enumerate(labels):moment['sum_'+label]=float(np.sum(z[j],dtype=np.float64))
    for j,x in enumerate(labels):
     for k in range(j,4):moment['cross_'+x+'_'+labels[k]]=float(np.sum(z[j]*z[k],dtype=np.float64))
    moments.append(moment)
 need(bridge_count==3008 and len(allblocks)==5264 and len(moments)==752 and payload_files==98,'Exact complete budget')
 people=[];groups=[];rules=[];idx={};grp={}
 for rule in RULES:
  selected=[a for a in allblocks if a['rule']==rule];pr,macro=aggregate(selected);idx[rule]={a['subject']:a for a in pr}
  rules.append(dict(rule=rule,**macro));people.extend(dict(rule=rule,**a) for a in pr)
  for group in sorted({r['group'] for r in full}):
   _,gm=aggregate([a for a in selected if a['group']==group]);groups.append(dict(rule=rule,group=group,**gm));grp[rule,group]=gm
 pp=[];ps=[];gp=[]
 for left,right in PAIRS:
  dr=[];dm=[]
  for subject in p45['subjects']:
   x=idx[left][subject]['r']-idx[right][subject]['r'];y=idx[left][subject]['MSE']-idx[right][subject]['MSE'];dr.append(x);dm.append(y)
   pp.append(dict(left=left,right=right,subject=subject,delta_r=x,delta_MSE=y))
  ps.append(dict(left=left,right=right,people=49,delta_r=average(dr),delta_MSE=average(dm),positive_r=sum(x>0 for x in dr),negative_r=sum(x<0 for x in dr),zero_r=sum(x==0 for x in dr),lower_MSE=sum(x<0 for x in dm),higher_MSE=sum(x>0 for x in dm),equal_MSE=sum(x==0 for x in dm)))
  for group in sorted({r['group'] for r in full}):
   a=grp[left,group];b=grp[right,group];gp.append(dict(left=left,right=right,group=group,people=a['people'],delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']))
 outputs=[('BLOCKS.csv',allblocks,['rule','record','start']),('PEOPLE.csv',people,['rule','subject']),('RULES.csv',rules,['rule']),('STORIES.csv',groups,['rule','group']),('PAIR_PEOPLE.csv',pp,['left','right','subject']),('PAIR_SUMMARY.csv',ps,['left','right']),('PAIR_STORIES.csv',gp,['left','right','group']),('MOMENTS.csv',moments,['record','start']),('BRIDGE_CHECKS.csv',bridge_rows,['rule','record','start'])]
 seals=[compare_table(n,x,k) for n,x,k in outputs]
 bridge=read(ROOT/'BRIDGE.json');need(bridge['passed'] and bridge['blocks']==3008 and bridge['all_old_controls_passed_before_new_scores'],'Complete original bridge gate')
 need(bridge['maximum_r_difference']<=1e-12 and bridge['maximum_MSE_difference']<=1e-12 and bridge['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json'),'Fixed bridge tolerance and protocol')
 need(0<=bridge['elapsed_seconds']<=completed['wall_seconds'],'Bridge before completed performance')
 need(completed['containers_read']==99 and completed['input_container_bytes']==190802251 and completed['new_NN']==completed['new_fits']==completed['new_calibration']==completed['linear_solutions']==0,'No new model computations')
 need(not completed['weight_search'] and not completed['new_waveform_cache'] and completed['original_EEG_reads']==completed['original_target_file_reads']==completed['TRAIN_CAL_reads']==completed['test_external_reads']==0,'Exact input and no-fit boundary')
 for p,x in f['payload'].items():need(stamp(p)==x['stamp'],'Original inputs unchanged after audit')
 write(OUT/'COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),checks=CHECKS,max_score_difference=MAX_SCORE,max_moment_difference=MAX_MOMENT,old_controls=bridge_count,rules=rules,tables=seals,NN=0,optimizer_updates=0,calibrations=0,raw_EEG_and_target_array_reads=0,payload_files=99,new_waveform_files=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 print(json.dumps(read(OUT/'COMPLETED.json')))
def supervise():
 need(not (OUT/'PROCESS.json').exists(),'Only one audit')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')
 started=time.monotonic()
 with (OUT/'worker.log').open('x') as log:
  proc=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'run'],stdout=log,stderr=subprocess.STDOUT,env=env)
  ident=identity(proc.pid);write(OUT/'PROCESS.json',ident)
  try:code=proc.wait(timeout=300)
  except BaseException:
   proc.terminate();code=proc.wait(timeout=20);write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,exception=True,wall_seconds=time.monotonic()-started));raise
 write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-started))
 need(code==0,'Actual audit exit zero');print(json.dumps(read(OUT/'EXIT.json')))
if __name__=='__main__':
 action=argparse.ArgumentParser();action.add_argument('action',choices=['freeze','run','supervise']);args=action.parse_args()
 os.sched_setaffinity(0,[0,1,2,3])
 for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='4'
 os.environ['CUDA_VISIBLE_DEVICES']=''
 try:
  if args.action=='freeze':freeze()
  elif args.action=='supervise':supervise()
  else:
   write(OUT/'STARTED.json',dict(**identity(),CPUs=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES']));run()
 except BaseException as ex:
  if OUT.exists() and not (OUT/('FAILURE_'+args.action+'.json')).exists():write(OUT/('FAILURE_'+args.action+'.json'),dict(error=repr(ex),traceback=traceback.format_exc()))
  raise
