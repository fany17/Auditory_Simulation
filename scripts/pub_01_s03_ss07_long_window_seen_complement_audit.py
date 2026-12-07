"""D47 independent saved-waveform scores and exactly three first-prefix E batches.
No production loaders, inference, scorer or blend functions imported.
Only original frozen D44 model definition used for bounded NN spot checks.
"""
import argparse,csv,hashlib,json,math,os,resource,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_long_window_seen_complement_20261204'
OUT=ROOT/'coordinator_audit_v01'
D40=BASE/'s03_personal_c6_seen_transfer_20261203'
D44=BASE/'s03_long_window_joint_acoustics_20261203'
D45=BASE/'s03_personal_long_window_20261204'
PYTHON='/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
RULES=['T3','W3','E3','C6','ET6','EW6','ETW9']
PAIRS=[(a,b) for a in RULES[4:] for b in RULES[:4]]+[('ETW9','ET6'),('ETW9','EW6')]
SEEDS=[1024,2026,31415]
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
 physical=sum([(x*2+1)*2+3,(x*3-1)*1+.5,(x*4+.25)*.5-2])/3
 close(float(np.max(np.abs(physical-(3*x+.875)))),0.)
 return dict(passed=True,checks=CHECKS,new_NN=0,new_optimizer=0,real_array_reads=0)

def freeze():
 need(not (ROOT/'COMPLETED.json').exists() and not (ROOT/'STARTED.json').exists(),'Freeze before new results')
 OUT.mkdir()
 formal=read(ROOT/'PROTOCOL_V02.json');old=read(D40/'PROTOCOL_V01.json');p45=read(D45/'PROTOCOL_V01.json')
 need(sha(D40/'PROTOCOL_V01.json')=='38446980cf8bd25f53087671d1b2ddef4d0681050fe973cb79775c097b136a49','Original D40')
 need(sha(D45/'PROTOCOL_V01.json')=='606b72197c99d1b38b322948a5cc6dfd358d982ac154fc48de00f7bb2aaf4e0d','Original D45')
 pins={str(Path(__file__).resolve()):sha(__file__)}
 for p in [ROOT/'PROTOCOL_V02.json',D40/'PROTOCOL_V01.json',D40/'CACHE_MANIFEST.json',D40/'BLOCKS.csv',D45/'PROTOCOL_V01.json',D44/'input_v01/pub_01_s03_ss07_long_window_model.py']:
  pins[str(p)]=sha(p)
 # Only actual final source map is filled after concrete implementation review.
 for path,h in formal['sources'].items():need(sha(path)==h,'Actual producer dependency '+path);pins[path]=h
 payload={};weights={}
 for m in read(D40/'CACHE_MANIFEST.json')['records']:
  for field in ['waves','valid']:
   path=m[field+'_path'];payload[path]=dict(stamp=stamp(path),sha256=m[field+'_sha256'])
 for row in old['rows']:
  path=row['eeg_path'];need(stamp(path)==old['inputs'][path],'Original EEG stamp');payload[path]=dict(stamp=stamp(path))
  for seed in SEEDS:
   folder=D45/'fits'/f"{seed}_{row['subject']}";receipt=folder/'COMPLETED.json';selected=folder/'SELECTED.pt';done=read(receipt)
   pins[str(receipt)]=sha(receipt);need(done['seed']==seed and done['subject']==row['subject'],'Prior selected identity')
   weights[str(selected)]=dict(stamp=stamp(selected),sha256=done['selected_sha256'])
 for a in p45['norms']+[p45['inherit'][str(seed)]['affine'] for seed in SEEDS]:
  need(sha(a['path'])==a['sha256'],'Prior fixed normalization/scale');payload[a['path']]=dict(stamp=stamp(a['path']),sha256=a['sha256'])
 need(len(weights)==144 and len(old['rows'])==48,'Exact model and cohort counts')
 need(formal['rules']==RULES and [tuple(x) for x in formal['pairs']]==PAIRS,'Exactly fixed seven rules/fourteen pairs')
 need([x['record'] for x in formal['records']]==[x['record'] for x in old['rows']],'Original D40 order')
 need(set(formal['inputs'])=={x['eeg_path'] for x in old['rows']},'Only48 EEG inputs')
 actual={m['weight']['path']:m for m in formal['models']};need(set(actual)==set(weights),'Exact144 selected model set')
 for path,a in weights.items():
  m=actual[path];need(m['weight']['sha256']==a['sha256'] and m['weight']['stamp']==a['stamp'],'Actual once-hashed selected matches original D45')
  need(m['affine']==formal['affines'][str(m['seed'])] and m['affine']['sha256']==p45['inherit'][str(m['seed'])]['affine']['sha256'],'Same fixed original scale')
 for path,a in payload.items():
  if 'sha256' in a:
   need(formal['assets'][path]['sha256']==a['sha256'] and formal['assets'][path]['stamp']==a['stamp'],'Trusted old cache/norm identity')
 write(OUT/'FROZEN.json',dict(passed=True,pins=pins,payload=payload,weights=weights,pure=pure(),rules=RULES,pairs=PAIRS,score_atol=1e-12,NN_atol=1e-5,NN_rtol=1e-5,NN_subject='sub-002',NN_calls=3,NN_windows=24,raw_EEG_files=1,new_optimizer=0,new_calibration=0,CPU=4,RSS=4*1024**3,CUDA=4*1024**3,wall_cap=600,root_cap=64*1024**2))
 print(json.dumps(dict(passed=True,source_sha256=sha(__file__),frozen_sha256=sha(OUT/'FROZEN.json'))))

def limited_NN(row,e,frozen):
 import numpy as np
 import torch
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
 sys.path.insert(0,str(D44/'input_v01'))
 import pub_01_s03_ss07_long_window_model as model
 p=read(D45/'PROTOCOL_V01.json')
 with np.load(p['norms'][0]['path'],allow_pickle=False) as z:em=z['mean'].copy();es=z['std'].copy()
 with np.load(p['norms'][1]['path'],allow_pickle=False) as z:ym=float(z['mean'][0]);ys=float(z['std'][0]);need(int(z['count'])==24107520,'Original train-only union')
 need(em.shape==es.shape==(64,) and np.isfinite(em).all() and (es>0).all() and ys>0,'Original normalization')
 raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
 need(raw.shape[1]==64 and len(raw)>=row['common_samples']>=15360,'Original EEG coordinates')
 x=((np.asarray(raw[:15360],np.float32)-em)/es).astype(np.float32);need(np.isfinite(x).all(),'Finite exact-prefix input')
 batch=torch.from_numpy(np.stack([x[a:a+1920].T for a in range(0,15360,1920)])).cuda()
 predicted=np.zeros(15360,np.float64);identities=[]
 for seed in SEEDS:
  path=D45/'fits'/f"{seed}_{row['subject']}"/'SELECTED.pt';need(stamp(path)==frozen['weights'][str(path)]['stamp'],'Immutable selected before bounded NN')
  state=torch.load(path,map_location='cpu',weights_only=True);net=model.make('L_E',seed);net.load_state_dict(state,strict=True);net=net.cuda().eval()
  need(not any(m.training for m in net.modules()),'All modules in eval')
  with torch.no_grad():outputs=net(batch)
  answer=outputs['fused'][:,0].cpu().numpy().astype(np.float64).reshape(-1)*ys+ym
  a=p['inherit'][str(seed)]['affine']
  with np.load(a['path'],allow_pickle=False) as z:aa=float(z['a']);bb=float(z['b'])
  need(math.isfinite(aa) and aa>0 and math.isfinite(bb),'Original fixed positive affine')
  predicted+=(aa*answer+bb)/3
  identities.append(dict(seed=seed,weight=str(path),weight_sha256=frozen['weights'][str(path)]['sha256'],affine_sha256=a['sha256']))
  del outputs,net,state
 need(np.isfinite(predicted).all(),'Finite bounded physical ensemble')
 error=float(np.max(np.abs(predicted-e[:15360])));need(bool(np.all(np.abs(predicted-e[:15360])<=1e-5+1e-5*np.abs(e[:15360]))),'Frozen NN point tolerance')
 return dict(passed=True,calls=3,windows=24,subject=row['subject'],record=row['record'],start=0,stop=15360,maximum_absolute_error=error,identities=identities,raw_EEG_files=1,CUDA_peak=torch.cuda.max_memory_reserved())

def run():
 import numpy as np
 start=time.monotonic();cpu=time.process_time();f=read(OUT/'FROZEN.json')
 for p,h in f['pins'].items():need(sha(p)==h,'Frozen source '+p)
 for p,a in f['payload'].items():need(stamp(p)==a['stamp'],'Frozen input '+p)
 for p,a in f['weights'].items():need(stamp(p)==a['stamp'],'Previously SHA-verified selected '+p)
 done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json');started=read(ROOT/'STARTED.json')
 need(done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed'],'Real complete/true exit')
 for k in ['PID','UID','startticks']:need(ex[k]==started[k],'Actual same worker '+k)
 need(done['protocol_sha256']==sha(ROOT/'PROTOCOL_V02.json'),'Actual protocol binding')
 old=read(D40/'PROTOCOL_V01.json');records=old['rows'];man={r['record']:r for r in read(D40/'CACHE_MANIFEST.json')['records']}
 oldblocks={(r['rule'],r['record'],int(r['start'])):r for r in rows(D40/'BLOCKS.csv') if r['rule'] in ['T3','W3','C6']}
 need(len(oldblocks)==1788 and len(records)==48,'Original complete controls and cohort')
 allblocks=[];bridge=[];spot=None
 formal=read(ROOT/'PROTOCOL_V02.json');manifest=read(ROOT/'CACHE_MANIFEST.json')
 need(manifest['path']==str(ROOT/'E3.npz') and manifest['sha256']==sha(ROOT/'E3.npz')==done['E3']['sha256'],'New E3 actual byte identity')
 need(manifest['bytes']==(ROOT/'E3.npz').stat().st_size==done['E3']['bytes'] and manifest['payload_bytes']==19235256==done['E3']['payload_bytes'],'E3 file/payload bytes')
 need(manifest['protocol_sha256']==sha(ROOT/'PROTOCOL_V02.json') and manifest['dtype']=='float64' and len(manifest['records'])==48,'Manifest exact protocol/schema')
 for i,(r,m) in enumerate(zip(records,manifest['records'])):
  need(m['record']==r['record'] and m['subject']==r['subject'] and m['samples']==r['common_samples'] and m['key']==f'p{i:03}','Complete original E3 record mapping')
  need(m['eeg_path']==r['eeg_path'] and m['eeg_stamp']==f['payload'][r['eeg_path']]['stamp'],'Cache source input identity')
  expected=[a for a in formal['models'] if a['record']==r['record']]
  need(m['models']==expected and [a['seed'] for a in expected]==SEEDS and m['norms']==formal['norms'],'Cache all3 model/scale/norm bindings')
 with np.load(ROOT/'E3.npz',allow_pickle=False) as ens:
  need(set(ens.files)=={f'p{i:03}' for i in range(48)},'Complete E3 exact keys')
  for i,row in enumerate(records):
   n=row['common_samples'];m=man[row['record']]
   a=np.load(m['waves_path'],mmap_mode='r',allow_pickle=False);valid=np.load(m['valid_path'],mmap_mode='r',allow_pickle=False);e=ens[f'p{i:03}']
   need(a.dtype==e.dtype==np.float64 and a.shape==(n,7) and e.shape==(n,) and valid.dtype==np.bool_ and valid.shape==(n,),'Original physical schema')
   need(np.isfinite(a).all() and np.isfinite(e).all(),'Full cache finite')
   mask=np.zeros(n,bool);mask[1:((n-192)//96)*96+191]=True;need(np.array_equal(valid,mask),'Original positive Hann support, not new mixture')
   need(m['columns']==['T1024','T2026','T31415','W1024','W2026','W31415','target'] and m['record']==row['record'] and m['samples']==n,'Exact old column/record identity')
   for block in row['blocks']:
    lo,hi=block['start'],block['stop'];mask=valid[lo:hi];need(int(mask.sum())==block['samples'],'No deleted/scoring points')
    data=a[lo:hi][mask];ee=e[lo:hi][mask];target=data[:,6]
    for rule,pred in family_waves(data,ee).items():
     result=score(pred,target);base=dict(rule=rule,subject=row['subject'],record=row['record'],group=row['story'],start=lo,stop=hi,samples=block['samples'])
     allblocks.append(dict(**base,**result))
     if rule in ['T3','W3','C6']:
      ref=oldblocks[rule,row['record'],lo];close(result['r'],ref['r']);close(result['MSE'],ref['MSE'])
      bridge.append(dict(rule=rule,subject=row['subject'],record=row['record'],start=lo,r_difference=abs(result['r']-float(ref['r'])),MSE_difference=abs(result['MSE']-float(ref['MSE']))))
   if row['subject']=='sub-002':spot=limited_NN(row,e,f)
 need(len(allblocks)==4172 and len(bridge)==1788 and spot and spot['calls']==3,'Exact whole matrix and bounded NN')
 people=[];groups=[];rules=[];idx={};grp={}
 for rule in RULES:
  selected=[r for r in allblocks if r['rule']==rule];pp,macro=aggregate(selected);idx[rule]={r['subject']:r for r in pp}
  rules.append(dict(rule=rule,**macro));people.extend(dict(rule=rule,**r) for r in pp)
  for group in sorted({r['story'] for r in records}):
   _,gm=aggregate([r for r in selected if r['group']==group]);groups.append(dict(rule=rule,group=group,**gm));grp[rule,group]=gm
 pp=[];ps=[];gp=[]
 for left,right in PAIRS:
  dr=[];dm=[]
  for row in records:
   subject=row['subject'];x=idx[left][subject]['r']-idx[right][subject]['r'];y=idx[left][subject]['MSE']-idx[right][subject]['MSE'];dr.append(x);dm.append(y)
   pp.append(dict(left=left,right=right,subject=subject,delta_r=x,delta_MSE=y))
  ps.append(dict(left=left,right=right,people=48,delta_r=average(dr),delta_MSE=average(dm),positive_r=sum(x>0 for x in dr),negative_r=sum(x<0 for x in dr),zero_r=sum(x==0 for x in dr),lower_MSE=sum(x<0 for x in dm),higher_MSE=sum(x>0 for x in dm),equal_MSE=sum(x==0 for x in dm)))
  for group in sorted({r['story'] for r in records}):
   a=grp[left,group];b=grp[right,group];gp.append(dict(left=left,right=right,group=group,people=a['people'],delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']))
 tables=[('BLOCKS.csv',allblocks,['rule','record','start']),('PEOPLE.csv',people,['rule','subject']),('RULES.csv',rules,['rule']),('STORIES.csv',groups,['rule','group']),('PAIR_PEOPLE.csv',pp,['left','right','subject']),('PAIR_SUMMARY.csv',ps,['left','right']),('PAIR_STORIES.csv',gp,['left','right','group']),('BRIDGE_CHECKS.csv',bridge,['rule','record','start'])]
 outputs=[compare_table(*t) for t in tables]
 # Additional concrete manifest/counter checks are bound after final runtime review.
 for p,a in f['payload'].items():need(stamp(p)==a['stamp'],'Inputs unchanged after full scoring')
 need(time.monotonic()-start<600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<4*1024**3,'Audit own resource bound')
 costs=read(ROOT/'INFERENCE_COSTS.json');need(len(costs)==144,'Exactly144 E model records')
 expected_keys={(r['subject'],r['record'],seed) for r in records for seed in SEEDS};need({(a['subject'],a['record'],a['seed']) for a in costs}==expected_keys,'Exact E inference identities')
 for a in costs:
  r=next(x for x in records if x['record']==a['record']);windows=(r['common_samples']+1919)//1920
  need(a['windows']==windows and a['calls']==(windows+7)//8 and a['input_points']==windows*1920,'RecordB8 genuine-tail exact counts')
  prior=read(D45/'fits'/f"{a['seed']}_{a['subject']}"/'COMPLETED.json')
  need(a['weight_sha256']==prior['selected_sha256'] and a['selected_epoch']==prior['selected_epoch'],'Actually used old selected identity')
 for k,value in dict(calls=561,windows=3825,input_points=7344000).items():need(sum(a[k] for a in costs)==done[k]==value,'Whole inference ledger '+k)
 need(done['new_E_model_records']==144 and done['EEG_record_reads']==48 and done['old_cache_containers']==96,'Exact full input/model budget')
 for k in ['new_T_W_NN','new_fits','new_calibration','original_target_file_reads','TRAIN_CAL_VAL_reads','other21_seen_reads','heldout_external_reads']:need(done[k]==0,'No additional access/fit '+k)
 need(not done['weight_search'],'No new weights search')
 inputs=read(ROOT/'ACTUAL_INPUT_READS.json');need(inputs['records']==[r['record'] for r in records],'Full exact ordered unique real EEG reads')
 for k in ['separate_target_reads','TRAIN_CAL_VAL_reads','other21_seen_reads','heldout_external_reads']:need(inputs[k]==0,'Read allowlist '+k)
 br=read(ROOT/'BRIDGE.json');need(br['passed'] and br['blocks']==1788 and br['bridge_before_E_weights_or_forward'] and done['bridge_before_E_weights_or_forward'],'Full old control bridge before all new NN')
 need(br['maximum_r_difference']<=1e-12 and br['maximum_MSE_difference']<=1e-12 and br['protocol_sha256']==sha(ROOT/'PROTOCOL_V02.json'),'Original bridge tolerance and protocol')
 need(0<=br['elapsed_seconds']<=done['wall_seconds'],'Bridge elapsed order')
 for path,a in f['payload'].items():need(stamp(path)==a['stamp'],'Old inputs unchanged')
 for path,a in f['weights'].items():need(stamp(path)==a['stamp'],'Old checkpoints unchanged')
 need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*1024**3 and time.monotonic()-start<=600,'Independent audit resource cap')
 write(OUT/'COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),checks=CHECKS,max_score_difference=MAX_SCORE,rules=rules,tables=outputs,old_control_blocks=1788,NN=spot,new_optimizer=0,new_calibration=0,full_EEG_replay=False,production_functions_imported=False,original_target_files=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 print(json.dumps(read(OUT/'COMPLETED.json')))

def supervise():
 need(not (OUT/'PROCESS.json').exists(),'One audit only')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')
 start=time.monotonic()
 with (OUT/'worker.log').open('x') as log:
  proc=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'run'],stdout=log,stderr=subprocess.STDOUT,env=env);ident=identity(proc.pid);write(OUT/'PROCESS.json',ident)
  try:code=proc.wait(timeout=600)
  except BaseException:
   proc.terminate();code=proc.wait(timeout=20);write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,exception=True,wall_seconds=time.monotonic()-start));raise
 write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start));need(code==0,'True audit exit0');print(json.dumps(read(OUT/'EXIT.json')))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run','supervise']);args=parser.parse_args()
 os.sched_setaffinity(0,[0,1,2,3])
 for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='4'
 os.environ['CUDA_VISIBLE_DEVICES']=GPU if args.action in ['run','supervise'] else ''
 try:
  if args.action=='freeze':freeze()
  elif args.action=='supervise':supervise()
  else:write(OUT/'STARTED.json',dict(**identity(),CPUs=sorted(os.sched_getaffinity(0)),GPU=os.environ['CUDA_VISIBLE_DEVICES']));run()
 except BaseException as ex:
  if OUT.exists() and not (OUT/('FAILURE_'+args.action+'.json')).exists():write(OUT/('FAILURE_'+args.action+'.json'),dict(error=repr(ex),traceback=traceback.format_exc()))
  raise
