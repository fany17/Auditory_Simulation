"""D48 independent two-support scores and six bounded shared-E batches.
No production loaders, inference, scorer or blend functions imported.
Only original frozen D44 model definition used for bounded NN spot checks.
"""
import argparse,csv,hashlib,json,math,os,resource,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_shared_long_window_complement_20261204'
OUT=ROOT/'coordinator_audit_v01'
OLD={'EXTERNAL':BASE/'s03_shared_c6_external_20261203','HELDOUT':BASE/'s03_shared_c6_heldout_20261203'}
OLD_PROTOCOL_SHA={'EXTERNAL':'8ee7700fc24ef4781f024017b8189af1a804c59dac897f62063fd3aeda1cb035','HELDOUT':'1ce42d209ec375b54df652b4a8a3827a0d6d4ccdb646fd4fbde94f158971189f'}
EXPECTED={'EXTERNAL':dict(records=380,people=19,groups=20,blocks=988,points=3793445,windows=7524,calls=1140,input_points=14446080,payload=35308536,NN_windows=5), 'HELDOUT':dict(records=75,people=13,groups=9,blocks=1172,points=4500405,windows=7386,calls=972,input_points=14181120,payload=37042856,NN_windows=8)}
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


def limited_NN(support,row,e,frozen):
 import numpy as np
 import torch
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
 sys.path.insert(0,str(D44/'input_v01'))
 import pub_01_s03_ss07_long_window_model as model
 old=read(D45/'PROTOCOL_V01.json');stop=EXPECTED[support]['NN_windows']*1920
 with np.load(old['norms'][0]['path'],allow_pickle=False) as z:em=z['mean'].copy();es=z['std'].copy()
 with np.load(old['norms'][1]['path'],allow_pickle=False) as z:ym=float(z['mean'][0]);ys=float(z['std'][0]);need(int(z['count'])==24107520,'Original target TRAIN union')
 need(em.shape==es.shape==(64,) and np.isfinite(em).all() and np.isfinite(es).all() and (es>0).all() and ys>0,'Original TRAIN norms')
 raw=np.load(row['EEG_path'],mmap_mode='r',allow_pickle=False)
 if support=='EXTERNAL':need(raw.dtype==np.float32 and raw.shape==(64,row['length']),'External original processed64xN FP32, no additional gain')
 else:need(raw.ndim==2 and 64 in raw.shape,'Heldout original channel geometry')
 raw=raw.T if raw.shape[0]==64 else raw
 need(raw.shape[1]==64 and len(raw)>=row['length']>=stop,'Actual input prefix coordinates')
 x=((np.asarray(raw[:stop],np.float32)-em)/es).astype(np.float32);need(np.isfinite(x).all(),'Finite original normalized prefix')
 batch=torch.from_numpy(np.stack([x[a:a+1920].T for a in range(0,stop,1920)])).cuda()
 pred=np.zeros(stop,np.float64);ids=[]
 for seed in SEEDS:
  inherited=old['inherit'][str(seed)];a=inherited['initial'];need(stamp(a['path'])==frozen['payload'][a['path']]['stamp'],'Shared selected unchanged')
  state=torch.load(a['path'],map_location='cpu',weights_only=True);net=model.make('L_E',seed);net.load_state_dict(state,strict=True);net.cuda().eval()
  need(not any(m.training for m in net.modules()),'All eval, no update')
  with torch.no_grad():v=net(batch)['fused'][:,0].cpu().numpy().astype(np.float64).reshape(-1)*ys+ym
  with np.load(inherited['affine']['path'],allow_pickle=False) as z:aa=float(z['a']);bb=float(z['b'])
  need(np.isfinite([aa,bb]).all() and aa>0,'Old positive TRAIN-only affine')
  pred+=(aa*v+bb)/3
  ids.append(dict(seed=seed,weight=a['path'],weight_sha256=a['sha256'],affine_sha256=inherited['affine']['sha256']))
  del net,state,v
 need(np.isfinite(pred).all() and bool(np.all(np.abs(pred-e[:stop])<=1e-5+1e-5*np.abs(e[:stop]))),'Frozen NN tolerance')
 return dict(support=support,record=row['record'],subject=row['subject'],calls=3,windows=3*EXPECTED[support]['NN_windows'],start=0,stop=stop,max_abs=float(np.max(np.abs(pred-e[:stop]))),identities=ids,raw_EEG_files=1,CUDA_peak=torch.cuda.max_memory_reserved())

def summarize_independently(support,blocks):
 subjects=sorted({r['subject'] for r in blocks});groups=sorted({r['group'] for r in blocks});p=[];m=[];g=[];pi={};gi={}
 for rule in RULES:
  b=[x for x in blocks if x['rule']==rule];people,macro=aggregate(b)
  p.extend(dict(support=support,rule=rule,**a) for a in people);m.append(dict(support=support,rule=rule,**macro));pi[rule]={a['subject']:a for a in people}
  for group in groups:
   _,a=aggregate([x for x in b if x['group']==group]);g.append(dict(support=support,rule=rule,group=group,**a));gi[rule,group]=a
 pp=[];pm=[];pg=[]
 for left,right in PAIRS:
  dr=[];dm=[]
  for subject in subjects:
   a=pi[left][subject];b=pi[right][subject];x=a['r']-b['r'];y=a['MSE']-b['MSE'];dr.append(x);dm.append(y)
   pp.append(dict(support=support,left=left,right=right,subject=subject,delta_r=x,delta_MSE=y))
  pm.append(dict(support=support,left=left,right=right,people=len(subjects),delta_r=average(dr),delta_MSE=average(dm),positive_r=sum(x>0 for x in dr),negative_r=sum(x<0 for x in dr),zero_r=sum(x==0 for x in dr),lower_MSE=sum(x<0 for x in dm),higher_MSE=sum(x>0 for x in dm),equal_MSE=sum(x==0 for x in dm)))
  for group in groups:
   a=gi[left,group];b=gi[right,group];need(a['people']==b['people'],'Same group participant support')
   pg.append(dict(support=support,left=left,right=right,group=group,people=a['people'],delta_r=a['r']-b['r'],delta_MSE=a['MSE']-b['MSE']))
 return {'PEOPLE.csv':p,'RULES.csv':m,'STORIES.csv':g,'PAIR_PEOPLE.csv':pp,'PAIR_SUMMARY.csv':pm,'PAIR_STORIES.csv':pg}

def check_mapped_scores(support,ensemble_path,cache_rows,frozen):
 import numpy as np
 oldroot=OLD[support];protocol=read(oldroot/'PROTOCOL_V02.json');old_rows=protocol['rows'];n_expected=EXPECTED[support]
 oldman=read(oldroot/'CACHE_MANIFEST.json');old_by_record={r['record']:r for r in oldman['records']}
 oldblocks={(r['rule'],r['record'],int(r['start'])):r for r in rows(oldroot/'BLOCKS.csv') if r['rule'] in ['T3','W3','C6']}
 need(len(oldblocks)==3*n_expected['blocks'] and len(old_rows)==n_expected['records'],'Original full control support')
 need(len(cache_rows)==len(old_rows),'All E3 records')
 blocks=[];bridge=[];spot=None;scored_points=0
 with np.load(ensemble_path,allow_pickle=False) as ens:
  need(set(ens.files)=={f'p{i:03}' for i in range(len(old_rows))},'Exact stable NPZ keys')
  for i,(row,m) in enumerate(zip(old_rows,cache_rows)):
   n=row['length'];old=old_by_record[row['record']];group=row['run']
   need(m['key']==f'p{i:03}' and m['record']==row['record'] and m['subject']==row['subject'] and m['samples']==n,'Original row E3 mapping')
   a=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False);v=np.load(old['valid_path'],mmap_mode='r',allow_pickle=False);e=ens[f'p{i:03}']
   need(a.dtype==e.dtype==np.float64 and a.shape==(n,7) and e.shape==(n,) and v.dtype==np.bool_ and v.shape==(n,),'Exact physical schema')
   need(np.isfinite(a).all() and np.isfinite(e).all(),'Finite entire cached arrays')
   mask=np.zeros(n,bool);mask[1:((n-192)//96)*96+191]=True;need(np.array_equal(mask,v),'Original positive Hann support')
   need(old['columns']==['T1024','T2026','T31415','W1024','W2026','W31415','target'],'Explicit physical column order')
   for block in row['blocks']:
    need(block['eligible'],'Original eligible block list')
    lo=block['start'];hi=block['stop'];valid=v[lo:hi];count=int(valid.sum());need(count==block['covered'],'Original scoring mask count')
    data=a[lo:hi][valid];ee=e[lo:hi][valid];scored_points+=count
    for rule,pred in family_waves(data,ee).items():
     q=score(pred,data[:,6]);base=dict(support=support,rule=rule,subject=row['subject'],record=row['record'],group=group,start=lo,stop=hi,samples=count)
     blocks.append(dict(**base,**q))
     if rule in ['T3','W3','C6']:
      ref=oldblocks[rule,row['record'],lo];close(q['r'],ref['r']);close(q['MSE'],ref['MSE'])
      bridge.append(dict(support=support,rule=rule,subject=row['subject'],record=row['record'],start=lo,r_difference=abs(q['r']-float(ref['r'])),MSE_difference=abs(q['MSE']-float(ref['MSE']))))
   if i==0:spot=limited_NN(support,row,e,frozen)
 need(len(blocks)==n_expected['blocks']*7 and scored_points==n_expected['points'],'Complete old fixed support')
 tables=summarize_independently(support,blocks);tables.update({'BLOCKS.csv':blocks,'BRIDGE_CHECKS.csv':bridge})
 return tables,spot


def freeze():
 need(not (ROOT/'STARTED.json').exists() and not (ROOT/'COMPLETED.json').exists(),'Audit frozen before new results')
 need(sha(D45/'PROTOCOL_V01.json')=='606b72197c99d1b38b322948a5cc6dfd358d982ac154fc48de00f7bb2aaf4e0d','Original shared E provenance')
 formal=read(ROOT/'PROTOCOL_V01.json');pins={str(Path(__file__).resolve()):sha(__file__)};payload={}
 for path in [ROOT/'PROTOCOL_V01.json',D45/'PROTOCOL_V01.json',D44/'input_v01/pub_01_s03_ss07_long_window_model.py']:
  pins[str(path)]=sha(path)
 for path,h in formal['sources'].items():need(sha(path)==h,'Actual production source');pins[path]=h
 for support,oldroot in OLD.items():
  pp=oldroot/'PROTOCOL_V02.json';need(sha(pp)==OLD_PROTOCOL_SHA[support],'Original source protocol')
  for path in [pp,oldroot/'CACHE_MANIFEST.json',oldroot/'BLOCKS.csv',oldroot/'COMPLETED.json',oldroot/'EXIT.json']:
   pins[str(path)]=sha(path)
  protocol=read(pp);manifest=read(oldroot/'CACHE_MANIFEST.json');need(len(protocol['rows'])==len(manifest['records'])==EXPECTED[support]['records'],'Original record count')
  for r,m in zip(protocol['rows'],manifest['records']):
   need(r['record']==m['record'] and r['subject']==m['subject'] and r['length']==m['samples'],'Prior exact cache mapping')
   for field in ['waves','valid']:
    path=m[field+'_path'];payload[path]=dict(stamp=stamp(path),sha256=m[field+'_sha256'])
   path=r['EEG_path'];need(stamp(path)==m['input_stamps']['EEG_path'],'Original processed EEG unchanged')
   payload[path]=dict(stamp=stamp(path))
 inherited=read(D45/'PROTOCOL_V01.json')
 for a in inherited['norms']+[inherited['inherit'][str(seed)][key] for seed in SEEDS for key in ['initial','affine']]:
  need(stamp(a['path'])==a['stamp'],'Original shared checkpoint/normalization unchanged')
  payload[a['path']]=dict(stamp=a['stamp'],sha256=a['sha256'])
 need(len(payload)==1373,'910 caches +455 EEG +8 shared assets')
 check_actual_protocol(formal,payload)
 pure_result=pure()
 # Unequal record counts: blocks first averaged within person, then equal people.
 _,x=aggregate([dict(subject='a',r=.1,MSE=1.),dict(subject='a',r=.3,MSE=3.),dict(subject='a',r=.8,MSE=8.),dict(subject='b',r=.9,MSE=9.)])
 close(x['r'],.65);close(x['MSE'],6.5)
 OUT.mkdir()
 write(OUT/'FROZEN.json',dict(passed=True,pins=pins,payload=payload,pure=pure_result,source_sha256=sha(__file__),score_atol=1e-12,NN_atol=1e-5,NN_rtol=1e-5,expected=EXPECTED,NN_first_rows=True,NN_calls=6,NN_windows=39,raw_EEG_files=2,original_target_files=0,new_optimizer=0,new_calibration=0,production_functions_imported=False,CPU=4,RSS=4*1024**3,CUDA=4*1024**3,wall_cap=600,root_cap=64*1024**2))
 print(json.dumps(dict(passed=True,source_sha256=sha(__file__),frozen_sha256=sha(OUT/'FROZEN.json'))))

def supervise():
 need(not (OUT/'PROCESS.json').exists(),'Only one complete audit')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')
 start=time.monotonic()
 with (OUT/'worker.log').open('x') as log:
  proc=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'run'],stdout=log,stderr=subprocess.STDOUT,env=env);ident=identity(proc.pid);write(OUT/'PROCESS.json',ident)
  try:code=proc.wait(timeout=600)
  except BaseException:
   proc.terminate();code=proc.wait(timeout=20);write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,exception=True,wall_seconds=time.monotonic()-start));raise
 write(OUT/'EXIT.json',dict(**ident,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start));need(code==0,'Actual audit exit0');print(json.dumps(read(OUT/'EXIT.json')))


def check_actual_protocol(formal,payload):
 oldE=read(D45/'PROTOCOL_V01.json')
 need(formal['model_parameters']==628131 and formal['new_T_W_NN']==formal['new_fits']==formal['new_calibration']==0 and not formal['weight_search'],'Frozen model and no fitting')
 need(formal['rules']==RULES and [tuple(x) for x in formal['pairs']]==PAIRS,'Fixed seven/fourteen')
 need(list(formal['supports'])==['EXTERNAL','HELDOUT'],'Both predeclared supports and order')
 need(formal['score_absolute_tolerance']==1e-12 and formal['old_bridge_rows']==6480 and formal['bridge_must_precede_all_E_weights_and_EEG'],'All controls before E')
 assets={p:v for p,v in payload.items() if 'sha256' in v};inputs={p:v['stamp'] for p,v in payload.items() if 'sha256' not in v}
 need(set(formal['assets'])==set(assets) and formal['inputs']==inputs,'Only918 assets/455 processed EEG')
 for path,a in assets.items():
  need(formal['assets'][path]['path']==path and formal['assets'][path]['sha256']==a['sha256'] and formal['assets'][path]['stamp']==a['stamp'],'Actual once-SHA checked asset matches original')
 need(len(formal['norms'])==2,'Only original norms')
 for a,b in zip(formal['norms'],oldE['norms']):need(a['path']==b['path'] and a['sha256']==b['sha256'],'Original TRAIN norm')
 need([m['seed'] for m in formal['models']]==SEEDS,'Three shared checkpoints only')
 for m in formal['models']:
  b=oldE['inherit'][str(m['seed'])]
  for k,oldkey in [('weight','initial'),('affine','affine')]:need(m[k]['path']==b[oldkey]['path'] and m[k]['sha256']==b[oldkey]['sha256'],'Original shared E/affine')
  need(m['selected_epoch']==b['original_epoch'],'Original shared selected epoch')
 for support,sp in formal['supports'].items():
  old=read(OLD[support]/'PROTOCOL_V02.json');need(sp['old_protocol_sha256']==OLD_PROTOCOL_SHA[support] and len(sp['records'])==EXPECTED[support]['records'],'Exact old support')
  for a,b in zip(sp['records'],old['rows']):
   need(a['record']==b['record'] and a['subject']==b['subject'] and a['n']==b['length'] and a['group']==b['run'] and a['eeg_path']==b['EEG_path'],'Exact record/subject/group/common EEG')
   need([(v['start'],v['stop'],v['samples']) for v in a['blocks']]==[(v['start'],v['stop'],v['covered']) for v in b['blocks'] if v['eligible']],'Original fixed eligible blocks')
  for key in ['records','people','groups','blocks','points','windows','calls','input_points']:need(sp['geometry'][key]==EXPECTED[support][key],'Fixed exact geometry '+support+':'+key)
  need(sp['geometry']['E3_payload_bytes']==EXPECTED[support]['payload'],'Exact payload')
 need(formal['E_budget']==dict(model_records=1365,windows=14910,calls=2112,input_points=28627200,tail_inputs=1365,payload_bytes=72351392),'Exact total E inference budget')

def run():
 start=time.monotonic();cpu=time.process_time();f=read(OUT/'FROZEN.json')
 for path,h in f['pins'].items():need(sha(path)==h,'Frozen source/small evidence')
 for path,a in f['payload'].items():need(stamp(path)==a['stamp'],'Trusted old input/weight unchanged')
 formal=read(ROOT/'PROTOCOL_V01.json');check_actual_protocol(formal,f['payload'])
 done=read(ROOT/'COMPLETED.json');ex=read(ROOT/'EXIT.json');st=read(ROOT/'STARTED.json')
 need(done['passed'] and ex['exit_code']==0 and ex['true_Popen_wait'] and read(ROOT/'SUPERVISOR_EXIT.json')['passed'],'True complete and Popen exit0')
 for k in ['PID','UID','startticks']:need(ex[k]==st[k],'Same actual worker '+k)
 need(done['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json') and st['support_order']==list(OLD),'Original protocol and order')
 man=read(ROOT/'CACHE_MANIFEST.json');need(man['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json') and man['models']==formal['models'] and man['norms']==formal['norms'],'Cache common model/normalization/scale binding')
 need(set(man['supports'])==set(OLD),'Exactly both E3 caches')
 all_tables={};spots=[]
 for support in OLD:
  mm=man['supports'][support];path=ROOT/(support+'_E3.npz')
  need(mm['path']==str(path) and mm['sha256']==sha(path)==done['E3'][support]['sha256'],'E3 saved exact bytes')
  need(mm['bytes']==path.stat().st_size==done['E3'][support]['bytes'] and mm['payload_bytes']==EXPECTED[support]['payload']==done['E3'][support]['payload_bytes'],'E3 byte budget')
  need(mm['source_old_protocol_sha256']==OLD_PROTOCOL_SHA[support] and mm['dtype']=='float64','Old support and FP64 schema')
  old=read(OLD[support]/'PROTOCOL_V02.json')
  for i,(m,row) in enumerate(zip(mm['records'],old['rows'])):
   need(m['index']==i and m['group']==row['run'] and m['EEG_path']==row['EEG_path'] and m['EEG_stamp']==f['payload'][row['EEG_path']]['stamp'],'Saved exact input/group identity')
  tables,spot=check_mapped_scores(support,path,mm['records'],f);spots.append(spot)
  for name,v in tables.items():all_tables.setdefault(name,[]).extend(v)
 keys={'BLOCKS.csv':['support','rule','record','start'],'PEOPLE.csv':['support','rule','subject'],'RULES.csv':['support','rule'],'STORIES.csv':['support','rule','group'],'PAIR_PEOPLE.csv':['support','left','right','subject'],'PAIR_SUMMARY.csv':['support','left','right'],'PAIR_STORIES.csv':['support','left','right','group'],'BRIDGE_CHECKS.csv':['support','rule','record','start']}
 output=[compare_table(n,v,keys[n]) for n,v in all_tables.items()]
 for name,value in formal['expected_rows'].items():need(len(all_tables[name])==value,'All original table rows '+name)
 costs=read(ROOT/'INFERENCE_COSTS.json');need(len(costs)==1365,'Exactly1365 model records')
 expected=set();points={}
 for support in OLD:
  old=read(OLD[support]/'PROTOCOL_V02.json')
  for r in old['rows']:
   points[support,r['record']]=r
   for seed in SEEDS:expected.add((support,r['subject'],r['record'],seed))
 actual=[(a['support'],a['subject'],a['record'],a['seed']) for a in costs];need(len(set(actual))==len(actual) and set(actual)==expected,'Unique complete E ledger')
 for a in costs:
  r=points[a['support'],a['record']];n=r['length'];w=(n+1919)//1920
  need(a['calls']==(w+7)//8 and a['windows']==w and a['input_points']==w*1920 and a['tail_inputs']==int(n%1920!=0),'Exact nativeB8/true-tail budget')
 for support in OLD:
  vv=[a for a in costs if a['support']==support]
  for k in ['windows','calls','input_points']:need(sum(a[k] for a in vv)==EXPECTED[support][k],'Support ledger '+support+':'+k)
 need(done['E_budget']==formal['E_budget'],'Actual full ledger equals frozen')
 for k in ['windows','calls','input_points','tail_inputs']:need(sum(a[k] for a in costs)==done['E_budget'][k],'Actual full inference '+k)
 reads=read(ROOT/'ACTUAL_INPUT_READS.json');ordered=[dict(support=s,record=r['record'],EEG_path=r['EEG_path']) for s in OLD for r in read(OLD[s]/'PROTOCOL_V02.json')['rows']]
 need(reads['records']==ordered and reads['EEG_record_reads']==done['EEG_record_reads']==455 and reads['old_cache_containers']==910,'Actual exact unique original input allowlist')
 for k in ['original_target_reads','TRAIN_CAL_VAL_seen_reads','new_T_W_NN']:need(reads[k]==done[k]==0,'No additional input/NN '+k)
 for k in ['new_fits','new_calibration']:need(done[k]==0,'No new optimizer/scale')
 need(not done['weight_search'] and not done['supports_pooled'] and done['new_shared_E_weights_loaded']==3,'No selection/pooling or personal weights')
 br=read(ROOT/'BRIDGE.json');need(br['passed'] and br['blocks']==6480 and br['all_supports_before_E_weights_or_EEG'] and done['all6480_bridges_before_any_E'],'Both complete bridges before E loading')
 need(br['maximum_r_difference']<=1e-12 and br['maximum_MSE_difference']<=1e-12 and br['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json'),'Unchanged bridge gate')
 need(0<=br['elapsed_seconds']<=done['wall_seconds'],'Bridge ordering elapsed')
 need(sum(x['calls'] for x in spots)==6 and sum(x['windows'] for x in spots)==39,'Only six predefined batches39windows')
 for path,a in f['payload'].items():need(stamp(path)==a['stamp'],'No input/weight mutation')
 need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*1024**3 and time.monotonic()-start<=600,'Bounded independent audit')
 write(OUT/'COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),checks=CHECKS,max_score_difference=MAX_SCORE,tables=output,rules=all_tables['RULES.csv'],NN=spots,new_optimizer=0,new_calibration=0,full_EEG_replay=False,production_functions_imported=False,original_target_files=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 print(json.dumps(read(OUT/'COMPLETED.json')))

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
