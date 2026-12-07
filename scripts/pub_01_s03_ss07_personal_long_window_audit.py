"""D45 independent saved-state/score audit and six prespecified neural spots.

Run only on server2203. No producer scoring, training, model selection or scale fit.
The unchanged D44 neural model is reused solely for the bounded neural spots.
"""
import argparse,csv,hashlib,json,math,os,resource,subprocess,sys,time,traceback
from pathlib import Path

BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
ROOT=BASE/'s03_personal_long_window_20261204'
OUT=ROOT/'coordinator_audit_v01'
D44=BASE/'s03_long_window_joint_acoustics_20261203'
PYTHON='/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'
GPU='GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9'
CHECKS=0;MAX={'score':0.,'NN':0.}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def need(ok,label):
    global CHECKS
    CHECKS+=1
    if not ok:raise RuntimeError(label)
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def identity(pid=None):
    p=Path('/proc')/str(os.getpid() if pid is None else pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(PID=int(p.name),UID=p.stat().st_uid,startticks=int(s[19]))
def close(a,b,kind='score',absolute=None):
    import numpy as np
    x=np.asarray(a);y=np.asarray(b);need(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),'Finite matching '+kind)
    error=float(np.max(np.abs(x-y))) if x.size else 0.;MAX[kind]=max(MAX[kind],error)
    atol=absolute if absolute is not None else (1e-5 if kind=='NN' else 1e-10)
    rtol=0 if absolute is not None else (1e-5 if kind=='NN' else 1e-10)
    need(bool(np.all(np.abs(x-y)<=atol+rtol*np.abs(y))),'Original frozen tolerance '+kind)
def scores(pred,target):
    import numpy as np
    need(pred.shape==target.shape and pred.ndim==1 and len(pred)>0,'Exact physical interval')
    need(np.isfinite(pred).all() and np.isfinite(target).all(),'Finite physical interval')
    a=pred-pred.mean();b=target-target.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    need(np.isfinite(den),'Finite denominator')
    return dict(r=float(np.sum(a*b)/den) if den>0 else 0.,MSE=float(np.sum((pred-target)**2)/len(pred)))
def aggregate(blocks):
    people=[]
    for s in sorted({b['subject'] for b in blocks}):
        rows=[b for b in blocks if b['subject']==s]
        people.append(dict(subject=s,blocks=len(rows),**{k:math.fsum(b[k] for b in rows)/len(rows) for k in ['r','MSE']}))
    return dict(people=people,**{k:math.fsum(b[k] for b in people)/len(people) for k in ['r','MSE']})
def blocks_for(row,wave,target,masks,head):
    out=[];n=row['common_samples'];end=((n-192)//96)*96+191
    for mask in masks:
        if not mask['eligible']:continue
        a=max(1,mask['start']);b=min(end,mask['start']+3840)
        need(b-a==mask['samples'] and b<=n,'Original Hann support without changes')
        out.append(dict(record=row['record'],subject=row['subject'],story=row['story'],head=head,start=mask['start'],samples=b-a,**scores(wave[a:b],target[a:b])))
    return out
def compare_metric(actual,expected):
    lookup={b['start']:b for b in expected['blocks']}
    need(len(lookup)==len(actual),'Complete person block support')
    for b in actual:
        old=lookup[b['start']];need(old['record']==b['record'] and old['subject']==b['subject'],'Record/person identity')
        close([b['r'],b['MSE']],[old['r'],old['MSE']])
    agg=aggregate(actual);close([agg['r'],agg['MSE']],[expected['r'],expected['MSE']])
    need(len(expected['people'])==len(agg['people']),'Person support')
    for a,b in zip(agg['people'],expected['people']):
        need(a['subject']==b['subject'] and a['blocks']==b['blocks'],'Person macro identity');close([a['r'],a['MSE']],[b['r'],b['MSE']])
def tensors_equal(a,b):
    import torch
    need(set(a)==set(b),'All parameter names')
    for k in a:need(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and torch.equal(a[k],b[k]),'Exact saved tensor '+k)

def freeze():
    need(not (ROOT/'COMPLETED.json').exists(),'Freeze before D45 results')
    OUT.mkdir();p=read(ROOT/'PROTOCOL_V01.json')
    pins={str(Path(__file__)):sha(__file__),str(ROOT/'PROTOCOL_V01.json'):sha(ROOT/'PROTOCOL_V01.json')}
    pins.update(p['source_and_small_assets'])
    write(OUT/'FROZEN.json',dict(passed=True,pins=pins,NN_subject='sub-001',NN_seed=[1024,2026,31415],NN_states=['SELECTED','FINAL'],max_NN_calls=6,max_input_windows=48,
        score_tolerance=dict(atol=1e-10,rtol=1e-10),NN_tolerance=dict(atol=1e-5,rtol=1e-5),baseline_absolute=1e-12,new_optimizer=0,new_calibration=0,
        CPU=4,RSS=4*1024**3,CUDA=4*1024**3,wall_cap=600,root_cap=64*1024**2))
    print(json.dumps(dict(frozen_sha256=sha(OUT/'FROZEN.json'),source_sha256=sha(__file__))))

def run():
    begin=time.monotonic();cpu=time.process_time();os.sched_setaffinity(0,[0,1,2,3])
    write(OUT/'STARTED.json',dict(process=identity(),CPU=sorted(os.sched_getaffinity(0)),GPU=os.environ.get('CUDA_VISIBLE_DEVICES')))
    frozen=read(OUT/'FROZEN.json')
    for path,h in frozen['pins'].items():need(sha(path)==h,'Frozen audit/production binding '+path)
    need(read(ROOT/'EXIT.json')['exit_code']==0 and read(ROOT/'SUPERVISOR_EXIT.json')['all_true_Popen_wait'],'All true formal exits before audit')
    completed=read(ROOT/'COMPLETED.json');need(completed['passed'] and completed['fits']==147,'Full147 matrix')
    import numpy as np
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU,'Frozen GPU binding')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0,str(D44/'input_v01'))
    import pub_01_s03_ss07_long_window_model as network
    p=read(ROOT/'PROTOCOL_V01.json');inv=read(BASE/'s03_personal_transformer_control_20261118'/'INPUTS.json')
    need(p['subjects']==inv['subjects'] and p['seeds']==[1024,2026,31415],'Whole original49 and3seed matrix')
    vals={r['subject']:r for r in inv['phases']['val']};mask_path=next(k for k in p['source_and_small_assets'] if k.endswith('/block_eligibility/val.json'))
    masks=read(mask_path)['blocks'];all_blocks={};ensemble={s:np.zeros(vals[s]['common_samples'],np.float64) for s in p['subjects']}
    with np.load(p['norms'][0]['path'],allow_pickle=False) as z:em=z['mean'].copy();es=z['std'].copy()
    with np.load(p['norms'][1]['path'],allow_pickle=False) as z:ym=float(z['mean'][0]);ys=float(z['std'][0])
    totals=dict(updates=0,windows=0,target_points=0,epochs=0);nn_calls=0;nn_windows=0;minus1=0
    for seed in p['seeds']:
        inherited=p['inherit'][str(seed)];initial=torch.load(inherited['initial']['path'],map_location='cpu',weights_only=True)
        with np.load(inherited['affine']['path'],allow_pickle=False) as z:aa=float(z['a']);bb=float(z['b'])
        need(math.isfinite(aa) and aa>0 and math.isfinite(bb),'Original fixed positive affine')
        oldraw=read(inherited['selected_metrics_path']);oldfixed=read(inherited['calibrated_metrics_path'])
        for subject in p['subjects']:
            folder=ROOT/'fits'/f'{seed}_{subject}';row=vals[subject];n=row['common_samples'];supported=[b for b in masks if b['record']==row['record']]
            done=read(folder/'COMPLETED.json');exit=read(folder/'EXIT.json');started=read(folder/'STARTED.json')
            need(done['passed'] and done['process']==started['process'] and all(exit[k]==done['process'][k] for k in ['PID','UID','startticks']) and exit['exit_code']==0 and exit['true_Popen_wait'],'Actual fit identity and true exit')
            need(done['seed']==seed and done['subject']==subject and done['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json'),'Fit protocol/person identity')
            need(sha(folder/'CURRENT.pt')==done['CURRENT_sha256'],'CURRENT bytes')
            state=torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)
            history=state['history'];epochs=done['epochs'];grid=p['per_subject'][subject]
            own_windows=sum((r['common_samples']-1920)//960+1 for r in inv['personal_train'][subject])
            need(grid['windows']==own_windows and grid['updates']==(own_windows+7)//8,'Independent individual grid count')
            need(set(state['RNG'])=={'python','numpy','torch','CUDA'} and state['RNG']['torch'].dtype==torch.uint8 and state['RNG']['CUDA'].dtype==torch.uint8,'Saved CPU/CUDA/NumPy/Python RNG material')
            need(sum(v.numel() for v in state['model'].values())==628131,'All628131 parameters')
            need(len(history)==epochs and 5<=epochs<=21 and state['epoch']==state['last_completed_epoch']==epochs-1 and state['next_step']==grid['updates'],'Last actually executed epoch and cursor')
            best=done['initial_r'];chosen=-1;stale=0;lr=3e-5;sched_best=best;bad=0
            for epoch,h in enumerate(history):
                need(h==read(folder/f'EPOCH_{epoch:03}.json'),'Full original epoch receipt')
                need(h['epoch']==epoch and h['updates']==(epoch+1)*grid['updates'] and h['windows']==grid['windows'],'Exact personal epoch budget')
                perm=np.random.default_rng(np.random.SeedSequence([seed,45,int(subject[4:]),epoch])).permutation(grid['windows'])
                need(hashlib.sha256(perm.tobytes()).hexdigest()==h['permutation_sha256'],'Full prescribed permutation identity')
                close(h['lr_used'],lr,absolute=1e-15)
                if h['r']>best:best=h['r'];chosen=epoch;stale=0
                else:stale+=1
                need(h['best_epoch']==chosen and h['stale']==stale,'Earliest strict -1-aware selection')
                if h['r']>sched_best:sched_best=h['r'];bad=0
                else:bad+=1
                if bad>2:
                    candidate=max(lr*.5,1e-7)
                    if lr-candidate>1e-8:lr=candidate
                    bad=0
                close(h['lr_next'],lr,absolute=1e-15)
                need(epoch==epochs-1 or stale<5,'No epoch after patience exhausted')
            need(epochs==21 or stale==5,'Only declared cap or patience stopping')
            need(chosen==done['selected_epoch']==state['best_epoch'] and stale==done['stale']==state['stale'],'Final selected/control identity')
            close(state['best_score'],best,absolute=1e-12)
            expected_updates=epochs*grid['updates'];expected_windows=epochs*grid['windows']
            need(done['updates']==state['updates']==expected_updates and done['windows']==state['windows']==expected_windows and done['target_points']==expected_windows*1920,'Full actual training ledger')
            need(done['selected_updates']==(chosen+1)*grid['updates'],'Selected actual update count')
            need(state['scheduler']['last_epoch']==epochs+1 and state['scheduler']['num_bad_epochs']==bad,'Scheduler initialized by exactly one baseline step')
            close(state['scheduler']['best'],sched_best,absolute=1e-12);close(state['scheduler']['_last_lr'],[lr],absolute=1e-15)
            opt=state['optimizer'];params=[q for group in opt['param_groups'] for q in group['params']]
            need(set(params)==set(opt['state']),'All trainable optimizer states present')
            for k in params:
                item=opt['state'][k];need(int(item['step'].item())==expected_updates,'All parameter Adam counters')
                need(torch.isfinite(item['exp_avg']).all().item() and torch.isfinite(item['exp_avg_sq']).all().item(),'Finite saved Adam')
            for key in totals:totals[key]+=done[key]
            allowed={r['record'] for r in inv['personal_train'][subject]}|{row['record']}
            need(set(done['actual_records'])==allowed and done['personal_or_VAL_calibration_fits']==0 and done['baseline_NN']==0 and done['old_test_reads']==done['external_reads']==done['Mel_arrays_read']==0,'Exact allowed personal accesses/no extra fitting')
            need(done['validation']=={k:v*epochs for k,v in p['per_VAL'][subject].items() if k in ['records','calls','windows','input_points']},'No extra original VAL forwards')
            target=np.asarray(np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:n],np.float64)
            with np.load(inherited['cache']['path'],allow_pickle=False) as z:origin=np.asarray(z[inherited['record_keys'][row['record']]],np.float64)
            for label in ['MINUS1','SELECTED','FINAL']:
                expected=read(folder/(label+'_METRICS.json'))
                if label=='MINUS1':wave=origin
                else:
                    cache=read(folder/(label+'_CACHE.json'));weight=folder/(label+'.pt')
                    need(sha(weight)==cache['checkpoint_sha256']==done[label.lower()+'_sha256'],'Saved weight/cache identity')
                    need(cache['record']==row['record'] and cache['subject']==subject and cache['seed']==seed and cache['protocol_sha256']==sha(ROOT/'PROTOCOL_V01.json') and cache['fixed_affine_sha256']==inherited['affine']['sha256'],'Cache coordinates and original scale')
                    need(sha(folder/cache['name'])==cache['sha256'],'Saved cache bytes')
                    actual_pointer=state['best_cache'] if label=='SELECTED' else state['last_cache']
                    need(all(cache[k]==v for k,v in actual_pointer.items()),'Committed CURRENT cache pointer')
                    need(cache['epoch']==(chosen if label=='SELECTED' else epochs-1) and cache['updates']==((chosen+1)*grid['updates'] if label=='SELECTED' else expected_updates),'Cache actual selected/last epoch and updates')
                    with np.load(folder/cache['name'],allow_pickle=False) as z:
                        need(z.files==['prediction'],'Exact three-head cache schema');wave=z['prediction'].copy()
                    saved=torch.load(weight,map_location='cpu',weights_only=True)
                    tensors_equal(saved,state['best_model'] if label=='SELECTED' else state['model'])
                    if label=='SELECTED' and chosen==-1:
                        minus1+=1;need(sha(weight)==inherited['initial']['sha256'],'Minus1 original byte copy');tensors_equal(saved,initial);need(np.array_equal(wave,origin),'Minus1 original prediction unchanged')
                    if subject=='sub-001':
                        # Exactly one B8 first-prefix batch per selected/final, no full EEG replay.
                        raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
                        x=((np.asarray(raw[:15360],np.float32)-em)/es).astype(np.float32)
                        batch=np.stack([x[a:a+1920].T for a in range(0,15360,1920)])
                        net=network.make('L_E',seed);net.load_state_dict(saved,strict=True);net=net.cuda().eval()
                        with torch.no_grad():answer=net(torch.from_numpy(batch).cuda())
                        for head,name in enumerate(['fused','local','context']):
                            pred=answer[name][:,0].cpu().numpy().astype(np.float64).reshape(-1)*ys+ym
                            close(pred,wave[head,:15360],kind='NN')
                        nn_calls+=1;nn_windows+=8;del answer,net
                    del saved
                need(wave.shape==(3,n) and wave.dtype==np.float64 and np.isfinite(wave).all(),'Complete finite physical cache')
                for i,head in enumerate(['fused','local','context','fixed_fused']):
                    pred=wave[i] if i<3 else aa*wave[0]+bb
                    rows=blocks_for(row,pred,target,supported,head);compare_metric(rows,expected[head] if head=='fixed_fused' else expected['raw'][head])
                    all_blocks.setdefault((seed,label,head),[]).extend(rows)
                    if label=='MINUS1':
                        published=oldfixed if head=='fixed_fused' else oldraw['envelope'][head]
                        reference={b['start']:b for b in published['blocks'] if b['record']==row['record']}
                        need(len(reference)==len(rows),'Complete original baseline bridge')
                        for b in rows:close([b['r'],b['MSE']],[reference[b['start']]['r'],reference[b['start']]['MSE']],absolute=1e-12)
                if label=='SELECTED':ensemble[subject]+=(aa*wave[0]+bb)/3
            del state,opt,origin,wave
            need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*1024**3 and time.monotonic()-begin<600,'Audit resource bounds')
    need({(v['seed'],v['subject']) for v in completed['results']}=={(seed,subject) for seed in p['seeds'] for subject in p['subjects']},'Complete unique root results')
    for value in completed['results']:need(value==read(ROOT/'fits'/f"{value['seed']}_{value['subject']}"/'COMPLETED.json'),'Root full result equals real fit receipt')
    for key,value in totals.items():need(value==completed[key],'Complete matrix ledger '+key)
    need(minus1==completed['selected_minus1'] and nn_calls<=6 and nn_windows<=48,'Full minus1 and bounded NN scope')
    macro={k:aggregate(v) for k,v in all_blocks.items()}
    tables={n:list(csv.DictReader((ROOT/(n+'.csv')).open(newline=''))) for n in ['RULES','PEOPLE','BLOCKS','GROUPS']}
    need(len(tables['RULES'])==36 and len(tables['PEOPLE'])==36*49 and len(tables['BLOCKS'])==36*752 and len(tables['GROUPS'])==36*5,'Full36 original matrix tables')
    lookup={(key,b['record'],b['start']):b for key,values in all_blocks.items() for b in values}
    for b in tables['BLOCKS']:
        a=lookup[((int(b['seed']),b['state'],b['head']),b['record'],int(b['start']))];close([a['r'],a['MSE']],[float(b['r']),float(b['MSE'])])
    for b in tables['RULES']:
        a=macro[int(b['seed']),b['state'],b['head']];close([a['r'],a['MSE']],[float(b['r']),float(b['MSE'])])
    for b in tables['PEOPLE']:
        people=macro[int(b['seed']),b['state'],b['head']]['people'];a=next(x for x in people if x['subject']==b['subject']);close([a['r'],a['MSE']],[float(b['r']),float(b['MSE'])])
    for b in tables['GROUPS']:
        key=(int(b['seed']),b['state'],b['head']);rows=[x for x in all_blocks[key] if x['story']==b['story']];a=aggregate(rows)
        need(len(a['people'])==int(b['people']),'Story actual personnel');close([a['r'],a['MSE']],[float(b['r']),float(b['MSE'])])
    eb=[]
    with np.load(ROOT/'PERSONAL_E3.npz',allow_pickle=False) as z:
        need(set(z.files)=={f'p{i:03}' for i in range(49)},'Whole fixed ensemble cache')
        for i,subject in enumerate(p['subjects']):
            row=vals[subject];close(ensemble[subject],z[f'p{i:03}']);target=np.asarray(np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:row['common_samples']],np.float64)
            eb.extend(blocks_for(row,ensemble[subject],target,[b for b in masks if b['record']==row['record']],'fused'))
    emetric=read(ROOT/'PERSONAL_E3_METRICS.json');agg=aggregate(eb)
    need(len(eb)==752 and len(emetric['blocks'])==752 and len(agg['people'])==49,'Full fixed ensemble support')
    ref={(b['record'],b['start']):b for b in emetric['blocks']}
    for b in eb:close([b['r'],b['MSE']],[ref[b['record'],b['start']]['r'],ref[b['record'],b['start']]['MSE']])
    close([agg['r'],agg['MSE']],[emetric['r'],emetric['MSE']])
    for a,b in zip(agg['people'],emetric['people']):need(a['subject']==b['subject'],'Ensemble person identity');close([a['r'],a['MSE']],[b['r'],b['MSE']])
    write(OUT/'COMPLETED.json',dict(passed=True,process=identity(),checks=CHECKS,maximum_errors=MAX,totals=totals,all_saved_block_rows=36*752+752,minus1=minus1,
        NN_calls=nn_calls,NN_input_windows=nn_windows,new_optimizer=0,new_calibration=0,full_EEG_replay=False,independent_architecture=False,
        macro=[dict(seed=k[0],state=k[1],head=k[2],r=v['r'],MSE=v['MSE']) for k,v in macro.items()],PERSONAL_E3=dict(r=agg['r'],MSE=agg['MSE']),
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,maximum_CUDA_reserved=torch.cuda.max_memory_reserved()))
    print(json.dumps(read(OUT/'COMPLETED.json')))

def supervise():
    need(not (OUT/'PROCESS.json').exists(),'Exactly one independent audit execution')
    env=os.environ|dict(CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    begin=time.monotonic();child=subprocess.Popen([PYTHON,str(Path(__file__)),'run'],env=env,stdout=(OUT/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    own=identity(child.pid);write(OUT/'PROCESS.json',own)
    try:code=child.wait(timeout=600)
    except subprocess.TimeoutExpired:child.terminate();code=child.wait(timeout=30)
    write(OUT/'EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-begin))
    need(code==0,'Independent audit failed; retain original source/evidence')
    print(json.dumps(read(OUT/'EXIT.json')))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run','supervise']);args=parser.parse_args()
    try:globals()[args.action]()
    except BaseException:
        if args.action=='run' and not (OUT/'FAILURE.json').exists():write(OUT/'FAILURE.json',dict(error=traceback.format_exc(),checks=CHECKS,maximum_errors=MAX))
        raise
