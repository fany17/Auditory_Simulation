# D49 fresh-only G/D fits; original L_E/deployment/selection, new fixed masked objective.
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np
import torch
import pub_01_s03_ss07_knowledge_transfer as d
import pub_01_s03_ss07_knowledge_transfer_core as core
import pub_01_s03_ss07_long_window_model as model
import pub_01_s03_ss07_long_window_data as data
from pub_01_s03_ss07_long_window_engineering import configure

HEADS=['fused','local','context']

def atomic_bank(path,arrays):
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.writing')
    with temp.open('xb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    d.need(temp.stat().st_size<=70452862,'Original three-head VAL bank writer cap')
    temp.replace(path)
    return dict(name=path.name,bytes=path.stat().st_size,sha256=d.sha(path))

def clone(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
def rng():
    name,keys,pos,gauss,cached=np.random.get_state()
    return dict(python=__import__('random').getstate(),numpy=(name,torch.from_numpy(keys.astype(np.int64)),pos,gauss,cached),torch=torch.get_rng_state(),CUDA=torch.cuda.get_rng_state())

def evaluation(net,sig,rows,masks,role):
    allblocks=[];waves={};melblocks=[];counter=dict(records=0,calls=0,windows=0,input_points=0);gates=[]
    def call(n):counter['calls']+=1;counter['windows']+=n;counter['input_points']+=n*1920
    for index,row in enumerate(rows):
        x,_=sig.get(row);pred,gate=data.deploy(net,x,11 if role=='L_EM' else 1,call);gates.append(gate)
        _,y=sig.raw(row);physical=pred[:,0,:]*sig.std[0]+sig.mean[0];waves[f'p{index:03}']=physical
        allblocks.extend(data.envelope_scores(row,physical,y,masks[row['record']]))
        if role=='L_EM':
            source=sig.mel[row['story']];stop=((row['common_samples']-192)//96)*96+191
            for block in masks[row['record']]:
                if not block['eligible']:continue
                a=max(1,block['start']);z=min(stop,block['start']+3840)
                for h,name in enumerate(HEADS):
                    pp=pred[h,1:,a:z].T*sig.std[None,1:]+sig.mean[None,1:];yy=np.asarray(source[a:z],np.float64)
                    d.need(np.isfinite(pp).all() and np.isfinite(yy).all(),'Finite physical Mel diagnostics')
                    melblocks.append(dict(subject=row['subject'],record=row['record'],head=name,start=block['start'],
                        r=[data.correlation(pp[:,b],yy[:,b]) for b in range(10)],MSE=np.mean((pp-yy)**2,axis=0).tolist()))
        counter['records']+=1
    d.need(counter==dict(records=49,calls=212,windows=1560,input_points=2995200),'Every formalVAL pass exact true-tail budget')
    metrics={name:data.aggregate([b for b in allblocks if b['head']==name]) for name in HEADS}
    d.need(all(len(x['people'])==49 and len(x['blocks'])==752 for x in metrics.values()),'Same original752/49 physical score')
    auxiliary={}
    if melblocks:
        for name in HEADS:
            byperson=[]
            for person in sorted({b['subject'] for b in melblocks}):
                subset=[b for b in melblocks if b['head']==name and b['subject']==person]
                byperson.append(dict(subject=person,r=np.mean([b['r'] for b in subset],axis=0).tolist(),MSE=np.mean([b['MSE'] for b in subset],axis=0).tolist()))
            rr=np.mean([b['r'] for b in byperson],axis=0);mm=np.mean([b['MSE'] for b in byperson],axis=0)
            auxiliary[name]=dict(band_r=rr.tolist(),band_MSE=mm.tolist(),mean_Mel_r=float(rr.mean()),people=byperson)
    return dict(envelope=metrics,Mel=auxiliary,Mel_blocks=melblocks,gate_mean=float(np.mean(gates))),waves,counter

def score_cached(path,coef,rows,sig,masks):
    blocks=[]
    with np.load(path,allow_pickle=False) as f:
        d.need(set(f.files)=={f'p{i:03}' for i in range(49)},'Complete selected physical cache')
        for i,row in enumerate(rows):
            pp=np.asarray(f[f'p{i:03}'],np.float64);_,yy=sig.raw(row)
            physical=pp.copy();physical[0]=coef[0]*physical[0]+coef[1]
            blocks.extend(b for b in data.envelope_scores(row,physical,yy,masks[row['record']]) if b['head']=='fused')
    return data.aggregate(blocks)

def calibrate(net,sig,rows,folder):
    # Required extra TRAIN pass only. Every fused point persisted once for independent OLS.
    total=sum(row['common_samples'] for row in rows);path=folder/'SELECTED_TRAIN_FUSED.npy';temp=path.with_suffix('.npy.writing')
    wave=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float64,shape=(total,));at=0;count=0;mu=np.zeros(2);m2=np.zeros((2,2));segments=[]
    counter=dict(records=0,calls=0,windows=0,input_points=0);begin=time.monotonic()
    def call(n):counter['calls']+=1;counter['windows']+=n;counter['input_points']+=n*1920
    for row in rows:
        x,_=sig.get(row);pred,_=data.deploy(net,x,11 if sig.role=='L_EM' else 1,call);p=pred[0,0]*sig.std[0]+sig.mean[0]
        _,target=sig.raw(row);n=row['common_samples'];wave[at:at+n]=p
        for a in range(0,n,8192):
            pair=np.column_stack([p[a:a+8192],np.asarray(target[a:a+8192],np.float64)]);nn=len(pair);mean=pair.mean(0);z=pair-mean;cross=z.T@z
            if count==0:count=nn;mu=mean;m2=cross
            else:
                delta=mean-mu;new=count+nn;m2+=cross+np.outer(delta,delta)*(count*nn/new);mu+=delta*(nn/new);count=new
        segments.append(dict(record=row['record'],start=at,stop=at+n,target_path=row['envelope_path']));at+=n;counter['records']+=1
    wave.flush();del wave;temp.replace(path)
    d.need(counter==dict(records=426,calls=1777,windows=12895,input_points=24758400) and count==total==24297126,'Only one full426 TRAIN affine prediction pass')
    good=bool(np.isfinite(mu).all() and np.isfinite(m2).all() and m2[0,0]>0)
    a=float(m2[0,1]/m2[0,0]) if good else None;b=float(mu[1]-a*mu[0]) if good else None
    valid=good and a>0 and np.isfinite(a) and np.isfinite(b)
    if valid:
        with (folder/'AFFINE.npz').open('xb') as f:np.savez(f,a=np.float64(a),b=np.float64(b),count=np.int64(count),mean=mu,cross=m2)
    d.write(folder/'TRAIN_PREDICTION_MANIFEST.json',dict(path=str(path),bytes=path.stat().st_size,sha256=d.sha(path),dtype='float64',points=total,segments=segments))
    info=dict(valid=bool(valid),status='VALID_POSITIVE_TRAIN_AFFINE' if valid else 'CALIBRATION_FAILED',reason=None if valid else 'Degenerate prediction variance or nonpositive/nonfinite slope',
        count=count,support='All original commonN per426 TRAIN record, not Hann subset',NN=counter,wall_seconds=time.monotonic()-begin,
        coefficient_path=str(folder/'AFFINE.npz') if valid else None,coefficient_sha256=d.sha(folder/'AFFINE.npz') if valid else None)
    d.write(folder/'CALIBRATION_STATUS.json',info);return info,(a,b) if valid else None

def fit(role,seed,folder):
    p=d.formal();d.teacher_ready();configure(seed);torch.cuda.set_per_process_memory_fraction(p['worker_GPU_cap']/torch.cuda.get_device_properties(0).total_memory);np.random.seed(seed);__import__('random').seed(seed)
    start=time.monotonic();cpu=time.process_time();inv=d.read(d.OLD/'INVENTORY.json');rows=inv['phase_records'];sig=data.Signals('L_E','cuda',rows['train']+rows['val'])
    for row in rows['train']+rows['val']:sig.get(row)
    d.need(len(sig.records)==475,'Actual full original TRAIN/VAL cache')
    grid=data.Grid(rows['train'],sig);net=model.make('L_E',seed).cuda();initial_hash=model.common_hash(net)
    d.need(initial_hash==p['original_E_initial_hash'][str(seed)],'Same original PCC-only initial weights')
    auxiliary=core.Auxiliary(role,d.read(d.ROOT/'TEACHER_MANIFEST.json'),sig.mean[0],sig.std[0],'cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,threshold=0,threshold_mode='abs',cooldown=0,min_lr=1e-7,eps=1e-8)
    masks={r['record']:[] for r in rows['val']}
    for block in d.read(d.MASK)['blocks']:
        if block['record'] in masks:masks[block['record']].append(block)
    state=dict(role=role,seed=seed,protocol_sha256=d.sha(d.PROTOCOL),formal_binding_sha256=d.sha(d.ROOT/'FORMAL_BINDING.json'),teacher_manifest_sha256=d.sha(d.ROOT/'TEACHER_MANIFEST.json'),
        epoch=0,next_step=0,last_completed_epoch=-1,updates=0,windows=0,target_points=0,Mel_scalar_targets=0,partial_sum=0.,partial_windows=0,auxiliary_valid_points=0,
        best_epoch=None,best_score=None,best=None,best_metrics=None,last_metrics=None,last_cache=None,best_cache=None,
        history=[],VAL=dict(records=0,calls=0,windows=0,input_points=0),checkpoint_bytes=0,checkpoint_seconds=0.)
    def save():
        value=dict(state,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),RNG=rng(),wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
            actual_records=sorted(set(sig.reads)),actual_record_reads=len(sig.reads))
        begin=time.monotonic();d.atomic_torch(folder/'CURRENT.pt',value);state['checkpoint_seconds']+=time.monotonic()-begin;state['checkpoint_bytes']+=(folder/'CURRENT.pt').stat().st_size
    def progress():
        d.write(folder/'PROGRESS.json',dict(process=d.identity(),updates=state['updates'],epoch=state['epoch'],next_step=state['next_step'],last_completed_epoch=state['last_completed_epoch'],
            full_GPU_cache_records=len(sig.records),GPU_cache_bytes=sig.payload_bytes(),GPU_reserved=torch.cuda.max_memory_reserved(),RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),live=True)
    def bank(waves):
        number=1-state['last_cache']['bank'] if state['last_cache'] else 0
        result=atomic_bank(folder/f'LAST_BANK_{number}.npz',waves);result['bank']=number;return result
    def best_bank():
        number=1-state['best_cache']['bank'] if state['best_cache'] else 0;dest=folder/f'BEST_BANK_{number}.npz';temp=dest.with_suffix('.npz.writing')
        with (folder/state['last_cache']['name']).open('rb') as source,temp.open('xb') as target:shutil.copyfileobj(source,target,1<<20);target.flush();os.fsync(target.fileno())
        temp.replace(dest);state['best_cache']=dict(bank=number,name=dest.name,bytes=dest.stat().st_size,sha256=d.sha(dest))
    d.write(folder/'STARTED.json',dict(process=d.identity(),role=role,seed=seed,parameters=sum(x.numel() for x in net.parameters()),common_initial_sha256=initial_hash,
        model_dtype='float32',AMP=False,TF32_matmul=False,TF32_cudnn=False,full_GPU_cache_records=len(sig.records),GPU_cache_bytes=sig.payload_bytes(),target_norm_sha256=d.sha(d.TARGET_NORM)))
    for epoch in range(60):
        net.train();perm=grid.permutation(seed,epoch);partial=0.;windows=0;lr=float(opt.param_groups[0]['lr']);gradient_sum=0.;pcc_sum=true_sum=teacher_sum=0.;valid_points=0
        for step in range(grid.batches):
            x,y=grid.batch(perm,step);opt.zero_grad(set_to_none=True);out=net(x);q,mask=auxiliary.batch(grid,perm,step)
            loss,lp,tm,qm,nvalid=core.masked_objective(out,y,q,mask,role,model.objective)
            pcc_sum+=float(lp.detach())*len(x);true_sum+=float(tm.detach())*nvalid
            if qm is not None:teacher_sum+=float(qm.detach())*nvalid
            valid_points+=nvalid;state['auxiliary_valid_points']+=nvalid
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step()
            nn=len(x);windows+=nn;partial+=float(loss.detach())*nn;gradient_sum+=float(grad)
            state['updates']+=1;state['windows']+=nn;state['target_points']+=nn*1920
            if role=='L_EM':state['Mel_scalar_targets']+=nn*1920*10
            state.update(epoch=epoch,next_step=step+1,partial_sum=partial,partial_windows=windows)
            if state['updates']%50==0:progress()
            if state['updates']%512==0:d.guard(p);save()
        d.need(windows==24686 and len(x)==6 and state['updates']==(epoch+1)*3086,'Full fixed shuffled pass and real tail6')
        d.need(valid_points==47396664,'Same G/D auxiliary support every complete pass')
        metrics,waves,counters=evaluation(net,sig,rows['val'],masks,role);state['last_cache']=bank(waves);del waves
        for key in state['VAL']:state['VAL'][key]+=counters[key]
        r=metrics['envelope']['fused']['r'];mse=metrics['envelope']['fused']['MSE']
        if state['best_score'] is None or r>state['best_score']:
            state.update(best_epoch=epoch,best_score=r,best=clone(net),best_metrics=metrics);best_bank()
        sched.step(r)
        row=dict(epoch=epoch,updates=state['updates'],windows=24686,train_objective=partial/windows,mean_gradient_norm_before_clip=gradient_sum/grid.batches,
            train_PCC=pcc_sum/windows,train_true_MSE=true_sum/valid_points,train_teacher_MSE=teacher_sum/valid_points if role=='D' else None,auxiliary_valid_points=valid_points,
            lr_used=lr,lr_next=float(opt.param_groups[0]['lr']),VAL_r=r,VAL_MSE=mse,selected_epoch=state['best_epoch'],
            branch_r={h:metrics['envelope'][h]['r'] for h in HEADS},branch_MSE={h:metrics['envelope'][h]['MSE'] for h in HEADS},
            mean_Mel_r={h:metrics['Mel'][h]['mean_Mel_r'] for h in HEADS} if role=='L_EM' else None,
            permutation_sha256=hashlib.sha256(perm.tobytes()).hexdigest(),VAL=counters,wall_seconds=time.monotonic()-start)
        state['history'].append(row);state.update(epoch=epoch+1,last_completed_epoch=epoch,next_step=0,partial_sum=0.,partial_windows=0,last_metrics=metrics)
        save();d.write(folder/f'EPOCH_{epoch:03}.json',row);progress();d.guard(p);print(json.dumps(row),flush=True)
    d.need(state['updates']==185160 and state['windows']==1481160 and state['target_points']==2843827200 and state['auxiliary_valid_points']==2843799840,'Exactly60 complete epochs/common auxiliary support')
    d.atomic_torch(folder/'SELECTED.pt',state['best']);d.atomic_torch(folder/'FINAL.pt',clone(net))
    for label,key,mkey in [('SELECTED','best_cache','best_metrics'),('FINAL','last_cache','last_metrics')]:
        d.write(folder/(label+'_CACHE.json'),dict(state[key],epoch=state['best_epoch'] if label=='SELECTED' else 59,records=[dict(record=r['record'],key=f'p{i:03}',N=r['common_samples']) for i,r in enumerate(rows['val'])]))
        d.write(folder/(label+'_METRICS.json'),state[mkey])
    net.load_state_dict(state['best'],strict=True);calibration,coef=calibrate(net,sig,rows['train'],folder)
    if calibration['valid']:
        calibrated=score_cached(folder/state['best_cache']['name'],coef,rows['val'],sig,masks)
        difference=abs(calibrated['r']-state['best_metrics']['envelope']['fused']['r']);d.need(difference<=1e-10,'Positive global affine leaves selected macro r invariant')
        d.write(folder/'CALIBRATED_SELECTED_METRICS.json',calibrated)
    else:calibrated=None;difference=None
    d.guard(p)
    done=dict(passed=True,role=role,seed=seed,process=d.identity(),protocol_sha256=d.sha(d.PROTOCOL),formal_binding_sha256=d.sha(d.ROOT/'FORMAL_BINDING.json'),
        parameters=sum(x.numel() for x in net.parameters()),common_initial_sha256=initial_hash,teacher_manifest_sha256=d.sha(d.ROOT/'TEACHER_MANIFEST.json'),auxiliary_valid_points=state['auxiliary_valid_points'],epochs=60,updates=state['updates'],windows=state['windows'],
        envelope_target_points=state['target_points'],EEG_input_points=state['target_points'],Mel_scalar_targets=state['Mel_scalar_targets'],
        VAL=state['VAL'],selected_epoch=state['best_epoch'],selected_r=state['best_score'],selected_raw_MSE=state['best_metrics']['envelope']['fused']['MSE'],
        final_r=state['last_metrics']['envelope']['fused']['r'],final_raw_MSE=state['last_metrics']['envelope']['fused']['MSE'],
        selected_calibrated_MSE=calibrated['MSE'] if calibrated else None,calibration_valid=calibration['valid'],calibration_r_difference=difference,TRAIN_calibration=calibration,
        selected_sha256=d.sha(folder/'SELECTED.pt'),final_sha256=d.sha(folder/'FINAL.pt'),CURRENT_sha256=d.sha(folder/'CURRENT.pt'),
        current_bytes=(folder/'CURRENT.pt').stat().st_size,checkpoint_bytes=state['checkpoint_bytes'],checkpoint_seconds=state['checkpoint_seconds'],
        wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        maximum_CUDA_reserved=torch.cuda.max_memory_reserved(),actual_record_reads=len(sig.reads),actual_records=sorted(set(sig.reads)),fresh_only=True,
        engineering_initializer_used=False,old_test_reads=0,external_reads=0)
    d.write(folder/'COMPLETED.json',done);print(json.dumps(done),flush=True)


def finalize():
    p=d.formal();fits=d.read(d.ROOT/'FITS_COMPLETED.json');d.need(fits['passed'] and fits['all_true_Popen_wait'] and len(fits['results'])==6,'All six fits before fixed ensembles')
    inv=d.read(d.OLD/'INVENTORY.json');rows=inv['phase_records']['val'];masks={r['record']:[] for r in rows}
    for b in d.read(d.MASK)['blocks']:
        if b['record'] in masks:masks[b['record']].append(b)
    result=[]
    for role in d.ROLES:
        sources=[];valid=True
        for seed in d.SEEDS:
            folder=d.ROOT/'fits'/f'{role}_seed{seed}';status=d.read(folder/'CALIBRATION_STATUS.json');cache=d.read(folder/'SELECTED_CACHE.json')
            if not status['valid']:valid=False
            sources.append(dict(seed=seed,folder=folder,status=status,cache=cache))
        if not valid:
            result.append(dict(rule=role+'3',available=False,reason='Required selected TRAIN calibration failed; no subset or alternative rule',NN=0));continue
        predictions={};blocks=[]
        handles=[np.load(x['folder']/x['cache']['name'],allow_pickle=False) for x in sources]
        try:
            coefs=[]
            for x in sources:
                with np.load(x['folder']/'AFFINE.npz',allow_pickle=False) as f:coefs.append((float(f['a']),float(f['b'])))
            for i,row in enumerate(rows):
                wave=np.mean([a*np.asarray(h[f'p{i:03}'][0],np.float64)+b for h,(a,b) in zip(handles,coefs)],axis=0)
                d.need(wave.shape==(row['common_samples'],) and np.isfinite(wave).all(),'Full sixselected cached ensemble physical coordinates')
                predictions[f'p{i:03}']=wave;target=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:row['common_samples']]
                blocks.extend(b for b in data.envelope_scores(row,np.broadcast_to(wave,(3,len(wave))),target,masks[row['record']]) if b['head']=='fused')
        finally:
            for h in handles:h.close()
        metrics=data.aggregate(blocks);d.need(len(metrics['people'])==49 and len(metrics['blocks'])==752,'Two fixed three-expert common support')
        path=d.ROOT/(role+'3.npz');asset=atomic_bank(path,predictions)
        d.write(d.ROOT/(role+'3_METRICS.json'),metrics)
        result.append(dict(rule=role+'3',available=True,r=metrics['r'],MSE=metrics['MSE'],people=49,blocks=752,expert_members=3,NN=0,optimization=0,cache=asset))
    d.write(d.ROOT/'ENSEMBLE_SUMMARY.json',dict(rules=result,new_NN=0,new_fits=0,new_calibration=0,weights='Equal fixed1/3 physical calibrated fused predictions'))
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.PROTOCOL),formal_binding_sha256=d.sha(d.ROOT/'FORMAL_BINDING.json'),fits=6,
        epochs=sum(r['epochs'] for r in fits['results']),updates=sum(r['updates'] for r in fits['results']),results=fits['results'],ensembles=result,
        engineering_discarded_updates=0,old_test_reads=0,external_reads=0,all_true_Popen_wait=True,all_scaling_fits_TRAIN_only=True))
    print(json.dumps(d.read(d.ROOT/'COMPLETED.json')))
