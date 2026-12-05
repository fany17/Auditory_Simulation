"""D45 personal E: own-data shuffled full passes, frozen physical bridge, no new calibration."""
import csv,hashlib,json,os,resource,time
from pathlib import Path
import numpy as np
import torch
import pub_01_s03_ss07_personal_long_window as d
import pub_01_s03_ss07_personal_long_window_core as c

def fit(seed,subject,folder):
    p=d.formal();c.configure(seed,subject,p['worker_GPU_cap']);begin=time.monotonic();cpu=time.process_time()
    inv=d.read(d.D29/'INPUTS.json');rows=inv['personal_train'][subject];vals=[r for r in inv['phases']['val'] if r['subject']==subject]
    d.need(len(vals)==1 and all(r['subject']==subject and r['phase']=='train' for r in rows),'Own original TRAIN and single VAL')
    val=vals[0];sig=c.data.Signals('L_E','cuda',rows+vals)
    for row in rows+vals:sig.get(row)
    expected=p['per_subject'][subject];d.need(len(sig.records)==len(rows)+1 and sig.payload_bytes()==expected['cache_bytes'],'Full own-data cache, no population or Mel arrays')
    grid=c.Grid(rows,sig);d.need((grid.windows,grid.batches)==(expected['windows'],expected['updates']),'Original own30s grid')
    net=c.model.make('L_E',seed);net.load_state_dict(torch.load(p['inherit'][str(seed)]['initial']['path'],map_location='cpu',weights_only=True),strict=True);net=net.cuda()
    d.need(sum(v.numel() for v in net.parameters())==628131,'Unchanged active E architecture')
    masks=[b for b in d.read(__import__('pub_01_s03_ss07_long_window_joint').MASK)['blocks'] if b['record']==val['record'] and b['eligible']]
    _,target=sig.raw(val);baseline,initial,affine,differences=c.baseline(seed,subject,val,target,masks,p)
    opt=torch.optim.AdamW(net.parameters(),lr=3e-5,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,threshold=0,threshold_mode='abs',cooldown=0,min_lr=1e-7,eps=1e-8)
    score=initial['raw']['fused']['r'];sched.step(score)
    state=dict(seed=seed,subject=subject,protocol_sha256=d.sha(d.PROTOCOL),initial=p['inherit'][str(seed)]['initial'],fixed_affine=p['inherit'][str(seed)]['affine'],
        epoch=-1,next_step=0,last_completed_epoch=-1,complete_epochs=0,updates=0,windows=0,target_points=0,
        best_epoch=-1,best_score=score,best_updates=0,best_model=c.clone(net),best_metrics=initial,last_metrics=initial,stale=0,history=[],
        best_cache=None,last_cache=None,validation=dict(records=0,calls=0,windows=0,input_points=0),checkpoint_bytes=0,checkpoint_seconds=0.)
    def cache(wave,kind,epoch,updates):
        old=state[kind+'_cache'];number=1-old['bank'] if old else 0
        value=c.atomic_bank(folder/f'{kind.upper()}_BANK_{number}.npz',wave);value.update(bank=number,epoch=epoch,updates=updates,record=val['record']);return value
    def persist():
        value=dict(state,model=c.clone(net),optimizer=opt.state_dict(),scheduler=sched.state_dict(),RNG=c.rng(),
            wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,actual_records=sorted(set(sig.reads)),actual_record_reads=len(sig.reads),resume_allowed=False)
        before=time.monotonic();d.atomic_torch(folder/'CURRENT.pt',value);size=(folder/'CURRENT.pt').stat().st_size
        d.need(size<=p['forecast']['current_bound_each'],'Frozen CURRENT schema upper bound')
        state['checkpoint_bytes']+=size;state['checkpoint_seconds']+=time.monotonic()-before
    def progress():
        d.write(folder/'PROGRESS.json',dict(process=d.identity(),seed=seed,subject=subject,epoch=state['epoch'],next_step=state['next_step'],last_completed_epoch=state['last_completed_epoch'],
            updates=state['updates'],full_own_cache=len(sig.records)==len(rows)+1,GPU_cache_records=len(sig.records),GPU_cache_bytes=sig.payload_bytes(),GPU_reserved=torch.cuda.max_memory_reserved(),RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),live=True)
    state['best_cache']=cache(baseline,'best',-1,0);state['last_cache']=cache(baseline,'last',-1,0);del baseline
    d.write(folder/'BASELINE_BRIDGE.json',dict(passed=True,seed=seed,subject=subject,record=val['record'],blocks=len(masks),max_abs=differences,new_NN=0,initial_checkpoint=p['inherit'][str(seed)]['initial'],old_cache=p['inherit'][str(seed)]['cache']))
    d.write(folder/'MINUS1_METRICS.json',initial)
    d.write(folder/'STARTED.json',dict(process=d.identity(),seed=seed,subject=subject,GPU=os.environ['CUDA_VISIBLE_DEVICES'],CPU_affinity=sorted(os.sched_getaffinity(0)),
        protocol_sha256=d.sha(d.PROTOCOL),initial_checkpoint=p['inherit'][str(seed)]['initial'],full_own_cache_records=len(sig.records),GPU_cache_bytes=sig.payload_bytes(),parameters=628131,
        FP32=True,TF32=False,AMP=False,resume_allowed=False,personal_or_VAL_calibration_fits=0))
    persist();progress()
    for epoch in range(21):
        c.set_stream(seed,subject,epoch);net.train();perm=grid.permutation(seed,subject,epoch);loss_sum=0.;windows=0;gradient_sum=0.;lr=float(opt.param_groups[0]['lr'])
        for step in range(grid.batches):
            x,y=grid.batch(perm,step);opt.zero_grad(set_to_none=True);out=net(x);loss=c.model.objective(out,y);d.need(bool(torch.isfinite(loss)),'Finite unchanged E objective')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step()
            n=len(x);state['updates']+=1;state['windows']+=n;state['target_points']+=n*1920;windows+=n;loss_sum+=float(loss.detach())*n;gradient_sum+=float(grad)
            state.update(epoch=epoch,next_step=step+1)
            if state['updates']==1 or state['updates']%10==0:progress()
        d.need(windows==grid.windows and len(x)==expected['tail'] and state['updates']==(epoch+1)*grid.batches,'Exactly one full own shuffled pass and real tail')
        wave,metrics,cost,gate=c.predict(net,sig,val,masks,affine)
        state['last_cache']=cache(wave,'last',epoch,state['updates'])
        value=metrics['raw']['fused']['r'];best,idx,stale,improved=c.choose(state['best_score'],state['best_epoch'],state['stale'],value,epoch)
        state.update(best_score=best,best_epoch=idx,stale=stale)
        if improved:
            state.update(best_model=c.clone(net),best_metrics=metrics,best_updates=state['updates']);state['best_cache']=cache(wave,'best',epoch,state['updates'])
        del wave;sched.step(value)
        for k,v in cost.items():state['validation'][k]+=v
        row=dict(epoch=epoch,updates=state['updates'],windows=windows,train_objective=loss_sum/windows,mean_gradient_norm_before_clip=gradient_sum/grid.batches,
            r=value,raw_MSE=metrics['raw']['fused']['MSE'],fixed_MSE=metrics['fixed_fused']['MSE'],branch_r={h:metrics['raw'][h]['r'] for h in c.HEADS},branch_raw_MSE={h:metrics['raw'][h]['MSE'] for h in c.HEADS},
            lr_used=lr,lr_next=float(opt.param_groups[0]['lr']),best_epoch=idx,stale=stale,gate_mean=gate,permutation_sha256=hashlib.sha256(perm.tobytes()).hexdigest(),validation=cost,wall_seconds=time.monotonic()-begin)
        state['history'].append(row);state.update(last_metrics=metrics,last_completed_epoch=epoch,complete_epochs=epoch+1,next_step=grid.batches)
        persist();d.write(folder/f'EPOCH_{epoch:03}.json',row);progress()
        d.need(torch.cuda.max_memory_reserved()<=p['worker_GPU_cap'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=p['worker_RSS_cap'],'Actual formal resource cap')
        if stale>=5:break
    d.need(state['complete_epochs']>=5 and state['complete_epochs']<=21 and state['next_step']==grid.batches,'Last actually executed epoch cursor')
    d.atomic_torch(folder/'FINAL.pt',c.clone(net))
    if state['best_epoch']==-1:d.atomic_copy(p['inherit'][str(seed)]['initial']['path'],folder/'SELECTED.pt')
    else:d.atomic_torch(folder/'SELECTED.pt',state['best_model'])
    selected_sha=d.sha(folder/'SELECTED.pt');final_sha=d.sha(folder/'FINAL.pt')
    if state['best_epoch']==-1:d.need(selected_sha==p['inherit'][str(seed)]['initial']['sha256'],'Fallback byte identity to original selected E')
    for name in ['SELECTED.pt','FINAL.pt']:d.need((folder/name).stat().st_size<=p['forecast']['model_bound_each'],'Frozen model container bound')
    for label,kind,key,weight in [('SELECTED','best','best_metrics',selected_sha),('FINAL','last','last_metrics',final_sha)]:
        d.write(folder/(label+'_METRICS.json'),state[key]);d.write(folder/(label+'_CACHE.json'),dict(state[kind+'_cache'],seed=seed,subject=subject,checkpoint_sha256=weight,protocol_sha256=d.sha(d.PROTOCOL),fixed_affine_sha256=p['inherit'][str(seed)]['affine']['sha256']))
    persist();allowed={r['record'] for r in rows+vals};d.need(set(sig.reads)==allowed,'Complete exact own data access and no other person')
    d.need(state['validation']=={k:v*state['complete_epochs'] for k,v in p['per_VAL'][subject].items() if k in state['validation']},'Only actual complete epoch VAL passes; baseline adds zero NN')
    d.write(folder/'COMPLETED.json',dict(passed=True,seed=seed,subject=subject,process=d.identity(),protocol_sha256=d.sha(d.PROTOCOL),epochs=state['complete_epochs'],last_completed_epoch=state['last_completed_epoch'],next_step=state['next_step'],
        updates=state['updates'],windows=state['windows'],target_points=state['target_points'],selected_epoch=state['best_epoch'],selected_updates=state['best_updates'],stale=state['stale'],
        initial_r=initial['raw']['fused']['r'],initial_raw_MSE=initial['raw']['fused']['MSE'],initial_fixed_MSE=initial['fixed_fused']['MSE'],
        selected_r=state['best_score'],selected_raw_MSE=state['best_metrics']['raw']['fused']['MSE'],selected_fixed_MSE=state['best_metrics']['fixed_fused']['MSE'],
        final_r=state['last_metrics']['raw']['fused']['r'],final_raw_MSE=state['last_metrics']['raw']['fused']['MSE'],final_fixed_MSE=state['last_metrics']['fixed_fused']['MSE'],
        initial_sha256=p['inherit'][str(seed)]['initial']['sha256'],selected_sha256=selected_sha,final_sha256=final_sha,CURRENT_sha256=d.sha(folder/'CURRENT.pt'),CURRENT_bytes=(folder/'CURRENT.pt').stat().st_size,
        checkpoint_bytes=state['checkpoint_bytes'],checkpoint_seconds=state['checkpoint_seconds'],validation=state['validation'],baseline_NN=0,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,maximum_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,maximum_CUDA_reserved=torch.cuda.max_memory_reserved(),
        actual_records=sorted(set(sig.reads)),actual_record_reads=len(sig.reads),personal_or_VAL_calibration_fits=0,old_test_reads=0,external_reads=0,Mel_arrays_read=0,resume_allowed=False))

def finalize():
    p=d.formal();fits=d.read(d.ROOT/'FITS_COMPLETED.json');d.need(fits['passed'] and fits['all_true_Popen_wait'] and len(fits['results'])==147,'Complete matrix true exits before final caches')
    inv=d.read(d.D29/'INPUTS.json');vals={r['subject']:r for r in inv['phases']['val']};rules=[];people=[];blocks=[];groups=[]
    for seed in d.SEEDS:
        for state in ['MINUS1','SELECTED','FINAL']:
            allmetrics=[d.read(d.ROOT/'fits'/f'{seed}_{subject}'/(state+'_METRICS.json')) for subject in p['subjects']]
            for head in c.HEADS+['fixed_fused']:
                a=[b for m in allmetrics for b in (m[head] if head=='fixed_fused' else m['raw'][head])['blocks']];metrics=c.data.aggregate(a)
                d.need(len(metrics['people'])==49 and len(a)==752,'Complete752/49 every preserved state/head')
                prefix=dict(seed=seed,state=state,head=head);rules.append(dict(**prefix,r=metrics['r'],MSE=metrics['MSE']))
                people.extend(dict(**prefix,**x) for x in metrics['people'])
                for b in a:blocks.append(dict(seed=seed,state=state,**{k:v for k,v in b.items() if k!='head'},head=head))
                for story in sorted({x['story'] for x in a}):
                    subjects={x['subject'] for x in a if x['story']==story};pp=[x for x in metrics['people'] if x['subject'] in subjects]
                    groups.append(dict(**prefix,story=story,people=len(pp),r=float(np.mean([x['r'] for x in pp])),MSE=float(np.mean([x['MSE'] for x in pp]))))
    coefs={}
    for seed in d.SEEDS:
        with np.load(p['inherit'][str(seed)]['affine']['path'],allow_pickle=False) as f:coefs[seed]=(float(f['a']),float(f['b']))
    masks=d.read(__import__('pub_01_s03_ss07_long_window_joint').MASK)['blocks'];ensemble={};eb=[]
    for index,subject in enumerate(p['subjects']):
        row=vals[subject];waves=[]
        for seed in d.SEEDS:
            folder=d.ROOT/'fits'/f'{seed}_{subject}';cache=d.read(folder/'SELECTED_CACHE.json')
            with np.load(folder/cache['name'],allow_pickle=False) as f:wave=np.asarray(f['prediction'][0],np.float64)
            a,b=coefs[seed];waves.append(a*wave+b)
        pred=np.mean(waves,axis=0);ensemble[f'p{index:03}']=pred;target=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:row['common_samples']]
        eb.extend(x for x in c.data.envelope_scores(row,np.broadcast_to(pred,(3,len(pred))),target,[b for b in masks if b['record']==row['record'] and b['eligible']]) if x['head']=='fused')
    path=d.ROOT/'PERSONAL_E3.npz';temp=path.with_suffix('.npz.writing')
    with temp.open('xb') as f:np.savez(f,**ensemble);f.flush();os.fsync(f.fileno())
    temp.replace(path);em=c.data.aggregate(eb);d.need(len(em['people'])==49 and len(eb)==752,'One fixed selected3seed physical system')
    d.write(d.ROOT/'PERSONAL_E3_METRICS.json',em)
    for name,values in [('RULES',rules),('PEOPLE',people),('BLOCKS',blocks),('GROUPS',groups)]:
        with (d.ROOT/(name+'.csv')).open('x',newline='') as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(k for x in values for k in x)));writer.writeheader();writer.writerows(values)
    results=fits['results'];d.write(d.ROOT/'COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.PROTOCOL),fits=147,epochs=sum(x['epochs'] for x in results),updates=sum(x['updates'] for x in results),
        windows=sum(x['windows'] for x in results),target_points=sum(x['target_points'] for x in results),selected_minus1=sum(x['selected_epoch']==-1 for x in results),results=results,all_true_Popen_wait=True,
        ensemble=dict(rule='PERSONAL_E3',r=em['r'],MSE=em['MSE'],members=3,cache=dict(path=str(path),bytes=path.stat().st_size,sha256=d.sha(path)),new_NN=0),
        old_test_reads=0,external_reads=0,new_calibrations=0,real_engineering_updates=0))
